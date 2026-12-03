import hashlib
import io
import json
import os
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import llm, mcp_docs
from .config import settings
from .ingestion import ingest
from .pipeline import answer, invalidate
from .storage import Store
from .body_limit import BodyLimitMiddleware

store = Store(settings.data_dir)
executor = ThreadPoolExecutor(max_workers=2)
work_slots = threading.BoundedSemaphore(8)
chat_slots = threading.BoundedSemaphore(2)
session_busy = set()
state_lock = threading.Lock()
rates = defaultdict(deque)
ROOT = Path(__file__).resolve().parent.parent


@asynccontextmanager
async def lifespan(app):
    store.cleanup(settings.session_days)
    if os.getenv('WARM_MODELS', 'false').lower() == 'true':
        import asyncio
        from .retrieval import embed, reranking_model, MODEL_LOCK
        def warm():
            embed(['Hello'], query=True)
            with MODEL_LOCK:
                reranking_model().predict([('Hello', 'Hello world')])
        await asyncio.get_running_loop().run_in_executor(executor, warm)
    yield
    executor.shutdown(wait=False, cancel_futures=True)


app = FastAPI(title='SourceRoom', lifespan=lifespan)
app.add_middleware(BodyLimitMiddleware, maximum=settings.max_upload + 65536)


@app.middleware('http')
async def guards(request: Request, call_next):
    if request.method not in ('GET', 'HEAD', 'OPTIONS'):
        origin = request.headers.get('origin')
        if origin and urlsplit(origin).netloc != request.headers.get('host'):
            return Response('Cross-origin writes are not allowed.', status_code=403)
        try:
            content_length = int(request.headers.get('content-length', '0'))
        except ValueError:
            return Response('Invalid Content-Length.', status_code=400)
        if content_length > settings.max_upload + 65536:
            return Response('Upload exceeds 10 MB.', status_code=413)
        # Ignore untrusted X-Forwarded-For; configure a trusted proxy at deployment.
        host = request.client.host if request.client else 'unknown'
        now = time.monotonic()
        with state_lock:
            # Bound memory even when many clients visit the public demo.
            for key in list(rates):
                if not rates[key] or rates[key][-1] < now - 60:
                    rates.pop(key, None)
            queue = rates[host]
            while queue and queue[0] < now - 60:
                queue.popleft()
            if len(queue) >= 30:
                return Response('Too many requests. Wait one minute.', status_code=429)
            queue.append(now)
    response = await call_next(request)
    response.headers['X-Content-Type-Options'] = 'nosniff'
    response.headers['Referrer-Policy'] = 'same-origin'
    response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; connect-src 'self'; media-src 'self' blob:; object-src 'none'; frame-ancestors 'self'"
    if request.url.path.startswith('/api/'):
        response.headers['Cache-Control'] = 'no-store'
    return response


def session(request: Request):
    sid = request.cookies.get('rag_session', '')
    if not sid or not store.session_exists(sid):
        raise HTTPException(401, 'Session expired. Reload the page.')
    return sid


@app.get('/api/health')
def health():
    return {'status': 'ok', 'provider': settings.provider,
            'configured': settings.provider == 'ollama' or bool(os.getenv('GEMINI_API_KEY')),
            'server_stt': os.getenv('ENABLE_SERVER_STT', 'false').lower() == 'true',
            'embedding_model': settings.embedding_model, 'max_upload_mb': 10,
            # Only an on/off flag and display name; never the server URL or credentials.
            'mcp': {'enabled': mcp_docs.CONFIG.active, 'name': mcp_docs.CONFIG.display_name,
                    'servers': [srv.name for srv in mcp_docs.CONFIG.servers] if mcp_docs.CONFIG.active else []}}


@app.post('/api/session')
def start_session(request: Request, response: Response):
    sid = request.cookies.get('rag_session', '')
    if not store.session_exists(sid):
        store.cleanup(settings.session_days)
        try:
            sid = store.create_session(settings.max_sessions)
        except ValueError as exc:
            raise HTTPException(503, str(exc))
        response.set_cookie('rag_session', sid, httponly=True, secure=settings.secure_cookie,
                            samesite='lax', max_age=settings.session_days * 86400)
    return {'ok': True, 'retention_days': settings.session_days}


@app.get('/api/sources')
def sources(sid=Depends(session)):
    return [{k: v for k, v in s.items() if k not in ('session', 'digest')} for s in store.sources(sid)]


def enqueue(sid, source, path=None, url='', visual=False):
    def run():
        try:
            ingest(store, sid, source, path, url, visual)
            invalidate(sid)
        finally:
            work_slots.release()
    executor.submit(run)


@app.post('/api/upload', status_code=202)
async def upload(file: UploadFile = File(...), visual: bool = Form(False), sid=Depends(session)):
    name = Path((file.filename or 'upload').replace('\\', '/')).name
    suffix = Path(name).suffix.lower()
    if suffix not in ('.pdf', '.txt', '.md', '.png', '.jpg', '.jpeg', '.webp'):
        raise HTTPException(400, 'Upload PDF, TXT, Markdown, PNG, JPG, or WebP.')
    data = await file.read(settings.max_upload + 1)
    await file.close()
    if len(data) > settings.max_upload:
        raise HTTPException(413, 'Each upload must be at most 10 MB.')
    if not data:
        raise HTTPException(400, 'File is empty.')
    if not work_slots.acquire(blocking=False):
        raise HTTPException(503, 'Processing queue is full. Try again shortly.')
    try:
        digest = hashlib.sha256(data + str(visual).encode() + settings.embedding_model.encode()).hexdigest()
        kind = 'pdf' if suffix == '.pdf' else 'image' if suffix in ('.png', '.jpg', '.jpeg', '.webp') else 'text'
        source, fresh = store.add_source(sid, name, kind, digest, limit=settings.max_sources)
        if not fresh:
            work_slots.release()
            return {'id': source, 'duplicate': True}
        folder = store.root / 'uploads' / sid
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (source + suffix)
        path.write_bytes(data)
        enqueue(sid, source, path=path, visual=visual)
        return {'id': source, 'duplicate': False}
    except Exception as exc:
        work_slots.release()
        raise HTTPException(400, llm.safe_error(exc))


class WebInput(BaseModel):
    url: str = Field(min_length=8, max_length=2048)


@app.post('/api/web', status_code=202)
def web(payload: WebInput, sid=Depends(session)):
    parsed = urlsplit(payload.url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise HTTPException(400, 'Enter a full http:// or https:// page URL.')
    if not work_slots.acquire(blocking=False):
        raise HTTPException(503, 'Processing queue is full.')
    try:
        digest = hashlib.sha256((payload.url + settings.embedding_model).encode()).hexdigest()
        source, fresh = store.add_source(sid, parsed.hostname + parsed.path, 'web', digest, payload.url, settings.max_sources)
        if fresh:
            enqueue(sid, source, url=payload.url)
        else:
            work_slots.release()
        return {'id': source, 'duplicate': not fresh}
    except Exception as exc:
        work_slots.release()
        raise HTTPException(400, llm.safe_error(exc))


@app.get('/api/sources/{source}/file')
def source_file(source: str, sid=Depends(session)):
    record = store.source(sid, source)
    if not record:
        raise HTTPException(404, 'Source not found.')
    paths = list((store.root / 'uploads' / sid).glob(record['id'] + '.*'))
    if not paths:
        raise HTTPException(404, 'This source is a web page. Use its original URL.')
    # Uploaded text is downloaded, never served as executable HTML.
    mime = 'application/pdf' if record['kind'] == 'pdf' else 'image/jpeg' if paths[0].suffix in ('.jpg', '.jpeg') else 'image/png' if paths[0].suffix == '.png' else 'image/webp' if paths[0].suffix == '.webp' else 'text/plain'
    return FileResponse(paths[0], media_type=mime, filename=record['name'],
                        content_disposition_type='inline' if record['kind'] in ('pdf', 'image') else 'attachment')


@app.delete('/api/sources/{source}')
def remove_source(source: str, sid=Depends(session)):
    record = store.source(sid, source)
    if not record:
        raise HTTPException(404, 'Source not found.')
    with state_lock:
        if sid in session_busy or record['status'] in ('queued', 'processing'):
            raise HTTPException(409, 'Wait for processing or the current answer to finish.')
        store.delete_source(sid, record['id'])
        for path in (store.root / 'uploads' / sid).glob(record['id'] + '.*'):
            path.unlink()
        invalidate(sid)
    return {'ok': True}


@app.get('/api/history')
def history(conversation_id: str | None = None, sid=Depends(session)):
    if conversation_id and not store.conversation(sid, conversation_id):
        raise HTTPException(404, 'Chat not found.')
    return store.history(sid, conversation_id=conversation_id)


@app.delete('/api/history')
def clear_history(conversation_id: str | None = None, sid=Depends(session)):
    if conversation_id and not store.conversation(sid, conversation_id):
        raise HTTPException(404, 'Chat not found.')
    with state_lock:
        if sid in session_busy:
            raise HTTPException(409, 'Wait for the current answer to finish.')
        store.clear_chat(sid, conversation_id)
        invalidate(sid)
    return {'ok': True}


@app.get('/api/conversations')
def conversations(sid=Depends(session)):
    return store.conversations(sid)


@app.post('/api/conversations', status_code=201)
def new_conversation(sid=Depends(session)):
    try:
        return store.create_conversation(sid)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


class RenameChat(BaseModel):
    title: str = Field(min_length=1, max_length=100)


@app.patch('/api/conversations/{cid}')
def rename_conversation(cid: str, payload: RenameChat, sid=Depends(session)):
    if not store.conversation(sid, cid):
        raise HTTPException(404, 'Chat not found.')
    if not payload.title.strip():
        raise HTTPException(400, 'Enter a chat title.')
    store.rename_conversation(sid, cid, payload.title)
    return {'ok': True}


@app.delete('/api/conversations/{cid}')
def delete_conversation(cid: str, sid=Depends(session)):
    with state_lock:
        if sid in session_busy:
            raise HTTPException(409, 'Wait for the current answer to finish.')
        if not store.conversation(sid, cid):
            raise HTTPException(404, 'Chat not found.')
        store.delete_conversation(sid, cid)
        invalidate(sid)
    return {'ok': True}


class ChatInput(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    language: str = Field(default='Auto: match my question', max_length=80)
    mode: Literal['chat', 'fast', 'research'] = 'chat'
    conversation_id: str | None = Field(default=None, max_length=64)
    rerank: bool = True
    source_ids: list[str] = Field(default_factory=list, max_length=12)


@app.post('/api/chat')
def chat(payload: ChatInput, sid=Depends(session)):
    if not payload.question.strip():
        raise HTTPException(400, 'Enter a question.')
    ready = {s['id'] for s in store.sources(sid) if s['status'] == 'ready'}
    if payload.mode != 'chat' and payload.source_ids and not set(payload.source_ids) <= ready:
        raise HTTPException(400, 'Select processed sources from your workspace.')
    # Research may run on repository docs alone when the admin enabled MCP.
    if not ready and (payload.mode == 'fast' or (payload.mode == 'research' and not mcp_docs.CONFIG.active)):
        raise HTTPException(400, 'Select processed sources from your workspace.')
    if payload.conversation_id and not store.conversation(sid, payload.conversation_id):
        raise HTTPException(404, 'Chat not found.')
    if not payload.conversation_id:
        payload = payload.model_copy(update={'conversation_id': store.default_conversation(sid)})
    with state_lock:
        if sid in session_busy:
            raise HTTPException(409, 'An answer is already running in this workspace.')
        if not chat_slots.acquire(blocking=False):
            raise HTTPException(503, 'The demo is busy. Try again shortly.')
        session_busy.add(sid)
    def events():
        try:
            for event in answer(store, sid, payload):
                yield json.dumps(event, ensure_ascii=False) + '\n'
        except Exception as exc:
            yield json.dumps({'type': 'error', 'text': llm.safe_error(exc)}) + '\n'
        finally:
            with state_lock:
                session_busy.discard(sid)
            chat_slots.release()
    return StreamingResponse(events(), media_type='application/x-ndjson', headers={'X-Accel-Buffering': 'no'})


@app.post('/api/transcribe')
async def transcribe(file: UploadFile = File(...), language: str = Form('auto'), sid=Depends(session)):
    if os.getenv('ENABLE_SERVER_STT', 'false').lower() != 'true':
        raise HTTPException(400, 'Server transcription is disabled. Use browser dictation or enable ENABLE_SERVER_STT.')
    data = await file.read(settings.max_upload + 1)
    await file.close()
    if len(data) > settings.max_upload:
        raise HTTPException(413, 'Audio exceeds 10 MB.')
    if not work_slots.acquire(blocking=False):
        raise HTTPException(503, 'Transcription is busy.')
    import asyncio
    def run():
        try:
            from .speech import transcribe_audio
            return transcribe_audio(io.BytesIO(data), language)
        finally:
            work_slots.release()
    try:
        return await asyncio.get_running_loop().run_in_executor(executor, run)
    except Exception:
        raise HTTPException(400, 'Audio could not be transcribed. Check faster-whisper installation and language code.')


app.mount('/static', StaticFiles(directory=ROOT / 'web'), name='static')


@app.get('/')
def index():
    return FileResponse(ROOT / 'web' / 'index.html')
