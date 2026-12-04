import hashlib
import hmac
import io
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
import anyio
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import admin, auth, llm, mcp_docs
from .config import settings
from .ingestion import ingest
from .pipeline import answer, invalidate
from .storage import Store
from .body_limit import BodyLimitMiddleware
from .guards import guards, rates  # noqa: F401  (rates is cleared by tests)

store = Store(settings.data_dir)
executor = ThreadPoolExecutor(max_workers=2)
work_slots = threading.BoundedSemaphore(8)
chat_slots = threading.BoundedSemaphore(2)
session_busy = set()
state_lock = threading.Lock()
# Upload suffix -> stored kind and the MIME type used when the original is served.
FILE_TYPES = {
    '.pdf': ('pdf', 'application/pdf'), '.txt': ('text', 'text/plain'), '.md': ('text', 'text/plain'),
    '.png': ('image', 'image/png'), '.jpg': ('image', 'image/jpeg'), '.jpeg': ('image', 'image/jpeg'),
    '.webp': ('image', 'image/webp'), '.csv': ('sheet', 'text/csv'),
    '.docx': ('docx', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'),
    '.pptx': ('pptx', 'application/vnd.openxmlformats-officedocument.presentationml.presentation'),
    '.xlsx': ('sheet', 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'),
    '.html': ('text', 'text/plain'), '.htm': ('text', 'text/plain'), '.epub': ('text', 'application/epub+zip'),
}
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


app.middleware('http')(guards)


app.include_router(auth.router)
app.include_router(admin.router)


def session(request: Request):
    sid, _ = store.resolve(request.cookies.get('rag_session', ''))
    if not sid:
        raise HTTPException(401, 'Session expired. Reload the page.')
    return sid


@app.get('/api/health')
def health():
    return {'status': 'ok', 'provider': settings.provider,
            'configured': settings.provider == 'ollama' or bool(os.getenv('GEMINI_API_KEY')),
            'server_stt': os.getenv('ENABLE_SERVER_STT', 'false').lower() == 'true',
            'embedding_model': settings.embedding_model, 'max_upload_mb': 10,
            'access_code_required': bool(settings.access_code),
            'google_enabled': auth.google_enabled(),
            'storage': 'postgres' if store.persistent else 'sqlite',
            # Only an on/off flag and display name; never the server URL or credentials.
            'mcp': {'enabled': mcp_docs.CONFIG.active, 'name': mcp_docs.CONFIG.display_name,
                    'servers': [srv.name for srv in mcp_docs.CONFIG.servers] if mcp_docs.CONFIG.active else []}}


class SessionInput(BaseModel):
    access_code: str = Field(default='', max_length=200)


@app.post('/api/session')
def start_session(request: Request, response: Response, payload: SessionInput | None = None):
    sid, user = store.resolve(request.cookies.get('rag_session', ''))
    if user:
        return {'ok': True, 'retention_days': None, 'user': {'name': user['name'], 'email': user['email'],
                                                            'admin': admin.is_admin(user)}}
    if not sid:
        if not auth.guest_allowed():
            raise HTTPException(401, 'Sign in with Google to continue.')
        # Existing workspaces keep working; only new ones need the code.
        code = (payload.access_code if payload else '').strip()
        if settings.access_code and not hmac.compare_digest(code.encode(), settings.access_code.encode()):
            raise HTTPException(403, 'Enter the access code to start a workspace.' if not code else 'That access code is not correct.')
        store.cleanup(settings.session_days)
        try:
            sid = store.create_session(settings.max_sessions)
        except ValueError as exc:
            raise HTTPException(503, str(exc))
        response.set_cookie('rag_session', sid, httponly=True, secure=settings.secure_cookie,
                            samesite='lax', max_age=settings.session_days * 86400)
    return {'ok': True, 'retention_days': settings.session_days, 'user': None}


def chat_scope(sid, conversation_id):
    if conversation_id and not store.conversation(sid, conversation_id):
        raise HTTPException(404, 'Chat not found.')
    return store.chat_root(sid, conversation_id) if conversation_id else None


@app.get('/api/sources')
def sources(conversation_id: str | None = None, sid=Depends(session)):
    scope = chat_scope(sid, conversation_id)
    return [{k: v for k, v in s.items() if k not in ('session', 'digest')} for s in store.sources(sid, scope)]


def drop_source(sid, source):
    store.delete_source(sid, source)
    for path in (store.root / 'uploads' / sid).glob(source + '.*'):
        path.unlink()


def enqueue(sid, source, path=None, url='', visual=False):
    def run():
        try:
            ingest(store, sid, source, path, url, visual)
            invalidate(sid)
        finally:
            work_slots.release()
    executor.submit(run)


@app.post('/api/upload', status_code=202)
async def upload(file: UploadFile = File(...), visual: bool = Form(False),
                 conversation_id: str | None = Form(None), sid=Depends(session)):
    scope = chat_scope(sid, conversation_id)
    name = Path((file.filename or 'upload').replace('\\', '/')).name
    suffix = Path(name).suffix.lower()
    if suffix not in FILE_TYPES:
        raise HTTPException(400, 'Upload PDF, Word, PowerPoint, Excel, CSV, HTML, EPUB, TXT, Markdown, PNG, JPG, or WebP.')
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
        kind = FILE_TYPES[suffix][0]
        source, fresh = store.add_source(sid, name, kind, digest, limit=settings.max_sources, conversation=scope)
        if not fresh:
            work_slots.release()
            return {'id': source, 'duplicate': True}
        folder = store.root / 'uploads' / sid
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (source + suffix)
        path.write_bytes(data)
        # With Postgres the original is also kept in the database, so it survives
        # hosts that wipe the disk on restart.
        store.save_file(source, suffix, data)
        enqueue(sid, source, path=path, visual=visual)
        return {'id': source, 'duplicate': False}
    except Exception as exc:
        work_slots.release()
        raise HTTPException(400, llm.safe_error(exc))


class WebInput(BaseModel):
    url: str = Field(min_length=8, max_length=2048)
    conversation_id: str | None = Field(default=None, max_length=64)


@app.post('/api/web', status_code=202)
def web(payload: WebInput, sid=Depends(session)):
    scope = chat_scope(sid, payload.conversation_id)
    parsed = urlsplit(payload.url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise HTTPException(400, 'Enter a full http:// or https:// page URL.')
    if not work_slots.acquire(blocking=False):
        raise HTTPException(503, 'Processing queue is full.')
    try:
        digest = hashlib.sha256((payload.url + settings.embedding_model).encode()).hexdigest()
        source, fresh = store.add_source(sid, parsed.hostname + parsed.path, 'web', digest, payload.url,
                                         settings.max_sources, conversation=scope)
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
    path = store.local_file(sid, record['id'])
    if not path:
        raise HTTPException(404, 'This source is a web page. Use its original URL.' if record['kind'] == 'web'
                            else 'The original file is no longer stored. Its text is still searchable.')
    # Uploaded text and Office files are downloaded, never served as executable HTML.
    mime = FILE_TYPES.get(path.suffix.lower(), ('', 'application/octet-stream'))[1]
    return FileResponse(path, media_type=mime, filename=record['name'],
                        content_disposition_type='inline' if record['kind'] in ('pdf', 'image') else 'attachment')


@app.get('/api/sources/{source}/highlight')
def source_highlight(source: str, chunk: str, sid=Depends(session)):
    """The cited PDF page as an image with the cited passage highlighted."""
    record = store.source(sid, source)
    row = store.chunk(sid, chunk) if record else None
    if not record or not row or row['source'] != record['id']:
        raise HTTPException(404, 'Passage not found.')
    path = store.local_file(sid, record['id'], '.pdf') if record['kind'] == 'pdf' else None
    if not path:
        raise HTTPException(404, 'Highlights are available for uploaded PDFs.')
    from .highlight import render_highlight
    try:
        png, found = render_highlight(path, row['page'], row['text'])
    except (ValueError, RuntimeError):
        raise HTTPException(400, 'This page could not be rendered.')
    return Response(png, media_type='image/png', headers={'X-Highlight-Matches': str(found)})


@app.delete('/api/sources/{source}')
def remove_source(source: str, conversation_id: str | None = None, sid=Depends(session)):
    """With a chat: remove the file from that chat (deleted once no chat uses it)."""
    record = store.source(sid, source)
    if not record:
        raise HTTPException(404, 'Source not found.')
    scope = chat_scope(sid, conversation_id)
    with state_lock:
        if sid in session_busy or record['status'] in ('queued', 'processing'):
            raise HTTPException(409, 'Wait for processing or the current answer to finish.')
        if scope is None or store.detach_source(sid, record['id'], scope):
            drop_source(sid, record['id'])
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


class ThreadInput(BaseModel):
    message_id: int = Field(ge=1)
    quote: str = Field(default='', max_length=1000)


@app.get('/api/conversations/{cid}/threads')
def list_threads(cid: str, sid=Depends(session)):
    if not store.conversation(sid, cid):
        raise HTTPException(404, 'Chat not found.')
    return store.threads(sid, cid)


@app.post('/api/conversations/{cid}/threads', status_code=201)
def create_thread(cid: str, payload: ThreadInput, sid=Depends(session)):
    try:
        return store.create_thread(sid, cid, payload.message_id, payload.quote)
    except LookupError as exc:
        raise HTTPException(404, str(exc))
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
        # Files added only to this chat go with it.
        orphans = store.chat_only_sources(sid, cid)
        store.delete_conversation(sid, cid)
        for source in orphans:
            drop_source(sid, source)
        invalidate(sid)
    return {'ok': True}


class ChatInput(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    language: str = Field(default='Auto: match my question', max_length=80)
    mode: Literal['auto', 'chat', 'fast', 'research'] = 'auto'
    conversation_id: str | None = Field(default=None, max_length=64)
    rerank: bool = True
    source_ids: list[str] = Field(default_factory=list, max_length=12)


@app.post('/api/chat')
def chat(payload: ChatInput, sid=Depends(session)):
    if not payload.question.strip():
        raise HTTPException(400, 'Enter a question.')
    if payload.conversation_id and not store.conversation(sid, payload.conversation_id):
        raise HTTPException(404, 'Chat not found.')
    if not payload.conversation_id:
        payload = payload.model_copy(update={'conversation_id': store.default_conversation(sid)})
    ready = {s['id'] for s in store.sources(sid, payload.conversation_id) if s['status'] == 'ready'}
    if payload.mode != 'chat' and payload.source_ids and not set(payload.source_ids) <= ready:
        raise HTTPException(400, 'Select processed sources from this chat.')
    # Research may run on repository docs alone when the admin enabled MCP.
    if not ready and (payload.mode == 'fast' or (payload.mode == 'research' and not mcp_docs.CONFIG.active)):
        raise HTTPException(400, 'Select processed sources from this chat.')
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

    async def stream():
        generator = events()
        try:
            while (line := await anyio.to_thread.run_sync(next, generator, None)) is not None:
                yield line
        finally:
            # Also runs when the visitor closes the tab mid-answer. Closing the
            # generator explicitly releases the busy lock and chat slot at once,
            # rather than relying on CPython reference counting to finalise it.
            await anyio.to_thread.run_sync(generator.close)
    return StreamingResponse(stream(), media_type='application/x-ndjson', headers={'X-Accel-Buffering': 'no'})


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


PAGES = ROOT / 'web'


@app.get('/')
def home():
    return FileResponse(PAGES / 'home.html')


@app.get('/app')
def app_page(request: Request):
    sid, user = store.resolve(request.cookies.get('rag_session', ''))
    if not user and not auth.guest_allowed():
        return RedirectResponse('/login', status_code=303)
    return FileResponse(PAGES / 'index.html')


@app.get('/login')
def login_page():
    return FileResponse(PAGES / 'login.html')


@app.get('/terms')
def terms_page():
    return FileResponse(PAGES / 'terms.html')


@app.get('/privacy')
def privacy_page():
    return FileResponse(PAGES / 'privacy.html')


@app.get('/favicon.ico')
def favicon():
    return FileResponse(PAGES / 'favicon.svg', media_type='image/svg+xml')


@app.get('/manifest.webmanifest')
def manifest():
    return FileResponse(PAGES / 'manifest.webmanifest', media_type='application/manifest+json')
