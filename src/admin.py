"""Admin dashboard API: accounts and usage for the emails in ADMIN_EMAILS.

Admins see account details (name, email, dates) and usage counts. They never
see chat messages or file contents. Every admin route checks the signed-in
Google account on the server; non-admins get 404 so the page isn't advertised.
"""
import shutil
import tempfile
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from . import auth, llm
from .config import settings

router = APIRouter()


def is_admin(user):
    return bool(user) and user['email'].strip().lower() in settings.admin_emails


def admin_user(request: Request):
    _, user = auth.store().resolve(request.cookies.get(auth.COOKIE, ''))
    if not is_admin(user):
        raise HTTPException(404, 'Not found.')
    return user


def target(user_id, admin):
    record = auth.store().user(user_id)
    if not record:
        raise HTTPException(404, 'Account not found.')
    if record['id'] == admin['id']:
        raise HTTPException(400, "You can't do this to your own admin account.")
    return record


@router.get('/admin')
def admin_page(request: Request):
    admin_user(request)
    from .main import PAGES
    return FileResponse(PAGES / 'admin.html')


@router.get('/api/admin/overview')
def overview(request: Request):
    admin_user(request)
    store = auth.store()
    stats = store.admin_overview()
    stats.update({
        'daily_limit': settings.daily_model_calls,
        'storage': 'postgres' if store.persistent else 'sqlite',
        'database_limit_bytes': 512 * 1024 * 1024 if store.persistent else None,
        'file_budget_bytes': settings.file_store_mb * 1024 * 1024 if store.persistent else None,
        'provider': settings.provider,
        'model': settings.gemini_model if settings.provider == 'gemini' else settings.ollama_model,
        'max_users': settings.max_users,
        'ai_status': llm.quota_status(),
    })
    return stats


@router.get('/api/admin/users')
def users(request: Request, search: str = ''):
    admin = admin_user(request)
    rows = auth.store().admin_users(search)
    for row in rows:
        row['admin'] = is_admin(row)
        row['you'] = row['id'] == admin['id']
    return rows


@router.post('/api/admin/users/{user_id}/sign-out')
def sign_out_user(user_id: str, request: Request):
    record = target(user_id, admin_user(request))
    auth.store().sign_out_everywhere(record['id'])
    return {'ok': True}


@router.post('/api/admin/users/{user_id}/suspend')
def suspend_user(user_id: str, request: Request):
    record = target(user_id, admin_user(request))
    auth.store().suspend(record['id'], True)
    return {'ok': True}


@router.post('/api/admin/users/{user_id}/restore')
def restore_user(user_id: str, request: Request):
    record = target(user_id, admin_user(request))
    auth.store().suspend(record['id'], False)
    return {'ok': True}


@router.delete('/api/admin/users/{user_id}')
def delete_user(user_id: str, request: Request):
    from . import main
    record = target(user_id, admin_user(request))
    with main.state_lock:
        if record['session'] in main.session_busy:
            raise HTTPException(409, 'That account is receiving an answer right now. Try again shortly.')
    auth.store().delete_account(record['id'])
    main.invalidate(record['session'])
    return {'ok': True}


@router.get('/api/admin/backup')
def backup(request: Request):
    """Download every account, chat, file and passage as one SQLite file."""
    admin_user(request)
    folder = Path(tempfile.mkdtemp(prefix='sourceroom-backup-'))
    try:
        path, _ = auth.store().export_backup(folder)
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(500, 'The backup could not be created. Try again.')
    name = time.strftime('sourceroom-backup-%Y%m%d-%H%M.sqlite3', time.gmtime())
    return FileResponse(path, filename=name, media_type='application/vnd.sqlite3',
                        headers={'Cache-Control': 'no-store'},
                        background=BackgroundTask(shutil.rmtree, folder, ignore_errors=True))
