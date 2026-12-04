"""Google sign-in (OAuth 2.0 authorization-code flow) and account pages.

The browser is sent to Google, Google sends it back with a one-time code, and
the server exchanges that code directly with Google (over TLS, with the client
secret) for an ID token. Because the token comes straight from Google's token
endpoint, OpenID Connect allows trusting it without a signature check; the
issuer, audience, expiry, nonce and verified email are still checked.

No Google script runs in the page, so the strict Content-Security-Policy stays.
"""
import base64
import hmac
import json
import secrets
import time
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse

from .config import settings

AUTHORIZE_URL = 'https://accounts.google.com/o/oauth2/v2/auth'
TOKEN_URL = 'https://oauth2.googleapis.com/token'
ISSUERS = ('accounts.google.com', 'https://accounts.google.com')
COOKIE = 'rag_session'
STATE_COOKIE = 'oauth_state'

router = APIRouter()


def store():
    from . import main  # the app's store (tests swap it per test)
    return main.store



def google_enabled():
    return bool(settings.google_client_id and settings.google_client_secret)


def guest_allowed():
    if settings.allow_guest in ('true', '1', 'yes'):
        return True
    if settings.allow_guest in ('false', '0', 'no'):
        return False
    return not google_enabled()


def redirect_uri(request: Request):
    base = settings.public_url or str(request.base_url).rstrip('/')
    return base + '/auth/callback'


def set_login_cookie(response, value, days):
    response.set_cookie(COOKIE, value, httponly=True, secure=settings.secure_cookie,
                        samesite='lax', max_age=days * 86400, path='/')


def claims(id_token):
    """Payload of a JWT received directly from Google's token endpoint."""
    try:
        payload = id_token.split('.')[1]
        return json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))
    except (IndexError, ValueError):
        raise HTTPException(400, 'Google returned an unreadable sign-in token.')


def exchange_code(code, request):
    response = httpx.post(TOKEN_URL, timeout=15, data={
        'code': code, 'client_id': settings.google_client_id,
        'client_secret': settings.google_client_secret,
        'redirect_uri': redirect_uri(request), 'grant_type': 'authorization_code'})
    if response.status_code != 200:
        raise HTTPException(400, 'Google sign-in failed. Please try again.')
    return response.json().get('id_token', '')


def login_error(message):
    return RedirectResponse('/login?' + urlencode({'error': message}), status_code=303)


@router.get('/auth/google')
def start_google(request: Request):
    if not google_enabled():
        return login_error('Google sign-in is not set up on this server yet.')
    state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
    query = urlencode({
        'client_id': settings.google_client_id, 'redirect_uri': redirect_uri(request),
        'response_type': 'code', 'scope': 'openid email profile',
        'state': state, 'nonce': nonce, 'prompt': 'select_account'})
    response = RedirectResponse(f'{AUTHORIZE_URL}?{query}', status_code=303)
    response.set_cookie(STATE_COOKIE, f'{state}.{nonce}', httponly=True, secure=settings.secure_cookie,
                        samesite='lax', max_age=600, path='/auth')
    return response


@router.get('/auth/callback')
def google_callback(request: Request, code: str = '', state: str = '', error: str = ''):
    expected_state, _, nonce = request.cookies.get(STATE_COOKIE, '').partition('.')
    if error:
        return login_error('Sign-in was cancelled.')
    if not (google_enabled() and code and expected_state and nonce
            and hmac.compare_digest(state.encode(), expected_state.encode())):
        return login_error('Sign-in expired. Please try again.')
    try:
        data = claims(exchange_code(code, request))
    except (HTTPException, httpx.HTTPError):
        return login_error('Google sign-in failed. Please try again.')
    if (data.get('iss') not in ISSUERS or data.get('aud') != settings.google_client_id
            or float(data.get('exp', 0)) < time.time() or data.get('nonce') != nonce
            or not data.get('sub')):
        return login_error('Google sign-in could not be verified.')
    if data.get('email_verified') is not True and data.get('email_verified') != 'true':
        return login_error('Please use a Google account with a verified email address.')
    email = str(data.get('email', ''))[:200]
    name = str(data.get('name') or email.split('@')[0])[:120]
    try:
        token = store().sign_in('google:' + str(data['sub']), email, name,
                              days=settings.login_days, max_users=settings.max_users)
    except ValueError as exc:
        return login_error(str(exc))
    response = RedirectResponse('/app', status_code=303)
    response.delete_cookie(STATE_COOKIE, path='/auth')
    set_login_cookie(response, token, settings.login_days)
    return response


@router.post('/auth/logout')
def logout(request: Request):
    cookie = request.cookies.get(COOKIE, '')
    _, user = store().resolve(cookie)
    if user:
        store().sign_out(cookie)
    response = RedirectResponse('/', status_code=303)
    response.delete_cookie(COOKIE, path='/')
    return response


@router.delete('/api/account')
def delete_account(request: Request):
    from . import main
    sid, user = store().resolve(request.cookies.get(COOKIE, ''))
    if not user:
        raise HTTPException(401, 'Sign in to delete your account.')
    with main.state_lock:
        if sid in main.session_busy:
            raise HTTPException(409, 'Wait for the current answer to finish.')
    store().delete_account(user['id'])
    main.invalidate(sid)
    response = JSONResponse({'ok': True})
    response.delete_cookie(COOKIE, path='/')
    return response


@router.get('/api/me')
def me(request: Request):
    sid, user = store().resolve(request.cookies.get(COOKIE, ''))
    return {
        'signed_in': bool(user),
        'workspace': bool(sid),
        'user': {'name': user['name'], 'email': user['email']} if user else None,
        'google_enabled': google_enabled(),
        'guest_allowed': guest_allowed(),
        'admin': bool(user) and user['email'].strip().lower() in settings.admin_emails,
    }
