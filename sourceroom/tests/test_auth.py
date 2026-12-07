"""Google sign-in, accounts, public pages and account deletion."""
import base64
import json
import time
from dataclasses import replace
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from src import auth, main
from src.storage import Store

CLIENT_ID = 'client-123.apps.googleusercontent.com'


def jwt(claims):
    body = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip('=')
    return f'eyJhbGciOiJSUzI1NiJ9.{body}.signature'


@pytest.fixture
def store(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, 'store', store)
    main.rates.clear()
    return store


@pytest.fixture
def google(monkeypatch, store):
    """Google sign-in configured; the token endpoint is faked."""
    monkeypatch.setattr(auth, 'settings', replace(auth.settings, google_client_id=CLIENT_ID,
                                                  google_client_secret='secret', allow_guest=''))
    issued = {}

    class Reply:
        status_code = 200

        def json(self):
            return {'id_token': jwt(issued['claims'])}

    def fake_post(url, data, timeout):
        assert url == auth.TOKEN_URL and data['code'] == 'good-code' and data['client_secret'] == 'secret'
        return Reply()

    monkeypatch.setattr(auth.httpx, 'post', fake_post)
    return issued


def sign_in(client, issued, **overrides):
    start = client.get('/auth/google', follow_redirects=False)
    assert start.status_code == 303
    query = parse_qs(urlsplit(start.headers['location']).query)
    assert query['client_id'] == [CLIENT_ID] and query['scope'] == ['openid email profile']
    issued['claims'] = {'iss': 'https://accounts.google.com', 'aud': CLIENT_ID, 'sub': '1001',
                        'email': 'ada@example.com', 'email_verified': True, 'name': 'Ada Lovelace',
                        'exp': time.time() + 600, 'nonce': query['nonce'][0], **overrides}
    return client.get('/auth/callback', params={'code': 'good-code', 'state': query['state'][0]},
                      follow_redirects=False)


def test_public_pages_and_favicon_are_served():
    client = TestClient(main.app)
    for path, text in (('/', 'Get answers you can check'), ('/login', 'Continue with Google'),
                       ('/terms', 'Terms of Service'), ('/privacy', 'Privacy Policy')):
        response = client.get(path)
        assert response.status_code == 200 and text in response.text, path
        assert 'favicon.svg' in response.text
        assert "script-src 'self'" in response.headers['content-security-policy']
    assert client.get('/favicon.ico').headers['content-type'].startswith('image/svg+xml')
    assert client.get('/manifest.webmanifest').json()['start_url'] == '/app'


def test_without_google_guests_use_the_app(store):
    client = TestClient(main.app)
    assert client.get('/app').status_code == 200
    me = client.get('/api/me').json()
    assert me == {'signed_in': False, 'workspace': False, 'user': None, 'google_enabled': False, 'guest_allowed': True, 'admin': False}
    assert client.post('/api/session').json()['user'] is None
    assert client.get('/api/me').json()['workspace'] is True
    assert 'error' in client.get('/auth/google', follow_redirects=False).headers['location']


def test_google_sign_in_creates_an_account_with_a_permanent_workspace(store, google):
    client = TestClient(main.app)
    assert client.get('/app', follow_redirects=False).headers['location'] == '/login'
    assert client.post('/api/session').status_code == 401
    response = sign_in(client, google)
    assert response.status_code == 303 and response.headers['location'] == '/app'
    assert client.get('/app').status_code == 200
    session = client.post('/api/session').json()
    assert session['user'] == {'name': 'Ada Lovelace', 'email': 'ada@example.com', 'admin': False} and session['retention_days'] is None
    # The cookie is a login token, not the workspace id, and only its hash is stored.
    token = client.cookies['rag_session']
    sid, user = store.resolve(token)
    assert sid != token and user['id'] == 'google:1001'
    with store.connect() as db:
        assert db.execute('SELECT COUNT(*) FROM logins WHERE token=?', (token,)).fetchone()[0] == 0
    # Chats survive the guest cleanup.
    cid = client.post('/api/conversations').json()['id']
    store.exchange(sid, 'q', 'a', {}, cid)
    with store.connect() as db:
        db.execute('UPDATE sessions SET created=0')
    store.cleanup(7)
    assert len(client.get('/api/history', params={'conversation_id': cid}).json()) == 2


def test_signing_in_again_returns_to_the_same_workspace(store, google):
    first = TestClient(main.app)
    sign_in(first, google)
    sid, _ = store.resolve(first.cookies['rag_session'])
    second = TestClient(main.app)  # another device
    sign_in(second, google, name='Ada L.')
    assert store.resolve(second.cookies['rag_session'])[0] == sid
    assert second.get('/api/me').json()['user']['name'] == 'Ada L.'
    other = TestClient(main.app)
    sign_in(other, google, sub='2002', email='bob@example.com')
    assert store.resolve(other.cookies['rag_session'])[0] != sid


@pytest.mark.parametrize('overrides', [
    {'aud': 'someone-else'}, {'iss': 'https://evil.test'}, {'exp': 1}, {'nonce': 'wrong'},
    {'email_verified': False}, {'sub': ''},
])
def test_unverifiable_google_tokens_are_refused(store, google, overrides):
    client = TestClient(main.app)
    response = sign_in(client, google, **overrides)
    assert response.headers['location'].startswith('/login?error=')
    assert 'rag_session' not in client.cookies


def test_callback_rejects_a_forged_state(store, google):
    client = TestClient(main.app)
    client.get('/auth/google', follow_redirects=False)
    response = client.get('/auth/callback', params={'code': 'good-code', 'state': 'forged'}, follow_redirects=False)
    assert 'expired' in response.headers['location']
    fresh = TestClient(main.app)  # no state cookie at all
    assert 'error' in fresh.get('/auth/callback', params={'code': 'good-code', 'state': 'x'}, follow_redirects=False).headers['location']


def test_sign_out_revokes_the_login(store, google):
    client = TestClient(main.app)
    sign_in(client, google)
    token = client.cookies['rag_session']
    assert client.post('/auth/logout', follow_redirects=False).status_code == 303
    assert store.resolve(token) == (None, None)
    replay = TestClient(main.app, cookies={'rag_session': token})
    assert replay.get('/api/sources').status_code == 401


def test_a_workspace_id_cannot_be_used_as_a_cookie_for_an_account(store, google):
    client = TestClient(main.app)
    sign_in(client, google)
    sid, _ = store.resolve(client.cookies['rag_session'])
    thief = TestClient(main.app, cookies={'rag_session': sid})
    assert thief.get('/api/history').status_code == 401


def test_deleting_an_account_removes_everything(store, google):
    client = TestClient(main.app)
    sign_in(client, google)
    sid, _ = store.resolve(client.cookies['rag_session'])
    cid = client.post('/api/conversations').json()['id']
    store.exchange(sid, 'q', 'a', {}, cid)
    (store.root / 'uploads' / sid).mkdir(parents=True)
    assert client.delete('/api/account').json() == {'ok': True}
    assert not (store.root / 'uploads' / sid).exists()
    assert not store.session_exists(sid)
    with store.connect() as db:
        assert db.execute('SELECT COUNT(*) FROM users').fetchone()[0] == 0
        assert db.execute('SELECT COUNT(*) FROM messages').fetchone()[0] == 0
    guest = TestClient(main.app)
    assert guest.delete('/api/account').status_code == 401


def test_account_limit_and_guest_capacity_are_separate(store):
    for n in range(3):
        store.sign_in(f'google:{n}', f'u{n}@example.com', 'U', max_users=3)
    with pytest.raises(ValueError):
        store.sign_in('google:9', 'x@example.com', 'X', max_users=3)
    store.sign_in('google:1', 'u1@example.com', 'U', max_users=3)  # existing users can still sign in
    assert store.create_session(limit=1)  # accounts don't use up guest slots
