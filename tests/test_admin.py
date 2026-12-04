"""Admin dashboard: only ADMIN_EMAILS get in; usage counts but never chat contents."""
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from src import admin, auth, main
from tests.test_auth import google, sign_in, store  # noqa: F401  (fixtures)

ADMIN = 'boss@example.com'


@pytest.fixture
def admins(monkeypatch, google):  # noqa: F811
    patched = replace(auth.settings, admin_emails=(ADMIN,))
    monkeypatch.setattr(auth, 'settings', patched)
    monkeypatch.setattr(admin, 'settings', patched)
    return google


def signed_in(issued, sub, email, name='User'):
    client = TestClient(main.app)
    assert sign_in(client, issued, sub=sub, email=email, name=name).status_code == 303
    return client


ROUTES = [('get', '/admin'), ('get', '/api/admin/overview'), ('get', '/api/admin/users'),
          ('post', '/api/admin/users/google:1/suspend'), ('delete', '/api/admin/users/google:1')]


def test_only_admin_emails_can_open_the_dashboard(store, admins):  # noqa: F811
    user = signed_in(admins, '2', 'someone@example.com')
    guest = TestClient(main.app)
    for client in (user, guest):
        for method, path in ROUTES:
            assert getattr(client, method)(path).status_code == 404, path
    assert user.get('/api/me').json()['admin'] is False
    boss = signed_in(admins, '1', 'BOSS@example.com')  # email match ignores case
    assert boss.get('/api/me').json()['admin'] is True
    assert boss.post('/api/session').json()['user']['admin'] is True
    page = boss.get('/admin')
    assert page.status_code == 200 and 'Dashboard' in page.text


def test_overview_and_user_list_show_counts_but_no_chat_contents(store, admins):  # noqa: F811
    boss = signed_in(admins, '1', ADMIN, 'Boss')
    user = signed_in(admins, '2', 'ada@example.com', 'Ada')
    sid, _ = store.resolve(user.cookies['rag_session'])
    cid = user.post('/api/conversations').json()['id']
    store.exchange(sid, 'my secret question', 'private answer', {}, cid)
    overview = boss.get('/api/admin/overview').json()
    assert overview['accounts'] == 2 and overview['questions'] == 1 and overview['chats'] == 1
    assert overview['daily'][-1]['questions'] == 1 and len(overview['daily']) == 14
    assert overview['storage'] in ('sqlite', 'postgres')
    response = boss.get('/api/admin/users')
    assert 'secret' not in response.text and 'private answer' not in response.text
    rows = {r['email']: r for r in response.json()}
    assert rows['ada@example.com']['questions'] == 1 and rows['ada@example.com']['signed_in'] is True
    assert rows[ADMIN]['you'] and rows[ADMIN]['admin'] and not rows['ada@example.com']['admin']
    assert [r['email'] for r in boss.get('/api/admin/users', params={'search': 'ADA'}).json()] == ['ada@example.com']


def test_suspended_accounts_are_signed_out_and_cannot_return_until_restored(store, admins):  # noqa: F811
    boss = signed_in(admins, '1', ADMIN)
    user = signed_in(admins, '2', 'ada@example.com')
    assert boss.post('/api/admin/users/google:2/suspend').json() == {'ok': True}
    assert user.get('/api/history').status_code == 401
    again = TestClient(main.app)
    response = sign_in(again, admins, sub='2', email='ada@example.com')
    assert 'suspended' in response.headers['location'] and 'rag_session' not in again.cookies
    rows = {r['email']: r for r in boss.get('/api/admin/users').json()}
    assert rows['ada@example.com']['suspended'] and not rows[ADMIN]['suspended']
    assert boss.get('/api/admin/overview').json()['suspended'] == 1
    boss.post('/api/admin/users/google:2/restore')
    assert sign_in(TestClient(main.app), admins, sub='2', email='ada@example.com').headers['location'] == '/app'


def test_admin_can_sign_out_and_delete_others_but_not_themselves(store, admins):  # noqa: F811
    boss = signed_in(admins, '1', ADMIN)
    user = signed_in(admins, '2', 'ada@example.com')
    assert boss.post('/api/admin/users/google:2/sign-out').status_code == 200
    assert user.get('/api/history').status_code == 401
    for method, path in (('post', '/api/admin/users/google:1/suspend'), ('delete', '/api/admin/users/google:1'),
                         ('post', '/api/admin/users/google:1/sign-out')):
        assert getattr(boss, method)(path).status_code == 400
    assert boss.delete('/api/admin/users/google:2').json() == {'ok': True}
    assert [r['email'] for r in boss.get('/api/admin/users').json()] == [ADMIN]
    assert boss.delete('/api/admin/users/google:404').status_code == 404
