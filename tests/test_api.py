import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import main, pipeline
from src.storage import Store


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'store', Store(tmp_path))
    main.rates.clear()
    client = TestClient(main.app)
    assert client.post('/api/session').status_code == 200
    return client


def add_ready(client):
    sid = client.cookies['rag_session']
    source, _ = main.store.add_source(sid, 'sample.txt', 'text', 'abc')
    main.store.save_chunks(sid, source, [{'text':'Fact','page':1}], np.array([[1.,0.]]), 'test', 100)
    return source


def test_landing_and_headers(client):
    response = client.get('/')
    assert response.status_code == 200
    assert 'SourceRoom' in response.text
    assert "script-src 'self'" in response.headers['content-security-policy']
    assert client.get('/api/health').json()['status'] == 'ok'


def test_cookie_and_cross_origin_protection(client):
    anonymous = TestClient(main.app)
    assert anonymous.get('/api/sources').status_code == 401
    assert anonymous.post('/api/session', headers={'Origin':'https://evil.test'}).status_code == 403
    assert client.post('/api/chat', json={'question':'Hello', 'mode':'fast'}).status_code == 400


def test_source_access_isolation(client):
    source = add_ready(client)
    other = TestClient(main.app); other.post('/api/session')
    assert other.get('/api/sources').json() == []
    assert other.delete('/api/sources/' + source).status_code == 404
    assert other.get('/api/sources/' + source + '/file').status_code == 404


def test_invalid_uploads(client):
    assert client.post('/api/upload', files={'file':('bad.exe', b'123')}).status_code == 400
    assert client.post('/api/upload', files={'file':('empty.txt', b'')}).status_code == 400
    assert client.post('/api/web', json={'url':'file:///etc/passwd'}).status_code == 400


def test_chat_stream_and_busy_cleanup(client, monkeypatch):
    source = add_ready(client)
    def fake_answer(*args):
        yield {'type':'token','text':'Grounded answer'}
        yield {'type':'done','answer':'Grounded answer','sources':[]}
    monkeypatch.setattr(main, 'answer', fake_answer)
    response = client.post('/api/chat', json={'question':'Question', 'source_ids':[source]})
    assert response.status_code == 200
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[-1]['type'] == 'done'
    assert client.cookies['rag_session'] not in main.session_busy


def test_stream_failure_does_not_expose_sdk_details(client, monkeypatch):
    add_ready(client)
    def broken(*args):
        yield {'type':'token','text':'partial'}
        raise RuntimeError('secret-api-key=123')
    monkeypatch.setattr(main, 'answer', broken)
    response = client.post('/api/chat', json={'question':'Question'})
    assert 'secret-api-key' not in response.text
    assert json.loads(response.text.splitlines()[-1])['type'] == 'error'
    assert not main.session_busy
