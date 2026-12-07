import json
import sqlite3
import time

from fastapi.testclient import TestClient

from src import main, pipeline
from src.main import ChatInput
from src.storage import Store


def test_general_chat_needs_no_sources_and_uses_only_its_history(tmp_path, monkeypatch):
    store = Store(tmp_path)
    sid = store.create_session()
    a = store.create_conversation(sid)['id']
    b = store.create_conversation(sid)['id']
    store.exchange(sid, 'My pet is named Luna.', 'I will remember Luna.', {}, a)
    prompts = []
    def generate(prompt, **kwargs):
        prompts.append((json.loads(prompt), kwargs['system']))
        return iter(['Hello! How can I help?'])
    monkeypatch.setattr(pipeline.llm, 'stream', generate)
    def no_retrieval(*args, **kwargs):
        raise AssertionError('General chat must not retrieve documents')
    monkeypatch.setattr(pipeline, 'search', no_retrieval)
    result = list(pipeline.answer(store, sid, ChatInput(question='Hi', conversation_id=b)))[-1]
    assert result['metrics']['route'] == 'general chat' and result['sources'] == []
    assert prompts[-1][0]['conversation'] == []
    list(pipeline.answer(store, sid, ChatInput(question='What is my pet called?', conversation_id=a)))
    assert 'Luna' in json.dumps(prompts[-1][0]['conversation'])
    assert len(store.history(sid, conversation_id=a)) == 4
    assert len(store.history(sid, conversation_id=b)) == 2


def test_conversation_endpoints_and_access_boundaries(tmp_path, monkeypatch):
    store = Store(tmp_path)
    monkeypatch.setattr(main, 'store', store)
    main.rates.clear()
    client = TestClient(main.app); client.post('/api/session')
    sid = client.cookies['rag_session']
    a = client.post('/api/conversations').json()['id']
    b = client.post('/api/conversations').json()['id']
    monkeypatch.setattr(pipeline.llm, 'stream', lambda *a, **k: iter(['Hello there!']))
    response = client.post('/api/chat', json={'question':'Hi there', 'conversation_id':a})
    assert json.loads(response.text.splitlines()[-1])['type'] == 'done'
    assert len(client.get('/api/history', params={'conversation_id':a}).json()) == 2
    assert client.get('/api/history', params={'conversation_id':b}).json() == []
    assert store.conversation(sid,a)['title'] == 'Hi there'
    assert client.patch('/api/conversations/'+a,json={'title':'Ideas'}).status_code == 200
    assert store.conversation(sid,a)['title'] == 'Ideas'
    other = TestClient(main.app); other.post('/api/session')
    assert other.get('/api/history',params={'conversation_id':a}).status_code == 404
    assert other.post('/api/chat',json={'question':'Hi','conversation_id':a}).status_code == 404
    assert other.patch('/api/conversations/'+a,json={'title':'Attack'}).status_code == 404
    assert other.delete('/api/conversations/'+a).status_code == 404
    assert other.delete('/api/history',params={'conversation_id':a}).status_code == 404
    store.exchange(sid,'Another question','Another answer',{},b)
    assert client.delete('/api/conversations/'+a).status_code == 200
    assert len(store.history(sid,conversation_id=b)) == 2
    assert client.get('/api/history',params={'conversation_id':a}).status_code == 404


def test_old_history_migrates_once_without_loss(tmp_path):
    path = tmp_path / 'workspace.sqlite3'
    with sqlite3.connect(path) as db:
        db.executescript('CREATE TABLE sessions(id TEXT PRIMARY KEY,created REAL); CREATE TABLE messages(id INTEGER PRIMARY KEY,session TEXT,role TEXT,content TEXT,meta TEXT,created REAL);')
        db.execute('INSERT INTO sessions VALUES (?,?)',('legacy',time.time()))
        db.execute('INSERT INTO messages VALUES (1,?,?,?,?,?)',('legacy','user','Keep this message','{}',time.time()))
    store = Store(tmp_path, url='')  # an upgrade of an old local SQLite file
    rows = store.conversations('legacy')
    assert len(rows) == 1 and rows[0]['title'] == 'Previous conversation'
    assert store.history('legacy',conversation_id=rows[0]['id'])[0]['content'] == 'Keep this message'
    reopened = Store(tmp_path, url='')
    assert len(reopened.conversations('legacy')) == 1


def test_clear_only_current_chat_and_persist_across_restart(tmp_path):
    store = Store(tmp_path); sid = store.create_session()
    a = store.create_conversation(sid)['id']; b = store.create_conversation(sid)['id']
    store.exchange(sid,'One','Answer one',{},a);store.exchange(sid,'Two','Answer two',{},b)
    store.clear_chat(sid,a)
    reopened = Store(tmp_path)
    assert reopened.history(sid,conversation_id=a) == []
    assert reopened.history(sid,conversation_id=b)[0]['content'] == 'Two'
