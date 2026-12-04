"""Threads: side discussions anchored to one message of a chat."""
import json

import pytest
from fastapi.testclient import TestClient

from src import main, pipeline
from src.main import ChatInput
from src.storage import Store


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'store', Store(tmp_path))
    main.rates.clear()
    client = TestClient(main.app)
    assert client.post('/api/session').status_code == 200
    return client


def chat_with_history(client):
    sid = client.cookies['rag_session']
    cid = main.store.create_conversation(sid)['id']
    main.store.exchange(sid, 'Plan a trip to Japan', 'Visit Tokyo, then Kyoto. Take the Shinkansen.', {}, cid)
    main.store.exchange(sid, 'What about food?', 'Try ramen and sushi.', {}, cid)
    return sid, cid, main.store.history(sid, conversation_id=cid)


def test_thread_is_created_from_a_message_and_kept_out_of_the_sidebar(client):
    sid, cid, history = chat_with_history(client)
    anchor = history[1]
    assert anchor['role'] == 'assistant' and isinstance(anchor['id'], int)
    response = client.post(f'/api/conversations/{cid}/threads', json={'message_id': anchor['id'], 'quote': 'Take the Shinkansen.'})
    assert response.status_code == 201
    thread = response.json()
    assert thread['parent'] == cid and thread['anchor'] == anchor['id'] and thread['title'].startswith('Thread · Take the Shinkansen')
    listed = client.get('/api/conversations').json()
    assert [c['id'] for c in listed] == [cid] and listed[0]['threads'] == 1
    threads = client.get(f'/api/conversations/{cid}/threads').json()
    assert threads[0]['id'] == thread['id'] and threads[0]['replies'] == 0 and threads[0]['quote'] == 'Take the Shinkansen.'
    # History, rename and delete work on a thread like on any chat.
    assert client.get('/api/history', params={'conversation_id': thread['id']}).json() == []


def test_thread_context_stops_at_the_anchor_message(client):
    sid, cid, history = chat_with_history(client)
    thread = main.store.create_thread(sid, cid, history[1]['id'])
    context = main.store.thread_context(sid, thread['id'])
    assert context['focus'].startswith('Visit Tokyo') and not context['quoted']
    assert [m['content'] for m in context['parent_conversation']] == ['Plan a trip to Japan', history[1]['content']]
    assert main.store.thread_context(sid, cid) is None


def test_answers_in_a_thread_see_the_focus_and_stay_in_the_thread(client, monkeypatch):
    sid, cid, history = chat_with_history(client)
    thread = main.store.create_thread(sid, cid, history[1]['id'], 'Take the Shinkansen.')
    prompts = []
    monkeypatch.setattr(pipeline.llm, 'stream', lambda prompt, **k: prompts.append(prompt) or iter(['A rail pass helps.']))
    done = list(pipeline.answer(main.store, sid, ChatInput(question='Is it expensive?', conversation_id=thread['id'])))[-1]
    assert done['type'] == 'done'
    sent = json.loads(prompts[0])
    assert sent['thread']['focus'] == 'Take the Shinkansen.' and sent['thread']['quoted_excerpt'] is True
    assert sent['thread']['parent_conversation'][-1]['content'].startswith('Visit Tokyo')
    assert [m['content'] for m in main.store.history(sid, conversation_id=thread['id'])] == ['Is it expensive?', 'A rail pass helps.']
    assert len(main.store.history(sid, conversation_id=cid)) == 4  # parent chat unchanged
    assert main.store.threads(sid, cid)[0]['replies'] == 1


def test_document_mode_threads_search_with_the_quoted_point(client, monkeypatch):
    sid, cid, history = chat_with_history(client)
    thread = main.store.create_thread(sid, cid, history[1]['id'], 'Take the Shinkansen.')
    calls = []
    row = {'id': 'd-1', 'source': 'd', 'name': 'guide.txt', 'kind': 'text', 'page': 1, 'url': '', 'text': 'Rail passes cost 50,000 yen.'}
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: calls.append(k.get('context', '')) or ([row], {'reranked': False}))
    monkeypatch.setattr(pipeline.llm, 'stream', lambda *a, **k: iter(['About 50,000 yen [S1].']))
    list(pipeline.answer(main.store, sid, ChatInput(mode='fast', question='How much?', conversation_id=thread['id'])))
    assert calls[0].startswith('Take the Shinkansen.') and calls[0].endswith('How much?')
    # The parent question gives a short quote its topic.
    assert 'Plan a trip to Japan' in calls[0]


def test_threads_are_isolated_validated_and_not_nested(client):
    sid, cid, history = chat_with_history(client)
    other = TestClient(main.app)
    other.post('/api/session')
    assert other.post(f'/api/conversations/{cid}/threads', json={'message_id': history[1]['id']}).status_code == 404
    assert other.get(f'/api/conversations/{cid}/threads').status_code == 404
    second = main.store.create_conversation(sid)['id']
    # A message ID from a different chat is refused.
    assert client.post(f'/api/conversations/{second}/threads', json={'message_id': history[1]['id']}).status_code == 404
    thread = client.post(f'/api/conversations/{cid}/threads', json={'message_id': history[1]['id']}).json()
    main.store.exchange(sid, 'q', 'a', {}, thread['id'])
    inner = main.store.history(sid, conversation_id=thread['id'])[0]['id']
    response = client.post(f"/api/conversations/{thread['id']}/threads", json={'message_id': inner})
    assert response.status_code == 400 and 'nested' in response.json()['detail']


def test_deleting_or_clearing_a_chat_removes_its_threads(client):
    sid, cid, history = chat_with_history(client)
    thread = main.store.create_thread(sid, cid, history[1]['id'])
    main.store.exchange(sid, 'q', 'a', {}, thread['id'])
    assert client.delete('/api/history', params={'conversation_id': cid}).status_code == 200
    assert main.store.conversation(sid, thread['id']) is None
    sid, cid, history = chat_with_history(client)
    thread = main.store.create_thread(sid, cid, history[1]['id'])
    assert client.delete(f'/api/conversations/{cid}').status_code == 200
    assert main.store.conversation(sid, thread['id']) is None
    assert main.store.history(sid, conversation_id=thread['id']) == []


def test_done_event_carries_the_new_message_ids(client, monkeypatch):
    sid = client.cookies['rag_session']
    monkeypatch.setattr(pipeline.llm, 'stream', lambda *a, **k: iter(['Hello!']))
    done = list(pipeline.answer(main.store, sid, ChatInput(question='Hi')))[-1]
    history = main.store.history(sid)
    assert done['message_ids'] == {'user': history[0]['id'], 'assistant': history[1]['id']}


def test_thread_titles_are_plain_text_not_markdown(client):
    sid = client.cookies['rag_session']
    cid = main.store.create_conversation(sid)['id']
    main.store.exchange(sid, 'q', '### Summary\nThe **X100** lasts *two years* [S1].', {}, cid)
    anchor = main.store.history(sid, conversation_id=cid)[1]['id']
    assert main.store.create_thread(sid, cid, anchor)['title'] == 'Thread · Summary The X100 lasts two years.'
