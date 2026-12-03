import json
import socket
from types import SimpleNamespace

import numpy as np
import pytest

from src.ingestion import split_text
from src.retrieval import bm25, fuse, tokens
from src.storage import Store
from src.web_fetch import PageParser, public_target


def test_chunks_preserve_text_and_validate_overlap():
    text = 'भारत की राजधानी नई दिल्ली है। ' * 100
    pieces = list(split_text(text, 100, 20))
    assert len(pieces) > 20
    assert all(0 < len(p) <= 100 for p in pieces)
    with pytest.raises(ValueError):
        list(split_text('abc', 20, 21))


def test_hybrid_ranking_and_multilingual_tokens():
    assert 'दिल्ली' in tokens('नई दिल्ली भारत')
    assert '東京' in tokens('東京都です')
    assert bm25('Sentinel 13 bands', ['MODIS satellite daily', 'Sentinel has 13 bands']).argmax() == 1
    assert fuse([[0, 1], [1, 2]])[0] == 1


def test_grouped_citations_validate_every_reference():
    from src.pipeline import normalize_citations
    text, cited, invalid = normalize_citations('Fact [S1, S2, S99].', {'S1','S2'})
    assert cited == {'S1','S2'} and invalid == {'S99'}
    assert text == 'Fact [S1] [S2] [unverified citation].'


@pytest.mark.parametrize('address', ['127.0.0.1', '10.1.2.3', '169.254.169.254', '::1', '192.168.1.1', '0.0.0.0'])
def test_private_addresses_blocked(monkeypatch, address):
    monkeypatch.setattr(socket, 'getaddrinfo', lambda *a, **k: [(None, None, None, None, (address, 80))])
    with pytest.raises(ValueError):
        public_target('http://example.com')


def test_web_parser_removes_script_and_navigation():
    p = PageParser()
    p.feed('<nav>menu</nav><h1>Evidence</h1><script>steal()</script><p>Grounded facts</p>')
    assert 'Grounded facts' in ''.join(p.parts)
    assert 'steal' not in ''.join(p.parts)
    assert 'menu' not in ''.join(p.parts)


def test_storage_isolation_dedup_and_delete(tmp_path):
    store = Store(tmp_path)
    a, b = store.create_session(), store.create_session()
    source, fresh = store.add_source(a, 'a.txt', 'text', 'hash')
    assert fresh
    assert store.add_source(a, 'copy.txt', 'text', 'hash') == (source, False)
    assert store.add_source(b, 'a.txt', 'text', 'hash')[1]
    store.save_chunks(a, source, [{'text':'private text', 'page':1}], np.array([[1., 0.]]), 'test', 10)
    assert len(store.chunks(a)) == 1
    assert store.chunks(b) == []
    assert store.source(b, source) is None
    store.exchange(a, 'Question', 'Answer', {'sources': []})
    store.delete_source(a, source)
    assert len(store.history(a)) == 2 and store.chunks(a) == []


def test_daily_quota_is_persistent(tmp_path):
    store = Store(tmp_path)
    store.model_call(1)
    with pytest.raises(ValueError):
        Store(tmp_path).model_call(1)


def test_failed_ingestion_is_observable(tmp_path, monkeypatch):
    from src.ingestion import ingest
    store = Store(tmp_path)
    sid = store.create_session()
    source, _ = store.add_source(sid, 'empty.txt', 'text', 'empty')
    file = tmp_path / 'empty.txt'
    file.write_text('  ')
    ingest(store, sid, source, file)
    result = store.source(sid, source)
    assert result['status'] == 'error'
    assert 'no readable text' in result['error']


def test_stream_citations_and_memory(tmp_path, monkeypatch):
    from src import pipeline
    from src.main import ChatInput
    store = Store(tmp_path)
    sid = store.create_session()
    row = {'id':'doc-1', 'source':'doc', 'name':'test.txt', 'kind':'text', 'page':1, 'url':'', 'text':'Earth orbits the Sun.'}
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: ([row], {'reranked':True}))
    monkeypatch.setattr(pipeline.llm, 'stream', lambda *a, **k: iter(['Earth orbits ', 'the Sun [S1]. Invalid [S99].']))
    events = list(pipeline.answer(store, sid, ChatInput(mode='fast', question='What does Earth orbit?')))
    result = events[-1]
    assert result['type'] == 'done'
    assert '[S99]' not in result['answer']
    assert result['sources'][0]['citation'] == 'S1'
    assert len(store.history(sid)) == 2
    assert result['metrics']['first_token_ms'] is not None


def test_partial_stream_is_not_retried_or_persisted(tmp_path, monkeypatch):
    from src import pipeline
    from src.main import ChatInput
    store = Store(tmp_path); sid = store.create_session()
    row = {'id':'doc-1', 'source':'doc', 'name':'test', 'kind':'text', 'page':1, 'url':'', 'text':'Evidence'}
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: ([row], {}))
    calls = []
    def broken(*args, **kwargs):
        calls.append(1)
        yield 'Partial'
        raise RuntimeError('429')
    monkeypatch.setattr(pipeline.llm, 'stream', broken)
    with pytest.raises(RuntimeError):
        list(pipeline.answer(store, sid, ChatInput(mode='fast', question='Question')))
    assert len(calls) == 1
    assert store.history(sid) == []


def test_exact_repeat_cache_is_session_scoped(tmp_path, monkeypatch):
    from src import pipeline
    from src.main import ChatInput
    store = Store(tmp_path); sid = store.create_session()
    row = {'id':'doc-1','source':'doc','name':'test','kind':'text','page':1,'url':'','text':'Fact'}
    calls = []
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: ([row], {}))
    def generate(*a, **k):
        calls.append(1)
        return iter(['Fact [S1]'])
    monkeypatch.setattr(pipeline.llm, 'stream', generate)
    request = ChatInput(mode='fast', question='Question')
    list(pipeline.answer(store, sid, request))
    second = list(pipeline.answer(store, sid, request))[-1]
    assert second['metrics']['cached'] is True and len(calls) == 1
    other = store.create_session()
    list(pipeline.answer(store, other, request))
    assert len(calls) == 2


def test_research_planner_cannot_select_other_users_sources(tmp_path, monkeypatch):
    from src import pipeline
    from src.main import ChatInput
    store = Store(tmp_path); sid = store.create_session()
    source, _ = store.add_source(sid, 'a.txt', 'text', 'hash')
    store.status(source, 'ready')
    monkeypatch.setattr(pipeline.llm, 'complete', lambda *a, **k: json.dumps({'queries':['a','b'], 'source_ids':['foreign-id']}))
    selections = []
    row = {'id':'doc-1','source':source,'name':'a.txt','kind':'text','page':1,'url':'','text':'Fact'}
    def fake_search(store, sid, q, selected, *args):
        selections.append(selected)
        return [row], {}
    monkeypatch.setattr(pipeline, 'search', fake_search)
    monkeypatch.setattr(pipeline.llm, 'stream', lambda *a, **k: iter(['Fact [S1]']))
    list(pipeline.answer(store, sid, ChatInput(question='Compare', mode='research', source_ids=[source])))
    assert selections == [[source], [source]]
