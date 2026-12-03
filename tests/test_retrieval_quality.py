import hashlib

import numpy as np
import pytest

from src import llm, pipeline, retrieval
from src.config import settings
from src.main import ChatInput
from src.storage import Store


def fake_embed(texts, query=False):
    # Deterministic bag-of-words vectors so tests need no model download.
    out = np.zeros((len(texts), 64), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in retrieval.tokens(text):
            out[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % 64] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, 'embed', fake_embed)
    retrieval.INDEXES.clear()
    store = Store(tmp_path)
    sid = store.create_session()
    def add(name, texts):
        source, _ = store.add_source(sid, name, 'text', name)
        store.save_chunks(sid, source, [{'page': 1, 'text': t} for t in texts], fake_embed(texts), settings.embedding_model, 500)
        return source
    return store, sid, add


def test_index_is_cached_and_rebuilt_when_chunks_change(corpus, monkeypatch):
    store, sid, add = corpus
    add('a.txt', ['Sentinel-2 has 13 spectral bands.'])
    loads = []
    original = store.chunks
    monkeypatch.setattr(store, 'chunks', lambda *a, **k: loads.append(1) or original(*a, **k))
    retrieval.search(store, sid, 'spectral bands', rerank=False)
    retrieval.search(store, sid, 'Sentinel', rerank=False)
    assert len(loads) == 1
    add('b.txt', ['Tokyo is the capital of Japan.'])
    rows, _ = retrieval.search(store, sid, 'capital of Japan', rerank=False)
    assert len(loads) == 2 and rows[0]['name'] == 'b.txt'
    pipeline.invalidate(sid)
    retrieval.search(store, sid, 'capital', rerank=False)
    assert len(loads) == 3


def test_follow_up_topic_change_still_finds_the_new_topic(corpus):
    store, sid, add = corpus
    add('satellite.txt', ['Sentinel-2 has 13 spectral bands and a five day revisit.'])
    add('japan.txt', ['Tokyo is the capital of Japan.'])
    context = 'How many bands does Sentinel-2 have?\nWhat is the capital of Japan?'
    rows, _ = retrieval.search(store, sid, 'What is the capital of Japan?', rerank=False, top_k=1, context=context)
    assert rows[0]['name'] == 'japan.txt'
    # Pronoun follow-up: the context query still brings back the earlier topic.
    rows, _ = retrieval.search(store, sid, 'And its revisit?', rerank=False, top_k=1,
                               context='How many bands does Sentinel-2 have?\nAnd its revisit?')
    assert rows[0]['name'] == 'satellite.txt'


def test_pipeline_passes_raw_question_and_context_separately(tmp_path, monkeypatch):
    store = Store(tmp_path); sid = store.create_session()
    cid = store.default_conversation(sid)
    store.exchange(sid, 'How many bands does Sentinel-2 have?', '13 [S1]', {}, cid)
    calls = []
    def fake_search(store, sid, q, selected, rerank, top_k, context=''):
        calls.append((q, context))
        return [{'id': 'x', 'source': 's', 'name': 'n', 'kind': 'text', 'page': 1, 'url': '', 'text': 'Tokyo'}], {}
    monkeypatch.setattr(pipeline, 'search', fake_search)
    monkeypatch.setattr(pipeline.llm, 'stream', lambda *a, **k: iter(['Tokyo [S1]']))
    list(pipeline.answer(store, sid, ChatInput(mode='fast', question='Capital of Japan?', conversation_id=cid)))
    assert calls == [('Capital of Japan?', 'How many bands does Sentinel-2 have?\nCapital of Japan?')]


def test_one_source_cannot_crowd_out_others(corpus):
    store, sid, add = corpus
    add('big.txt', [f'Solar panels convert sunlight, note {i}.' for i in range(8)])
    add('small.txt', ['Solar panels need batteries at night.'])
    rows, _ = retrieval.search(store, sid, 'solar panels', rerank=False, top_k=6)
    names = [r['name'] for r in rows]
    assert 'small.txt' in names and names.count('big.txt') <= 5
    assert retrieval.diversify([0, 1, 2], [{'source': 'a'}] * 3, 2) == [0, 1]


def test_transient_errors_retry_only_before_first_token(monkeypatch):
    monkeypatch.setattr(llm.time, 'sleep', lambda s: None)
    attempts = []
    def flaky(*args):
        attempts.append(1)
        if len(attempts) < 3:
            raise RuntimeError('503 UNAVAILABLE')
        yield 'ok'
    monkeypatch.setattr(llm, '_stream_once', flaky)
    assert ''.join(llm.stream('q')) == 'ok' and len(attempts) == 3

    attempts.clear()
    def partial(*args):
        attempts.append(1)
        yield 'half'
        raise RuntimeError('503')
    monkeypatch.setattr(llm, '_stream_once', partial)
    with pytest.raises(RuntimeError):
        list(llm.stream('q'))
    assert len(attempts) == 1

    attempts.clear()
    def denied(*args):
        attempts.append(1)
        raise RuntimeError('401 api_key invalid')
        yield
    monkeypatch.setattr(llm, '_stream_once', denied)
    with pytest.raises(RuntimeError):
        llm.complete('q')
    assert len(attempts) == 1


@pytest.mark.parametrize('raw, expected, cited', [
    ('A [S1; S2].', 'A [S1] [S2].', {'S1', 'S2'}),
    ('A [S1-S3].', 'A [S1] [S2] [S3].', {'S1', 'S2', 'S3'}),
    ('A [S2–S3].', 'A [S2] [S3].', {'S2', 'S3'}),
    ('A [S1][S3].', 'A [S1][S3].', {'S1', 'S3'}),
])
def test_more_citation_styles_are_validated(raw, expected, cited):
    text, found, invalid = pipeline.normalize_citations(raw, {'S1', 'S2', 'S3'})
    assert text == expected and found == cited and not invalid
