"""Small-corpus hybrid retrieval; no external vector service or pickle loading."""
import math
import threading
from collections import Counter, OrderedDict
from functools import lru_cache

import numpy as np
import regex

from .config import settings

MODEL_LOCK = threading.RLock()
INDEX_LOCK = threading.Lock()
# Per-session in-memory index: vectors and BM25 token counts are rebuilt only
# when that session's chunk set changes, not on every question.
INDEXES = OrderedDict()
MAX_INDEXES = 16


@lru_cache(maxsize=1)
def embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(settings.embedding_model, device=settings.device, trust_remote_code=False)


@lru_cache(maxsize=1)
def reranking_model():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(settings.reranker_model, device=settings.device, trust_remote_code=False)


def embed(texts, query=False):
    with MODEL_LOCK:
        model = embedding_model()
        # E5 requires these prefixes for all languages.
        prefix = ('query: ' if query else 'passage: ') if 'e5' in settings.embedding_model.lower() else ''
        return np.asarray(model.encode([prefix + t for t in texts], normalize_embeddings=True,
                                       batch_size=16, show_progress_bar=False), dtype=np.float32)


def tokens(text):
    # Marks preserve Hindi and other combining scripts; CJK bigrams avoid a
    # whitespace-only BM25 tokenizer making unsegmented text unsearchable.
    text = text.casefold()
    words = regex.findall(r'[\p{L}\p{M}\p{N}]+', text)
    for run in regex.findall(r'[\p{Han}\p{Hiragana}\p{Katakana}\p{Thai}]+', text):
        words.extend(run[i:i+2] for i in range(len(run)-1))
    return words


def bm25_counts(query, counts):
    lengths = [sum(c.values()) for c in counts]
    avg = sum(lengths) / max(1, len(lengths)) or 1
    scores = np.zeros(len(counts))
    for term in set(tokens(query)):
        df = sum(term in c for c in counts)
        if not df:
            continue
        idf = math.log(1 + (len(counts) - df + .5) / (df + .5))
        for i, c in enumerate(counts):
            tf = c[term]
            if tf:
                scores[i] += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * lengths[i] / avg))
    return scores


def bm25(query, documents):
    return bm25_counts(query, [Counter(tokens(d)) for d in documents])


def fuse(rankings):
    scores = Counter()
    for ranking in rankings:
        for position, item in enumerate(ranking):
            scores[item] += 1 / (60 + position + 1)
    return [item for item, _ in scores.most_common()]


def invalidate_index(sid):
    with INDEX_LOCK:
        INDEXES.pop(sid, None)


def session_index(store, sid):
    fingerprint = store.chunk_fingerprint(sid)
    with INDEX_LOCK:
        cached = INDEXES.get(sid)
        if cached and cached['fingerprint'] == fingerprint:
            INDEXES.move_to_end(sid)
            return cached
    rows = store.chunks(sid)
    index = {'fingerprint': fingerprint,
             'rows': [{k: v for k, v in r.items() if k != 'vector'} for r in rows],
             'matrix': np.stack([np.frombuffer(r['vector'], dtype=np.float32) for r in rows]) if rows else None,
             'counts': [Counter(tokens(r['text'])) for r in rows],
             'by_id': {r['id']: i for i, r in enumerate(rows)}}
    with INDEX_LOCK:
        INDEXES[sid] = index
        INDEXES.move_to_end(sid)
        while len(INDEXES) > MAX_INDEXES:
            INDEXES.popitem(last=False)
    return index


def diversify(order, rows, top_k):
    """Keep one source from crowding out others when several are relevant."""
    sources = {rows[i]['source'] for i in order}
    if len(sources) < 2:
        return order[:top_k]
    cap = max(2, math.ceil(top_k / 2))
    picked, used, overflow = [], Counter(), []
    for i in order:
        if used[rows[i]['source']] < cap:
            picked.append(i)
            used[rows[i]['source']] += 1
        else:
            overflow.append(i)
        if len(picked) == top_k:
            return picked
    return (picked + overflow)[:top_k]


NEIGHBOR_CHARS = 350


def neighbors(index, row):
    """Text just before and after a chunk in the same document. Chunk IDs are
    '<source>-<n>' in reading order, so a passage cut mid-explanation gets
    the surrounding sentences as extra context for the answer model."""
    source, _, number = row['id'].rpartition('-')
    if not number.isdigit():
        return '', ''
    def text(n):
        position = index['by_id'].get(f'{source}-{n}')
        return index['rows'][position]['text'] if position is not None else ''
    before, after = text(int(number) - 1), text(int(number) + 1)
    return before[-NEIGHBOR_CHARS:], after[:NEIGHBOR_CHARS]


def search(store, sid, question, selected=None, rerank=True, top_k=6, context=''):
    """Hybrid search. `context` is an optional follow-up rewrite (previous
    question + current one); candidates come from both, so a topic change in
    the follow-up no longer drags retrieval back to the old topic."""
    index = session_index(store, sid)
    positions = [i for i, r in enumerate(index['rows']) if not selected or r['source'] in selected]
    if not positions:
        return [], {'candidates': 0, 'reranked': False}
    rows = [index['rows'][i] for i in positions]
    if any(r['model'] != settings.embedding_model for r in rows):
        raise ValueError('Embedding model changed. Delete and re-upload these documents to rebuild their index.')
    matrix = index['matrix'][positions]
    counts = [index['counts'][i] for i in positions]
    queries = [question] + ([context] if context and context != question else [])
    vectors = embed(queries, query=True)
    rankings, dense = [], None
    for q, vector in zip(queries, vectors, strict=True):
        scores = matrix @ vector
        dense = scores if dense is None else np.maximum(dense, scores)
        lexical = bm25_counts(q, counts)
        rankings += [np.argsort(-scores)[:30].tolist(), [int(i) for i in np.argsort(-lexical)[:30] if lexical[i] > 0]]
    candidates = fuse(rankings)[:20]
    used_rerank = False
    warning = ''
    relevance = {}
    if rerank and candidates:
        try:
            with MODEL_LOCK:
                model = reranking_model()
                best = None
                for q in queries:
                    scores = np.asarray(model.predict([(q, rows[i]['text']) for i in candidates], batch_size=8), dtype=float)
                    best = scores if best is None else np.maximum(best, scores)
            relevance = {i: float(score) for i, score in zip(candidates, best, strict=True)}
            candidates = [i for _, i in sorted(zip(best, candidates, strict=True), key=lambda pair: -pair[0])]
            used_rerank = True
        except (OSError, RuntimeError, ValueError):
            warning = 'Reranker unavailable; using hybrid ranking.'
    result = []
    for i in diversify(candidates, rows, top_k):
        row = {k: v for k, v in rows[i].items() if k != 'model'}
        row['dense_score'] = float(dense[i])
        if i in relevance:
            row['rerank_score'] = relevance[i]
        row['before'], row['after'] = neighbors(index, rows[i])
        result.append(row)
    return result, {'candidates': len(candidates), 'reranked': used_rerank, 'warning': warning,
                    'top_relevance': max(relevance.values()) if relevance else None}
