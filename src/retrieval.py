"""Small-corpus hybrid retrieval; no external vector service or pickle loading."""
import math
import threading
from collections import Counter
from functools import lru_cache

import numpy as np
import regex

from .config import settings

MODEL_LOCK = threading.RLock()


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


def bm25(query, documents):
    counts = [Counter(tokens(d)) for d in documents]
    lengths = [sum(c.values()) for c in counts]
    avg = sum(lengths) / max(1, len(lengths)) or 1
    scores = np.zeros(len(documents))
    for term in set(tokens(query)):
        df = sum(term in c for c in counts)
        idf = math.log(1 + (len(counts) - df + .5) / (df + .5))
        for i, c in enumerate(counts):
            tf = c[term]
            scores[i] += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * lengths[i] / avg))
    return scores


def fuse(rankings):
    scores = Counter()
    for ranking in rankings:
        for position, item in enumerate(ranking):
            scores[item] += 1 / (60 + position + 1)
    return [item for item, _ in scores.most_common()]


def search(store, sid, question, selected=None, rerank=True, top_k=6):
    rows = store.chunks(sid, selected)
    if not rows:
        return [], {'candidates': 0, 'reranked': False}
    if any(r['model'] != settings.embedding_model for r in rows):
        raise ValueError('Embedding model changed. Delete and re-upload these documents to rebuild their index.')
    matrix = np.stack([np.frombuffer(r['vector'], dtype=np.float32) for r in rows])
    dense = matrix @ embed([question], query=True)[0]
    lexical = bm25(question, [r['text'] for r in rows])
    ranks = [np.argsort(-dense)[:30].tolist(), [int(i) for i in np.argsort(-lexical)[:30] if lexical[i] > 0]]
    candidates = fuse(ranks)[:20]
    used_rerank = False
    warning = ''
    if rerank and candidates:
        try:
            with MODEL_LOCK:
                scores = reranking_model().predict([(question, rows[i]['text']) for i in candidates], batch_size=8)
            candidates = [i for _, i in sorted(zip(scores, candidates), reverse=True)]
            used_rerank = True
        except (OSError, RuntimeError, ValueError):
            warning = 'Reranker unavailable; using hybrid ranking.'
    result = []
    for i in candidates[:top_k]:
        row = {k: v for k, v in rows[i].items() if k not in ('vector', 'model')}
        row['dense_score'] = float(dense[i])
        result.append(row)
    return result, {'candidates': len(candidates), 'reranked': used_rerank, 'warning': warning}
