"""Realistic retrieval benchmark and relevance-threshold calibration (local models, no AI quota).

    python -m scripts.evaluate_v2              # chunk headers on (as ingestion does)
    python -m scripts.evaluate_v2 --no-headers # ablation: embed raw chunk text

Uses evaluation/dataset_v2.json: multi-page documents with near-duplicate
distractors, multilingual and cross-lingual questions, unanswerable questions
and follow-ups. A hit means the expected (document, page) is in the top 3.
Writes evaluation/results_v2.json (or results_v2_no_headers.json).
"""
import argparse
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

from src.config import settings
from src.ingestion import embedding_text, make_chunks
from src.retrieval import embed, reranking_model, search
from src.storage import Store


def load(store, sid, documents, headers):
    for name, pages in documents.items():
        kind = 'pdf' if name.endswith('.pdf') else 'text'
        source, _ = store.add_source(sid, name, kind, name)
        chunks = make_chunks([(i + 1, text) for i, text in enumerate(pages)])
        texts = [embedding_text(name, c, kind) if headers else c['text'] for c in chunks]
        store.save_chunks(sid, source, chunks, embed(texts), settings.embedding_model, 5000)


def score(rows, expected):
    expected = {tuple(e) for e in expected}
    hits = [(r['name'], r['page']) in expected for r in rows]
    first = next((i + 1 for i, hit in enumerate(hits) if hit), None)
    return {'hit_at_3': bool(first), 'mrr': 1 / first if first else 0.0,
            'retrieved': [f"{r['name']} p{r['page']}" for r in rows]}


def sweep(answerable, unanswerable):
    """For each cutoff: share of answerable questions wrongly refused and of
    unanswerable questions correctly refused."""
    values = sorted({round(v, 1) for v in answerable + unanswerable})
    table = []
    for t in [round(x * 0.5, 1) for x in range(-24, 13)] + values:
        false_refusal = sum(v < t for v in answerable) / len(answerable)
        caught = sum(v < t for v in unanswerable) / len(unanswerable)
        table.append({'threshold': t, 'false_refusal': round(false_refusal, 3), 'unanswerable_caught': round(caught, 3)})
    table = sorted({row['threshold']: row for row in table}.values(), key=lambda r: r['threshold'])
    # Safest useful cutoff: never refuse an answerable question, catch as many others as possible.
    safe = max((r for r in table if r['false_refusal'] == 0), key=lambda r: (r['unanswerable_caught'], -r['threshold']))
    return table, safe


def run(headers=True):
    data = json.loads(Path('evaluation/dataset_v2.json').read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp), url='')  # never the live DATABASE_URL
        sid = store.create_session()
        load(store, sid, data['documents'], headers)
        reranking_model().predict([('warm', 'warm up')])
        embed(['warm'], query=True)
        report = {'embedding_model': settings.embedding_model, 'reranker': settings.reranker_model,
                  'chunk_headers': headers, 'chunks': sum(1 for _ in store.chunks(sid))}
        for rerank in (False, True):
            label = 'reranked' if rerank else 'hybrid'
            results, timings = [], []
            for sample in data['questions']:
                started = time.perf_counter()
                rows, _ = search(store, sid, sample['question'], rerank=rerank, top_k=3)
                timings.append((time.perf_counter() - started) * 1000)
                results.append({'question': sample['question'], 'language': sample['language'], **score(rows, sample['sources']),
                                'top_relevance': max((r.get('rerank_score', -99) for r in rows), default=None) if rerank else None})
            follow = []
            for sample in data['followups']:
                context = sample['history'] + '\n' + sample['question']
                rows, _ = search(store, sid, sample['question'], rerank=rerank, top_k=3, context=context)
                follow.append({'question': sample['question'], 'history': sample['history'], **score(rows, sample['sources']),
                               'top_relevance': max((r.get('rerank_score', -99) for r in rows), default=None) if rerank else None})
            report[label] = {
                'hit_at_3': round(statistics.mean(r['hit_at_3'] for r in results), 3),
                'mrr': round(statistics.mean(r['mrr'] for r in results), 3),
                'followup_hit_at_3': round(statistics.mean(r['hit_at_3'] for r in follow), 3),
                'median_ms': round(statistics.median(timings), 1),
                'misses': [r for r in results + follow if not r['hit_at_3']],
                'results': results, 'followups': follow,
            }
        unanswerable = []
        for sample in data['unanswerable']:
            rows, _ = search(store, sid, sample['question'], rerank=True, top_k=3)
            unanswerable.append({**sample, 'top_relevance': max(r['rerank_score'] for r in rows),
                                 'retrieved': [f"{r['name']} p{r['page']}" for r in rows]})
        answerable = [r['top_relevance'] for r in report['reranked']['results'] + report['reranked']['followups']]
        table, safe = sweep(answerable, [u['top_relevance'] for u in unanswerable])
        by_type = {}
        for kind in ('off-topic', 'adjacent'):
            values = [u['top_relevance'] for u in unanswerable if u['type'] == kind]
            by_type[kind] = {'max': round(max(values), 2), 'min': round(min(values), 2),
                             'caught_at_safe': round(sum(v < safe['threshold'] for v in values) / len(values), 3)}
        report['threshold'] = {
            'answerable_min': round(min(answerable), 2), 'answerable_p05': round(sorted(answerable)[math.floor(.05 * len(answerable))], 2),
            'unanswerable_by_type': by_type, 'safe_cutoff': safe, 'sweep': table, 'unanswerable': unanswerable,
        }
    name = 'results_v2.json' if headers else 'results_v2_no_headers.json'
    Path('evaluation', name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {k: {m: v for m, v in report[k].items() if m not in ('results', 'followups', 'misses')} for k in ('hybrid', 'reranked')}
    print(json.dumps({'chunk_headers': headers, 'chunks': report['chunks'], **summary,
                      'misses_reranked': [(m['question'], m['retrieved']) for m in report['reranked']['misses']],
                      'answerable_min': report['threshold']['answerable_min'],
                      'unanswerable': by_type, 'safe_cutoff': safe}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-headers', action='store_true')
    run(headers=not parser.parse_args().no_headers)
