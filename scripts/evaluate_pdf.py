"""PDF conversion benchmark: does Markdown conversion (pymupdf4llm) find answers
as well as plain text extraction? Local models only, no AI quota.

    python -m scripts.evaluate_pdf

Renders every document in evaluation/dataset_v2.json as a real multi-page PDF,
extracts pages both ways (as ingestion does, and with plain get_text), indexes
each in a throwaway local store and scores the same questions (hit@3, MRR,
reranked). Writes evaluation/results_pdf.json.
"""
import json
import statistics
import tempfile
import textwrap
from pathlib import Path

import fitz

from scripts.evaluate_v2 import score
from src import markdown_convert
from src.config import settings
from src.ingestion import embedding_text, make_chunks
from src.retrieval import embed, search
from src.storage import Store


def render(pages, path):
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        y = 72
        for paragraph in text.split('\n'):
            for line in textwrap.wrap(paragraph, 90) or ['']:
                page.insert_text((72, y), line, fontsize=10)
                y += 14
    doc.save(path)


def extract(path, markdown):
    with fitz.open(path) as doc:
        converted = (markdown_convert.pdf_pages(doc) or {}) if markdown else {}
        return [(i + 1, converted.get(i + 1) or page.get_text('text')) for i, page in enumerate(doc)]


def run(markdown, data, folder):
    store = Store(folder / ('md' if markdown else 'plain'), url='')  # never the live DATABASE_URL
    sid = store.create_session()
    characters = 0
    for name, pages in data['documents'].items():
        pdf = folder / name.replace('/', '_')
        if not pdf.suffix == '.pdf':
            pdf = pdf.with_suffix('.pdf')
        if not pdf.exists():
            render(pages, pdf)
        extracted = extract(pdf, markdown)
        characters += sum(len(text) for _, text in extracted)
        source, _ = store.add_source(sid, name, 'pdf', name)
        chunks = make_chunks(extracted)
        store.save_chunks(sid, source, chunks, embed([embedding_text(name, c, 'pdf') for c in chunks]),
                          settings.embedding_model, 5000)
    results = [score(search(store, sid, q['question'], rerank=True, top_k=3)[0], q['sources']) for q in data['questions']]
    return {'hit_at_3': round(statistics.mean(r['hit_at_3'] for r in results), 3),
            'mrr': round(statistics.mean(r['mrr'] for r in results), 3),
            'characters_indexed': characters,
            'misses': [q['question'] for q, r in zip(data['questions'], results, strict=True) if not r['hit_at_3']]}


def main():
    data = json.loads(Path('evaluation/dataset_v2.json').read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory() as tmp:
        report = {'markdown': run(True, data, Path(tmp)), 'plain_text': run(False, data, Path(tmp)),
                  'questions': len(data['questions'])}
    Path('evaluation/results_pdf.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
