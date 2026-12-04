"""Chunking, Office ingestion, PDF highlights, relevance gate, rate limits and stream cleanup."""
import dataclasses
import io
import json
import zipfile

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src import guards, ingestion, main, office, pipeline
from src.main import ChatInput
from src.storage import Store


def fake_embed(texts, query=False):
    vectors = np.zeros((len(texts), 8), dtype=np.float32)
    for i, text in enumerate(texts):
        for word in text.lower().split():
            vectors[i, hash(word.strip('.,?')) % 8] += 1
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(norms == 0, 1, norms)


# --- Chunking -------------------------------------------------------------------

def test_chunks_end_on_sentences_and_respect_headings():
    text = ('# Setup\n' + 'Install the package first. Then configure the server carefully. ' * 12 +
            '\n## Usage\n' + 'Call the search endpoint. It returns cited passages. ' * 12)
    chunks = ingestion.make_chunks([(3, text)], size=300, overlap=60)
    assert {c['section'] for c in chunks} == {'Setup', 'Setup > Usage'}
    assert all(c['page'] == 3 for c in chunks)
    # Never cut mid-sentence when a sentence boundary exists in the window.
    assert all(c['text'].rstrip().endswith('.') for c in chunks)
    # No chunk mixes the two sections.
    assert not any('Install' in c['text'] and 'endpoint' in c['text'] for c in chunks)


def test_embedding_text_carries_document_page_and_section():
    chunk = {'page': 4, 'section': 'Warranty', 'text': 'It lasts two years.'}
    assert ingestion.embedding_text('router.pdf', chunk, 'pdf') == 'router.pdf · page 4 · Warranty\nIt lasts two years.'
    assert 'slide 4' in ingestion.embedding_text('deck.pptx', chunk, 'pptx')


# --- Office formats --------------------------------------------------------------

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def office_file(path, members):
    with zipfile.ZipFile(path, 'w') as archive:
        for name, body in members.items():
            archive.writestr(name, body)
    return path


def test_docx_headings_tables_and_page_breaks(tmp_path):
    body = (f'<w:document {W}><w:body>'
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Leave rules</w:t></w:r></w:p>'
            '<w:p><w:r><w:t>Staff get 24 days.</w:t></w:r></w:p>'
            '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Type</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Days</w:t></w:r></w:p></w:tc></w:tr>'
            '<w:tr><w:tc><w:p><w:r><w:t>Sick</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>12</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'
            '<w:p><w:r><w:br w:type="page"/><w:t>Second page text.</w:t></w:r></w:p>'
            '</w:body></w:document>')
    pages = office.docx_pages(office_file(tmp_path / 'a.docx', {'word/document.xml': body}))
    assert pages[0] == (1, '# Leave rules\nStaff get 24 days.\nType | Days\nSick | 12')
    assert pages[1] == (2, 'Second page text.')


def test_pptx_slides_keep_slide_numbers(tmp_path):
    slide = '<p:sld xmlns:p="p" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:p><a:r><a:t>{}</a:t></a:r></a:p></p:sld>'
    path = office_file(tmp_path / 'd.pptx', {'ppt/slides/slide2.xml': slide.format('Roadmap'),
                                             'ppt/slides/slide10.xml': slide.format('Budget'),
                                             'ppt/slides/slide1.xml': slide.format('Title')})
    assert office.pptx_pages(path) == [(1, 'Title'), (2, 'Roadmap'), (10, 'Budget')]


def test_xlsx_and_csv_rows_keep_their_headers(tmp_path):
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    rel = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    path = office_file(tmp_path / 's.xlsx', {
        'xl/workbook.xml': f'<workbook {ns} {rel}><sheets><sheet name="Sales" sheetId="1" r:id="rId1"/></sheets></workbook>',
        'xl/_rels/workbook.xml.rels': '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                                      '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>',
        'xl/sharedStrings.xml': f'<sst {ns}><si><t>Region</t></si><si><t>Units</t></si><si><t>North</t></si></sst>',
        'xl/worksheets/sheet1.xml': f'<worksheet {ns}><sheetData>'
            '<row r="1"><c r="A1" t="s"><v>0</v></c><c r="B1" t="s"><v>1</v></c></row>'
            '<row r="2"><c r="A2" t="s"><v>2</v></c><c r="B2"><v>120</v></c></row></sheetData></worksheet>'})
    assert office.xlsx_pages(path) == [(1, '# Sheet: Sales\nRegion | Units\nRegion: North; Units: 120')]
    assert office.csv_pages(b'city;temp\nPune;31\n') == [(1, 'city | temp\ncity: Pune; temp: 31')]


def test_zip_bombs_and_broken_files_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(office, 'MAX_UNCOMPRESSED', 1000)
    path = office_file(tmp_path / 'big.docx', {'word/document.xml': 'x' * 5000})
    with pytest.raises(ValueError, match='expands'):
        office.docx_pages(path)
    (tmp_path / 'bad.docx').write_bytes(b'not a zip')
    with pytest.raises(ValueError, match='damaged'):
        office.docx_pages(tmp_path / 'bad.docx')


# --- API: uploads, highlights, isolation -------------------------------------------

def run_now(sid, source, path=None, url='', visual=False):
    """Process an upload inline; like the real queue, free the processing slot."""
    try:
        ingestion.ingest(main.store, sid, source, path, url, visual)
    finally:
        main.work_slots.release()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'store', Store(tmp_path))
    monkeypatch.setattr(ingestion, 'embed', fake_embed)
    monkeypatch.setattr(main, 'enqueue', run_now)
    main.rates.clear()
    client = TestClient(main.app)
    assert client.post('/api/session').status_code == 200
    return client


def sample_pdf():
    import pymupdf as fitz
    doc = fitz.open()
    for text in ('Cover page.', 'The warranty lasts two years from purchase.\nClaims need the serial number.'):
        doc.new_page().insert_text((72, 72), text)
    return doc.tobytes()


def test_docx_upload_is_indexed_and_served_as_download(client):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as archive:
        archive.writestr('word/document.xml', f'<w:document {W}><w:body><w:p><w:r><w:t>Refunds take 5 days.</w:t></w:r></w:p></w:body></w:document>')
    response = client.post('/api/upload', files={'file': ('policy.docx', buffer.getvalue())})
    assert response.status_code == 202
    source = client.get('/api/sources').json()[0]
    assert source['status'] == 'ready' and source['kind'] == 'docx' and source['chunks'] == 1
    served = client.get(f"/api/sources/{source['id']}/file")
    assert served.headers['content-disposition'].startswith('attachment')


def test_pdf_highlight_marks_the_cited_passage_and_is_session_scoped(client):
    assert client.post('/api/upload', files={'file': ('manual.pdf', sample_pdf())}).status_code == 202
    source = client.get('/api/sources').json()[0]
    sid = client.cookies['rag_session']
    chunk = next(c for c in main.store.chunks(sid) if c['page'] == 2)
    response = client.get(f"/api/sources/{source['id']}/highlight", params={'chunk': chunk['id']})
    assert response.status_code == 200 and response.content[:8] == b'\x89PNG\r\n\x1a\n'
    assert int(response.headers['x-highlight-matches']) >= 2
    other = TestClient(main.app)
    other.post('/api/session')
    assert other.get(f"/api/sources/{source['id']}/highlight", params={'chunk': chunk['id']}).status_code == 404
    assert client.get(f"/api/sources/{source['id']}/highlight", params={'chunk': 'missing-1'}).status_code == 404


# --- Retrieval context and relevance gate ----------------------------------------------

def rows_with(score, before='Earlier sentence.', after='Later sentence.'):
    return [{'id': 'doc-1', 'source': 'doc', 'name': 'manual.pdf', 'kind': 'pdf', 'page': 2, 'url': '',
             'text': 'The warranty lasts two years.', 'rerank_score': score, 'before': before, 'after': after}]


def test_neighbour_text_reaches_the_model_but_not_the_browser(tmp_path, monkeypatch):
    store = Store(tmp_path)
    sid = store.create_session()
    prompts = []
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: (rows_with(2.0), {'reranked': True}))
    monkeypatch.setattr(pipeline.llm, 'stream', lambda prompt, **k: prompts.append(prompt) or iter(['Two years [S1].']))
    events = list(pipeline.answer(store, sid, ChatInput(mode='fast', question='How long is the warranty?')))
    evidence = json.loads(prompts[0])['EVIDENCE'][0]
    assert evidence['text_before'] == 'Earlier sentence.' and evidence['text_after'] == 'Later sentence.'
    shown = events[-1]['retrieved'][0]
    assert 'before' not in shown and 'text_before' not in shown
    assert shown['highlight'] == '/api/sources/doc/highlight?chunk=doc-1' and shown['relevance'] == 2.0


def test_irrelevant_question_gets_a_not_found_answer_without_a_model_call(tmp_path, monkeypatch):
    store = Store(tmp_path)
    sid = store.create_session()
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: (rows_with(-6.0), {'reranked': True}))
    monkeypatch.setattr(pipeline.llm, 'stream', lambda *a, **k: pytest.fail('model must not be called'))
    done = list(pipeline.answer(store, sid, ChatInput(mode='fast', question='Who won the World Cup?')))[-1]
    assert done['not_found'] and done['answer'] == pipeline.NOT_FOUND and done['retrieved']
    assert 'relevance check' in done['metrics']['route']
    assert store.history(sid)[-1]['content'] == pipeline.NOT_FOUND


def test_relevance_gate_can_be_disabled(tmp_path, monkeypatch):
    store = Store(tmp_path)
    sid = store.create_session()
    monkeypatch.setattr(pipeline, 'settings', dataclasses.replace(pipeline.settings, min_relevance=None))
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: (rows_with(-6.0), {'reranked': True}))
    monkeypatch.setattr(pipeline.llm, 'stream', lambda *a, **k: iter(['Not in the sources [S1].']))
    assert not list(pipeline.answer(store, sid, ChatInput(mode='fast', question='x?')))[-1].get('not_found')


# --- Abuse protection -------------------------------------------------------------------

def test_rate_limit_applies_per_session_and_per_address():
    guards.rates.clear()
    keys = [('ip:1.2.3.4', 100), ('sid:abc', 3)]
    assert all(guards.allow(keys, now=10) for _ in range(3))
    assert not guards.allow(keys, now=10)
    # Another session on the same address still has room (the IP limit is higher).
    assert guards.allow([('ip:1.2.3.4', 100), ('sid:other', 3)], now=10)
    # The window slides.
    assert guards.allow(keys, now=75)
    guards.rates.clear()


def test_trusted_client_header_is_ignored_unless_configured(monkeypatch):
    class Fake:
        headers = {'cf-connecting-ip': '9.9.9.9'}
        client = type('C', (), {'host': '127.0.0.1'})()
    monkeypatch.setattr(guards, 'TRUSTED_IP_HEADER', '')
    assert guards.client_address(Fake()) == '127.0.0.1'
    monkeypatch.setattr(guards, 'TRUSTED_IP_HEADER', 'cf-connecting-ip')
    assert guards.client_address(Fake()) == '9.9.9.9'
    # A client-forged X-Forwarded-For prefix is ignored; the proxy's entry is used.
    Fake.headers = {'x-forwarded-for': '6.6.6.6, 203.0.113.7'}
    monkeypatch.setattr(guards, 'TRUSTED_IP_HEADER', 'x-forwarded-for')
    assert guards.client_address(Fake()) == '203.0.113.7'


# --- Client disconnect ---------------------------------------------------------------------

def test_closing_the_tab_mid_answer_releases_the_workspace(client, monkeypatch):
    sid = client.cookies['rag_session']
    closed = []

    def slow_answer(*args):
        try:
            yield {'type': 'token', 'text': 'partial'}
            yield {'type': 'token', 'text': 'never sent'}
        finally:
            closed.append(True)
    monkeypatch.setattr(main, 'answer', slow_answer)
    response = main.chat(ChatInput(question='Hello', mode='chat'), sid)
    assert sid in main.session_busy

    async def disconnect_after_first_event():
        stream = response.body_iterator
        assert 'partial' in await stream.__anext__()
        await stream.aclose()  # what Starlette does when the client goes away
    anyio.run(disconnect_after_first_event)
    assert closed == [True]
    assert sid not in main.session_busy
    # The chat slot was returned: both slots can be taken again.
    assert main.chat_slots.acquire(blocking=False) and main.chat_slots.acquire(blocking=False)
    main.chat_slots.release()
    main.chat_slots.release()


# --- Optional access code ---------------------------------------------------------------

def test_access_code_gates_new_workspaces_only(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'store', Store(tmp_path))
    main.rates.clear()
    open_client = TestClient(main.app)
    assert open_client.post('/api/session').status_code == 200  # created before the code was set
    monkeypatch.setattr(main, 'settings', dataclasses.replace(main.settings, access_code='river-42-lantern'))
    visitor = TestClient(main.app)
    assert visitor.get('/api/health').json()['access_code_required'] is True
    assert visitor.post('/api/session').status_code == 403
    assert visitor.post('/api/session', json={'access_code': 'wrong'}).status_code == 403
    assert 'rag_session' not in visitor.cookies
    assert visitor.post('/api/session', json={'access_code': 'river-42-lantern'}).status_code == 200
    assert visitor.get('/api/sources').status_code == 200
    # A workspace that already exists keeps working without re-entering the code.
    assert open_client.post('/api/session').status_code == 200
    main.rates.clear()
