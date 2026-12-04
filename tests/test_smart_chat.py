"""One chat for everything: files belong to a chat and are used when relevant;
documents are converted to Markdown before chunking."""
import json

import pytest
from fastapi.testclient import TestClient

from src import ingestion, llm, main, markdown_convert, pipeline
from src.main import ChatInput
from src.storage import Store
from tests.test_improvements import fake_embed, sample_pdf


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


def new_chat(client):
    return client.post('/api/conversations').json()['id']


def upload(client, cid, name='notes.txt', data=b'The X100 warranty lasts two years from purchase.'):
    response = client.post('/api/upload', files={'file': (name, data)}, data={'conversation_id': cid})
    assert response.status_code == 202, response.text
    return response.json()


def capture_prompts(monkeypatch, reply='Answer.'):
    calls = []
    monkeypatch.setattr(pipeline.llm, 'stream', lambda prompt, system=None, images=None:
                        calls.append((json.loads(prompt), system)) or iter([reply]))
    return calls


ROW = {'id': 'd-0', 'source': 'd', 'name': 'resume.pdf', 'kind': 'pdf', 'page': 1, 'url': '', 'text': 'Studied Machine Learning.'}


# --- Smart routing ----------------------------------------------------------------

def test_a_chat_without_files_is_a_normal_chat(client, monkeypatch):
    sid, cid = client.cookies['rag_session'], new_chat(client)
    calls = capture_prompts(monkeypatch, 'AIML means AI and machine learning.')
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: pytest.fail('no files, no search'))
    done = list(pipeline.answer(main.store, sid, ChatInput(question='what is aiml', conversation_id=cid)))[-1]
    assert done['metrics']['route'] == 'general chat'
    assert calls[0][1] == llm.CHAT_SYSTEM and 'attached_files' not in calls[0][0]


def test_relevant_files_are_used_with_citations_and_general_knowledge_is_allowed(client, monkeypatch):
    sid, cid = client.cookies['rag_session'], new_chat(client)
    upload(client, cid)
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: ([{**ROW, 'rerank_score': 2.5}], {'reranked': True}))
    calls = capture_prompts(monkeypatch, 'AIML is AI and machine learning; your resume mentions ML [S1].')
    done = list(pipeline.answer(main.store, sid, ChatInput(question='what is aiml', conversation_id=cid)))[-1]
    assert calls[0][1] == llm.HYBRID_SYSTEM and 'EVIDENCE' in calls[0][0]
    assert done['sources'][0]['citation'] == 'S1' and done['citation_warning'] == ''


def test_irrelevant_files_fall_back_to_a_normal_answer_not_a_refusal(client, monkeypatch):
    sid, cid = client.cookies['rag_session'], new_chat(client)
    upload(client, cid)
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: ([{**ROW, 'rerank_score': -7.0}], {'reranked': True}))
    calls = capture_prompts(monkeypatch, 'Paris is the capital of France.')
    done = list(pipeline.answer(main.store, sid, ChatInput(question='capital of France?', conversation_id=cid)))[-1]
    assert done['answer'] == 'Paris is the capital of France.' and not done.get('not_found')
    assert 'none relevant' in done['metrics']['route']
    assert calls[0][1] == llm.CHAT_SYSTEM and calls[0][0]['attached_files'] == ['notes.txt']


def test_an_uncited_hybrid_answer_is_labelled_general_knowledge(client, monkeypatch):
    sid, cid = client.cookies['rag_session'], new_chat(client)
    upload(client, cid)
    monkeypatch.setattr(pipeline, 'search', lambda *a, **k: ([{**ROW, 'rerank_score': 0.5}], {'reranked': True}))
    capture_prompts(monkeypatch, 'Recursion is a function calling itself.')
    done = list(pipeline.answer(main.store, sid, ChatInput(question='explain recursion', conversation_id=cid)))[-1]
    assert done['metrics']['route'].endswith('answered from general knowledge') and done['citation_warning'] == ''


# --- Files belong to chats ------------------------------------------------------------

def visible(client, cid):
    return [s['name'] for s in client.get('/api/sources', params={'conversation_id': cid}).json()]


def test_files_belong_to_the_chat_they_were_added_in(client, monkeypatch):
    first, second = new_chat(client), new_chat(client)
    upload(client, first)
    assert visible(client, first) == ['notes.txt'] and visible(client, second) == []
    sid = client.cookies['rag_session']
    seen = []
    monkeypatch.setattr(pipeline, 'search', lambda store, sid, q, selected, *a, **k: seen.append(selected) or ([], {}))
    capture_prompts(monkeypatch)
    list(pipeline.answer(main.store, sid, ChatInput(question='warranty?', conversation_id=second)))
    assert seen == []  # the other chat's file is never searched
    # A thread uses its parent chat's files.
    main.store.exchange(sid, 'q', 'a', {}, first)
    anchor = main.store.history(sid, conversation_id=first)[1]['id']
    thread = client.post(f'/api/conversations/{first}/threads', json={'message_id': anchor}).json()
    assert visible(client, thread['id']) == ['notes.txt']


def test_the_same_file_in_two_chats_is_shared_and_removed_safely(client):
    first, second = new_chat(client), new_chat(client)
    source = upload(client, first)['id']
    again = upload(client, second)
    assert again == {'id': source, 'duplicate': True} and visible(client, second) == ['notes.txt']
    assert client.delete(f'/api/sources/{source}', params={'conversation_id': first}).json() == {'ok': True}
    assert visible(client, first) == [] and visible(client, second) == ['notes.txt']
    client.delete(f'/api/sources/{source}', params={'conversation_id': second})
    assert client.get('/api/sources').json() == []


def test_deleting_a_chat_deletes_its_own_files(client):
    keep, gone = new_chat(client), new_chat(client)
    shared = upload(client, keep)['id']
    upload(client, gone, data=shared.encode())  # a different file
    upload(client, gone)  # the shared one
    sid = client.cookies['rag_session']
    folder = main.store.root / 'uploads' / sid
    assert len(list(folder.iterdir())) == 2
    assert client.delete(f'/api/conversations/{gone}').status_code == 200
    assert [s['id'] for s in client.get('/api/sources').json()] == [shared]
    assert len(list(folder.iterdir())) == 1


def test_files_from_before_this_change_stay_available_in_every_chat(client):
    sid = client.cookies['rag_session']
    main.store.add_source(sid, 'legacy.txt', 'text', 'digest-1')  # no chat link
    assert visible(client, new_chat(client)) == ['legacy.txt']


def test_uploads_to_another_workspaces_chat_are_refused(client):
    other = TestClient(main.app)
    other.post('/api/session')
    foreign = other.post('/api/conversations').json()['id']
    response = client.post('/api/upload', files={'file': ('a.txt', b'hello')}, data={'conversation_id': foreign})
    assert response.status_code == 404


# --- Markdown conversion --------------------------------------------------------------

def test_long_tables_repeat_their_header_in_every_group():
    rows = '\n'.join(f'| Region {i} | {i * 10} |' for i in range(120))
    grouped = markdown_convert.group_tables(f'| Region | Sales |\n| --- | --- |\n{rows}')
    groups = grouped.split('\n\n')
    assert len(groups) > 2 and all(g.startswith('| Region | Sales |\n| --- | --- |') for g in groups)
    assert sum(g.count('| Region ') - 1 for g in groups) == 120  # every row kept once


def test_pdf_pages_become_markdown_and_keep_page_numbers(client):
    upload(client, new_chat(client), 'manual.pdf', sample_pdf())
    sid = client.cookies['rag_session']
    pages = sorted({c['page'] for c in main.store.chunks(sid)})
    assert pages == [1, 2]


def test_office_files_are_converted_with_markitdown(tmp_path):
    pytest.importorskip('markitdown')
    pptx = pytest.importorskip('pptx')
    openpyxl = pytest.importorskip('openpyxl')
    deck = pptx.Presentation()
    for title in ('Q3 Results', 'Risks'):
        slide = deck.slides.add_slide(deck.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = f'{title} details'
    deck.save(tmp_path / 'deck.pptx')
    pages = markdown_convert.office_pages(tmp_path / 'deck.pptx')
    assert [p for p, _ in pages] == [1, 2] and pages[1][1].startswith('# Risks')
    book = openpyxl.Workbook()
    book.active.title = 'Sales'
    book.active.append(['Region', 'Q3'])
    book.active.append(['North', 10])
    book.create_sheet('Costs').append(['Item', 'Cost'])
    book.save(tmp_path / 'book.xlsx')
    sheets = markdown_convert.office_pages(tmp_path / 'book.xlsx')
    assert [p for p, _ in sheets] == [1, 2] and '| North | 10 |' in sheets[0][1] and sheets[0][1].startswith('## Sales')


def test_office_zip_bombs_are_refused_before_markitdown_runs(tmp_path, monkeypatch):
    from src import office
    from tests.test_improvements import office_file
    monkeypatch.setattr(office, 'MAX_UNCOMPRESSED', 1000)
    path = office_file(tmp_path / 'big.pptx', {'ppt/slides/slide1.xml': 'x' * 5000})
    with pytest.raises(ValueError, match='expands'):
        markdown_convert.office_pages(path)


def test_markdown_passages_still_highlight_on_the_pdf_page():
    from src.highlight import phrases
    keys = phrases('# Warranty\n\nThe **X100** warranty lasts _two years_.\n| Item | Covered |\n| --- | --- |\n| Power surges | No |')
    assert keys == ['Warranty', 'The X100 warranty lasts two years.', 'Power surges']
