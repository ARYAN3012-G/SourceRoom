"""Postgres-only behaviour (run with TEST_DATABASE_URL set; CI does)."""
import shutil
import time

import pytest
from fastapi.testclient import TestClient

from src import main, storage
from src.storage import Store
from tests.test_improvements import sample_pdf
from tests.test_smart_chat import run_now

pytestmark = pytest.mark.skipif(not storage.DATABASE_URL, reason='needs TEST_DATABASE_URL (Postgres)')


@pytest.fixture
def client(tmp_path, monkeypatch):
    from src import ingestion
    from tests.test_improvements import fake_embed
    monkeypatch.setattr(main, 'store', Store(tmp_path))
    monkeypatch.setattr(ingestion, 'embed', fake_embed)
    monkeypatch.setattr(main, 'enqueue', run_now)
    main.rates.clear()
    client = TestClient(main.app)
    client.post('/api/session')
    return client


def test_everything_survives_a_host_that_wipes_its_disk(client, tmp_path):
    cid = client.post('/api/conversations').json()['id']
    pdf = sample_pdf()
    client.post('/api/upload', files={'file': ('manual.pdf', pdf)}, data={'conversation_id': cid})
    sid = client.cookies['rag_session']
    main.store.exchange(sid, 'q', 'a', {}, cid)
    source = client.get('/api/sources').json()[0]
    chunk = next(c for c in main.store.chunks(sid) if c['page'] == 2)
    # Free hosts start with an empty disk after a restart.
    shutil.rmtree(tmp_path)
    main.store = Store(tmp_path)
    assert main.store.persistent
    assert [m['content'] for m in client.get('/api/history', params={'conversation_id': cid}).json()] == ['q', 'a']
    original = client.get(f"/api/sources/{source['id']}/file")
    assert original.status_code == 200 and original.content == pdf
    highlight = client.get(f"/api/sources/{source['id']}/highlight", params={'chunk': chunk['id']})
    assert highlight.status_code == 200 and highlight.content[:4] == b'\x89PNG'


def test_original_files_respect_the_storage_budget(tmp_path):
    store = Store(tmp_path)
    sid = store.create_session()
    first, _ = store.add_source(sid, 'a.pdf', 'pdf', 'd1')
    second, _ = store.add_source(sid, 'b.pdf', 'pdf', 'd2')
    assert store.save_file(first, '.pdf', b'x' * 600_000, budget_mb=1)
    assert not store.save_file(second, '.pdf', b'x' * 600_000, budget_mb=1)
    assert store.local_file(sid, second) is None
    # Another workspace can't read a file by guessing its source ID.
    assert store.local_file(store.create_session(), first) is None


def test_timestamps_keep_full_precision_and_ids_increase(tmp_path):
    store = Store(tmp_path)
    sid = store.create_session()
    cid = store.create_conversation(sid)['id']
    before = time.time()
    ids = store.exchange(sid, 'q', 'a', {}, cid)
    assert ids['assistant'] == ids['user'] + 1
    updated = store.conversation(sid, cid)['updated']
    assert abs(updated - before) < 5  # a float4 column would be off by minutes


def test_deleting_a_source_removes_its_stored_original(tmp_path):
    store = Store(tmp_path)
    sid = store.create_session()
    source, _ = store.add_source(sid, 'a.pdf', 'pdf', 'd1')
    store.save_file(source, '.pdf', b'%PDF-1.4 test')
    store.delete_source(sid, source)
    with store.connect() as db:
        assert db.execute('SELECT COUNT(*) FROM files').fetchone()[0] == 0
