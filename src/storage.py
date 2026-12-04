import json
import secrets
import sqlite3
import time
from pathlib import Path


class Store:
    def __init__(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.path = root / 'workspace.sqlite3'
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, created REAL);
                CREATE TABLE IF NOT EXISTS sources (
                    id TEXT PRIMARY KEY, session TEXT, name TEXT, kind TEXT,
                    digest TEXT, url TEXT, status TEXT, error TEXT, created REAL,
                    UNIQUE(session, digest),
                    FOREIGN KEY(session) REFERENCES sessions(id) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY, source TEXT, page INTEGER, text TEXT,
                    vector BLOB, model TEXT,
                    FOREIGN KEY(source) REFERENCES sources(id) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY, session TEXT, role TEXT, content TEXT,
                    meta TEXT, created REAL,
                    FOREIGN KEY(session) REFERENCES sessions(id) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS quota (day TEXT PRIMARY KEY, used INTEGER);
                CREATE TABLE IF NOT EXISTS conversations (
                    id TEXT PRIMARY KEY, session TEXT NOT NULL, title TEXT NOT NULL,
                    created REAL NOT NULL, updated REAL NOT NULL,
                    FOREIGN KEY(session) REFERENCES sessions(id) ON DELETE CASCADE);
                CREATE INDEX IF NOT EXISTS sources_session ON sources(session);
                CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source);
                CREATE INDEX IF NOT EXISTS messages_session ON messages(session);
            ''')
            if 'conversation' not in {row['name'] for row in db.execute('PRAGMA table_info(messages)')}:
                db.execute('ALTER TABLE messages ADD COLUMN conversation TEXT')
            # Preserve existing chat history during the schema upgrade.
            for row in db.execute('SELECT DISTINCT session FROM messages WHERE conversation IS NULL').fetchall():
                cid = secrets.token_hex(16)
                db.execute('INSERT INTO conversations VALUES (?,?,?,?,?)',
                           (cid, row['session'], 'Previous conversation', time.time(), time.time()))
                db.execute('UPDATE messages SET conversation=? WHERE session=? AND conversation IS NULL', (cid, row['session']))
            db.execute('CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation)')
            db.execute("UPDATE sources SET status='error', error='Processing interrupted. Delete and upload again.' WHERE status IN ('queued','processing')")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA journal_mode=WAL')
        return db

    def session_exists(self, sid):
        with self.connect() as db:
            return bool(db.execute('SELECT 1 FROM sessions WHERE id=?', (sid,)).fetchone())

    def create_session(self, limit=100):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT COUNT(*) FROM sessions').fetchone()[0] >= limit:
                raise ValueError('Demo session capacity reached. Please try later.')
            sid = secrets.token_urlsafe(32)
            db.execute('INSERT INTO sessions VALUES (?,?)', (sid, time.time()))
        return sid

    def sources(self, sid):
        with self.connect() as db:
            return [dict(r) for r in db.execute('''SELECT s.*, COUNT(c.id) AS chunks
                FROM sources s LEFT JOIN chunks c ON c.source=s.id
                WHERE s.session=? GROUP BY s.id ORDER BY s.created''', (sid,))]

    def add_source(self, sid, name, kind, digest, url='', limit=12):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            existing = db.execute('SELECT id FROM sources WHERE session=? AND digest=?', (sid, digest)).fetchone()
            if existing:
                return existing['id'], False
            if db.execute('SELECT COUNT(*) FROM sources WHERE session=?', (sid,)).fetchone()[0] >= limit:
                raise ValueError('Document limit reached. Remove a document first.')
            source = secrets.token_hex(16)
            db.execute('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?)',
                       (source, sid, name[:200], kind, digest, url, 'queued', '', time.time()))
            return source, True

    def source(self, sid, source):
        with self.connect() as db:
            row = db.execute('SELECT * FROM sources WHERE session=? AND id=?', (sid, source)).fetchone()
            return dict(row) if row else None

    def status(self, source, status, error=''):
        with self.connect() as db:
            db.execute('UPDATE sources SET status=?, error=? WHERE id=?', (status, error, source))

    def save_chunks(self, sid, source, chunks, vectors, model, limit):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            count = db.execute('SELECT COUNT(*) FROM chunks c JOIN sources s ON c.source=s.id WHERE s.session=?', (sid,)).fetchone()[0]
            if count + len(chunks) > limit:
                raise ValueError('Workspace chunk limit exceeded. Use fewer or smaller documents.')
            for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
                db.execute('INSERT INTO chunks VALUES (?,?,?,?,?,?)',
                           (f'{source}-{i}', source, chunk['page'], chunk['text'], vector.astype('float32').tobytes(), model))
            db.execute("UPDATE sources SET status='ready', error='' WHERE id=?", (source,))

    def chunk_fingerprint(self, sid):
        # Cheap change detector for the in-memory retrieval index.
        with self.connect() as db:
            return tuple(tuple(r) for r in db.execute('''SELECT s.id, COUNT(c.id), s.status FROM sources s
                LEFT JOIN chunks c ON c.source=s.id WHERE s.session=? GROUP BY s.id ORDER BY s.id''', (sid,)))

    def chunks(self, sid, selected=None):
        with self.connect() as db:
            rows = db.execute('''SELECT c.*, s.name, s.kind, s.url FROM chunks c
                JOIN sources s ON c.source=s.id WHERE s.session=? AND s.status='ready' ''', (sid,))
            return [dict(r) for r in rows if not selected or r['source'] in selected]

    def chunk(self, sid, chunk_id):
        # Scoped to the session: a chunk ID from another workspace returns nothing.
        with self.connect() as db:
            row = db.execute('''SELECT c.id, c.source, c.page, c.text FROM chunks c JOIN sources s ON c.source=s.id
                WHERE c.id=? AND s.session=?''', (chunk_id, sid)).fetchone()
            return dict(row) if row else None

    def conversation(self, sid, cid):
        with self.connect() as db:
            row = db.execute('SELECT * FROM conversations WHERE id=? AND session=?', (cid, sid)).fetchone()
            return dict(row) if row else None

    def conversations(self, sid):
        with self.connect() as db:
            return [dict(r) for r in db.execute('SELECT id,title,created,updated FROM conversations WHERE session=? ORDER BY updated DESC', (sid,))]

    def create_conversation(self, sid, title='New chat'):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT COUNT(*) FROM conversations WHERE session=?', (sid,)).fetchone()[0] >= 100:
                raise ValueError('Chat limit reached. Delete an old chat before creating another.')
            cid = secrets.token_hex(16)
            db.execute('INSERT INTO conversations VALUES (?,?,?,?,?)', (cid, sid, title[:100], time.time(), time.time()))
        return self.conversation(sid, cid)

    def default_conversation(self, sid):
        rows = self.conversations(sid)
        return rows[0]['id'] if rows else self.create_conversation(sid)['id']

    def rename_conversation(self, sid, cid, title):
        with self.connect() as db:
            db.execute('UPDATE conversations SET title=? WHERE session=? AND id=?', (title.strip()[:100], sid, cid))

    def delete_conversation(self, sid, cid):
        with self.connect() as db:
            db.execute('DELETE FROM messages WHERE session=? AND conversation=?', (sid, cid))
            db.execute('DELETE FROM conversations WHERE session=? AND id=?', (sid, cid))

    def history(self, sid, limit=100, conversation_id=None):
        cid = conversation_id or self.default_conversation(sid)
        with self.connect() as db:
            rows = db.execute('SELECT * FROM messages WHERE session=? AND conversation=? ORDER BY id DESC LIMIT ?', (sid, cid, limit)).fetchall()
        return [{'role': r['role'], 'content': r['content'], **json.loads(r['meta'])} for r in reversed(rows)]

    def exchange(self, sid, question, answer, meta, conversation_id=None):
        cid = conversation_id or self.default_conversation(sid)
        if not self.conversation(sid, cid):
            raise ValueError('Chat no longer exists.')
        with self.connect() as db:
            db.executemany('INSERT INTO messages(session,role,content,meta,created,conversation) VALUES (?,?,?,?,?,?)',
                           [(sid, 'user', question, '{}', time.time(), cid), (sid, 'assistant', answer, json.dumps(meta), time.time(), cid)])
            db.execute("UPDATE conversations SET updated=?, title=CASE WHEN title='New chat' THEN ? ELSE title END WHERE id=? AND session=?",
                       (time.time(), ' '.join(question.split())[:70], cid, sid))

    def clear_chat(self, sid, conversation_id=None):
        cid = conversation_id or self.default_conversation(sid)
        with self.connect() as db:
            db.execute('DELETE FROM messages WHERE session=? AND conversation=?', (sid, cid))

    def delete_source(self, sid, source):
        with self.connect() as db:
            db.execute('DELETE FROM sources WHERE id=? AND session=?', (source, sid))
            # Conversations remain readable after a source is removed. Original
            # file links stop resolving, while historical answers are preserved.

    def model_call(self, maximum):
        day = time.strftime('%Y-%m-%d', time.gmtime())
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT OR IGNORE INTO quota VALUES (?,0)', (day,))
            used = db.execute('SELECT used FROM quota WHERE day=?', (day,)).fetchone()[0]
            if used >= maximum:
                raise ValueError('The demo has reached its daily AI request limit. Try again tomorrow.')
            db.execute('UPDATE quota SET used=used+1 WHERE day=?', (day,))

    def cleanup(self, days):
        import shutil
        cutoff = time.time() - days * 86400
        with self.connect() as db:
            expired = [r[0] for r in db.execute('SELECT id FROM sessions WHERE created<?', (cutoff,))]
            db.execute('DELETE FROM sessions WHERE created<?', (cutoff,))
        for sid in expired:
            path = self.root / 'uploads' / sid
            if path.is_dir():
                shutil.rmtree(path)
