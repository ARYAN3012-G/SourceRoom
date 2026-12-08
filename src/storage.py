import hashlib
import json
import re
import secrets
import sqlite3
import time
from pathlib import Path

from . import database
from .config import settings

# Parents before children, so foreign keys hold when the backup is restored.
BACKUP_TABLES = [
    ('sessions', ['id', 'created', 'permanent']),
    ('users', ['id', 'email', 'name', 'session', 'created', 'last_login', 'terms_accepted']),
    ('sources', ['id', 'session', 'name', 'kind', 'digest', 'url', 'status', 'error', 'created']),
    ('chunks', ['id', 'source', 'page', 'text', 'vector', 'model']),
    ('conversations', ['id', 'session', 'title', 'created', 'updated', 'parent', 'anchor', 'quote']),
    ('messages', ['id', 'session', 'role', 'content', 'meta', 'created', 'conversation']),
    ('source_chats', ['source', 'conversation']),
    ('quota', ['day', 'used']),
    ('blocked', ['id', 'created']),
]

# Postgres URL (Neon) or '' for SQLite. Tests replace this module value.
DATABASE_URL = settings.database_url


def plain_text(text):
    """Markdown answer -> one readable line (for thread titles)."""
    text = re.sub(r'```.*?(```|$)', ' ', text, flags=re.S)
    text = re.sub(r'\[(?:S\d+|unverified citation)\]', '', text)
    text = re.sub(r'^\s*\|?\s*:?-{3,}.*$', ' ', text, flags=re.M)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    text = re.sub(r'[#*_`>|]+', ' ', text)
    return re.sub(r'\s+([.,;:!?])', r'\1', ' '.join(text.split()))


def _digest(token):
    return hashlib.sha256(token.encode()).hexdigest()


class Store:
    def __init__(self, root: Path, url=None):
        root.mkdir(parents=True, exist_ok=True)
        self.root = root
        self.path = root / 'workspace.sqlite3'
        self.url = DATABASE_URL if url is None else url
        if self.url:
            # Postgres has the complete schema from the start (no migrations needed).
            database.init(self.url)
            with self.connect() as db:
                db.execute("UPDATE sources SET status='error', error='Processing interrupted. Delete and upload again.' WHERE status IN ('queued','processing')")
            return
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
                db.execute('INSERT INTO conversations(id,session,title,created,updated) VALUES (?,?,?,?,?)',
                           (cid, row['session'], 'Previous conversation', time.time(), time.time()))
                db.execute('UPDATE messages SET conversation=? WHERE session=? AND conversation IS NULL', (cid, row['session']))
            db.execute('CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation)')
            # Threads are child conversations anchored to one message of a parent chat.
            columns = {row['name'] for row in db.execute('PRAGMA table_info(conversations)')}
            for name, kind in (('parent', 'TEXT'), ('anchor', 'INTEGER'), ('quote', "TEXT NOT NULL DEFAULT ''")):
                if name not in columns:
                    db.execute(f'ALTER TABLE conversations ADD COLUMN {name} {kind}')
            db.execute('CREATE INDEX IF NOT EXISTS conversations_parent ON conversations(parent)')
            # Accounts: a signed-in user owns one permanent workspace (a session row
            # that cleanup never expires). Browsers hold a revocable login token,
            # stored here only as a SHA-256 hash.
            if 'permanent' not in {row['name'] for row in db.execute('PRAGMA table_info(sessions)')}:
                db.execute('ALTER TABLE sessions ADD COLUMN permanent INTEGER NOT NULL DEFAULT 0')
            db.executescript('''
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY, email TEXT NOT NULL, name TEXT NOT NULL,
                    session TEXT NOT NULL UNIQUE, created REAL NOT NULL, last_login REAL NOT NULL,
                    terms_accepted REAL NOT NULL,
                    FOREIGN KEY(session) REFERENCES sessions(id) ON DELETE CASCADE);
                CREATE TABLE IF NOT EXISTS source_chats (
                    source TEXT NOT NULL, conversation TEXT NOT NULL,
                    PRIMARY KEY(source, conversation),
                    FOREIGN KEY(source) REFERENCES sources(id) ON DELETE CASCADE,
                    FOREIGN KEY(conversation) REFERENCES conversations(id) ON DELETE CASCADE);
                CREATE INDEX IF NOT EXISTS source_chats_conversation ON source_chats(conversation);
                CREATE TABLE IF NOT EXISTS blocked (id TEXT PRIMARY KEY, created REAL NOT NULL);
                CREATE TABLE IF NOT EXISTS logins (
                    token TEXT PRIMARY KEY, "user" TEXT NOT NULL, expires REAL NOT NULL,
                    FOREIGN KEY("user") REFERENCES users(id) ON DELETE CASCADE);
            ''')
            db.execute("UPDATE sources SET status='error', error='Processing interrupted. Delete and upload again.' WHERE status IN ('queued','processing')")

    @property
    def persistent(self):
        """True when data lives in Postgres and survives a host restart."""
        return bool(self.url)

    def connect(self):
        if self.url:
            return database.connect(self.url)
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA journal_mode=WAL')
        return db

    def session_exists(self, sid):
        with self.connect() as db:
            return bool(db.execute('SELECT 1 FROM sessions WHERE id=?', (sid,)).fetchone())

    def resolve(self, cookie):
        """Cookie value -> (workspace id, user or None). Guests' cookie is their workspace id."""
        if not cookie:
            return None, None
        with self.connect() as db:
            row = db.execute('''SELECT u.id, u.email, u.name, u.session FROM logins l JOIN users u ON u.id=l."user"
                WHERE l.token=? AND l.expires>?''', (_digest(cookie), time.time())).fetchone()
            if row:
                return row['session'], {'id': row['id'], 'email': row['email'], 'name': row['name']}
            if db.execute('SELECT 1 FROM sessions WHERE id=? AND permanent=0', (cookie,)).fetchone():
                return cookie, None
        return None, None

    def sign_in(self, google_id, email, name, days=30, max_users=1000):
        """Create the account on first sign-in; return a new login token."""
        now = time.time()
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT 1 FROM blocked WHERE id=?', (google_id,)).fetchone():
                raise ValueError('This account has been suspended. Contact the site owner.')
            user = db.execute('SELECT id FROM users WHERE id=?', (google_id,)).fetchone()
            if user:
                db.execute('UPDATE users SET email=?, name=?, last_login=? WHERE id=?', (email, name, now, google_id))
            else:
                if db.execute('SELECT COUNT(*) FROM users').fetchone()[0] >= max_users:
                    raise ValueError('SourceRoom has reached its account limit. Please try again later.')
                sid = secrets.token_urlsafe(32)
                db.execute('INSERT INTO sessions(id, created, permanent) VALUES (?,?,1)', (sid, now))
                db.execute('INSERT INTO users VALUES (?,?,?,?,?,?,?)', (google_id, email, name, sid, now, now, now))
            db.execute('DELETE FROM logins WHERE expires<?', (now,))
            token = secrets.token_urlsafe(32)
            db.execute('INSERT INTO logins VALUES (?,?,?)', (_digest(token), google_id, now + days * 86400))
        return token

    def delete_account(self, user_id):
        """Remove the user, their workspace, chats, files and logins."""
        import shutil
        with self.connect() as db:
            row = db.execute('SELECT session FROM users WHERE id=?', (user_id,)).fetchone()
            if not row:
                return False
            db.execute('DELETE FROM logins WHERE "user"=?', (user_id,))
            db.execute('DELETE FROM sessions WHERE id=?', (row['session'],))  # cascades to everything else
        path = self.root / 'uploads' / row['session']
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)
        return True

    def sign_out(self, cookie):
        with self.connect() as db:
            db.execute('DELETE FROM logins WHERE token=?', (_digest(cookie or ''),))

    def create_session(self, limit=100):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT COUNT(*) FROM sessions WHERE permanent=0').fetchone()[0] >= limit:
                raise ValueError('Demo session capacity reached. Please try later.')
            sid = secrets.token_urlsafe(32)
            db.execute('INSERT INTO sessions(id, created) VALUES (?,?)', (sid, time.time()))
        return sid

    def sources(self, sid, conversation=None):
        """All workspace files, or the files a chat can use: those added to it (or to
        the chat a thread belongs to) plus files not attached to any chat."""
        query = '''SELECT s.*, COUNT(c.id) AS chunks FROM sources s LEFT JOIN chunks c ON c.source=s.id
            WHERE s.session=?'''
        args = [sid]
        if conversation:
            query += ''' AND (s.id IN (SELECT source FROM source_chats WHERE conversation=?)
                OR NOT EXISTS (SELECT 1 FROM source_chats WHERE source=s.id))'''
            args.append(self.chat_root(sid, conversation))
        with self.connect() as db:
            return [dict(r) for r in db.execute(query + ' GROUP BY s.id ORDER BY s.created', args)]

    def chat_root(self, sid, cid):
        """A thread uses its parent chat's files."""
        record = self.conversation(sid, cid)
        return (record.get('parent') or cid) if record else cid

    def add_source(self, sid, name, kind, digest, url='', limit=12, conversation=None):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            existing = db.execute('SELECT id FROM sources WHERE session=? AND digest=?', (sid, digest)).fetchone()
            if existing:
                source, fresh = existing['id'], False
            else:
                if db.execute('SELECT COUNT(*) FROM sources WHERE session=?', (sid,)).fetchone()[0] >= limit:
                    raise ValueError('Document limit reached. Remove a document first.')
                source, fresh = secrets.token_hex(16), True
                db.execute('INSERT INTO sources VALUES (?,?,?,?,?,?,?,?,?)',
                           (source, sid, name[:200], kind, digest, url, 'queued', '', time.time()))
            if conversation:
                # The same file added to another chat is reused, not processed again.
                db.execute('INSERT OR IGNORE INTO source_chats VALUES (?,?)', (source, conversation))
            return source, fresh

    def detach_source(self, sid, source, conversation):
        """Remove a file from one chat. True when no chat uses it any more (delete it)."""
        with self.connect() as db:
            linked = db.execute('SELECT COUNT(*) FROM source_chats WHERE source=?', (source,)).fetchone()[0]
            db.execute('DELETE FROM source_chats WHERE source=? AND conversation=?', (source, conversation))
            left = db.execute('SELECT COUNT(*) FROM source_chats WHERE source=?', (source,)).fetchone()[0]
        return left == 0 and (linked <= 1)

    def chat_only_sources(self, sid, cid):
        """Files used only by this chat (deleted together with it)."""
        with self.connect() as db:
            return [r[0] for r in db.execute('''SELECT l.source FROM source_chats l JOIN sources s ON s.id=l.source
                WHERE l.conversation=? AND s.session=?
                AND NOT EXISTS (SELECT 1 FROM source_chats o WHERE o.source=l.source AND o.conversation<>?)''',
                (cid, sid, cid))]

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
            # The sidebar lists top-level chats only; threads open from their parent.
            return [dict(r) for r in db.execute('''SELECT c.id, c.title, c.created, c.updated,
                (SELECT COUNT(*) FROM conversations t WHERE t.parent=c.id) AS threads
                FROM conversations c WHERE c.session=? AND c.parent IS NULL ORDER BY c.updated DESC''', (sid,))]

    def create_conversation(self, sid, title='New chat'):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT COUNT(*) FROM conversations WHERE session=? AND parent IS NULL', (sid,)).fetchone()[0] >= 100:
                raise ValueError('Chat limit reached. Delete an old chat before creating another.')
            cid = secrets.token_hex(16)
            db.execute('INSERT INTO conversations(id,session,title,created,updated) VALUES (?,?,?,?,?)',
                       (cid, sid, title[:100], time.time(), time.time()))
        return self.conversation(sid, cid)

    def create_thread(self, sid, parent, message_id, quote=''):
        """Open a side discussion about one message (or a quoted part of it)."""
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            owner = db.execute('SELECT parent FROM conversations WHERE id=? AND session=?', (parent, sid)).fetchone()
            if not owner:
                raise LookupError('Chat not found.')
            if owner['parent']:
                raise ValueError('Threads cannot be nested. Reply in this thread instead.')
            message = db.execute('SELECT content FROM messages WHERE id=? AND session=? AND conversation=?',
                                 (message_id, sid, parent)).fetchone()
            if not message:
                raise LookupError('Message not found in this chat.')
            if db.execute('SELECT COUNT(*) FROM conversations WHERE parent=?', (parent,)).fetchone()[0] >= 50:
                raise ValueError('Thread limit reached for this chat.')
            quote = ' '.join((quote or '').split())[:1000]
            focus = quote or plain_text(message['content'])
            title = 'Thread · ' + (focus[:60] + ('…' if len(focus) > 60 else ''))
            cid = secrets.token_hex(16)
            db.execute('INSERT INTO conversations(id,session,title,created,updated,parent,anchor,quote) VALUES (?,?,?,?,?,?,?,?)',
                       (cid, sid, title[:100], time.time(), time.time(), parent, message_id, quote))
        return self.conversation(sid, cid)

    def threads(self, sid, parent):
        with self.connect() as db:
            return [dict(r) for r in db.execute('''SELECT c.id, c.title, c.anchor, c.quote, c.created, c.updated,
                (SELECT COUNT(*) FROM messages m WHERE m.conversation=c.id AND m.role='user') AS replies
                FROM conversations c WHERE c.session=? AND c.parent=? ORDER BY c.created''', (sid, parent))]

    def thread_context(self, sid, cid, before=6):
        """For a thread: the quoted focus and the parent chat up to the anchor message."""
        record = self.conversation(sid, cid)
        if not record or not record.get('parent'):
            return None
        with self.connect() as db:
            rows = db.execute('''SELECT id, role, content FROM messages WHERE session=? AND conversation=? AND id<=?
                ORDER BY id DESC LIMIT ?''', (sid, record['parent'], record['anchor'], before)).fetchall()
        rows = list(reversed(rows))
        anchor = next((r['content'] for r in rows if r['id'] == record['anchor']), '')
        asked = next((r['content'] for r in reversed(rows) if r['role'] == 'user'), '')
        return {'parent': record['parent'], 'anchor': record['anchor'], 'asked': asked[:300],
                'focus': record['quote'] or anchor[:2000], 'quoted': bool(record['quote']),
                'parent_conversation': [{'role': r['role'], 'content': r['content'][:2000]} for r in rows]}

    def default_conversation(self, sid):
        rows = self.conversations(sid)
        return rows[0]['id'] if rows else self.create_conversation(sid)['id']

    def rename_conversation(self, sid, cid, title):
        with self.connect() as db:
            db.execute('UPDATE conversations SET title=? WHERE session=? AND id=?', (title.strip()[:100], sid, cid))

    def delete_conversation(self, sid, cid):
        with self.connect() as db:
            # A chat's threads go with it.
            for (child,) in db.execute('SELECT id FROM conversations WHERE session=? AND parent=?', (sid, cid)).fetchall():
                db.execute('DELETE FROM messages WHERE session=? AND conversation=?', (sid, child))
            db.execute('DELETE FROM conversations WHERE session=? AND parent=?', (sid, cid))
            db.execute('DELETE FROM messages WHERE session=? AND conversation=?', (sid, cid))
            db.execute('DELETE FROM conversations WHERE session=? AND id=?', (sid, cid))

    def history(self, sid, limit=100, conversation_id=None):
        cid = conversation_id or self.default_conversation(sid)
        with self.connect() as db:
            rows = db.execute('SELECT * FROM messages WHERE session=? AND conversation=? ORDER BY id DESC LIMIT ?', (sid, cid, limit)).fetchall()
        return [{'role': r['role'], 'content': r['content'], **json.loads(r['meta']), 'id': r['id']} for r in reversed(rows)]

    def exchange(self, sid, question, answer, meta, conversation_id=None):
        cid = conversation_id or self.default_conversation(sid)
        if not self.conversation(sid, cid):
            raise ValueError('Chat no longer exists.')
        with self.connect() as db:
            ids = [db.execute('INSERT INTO messages(session,role,content,meta,created,conversation) VALUES (?,?,?,?,?,?) RETURNING id', row).fetchone()[0]
                   for row in ((sid, 'user', question, '{}', time.time(), cid), (sid, 'assistant', answer, json.dumps(meta), time.time(), cid))]
            db.execute("UPDATE conversations SET updated=?, title=CASE WHEN title='New chat' THEN ? ELSE title END WHERE id=? AND session=?",
                       (time.time(), ' '.join(question.split())[:70], cid, sid))
            db.execute('UPDATE conversations SET updated=? WHERE session=? AND id=(SELECT parent FROM conversations WHERE id=?)',
                       (time.time(), sid, cid))
        # IDs let the browser open a thread on a message it has just streamed.
        return {'user': ids[0], 'assistant': ids[1]}

    def clear_chat(self, sid, conversation_id=None):
        cid = conversation_id or self.default_conversation(sid)
        with self.connect() as db:
            # Clearing a chat removes the messages its threads were anchored to, so the threads go too.
            for (child,) in db.execute('SELECT id FROM conversations WHERE session=? AND parent=?', (sid, cid)).fetchall():
                db.execute('DELETE FROM messages WHERE session=? AND conversation=?', (sid, child))
            db.execute('DELETE FROM conversations WHERE session=? AND parent=?', (sid, cid))
            db.execute('DELETE FROM messages WHERE session=? AND conversation=?', (sid, cid))

    def delete_source(self, sid, source):
        with self.connect() as db:
            db.execute('DELETE FROM sources WHERE id=? AND session=?', (source, sid))
            # Conversations remain readable after a source is removed. Original
            # file links stop resolving, while historical answers are preserved.

    def save_file(self, source, suffix, data, budget_mb=None):
        """Keep the original upload in Postgres (the local disk is only a cache on
        hosts that wipe it). Skipped when over the storage budget."""
        if not self.url:
            return False
        budget = (settings.file_store_mb if budget_mb is None else budget_mb) * 1024 * 1024
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            used = db.execute('SELECT COALESCE(SUM(LENGTH(data)), 0) FROM files').fetchone()[0]
            if used + len(data) > budget:
                return False
            db.execute('INSERT OR IGNORE INTO files VALUES (?,?,?)', (source, suffix, data))
        return True

    def local_file(self, sid, source, suffix=None):
        """Path of an upload on local disk, restored from Postgres if the disk was wiped."""
        folder = self.root / 'uploads' / sid
        found = sorted(folder.glob(source + (suffix or '.*'))) if folder.is_dir() else []
        if found:
            return found[0]
        if not self.url:
            return None
        with self.connect() as db:
            row = db.execute('''SELECT f.suffix, f.data FROM files f JOIN sources s ON s.id=f.source
                WHERE f.source=? AND s.session=?''', (source, sid)).fetchone()
        if not row or (suffix and row['suffix'] != suffix):
            return None
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (source + row['suffix'])
        path.write_bytes(bytes(row['data']))
        return path

    # --- Backup: the whole workspace as one SQLite file -----------------------
    # Restore with scripts/migrate_to_postgres.py --sqlite <file>, or use the file
    # as data/workspace/workspace.sqlite3 for local storage. Sign-in tokens are left
    # out (everyone simply signs in again).

    def export_backup(self, folder: Path, include_files=True):
        """Write folder/sourceroom-backup.sqlite3 and return its path and row counts."""
        target = Store(folder, url='')
        counts = {}
        with self.connect() as source, target.connect() as out:
            out.execute('CREATE TABLE IF NOT EXISTS files (source TEXT PRIMARY KEY, suffix TEXT NOT NULL, data BLOB NOT NULL)')
            out.execute('CREATE TABLE IF NOT EXISTS backup_info (key TEXT PRIMARY KEY, value TEXT)')
            for table, columns in BACKUP_TABLES:
                have = {r[1] for r in out.execute(f'PRAGMA table_info({table})')}
                cols = [c for c in columns if c in have]
                quoted = ', '.join(f'"{c}"' for c in cols)
                marks = ', '.join('?' for _ in cols)
                rows = source.execute(f'SELECT {quoted} FROM {table}').fetchall()
                out.executemany(f'INSERT OR IGNORE INTO {table} ({quoted}) VALUES ({marks})',
                                [[bytes(v) if isinstance(v, memoryview) else v for v in row] for row in rows])
                counts[table] = len(rows)
            files = 0
            if include_files and self.url:
                for (source_id,) in source.execute('SELECT source FROM files').fetchall():
                    row = source.execute('SELECT suffix, data FROM files WHERE source=?', (source_id,)).fetchone()
                    out.execute('INSERT OR IGNORE INTO files VALUES (?,?,?)', (source_id, row[0], bytes(row[1])))
                    files += 1
            elif include_files:
                uploads = self.root / 'uploads'
                known = {r[0] for r in source.execute('SELECT id FROM sources')}
                for file in sorted(uploads.glob('*/*')) if uploads.is_dir() else []:
                    if file.stem in known:
                        out.execute('INSERT OR IGNORE INTO files VALUES (?,?,?)', (file.stem, file.suffix.lower(), file.read_bytes()))
                        files += 1
            counts['files'] = files
            info = {'format': 'sourceroom-backup-1', 'created': str(time.time()),
                    'storage': 'postgres' if self.url else 'sqlite', 'counts': json.dumps(counts)}
            out.executemany('INSERT OR REPLACE INTO backup_info VALUES (?,?)', list(info.items()))
        out.close()
        # Copy into a fresh single file with SQLite's backup API: it includes
        # anything still in the WAL side file, and the result is opened by this
        # one connection only, so it can leave WAL mode (no -wal/-shm needed).
        final_path = folder / 'sourceroom-backup.sqlite3'
        source_db, final = sqlite3.connect(target.path), sqlite3.connect(final_path)
        try:
            source_db.backup(final)
            final.execute('PRAGMA journal_mode=DELETE')
        finally:
            source_db.close()
            final.close()
        return final_path, counts

    # --- Admin dashboard: account details and usage counts only, never chat contents.

    def admin_overview(self, days=14):
        now = time.time()
        since = now - days * 86400
        with self.connect() as db:
            one = lambda sql, *args: db.execute(sql, args).fetchone()[0]  # noqa: E731
            stats = {
                'accounts': one('SELECT COUNT(*) FROM users'),
                'new_accounts_7d': one('SELECT COUNT(*) FROM users WHERE created>?', now - 7 * 86400),
                'active_1d': one('SELECT COUNT(*) FROM users WHERE last_login>?', now - 86400),
                'active_7d': one('SELECT COUNT(*) FROM users WHERE last_login>?', now - 7 * 86400),
                'guests': one('SELECT COUNT(*) FROM sessions WHERE permanent=0'),
                'suspended': one('SELECT COUNT(*) FROM blocked'),
                'chats': one('SELECT COUNT(*) FROM conversations WHERE parent IS NULL'),
                'threads': one('SELECT COUNT(*) FROM conversations WHERE parent IS NOT NULL'),
                'questions': one("SELECT COUNT(*) FROM messages WHERE role='user'"),
                'files': one('SELECT COUNT(*) FROM sources'),
                'passages': one('SELECT COUNT(*) FROM chunks'),
            }
            quota = {r[0]: r[1] for r in db.execute('SELECT day, used FROM quota')}
            asked = [r[0] for r in db.execute("SELECT created FROM messages WHERE role='user' AND created>?", (since,))]
            if self.url:
                stats['database_bytes'] = one('SELECT pg_database_size(current_database())')
                stats['stored_file_bytes'] = one('SELECT COALESCE(SUM(LENGTH(data)), 0) FROM files')
        if not self.url:
            stats['database_bytes'] = self.path.stat().st_size if self.path.exists() else 0
            uploads = self.root / 'uploads'
            stats['stored_file_bytes'] = sum(f.stat().st_size for f in uploads.rglob('*') if f.is_file()) if uploads.is_dir() else 0
        daily = []
        for back in range(days - 1, -1, -1):
            day = time.strftime('%Y-%m-%d', time.gmtime(now - back * 86400))
            daily.append({'day': day, 'questions': 0, 'ai_calls': quota.get(day, 0)})
        index = {d['day']: d for d in daily}
        for created in asked:
            day = time.strftime('%Y-%m-%d', time.gmtime(created))
            if day in index:
                index[day]['questions'] += 1
        stats['daily'] = daily
        stats['ai_calls_today'] = daily[-1]['ai_calls']
        return stats

    def admin_users(self, search='', limit=500):
        now = time.time()
        query = """SELECT u.id, u.email, u.name, u.created, u.last_login,
            (SELECT COUNT(*) FROM conversations c WHERE c.session=u.session AND c.parent IS NULL) AS chats,
            (SELECT COUNT(*) FROM messages m WHERE m.session=u.session AND m.role='user') AS questions,
            (SELECT COUNT(*) FROM sources s WHERE s.session=u.session) AS files,
            (SELECT COUNT(*) FROM logins l WHERE l."user"=u.id AND l.expires>?) AS signed_in,
            (SELECT COUNT(*) FROM blocked b WHERE b.id=u.id) AS suspended
            FROM users u"""
        args = [now]
        if search.strip():
            query += ' WHERE LOWER(u.email) LIKE ? OR LOWER(u.name) LIKE ?'
            needle = '%' + search.strip().lower()[:100] + '%'
            args += [needle, needle]
        query += ' ORDER BY u.last_login DESC LIMIT ?'
        args.append(limit)
        with self.connect() as db:
            rows = [dict(r) for r in db.execute(query, args)]
        for row in rows:
            row['signed_in'], row['suspended'] = bool(row['signed_in']), bool(row['suspended'])
        return rows

    def user(self, user_id):
        with self.connect() as db:
            row = db.execute('SELECT id, email, name, session FROM users WHERE id=?', (user_id,)).fetchone()
            return dict(row) if row else None

    def sign_out_everywhere(self, user_id):
        with self.connect() as db:
            db.execute('DELETE FROM logins WHERE "user"=?', (user_id,))

    def suspend(self, user_id, suspended=True):
        """A suspended account is signed out and can't sign in again until restored."""
        with self.connect() as db:
            if suspended:
                db.execute('INSERT OR IGNORE INTO blocked VALUES (?,?)', (user_id, time.time()))
                db.execute('DELETE FROM logins WHERE "user"=?', (user_id,))
            else:
                db.execute('DELETE FROM blocked WHERE id=?', (user_id,))

    def reset(self):
        """Empty a Postgres test database."""
        database.reset(self.url)

    def model_call(self, maximum):
        day = time.strftime('%Y-%m-%d', time.gmtime())
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('INSERT OR IGNORE INTO quota VALUES (?,0)', (day,))
            used = db.execute('SELECT used FROM quota WHERE day=?', (day,)).fetchone()[0]
            if used >= maximum:
                left = 86400 - int(time.time()) % 86400
                hours, minutes = divmod(max(60, left) // 60, 60)
                raise ValueError(f"SourceRoom's daily AI limit ({maximum} requests) is used up. "
                                 f'It resets at 00:00 UTC, in about {hours} h {minutes} min.')
            db.execute('UPDATE quota SET used=used+1 WHERE day=?', (day,))

    def cleanup(self, days):
        import shutil
        cutoff = time.time() - days * 86400
        with self.connect() as db:
            # Guest workspaces expire; account workspaces are kept.
            expired = [r[0] for r in db.execute('SELECT id FROM sessions WHERE created<? AND permanent=0', (cutoff,))]
            db.execute('DELETE FROM sessions WHERE created<? AND permanent=0', (cutoff,))
        for sid in expired:
            path = self.root / 'uploads' / sid
            if path.is_dir():
                shutil.rmtree(path)
