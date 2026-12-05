"""Copy the local SQLite workspace (accounts, chats, threads, files) into Postgres.

Also restores a backup downloaded from the admin dashboard: pass it with --sqlite.

Usage (PowerShell, from the project folder; DATABASE_URL set in .env):
    .venv\\Scripts\\python.exe -m scripts.migrate_to_postgres
    .venv\\Scripts\\python.exe -m scripts.migrate_to_postgres --sqlite data\\workspace\\workspace.sqlite3

Existing rows in Postgres are kept (re-running is safe: duplicates are skipped).
Original uploads under data/workspace/uploads are copied into the files table
within FILE_STORE_MB. Nothing is deleted from the SQLite file.
"""
import argparse
import sqlite3
import sys
from pathlib import Path

from src import database
from src.config import settings

# Parents before children, so foreign keys are satisfied.
ORDER = [
    ('sessions', ['id', 'created', 'permanent']),
    ('users', ['id', 'email', 'name', 'session', 'created', 'last_login', 'terms_accepted']),
    ('logins', ['token', 'user', 'expires']),
    ('sources', ['id', 'session', 'name', 'kind', 'digest', 'url', 'status', 'error', 'created']),
    ('chunks', ['id', 'source', 'page', 'text', 'vector', 'model']),
    ('conversations', ['id', 'session', 'title', 'created', 'updated', 'parent', 'anchor', 'quote']),
    ('messages', ['id', 'session', 'role', 'content', 'meta', 'created', 'conversation']),
    ('source_chats', ['source', 'conversation']),
    ('quota', ['day', 'used']),
    ('blocked', ['id', 'created']),
    ('files', ['source', 'suffix', 'data']),  # present in admin backups
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--sqlite', default=str(settings.data_dir / 'workspace.sqlite3'))
    args = parser.parse_args()
    url = settings.database_url
    if not url:
        sys.exit('Set DATABASE_URL in .env first (your Neon connection string).')
    path = Path(args.sqlite)
    if not path.exists():
        sys.exit(f'No SQLite workspace at {path}.')
    source = sqlite3.connect(path)
    source.row_factory = sqlite3.Row
    database.init(url)
    present = {r[0] for r in source.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    with database.connect(url) as db:
        for table, columns in ORDER:
            if table not in present:
                continue
            have = {r['name'] for r in source.execute(f'PRAGMA table_info({table})')}
            cols = [c for c in columns if c in have]
            quoted = ', '.join(f'"{c}"' for c in cols)
            rows = source.execute(f'SELECT {quoted} FROM {table}').fetchall()
            marks = ', '.join('?' for _ in cols)
            for row in rows:
                values = [bytes(v) if isinstance(v, memoryview) else v for v in row]
                db.execute(f'INSERT OR IGNORE INTO {table} ({quoted}) VALUES ({marks})', values)
            print(f'{table}: {len(rows)} rows')
        # Message IDs were copied as-is; continue numbering after the highest one.
        db.execute("SELECT setval(pg_get_serial_sequence('messages', 'id'), COALESCE((SELECT MAX(id) FROM messages), 0) + 1, false)")
    copied = skipped = 0
    from src.storage import Store
    store = Store(settings.data_dir, url=url)
    uploads = settings.data_dir / 'uploads'
    for file in sorted(uploads.glob('*/*')) if uploads.is_dir() else []:
        with store.connect() as db:
            known = db.execute('SELECT 1 FROM sources WHERE id=?', (file.stem,)).fetchone()
        if not known:
            continue
        if store.save_file(file.stem, file.suffix.lower(), file.read_bytes()):
            copied += 1
        else:
            skipped += 1
    print(f'original files: {copied} copied' + (f', {skipped} over the FILE_STORE_MB budget' if skipped else ''))
    print('Done. Restart SourceRoom; it now uses Postgres.')


if __name__ == '__main__':
    main()
