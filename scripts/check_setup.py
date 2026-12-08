"""Check Google sign-in and Neon settings without printing any secret.

Usage (PowerShell, from the project folder):
    .venv\\Scripts\\python.exe -m scripts.check_setup
"""
import time

from src.config import settings


def mark(ok):
    return 'OK  ' if ok else 'TODO'


def main():
    print('Google sign-in')
    cid, secret = settings.google_client_id, settings.google_client_secret
    print(f'  [{mark(bool(cid))}] GOOGLE_CLIENT_ID ' + ('set' if cid else 'missing'))
    if cid and not cid.endswith('.apps.googleusercontent.com'):
        print('         It should end with .apps.googleusercontent.com; check you copied the Client ID.')
    print(f'  [{mark(bool(secret))}] GOOGLE_CLIENT_SECRET ' + ('set' if secret else 'missing'))
    base = settings.public_url or 'http://127.0.0.1:8000'
    print(f'  [{mark(True)}] Redirect URI to register in Google Cloud: {base}/auth/callback')
    if settings.public_url.startswith('https://') and not settings.secure_cookie:
        print('  [TODO] Set COOKIE_SECURE=true when the site is served over https.')

    print('\nPermanent storage (Postgres / Neon)')
    url = settings.database_url
    if not url:
        print('  [TODO] DATABASE_URL missing: chats are stored in the local SQLite file only.')
        return
    print(f'  [{mark(True)}] DATABASE_URL set (host {url.split("@")[-1].split("/")[0]})')
    if 'sslmode=require' not in url and 'localhost' not in url and '127.0.0.1' not in url:
        print('  [TODO] Add ?sslmode=require to the Neon connection string.')
    try:
        from src import database
        started = time.perf_counter()
        database.init(url)
        with database.connect(url) as db:
            users = db.execute('SELECT COUNT(*) FROM users').fetchone()[0]
            chats = db.execute('SELECT COUNT(*) FROM conversations').fetchone()[0]
            size = db.execute('SELECT pg_database_size(current_database())').fetchone()[0]
        ms = round((time.perf_counter() - started) * 1000)
        print(f'  [OK  ] Connected in {ms} ms: {users} accounts, {chats} chats, {size / 1024 / 1024:.1f} MB used'
              ' (Neon free tier: 512 MB)')
    except Exception as exc:  # report the kind of failure, never the URL
        print(f'  [FAIL] Could not connect: {type(exc).__name__}. Check the connection string and that the project is active.')


if __name__ == '__main__':
    main()
