import os

# Tests never touch the database in a developer's .env (it may be the live Neon
# database). They use SQLite, or the Postgres named by TEST_DATABASE_URL, which
# is emptied before every test. This must run before any src module is imported.
os.environ['DATABASE_URL'] = os.environ.get('TEST_DATABASE_URL', '')
# Likewise a developer's Google sign-in, admin list and public URL must not
# change how the app behaves under test; tests that need them patch settings.
for name in ('GOOGLE_CLIENT_ID', 'GOOGLE_CLIENT_SECRET', 'ADMIN_EMAILS', 'PUBLIC_URL', 'ALLOW_GUEST'):
    os.environ[name] = ''

import pytest  # noqa: E402

from src import database, mcp_docs  # noqa: E402

TEST_DATABASE_URL = os.environ['DATABASE_URL']


@pytest.fixture(autouse=True)
def empty_test_database():
    if TEST_DATABASE_URL:
        database.reset(TEST_DATABASE_URL)


@pytest.fixture(autouse=True)
def mcp_disabled_by_default(monkeypatch):
    # A developer's .env must never make the test suite contact a real MCP server.
    monkeypatch.setattr(mcp_docs, 'CONFIG', mcp_docs.McpConfig())
    # Each test starts with an empty documentation cache so call counts are exact.
    mcp_docs.clear_cache()
