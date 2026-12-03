import pytest

from src import mcp_docs


@pytest.fixture(autouse=True)
def mcp_disabled_by_default(monkeypatch):
    # A developer's .env must never make the test suite contact a real MCP server.
    monkeypatch.setattr(mcp_docs, 'CONFIG', mcp_docs.McpConfig())
