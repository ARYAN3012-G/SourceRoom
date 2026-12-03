"""Optional, read-only MCP documentation search used only by Research mode.

SourceRoom is an MCP *client* here: the backend opens an outbound Streamable
HTTP connection to ONE administrator-configured documentation server and calls
at most two allowlisted read tools (a search tool and an optional docs-fetch
tool). Visitors cannot supply server URLs, tool names, commands or credentials;
the model only influences the free-text search query.
"""
import asyncio
import hashlib
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta
from urllib.parse import urlsplit

from . import config as _config  # noqa: F401  (loads .env before CONFIG is read)

# Hard ceilings. Environment values may lower these limits but never raise them.
MAX_CALLS = 3
CALL_TIMEOUT = 10.0
TOTAL_TIMEOUT = 20.0
MAX_RESULT_CHARS = 4000
MAX_TOTAL_CHARS = 10000
MAX_QUERY_CHARS = 400
DEADLINE_GRACE = 0.25  # seconds allowed for result hand-off after the total budget

# Tool-name words that indicate mutation, execution or open-ended URL fetching.
# A configured tool containing any of them is refused even if an admin lists it.
DENIED_WORDS = {
    'write', 'create', 'update', 'delete', 'remove', 'push', 'commit', 'merge', 'exec',
    'execute', 'shell', 'run', 'command', 'edit', 'patch', 'upload', 'move', 'rename',
    'put', 'post', 'set', 'insert', 'drop', 'fork', 'comment', 'url', 'browse', 'navigate',
}
TOOL_NAME = re.compile(r'^[A-Za-z0-9_.\-]{1,128}$')
URL_PATTERN = re.compile(r'https://[^\s<>"\'`)\]]+')
CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
LOCAL_HOSTS = {'127.0.0.1', 'localhost', '::1'}

log = logging.getLogger(__name__)
# Request lines are not needed in logs; credentials are sent only as headers.
for _name in ('httpx', 'httpcore', 'mcp'):
    logging.getLogger(_name).setLevel(logging.WARNING)


@dataclass(frozen=True)
class McpConfig:
    enabled: bool = False
    url: str = ''
    search_tool: str = ''
    fetch_tool: str = ''
    display_name: str = 'Documentation repository'
    source_url: str = ''
    token: str = field(default='', repr=False)
    max_calls: int = MAX_CALLS
    call_timeout: float = CALL_TIMEOUT
    total_timeout: float = TOTAL_TIMEOUT
    max_result_chars: int = MAX_RESULT_CHARS
    max_total_chars: int = MAX_TOTAL_CHARS
    error: str = ''

    @property
    def active(self):
        return self.enabled and not self.error

    @property
    def allowed_tools(self):
        return tuple(name for name in (self.search_tool, self.fetch_tool) if name)

    def fingerprint(self):
        # Used in the answer cache key. Never includes the credential.
        return [self.active, self.url, self.allowed_tools]


def tool_denied(name):
    return bool(set(re.split(r'[^a-z0-9]+', name.lower())) & DENIED_WORDS)


def _number(env, key, default, ceiling, kind=float):
    try:
        value = kind(env.get(key, default))
    except ValueError:
        value = default
    return max(kind(1) if kind is int else 0.1, min(value, ceiling))


def load_config(env=None):
    env = os.environ if env is None else env
    enabled = env.get('MCP_ENABLED', 'false').strip().lower() == 'true'
    url = env.get('MCP_SERVER_URL', '').strip()
    search_tool = env.get('MCP_SEARCH_TOOL', '').strip()
    fetch_tool = env.get('MCP_FETCH_TOOL', '').strip()
    source_url = env.get('MCP_SOURCE_URL', '').strip().rstrip('/')
    parsed = urlsplit(url)
    if not source_url and parsed.hostname == 'gitmcp.io':
        parts = [p for p in parsed.path.split('/') if p]
        if len(parts) >= 2:
            source_url = f'https://github.com/{parts[0]}/{parts[1]}'
    error = ''
    if enabled:
        if parsed.scheme != 'https' and not (parsed.scheme == 'http' and parsed.hostname in LOCAL_HOSTS):
            error = 'MCP_SERVER_URL must use https (http is allowed only for localhost).'
        elif parsed.username or parsed.password:
            error = 'Put credentials in MCP_AUTH_TOKEN, not in MCP_SERVER_URL.'
        elif not search_tool and not fetch_tool:
            error = 'Set MCP_SEARCH_TOOL (and optionally MCP_FETCH_TOOL).'
        elif any(not TOOL_NAME.match(t) or tool_denied(t) for t in (search_tool, fetch_tool) if t):
            error = 'A configured MCP tool is not an allowed read-only search/fetch tool.'
        elif source_url and urlsplit(source_url).scheme != 'https':
            error = 'MCP_SOURCE_URL must use https.'
    return McpConfig(
        enabled=enabled, url=url, search_tool=search_tool, fetch_tool=fetch_tool,
        display_name=(env.get('MCP_DISPLAY_NAME', '').strip() or 'Documentation repository')[:60],
        source_url=source_url, token=env.get('MCP_AUTH_TOKEN', '').strip(),
        max_calls=_number(env, 'MCP_MAX_CALLS', MAX_CALLS, MAX_CALLS, int),
        call_timeout=_number(env, 'MCP_CALL_TIMEOUT', CALL_TIMEOUT, CALL_TIMEOUT),
        total_timeout=_number(env, 'MCP_TOTAL_TIMEOUT', TOTAL_TIMEOUT, TOTAL_TIMEOUT),
        max_result_chars=_number(env, 'MCP_MAX_RESULT_CHARS', MAX_RESULT_CHARS, MAX_RESULT_CHARS, int),
        max_total_chars=MAX_TOTAL_CHARS, error=error)


CONFIG = load_config()


def _usable(tool, role):
    """Check a server-advertised tool before ever calling it."""
    if tool is None or tool_denied(tool.name):
        return False
    hints = tool.annotations
    if hints and (hints.destructiveHint is True or hints.readOnlyHint is False):
        return False
    schema = tool.inputSchema or {}
    required = set(schema.get('required') or [])
    if role == 'search':
        return 'query' in (schema.get('properties') or {}) and required <= {'query'}
    return not required


def _provenance(text, cfg):
    """Return the most specific trustworthy link for a result."""
    links = []
    if cfg.source_url:
        owner_repo = urlsplit(cfg.source_url).path.strip('/')
        prefixes = (cfg.source_url + '/', f'https://raw.githubusercontent.com/{owner_repo}/')
        for link in URL_PATTERN.findall(text):
            link = link.rstrip('.,;:')
            if link.startswith(prefixes) and link not in links:
                links.append(link)
    return (links[0] if len(links) == 1 else cfg.source_url), links[:5]


def _contains(exc, kind):
    if isinstance(exc, kind):
        return True
    return any(_contains(e, kind) for e in getattr(exc, 'exceptions', ()))


async def _session(cfg, queries, results, stats):
    import anyio
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    deadline = time.monotonic() + cfg.total_timeout

    def window():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        return min(cfg.call_timeout, remaining)

    headers = {'Authorization': f'Bearer {cfg.token}'} if cfg.token else {}
    used_chars, seen = 0, set()
    with anyio.fail_after(cfg.total_timeout):
        # No redirects: a credential can never be forwarded to another origin.
        async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(cfg.call_timeout),
                                     follow_redirects=False) as http:
            async with streamable_http_client(cfg.url, http_client=http) as (read, write, _):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=cfg.call_timeout)) as session:
                    with anyio.fail_after(window()):
                        await session.initialize()
                    with anyio.fail_after(window()):
                        listed = {tool.name: tool for tool in (await session.list_tools()).tools}
                    search = cfg.search_tool if _usable(listed.get(cfg.search_tool), 'search') else ''
                    fetch = cfg.fetch_tool if _usable(listed.get(cfg.fetch_tool), 'fetch') else ''
                    stats['refused'] = [t for t in cfg.allowed_tools if t not in (search, fetch)]
                    plan = [(search, {'query': q}) for q in queries] if search else []
                    if fetch:
                        plan.append((fetch, {}))
                    for name, arguments in plan:
                        if stats['calls'] >= cfg.max_calls or used_chars >= cfg.max_total_chars:
                            break
                        # The docs fetch is a fallback when searches produced nothing.
                        if name == fetch and results:
                            break
                        stats['calls'] += 1
                        timeout = window()
                        with anyio.fail_after(timeout):
                            response = await session.call_tool(name, arguments, read_timeout_seconds=timedelta(seconds=timeout))
                        if response.isError:
                            stats['failed'] += 1
                            continue
                        text = '\n'.join(part.text for part in response.content if getattr(part, 'type', '') == 'text')
                        text = CONTROL.sub('', text).strip()
                        digest = hashlib.sha256(text.encode()).hexdigest()
                        if not text or digest in seen:
                            continue
                        seen.add(digest)
                        excerpt = text[:min(cfg.max_result_chars, cfg.max_total_chars - used_chars)]
                        used_chars += len(excerpt)
                        url, links = _provenance(text, cfg)
                        query = arguments.get('query', '')
                        results.append({
                            'tool': name, 'query': query, 'excerpt': excerpt, 'url': url, 'links': links,
                            'truncated': len(excerpt) < len(text),
                            'name': f'{cfg.display_name} · docs search: {query[:80]}' if query else f'{cfg.display_name} · documentation',
                            'note': ('Server found no direct match and returned general repository documentation.'
                                     if 'no relevant documentation found' in text.lower() else ''),
                        })


def disabled_result():
    return {'status': 'disabled', 'evidence': [], 'calls': 0, 'ms': 0, 'notice': ''}


def search(queries, config=None):
    """Run the bounded MCP lookup. Never raises; always reports a status."""
    cfg = config or CONFIG
    if not cfg.enabled:
        return disabled_result()
    name = cfg.display_name
    if cfg.error:
        return {**disabled_result(), 'status': 'unavailable',
                'notice': f'{name} search is misconfigured on the server; this answer uses only your uploaded sources.'}
    clean, unique = [], set()
    for query in queries:
        query = ' '.join(str(query).split())[:MAX_QUERY_CHARS]
        if query and query.casefold() not in unique:
            unique.add(query.casefold())
            clean.append(query)
    results, stats, outcome = [], {'calls': 0, 'failed': 0, 'refused': []}, {}
    started = time.perf_counter()
    finished = threading.Event()

    def worker():
        try:
            asyncio.run(_session(cfg, clean[:cfg.max_calls], results, stats))
        except Exception as exc:  # includes ExceptionGroup from the SDK's task groups
            outcome['error'] = exc
        finally:
            finished.set()

    # Cancellation inside the SDK/httpx can lag while a TLS connection is being
    # established, so the wall-clock budget is enforced here, outside the loop.
    # An overrunning worker is abandoned and ends on its own connection timeouts.
    threading.Thread(target=worker, name='mcp-session', daemon=True).start()
    on_time = finished.wait(cfg.total_timeout + DEADLINE_GRACE)
    results, calls = list(results), stats['calls']
    status = 'ok'
    if not on_time:
        status = 'timeout'
        log.warning('MCP documentation search timeout (wall-clock budget)')
    elif 'error' in outcome:
        exc = outcome['error']
        status = 'timeout' if _contains(exc, TimeoutError) else 'unavailable'
        # Type name only: exception text may contain URLs or server-provided data.
        log.warning('MCP documentation search %s (%s)', status, type(exc).__name__)
    if status == 'ok' and not results:
        status = 'no_results'
    elif status != 'ok' and results:
        status = 'partial'
    notice = {
        'ok': '',
        'partial': f'{name} stopped responding before every MCP lookup finished; partial repository results are included.',
        'timeout': f'{name} did not respond within the MCP time limit; this answer uses only your uploaded sources.',
        'unavailable': f'{name} could not be reached over MCP; this answer uses only your uploaded sources.',
        'no_results': f'{name} returned no usable documentation for this question.',
    }[status]
    if stats['refused'] and status in ('ok', 'no_results', 'partial'):
        notice = (notice + ' Some configured tools were refused because the server did not advertise them as safe read-only tools.').strip()
    return {'status': status, 'evidence': results, 'calls': calls,
            'ms': round((time.perf_counter() - started) * 1000), 'notice': notice}
