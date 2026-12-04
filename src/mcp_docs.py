"""Optional, read-only MCP documentation search used only by Research mode.

SourceRoom is an MCP *client* here: the backend opens outbound Streamable HTTP
connections to administrator-configured documentation servers and calls only
allowlisted read tools with administrator-fixed arguments. Visitors cannot
supply server URLs, tool names, arguments, commands or credentials. The model
influences only the free-text search query and which configured server IDs
(at most two) are relevant to a question.
"""
import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from urllib.parse import urlsplit

from . import config as _config  # noqa: F401  (loads .env before CONFIG is read)

# Hard ceilings. Configuration may lower these limits but never raise them.
MAX_CALLS = 3            # tool calls per Research request, across all servers
CALL_TIMEOUT = 10.0      # seconds per tool call
TOTAL_TIMEOUT = 20.0     # wall-clock seconds for all MCP work in one request
MAX_RESULT_CHARS = 4000  # per tool call
MAX_TOTAL_CHARS = 10000  # per request
MAX_ITEM_CHARS = 1500    # per evidence item after splitting a result
MAX_ITEMS_PER_CALL = 4
MAX_QUERY_CHARS = 400
MAX_SERVERS = 6          # configured
MAX_SERVERS_PER_REQUEST = 2
DEADLINE_GRACE = 0.25    # seconds allowed for result hand-off after the total budget
QUERY = '{query}'
# Public documentation results are shared across visitors for a short time: the
# cache key holds only the server, its tool arguments and the search query, so
# nothing from a user's workspace or identity can be served to someone else.
CACHE_TTL = float(os.getenv('MCP_CACHE_SECONDS', '600'))
CACHE_SIZE = 256

# Tool-name words that indicate mutation, execution or open-ended URL fetching.
# A configured tool containing any of them is refused even if an admin lists it.
DENIED_WORDS = {
    'write', 'create', 'update', 'delete', 'remove', 'push', 'commit', 'merge', 'exec',
    'execute', 'shell', 'run', 'command', 'edit', 'patch', 'upload', 'move', 'rename',
    'put', 'post', 'set', 'insert', 'drop', 'fork', 'comment', 'url', 'browse', 'navigate',
}
TOOL_NAME = re.compile(r'^[A-Za-z0-9_.\-]{1,128}$')
SERVER_ID = re.compile(r'^[a-z0-9_\-]{1,32}$')
ENV_NAME = re.compile(r'^[A-Z][A-Z0-9_]{0,63}$')
URL_PATTERN = re.compile(r'https://[^\s<>"\'`)\]]+')
CONTROL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
LOCAL_HOSTS = {'127.0.0.1', 'localhost', '::1'}
TEXT_FIELDS = ('content', 'context', 'text', 'snippet', 'description', 'summary')
LINK_FIELDS = ('url', 'contentUrl', 'link', 'href', 'source')

log = logging.getLogger(__name__)
# Request lines are not needed in logs; credentials are sent only as headers.
for _name in ('httpx', 'httpcore', 'mcp'):
    logging.getLogger(_name).setLevel(logging.WARNING)


@dataclass(frozen=True)
class ToolSpec:
    tool: str
    arguments: tuple = ()  # (key, value) pairs; QUERY marks where the query goes

    def build(self, query=''):
        return {k: (query if v == QUERY else v) for k, v in self.arguments}


@dataclass(frozen=True)
class McpServer:
    id: str
    name: str
    url: str
    search: ToolSpec | None = None
    fetch: ToolSpec | None = None
    description: str = ''
    source_url: str = ''
    link_prefixes: tuple = ()
    token: str = field(default='', repr=False)
    default: bool = True

    @property
    def allowed_tools(self):
        return tuple(spec.tool for spec in (self.search, self.fetch) if spec)


@dataclass(frozen=True)
class McpConfig:
    enabled: bool = False
    servers: tuple = ()
    max_calls: int = MAX_CALLS
    call_timeout: float = CALL_TIMEOUT
    total_timeout: float = TOTAL_TIMEOUT
    max_result_chars: int = MAX_RESULT_CHARS
    max_total_chars: int = MAX_TOTAL_CHARS
    error: str = ''

    @property
    def active(self):
        return self.enabled and not self.error and bool(self.servers)

    @property
    def display_name(self):
        return ', '.join(s.name for s in self.servers) or 'Documentation search'

    def catalog(self):
        return [{'id': s.id, 'name': s.name, 'description': s.description} for s in self.servers]

    def fingerprint(self):
        # Used in the answer cache key. Never includes credentials.
        return [self.active] + [[s.id, s.url, s.allowed_tools] for s in self.servers]


def tool_denied(name):
    return bool(set(re.split(r'[^a-z0-9]+', name.lower())) & DENIED_WORDS)


def _number(raw, default, ceiling, kind=float):
    try:
        value = kind(raw if raw not in (None, '') else default)
    except (TypeError, ValueError):
        value = default
    return max(kind(1) if kind is int else 0.1, min(value, ceiling))


def _safe_url(url):
    parsed = urlsplit(url)
    if parsed.username or parsed.password:
        return False
    return parsed.scheme == 'https' and bool(parsed.hostname) or (parsed.scheme == 'http' and parsed.hostname in LOCAL_HOSTS)


def _tool_spec(raw, role):
    """Validate an admin tool spec. Search must place {query} in exactly one
    argument; every other argument is a fixed literal."""
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = {'tool': raw, 'arguments': {'query': QUERY} if role == 'search' else {}}
    tool = str(raw.get('tool', '')).strip()
    arguments = raw.get('arguments', {}) or {}
    if not TOOL_NAME.match(tool) or tool_denied(tool) or not isinstance(arguments, dict) or len(arguments) > 8:
        raise ValueError('A configured MCP tool is not an allowed read-only search/fetch tool.')
    placeholders = 0
    for key, value in arguments.items():
        if not isinstance(key, str) or not TOOL_NAME.match(key):
            raise ValueError('MCP tool argument names must be simple identifiers.')
        if value == QUERY:
            placeholders += 1
        elif isinstance(value, str) and ('{' in value or len(value) > 200):
            raise ValueError('MCP tool arguments may only use the exact {query} placeholder.')
        elif not isinstance(value, (str, int, float, bool)):
            raise ValueError('MCP tool arguments must be fixed strings, numbers or booleans.')
    if placeholders != (1 if role == 'search' else 0):
        raise ValueError('A search tool needs exactly one {query} argument; a fetch tool needs none.')
    return ToolSpec(tool, tuple(sorted(arguments.items())))


def _server(raw, env):
    sid = str(raw.get('id', '')).strip()
    url = str(raw.get('url', '')).strip()
    if not SERVER_ID.match(sid):
        raise ValueError('MCP server ids must be 1-32 lowercase letters, digits, - or _.')
    if not _safe_url(url):
        raise ValueError(f'MCP server "{sid}" must use https (http only for localhost) with no credentials in the URL.')
    search, fetch = _tool_spec(raw.get('search'), 'search'), _tool_spec(raw.get('fetch'), 'fetch')
    if not search and not fetch:
        raise ValueError(f'MCP server "{sid}" needs a search or fetch tool.')
    source_url = str(raw.get('source_url', '')).strip().rstrip('/')
    parsed = urlsplit(url)
    if not source_url and parsed.hostname == 'gitmcp.io':
        parts = [p for p in parsed.path.split('/') if p]
        if len(parts) >= 2:
            source_url = f'https://github.com/{parts[0]}/{parts[1]}'
    prefixes = [str(p).strip() for p in raw.get('link_prefixes', []) or []]
    if source_url:
        prefixes.append(source_url + '/')
        if source_url.startswith('https://github.com/'):
            prefixes.append('https://raw.githubusercontent.com/' + source_url.removeprefix('https://github.com/') + '/')
    if any(urlsplit(p).scheme != 'https' for p in prefixes) or (source_url and urlsplit(source_url).scheme != 'https'):
        raise ValueError(f'MCP server "{sid}" links must use https.')
    token_env = str(raw.get('token_env', '')).strip()
    if token_env and not ENV_NAME.match(token_env):
        raise ValueError(f'MCP server "{sid}" token_env must name an environment variable.')
    return McpServer(id=sid, name=str(raw.get('name') or sid).strip()[:60], url=url, search=search, fetch=fetch,
                     description=str(raw.get('description', '')).strip()[:200], source_url=source_url,
                     link_prefixes=tuple(dict.fromkeys(prefixes)), token=env.get(token_env, '').strip() if token_env else '',
                     default=bool(raw.get('default', True)))


def load_config(env=None, servers_file=None):
    env = os.environ if env is None else env
    enabled = env.get('MCP_ENABLED', 'false').strip().lower() == 'true'
    limits = dict(
        max_calls=_number(env.get('MCP_MAX_CALLS'), MAX_CALLS, MAX_CALLS, int),
        call_timeout=_number(env.get('MCP_CALL_TIMEOUT'), CALL_TIMEOUT, CALL_TIMEOUT),
        total_timeout=_number(env.get('MCP_TOTAL_TIMEOUT'), TOTAL_TIMEOUT, TOTAL_TIMEOUT),
        max_result_chars=_number(env.get('MCP_MAX_RESULT_CHARS'), MAX_RESULT_CHARS, MAX_RESULT_CHARS, int))
    if not enabled:
        return McpConfig(enabled=False, **limits)
    raw_servers = []
    try:
        path = servers_file or env.get('MCP_SERVERS_FILE', '').strip()
        if path:
            raw_servers = json.loads(Path(path).read_text(encoding='utf-8'))
            if not isinstance(raw_servers, list):
                raise ValueError('MCP_SERVERS_FILE must contain a JSON list of servers.')
        if env.get('MCP_SERVER_URL', '').strip():
            # Single-server .env settings remain supported.
            raw_servers.insert(0, {
                'id': 'docs', 'name': env.get('MCP_DISPLAY_NAME', '').strip() or 'Documentation repository',
                'url': env['MCP_SERVER_URL'].strip(), 'description': 'Documentation repository',
                'search': env.get('MCP_SEARCH_TOOL', '').strip() or None,
                'fetch': env.get('MCP_FETCH_TOOL', '').strip() or None,
                'source_url': env.get('MCP_SOURCE_URL', '').strip(),
                'token_env': 'MCP_AUTH_TOKEN' if env.get('MCP_AUTH_TOKEN', '').strip() else ''})
        if not raw_servers:
            raise ValueError('Set MCP_SERVER_URL or MCP_SERVERS_FILE.')
        if len(raw_servers) > MAX_SERVERS:
            raise ValueError(f'Configure at most {MAX_SERVERS} MCP servers.')
        servers = tuple(_server(item if isinstance(item, dict) else {}, env) for item in raw_servers)
        if len({s.id for s in servers}) != len(servers):
            raise ValueError('MCP server ids must be unique.')
    except (OSError, ValueError) as exc:  # JSONDecodeError is a ValueError
        return McpConfig(enabled=True, error=str(exc)[:200], **limits)
    return McpConfig(enabled=True, servers=servers, **limits)


CONFIG = load_config()


def _usable(tool, spec):
    """Check a server-advertised tool against its admin spec before calling it."""
    if tool is None or spec is None or tool_denied(tool.name):
        return False
    hints = tool.annotations
    if hints and (hints.destructiveHint is True or hints.readOnlyHint is False):
        return False
    schema = tool.inputSchema or {}
    properties = set((schema.get('properties') or {}).keys())
    supplied = {key for key, _ in spec.arguments}
    return supplied <= properties and set(schema.get('required') or []) <= supplied


def _allowed(link, server):
    link = link.rstrip('.,;:')
    return link if any(link.startswith(prefix) for prefix in server.link_prefixes) else ''


def _links(text, server):
    found = []
    for link in URL_PATTERN.findall(text):
        link = _allowed(link, server)
        if link and link not in found:
            found.append(link)
    return found


def _json_records(value, depth=0):
    """Find the first list of result-like objects in a JSON payload."""
    if depth > 4:
        return None
    if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
        if any(any(k in v for k in TEXT_FIELDS) for v in value):
            return value
    children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
    for child in children:
        found = _json_records(child, depth + 1)
        if found:
            return found
    return None


def split_result(text, structured, server):
    """Split one tool result into evidence items, each with its own link when the
    server provides one inside the configured link prefixes."""
    records = _json_records(structured) if structured is not None else None
    if not records:
        try:
            records = _json_records(json.loads(text))
        except ValueError:
            records = None
    items = []
    if records:
        for record in records:
            body = next((str(record[k]) for k in TEXT_FIELDS if record.get(k)), '')
            link = next((_allowed(str(record[k]), server) for k in LINK_FIELDS if isinstance(record.get(k), str)), '')
            items.append({'title': str(record.get('title') or record.get('name') or '')[:120], 'text': body, 'url': link})
    elif len(re.findall(r'^Source: https://', text, re.M)) >= 2:
        # Markdown sections that each name a source page (e.g. Context7).
        for section in re.split(r'\n(?=#{2,3} )', text):
            match = re.search(r'^#{2,3} (.+)$', section, re.M)
            source = re.search(r'^Source: (https://\S+)', section, re.M)
            if items and not source:
                # A subsection without its own source belongs to the section above it.
                items[-1]['text'] += '\n' + section
                continue
            items.append({'title': match.group(1).strip()[:120] if match else '',
                          'text': section, 'url': _allowed(source.group(1), server) if source else ''})
    else:
        links = _links(text, server)
        items.append({'title': '', 'text': text, 'url': links[0] if len(links) == 1 else '', 'links': links[:5]})
    merged = {}
    for item in items:
        item['text'] = CONTROL.sub('', item['text']).strip()
        if not item['text']:
            continue
        key = item['url'] or id(item)
        if key in merged:
            merged[key]['text'] += '\n\n' + item['text']
        else:
            merged[key] = item
    return list(merged.values())[:MAX_ITEMS_PER_CALL]


class Budget:
    """Request-wide limits shared by concurrent server sessions."""

    def __init__(self, cfg):
        self.lock = threading.Lock()
        self.calls, self.chars = 0, 0
        self.max_calls, self.max_chars = cfg.max_calls, cfg.max_total_chars
        self.deadline = time.monotonic() + cfg.total_timeout
        self.call_timeout = cfg.call_timeout

    def take_call(self):
        with self.lock:
            if self.calls >= self.max_calls or self.chars >= self.max_chars:
                return False
            self.calls += 1
            return True

    def take_chars(self, wanted):
        with self.lock:
            granted = max(0, min(wanted, self.max_chars - self.chars))
            self.chars += granted
            return granted

    def window(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError
        return min(self.call_timeout, remaining)


async def _session(cfg, server, queries, budget, results, stats):
    import anyio
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    headers = {'Authorization': f'Bearer {server.token}'} if server.token else {}
    seen = set()
    with anyio.fail_after(max(.01, budget.deadline - time.monotonic())):
        # No redirects: a credential can never be forwarded to another origin.
        async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(cfg.call_timeout),
                                     follow_redirects=False) as http:
            async with streamable_http_client(server.url, http_client=http) as (read, write, _):
                async with ClientSession(read, write, read_timeout_seconds=timedelta(seconds=cfg.call_timeout)) as session:
                    with anyio.fail_after(budget.window()):
                        await session.initialize()
                    with anyio.fail_after(budget.window()):
                        listed = {tool.name: tool for tool in (await session.list_tools()).tools}
                    search = server.search if server.search and _usable(listed.get(server.search.tool), server.search) else None
                    fetch = server.fetch if server.fetch and _usable(listed.get(server.fetch.tool), server.fetch) else None
                    stats['refused'] += [t for t in server.allowed_tools if t not in {s.tool for s in (search, fetch) if s}]
                    plan = [(search, q) for q in queries] if search else []
                    if fetch:
                        plan.append((fetch, ''))
                    for spec, query in plan:
                        # The fetch tool is a fallback when this server's searches found nothing.
                        if spec is fetch and results:
                            break
                        if not budget.take_call():
                            break
                        stats['calls'] += 1
                        timeout = budget.window()
                        with anyio.fail_after(timeout):
                            response = await session.call_tool(spec.tool, spec.build(query),
                                                               read_timeout_seconds=timedelta(seconds=timeout))
                        if response.isError:
                            stats['failed'] += 1
                            continue
                        text = '\n'.join(part.text for part in response.content if getattr(part, 'type', '') == 'text')
                        digest = hashlib.sha256(text.encode()).hexdigest()
                        if not text.strip() or digest in seen:
                            continue
                        seen.add(digest)
                        no_match = 'no relevant documentation found' in text.lower()
                        call_chars = cfg.max_result_chars
                        for item in split_result(text, response.structuredContent, server):
                            size = budget.take_chars(min(MAX_ITEM_CHARS, call_chars, len(item['text'])))
                            if size <= 0:
                                break
                            call_chars -= size
                            label = item['title'] or (f'search: {query[:80]}' if query else 'documentation')
                            results.append({
                                'server': server.id, 'tool': spec.tool, 'query': query,
                                'name': f'{server.name} · {label}', 'excerpt': item['text'][:size],
                                'truncated': size < len(item['text']), 'url': item['url'] or server.source_url,
                                'links': item.get('links') or ([item['url']] if item['url'] else []),
                                'note': ('Server found no direct match and returned general repository documentation.'
                                         if no_match else ''),
                            })
                            if call_chars <= 0:
                                break


def _contains(exc, kind):
    if isinstance(exc, kind):
        return True
    return any(_contains(e, kind) for e in getattr(exc, 'exceptions', ()))


_CACHE = {}
_CACHE_LOCK = threading.Lock()


def _cache_key(server, queries):
    spec = [server.id, server.url, repr(server.search), repr(server.fetch), sorted(q.casefold() for q in queries)]
    return hashlib.sha256(json.dumps(spec).encode()).hexdigest()


def _cache_get(key):
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and time.monotonic() - hit[0] < CACHE_TTL:
            return [dict(item) for item in hit[1]]
        _CACHE.pop(key, None)
    return None


def _cache_put(key, items):
    if CACHE_TTL <= 0:
        return
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic(), [dict(item) for item in items])
        while len(_CACHE) > CACHE_SIZE:
            _CACHE.pop(next(iter(_CACHE)))


def clear_cache():
    with _CACHE_LOCK:
        _CACHE.clear()


def disabled_result():
    return {'status': 'disabled', 'evidence': [], 'calls': 0, 'ms': 0, 'notice': '', 'servers': {}, 'cached': []}


def choose_servers(cfg, requested=None):
    """Servers for one request: planner-chosen IDs that exist in the admin
    configuration (unknown IDs are ignored), else the configured defaults."""
    by_id = {s.id: s for s in cfg.servers}
    chosen = [by_id[i] for i in dict.fromkeys(requested or []) if isinstance(i, str) and i in by_id]
    if not chosen:
        chosen = [s for s in cfg.servers if s.default] or list(cfg.servers[:1])
    return chosen[:MAX_SERVERS_PER_REQUEST]


def search(queries, config=None, server_ids=None):
    """Run the bounded MCP lookup. Never raises; always reports a status."""
    cfg = config or CONFIG
    if not cfg.enabled:
        return disabled_result()
    if cfg.error or not cfg.servers:
        return {**disabled_result(), 'status': 'unavailable',
                'notice': 'Documentation search is misconfigured on the server; this answer uses only your uploaded sources.'}
    clean, unique = [], set()
    for query in queries:
        query = ' '.join(str(query).split())[:MAX_QUERY_CHARS]
        if query and query.casefold() not in unique:
            unique.add(query.casefold())
            clean.append(query)
    servers = choose_servers(cfg, server_ids)
    # Spread at most max_calls (server, query) pairs so each chosen server gets a turn.
    assignments = {s.id: [] for s in servers}
    pairs = [(s, q) for q in clean or [''] for s in servers][:cfg.max_calls]
    for server, query in pairs:
        if query:
            assignments[server.id].append(query)
    budget = Budget(cfg)
    started = time.perf_counter()
    workers, cached = {}, {}
    for server in servers:
        state = {'results': [], 'stats': {'calls': 0, 'failed': 0, 'refused': []}, 'error': None,
                 'done': threading.Event(), 'key': _cache_key(server, assignments[server.id])}
        hit = _cache_get(state['key'])
        if hit is not None:
            # A cached lookup costs no tool call but still counts toward the size budget.
            for item in hit:
                size = budget.take_chars(len(item['excerpt']))
                if size <= 0:
                    break
                state['results'].append({**item, 'excerpt': item['excerpt'][:size],
                                         'truncated': item['truncated'] or size < len(item['excerpt'])})
            state['cached'] = True
            state['done'].set()
            workers[server.id] = state
            continue

        def worker(server=server, state=state):
            try:
                asyncio.run(_session(cfg, server, assignments[server.id], budget, state['results'], state['stats']))
            except Exception as exc:  # includes ExceptionGroup from the SDK's task groups
                state['error'] = exc
            finally:
                state['done'].set()

        workers[server.id] = state
        # Cancellation inside the SDK/httpx can lag while a TLS connection is being
        # established, so the wall-clock budget is enforced here, outside the loop.
        # An overrunning worker is abandoned and ends on its own connection timeouts.
        threading.Thread(target=worker, name=f'mcp-{server.id}', daemon=True).start()
    hard_deadline = time.monotonic() + cfg.total_timeout + DEADLINE_GRACE
    evidence, statuses, calls, refused = [], {}, 0, []
    for server in servers:
        state = workers[server.id]
        on_time = state['done'].wait(max(0, hard_deadline - time.monotonic()))
        items = list(state['results'])
        calls += state['stats']['calls']
        refused += state['stats']['refused']
        if not on_time:
            status = 'timeout'
        elif state['error'] is not None:
            status = 'timeout' if _contains(state['error'], TimeoutError) else 'unavailable'
        else:
            status = 'ok' if items else 'no_results'
            if not state.get('cached') and items and not state['stats']['failed']:
                _cache_put(state['key'], items)
        if status in ('timeout', 'unavailable'):
            # Type name only: exception text may contain URLs or server-provided data.
            log.warning('MCP server %s %s (%s)', server.id, status,
                        type(state['error']).__name__ if state['error'] else 'wall-clock budget')
            if items:
                status = 'partial'
        statuses[server.id] = status
        evidence += items
    return {'status': _overall(statuses), 'evidence': evidence, 'calls': calls,
            'ms': round((time.perf_counter() - started) * 1000), 'servers': statuses,
            'cached': sorted(i for i, st in workers.items() if st.get('cached')),
            'notice': _notice(servers, statuses, refused)}


def _overall(statuses):
    values = set(statuses.values())
    if values <= {'ok'}:
        return 'ok'
    if values & {'ok', 'partial'}:
        return 'partial' if values & {'timeout', 'unavailable', 'partial'} else 'ok'
    if values == {'no_results'}:
        return 'no_results'
    if 'timeout' in values:
        return 'timeout'
    return 'unavailable' if 'unavailable' in values else 'no_results'


def _notice(servers, statuses, refused):
    names = {s.id: s.name for s in servers}
    def who(*kinds):
        return ', '.join(names[i] for i, st in statuses.items() if st in kinds)
    have_results = any(st in ('ok', 'partial') for st in statuses.values())
    rest = 'results from the other documentation sources are included.' if have_results else \
        'this answer uses only your uploaded sources.'
    parts = []
    if who('timeout'):
        parts.append(f'{who("timeout")} did not respond within the MCP time limit; {rest}')
    if who('unavailable'):
        parts.append(f'{who("unavailable")} could not be reached over MCP; {rest}')
    if who('partial'):
        parts.append(f'{who("partial")} stopped responding before every MCP lookup finished; partial results are included.')
    if who('no_results'):
        parts.append(f'{who("no_results")} returned no usable documentation for this question.')
    if refused:
        parts.append('Some configured tools were refused because the server did not advertise them as safe read-only tools.')
    return ' '.join(parts)
