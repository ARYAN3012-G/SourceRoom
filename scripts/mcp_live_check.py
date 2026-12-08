"""Live MCP verification against the servers configured in .env (admin tool).

Makes no Gemini/Ollama calls: the planner and generator are stubbed, so it
costs no AI quota. It does contact the configured MCP servers.

    .venv\\Scripts\\python.exe -m scripts.mcp_live_check
    .venv\\Scripts\\python.exe -m scripts.mcp_live_check --latency   # also measure Research overhead
"""
import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

from src import mcp_docs

SAMPLES = {
    'repo': 'How do I run the app locally?', 'docs': 'How do I run the app locally?',
    'fastapi': 'How do I stream a response?', 'mslearn': 'Azure Functions Python timeout',
    'aws': 'Lambda maximum timeout',
}


async def list_tools(cfg, server):
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    headers = {'Authorization': f'Bearer {server.token}'} if server.token else {}
    async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(cfg.call_timeout), follow_redirects=False) as http:
        async with streamable_http_client(server.url, http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                info = await session.initialize()
                return info, (await session.list_tools()).tools


def research_latency(cfg, rounds):
    """Median time until evidence is ready (before generation), MCP off vs on."""
    from src import pipeline
    from src.config import settings
    from src.main import ChatInput
    from src.retrieval import embed
    from src.storage import Store
    pipeline.llm.complete = lambda prompt, **k: json.dumps({'queries': [json.loads(prompt)['question'].split(' (')[0]]})
    pipeline.llm.stream = lambda *a, **k: iter(['stub answer [S1]'])
    with tempfile.TemporaryDirectory() as folder:
        store = Store(Path(folder), url='')  # never the live DATABASE_URL
        sid = store.create_session()
        source, _ = store.add_source(sid, 'notes.txt', 'text', 'live-check')
        texts = ['Run the app with uvicorn src.main:app on port 8000.', 'Citations use stable evidence IDs like S1.']
        store.save_chunks(sid, source, [{'page': 1, 'text': t} for t in texts], embed(texts), settings.embedding_model, 100)
        embed(['warm'], query=True)
        timings = {}
        questions = list(dict.fromkeys(SAMPLES.values()))
        for label, config in (('mcp_off', mcp_docs.McpConfig()), ('mcp_on', cfg)):
            mcp_docs.CONFIG = config
            values = []
            for i in range(rounds):
                pipeline.CACHE.clear()
                started = time.perf_counter()
                question = f'{questions[i % len(questions)]} ({label} {i})'
                for event in pipeline.answer(store, sid, ChatInput(question=question, mode='research', rerank=False)):
                    if event['type'] == 'evidence':
                        values.append(round((time.perf_counter() - started) * 1000))
                    if event['type'] == 'done':
                        print(f"  {label} run {i+1}: evidence {values[-1]} ms · {event['metrics']['route']}")
            timings[label] = statistics.median(values)
        return timings


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--latency', action='store_true', help='also measure Research time-to-evidence with MCP off vs on')
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    cfg = mcp_docs.CONFIG
    if not cfg.enabled:
        sys.exit('MCP_ENABLED is not true in .env; nothing to check.')
    if cfg.error:
        sys.exit('MCP configuration error: ' + cfg.error)
    print(f'{len(cfg.servers)} server(s); limits: {cfg.max_calls} calls, {cfg.call_timeout:g} s/call, {cfg.total_timeout:g} s total')
    for server in cfg.servers:
        print(f'\n## {server.name} [{server.id}] · default={server.default} · token: {"set" if server.token else "none"}')
        started = time.perf_counter()
        try:
            info, tools = asyncio.run(list_tools(cfg, server))
        except Exception as exc:
            print(f'  connection failed ({type(exc).__name__})')
            continue
        print(f'  connected: {info.serverInfo.name} {info.serverInfo.version}, protocol {info.protocolVersion}, '
              f'{round((time.perf_counter() - started) * 1000)} ms')
        for tool in tools:
            spec = server.search if server.search and tool.name == server.search.tool else \
                server.fetch if server.fetch and tool.name == server.fetch.tool else None
            print(f'  {"ALLOWED" if spec and mcp_docs._usable(tool, spec) else "blocked"}  {tool.name}')
        question = SAMPLES.get(server.id, 'getting started')
        result = mcp_docs.search([question], cfg, [server.id])
        chars = sum(len(e['excerpt']) for e in result['evidence'])
        print(f"  search {question!r}: status={result['status']} calls={result['calls']} {result['ms']} ms chars={chars}")
        for item in result['evidence']:
            print(f"   - {item['name'][:80]} -> {item['url'] or '(no link)'}{' [no direct match]' if item['note'] else ''}")
        if result['notice']:
            print('  notice:', result['notice'])
    if args.latency:
        print('\nResearch time-to-evidence (local retrieval + default MCP servers, generation stubbed):')
        timings = research_latency(cfg, args.rounds)
        print(f"  median MCP off {timings['mcp_off']} ms · MCP on {timings['mcp_on']} ms · "
              f"added {timings['mcp_on'] - timings['mcp_off']} ms")


if __name__ == '__main__':
    main()
