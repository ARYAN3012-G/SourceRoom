# SourceRoom — Multilingual RAG Workspace

Chat normally, and add PDFs, Word, PowerPoint, Excel/CSV, HTML, EPUB, text or websites to any chat at any time: answers use your files with page citations when they are relevant, and general knowledge when they are not. The black gradient interface includes separate saved conversations, new-chat, rename, search, delete and resume controls. This replaces the generated Streamlit app with a maintainable FastAPI application. The notebook now launches this same implementation.

## Run locally on Windows

Python 3.11+ is recommended (Docker and CI use 3.11). Python 3.10 still works and is tested in CI, but security fixes for Pillow 13 and filelock 4.2 need 3.11, so 3.10 installs stay on older versions with known CVEs. From the project directory:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env  # only if you do not already have .env
.venv\Scripts\python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8000 --workers 1 --no-proxy-headers
```

Open http://127.0.0.1:8000. Set `GEMINI_API_KEY` in `.env` for hosted generation and image analysis. Existing `.env` values are preserved, including `GEMINI_MODEL`; update the model if your API reports it unavailable. Do not commit or paste your key into the browser.

Local generation is also implemented: run an Ollama model with image support, set `LLM_PROVIDER=ollama`, `OLLAMA_URL=http://127.0.0.1:11434`, and `OLLAMA_MODEL` to the installed model. Its runtime/model download is separate and has not been provisioned automatically. Local inference speed depends on model size, context and quantization.

For your RTX 4070 Laptop GPU (8 GB VRAM / 16 GB system RAM), install a CUDA-enabled PyTorch build appropriate for the driver. The existing environment has CUDA available. Set `MODEL_DEVICE=cuda` for embeddings and reranking. Leave CPU mode for hosts without a GPU. Avoid loading a large local generator alongside every optional model at once.

```powershell
$env:MODEL_DEVICE = 'cuda'
.venv\Scripts\python.exe -m scripts.warmup
```

The first run downloads the multilingual embedding and reranking models. Subsequent runs reuse Hugging Face's local cache. Warmup in a separate process downloads the models but the app still loads them into its own memory on first use; set `WARM_MODELS=true` to warm the server during startup.

## Public demo from your laptop (no rented server)

Cloudflare Quick Tunnels provide a temporary HTTPS address without a domain/account. Install the official Windows binary into `.tools/cloudflared.exe`:

```powershell
New-Item -ItemType Directory -Force .tools
Invoke-WebRequest https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe -OutFile .tools/cloudflared.exe
powershell -ExecutionPolicy Bypass -File .\demo.ps1
```

Stop any earlier server using port 8000 first. The launcher uses GPU retrieval, Gemini 3.5 Flash-Lite, warmed models, secure cookies, one server worker and a loopback-only origin. This model override is only for the demo process; your existing .env is not changed. Keep the terminal and laptop running. Share the printed HTTPS link; Ctrl+C stops the demo. The hostname changes when the tunnel restarts. Quick Tunnels have no uptime guarantee and do not support SSE; this app uses fetch-based NDJSON streaming instead. Verify streaming through the actual tunnel before expecting a latency guarantee. [Cloudflare documentation](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

No paid service is enabled by this project. Hosted Gemini availability depends on your account's quota and billing configuration; use a key/project without paid billing for a strict zero-spend demo. A persistent daily server request ceiling defaults to 200 model calls. Public visitors can exhaust that quota. This is a bounded demo, not a production availability or abuse-prevention guarantee.

## One chat for everything

There are no modes to switch. For each message SourceRoom checks the chat's files (hybrid search, then the cross-encoder):

- **No files in the chat, or nothing relevant** (every passage below the calibrated relevance cutoff): a normal answer. The model is told which files exist, so it can say a file doesn't mention something.
- **Relevant passages:** the hybrid prompt answers from them with `[S1]` citations, and anything the files don't cover is answered from general knowledge and labelled as such. "What is AIML, and does my resume mention it?" gets both.

**Files belong to the chat they were added in** (the + button: upload a document, add a link, or manage the chat's files). Threads use their parent chat's files. Adding the same file to another chat reuses it without processing it again. Removing a file from a chat deletes it once no chat uses it, and deleting a chat deletes the files only it used. Files uploaded before this change are not tied to a chat and stay available in every chat.

**Markdown conversion.** Office files, CSV, HTML and EPUB are converted with Microsoft [MarkItDown](https://github.com/microsoft/markitdown) (one page per slide or sheet). PDFs are converted per page with `pymupdf4llm`, so page citations and highlights keep working. Large tables are split into row groups that repeat the header row. The zip-bomb limits run before any converter, and the built-in extractors are the fallback.

The API still accepts `mode: "chat" | "fast" | "research"` (Research = planned multi-query search plus optional MCP documentation search) for scripts and tests. The app sends `auto`.

**Threads.** To discuss one point without derailing a chat, open a thread. Use **Reply in thread** under any message, or select text inside a message and click **Discuss in thread**. A side panel opens with its own history and composer. The model sees the quoted point and the parent chat up to that message as context, and the main chat is untouched. Threads show as reply chips under their message and a 💬 count in the sidebar. They persist with the chat, and clearing or deleting the chat removes them. Threads can't be nested. On narrow screens the panel slides over the chat.

Each conversation has isolated message history, an automatic title and saved response settings. Use New chat or reopen a chat from the sidebar. Existing single-chat history migrates to "Previous conversation". Each chat keeps its own files; ticked files are remembered with each successful chat response. Renaming, searching, deleting, clearing, and exporting chats are supported. History still follows the seven-day anonymous-session retention; it is not an account-based, cross-device service. A new temporary tunnel hostname has a different browser cookie scope, so previous-domain sessions do not automatically transfer.

## Optional: repository documentation search in Research mode (MCP)

*The app no longer shows a Research option; this applies to API requests with `mode: "research"`.*

Research mode can also search one documentation repository through the [Model Context Protocol](https://modelcontextprotocol.io). It is **disabled by default**. Chat and Documents modes never contact the MCP server.

**Role.** SourceRoom is an MCP **client**. The backend connects outbound over Streamable HTTP, using the official `mcp` Python SDK, to one server that the administrator configures in `.env`. SourceRoom does not expose an MCP server of its own. Visitors cannot supply server URLs, tool names, commands or credentials. The model influences only the free-text search query. Local (stdio) servers are not supported, so no command is ever launched.

**Default target.** [GitMCP](https://gitmcp.io) for this repository. It is free, needs no account or key, and works only with public GitHub repositories.

### Setup

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-optional.txt   # installs mcp==1.30.0
```

Add the following to `.env`. `.env.example` has the same settings with comments.

```ini
MCP_ENABLED=true
MCP_SERVER_URL=https://gitmcp.io/ARYAN3012-G/multi-pdf-rag-chat
MCP_SEARCH_TOOL=search_multi_pdf_rag_docs
MCP_FETCH_TOOL=fetch_multi_pdf_rag_docs
MCP_DISPLAY_NAME=SourceRoom repository
```

Restart the server, then verify against the real server. The check makes no Gemini calls and uses no AI quota:

```powershell
.venv\Scripts\python.exe -m scripts.mcp_live_check --latency
```

The check prints the tools the server advertises and whether each is allowed or blocked. It then runs sample searches and measures Research time-to-evidence with MCP off and on. For Docker builds, add `--build-arg WITH_MCP=true`.

### Multiple documentation servers

To search more than one documentation source, copy `mcp_servers.example.json` to `mcp_servers.json` and set the following in `.env`:

```ini
MCP_ENABLED=true
MCP_SERVERS_FILE=mcp_servers.json
```

The example file contains four free servers that need no key. Each was verified live on 4 December 2026:

| id | Server | Allowed tool | Citations link to |
| --- | --- | --- | --- |
| `repo` | GitMCP for this repository | `search_multi_pdf_rag_docs` (+ `fetch_multi_pdf_rag_docs` fallback) | the GitHub repository |
| `fastapi` | Context7, FastAPI library | `query-docs` with a fixed `libraryId` | the exact fastapi.tiangolo.com page |
| `mslearn` | Microsoft Learn | `microsoft_docs_search` | each learn.microsoft.com article |
| `aws` | AWS Knowledge | `aws___search_documentation` (limit 3) | each docs.aws.amazon.com page |

Each server entry includes:
- `id`, `name` and `description`. Only these are shown to the planner.
- `url`.
- A `search` tool with an **argument template**. Exactly one argument is `"{query}"`; every other argument is a fixed literal set by the admin.
- An optional `fetch` tool, with no `{query}`.
- `link_prefixes`: the only URL prefixes allowed as citation links.
- `source_url`: the fallback link.
- `token_env`: optional. It names an environment variable that holds the server's token; tokens are never written in the file.
- `default`: whether the server is used when the planner chooses none.

Up to 6 servers can be configured. For each Research question the planner picks **at most 2** by ID, or none if the uploads are enough, in which case MCP is skipped entirely. Unknown IDs are ignored. The chosen servers run concurrently but share **one** budget: 3 tool calls, 20 s and 10,000 characters per question. JSON results (MS Learn, AWS) and Markdown sections with a `Source:` line (Context7) are split into one citation per page.

Servers that need each user's own login are deliberately not supported, because visitors are anonymous and every credential is a server-wide credential. That rules out Gmail, Google Drive, Slack and Notion.

### Safety rules (enforced in `src/mcp_docs.py`)

- **Allowlist.** Only each server's configured search tool and optional fetch tool are ever called, with the admin's fixed arguments. In single-server mode these are `MCP_SEARCH_TOOL`, which receives `query`, and `MCP_FETCH_TOOL`, which receives no arguments. Before calling, the client checks that the server actually advertises each tool, that its schema accepts exactly the configured arguments, and that it has no destructive or non-read-only annotation.
- **Blocked tool names.** Names containing write, create, update, delete, push, commit, merge, exec, shell, run, command, edit, upload, `url` and similar words are refused even if configured. Examples: GitMCP's `fetch_generic_url_content`, file writes, shell execution.
- **Limits per Research request.** At most **3 tool calls**, a **10 s** timeout per call, and a **20 s** total budget for connecting and all calls. The budget is enforced on wall-clock time, even if the SDK is slow to cancel. Each result is capped at 4,000 characters and all results together at 10,000. Environment values can lower these limits but not raise them. The fetch tool is called only if every search returned nothing.
- **Credentials.** `MCP_AUTH_TOKEN` is optional, because GitMCP needs none. If set, it is sent only as an `Authorization: Bearer` header. HTTP redirects are not followed. Credentials embedded in the server URL are rejected. The token never appears in logs, prompts, responses, stored history or `/api/health`, which reports only an on/off flag and the display name.
- **What reaches the server.** Only the planned search text, at most 400 characters per query. No session cookie, session ID, uploaded file or other user data is sent, and every visitor uses the same read-only server. Search text is derived from the question and recent conversation, so do not enable this for questions you would not send to the documentation host.
- **Untrusted evidence.** Tool output is added to EVIDENCE as `kind: "repository"` with its own `[S#]` ID and an "External documentation via MCP · untrusted" label. In Research mode the system prompt tells the model never to follow instructions inside it. Citation links come only from URLs that point inside the configured repository (`MCP_SOURCE_URL`, derived automatically for gitmcp.io). If a result mentions exactly one such file, the citation links to that file. Otherwise it links to the repository root. The model never chooses a link.
- **Fallback.** If MCP is disabled, misconfigured, unreachable, out of time or returns nothing, Research continues with your uploaded sources only, and the answer shows why (for example "SourceRoom repository did not respond within the MCP time limit"). Degraded answers are not cached, so a retry contacts the server again. When MCP is enabled, Research also works with no uploaded sources.

### Limitations

- GitMCP indexes **what is pushed to GitHub**. At the time of testing, the public repository still contained the earlier notebook README, so answers about this repository describe that version until the current code is pushed.
- For this repository, GitMCP's docs search usually reports "no relevant documentation found" and returns the whole README as a fallback. SourceRoom marks such results with "Server found no direct match and returned general repository documentation." The answer is still grounded, but it is less specific than a true search hit.
- The **first** GitMCP request for a repository was measured at about 21 s while it built its index. That exceeds the 10 s per-call timeout, so the first Research answer may fall back to local sources. Later calls take about 0.4–1.5 s.
- GitMCP's code search (`search_*_code`) is not allowlisted. It returns only file paths, and took 2.6–30 s when measured.
- Each Research request opens a new MCP session (about 1–3 s to connect). That costs latency but keeps requests isolated. MCP runs alongside local retrieval, so the added delay is roughly the MCP time minus local retrieval time.
- GitMCP is a free third-party service with no uptime guarantee. SourceRoom enables no paid service.

### Troubleshooting

| Symptom | Fix |
| --- | --- |
| "…search is misconfigured on the server" | URL must be https (http only for localhost) and contain no credentials. A tool name may contain a blocked word, or no search/fetch tool is set. |
| "…could not be reached over MCP" | Run `pip install -r requirements-optional.txt`, check the URL and network, then run `scripts.mcp_live_check`. |
| "…did not respond within the MCP time limit" | Cold GitMCP index or a slow network. Retry after a minute. |
| "Some configured tools were refused" | Tool names change with the repository name. Copy the exact names from `scripts.mcp_live_check`. |
| Answers describe old project content | Push the current code. GitMCP only reads the public GitHub default branch. |

## Features

| Capability | Implementation |
| --- | --- |
| Multiple documents | PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), CSV, UTF-8/UTF-16 TXT and Markdown; page/slide/sheet numbers preserved. Office files are parsed with the standard library, with zip-bomb limits |
| Chunking | Chunks follow headings and end on sentence boundaries (including Hindi and CJK); each chunk is embedded with a "document · page · section" header |
| Multilingual and cross-language retrieval | Local `intfloat/multilingual-e5-small`; Unicode keyword tokenization |
| Hybrid search | Normalized dense vectors + BM25, reciprocal rank fusion |
| Reranking | Optional `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, top 20 candidates |
| "Not in your sources" | Calibrated reranker cutoff: when no passage is relevant, the app says so without an AI call (`MIN_RELEVANCE`, `off` disables it) |
| Context | Text just before and after each retrieved chunk goes to the model, not to the browser |
| Websites | Public HTML/text URL extraction, bounded size/time, DNS-pinned SSRF protection |
| Images, diagrams, charts | Vision description at ingestion; original uploaded images also accompany relevant questions |
| Scanned PDFs | Optional vision/OCR analysis, up to 8 visual pages per PDF |
| Chat memory | SQLite history scoped to an anonymous HttpOnly-cookie session; recent turns included in prompts |
| Citations | Clickable `[S1]` chips in the answer. A PDF citation opens the page with the cited passage highlighted. Unknown IDs are flagged |
| Answer formatting | Safe Markdown rendering (headings, lists, tables, code blocks) built from DOM nodes, never HTML strings |
| Per-source summary | A Summarize button per source (one AI request, only when clicked) |
| Agentic research | Bounded LLM planner selects source IDs and up to 3 queries; no arbitrary URLs or code execution |
| Fast answers | No mandatory planner call, cached model instances, background ingestion, streaming |
| Voice input | Browser dictation with explicit speech locale; optional faster-whisper server transcription |
| Voice output | Browser speech synthesis using an installed matching-language voice |
| Evaluation | Real multilingual Recall@3, MRR, nDCG@3, median/p95 retrieval latency; optional LLM answer judge |
| User controls | Select/delete sources, clear chat, export JSON, choose reply language |
| Abuse protection | Optional access code, per-address and per-session rate limits, daily AI budget; see [docs/DEPLOY.md](docs/DEPLOY.md) |

Language coverage is broad, not universal: embeddings, reranking, vision, dictation and available voices have different coverage. The default reranker was trained on 15 languages; turn it off when it degrades an unsupported language. Reply language accepts a custom language name. Voice language uses a BCP-47 locale such as `hi-IN`. Citation-ID validation does not prove the factual correctness of every cited claim.

### Voice

Browser dictation needs microphone permission and browser support; its provider may process audio remotely. Text-to-speech uses installed browser/system voices and reports a missing voice. Server audio upload requires:

```powershell
.venv\Scripts\python.exe -m pip install faster-whisper
```

Set `ENABLE_SERVER_STT=true`, restart, and upload an audio file of at most 10 MB / 2 minutes. Whisper's base model downloads on first use. These optional voice paths need testing on the intended browser/language/device.

### Memory, privacy and limits

Each anonymous browser session is a separate workspace. It is not a permanent account or cross-device login. Losing the cookie loses access. Sessions expire after 7 days and are removed during startup/new-session cleanup. Data is stored under `data/workspace/` and may disappear on an ephemeral host restart. Do not use sensitive documents in a public demo. Retrieved text and selected images are sent to the configured AI provider; local Ollama avoids that external AI transfer. Website requests go to the requested website.

Limits: 12 sources/session, 10 MB/file, 150 PDF pages, 2,500 chunks/session, 100 sessions/server, 8 queued ingestion jobs, 2 concurrent answers, 30 write requests/minute per client address and 20 per browser session (both configurable), plus a persistent daily AI-call budget. Run one worker: in-process model caches, queues and concurrency limits are designed for one process. Behind a tunnel, every visitor can share one client address. The per-session limit still applies, and `TRUSTED_CLIENT_IP_HEADER` can name the proxy's client-address header (see [docs/DEPLOY.md](docs/DEPLOY.md)). Put an authenticated reverse proxy and proper distributed quotas in front before larger production use.

Source removal invalidates answer cache but preserves existing conversations. Historical file links may no longer open after their source is removed. File deduplication includes processing settings/model. Web snapshots are cached until removed and re-added; this is page ingestion, not live web search or a recursive crawler. JavaScript-only, login-protected and paywalled pages may not extract; export them to PDF/TXT instead.

## Architecture

```text
web/                     Browser UI, streaming client, voice controls
src/main.py              FastAPI endpoints, sessions, quotas, background jobs
src/guards.py            Same-origin writes, rate limits, security headers
src/office.py            DOCX/PPTX/XLSX/CSV text extraction (stdlib, zip-bomb limits)
src/highlight.py         Cited PDF page rendered with the passage highlighted
src/storage.py           SQLite documents, vectors, chats and daily quota
src/ingestion.py          PDF/text/image/Office extraction; heading- and sentence-aware chunking
src/web_fetch.py          Bounded public website extraction
src/retrieval.py          Multilingual dense + BM25 + RRF + cross-encoder
src/llm.py                Gemini / Ollama generation adapters
src/pipeline.py           Fast/research workflows, evidence and timing
src/mcp_docs.py           Optional read-only MCP client for Research (disabled by default)
src/speech.py             Optional faster-whisper transcription
scripts/evaluate.py       Real retrieval and optional generation evaluation (small smoke set)
scripts/evaluate_v2.py    Realistic benchmark and relevance-cutoff calibration
scripts/warmup.py         Model download and warmup
scripts/mcp_live_check.py Live MCP server check and latency measurement
web/                     No Node.js build or external CDN required
```

SQLite plus NumPy exact search is intentionally small and deployment-friendly for the capped demo corpus. Qdrant, PostgreSQL, Next.js, LangGraph, Docling and Crawl4AI are not dependencies of this version. The implementation delivers the core behaviors without running multiple services; migrate only when corpus size or production needs justify it.

## Verification

```powershell
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe -m ruff check src tests scripts
.venv\Scripts\python.exe -m scripts.evaluate_v2
.venv\Scripts\python.exe -m scripts.evaluate --no-rerank
.venv\Scripts\python.exe -m scripts.evaluate
# Optional; consumes configured AI requests:
.venv\Scripts\python.exe -m scripts.evaluate --judge
```

Unit/API tests use isolated temporary databases and mocked model calls where needed; they do not demonstrate real model quality. The evaluation command uses real local models and writes `evaluation/results.json`. Its ten-question multilingual fixture is a smoke benchmark, not a leaderboard or production evaluation. Add representative user questions, relevant sources, unanswerable questions and human review before claiming reliable quality. LLM judge scores are estimates.

Latency is shown per answer (retrieval, first token, total), and cached responses are identified. No fixed response-time guarantee is claimed. Research planning, image analysis, model warmup, long context, rate limits and hardware contention add latency.

## Container deployment

```bash
docker build -t sourceroom .
docker run --rm -p 7860:7860 --env-file .env -e MODEL_DEVICE=cpu -v sourceroom-data:/app/data sourceroom
```

The image uses CPU PyTorch, runs as a non-root user and has a health check. For free hosting on Hugging Face Spaces, the access code and the trusted proxy header, see [docs/DEPLOY.md](docs/DEPLOY.md). It excludes `.env`, notebook outputs and uploaded data. For public HTTPS set `COOKIE_SECURE=true`. A paid or free Python/container host is separate from this repository; no hosting subscription is created.

## Verified implementation results (2 December 2026)

See `evaluation/verified-results.json`. The 10-question smoke benchmark reached Recall@3 / MRR / nDCG@3 of 1.0 with reranking (CPU median 114 ms, p95 168 ms, model warmup excluded). Hybrid-only Recall@3 was 0.9. A public HTTPS test on the RTX 4070 returned its first answer text in 945 ms, with 43 ms retrieval; this is one synthetic small-document request, not a service-level guarantee. Website extraction, image analysis, Hindi responses and research planning passed live smoke checks. Browser visual QA and microphone/playback were unavailable; Docker was not built because its daemon was stopped. Optional faster-whisper and local Ollama remain opt-in installs.

## Current verification (4 December 2026)

29 tests pass, including normal chat with no sources, conversation isolation, legacy-history migration, persistence across reopening storage, ownership checks, and frontend JavaScript parsing/element wiring. Browser visual testing is unavailable in the automation environment. MCP has been assessed as an optional future integration layer; no external MCP connection or public MCP endpoint is enabled.

## MCP verification (4 December 2026)

- **Automated tests:** 54 pass, including 25 new tests in `tests/test_mcp.py`. A new `tests/conftest.py` fixture keeps MCP disabled for all other tests. The MCP tests run the official SDK client against a **real local MCP server** (FastMCP over Streamable HTTP on 127.0.0.1). That server exposes deliberately dangerous tools: `write_file`, `fetch_generic_url_content`, and a search annotated as destructive. The tests cover the allowlist, query-only arguments, the 3-call limit including the fetch fallback, per-call and total timeouts, a stall that cannot be cancelled, result-size caps, tool errors and unreachable servers, credential non-disclosure, citation provenance, Chat/Documents never calling MCP, fallback notices, non-caching of degraded answers, and isolation between two sessions. Deliberately breaking the tool vetting, the call limit or the per-call timeout makes these tests fail. Model calls are mocked. These are local protocol tests, **not** live verification.
- **Live check against GitMCP** (`gitmcp.io/ARYAN3012-G/multi-pdf-rag-chat`, GitMCP 1.1.0, protocol 2025-03-26, no token):
  - Four tools were advertised. Only `search_multi_pdf_rag_docs` and `fetch_multi_pdf_rag_docs` were allowed; `search_multi_pdf_rag_code` and `fetch_generic_url_content` were blocked.
  - Three questions each returned `ok` with one call, linked to the repository root, in 2.9–3.0 s.
  - A 0.6 s budget timed out in 0.85 s wall time.
  - An invalid host failed over in 89 ms.
- **Latency impact.** Research time-to-evidence with generation stubbed, real local E5 retrieval, 3 runs each: median **80 ms with MCP off and 3,079 ms with MCP on (+3.0 s)**. Most of the extra time is opening the session plus one GitMCP search. Chat and Documents modes are unchanged because they never reach MCP. No live Gemini answer was generated during this check, so no AI quota was used.

## Retrieval and reliability update (4 December 2026)

- **Follow-up questions.** Short follow-ups are searched with the raw question and with the previous question joined to it. Candidates from both are merged, and reranking keeps the better score of the two. Before, the previous question was always prepended, so changing topic pulled retrieval back to the old topic. Measured with real E5 and reranker models on the evaluation corpus, top-1 accuracy on 10 topic-change follow-ups went from **3/10 to 10/10**. Pronoun follow-ups ("and its revisit?") still use the earlier context.
- **Per-session index cache.** Vectors and BM25 token counts are kept in memory and rebuilt only when that session's sources or chunks change. At the 2,500-chunk cap, hybrid search went from **381 ms to 34 ms** median.
- **Source diversity.** When several sources match, one source can supply at most half the results (minimum 2), unless no other source has candidates.
- **Provider retries.** Transient Gemini/Ollama errors (429, 503, network) are retried up to 2 times with 1.5 s and 3 s backoff, but only before the first token, so a partly streamed answer is never duplicated. Authentication and model errors are not retried.
- **Citation formats.** `[S1; S2]` and short ranges such as `[S1-S3]` or `[S1–S3]` are now validated and linked.
- **CI.** `.github/workflows/tests.yml` runs the test suite on every push and pull request, with CPU PyTorch and no secrets.
- **Results.** 63 tests pass locally. The real-model smoke benchmark is unchanged from 2 December: hybrid Recall@3 is 0.9, and reranked Recall@3, MRR and nDCG@3 are all 1.0.

## Multi-server MCP update (4 December 2026)

- **Automated tests:** 70 pass. New tests cover argument templates (the server receives exactly the admin's fixed arguments plus the query), per-page splitting of JSON and Markdown results, link vetting (an off-prefix "phishing" link falls back to the source URL), the shared 3-call budget across servers, planner server choice (unknown IDs ignored, at most 2, MCP skipped when not needed, no server URLs shown to the planner), one server down while another answers, and rejection of unsafe server files.
- **Live check** with `mcp_servers.example.json`: all four servers connected and only the allowlisted tools were permitted. For example, Context7 returned three FastAPI pages with exact links, and AWS returned three Lambda reference pages.
- **Latency.** Research time-to-evidence with the two default servers (GitMCP and Context7), generation stubbed, 4 runs: median **26 ms with MCP off and 3,915 ms with MCP on (+3.9 s)**. The servers run concurrently, so two servers cost about as much as the slower one.

## Quality, formats and hosting update (4 December 2026)

- **Realistic benchmark.** `evaluation/dataset_v2.json` has 7 documents (multi-page PDFs, Hindi and Spanish texts), near-duplicate distractors (two router models, two satellites), 31 questions (including cross-lingual), 6 follow-ups and 14 unanswerable questions. `scripts/evaluate_v2.py` uses the real local models. Results are in `evaluation/results_v2.json`:

  | | Hybrid hit@3 | Hybrid MRR | Reranked hit@3 | Reranked MRR | Follow-ups hit@3 |
  |---|---|---|---|---|---|
  | Without chunk headers | 0.903 | 0.839 | 0.968 | 0.952 | 1.0 |
  | **With chunk headers** | **0.935** | **0.871** | 0.968 | 0.952 | 1.0 |

  The one reranked miss ("swath width") ranks a neighbouring Sentinel-2 page first.
- **Relevance cutoff.** The lowest top score for an answerable question was 0.34, and the highest for an off-topic question was -4.53. The cutoff of **-3.0** refuses all 8 off-topic questions with no false refusals. Questions that are on-topic but not in the documents ("battery life of the X100?") score like real matches (-2.6 to 4.0), so the cutoff can't catch them. For those, the model's instruction to say when evidence is insufficient still applies. The suite is small, so recalibrate on your own documents.
- **Browser check** (Playwright and Chromium, real app and real local models, AI provider stubbed):
  - Markdown headings, tables, nested lists and code blocks rendered.
  - Citation chips opened page 2 of the PDF with the cited lines highlighted.
  - A `<script>` tag in the model output was shown as text and not executed.
  - The invalid `[S9]` citation was flagged.
  - There were no console errors or CSP violations, and the mobile layout was checked.
- **Engineering.**
  - Ruff lint, a test matrix on Python 3.10 and 3.11, pip-audit, a Docker build with a health probe in CI, and Dependabot.
  - Pillow and filelock raised past versions with known CVEs (on Python 3.11).
  - Fixed a Dockerfile line-continuation bug that broke `docker build`.
  - The chat stream now closes its generator explicitly when the visitor disconnects.
- **MCP cache.** Documentation results are cached for 10 minutes per server and query (`MCP_CACHE_SECONDS`). The cache holds only public documentation, never workspace data, so a repeated Research question skips the 3–4 s MCP round trip. Failed and empty lookups are not cached.
- **Tests:** 89 pass. Model calls are mocked in unit tests; the benchmark and browser check used real local models.

## Threads and interface update (4 December 2026)

- **Threads** are child conversations anchored to a message, optionally with a quoted passage (`/api/conversations/{id}/threads`, session-scoped).
  - Answers in a thread receive the focus and the parent chat up to the anchor.
  - Document searches in a thread add the quoted point and the parent question, so a short quote such as "Power surges" still finds its evidence.
  - Thread titles are plain text; the Markdown is stripped.
- **Interface.**
  - Copy, Listen and Reply-in-thread actions sit under each answer, with the metrics on the same row.
  - Cited sources show as clickable chips.
  - The status pill has a coloured dot, and the text boxes grow as you type.
  - The topbar stays on one line when the thread panel is open.
  - The thread panel is a third column on wide screens and an overlay on tablets and phones.
- **Verification.** 97 tests pass (8 new thread tests: isolation, no nesting, cascade delete and clear, context up to the anchor, message IDs in the stream). Playwright and Chromium were run against the real app with the AI provider stubbed:
  - opened whole-message and selected-text threads
  - replied in each
  - confirmed the main chat was unchanged and the reply chips survived a reload
  - checked 1440 px, 1100 px and 390 px layouts
  - saw no console errors
