# Deploying SourceRoom for free

Three ways to host a public demo without paying for anything. They differ in how long the link stays the same and whether uploaded data survives a restart.

| Option | Link stays the same | Data survives restart | Needs your PC on | Cost |
|---|---|---|---|---|
| Cloudflare Quick Tunnel (`demo.ps1`) | No (new link each start) | Yes (on your PC) | Yes | Free |
| Hugging Face Space (Docker) | Yes | No on the free tier | No | Free |
| Private Hugging Face Space | Yes | No on the free tier | No | Free, only invited accounts |

Whichever you choose, set a **daily AI budget** (`DAILY_MODEL_CALLS`). For a public link, also set an **access code** (`ACCESS_CODE`), so strangers can't use up your Gemini quota.

## 1. Hugging Face Spaces (free, Gradio SDK) — what the live site uses

Docker Spaces are now a paid option, so the live site runs on the free **Gradio** SDK. `deploy/hf_space/app.py` starts the normal FastAPI app on port 7860 and mounts a small Gradio status page at `/gradio`; `deploy/hf_space/README.md` is the Space's front matter.

1. Create a Space at <https://huggingface.co/new-space>: **Gradio → Blank**, free hardware (CPU basic if offered, otherwise ZeroGPU), **Public**.
2. Create a **Write** token at <https://huggingface.co/settings/tokens> and add `HF_TOKEN=hf_...` to `.env`.
3. Run `.venv\Scripts\python.exe -m scripts.deploy_space` (`--space owner/name` for another Space). It copies the Gemini, Google, Neon and admin settings from `.env` into hidden Space secrets (LangSmith is left out on purpose), sets `PUBLIC_URL`, `COOKIE_SECURE=true`, `TRUSTED_CLIENT_IP_HEADER` and `GRADIO_SSR_MODE=false`, uploads the code, waits for the build and checks `/api/health`.
4. Add `https://<owner>-<space>.hf.space/auth/callback` as an authorised redirect URI of the Google OAuth client.

`GRADIO_SSR_MODE=false` matters: Gradio 6 otherwise starts its own Node.js server on port 7860 and SourceRoom cannot start ("address already in use").

## 1b. Hugging Face Spaces (Docker, paid)

The repository's `Dockerfile` already listens on port 7860, the port Spaces expects. CI builds the image and checks `/api/health` on every push.

1. Create a Space at <https://huggingface.co/new-space>. Choose **Docker → Blank** and the free **CPU basic** hardware. Make the Space **private** if only you and invited accounts should use it.
2. In the Space's `README.md`, keep this front matter, which tells Spaces to build the Dockerfile:

   ```yaml
   ---
   title: SourceRoom
   sdk: docker
   app_port: 7860
   ---
   ```

3. Push this repository's code to the Space's git remote:

   ```powershell
   git remote add space https://huggingface.co/spaces/<your-user>/<space-name>
   git push space main
   ```

   (A Space repo must contain the YAML above in its own `README.md`. Merge it into the Space's README rather than this project's README.)
4. Under **Settings → Variables and secrets**, add:
   - **Secret** `GEMINI_API_KEY`: a key from a Google project **without billing**, for a strict zero-spend demo.
   - **Variable** `COOKIE_SECURE=true`: the Space is served over HTTPS.
   - **Variable** `ACCESS_CODE=<a long phrase>`: share it only with the people you invite.
   - **Variable** `DAILY_MODEL_CALLS=100`: or whatever you can afford to give away.
   - **Variable** `TRUSTED_CLIENT_IP_HEADER=X-Forwarded-For`: the Space is reachable only through Hugging Face's proxy, so per-visitor rate limits use the proxy-added address. SourceRoom uses the *last* entry, which the proxy adds and a visitor can't forge.
   - Optional: `WARM_MODELS=true`, so the first visitor doesn't wait for the models to load.
5. The first build downloads CPU PyTorch and takes several minutes. Models download on first use.

**Limits of the free tier** (check Hugging Face's current docs, because they change): free Spaces sleep after a period without visitors and restart on the next visit. Their disk is **ephemeral**, so uploads, chats and the SQLite database are lost on restart or rebuild. Treat it as a demo, not storage. Persistent storage is a paid add-on and is not used here.

## 2. Cloudflare Tunnel from your PC (existing `demo.ps1`)

`demo.ps1` starts a Quick Tunnel, which needs no account or domain. The link changes every time it starts, and data stays on your PC.

All visitors arrive through the tunnel's single local connection, so per-address rate limiting can't tell them apart. SourceRoom therefore also limits each browser session (`RATE_LIMIT_PER_SESSION`, default 20 writes per minute). If the app is reachable **only** through the tunnel (it binds to 127.0.0.1, which `demo.ps1` does), you can also set:

```
TRUSTED_CLIENT_IP_HEADER=CF-Connecting-IP
```

Never set a trusted header when the app is reachable directly. Anyone could then send a fake header and dodge the per-address limit.

### About Cloudflare Access

Cloudflare Zero Trust **Access** can put a real login (for example, a one-time code sent by email) in front of the app, and it's free for small teams. However, it needs a **named** tunnel on a domain managed by Cloudflare. Quick Tunnels can't use it, and a domain costs money. With a ₹0 budget, use `ACCESS_CODE` instead. If you already own a domain on Cloudflare, Access is the stronger option:

1. Create a named tunnel with `cloudflared tunnel create sourceroom` and route a hostname to `http://127.0.0.1:8000`.
2. In Zero Trust → Access → Applications, add a self-hosted app for that hostname with an **Allow** policy for the email addresses you choose.
3. Set `TRUSTED_CLIENT_IP_HEADER=CF-Connecting-IP` and `COOKIE_SECURE=true`.

## Abuse protection settings

| Variable | Default | Purpose |
|---|---|---|
| `ACCESS_CODE` | empty (open) | Code a new visitor enters once to get a workspace. Existing workspaces keep working. |
| `DAILY_MODEL_CALLS` | 200 | Server-wide AI request ceiling per UTC day, stored in SQLite. |
| `RATE_LIMIT_PER_IP` | 30 | Write requests per minute per client address. |
| `RATE_LIMIT_PER_SESSION` | 20 | Write requests per minute per browser session. |
| `TRUSTED_CLIENT_IP_HEADER` | empty | Header holding the real client address; set only behind a proxy you control. |
| `MIN_RELEVANCE` | calibrated `-3.0` | Reranker score below which the app says "not in your sources" without an AI call. `off` disables it. |

## Why there are no user accounts (yet)

Each visitor gets an anonymous, cookie-based workspace that lasts 7 days. Accounts would bring cross-device history and per-user connections (Gmail, Google Drive, Notion). They also bring sign-up and login, password or OAuth handling, encrypted token storage, account deletion, and, for Google's restricted scopes, a paid third-party security assessment before public launch. None of that fits a free demo, so it's left out on purpose. If you need private use today, use a private Space or `ACCESS_CODE`.

## Google sign-in (free)

With Google sign-in, every visitor gets their own account and their chats are kept until they delete them. No Google script runs in the page; the server uses the standard OAuth code flow.

1. Open https://console.cloud.google.com/, create a project (free, no billing needed), and configure the **OAuth consent screen** (External; app name SourceRoom; add your email as a test user while the app is in testing).
2. Under **APIs & Services → Credentials → Create credentials → OAuth client ID**, pick **Web application**.
3. Add an **Authorised redirect URI**: `https://<your-public-address>/auth/callback`. For local testing, also add `http://127.0.0.1:8000/auth/callback`.
4. Set these as secrets (Space settings, or `.env` locally): `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `PUBLIC_URL=https://<your-public-address>`, and `COOKIE_SECURE=true` when served over HTTPS.
5. Restart. Once Google is configured, `/app` requires sign-in (set `ALLOW_GUEST=true` to also keep guest access).

Without `DATABASE_URL`, accounts live in the SQLite file under `RAG_DATA_DIR`. **Free hosts wipe local disk on restart** (Hugging Face Spaces free tier, Render free), so set up Neon below before going live.

## Permanent storage with Neon (free)

Neon's free plan gives a Postgres database (512 MB, no credit card) that keeps accounts, chats, threads, file text and original uploads when the host restarts. Idle databases sleep and wake on the next request (the first request after a pause takes about a second longer).

1. Sign up at https://neon.tech (Google or GitHub login is fine) and create a project. Pick the region closest to where the app will run (for Hugging Face Spaces, a US or EU region).
2. Open **Dashboard → Connect**, keep the default database, and copy the connection string. It looks like `postgresql://user:password@ep-xxxx.region.aws.neon.tech/neondb?sslmode=require`.
3. Put it in `.env` (locally) or as a Space secret: `DATABASE_URL=...`. Never commit it.
4. Check the connection: `.venv\Scripts\python.exe -m scripts.check_setup` (prints no secrets).
5. Optional: copy your existing local chats and files: `.venv\Scripts\python.exe -m scripts.migrate_to_postgres`. Safe to re-run; the SQLite file is left untouched.
6. Restart SourceRoom. `/api/health` shows `"storage": "postgres"`.

Notes:
- Original uploads are stored in Postgres up to `FILE_STORE_MB` (default 300) so the 512 MB free limit isn't exceeded. Above that, new files stay searchable, but their original can't be reopened after a restart.
- The local `data/workspace/uploads` folder becomes a cache; files are restored from the database when missing.
- Guest workspaces still expire after 7 days; signed-in accounts are kept until deleted.

## Backups

The admin dashboard's **Download backup** button saves every account, chat, thread, file and search passage as one SQLite file (sign-in tokens are left out; people simply sign in again). It contains everyone's chats: keep it somewhere private.

To restore into an empty Neon database, put its connection string in `DATABASE_URL` and run:

```powershell
.venv\Scripts\python.exe -m scripts.migrate_to_postgres --sqlite C:\path	o\sourceroom-backup-YYYYMMDD-HHMM.sqlite3
```

Without Postgres, the file can also be used directly as `data\workspace\workspace.sqlite3`.

## AI limits

Gemini's free tier has per-minute and per-day limits. Per-minute limits are retried automatically. When `GEMINI_MODEL`'s daily quota is used up, answers switch to `GEMINI_FALLBACK_MODEL` (separate quota) until the quota resets at midnight US Pacific time, and the admin dashboard shows a banner. If both are used up, users see when it resets. `DAILY_MODEL_CALLS` (default 200) is SourceRoom's own cap, which resets at 00:00 UTC.
