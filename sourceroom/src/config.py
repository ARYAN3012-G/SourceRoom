import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


DEFAULT_RERANKER = 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
# evaluation/results_v2.json: answerable min 0.34, off-topic max -4.53. -3.0 refuses all
# off-topic questions with a >3-point margin and no false refusals on the benchmark.
CALIBRATED_RELEVANCE = -3.0


def _relevance():
    raw = os.getenv('MIN_RELEVANCE', '').strip().lower()
    if raw == 'off':
        return None
    if raw:
        return float(raw)
    # The calibrated value is only meaningful for the reranker it was measured on.
    return CALIBRATED_RELEVANCE if os.getenv('RERANKER_MODEL', DEFAULT_RERANKER) == DEFAULT_RERANKER else None


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv('RAG_DATA_DIR', 'data/workspace'))
    # Optional Postgres (e.g. Neon free tier) for permanent accounts, chats and files.
    # Empty means the local SQLite file under data_dir.
    database_url: str = os.getenv('DATABASE_URL', '').strip()
    # Original uploads are kept in Postgres up to this total; above it new files stay
    # searchable but their original can't be reopened after a server restart.
    file_store_mb: int = int(os.getenv('FILE_STORE_MB', '300'))
    embedding_model: str = os.getenv('EMBEDDING_MODEL', 'intfloat/multilingual-e5-small')
    reranker_model: str = os.getenv('RERANKER_MODEL', DEFAULT_RERANKER)
    device: str = os.getenv('MODEL_DEVICE', 'cpu')
    gemini_model: str = os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite')
    # Used when the main model's free daily quota is used up (separate quota). Empty = none.
    gemini_fallback_model: str = os.getenv('GEMINI_FALLBACK_MODEL', 'gemini-3.5-flash-lite').strip()
    provider: str = os.getenv('LLM_PROVIDER', 'gemini')
    ollama_url: str = os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434')
    ollama_model: str = os.getenv('OLLAMA_MODEL', 'qwen3.5:4b')
    secure_cookie: bool = os.getenv('COOKIE_SECURE', 'false').lower() == 'true'
    # Optional shared code visitors enter once before getting a workspace (free abuse
    # protection for a public demo). Empty means open access.
    access_code: str = os.getenv('ACCESS_CODE', '').strip()
    # Google sign-in (free OAuth client from Google Cloud Console). When set, each
    # Google account gets its own permanent workspace. PUBLIC_URL is the address
    # visitors use, e.g. https://you-sourceroom.hf.space (no trailing slash).
    google_client_id: str = os.getenv('GOOGLE_CLIENT_ID', '').strip()
    google_client_secret: str = os.getenv('GOOGLE_CLIENT_SECRET', '').strip()
    public_url: str = os.getenv('PUBLIC_URL', '').strip().rstrip('/')
    # Guests (no sign-in) are allowed unless Google sign-in is configured.
    allow_guest: str = os.getenv('ALLOW_GUEST', '').strip().lower()
    login_days: int = int(os.getenv('LOGIN_DAYS', '30'))
    # Google accounts (comma-separated emails) that can open the /admin dashboard.
    admin_emails: tuple = tuple(e.strip().lower() for e in os.getenv('ADMIN_EMAILS', '').split(',') if e.strip())
    max_users: int = int(os.getenv('MAX_USERS', '1000'))
    max_upload: int = 10 * 1024 * 1024
    max_sources: int = 12
    max_chunks: int = 2500
    max_sessions: int = 100
    session_days: int = 7
    # Cross-encoder score below which no passage counts as relevant (calibrated
    # on evaluation/dataset_v2.json for the default reranker; 'off' disables).
    min_relevance: float | None = _relevance()
    # Server-side quota, independent of client-controlled cookies.
    daily_model_calls: int = int(os.getenv('DAILY_MODEL_CALLS', '200'))


settings = Settings()
