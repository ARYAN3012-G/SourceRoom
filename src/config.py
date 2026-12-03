import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path(os.getenv('RAG_DATA_DIR', 'data/workspace'))
    embedding_model: str = os.getenv('EMBEDDING_MODEL', 'intfloat/multilingual-e5-small')
    reranker_model: str = os.getenv('RERANKER_MODEL', 'cross-encoder/mmarco-mMiniLMv2-L12-H384-v1')
    device: str = os.getenv('MODEL_DEVICE', 'cpu')
    gemini_model: str = os.getenv('GEMINI_MODEL', 'gemini-3.5-flash-lite')
    provider: str = os.getenv('LLM_PROVIDER', 'gemini')
    ollama_url: str = os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434')
    ollama_model: str = os.getenv('OLLAMA_MODEL', 'qwen3.5:4b')
    secure_cookie: bool = os.getenv('COOKIE_SECURE', 'false').lower() == 'true'
    max_upload: int = 10 * 1024 * 1024
    max_sources: int = 12
    max_chunks: int = 2500
    max_sessions: int = 100
    session_days: int = 7
    # Server-side quota, independent of client-controlled cookies.
    daily_model_calls: int = int(os.getenv('DAILY_MODEL_CALLS', '200'))


settings = Settings()
