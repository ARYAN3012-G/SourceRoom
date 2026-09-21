"""
config.py — Centralized Configuration Management
=================================================

WHAT IT DOES:
    Loads and validates all application configuration from environment variables,
    .env files, or Streamlit Secrets. This is the single source of truth for
    every configurable value in the application.

WHY IT'S NEEDED:
    - Keeps API keys out of source code (security)
    - Allows different configurations for local dev vs. deployment
    - Makes it easy to change models, chunk sizes, etc. without editing code
    - Centralizes defaults so they aren't scattered across modules

HOW IT WORKS:
    1. On import, python-dotenv loads variables from .env (if present)
    2. The Config dataclass defines every configurable parameter with defaults
    3. load_config() reads from environment, then falls back to Streamlit Secrets,
       then uses defaults
    4. validate_config() ensures required values (like the API key) are present

INPUT:  Environment variables, .env file, or Streamlit Secrets
OUTPUT: A validated Config object used by all other modules
"""

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

# Load .env file if it exists (no-op in production / Streamlit Cloud)
load_dotenv()


def _get_secret(key: str, default: Optional[str] = None) -> Optional[str]:
    """
    Retrieve a configuration value with this priority:
      1. Environment variable (covers .env and system env)
      2. Streamlit Secrets (for Streamlit Community Cloud deployment)
      3. Provided default value

    This layered approach means the same code works locally (via .env)
    and on Streamlit Cloud (via secrets.toml) without any changes.
    """
    # 1. Environment variable (loaded from .env or system)
    value = os.getenv(key)
    if value:
        return value

    # 2. Streamlit Secrets (available when deployed on Streamlit Cloud)
    try:
        import streamlit as st
        if hasattr(st, "secrets") and key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass

    # 3. Default
    return default


@dataclass
class Config:
    """
    Application configuration container.

    All RAG pipeline parameters are collected here so they can be
    adjusted from the UI sidebar or environment without touching code.
    """

    # --- API Keys (never hard-coded, never committed) ---
    gemini_api_key: str = ""
    langsmith_api_key: str = ""

    # --- LLM Settings ---
    # Model name is configurable so we can switch when Google releases
    # new versions or deprecates old ones.
    gemini_model: str = "gemini-2.0-flash"

    # Temperature controls randomness: 0 = deterministic, 1 = creative.
    # For RAG we want factual answers, so we keep it low.
    temperature: float = 0.3

    # --- Embedding Settings ---
    # We use a local model so embedding is FREE and doesn't consume API quota.
    # all-MiniLM-L6-v2 produces 384-dimensional vectors; it's small, fast,
    # and good enough for semantic similarity in RAG.
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- Chunking Settings ---
    # chunk_size: max characters per chunk. 800 balances enough context
    # per chunk without exceeding the LLM's useful attention span.
    chunk_size: int = 800

    # chunk_overlap: characters shared between consecutive chunks.
    # Overlap prevents information loss at chunk boundaries — if a key
    # sentence straddles two chunks, the overlap ensures at least one
    # chunk captures the full sentence.
    chunk_overlap: int = 150

    # --- Retrieval Settings ---
    # k: number of top-matching chunks to retrieve.
    # 4 is a good starting point — enough context for the LLM without
    # overwhelming it or exceeding token limits.
    top_k: int = 4

    # --- FAISS Settings ---
    faiss_index_dir: str = "data/faiss_index"

    # --- LangSmith Tracing ---
    langchain_tracing: bool = False
    langchain_project: str = "multi-pdf-rag-chat"


def load_config() -> Config:
    """
    Build a Config object from the environment.

    This function is called once at app startup and whenever the user
    changes settings in the sidebar.
    """
    config = Config(
        gemini_api_key=_get_secret("GEMINI_API_KEY", ""),
        langsmith_api_key=_get_secret("LANGSMITH_API_KEY", ""),
        gemini_model=_get_secret("GEMINI_MODEL", "gemini-2.0-flash"),
        embedding_model=_get_secret(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        langchain_tracing=_get_secret("LANGCHAIN_TRACING_V2", "false").lower()
        == "true",
        langchain_project=_get_secret("LANGCHAIN_PROJECT", "multi-pdf-rag-chat"),
    )

    # If LangSmith tracing is enabled, set the env vars that LangChain reads
    if config.langchain_tracing and config.langsmith_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = config.langsmith_api_key
        os.environ["LANGCHAIN_PROJECT"] = config.langchain_project

    return config


def validate_config(config: Config) -> list[str]:
    """
    Check that the configuration is usable. Returns a list of error messages.
    An empty list means the config is valid.

    This is called before any pipeline operation so we can show the user
    a clear error message instead of a cryptic stack trace.
    """
    errors = []

    if not config.gemini_api_key:
        errors.append(
            "Gemini API key is missing. Set GEMINI_API_KEY in your .env file "
            "or Streamlit Secrets."
        )

    if config.chunk_size < 100:
        errors.append("Chunk size should be at least 100 characters.")

    if config.chunk_overlap >= config.chunk_size:
        errors.append("Chunk overlap must be smaller than chunk size.")

    if config.top_k < 1:
        errors.append("Top-k must be at least 1.")

    return errors
