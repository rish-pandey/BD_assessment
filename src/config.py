"""Configuration loader.

Merges non-secret behavioural settings from ``config.yaml`` with runtime
secrets/overrides from the environment (``.env``). Everything is exposed as
typed Pydantic models so the rest of the codebase gets autocompletion and
validation instead of poking at raw dicts.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Project root = two levels up from this file (src/config.py -> src -> root).
ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")


# --------------------------------------------------------------------------- #
# Typed sections mirroring config.yaml
# --------------------------------------------------------------------------- #
class LLMSettings(BaseModel):
    provider: Literal["ollama", "groq"] = "ollama"
    model: str = "qwen2.5:3b-instruct"
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "ollama"  # Ollama ignores it; Groq needs a real key
    temperature: float = 0.1
    max_tokens: int = 1024
    request_timeout_s: int = 120


class EmbeddingSettings(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 32
    query_prefix: str = ""


class ChunkingSettings(BaseModel):
    target_tokens: int = 512
    overlap_tokens: int = 80
    keep_tables_whole: bool = True


class RerankSettings(BaseModel):
    enabled: bool = True
    model: str = "BAAI/bge-reranker-base"
    candidates: int = 20


class RetrievalSettings(BaseModel):
    top_k_dense: int = 20
    top_k_sparse: int = 20
    rrf_k: int = 60
    final_k: int = 5
    rerank: RerankSettings = Field(default_factory=RerankSettings)


class VectorStoreSettings(BaseModel):
    provider: str = "chroma"
    persist_dir: str = "data/index/chroma"
    collection: str = "documents"


class VerificationSettings(BaseModel):
    min_confidence: float = 0.45
    max_retries: int = 1


class AgentSettings(BaseModel):
    verification: VerificationSettings = Field(default_factory=VerificationSettings)


class PathSettings(BaseModel):
    uploads: str = "data/uploads"
    cache: str = "data/cache"
    logs: str = "logs"


class Settings(BaseModel):
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    vectorstore: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    agents: AgentSettings = Field(default_factory=AgentSettings)
    paths: PathSettings = Field(default_factory=PathSettings)
    tesseract_cmd: str = ""

    def abspath(self, rel: str) -> Path:
        """Resolve a config-relative path against the project root."""
        p = Path(rel)
        return p if p.is_absolute() else ROOT / p


def _resolve_llm(raw: dict) -> LLMSettings:
    """Combine config.yaml LLM knobs with provider/secret selection from env."""
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    if provider == "groq":
        model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        base_url = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
        api_key = os.getenv("GROQ_API_KEY", "")
    else:
        provider = "ollama"
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        api_key = "ollama"

    return LLMSettings(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=raw.get("temperature", 0.1),
        max_tokens=raw.get("max_tokens", 1024),
        request_timeout_s=raw.get("request_timeout_s", 120),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache the merged settings object."""
    cfg_path = ROOT / "config.yaml"
    raw: dict = {}
    if cfg_path.exists():
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    settings = Settings(
        llm=_resolve_llm(raw.get("llm", {})),
        embeddings=EmbeddingSettings(**raw.get("embeddings", {})),
        chunking=ChunkingSettings(**raw.get("chunking", {})),
        retrieval=RetrievalSettings(**raw.get("retrieval", {})),
        vectorstore=VectorStoreSettings(**raw.get("vectorstore", {})),
        agents=AgentSettings(**raw.get("agents", {})),
        paths=PathSettings(**raw.get("paths", {})),
        tesseract_cmd=os.getenv("TESSERACT_CMD", ""),
    )

    # Ensure working dirs exist so downstream code never has to guard for it.
    for rel in (settings.paths.uploads, settings.paths.cache, settings.paths.logs,
                settings.vectorstore.persist_dir):
        settings.abspath(rel).mkdir(parents=True, exist_ok=True)

    return settings
