from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from campus_copilot.domain.models import RetrievalMode


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CAMPUS_", env_file=".env", extra="ignore")

    db_url: SecretStr
    jwt_secret: SecretStr
    redis_url: SecretStr = SecretStr("redis://127.0.0.1:6379/0")
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_api_key: SecretStr | None = None
    qdrant_prefix: str = Field("campus", pattern=r"^[a-z][a-z0-9_]{0,40}$")
    ollama_url: str = "http://127.0.0.1:11434"
    llm_provider: Literal["ollama", "openai"] = "ollama"
    llm_model: str = "qwen2.5:7b"
    judge_model: str = "qwen2.5:1.5b"
    openai_api_key: SecretStr | None = None
    allow_external_ai: bool = False
    data_dir: Path = Path("data")
    hf_cache: Path = Path(".local/cache/hf/hub")
    model_device: Literal["cpu", "mps", "cuda"] = "cpu"
    model_threads: int = Field(4, ge=1, le=32)
    embedding: Literal["e5", "minilm"] = "minilm"
    embedding_batch: int = Field(16, ge=1, le=128)
    chunk_strategy: Literal["recursive", "fixed"] = "recursive"
    chunk_words: int = Field(72, ge=16, le=240)
    chunk_overlap: int = Field(14, ge=0, le=100)
    max_upload_bytes: int = Field(8_388_608, ge=1024, le=25_000_000)
    max_pdf_pages: int = Field(150, ge=1, le=500)
    max_text_chars: int = Field(500_000, ge=1000, le=2_000_000)
    max_chunks: int = Field(3000, ge=1, le=10_000)
    max_corpus_chunks: int = Field(20_000, ge=1, le=100_000)
    retrieval_mode: RetrievalMode = "hybrid_rerank"
    candidates: int = Field(12, ge=1, le=60)
    top_k: int = Field(5, ge=1, le=15)
    dense_threshold: float | None = Field(None, ge=-1, le=1)
    reranker_threshold: float | None = None
    reranker_fallback: bool = True
    reranker_timeout: float = Field(20, gt=0, le=120)
    ai_timeout: float = Field(65, gt=0, le=300)
    ai_concurrency: int = Field(2, ge=1, le=16)
    generation_attempts: int = Field(2, ge=1, le=3)
    history_turns: int = Field(3, ge=0, le=10)
    token_minutes: int = Field(60, ge=1, le=1440)
    cache_ttl: int = Field(300, ge=0, le=86400)
    rate_window: int = Field(60, ge=1, le=3600)
    requests_per_window: int = Field(30, ge=1, le=1000)
    auth_per_window: int = Field(12, ge=1, le=120)
    job_attempts: int = Field(3, ge=1, le=5)
    job_lease: int = Field(900, ge=60, le=7200)
    worker_poll: float = Field(1, gt=0, le=60)

    @model_validator(mode="after")
    def check_constraints(self) -> "Settings":
        if (
            len(set(self.jwt_secret.get_secret_value())) < 16
            or len(self.jwt_secret.get_secret_value()) < 32
        ):
            raise ValueError("Configure a randomly generated JWT secret of at least 32 characters")
        if not self.db_url.get_secret_value().startswith("postgresql+psycopg://"):
            raise ValueError("The database must use PostgreSQL with psycopg")
        if self.chunk_overlap >= self.chunk_words or self.top_k > self.candidates:
            raise ValueError("Overlap must be smaller than a chunk and top_k within candidates")
        ollama = urlsplit(self.ollama_url)
        if ollama.scheme not in {"http", "https"} or not ollama.hostname:
            raise ValueError("Configure a valid Ollama URL")
        if not self.allow_external_ai and ollama.hostname not in {
            "localhost",
            "127.0.0.1",
            "::1",
            "ollama",
        }:
            raise ValueError("Remote Ollama requires explicit external AI consent")
        if not self.allow_external_ai and any(
            model.endswith("-cloud") or model.endswith(":cloud")
            for model in (self.llm_model, self.judge_model)
        ):
            raise ValueError("Cloud models require explicit external AI consent")
        if self.llm_provider == "openai" and not (self.allow_external_ai and self.openai_api_key):
            raise ValueError("OpenAI requires explicit external AI consent and an API key")
        return self
