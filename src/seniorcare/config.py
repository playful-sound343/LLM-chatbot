"""Runtime settings, read from ``SC_*`` environment variables or a ``.env`` file."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

RetrievalMode = Literal["dense", "bm25", "hybrid"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SC_", env_file=".env", extra="ignore")

    ollama_url: str = "http://localhost:11434"
    chat_model: str = "gemma3:4b"
    embed_model: str = "bge-m3"
    temperature: float = Field(0.2, ge=0, le=2)
    num_ctx: int = Field(8192, ge=1024)
    max_output_tokens: int = Field(500, ge=32)
    request_timeout_s: float = Field(120, gt=0)

    corpus_dir: Path = Path("corpus")
    index_path: Path = Path("data/index.db")
    chunk_words: int = Field(220, ge=50)
    chunk_overlap_words: int = Field(40, ge=0)

    # Dense beat BM25 and hybrid on the dev split: BM25 cannot match Hindi or Marathi
    # questions against English documents, and fusing it in lowered English ranking too.
    retrieval_mode: RetrievalMode = "dense"
    top_k: int = Field(4, ge=1, le=20)
    candidate_k: int = Field(20, ge=1)
    # Minimum best-match cosine similarity before the model is allowed to answer.
    # Chosen on the dev split of eval/questions.jsonl; re-run the eval after changing models.
    min_relevance: float = Field(0.59, ge=-1, le=1)
    rewrite_followups: bool = True

    # Ask the chat model to screen messages the keyword safety patterns did not match.
    model_triage: bool = True

    max_history_turns: int = Field(4, ge=0)
    session_ttl_s: int = Field(1800, ge=60)
    max_sessions: int = Field(1000, ge=1)
    max_message_chars: int = Field(1000, ge=1)

    api_key: SecretStr | None = None
    rate_limit_per_minute: int = Field(30, ge=1)
    max_concurrent_generations: int = Field(2, ge=1)
    queue_timeout_s: float = Field(30, gt=0)

    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    @field_validator("api_key", mode="before")
    @classmethod
    def empty_key_means_none(cls, value: object) -> object:
        """``SC_API_KEY=`` in a .env or compose file must not count as a configured key."""
        return None if value == "" else value
