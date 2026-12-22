"""Application settings loaded from ``HR_ASSISTANT_*`` environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from hr_assistant.documents import (
    BUILTIN_CORPUS_DIR,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
)
from hr_assistant.generator import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_OLLAMA_URL,
    DEFAULT_TIMEOUT_SECONDS,
)

ENV_PREFIX = "HR_ASSISTANT_"

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


def _env(name: str, *legacy: str) -> AliasChoices:
    """Accept the prefixed variable and, for backward compatibility, legacy names."""
    return AliasChoices(f"{ENV_PREFIX}{name}", *legacy)


class Settings(BaseSettings):
    """Runtime configuration.

    Every field reads ``HR_ASSISTANT_<FIELD>``. ``POLICY_DIR``, ``SEMANTIC_MODEL`` and
    ``OLLAMA_MODEL`` are still accepted as deprecated aliases from version 0.x.
    """

    model_config = SettingsConfigDict(
        populate_by_name=True,
        env_ignore_empty=True,
        extra="ignore",
        frozen=True,
    )

    policy_dir: Path | None = Field(
        default=None,
        validation_alias=_env("POLICY_DIR", "POLICY_DIR"),
        description="Directory of PDF/Markdown/text policies. Unset uses the bundled samples.",
    )
    semantic_model: str | None = Field(
        default=None,
        validation_alias=_env("SEMANTIC_MODEL", "SEMANTIC_MODEL"),
        description="sentence-transformers model name; enables hybrid retrieval.",
    )
    ollama_model: str | None = Field(
        default=None,
        validation_alias=_env("OLLAMA_MODEL", "OLLAMA_MODEL"),
        description="Ollama model name; enables generated answers.",
    )
    ollama_url: str = Field(default=DEFAULT_OLLAMA_URL, validation_alias=_env("OLLAMA_URL"))
    ollama_timeout: float = Field(
        default=DEFAULT_TIMEOUT_SECONDS, gt=0, validation_alias=_env("OLLAMA_TIMEOUT")
    )
    ollama_max_retries: int = Field(
        default=DEFAULT_MAX_RETRIES, ge=0, le=5, validation_alias=_env("OLLAMA_MAX_RETRIES")
    )
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, gt=0, validation_alias=_env("CHUNK_SIZE"))
    chunk_overlap: int = Field(
        default=DEFAULT_CHUNK_OVERLAP, ge=0, validation_alias=_env("CHUNK_OVERLAP")
    )
    log_level: LogLevel = Field(default="INFO", validation_alias=_env("LOG_LEVEL"))

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalise_log_level(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_chunking(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        return self

    @property
    def corpus_dir(self) -> Path:
        """Directory that will be indexed."""
        return self.policy_dir if self.policy_dir is not None else BUILTIN_CORPUS_DIR

    @property
    def uses_builtin_corpus(self) -> bool:
        """Whether the bundled fictional corpus (and therefore the benchmark) is in use."""
        return self.policy_dir is None
