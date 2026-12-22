from pathlib import Path

import pytest
from pydantic import ValidationError

from hr_assistant.config import Settings
from hr_assistant.documents import BUILTIN_CORPUS_DIR


def test_defaults() -> None:
    settings = Settings()
    assert settings.policy_dir is None
    assert settings.corpus_dir == BUILTIN_CORPUS_DIR
    assert settings.uses_builtin_corpus
    assert settings.ollama_url == "http://127.0.0.1:11434"
    assert (settings.chunk_size, settings.chunk_overlap) == (120, 25)
    assert settings.log_level == "INFO"


def test_reads_prefixed_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HR_ASSISTANT_POLICY_DIR", str(tmp_path))
    monkeypatch.setenv("HR_ASSISTANT_OLLAMA_URL", "http://ollama:11434")
    monkeypatch.setenv("HR_ASSISTANT_OLLAMA_TIMEOUT", "12.5")
    monkeypatch.setenv("HR_ASSISTANT_CHUNK_SIZE", "80")
    monkeypatch.setenv("HR_ASSISTANT_CHUNK_OVERLAP", "10")
    monkeypatch.setenv("HR_ASSISTANT_LOG_LEVEL", "debug")

    settings = Settings()

    assert settings.policy_dir == tmp_path
    assert settings.corpus_dir == tmp_path
    assert not settings.uses_builtin_corpus
    assert settings.ollama_url == "http://ollama:11434"
    assert settings.ollama_timeout == 12.5
    assert (settings.chunk_size, settings.chunk_overlap) == (80, 10)
    assert settings.log_level == "DEBUG"


@pytest.mark.parametrize(
    ("legacy", "field", "value"),
    [
        ("SEMANTIC_MODEL", "semantic_model", "all-MiniLM-L6-v2"),
        ("OLLAMA_MODEL", "ollama_model", "llama3.2"),
    ],
)
def test_reads_legacy_environment(
    monkeypatch: pytest.MonkeyPatch, legacy: str, field: str, value: str
) -> None:
    monkeypatch.setenv(legacy, value)
    assert getattr(Settings(), field) == value


def test_prefixed_variable_wins_over_legacy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "old")
    monkeypatch.setenv("HR_ASSISTANT_OLLAMA_MODEL", "new")
    assert Settings().ollama_model == "new"


def test_empty_variables_are_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HR_ASSISTANT_POLICY_DIR", "")
    assert Settings().policy_dir is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"chunk_size": 10, "chunk_overlap": 10},
        {"chunk_size": 0},
        {"chunk_overlap": -1},
        {"ollama_timeout": 0},
        {"log_level": "verbose"},
    ],
)
def test_invalid_settings(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Settings(**overrides)
