"""Shared fixtures: test settings, started app clients and fakes for optional model paths."""

import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fakes import FakeEncoder, FakeGenerator
from hr_assistant.api import create_app
from hr_assistant.config import Settings
from hr_assistant.documents import BUILTIN_CORPUS_DIR, Passage, read_documents
from hr_assistant.retrieval import Retriever
from hr_assistant.service import KnowledgeAssistant

LEGACY_ENV_VARS = frozenset({"POLICY_DIR", "SEMANTIC_MODEL", "OLLAMA_MODEL"})


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep developer or CI environment variables from changing test settings."""
    for name in list(os.environ):
        if name.upper().startswith("HR_ASSISTANT_") or name.upper() in LEGACY_ENV_VARS:
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session")
def passages() -> list[Passage]:
    return read_documents(BUILTIN_CORPUS_DIR)


@pytest.fixture(scope="session")
def retriever(passages: list[Passage]) -> Retriever:
    return Retriever(passages)


@pytest.fixture
def assistant(retriever: Retriever) -> KnowledgeAssistant:
    return KnowledgeAssistant(retriever)


@pytest.fixture
def fake_encoder() -> FakeEncoder:
    return FakeEncoder()


@pytest.fixture
def fake_generator() -> FakeGenerator:
    return FakeGenerator()


@pytest.fixture
def settings() -> Settings:
    return Settings(log_level="WARNING")


@pytest.fixture
def custom_corpus(tmp_path: Path) -> Path:
    """A one-document corpus outside the bundled samples."""
    (tmp_path / "handbook.txt").write_text(
        "Remote work requires manager approval and a secure home network.", encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def client_factory(settings: Settings) -> Iterator[Callable[..., TestClient]]:
    """Build started test clients; overrides are passed to ``create_app``."""
    with ExitStack() as stack:

        def make(
            app_settings: Settings | None = None,
            *,
            raise_server_exceptions: bool = True,
            **overrides: Any,
        ) -> TestClient:
            app = create_app(app_settings or settings, **overrides)
            client = TestClient(app, raise_server_exceptions=raise_server_exceptions)
            return stack.enter_context(client)

        yield make


@pytest.fixture
def client(client_factory: Callable[..., TestClient]) -> TestClient:
    return client_factory()
