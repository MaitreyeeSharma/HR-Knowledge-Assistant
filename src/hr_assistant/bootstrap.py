"""Wire settings into a ready-to-serve assistant. The index is built once per process."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from time import perf_counter

from hr_assistant.config import Settings
from hr_assistant.documents import Passage, read_documents
from hr_assistant.generator import Generator, OllamaGenerator
from hr_assistant.retrieval import Encoder, Retriever
from hr_assistant.service import KnowledgeAssistant

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DocumentSummary:
    """Catalog entry for an indexed document."""

    name: str
    pages: int
    passages: int


@dataclass
class AppContainer:
    """Long-lived application components shared by all requests."""

    settings: Settings
    assistant: KnowledgeAssistant
    catalog: list[DocumentSummary]
    _owned_generator: OllamaGenerator | None = field(default=None, repr=False)

    @property
    def document_names(self) -> frozenset[str]:
        """Names of all indexed documents."""
        return frozenset(summary.name for summary in self.catalog)

    def close(self) -> None:
        """Release resources created by :func:`build_container`."""
        if self._owned_generator is not None:
            self._owned_generator.close()


def summarise(passages: list[Passage]) -> list[DocumentSummary]:
    """Return one catalog entry per document, sorted by name."""
    pages: defaultdict[str, set[int]] = defaultdict(set)
    counts: defaultdict[str, int] = defaultdict(int)
    for passage in passages:
        pages[passage.document].add(passage.page)
        counts[passage.document] += 1
    return [DocumentSummary(name, len(pages[name]), counts[name]) for name in sorted(counts)]


def load_encoder(model_name: str) -> Encoder:  # pragma: no cover - needs the `semantic` extra
    """Load a sentence-transformers model for hybrid retrieval."""
    # Imported lazily: sentence-transformers (and torch) is an optional, heavy dependency.
    from sentence_transformers import SentenceTransformer

    encoder: Encoder = SentenceTransformer(model_name)
    return encoder


def build_retriever(settings: Settings, encoder: Encoder | None = None) -> Retriever:
    """Read the configured corpus and build the retrieval index."""
    passages = read_documents(settings.corpus_dir, settings.chunk_size, settings.chunk_overlap)
    if encoder is None and settings.semantic_model:
        encoder = load_encoder(settings.semantic_model)
    return Retriever(passages, encoder)


def build_container(
    settings: Settings,
    *,
    encoder: Encoder | None = None,
    generator: Generator | None = None,
) -> AppContainer:
    """Build every long-lived component from ``settings``.

    ``encoder`` and ``generator`` override the configured implementations, which is
    how tests inject fakes.
    """
    started = perf_counter()
    retriever = build_retriever(settings, encoder)
    owned: OllamaGenerator | None = None
    if generator is None and settings.ollama_model:
        owned = OllamaGenerator(
            settings.ollama_model,
            base_url=settings.ollama_url,
            timeout=settings.ollama_timeout,
            max_retries=settings.ollama_max_retries,
        )
        generator = owned
    catalog = summarise(retriever.passages)
    logger.info(
        "index built",
        extra={
            "documents": len(catalog),
            "passages": len(retriever.passages),
            "hybrid": retriever.is_hybrid,
            "generation": generator is not None,
            "duration_ms": round((perf_counter() - started) * 1000, 2),
        },
    )
    return AppContainer(
        settings=settings,
        assistant=KnowledgeAssistant(retriever, generator),
        catalog=catalog,
        _owned_generator=owned,
    )
