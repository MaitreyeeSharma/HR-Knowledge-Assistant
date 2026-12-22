"""Lexical (TF-IDF) retrieval with optional semantic reciprocal-rank fusion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from hr_assistant.documents import Passage

LEXICAL_THRESHOLD = 0.08
"""Minimum TF-IDF cosine similarity for a passage to count as evidence."""

SEMANTIC_THRESHOLD = 0.45
"""Minimum embedding cosine similarity for a passage to count as evidence (hybrid mode)."""

RRF_K = 60
"""Reciprocal-rank-fusion damping constant (Cormack et al., 2009)."""

DEFAULT_LIMIT = 4


class Encoder(Protocol):
    """Sentence encoder interface, satisfied by ``sentence_transformers.SentenceTransformer``."""

    def encode(self, sentences: list[str], normalize_embeddings: bool = ...) -> Any:
        """Return one embedding per sentence as a 2-D array-like."""
        ...


@dataclass(frozen=True)
class Hit:
    """A retrieved passage and its ranking score (not a calibrated probability)."""

    passage: Passage
    score: float


@dataclass(frozen=True)
class SearchFilters:
    """Metadata restrictions applied before ranking.

    Attributes:
        documents: Only search these document names. ``None`` searches all documents.
        page_from: Inclusive lower page bound.
        page_to: Inclusive upper page bound.
    """

    documents: frozenset[str] | None = None
    page_from: int | None = None
    page_to: int | None = None

    def __post_init__(self) -> None:
        if (
            self.page_from is not None
            and self.page_to is not None
            and self.page_from > self.page_to
        ):
            raise ValueError("page_from must be less than or equal to page_to.")

    def matches(self, passage: Passage) -> bool:
        """Return whether ``passage`` satisfies every filter."""
        if self.documents is not None and passage.document not in self.documents:
            return False
        if self.page_from is not None and passage.page < self.page_from:
            return False
        return self.page_to is None or passage.page <= self.page_to


class Retriever:
    """Rank passages for a query.

    Without an encoder, passages are ranked by TF-IDF cosine similarity and those
    below :data:`LEXICAL_THRESHOLD` are dropped. With an encoder, the lexical and
    semantic rankings are combined with reciprocal rank fusion and a passage is kept
    if it clears either the lexical or the semantic threshold. A query with no
    passage above threshold returns no hits, which callers treat as abstention.
    """

    def __init__(self, passages: Sequence[Passage], encoder: Encoder | None = None) -> None:
        if not passages:
            raise ValueError("No passages provided.")
        self.passages: list[Passage] = list(passages)
        texts = [passage.text for passage in self.passages]
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform(texts)
        self.encoder = encoder
        self.embeddings: np.ndarray[Any, Any] | None = (
            None
            if encoder is None
            else np.asarray(encoder.encode(texts, normalize_embeddings=True))
        )

    @property
    def documents(self) -> list[str]:
        """Sorted names of the indexed documents."""
        return sorted({passage.document for passage in self.passages})

    @property
    def is_hybrid(self) -> bool:
        """Whether semantic rank fusion is enabled."""
        return self.encoder is not None

    def search(
        self,
        query: str,
        limit: int = DEFAULT_LIMIT,
        filters: SearchFilters | None = None,
    ) -> list[Hit]:
        """Return at most ``limit`` hits for ``query``, best first.

        Ties are broken by corpus order so results are deterministic.

        Raises:
            ValueError: If ``limit`` is less than 1.
        """
        if limit < 1:
            raise ValueError("limit must be positive")
        lexical = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        eligible = [
            index
            for index, passage in enumerate(self.passages)
            if filters is None or filters.matches(passage)
        ]
        lexical_rank = sorted(eligible, key=lambda i: (-lexical[i], i))

        if self.encoder is None or self.embeddings is None:
            return [
                Hit(self.passages[i], float(lexical[i]))
                for i in lexical_rank[:limit]
                if lexical[i] >= LEXICAL_THRESHOLD
            ]

        query_embedding = np.asarray(self.encoder.encode([query], normalize_embeddings=True))[0]
        semantic = self.embeddings @ query_embedding
        semantic_rank = sorted(eligible, key=lambda i: (-semantic[i], i))
        fused = {index: 0.0 for index in eligible}
        for ranking in (lexical_rank, semantic_rank):
            for rank, index in enumerate(ranking, start=1):
                fused[index] += 1 / (RRF_K + rank)
        ranked = sorted(eligible, key=lambda i: (-fused[i], i))
        relevant = [
            i
            for i in ranked
            if lexical[i] >= LEXICAL_THRESHOLD or semantic[i] >= SEMANTIC_THRESHOLD
        ]
        return [Hit(self.passages[i], fused[i]) for i in relevant[:limit]]
