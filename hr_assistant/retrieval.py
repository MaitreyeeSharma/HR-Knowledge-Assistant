from dataclasses import dataclass
from typing import Protocol
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .documents import Passage


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


class Encoder(Protocol):
    def encode(self, sentences, normalize_embeddings=True): ...


class Retriever:
    """TF-IDF retrieval, with optional semantic retrieval and rank fusion."""

    def __init__(self, passages: list[Passage], encoder: Encoder | None = None):
        if not passages:
            raise ValueError("No passages provided.")
        self.passages = passages
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([p.text for p in passages])
        self.encoder = encoder
        self.embeddings = None if encoder is None else encoder.encode([p.text for p in passages], normalize_embeddings=True)

    def search(self, query: str, limit: int = 4, document: str | None = None) -> list[Hit]:
        if limit < 1:
            raise ValueError("limit must be positive")
        lexical = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        eligible = [i for i, p in enumerate(self.passages) if document is None or p.document == document]
        if self.encoder is None:
            ranked = sorted(eligible, key=lambda i: (-lexical[i], i))
            return [Hit(self.passages[i], float(lexical[i])) for i in ranked[:limit] if lexical[i] >= 0.08]
        semantic = np.asarray(self.embeddings) @ np.asarray(self.encoder.encode([query], normalize_embeddings=True))[0]
        lexical_rank = sorted(eligible, key=lambda i: (-lexical[i], i))
        semantic_rank = sorted(eligible, key=lambda i: (-semantic[i], i))
        scores = {i: 0.0 for i in eligible}
        for ranking in (lexical_rank, semantic_rank):
            for rank, i in enumerate(ranking, 1):
                scores[i] += 1 / (60 + rank)
        ranked = sorted(eligible, key=lambda i: (-scores[i], i))
        return [Hit(self.passages[i], scores[i]) for i in ranked
                if lexical[i] >= 0.08 or semantic[i] >= 0.45][:limit]
