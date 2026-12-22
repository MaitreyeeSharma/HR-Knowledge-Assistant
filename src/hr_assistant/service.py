"""Question answering orchestration: retrieval, abstention and optional generation."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from time import perf_counter

from hr_assistant.generator import Generator
from hr_assistant.retrieval import DEFAULT_LIMIT, Hit, Retriever, SearchFilters

INSUFFICIENT_EVIDENCE_ANSWER = (
    "I could not find relevant policy text. Check the policy library or contact HR."
)
SCORE_DECIMALS = 4


class AnswerMode(StrEnum):
    """How the answer text was produced."""

    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    RETRIEVED_PASSAGES = "retrieved_passages"
    GENERATED = "generated"


@dataclass(frozen=True)
class Source:
    """A cited passage returned alongside an answer."""

    citation: int
    id: str
    document: str
    page: int
    text: str
    score: float

    @classmethod
    def from_hit(cls, citation: int, hit: Hit) -> Source:
        """Build a source with a 1-based citation number from a retrieval hit."""
        passage = hit.passage
        return cls(
            citation=citation,
            id=passage.id,
            document=passage.document,
            page=passage.page,
            text=passage.text,
            score=round(hit.score, SCORE_DECIMALS),
        )


@dataclass(frozen=True)
class Answer:
    """Answer text, how it was produced, its sources and end-to-end latency."""

    answer: str
    mode: AnswerMode
    sources: list[Source]
    latency_ms: float


class KnowledgeAssistant:
    """Return cited source passages by default, or opt into generated answers.

    If retrieval finds no passage above the relevance threshold the assistant
    abstains instead of answering.
    """

    def __init__(self, retriever: Retriever, generator: Generator | None = None) -> None:
        self.retriever = retriever
        self.generator = generator

    def answer(
        self,
        question: str,
        *,
        filters: SearchFilters | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> Answer:
        """Answer ``question`` from the indexed corpus.

        Raises:
            ValueError: If the question is blank or ``limit`` is not positive.
            hr_assistant.generator.GenerationError: If generation is enabled and fails.
        """
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        started = perf_counter()
        hits = self.retriever.search(question, limit, filters)
        sources = [Source.from_hit(number, hit) for number, hit in enumerate(hits, start=1)]
        if not hits:
            text, mode = INSUFFICIENT_EVIDENCE_ANSWER, AnswerMode.INSUFFICIENT_EVIDENCE
        elif self.generator is None:
            text = "\n\n".join(f"[{source.citation}] {source.text}" for source in sources)
            mode = AnswerMode.RETRIEVED_PASSAGES
        else:
            text, mode = self.generator.generate(question, hits), AnswerMode.GENERATED
        latency_ms = round((perf_counter() - started) * 1000, 2)
        return Answer(answer=text, mode=mode, sources=sources, latency_ms=latency_ms)
