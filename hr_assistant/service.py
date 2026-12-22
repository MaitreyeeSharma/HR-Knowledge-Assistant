from dataclasses import asdict
from time import perf_counter
from typing import Protocol

from .retrieval import Hit, Retriever


class Generator(Protocol):
    def generate(self, question: str, passages: list[Hit]) -> str: ...


class KnowledgeAssistant:
    """Return source passages by default, or opt into generated answers."""

    def __init__(self, retriever: Retriever, generator: Generator | None = None):
        self.retriever = retriever
        self.generator = generator

    def answer(self, question: str, document: str | None = None, limit: int = 4) -> dict:
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        started = perf_counter()
        hits = self.retriever.search(question, limit, document)
        sources = [{"citation": i + 1, **asdict(hit.passage), "score": round(hit.score, 4)}
                   for i, hit in enumerate(hits)]
        if not hits:
            answer = "I could not find relevant policy text. Check the policy library or contact HR."
            mode = "insufficient_evidence"
        elif self.generator is None:
            answer = "\n\n".join(f"[{i + 1}] {hit.passage.text}" for i, hit in enumerate(hits))
            mode = "retrieved_passages"
        else:
            answer = self.generator.generate(question, hits)
            mode = "generated"
        return {"answer": answer, "mode": mode, "sources": sources,
                "latency_ms": round((perf_counter() - started) * 1000, 2)}
