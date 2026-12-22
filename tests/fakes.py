"""Test doubles and builders shared across the test suite."""

import re
from collections.abc import Sequence

import numpy as np

from hr_assistant.retrieval import Hit

# Each concept is one embedding dimension. The sample policies each mention exactly one
# concept, which makes the fake encoder's similarities easy to reason about.
CONCEPTS: dict[str, frozenset[str]] = {
    "leave": frozenset({"leave", "vacation", "holiday", "pto"}),
    "learning": frozenset({"course", "courses", "learning", "training", "reimbursement"}),
    "recruitment": frozenset({"recruitment", "interview", "hiring", "candidates"}),
}


class FakeEncoder:
    """Deterministic bag-of-concepts encoder standing in for sentence-transformers."""

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, sentences: list[str], normalize_embeddings: bool = True) -> np.ndarray:
        self.calls += 1
        vectors = np.zeros((len(sentences), len(CONCEPTS)))
        for row, sentence in enumerate(sentences):
            for token in re.findall(r"[a-z]+", sentence.lower()):
                for column, words in enumerate(CONCEPTS.values()):
                    if token in words:
                        vectors[row, column] += 1
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = np.divide(vectors, norms, out=np.zeros_like(vectors), where=norms > 0)
        return vectors


class FakeGenerator:
    """Generator that records its calls and returns a canned answer or raises."""

    def __init__(
        self, answer: str = "Employees accrue 20 days [1].", error: Exception | None = None
    ):
        self.answer = answer
        self.error = error
        self.calls: list[tuple[str, list[Hit]]] = []

    def generate(self, question: str, passages: Sequence[Hit]) -> str:
        self.calls.append((question, list(passages)))
        if self.error is not None:
            raise self.error
        return self.answer


def build_pdf(pages: Sequence[str]) -> bytes:
    """Return a minimal valid PDF with one Helvetica text line per page ('' = blank page)."""
    page_ids = [4 + 2 * index for index in range(len(pages))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for page_id, text in zip(page_ids, pages, strict=True):
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {page_id + 1} 0 R >>"
            ).encode()
        )
        stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode() if text else b""
        objects.append(f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream")

    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_offset = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        output += f"{offset:010d} 00000 n \n".encode()
    output += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n"
    ).encode()
    return bytes(output)
