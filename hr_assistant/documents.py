from dataclasses import dataclass
from pathlib import Path
import re

from pypdf import PdfReader


@dataclass(frozen=True)
class Passage:
    id: str
    document: str
    page: int
    text: str


def chunk_text(text: str, size: int = 120, overlap: int = 25):
    """Chunk on word boundaries, preserving some preceding context."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require 0 <= overlap < size.")
    words = re.sub(r"\s+", " ", text).strip().split()
    for start in range(0, len(words), size - overlap):
        yield " ".join(words[start:start + size])
        if start + size >= len(words):
            break


def read_documents(directory: Path) -> list[Passage]:
    passages = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        if path.suffix.lower() == ".pdf":
            pages = [(page.extract_text() or "") for page in PdfReader(path).pages]
        else:
            pages = [path.read_text(encoding="utf-8")]
        for page, text in enumerate(pages, 1):
            for index, chunk in enumerate(chunk_text(text), 1):
                passages.append(Passage(f"{path.name}:{page}:{index}", path.name, page, chunk))
    if not passages:
        raise ValueError("No searchable text found. Scanned PDFs require OCR before import.")
    return passages
