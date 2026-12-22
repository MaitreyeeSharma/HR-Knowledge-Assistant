"""Document ingestion: read PDF, Markdown and text files into page-aware passages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

BUILTIN_CORPUS_DIR = Path(__file__).resolve().parent / "data" / "sample_policies"
"""Fictional sample policies bundled with the package (used by the benchmark)."""

SUPPORTED_SUFFIXES = frozenset({".pdf", ".md", ".txt"})
DEFAULT_CHUNK_SIZE = 120
DEFAULT_CHUNK_OVERLAP = 25


class NoSearchableTextError(ValueError):
    """Raised when a corpus contains no extractable text."""


@dataclass(frozen=True)
class Passage:
    """A chunk of text with the document and page it came from.

    Attributes:
        id: Stable identifier in the form ``<document>:<page>:<chunk>``.
        document: File name of the source document.
        page: 1-based page number (always 1 for Markdown and text files).
        text: Whitespace-normalised chunk text.
    """

    id: str
    document: str
    page: int
    text: str


def chunk_text(
    text: str,
    size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks on word boundaries.

    Args:
        text: Raw text; any run of whitespace is treated as a single separator.
        size: Maximum number of words per chunk.
        overlap: Number of trailing words repeated at the start of the next chunk.

    Returns:
        The chunks in document order. Empty or whitespace-only text yields no chunks.

    Raises:
        ValueError: If ``size`` is not positive or ``overlap`` is not in ``[0, size)``.
    """
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Require size > 0 and 0 <= overlap < size.")
    words = text.split()
    chunks: list[str] = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
    return chunks


def extract_pages(path: Path) -> list[str]:
    """Return the text of each page of a supported file.

    PDF pages without a text layer (for example scanned images) yield an empty string.
    Markdown and text files are treated as a single page.
    """
    if path.suffix.lower() == ".pdf":
        return [page.extract_text() or "" for page in PdfReader(path).pages]
    return [path.read_text(encoding="utf-8")]


def read_documents(
    directory: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Passage]:
    """Load every supported file in ``directory`` (non-recursive) as passages.

    Files are processed in name order so passage ids and ranking tie-breaks are
    deterministic.

    Raises:
        FileNotFoundError: If ``directory`` does not exist.
        NoSearchableTextError: If no file produced any text.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"Policy directory not found: {directory}")
    passages: list[Passage] = []
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        for page, text in enumerate(extract_pages(path), start=1):
            for index, chunk in enumerate(chunk_text(text, chunk_size, chunk_overlap), start=1):
                passages.append(Passage(f"{path.name}:{page}:{index}", path.name, page, chunk))
    if not passages:
        raise NoSearchableTextError(
            "No searchable text found. Scanned PDFs require OCR before import."
        )
    return passages
