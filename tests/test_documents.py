from pathlib import Path

import pytest

from fakes import build_pdf
from hr_assistant.documents import (
    BUILTIN_CORPUS_DIR,
    NoSearchableTextError,
    chunk_text,
    read_documents,
)


@pytest.mark.parametrize(
    ("text", "size", "overlap", "expected"),
    [
        ("a b c d e", 3, 1, ["a b c", "c d e"]),
        ("a b c d e f g", 3, 1, ["a b c", "c d e", "e f g"]),
        ("a b c", 3, 1, ["a b c"]),
        ("a b", 5, 2, ["a b"]),
        ("a b c d", 2, 0, ["a b", "c d"]),
        ("  a\n\tb   c  ", 10, 0, ["a b c"]),
        ("", 3, 1, []),
        ("   \n ", 3, 1, []),
    ],
)
def test_chunk_text(text: str, size: int, overlap: int, expected: list[str]) -> None:
    assert chunk_text(text, size, overlap) == expected


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-1, 0), (3, 3), (3, 4), (3, -1)])
def test_chunk_text_rejects_invalid_parameters(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("a b c", size, overlap)


def test_chunks_cover_every_word() -> None:
    words = [f"w{index}" for index in range(250)]
    chunks = chunk_text(" ".join(words), size=120, overlap=25)
    assert len(chunks) == 3
    assert chunks[0].split()[-25:] == chunks[1].split()[:25]
    assert chunks[-1].split()[-1] == "w249"


def test_builtin_corpus_is_loaded(passages: list) -> None:
    assert {passage.document for passage in passages} == {
        "learning.md",
        "leave.md",
        "recruitment.md",
    }
    assert all(passage.page == 1 for passage in passages)
    assert passages[0].id == f"{passages[0].document}:1:1"


def test_unsupported_files_are_ignored(tmp_path: Path) -> None:
    (tmp_path / "policy.txt").write_text("Expense claims need receipts.", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    (tmp_path / "nested").mkdir()

    passages = read_documents(tmp_path)

    assert [passage.document for passage in passages] == ["policy.txt"]


def test_chunk_settings_are_applied(tmp_path: Path) -> None:
    (tmp_path / "policy.md").write_text("one two three four five six", encoding="utf-8")

    passages = read_documents(tmp_path, chunk_size=4, chunk_overlap=2)

    assert [passage.text for passage in passages] == ["one two three four", "three four five six"]
    assert [passage.id for passage in passages] == ["policy.md:1:1", "policy.md:1:2"]


def test_empty_corpus_raises(tmp_path: Path) -> None:
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")
    with pytest.raises(NoSearchableTextError, match="OCR"):
        read_documents(tmp_path)


def test_missing_directory_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_documents(tmp_path / "missing")


def test_pdf_pages_are_tracked(tmp_path: Path) -> None:
    pdf = build_pdf(["Annual leave accrues monthly", "", "Overtime requires approval"])
    (tmp_path / "handbook.pdf").write_bytes(pdf)

    passages = read_documents(tmp_path)

    assert [(passage.document, passage.page) for passage in passages] == [
        ("handbook.pdf", 1),
        ("handbook.pdf", 3),
    ]
    assert "Annual leave accrues monthly" in passages[0].text
    assert "Overtime requires approval" in passages[1].text


def test_pdf_without_text_layer_raises(tmp_path: Path) -> None:
    (tmp_path / "scan.pdf").write_bytes(build_pdf(["", ""]))
    with pytest.raises(NoSearchableTextError):
        read_documents(tmp_path)


def test_builtin_corpus_ships_with_package() -> None:
    assert sorted(path.name for path in BUILTIN_CORPUS_DIR.glob("*.md")) == [
        "learning.md",
        "leave.md",
        "recruitment.md",
    ]
