"""Tests for page-aware, traceable document chunking."""

from pathlib import Path

import pymupdf
import pytest

from src.chunking import chunk_documents
from src.ingestion import IngestedDocument, PageText, ingest_pdfs


def _document(
    text: str,
    *,
    filename: str = "paper.pdf",
    source_path: str = "papers/paper.pdf",
    page_number: int = 1,
    metadata: dict[str, str | int | None] | None = None,
) -> IngestedDocument:
    return IngestedDocument(
        filename=filename,
        source_path=source_path,
        pages=(PageText(page_number=page_number, text=text),),
        metadata=metadata or {"title": "Research paper", "page_count": 1},
    )


def _write_pdf(path: Path, text: str) -> Path:
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text)
    document.save(path)
    document.close()
    return path


def test_creates_basic_chunk_with_source_metadata() -> None:
    document = _document(
        "A short passage for research.", metadata={"author": "A. Author"}
    )

    chunks = chunk_documents([document], chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    assert chunks[0].text == "A short passage for research."
    assert chunks[0].metadata == {
        "author": "A. Author",
        "filename": "paper.pdf",
        "source_path": "papers/paper.pdf",
        "page_number": 1,
        "chunk_index": 0,
    }


def test_splits_long_documents_within_chunk_size() -> None:
    text = " ".join(f"word{index}" for index in range(80))

    chunks = chunk_documents([_document(text)], chunk_size=80, chunk_overlap=12)

    assert len(chunks) > 1
    assert all(0 < len(chunk.text) <= 80 for chunk in chunks)
    assert "word0" in chunks[0].text
    assert "word79" in chunks[-1].text


def test_applies_configured_overlap() -> None:
    document = _document("abcdefghij")

    chunks = chunk_documents(
        [document],
        chunk_size=6,
        chunk_overlap=2,
    )

    assert [chunk.text for chunk in chunks] == ["abcdef", "efghij"]


def test_chunk_ids_are_deterministic() -> None:
    document = _document("Repeatable content for stable identifiers.")

    first = chunk_documents([document], chunk_size=16, chunk_overlap=3)
    second = chunk_documents([document], chunk_size=16, chunk_overlap=3)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert len({chunk.chunk_id for chunk in first}) == len(first)


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [(0, 0), (-1, 0), (10, -1), (10, 10)],
)
def test_rejects_invalid_configuration(
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    with pytest.raises(ValueError):
        chunk_documents(
            [_document("text")], chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )


@pytest.mark.parametrize(("chunk_size", "chunk_overlap"), [(True, 0), (10, False)])
def test_rejects_non_integer_configuration(
    chunk_size: int,
    chunk_overlap: int,
) -> None:
    with pytest.raises(TypeError):
        chunk_documents(
            [_document("text")], chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )


def test_skips_empty_pages_and_empty_documents() -> None:
    empty_page_document = _document("  \n\t")
    empty_document = IngestedDocument(
        filename="empty.pdf",
        source_path="papers/empty.pdf",
        pages=(),
        metadata={"page_count": 0},
    )

    assert chunk_documents([empty_page_document, empty_document]) == ()


def test_chunks_multiple_documents_without_losing_traceability() -> None:
    documents = [
        _document(
            "First document text.", filename="first.pdf", source_path="first.pdf"
        ),
        _document(
            "Second document text.", filename="second.pdf", source_path="second.pdf"
        ),
    ]

    chunks = chunk_documents(documents)

    assert [chunk.metadata["filename"] for chunk in chunks] == [
        "first.pdf",
        "second.pdf",
    ]
    assert [chunk.metadata["source_path"] for chunk in chunks] == [
        "first.pdf",
        "second.pdf",
    ]


def test_accepts_documents_from_pdf_ingestion(tmp_path: Path) -> None:
    pdf_path = _write_pdf(tmp_path / "ingested.pdf", "Extracted from the source PDF.")
    ingestion_result = ingest_pdfs([pdf_path])

    chunks = chunk_documents(ingestion_result.documents)

    assert len(chunks) == 1
    assert chunks[0].metadata["filename"] == "ingested.pdf"
    assert chunks[0].metadata["source_path"] == str(pdf_path)
    assert chunks[0].metadata["page_number"] == 1
    assert "Extracted from the source PDF." in chunks[0].text
