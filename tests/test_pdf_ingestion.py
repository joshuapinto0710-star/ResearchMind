"""Tests for page-preserving PDF ingestion."""

from pathlib import Path

import pymupdf
import pytest

from src.ingestion import ingest_pdfs


def _write_pdf(path: Path, page_texts: list[str]) -> Path:
    document = pymupdf.open()
    for text in page_texts:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    document.save(path)
    document.close()
    return path


def _write_zero_page_pdf(path: Path) -> Path:
    """Write a minimal valid PDF with an empty page tree."""

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [] /Count 0 >>",
    ]
    parts = [b"%PDF-1.4\n"]
    offsets = [0]
    for object_number, body in enumerate(objects, start=1):
        offsets.append(sum(map(len, parts)))
        parts.append(f"{object_number} 0 obj\n".encode())
        parts.extend((body, b"\nendobj\n"))

    xref_offset = sum(map(len, parts))
    parts.append(b"xref\n0 3\n0000000000 65535 f \n")
    parts.extend(
        f"{offset:010} 00000 n \n".encode() for offset in offsets[1:]
    )
    parts.extend(
        (
            b"trailer\n<< /Size 3 /Root 1 0 R >>\nstartxref\n",
            f"{xref_offset}\n%%EOF\n".encode(),
        )
    )
    path.write_bytes(b"".join(parts))
    return path


def test_extracts_text_and_source_metadata(tmp_path: Path) -> None:
    pdf_path = _write_pdf(tmp_path / "research.pdf", ["Evidence on page one"])

    result = ingest_pdfs([pdf_path])

    assert len(result.documents) == 1
    document = result.documents[0]
    assert document.filename == "research.pdf"
    assert document.source_path == str(pdf_path)
    assert document.metadata["filename"] == "research.pdf"
    assert document.metadata["page_count"] == 1
    assert document.pages[0].page_number == 1
    assert "Evidence on page one" in document.pages[0].text
    assert not result.issues


def test_preserves_page_numbers_and_empty_pages(tmp_path: Path) -> None:
    pdf_path = _write_pdf(tmp_path / "pages.pdf", ["First page", "", "Third page"])

    result = ingest_pdfs([pdf_path])

    pages = result.documents[0].pages
    assert [page.page_number for page in pages] == [1, 2, 3]
    assert "First page" in pages[0].text
    assert pages[1].text == ""
    assert "Third page" in pages[2].text
    assert [(issue.code, issue.page_number) for issue in result.issues] == [
        ("no_extractable_text", 2)
    ]


def test_ingests_multiple_documents(tmp_path: Path) -> None:
    first = _write_pdf(tmp_path / "first.pdf", ["First document"])
    second = _write_pdf(tmp_path / "second.pdf", ["Second document"])

    result = ingest_pdfs([first, second])

    assert [document.filename for document in result.documents] == [
        "first.pdf",
        "second.pdf",
    ]
    assert [document.pages[0].text for document in result.documents] == [
        "First document",
        "Second document",
    ]
    assert not result.issues


def test_records_empty_pdf(tmp_path: Path) -> None:
    pdf_path = _write_zero_page_pdf(tmp_path / "empty.pdf")

    result = ingest_pdfs([pdf_path])

    assert len(result.documents) == 1
    assert result.documents[0].pages == ()
    assert [(issue.code, issue.severity) for issue in result.issues] == [
        ("empty_pdf", "warning")
    ]
    assert not result.has_errors


def test_records_page_extraction_error_and_keeps_page(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pdf_path = _write_pdf(tmp_path / "page-error.pdf", ["First", "Second"])
    original_get_text = pymupdf.Page.get_text

    def fail_first_page(page: pymupdf.Page, option: str = "text") -> str:
        if page.number == 0:
            raise RuntimeError("simulated extraction failure")
        return original_get_text(page, option)

    monkeypatch.setattr(pymupdf.Page, "get_text", fail_first_page)

    result = ingest_pdfs([pdf_path])

    assert [page.page_number for page in result.documents[0].pages] == [1, 2]
    assert result.documents[0].pages[0].text == ""
    assert "Second" in result.documents[0].pages[1].text
    assert [(issue.code, issue.page_number) for issue in result.issues] == [
        ("page_extraction_error", 1)
    ]
    assert result.has_errors


@pytest.mark.parametrize("content", [b"not a PDF", b""])
def test_records_unreadable_pdf_and_continues(
    tmp_path: Path,
    content: bytes,
) -> None:
    broken_pdf = tmp_path / "broken.pdf"
    broken_pdf.write_bytes(content)
    valid_pdf = _write_pdf(tmp_path / "valid.pdf", ["Still processed"])

    result = ingest_pdfs([broken_pdf, valid_pdf])

    assert [document.filename for document in result.documents] == ["valid.pdf"]
    assert len(result.issues) == 1
    assert result.issues[0].filename == "broken.pdf"
    assert result.issues[0].code == "document_extraction_error"
    assert result.issues[0].severity == "error"
    assert result.has_errors
