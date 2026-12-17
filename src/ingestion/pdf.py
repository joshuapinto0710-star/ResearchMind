"""PDF text extraction with explicit per-document and per-page outcomes."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pymupdf

logger = logging.getLogger(__name__)

IssueSeverity = Literal["warning", "error"]


@dataclass(frozen=True, slots=True)
class PageText:
    """Extracted text and source location for one PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class IngestedDocument:
    """A PDF and its page-by-page extracted text."""

    filename: str
    source_path: str
    pages: tuple[PageText, ...]
    metadata: dict[str, str | int | None]


@dataclass(frozen=True, slots=True)
class IngestionIssue:
    """A warning or error encountered while ingesting a PDF."""

    filename: str
    source_path: str
    code: str
    message: str
    severity: IssueSeverity
    page_number: int | None = None


@dataclass(frozen=True, slots=True)
class IngestionResult:
    """Successful documents and all issues encountered in a batch."""

    documents: tuple[IngestedDocument, ...]
    issues: tuple[IngestionIssue, ...]

    @property
    def has_errors(self) -> bool:
        """Return whether any document or page failed extraction."""

        return any(issue.severity == "error" for issue in self.issues)


def ingest_pdfs(paths: Iterable[str | Path]) -> IngestionResult:
    """Extract text page by page from multiple PDFs.

    Files that cannot be opened are recorded as errors while processing
    continues for the remaining inputs. Pages with no extractable text remain
    in the document with empty text and a warning; OCR is not performed.
    """

    documents: list[IngestedDocument] = []
    issues: list[IngestionIssue] = []

    for input_path in paths:
        path = Path(input_path)
        filename = path.name
        source_path = str(path)

        try:
            with pymupdf.open(source_path) as pdf:
                page_count = len(pdf)
                if page_count == 0:
                    issues.append(
                        IngestionIssue(
                            filename=filename,
                            source_path=source_path,
                            code="empty_pdf",
                            message="PDF contains no pages.",
                            severity="warning",
                        )
                    )

                pages: list[PageText] = []
                for index, page in enumerate(pdf, start=1):
                    extraction_failed = False
                    try:
                        text = page.get_text("text").strip()
                    except Exception as exc:
                        extraction_failed = True
                        logger.exception(
                            "Text extraction failed for %s page %d",
                            filename,
                            index,
                        )
                        issues.append(
                            IngestionIssue(
                                filename=filename,
                                source_path=source_path,
                                code="page_extraction_error",
                                message=f"Page text extraction failed: {exc}",
                                severity="error",
                                page_number=index,
                            )
                        )
                        text = ""

                    pages.append(PageText(page_number=index, text=text))
                    if not text and not extraction_failed:
                        issues.append(
                            IngestionIssue(
                                filename=filename,
                                source_path=source_path,
                                code="no_extractable_text",
                                message=(
                                    "Page contains no extractable text; it may be "
                                    "blank or require OCR."
                                ),
                                severity="warning",
                                page_number=index,
                            )
                        )

                pdf_metadata = pdf.metadata or {}
                metadata: dict[str, str | int | None] = {
                    "filename": filename,
                    "source_path": source_path,
                    "page_count": page_count,
                }
                metadata.update(
                    {
                        key: value if isinstance(value, str) else None
                        for key, value in pdf_metadata.items()
                    }
                )

                documents.append(
                    IngestedDocument(
                        filename=filename,
                        source_path=source_path,
                        pages=tuple(pages),
                        metadata=metadata,
                    )
                )
                logger.info(
                    "Ingested PDF %s with %d pages",
                    filename,
                    page_count,
                )
        except Exception as exc:
            logger.exception("Unable to ingest PDF %s", filename)
            issues.append(
                IngestionIssue(
                    filename=filename,
                    source_path=source_path,
                    code="document_extraction_error",
                    message=f"Unable to open or extract PDF: {exc}",
                    severity="error",
                )
            )

    return IngestionResult(documents=tuple(documents), issues=tuple(issues))
