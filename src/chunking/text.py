"""Page-aware text chunking for documents returned by PDF ingestion."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion import IngestedDocument

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A text chunk with stable identity and source metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int | None]


def _validate_configuration(chunk_size: int, chunk_overlap: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise TypeError("chunk_overlap must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")


def _chunk_id(
    source_path: str,
    page_number: int,
    chunk_index: int,
    text: str,
) -> str:
    identity = json.dumps(
        [source_path, page_number, chunk_index, text],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(identity).hexdigest()


def chunk_documents(
    documents: Iterable[IngestedDocument],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> tuple[DocumentChunk, ...]:
    """Split ingested PDF pages into traceable, overlapping character chunks.

    Each page is split separately so every chunk maps to one source page.
    Chunk sizes and overlap are measured in characters. Empty or whitespace-
    only pages are skipped. IDs are SHA-256 hashes of the source path, page
    number, position on that page, and chunk text.
    """

    _validate_configuration(chunk_size, chunk_overlap)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: list[DocumentChunk] = []

    for document in documents:
        document_chunk_count = 0
        for page in document.pages:
            if not page.text.strip():
                logger.debug(
                    "Skipping empty page %d in %s",
                    page.page_number,
                    document.filename,
                )
                continue

            page_chunks = splitter.split_text(page.text)
            for chunk_index, text in enumerate(page_chunks):
                metadata = dict(document.metadata)
                metadata.update(
                    {
                        "filename": document.filename,
                        "source_path": document.source_path,
                        "page_number": page.page_number,
                        "chunk_index": chunk_index,
                    }
                )
                chunks.append(
                    DocumentChunk(
                        chunk_id=_chunk_id(
                            document.source_path,
                            page.page_number,
                            chunk_index,
                            text,
                        ),
                        text=text,
                        metadata=metadata,
                    )
                )
                document_chunk_count += 1

        logger.info(
            "Created %d chunks from %s",
            document_chunk_count,
            document.filename,
        )

    return tuple(chunks)
