"""Application services joining the existing ResearchMind pipeline modules."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

import pymupdf

from src.agents import ResearchWorkflow
from src.chunking import chunk_documents
from src.embeddings import SentenceTransformerEmbedder
from src.generation import GenerationSettings
from src.ingestion import ingest_pdfs
from src.paths import resolve_project_path
from src.vector_store import ChromaVectorStore, DuplicateVectorIDError

logger = logging.getLogger(__name__)

MAX_UPLOAD_SIZE_BYTES = 50 * 1024 * 1024
DEFAULT_DOCUMENT_DIRECTORY = Path("data/documents")


class UploadValidationError(ValueError):
    """Raised when an uploaded file is not a safe, readable PDF."""


@dataclass(frozen=True, slots=True)
class UploadOutcome:
    """Per-file result suitable for a concise UI status message."""

    filename: str
    status: str
    message: str
    page_count: int = 0
    chunk_count: int = 0


def _safe_filename(filename: str) -> str:
    basename = PureWindowsPath(filename).name
    basename = Path(basename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", basename).strip("._")
    if not cleaned:
        raise UploadValidationError("The uploaded filename is invalid.")
    if Path(cleaned).suffix.lower() != ".pdf":
        raise UploadValidationError("Only PDF files are supported.")
    return cleaned


def process_pdf_upload(
    filename: str,
    content: bytes,
    *,
    document_directory: str | Path = DEFAULT_DOCUMENT_DIRECTORY,
    embedder: SentenceTransformerEmbedder,
    vector_store: ChromaVectorStore,
    max_size_bytes: int = MAX_UPLOAD_SIZE_BYTES,
) -> UploadOutcome:
    """Persist, ingest, chunk, embed, and store one uploaded PDF safely."""

    safe_name = _safe_filename(filename)
    if not content:
        raise UploadValidationError("The uploaded PDF is empty.")
    if (
        isinstance(max_size_bytes, bool)
        or not isinstance(max_size_bytes, int)
        or max_size_bytes <= 0
    ):
        raise ValueError("max_size_bytes must be a positive integer")
    if len(content) > max_size_bytes:
        raise UploadValidationError(
            f"PDF exceeds the configured {max_size_bytes}-byte upload limit."
        )
    try:
        with pymupdf.open(stream=content, filetype="pdf") as pdf:
            if len(pdf) == 0:
                raise UploadValidationError("The PDF contains no pages.")
    except UploadValidationError:
        raise
    except Exception as exc:
        raise UploadValidationError("The file is not a readable PDF.") from exc

    digest = hashlib.sha256(content).hexdigest()
    root = resolve_project_path(document_directory)
    destination_directory = root / digest
    destination_directory.mkdir(parents=True, exist_ok=True)
    destination = destination_directory / safe_name
    try:
        if not destination.exists():
            with destination.open("xb") as pdf_file:
                pdf_file.write(content)
        ingestion = ingest_pdfs([destination])
        if not ingestion.documents:
            message = (
                ingestion.issues[0].message
                if ingestion.issues
                else "PDF ingestion failed."
            )
            raise UploadValidationError(message)
        chunks = chunk_documents(ingestion.documents)
        if not chunks:
            logger.info("No extractable text found in uploaded PDF %s", safe_name)
            return UploadOutcome(
                filename=safe_name,
                status="warning",
                message="PDF saved, but no text could be extracted. OCR is not enabled.",
                page_count=sum(len(document.pages) for document in ingestion.documents),
            )
        embedded_chunks = embedder.embed_chunks(chunks)
        vector_store.add_records(embedded_chunks)
        warnings = len(ingestion.issues)
        message = f"Indexed {len(chunks)} chunks from {sum(len(document.pages) for document in ingestion.documents)} pages."
        if warnings:
            message += f" Ingestion reported {warnings} page/document warning(s)."
        return UploadOutcome(
            filename=safe_name,
            status="success",
            message=message,
            page_count=sum(len(document.pages) for document in ingestion.documents),
            chunk_count=len(chunks),
        )
    except DuplicateVectorIDError:
        # Keep the source file: existing records may refer to it and are never
        # deleted or overwritten as part of duplicate handling.
        return UploadOutcome(
            filename=safe_name,
            status="duplicate",
            message="This PDF has already been uploaded to the collection.",
        )
    except Exception:
        logger.exception("PDF processing failed for %s", safe_name)
        raise


def create_workflow() -> ResearchWorkflow:
    """Create the existing bounded research workflow from environment config."""

    return ResearchWorkflow(settings=GenerationSettings())


@dataclass(slots=True)
class PipelineResources:
    """Shared local model and vector collection handles for a Streamlit session."""

    embedder: SentenceTransformerEmbedder
    vector_store: ChromaVectorStore


def create_pipeline_resources() -> PipelineResources:
    """Create lazy embedding and persistent vector-store resources."""

    return PipelineResources(
        embedder=SentenceTransformerEmbedder(),
        vector_store=ChromaVectorStore(),
    )
