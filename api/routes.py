"""HTTP endpoints delegating to the existing ResearchMind pipeline."""

from __future__ import annotations

import logging
import re
import time
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from starlette.concurrency import run_in_threadpool

from api.dependencies import get_pipeline_resources, get_research_workflow
from api.schemas import (
    ApplicationInfo,
    DocumentsResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    ReadinessResponse,
    SourceResponse,
    UploadResponse,
)
from app.services import PipelineResources, UploadValidationError, process_pdf_upload
from src.agents import ResearchWorkflow
from src.config import Settings, get_settings
from src.vector_store import VectorStoreError

logger = logging.getLogger(__name__)
router = APIRouter()


def _request_id(request: Request) -> str:
    return request.state.request_id


def _diagnostic_value(value: object, pattern: str, fallback: str) -> str:
    """Allow only bounded identifiers and source locations into diagnostic logs."""

    if isinstance(value, str) and re.fullmatch(pattern, value):
        return value
    return fallback


@router.get("/", response_model=ApplicationInfo)
def application_info(
    settings: Annotated[Settings, Depends(get_settings)],
) -> ApplicationInfo:
    """Return non-sensitive service identity and version."""

    return ApplicationInfo(name=settings.app_name, version=settings.app_version)


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Report process liveness without checking external dependencies."""

    return HealthResponse(request_id=_request_id(request))


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse}},
)
def readiness(
    request: Request,
    response: Response,
    settings: Annotated[Settings, Depends(get_settings)],
    resources: Annotated[PipelineResources, Depends(get_pipeline_resources)],
) -> ReadinessResponse:
    """Check API config and local vector storage without paid model calls."""

    checks = {
        "llm_credentials_configured": settings.credentials_configured,
        "embedding_pipeline_configured": getattr(resources, "embedder", None)
        is not None,
        "vector_store_available": False,
    }
    try:
        resources.vector_store.collection_info()
        checks["vector_store_available"] = True
    except VectorStoreError as exc:
        logger.warning(
            "Readiness vector store check failed (%s)",
            type(exc).__name__,
            extra={"request_id": _request_id(request)},
        )
    ready = all(checks.values())
    if not ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        ready=ready, checks=checks, request_id=_request_id(request)
    )


@router.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={413: {}, 415: {}, 422: {}},
)
async def upload_document(
    request: Request,
    file: Annotated[UploadFile, File(...)],
    settings: Annotated[Settings, Depends(get_settings)],
    resources: Annotated[PipelineResources, Depends(get_pipeline_resources)],
) -> UploadResponse:
    """Validate and index one PDF; client may submit a batch as separate requests."""

    started = time.perf_counter()
    try:
        filename = file.filename or ""
        extension = (
            filename.rsplit(".", maxsplit=1)[-1].lower() if "." in filename else ""
        )
        if extension not in settings.file_extensions:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail={
                    "code": "unsupported_file_type",
                    "message": "Only configured PDF file types are accepted.",
                },
            )
        content = await file.read(settings.upload_max_size_bytes + 1)
        if len(content) > settings.upload_max_size_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail={
                    "code": "upload_too_large",
                    "message": "The uploaded file exceeds the configured size limit.",
                },
            )
        try:
            outcome = await run_in_threadpool(
                process_pdf_upload,
                filename,
                content,
                document_directory=settings.document_storage_directory,
                embedder=resources.embedder,
                vector_store=resources.vector_store,
                max_size_bytes=settings.upload_max_size_bytes,
            )
        except UploadValidationError as exc:
            logger.warning(
                "PDF upload rejected (%s)",
                type(exc).__name__,
                extra={"request_id": _request_id(request)},
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail={"code": "invalid_pdf", "message": str(exc)},
            ) from exc
        logger.info(
            "PDF upload processing finished",
            extra={
                "request_id": _request_id(request),
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
        return UploadResponse(
            filename=outcome.filename,
            status=outcome.status,
            message=outcome.message,
            page_count=outcome.page_count,
            chunk_count=outcome.chunk_count,
            request_id=_request_id(request),
        )
    finally:
        await file.close()


@router.post("/query", response_model=QueryResponse)
def query_documents(
    body: QueryRequest,
    request: Request,
    workflow: Annotated[ResearchWorkflow, Depends(get_research_workflow)],
) -> QueryResponse:
    """Run the bounded LangGraph workflow and return source-grounded references."""

    started = time.perf_counter()
    result = workflow.run(body.question)
    if result["completion_status"] == "failed":
        error = result.get("error") or {}
        logger.error(
            "Research workflow failed",
            extra={
                "request_id": _request_id(request),
                "failure_code": _diagnostic_value(
                    error.get("code"),
                    r"[A-Za-z_][A-Za-z0-9_]{0,63}",
                    "workflow_failure",
                ),
                "exception_class": _diagnostic_value(
                    error.get("exception_class"),
                    r"[A-Za-z_][A-Za-z0-9_]{0,63}",
                    "unavailable",
                ),
                "traceback_location": _diagnostic_value(
                    error.get("traceback_location"),
                    r"[A-Za-z0-9_.-]{1,128}:[0-9]{1,8}:[A-Za-z0-9_<>.-]{1,128}",
                    "unavailable",
                ),
            },
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "code": "research_failed",
                "message": "The research workflow could not complete this question.",
            },
        )
    generated = result.get("generated_response")
    if generated is None:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail={
                "code": "missing_answer",
                "message": "The research workflow did not return an answer.",
            },
        )
    documents = {item.chunk_id: item for item in result.get("retrieved_documents", ())}
    sources = tuple(
        SourceResponse(
            chunk_id=source.chunk_id,
            filename=source.filename,
            source_path=source.source_path,
            page_number=source.page_number,
            similarity_score=source.similarity_score,
            text=(
                documents[source.chunk_id].text
                if source.chunk_id in documents
                else None
            ),
        )
        for source in result.get("source_citations", ())
    )
    logger.info(
        "Research workflow completed",
        extra={
            "request_id": _request_id(request),
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        },
    )
    return QueryResponse(
        question=body.question,
        answer=generated.answer,
        completion_status=result["completion_status"],
        sources=sources,
        retrieval_attempt_count=result.get("retrieval_attempt_count", 0),
        request_id=_request_id(request),
    )


@router.get("/documents", response_model=DocumentsResponse)
def documents(
    request: Request,
    resources: Annotated[PipelineResources, Depends(get_pipeline_resources)],
) -> DocumentsResponse:
    """Return collection count and vector dimension without listing all records."""

    try:
        info = resources.vector_store.collection_info()
    except Exception as exc:
        logger.exception(
            "Collection summary failed (%s)",
            type(exc).__name__,
            extra={"request_id": _request_id(request)},
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": "collection_unavailable",
                "message": "The document collection is unavailable.",
            },
        ) from exc
    return DocumentsResponse(
        collection_name=info.name,
        record_count=info.count,
        embedding_dimension=info.embedding_dimension,
        request_id=_request_id(request),
    )
