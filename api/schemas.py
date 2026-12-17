"""Pydantic request and response schemas for the ResearchMind API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ErrorResponse(BaseModel):
    """Safe API error format with support-trace identifier."""

    code: str
    message: str
    request_id: str


class ApplicationInfo(BaseModel):
    """Public, non-sensitive service identity."""

    name: str
    version: str


class HealthResponse(BaseModel):
    """Liveness response."""

    status: str = "ok"
    request_id: str


class ReadinessResponse(BaseModel):
    """Readiness checks; failed dependencies are named without secret values."""

    ready: bool
    checks: dict[str, bool]
    request_id: str


class UploadResponse(BaseModel):
    """Structured result from indexing one uploaded PDF."""

    filename: str
    status: str
    message: str
    page_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    request_id: str


class QueryRequest(BaseModel):
    """Natural-language research query."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=10_000)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be empty or whitespace-only")
        return cleaned


class SourceResponse(BaseModel):
    """Validated source citation and its matched passage for the UI."""

    chunk_id: str
    filename: str | None = None
    source_path: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    similarity_score: float | None = None
    text: str | None = None


class QueryResponse(BaseModel):
    """Grounded workflow answer and source references."""

    question: str
    answer: str
    completion_status: str
    sources: tuple[SourceResponse, ...]
    retrieval_attempt_count: int = Field(ge=0)
    request_id: str


class DocumentsResponse(BaseModel):
    """Constant-time collection summary without enumerating stored records."""

    collection_name: str
    record_count: int = Field(ge=0)
    embedding_dimension: int | None = Field(default=None, ge=1)
    request_id: str
