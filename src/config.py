"""Shared environment-backed application settings."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, field_validator

from src.generation import GenerationSettings
from src.paths import PROJECT_ROOT, resolve_project_path


class Settings(GenerationSettings):
    """Validated API, storage, frontend, and existing LLM settings."""

    app_name: str = Field(default="ResearchMind", validation_alias="APP_NAME")
    app_version: str = Field(default="0.1.0", validation_alias="APP_VERSION")
    api_host: str = Field(default="127.0.0.1", validation_alias="API_HOST")
    api_port: int = Field(default=8000, ge=1, le=65535, validation_alias="API_PORT")
    streamlit_api_base_url: str = Field(
        default="http://127.0.0.1:8000", validation_alias="STREAMLIT_API_BASE_URL"
    )
    chroma_persist_directory: Path = Field(
        default=PROJECT_ROOT / "data" / "vector_store",
        validation_alias="CHROMA_PERSIST_DIRECTORY",
    )
    chroma_collection_name: str = Field(
        default="researchmind_vectors", validation_alias="CHROMA_COLLECTION_NAME"
    )
    document_storage_directory: Path = Field(
        default=Path("data/documents"), validation_alias="DOCUMENT_STORAGE_DIRECTORY"
    )
    upload_max_size_bytes: int = Field(
        default=50 * 1024 * 1024, gt=0, validation_alias="UPLOAD_MAX_SIZE_BYTES"
    )
    allowed_file_types: str = Field(
        default="pdf", validation_alias="ALLOWED_FILE_TYPES"
    )
    streamlit_request_timeout_seconds: float = Field(
        default=300.0, gt=0, validation_alias="STREAMLIT_REQUEST_TIMEOUT_SECONDS"
    )
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    cors_origins: tuple[str, ...] = Field(
        default=("http://localhost:8501", "http://127.0.0.1:8501"),
        validation_alias="CORS_ORIGINS",
    )

    @field_validator("app_name", "app_version", "api_host", "chroma_collection_name")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("value must not be empty")
        return cleaned

    @field_validator("chroma_persist_directory", mode="before")
    @classmethod
    def resolve_chroma_persist_directory(cls, value: str | Path) -> Path:
        """Anchor relative Chroma paths to the ResearchMind project root."""

        return resolve_project_path(value)

    @field_validator("document_storage_directory", mode="before")
    @classmethod
    def resolve_document_storage_directory(cls, value: str | Path) -> Path:
        """Anchor relative document paths to the ResearchMind project root."""

        return resolve_project_path(value)

    @field_validator("allowed_file_types")
    @classmethod
    def validate_file_types(cls, value: str) -> str:
        types = tuple(
            dict.fromkeys(item.strip().lower().lstrip(".") for item in value.split(","))
        )
        if not types or any(not item.isalnum() for item in types):
            raise ValueError("ALLOWED_FILE_TYPES must be comma-separated extensions")
        if set(types) != {"pdf"}:
            raise ValueError("PDF is the only supported ALLOWED_FILE_TYPES value")
        return ",".join(types)

    @field_validator("streamlit_api_base_url")
    @classmethod
    def validate_api_url(cls, value: str) -> str:
        normalized = value.rstrip("/")
        parsed = urlsplit(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("STREAMLIT_API_BASE_URL must be an HTTP(S) URL")
        if parsed.username or parsed.password:
            raise ValueError("STREAMLIT_API_BASE_URL must not embed credentials")
        return normalized

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            parsed = urlsplit(value)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError("CORS_ORIGINS values must be HTTP(S) origins")
            if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
                raise ValueError("CORS_ORIGINS values must contain origins only")
        return values

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        if normalized not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(
                "LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL"
            )
        return normalized

    @property
    def file_extensions(self) -> tuple[str, ...]:
        """Return normalized extension values suitable for API validation."""

        return tuple(self.allowed_file_types.split(","))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide validated configuration."""

    return Settings()
