"""Environment-backed settings for grounded answer generation."""

from __future__ import annotations

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class GenerationSettings(BaseSettings):
    """Validated runtime settings loaded from environment or project ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "RESEARCHMIND_OPENAI_API_KEY"),
    )
    model: str = Field(default="gpt-4o-mini", validation_alias="OPENAI_MODEL")
    base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        validation_alias="OPENAI_TEMPERATURE",
    )
    max_output_tokens: int = Field(
        default=1000,
        gt=0,
        validation_alias="OPENAI_MAX_OUTPUT_TOKENS",
    )
    timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        validation_alias="OPENAI_TIMEOUT_SECONDS",
    )
    context_char_budget: int = Field(
        default=16000,
        gt=0,
        validation_alias="RAG_CONTEXT_CHAR_BUDGET",
    )
    top_k: int = Field(default=5, gt=0, validation_alias="RAG_TOP_K")
    score_threshold: float | None = Field(
        default=None,
        ge=-1.0,
        le=1.0,
        validation_alias="RAG_SCORE_THRESHOLD",
    )

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("model must not be empty")
        return normalized

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None
