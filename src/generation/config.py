"""Environment-backed settings for grounded answer generation."""

from __future__ import annotations

from typing import Any, Literal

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

    provider: Literal["gemini", "groq", "openai"] = Field(
        default="gemini", validation_alias="LLM_PROVIDER"
    )
    api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("OPENAI_API_KEY", "RESEARCHMIND_OPENAI_API_KEY"),
    )
    model: str = Field(default="gpt-4o-mini", validation_alias="OPENAI_MODEL")
    base_url: str | None = Field(default=None, validation_alias="OPENAI_BASE_URL")
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias="GEMINI_API_KEY"
    )
    gemini_model: str = Field(
        default="gemini-3.8-flash", validation_alias="GEMINI_MODEL"
    )
    groq_api_key: SecretStr | None = Field(
        default=None, validation_alias="GROQ_API_KEY"
    )
    groq_model: str = Field(
        default="openai/gpt-oss-120b", validation_alias="GROQ_MODEL"
    )
    groq_base_url: str = Field(
        default="https://api.groq.com/openai/v1", validation_alias="GROQ_BASE_URL"
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        validation_alias=AliasChoices("LLM_TEMPERATURE", "OPENAI_TEMPERATURE"),
    )
    max_output_tokens: int = Field(
        default=1000,
        gt=0,
        validation_alias=AliasChoices(
            "LLM_MAX_OUTPUT_TOKENS", "OPENAI_MAX_OUTPUT_TOKENS"
        ),
    )
    timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        le=120.0,
        validation_alias=AliasChoices("LLM_TIMEOUT_SECONDS", "OPENAI_TIMEOUT_SECONDS"),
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

    @field_validator("model", "gemini_model", "groq_model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("model must not be empty")
        return normalized

    @field_validator("groq_base_url")
    @classmethod
    def validate_groq_base_url(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("GROQ_BASE_URL must not be empty")
        return normalized

    @field_validator("provider", mode="before")
    @classmethod
    def normalize_provider(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return value.strip().lower()

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = value.strip()
        return normalized or None

    @property
    def active_api_key(self) -> SecretStr | None:
        """Return the credential selected by the configured LLM provider."""

        if self.provider == "groq":
            return self.groq_api_key
        if self.provider == "openai":
            return self.api_key
        return self.gemini_api_key

    @property
    def active_model(self) -> str:
        """Return the model selected by the configured LLM provider."""

        if self.provider == "groq":
            return self.groq_model
        if self.provider == "openai":
            return self.model
        return self.gemini_model

    @property
    def credentials_configured(self) -> bool:
        """Whether the active provider has a non-empty API key configured."""

        key = self.active_api_key
        value = key.get_secret_value().strip() if key else ""
        return bool(value and not value.casefold().startswith("replace-with-"))
