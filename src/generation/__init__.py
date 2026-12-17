"""Grounded Retrieval-Augmented Generation for ResearchMind."""

from .config import GenerationSettings
from .context import BuiltContext, ContextBuilder, ContextConstructionError
from .llm import (
    GroundedAnswerPayload,
    LLMAPIError,
    LLMConfigurationError,
    LLMError,
    LLMTimeoutError,
    MalformedLLMResponseError,
    MissingAPIKeyError,
    OpenAIAnswerClient,
)
from .rag import (
    GenerationError,
    GenerationResponse,
    GenerationRetrievalError,
    ModelInformation,
    RAGGenerator,
    RetrievalMetadata,
    SourceReference,
)

__all__ = [
    "BuiltContext",
    "ContextBuilder",
    "ContextConstructionError",
    "GenerationError",
    "GenerationResponse",
    "GenerationRetrievalError",
    "GenerationSettings",
    "GroundedAnswerPayload",
    "LLMAPIError",
    "LLMConfigurationError",
    "LLMError",
    "LLMTimeoutError",
    "MalformedLLMResponseError",
    "MissingAPIKeyError",
    "ModelInformation",
    "OpenAIAnswerClient",
    "RAGGenerator",
    "RetrievalMetadata",
    "SourceReference",
]
