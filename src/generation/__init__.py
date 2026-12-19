"""Grounded Retrieval-Augmented Generation for ResearchMind."""

from .config import GenerationSettings
from .context import BuiltContext, ContextBuilder, ContextConstructionError
from .llm import (
    GeminiAnswerClient,
    GroqAnswerClient,
    GroundedAnswerPayload,
    LLMAPIError,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMTimeoutError,
    MalformedLLMResponseError,
    MissingAPIKeyError,
    OpenAIAnswerClient,
    create_answer_client,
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
    "GeminiAnswerClient",
    "GenerationError",
    "GenerationResponse",
    "GenerationRetrievalError",
    "GenerationSettings",
    "GroqAnswerClient",
    "GroundedAnswerPayload",
    "LLMAPIError",
    "LLMAuthenticationError",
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
    "create_answer_client",
]
