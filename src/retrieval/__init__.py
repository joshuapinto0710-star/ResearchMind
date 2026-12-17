"""Semantic retrieval over persisted document embeddings."""

from .semantic import (
    DEFAULT_TOP_K,
    QueryEmbeddingError,
    RetrievalError,
    RetrievalResult,
    SemanticRetriever,
    SemanticSearchError,
)

__all__ = [
    "DEFAULT_TOP_K",
    "QueryEmbeddingError",
    "RetrievalError",
    "RetrievalResult",
    "SemanticRetriever",
    "SemanticSearchError",
]
