"""Semantic search over embeddings persisted in ChromaDB."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from src.embeddings import EmbeddingError, SentenceTransformerEmbedder
from src.vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PERSIST_DIRECTORY,
    ChromaVectorStore,
    MetadataValue,
    VectorSearchHit,
    VectorStoreError,
)

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 5
CANDIDATE_POOL_MULTIPLIER = 4
SOURCE_DIVERSITY_SCORE_GAP = 0.10
COMPARISON_SOURCE_DIVERSITY_SCORE_GAP = 0.20


class RetrievalError(RuntimeError):
    """Base exception for semantic retrieval failures."""


class QueryEmbeddingError(RetrievalError):
    """Raised when the query cannot be embedded."""


class SemanticSearchError(RetrievalError):
    """Raised when ChromaDB cannot complete a semantic query."""


class _QueryEmbedder(Protocol):
    def embed_text(self, text: str) -> Sequence[float]: ...


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """A retrieved chunk with its original metadata and cosine scores."""

    chunk_id: str
    text: str
    source_filename: str | None
    source_path: str | None
    page_number: int | None
    metadata: dict[str, MetadataValue]
    similarity_score: float
    distance: float


def _validate_top_k(top_k: int) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")


def _validate_threshold(score_threshold: float | None) -> None:
    if score_threshold is None:
        return
    if isinstance(score_threshold, bool) or not isinstance(
        score_threshold, (int, float)
    ):
        raise TypeError("score_threshold must be a number or None")
    if not math.isfinite(score_threshold):
        raise ValueError("score_threshold must be finite")
    if not -1.0 <= score_threshold <= 1.0:
        raise ValueError("score_threshold must be between -1.0 and 1.0")


def _text_metadata_value(
    metadata: Mapping[str, MetadataValue],
    key: str,
) -> str | None:
    value = metadata.get(key)
    return value if isinstance(value, str) else None


def _result_from_hit(hit: VectorSearchHit) -> RetrievalResult:
    metadata = dict(hit.metadata)
    page_number = metadata.get("page_number")

    return RetrievalResult(
        chunk_id=hit.chunk_id,
        text=hit.text,
        source_filename=(
            _text_metadata_value(metadata, "filename")
            or _text_metadata_value(metadata, "source_filename")
        ),
        source_path=_text_metadata_value(metadata, "source_path"),
        page_number=(
            page_number
            if isinstance(page_number, int) and not isinstance(page_number, bool)
            else None
        ),
        metadata=metadata,
        similarity_score=1.0 - hit.distance,
        distance=hit.distance,
    )


def _is_comparison_query(query: str) -> bool:
    """Identify queries that explicitly request cross-source comparison."""

    comparison_terms = (
        "compare",
        "comparison",
        "contrast",
        "difference",
        "differences",
        "similarity",
        "similarities",
        "versus",
        " vs ",
    )

    normalized_query = f" {query.casefold()} "

    return any(term in normalized_query for term in comparison_terms)


def _select_source_diverse_results(
    results: Sequence[RetrievalResult],
    *,
    top_k: int,
    score_gap: float = SOURCE_DIVERSITY_SCORE_GAP,
) -> tuple[RetrievalResult, ...]:
    """Select relevant results while encouraging competitive source diversity."""

    if len(results) <= top_k:
        return tuple(results)

    best_score = results[0].similarity_score
    best_per_source: dict[str, RetrievalResult] = {}

    for result in results:
        source = result.source_path or result.source_filename

        if source is None:
            continue

        if best_score - result.similarity_score > score_gap:
            break

        best_per_source.setdefault(source, result)

    selected: list[RetrievalResult] = []
    selected_ids: set[str] = set()

    # Include the strongest competitive result from each known source.
    for result in results:
        source = result.source_path or result.source_filename

        if source is not None and best_per_source.get(source) is result:
            selected.append(result)
            selected_ids.add(result.chunk_id)

            if len(selected) == top_k:
                return tuple(selected)

    # Fill remaining slots using the original relevance ranking.
    for result in results:
        if result.chunk_id in selected_ids:
            continue

        selected.append(result)
        selected_ids.add(result.chunk_id)

        if len(selected) == top_k:
            break

    return tuple(selected)


class SemanticRetriever:
    """Embed natural-language queries and search a persistent Chroma collection.

    The default embedder and collection match the document embedding and vector
    storage defaults. Dependencies may be injected to keep tests deterministic.
    """

    def __init__(
        self,
        *,
        embedder: _QueryEmbedder | None = None,
        vector_store: ChromaVectorStore | None = None,
        persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.embedder = SentenceTransformerEmbedder() if embedder is None else embedder
        self.vector_store = (
            ChromaVectorStore(persist_directory, collection_name)
            if vector_store is None
            else vector_store
        )

    def query(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        score_threshold: float | None = None,
    ) -> tuple[RetrievalResult, ...]:
        """Return relevant results with adaptive source diversity.

        Comparison queries allow a wider similarity gap between sources.
        Ordinary queries retain stricter relevance-based source selection.

        ``score_threshold`` is an inclusive cosine similarity threshold in the
        range [-1, 1]. ChromaDB's cosine distance is converted using 1 - distance.
        """

        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be empty or whitespace-only")

        _validate_top_k(top_k)
        _validate_threshold(score_threshold)

        try:
            collection_count = self.vector_store.count()

            if collection_count == 0:
                return ()

        except VectorStoreError as exc:
            logger.exception("Could not inspect vector collection before query")
            raise SemanticSearchError(
                f"Could not inspect vector collection: {exc}"
            ) from exc

        except Exception as exc:
            logger.exception("Unexpected failure inspecting vector collection")
            raise SemanticSearchError(
                f"Could not inspect vector collection: {exc}"
            ) from exc

        try:
            query_embedding = self.embedder.embed_text(query)

        except EmbeddingError as exc:
            logger.exception("Could not embed retrieval query")
            raise QueryEmbeddingError(f"Could not embed query: {exc}") from exc

        except Exception as exc:
            logger.exception("Unexpected query embedding failure")
            raise QueryEmbeddingError(f"Could not embed query: {exc}") from exc

        candidate_k = min(
            collection_count,
            top_k * CANDIDATE_POOL_MULTIPLIER,
        )

        try:
            hits = self.vector_store.query_by_embedding(
                query_embedding,
                n_results=candidate_k,
            )

        except VectorStoreError as exc:
            logger.exception("ChromaDB semantic search failed")
            raise SemanticSearchError(f"Semantic search failed: {exc}") from exc

        except Exception as exc:
            logger.exception("Unexpected ChromaDB retrieval failure")
            raise SemanticSearchError(f"Semantic search failed: {exc}") from exc

        results = tuple(_result_from_hit(hit) for hit in hits)

        # Apply the similarity threshold before source-diverse selection.
        if score_threshold is not None:
            results = tuple(
                result
                for result in results
                if result.similarity_score >= score_threshold
            )

        score_gap = (
            COMPARISON_SOURCE_DIVERSITY_SCORE_GAP
            if _is_comparison_query(query)
            else SOURCE_DIVERSITY_SCORE_GAP
        )

        selected_results = _select_source_diverse_results(
            results,
            top_k=top_k,
            score_gap=score_gap,
        )

        logger.info(
            "Retrieved %d candidates and selected %d results "
            "for query (top_k=%d, candidate_k=%d, score_gap=%.2f)",
            len(results),
            len(selected_results),
            top_k,
            candidate_k,
            score_gap,
        )

        return selected_results
