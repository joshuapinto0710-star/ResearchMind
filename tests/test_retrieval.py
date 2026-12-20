"""Tests for semantic query embedding and ChromaDB retrieval."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from src.embeddings import EmbeddedChunk
from src.retrieval import (
    QueryEmbeddingError,
    RetrievalResult,
    SemanticRetriever,
    SemanticSearchError,
)
from src.retrieval.semantic import (
    _is_comparison_query,
    _select_source_diverse_results,
)
from src.vector_store import ChromaVectorStore, VectorStorePersistenceError


class _StubEmbedder:
    def __init__(self, embedding: Sequence[float] = (1.0, 0.0)) -> None:
        self.embedding = embedding
        self.queries: list[str] = []
        self.error: Exception | None = None

    def embed_text(self, text: str) -> Sequence[float]:
        self.queries.append(text)
        if self.error is not None:
            raise self.error
        return self.embedding


def _record(
    chunk_id: str,
    embedding: tuple[float, float],
    *,
    metadata: dict[str, str | int | None] | None = None,
    text: str | None = None,
) -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk_id=chunk_id,
        embedding=embedding,
        text=text or f"Passage {chunk_id}",
        metadata=(
            metadata
            if metadata is not None
            else {
                "filename": f"{chunk_id}.pdf",
                "source_path": f"papers/{chunk_id}.pdf",
                "page_number": 2,
                "author": "Researcher",
            }
        ),
    )


def _populated_store(path: Path, collection: str = "test_docs") -> ChromaVectorStore:
    store = ChromaVectorStore(path, collection)
    store.add_records(
        [
            _record("best", (1.0, 0.0)),
            _record("middle", (0.8, 0.6)),
            _record("weak", (0.0, 1.0)),
        ]
    )
    return store


def _retrieval_result(
    chunk_id: str,
    similarity_score: float,
    *,
    source_path: str | None,
) -> RetrievalResult:
    source_filename = (
        source_path.rsplit("/", maxsplit=1)[-1] if source_path is not None else None
    )
    return RetrievalResult(
        chunk_id=chunk_id,
        text=f"Passage {chunk_id}",
        source_filename=source_filename,
        source_path=source_path,
        page_number=2,
        metadata={
            "filename": source_filename,
            "source_path": source_path,
            "page_number": 2,
        },
        similarity_score=similarity_score,
        distance=1.0 - similarity_score,
    )


def test_embeds_query_and_returns_semantic_results_in_order(tmp_path: Path) -> None:
    store = _populated_store(tmp_path / "vectors")
    embedder = _StubEmbedder()
    retriever = SemanticRetriever(embedder=embedder, vector_store=store)

    results = retriever.query("find related research", top_k=2)

    assert embedder.queries == ["find related research"]
    assert [result.chunk_id for result in results] == ["best", "middle"]
    assert len(results) == 2
    assert results[0].text == "Passage best"


def test_preserves_source_fields_and_original_metadata(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors", "metadata_test")
    metadata = {
        "filename": "source.pdf",
        "source_path": "papers/source.pdf",
        "page_number": 7,
        "optional": None,
    }
    store.add_record(_record("source", (1.0, 0.0), metadata=metadata))
    result = SemanticRetriever(
        embedder=_StubEmbedder(),
        vector_store=store,
    ).query("source query")[0]

    assert result.source_filename == "source.pdf"
    assert result.source_path == "papers/source.pdf"
    assert result.page_number == 7
    assert result.metadata == metadata
    assert result.metadata is not metadata


def test_reports_cosine_similarity_and_distance(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors", "scores")
    store.add_record(_record("aligned", (1.0, 0.0)))

    result = SemanticRetriever(embedder=_StubEmbedder(), vector_store=store).query(
        "aligned"
    )[0]

    assert result.distance == pytest.approx(0.0, abs=1e-6)
    assert result.similarity_score == pytest.approx(1.0, abs=1e-6)


def test_filters_matches_by_inclusive_score_threshold(tmp_path: Path) -> None:
    store = _populated_store(tmp_path / "vectors", "threshold")

    results = SemanticRetriever(embedder=_StubEmbedder(), vector_store=store).query(
        "research", top_k=3, score_threshold=0.8
    )

    assert [result.chunk_id for result in results] == ["best", "middle"]


def test_empty_collection_returns_without_loading_embedder(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors", "empty")
    embedder = _StubEmbedder()

    results = SemanticRetriever(embedder=embedder, vector_store=store).query("query")

    assert results == ()
    assert embedder.queries == []


def test_rejects_whitespace_query(tmp_path: Path) -> None:
    retriever = SemanticRetriever(
        embedder=_StubEmbedder(),
        vector_store=ChromaVectorStore(tmp_path / "vectors", "whitespace"),
    )

    with pytest.raises(ValueError, match="whitespace-only"):
        retriever.query(" \n ")


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_rejects_invalid_top_k(tmp_path: Path, top_k: object) -> None:
    retriever = SemanticRetriever(
        embedder=_StubEmbedder(),
        vector_store=ChromaVectorStore(tmp_path / "vectors", "invalid_top_k"),
    )

    with pytest.raises((TypeError, ValueError), match="top_k"):
        retriever.query("query", top_k=top_k)  # type: ignore[arg-type]


def test_missing_metadata_returns_none_source_fields(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors", "no_metadata")
    store.add_record(_record("bare", (1.0, 0.0), metadata={}))

    result = SemanticRetriever(embedder=_StubEmbedder(), vector_store=store).query(
        "query"
    )[0]

    assert result.metadata == {}
    assert result.source_filename is None
    assert result.source_path is None
    assert result.page_number is None


def test_wraps_query_embedding_failures(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors", "embedding_failure")
    store.add_record(_record("item", (1.0, 0.0)))
    embedder = _StubEmbedder()
    embedder.error = RuntimeError("model unavailable")

    with pytest.raises(QueryEmbeddingError, match="Could not embed query"):
        SemanticRetriever(embedder=embedder, vector_store=store).query("query")


def test_wraps_chroma_retrieval_failures(tmp_path: Path) -> None:
    class FailingStore:
        def count(self) -> int:
            return 1

        def query_by_embedding(
            self,
            embedding: Sequence[float],
            *,
            n_results: int,
        ) -> tuple[()]:
            raise VectorStorePersistenceError("database unavailable")

    with pytest.raises(SemanticSearchError, match="Semantic search failed"):
        SemanticRetriever(
            embedder=_StubEmbedder(),
            vector_store=FailingStore(),  # type: ignore[arg-type]
        ).query("query")


def test_uses_configured_collection_and_database(tmp_path: Path) -> None:
    path = tmp_path / "custom_vectors"
    retriever = SemanticRetriever(
        embedder=_StubEmbedder(),
        persist_directory=path,
        collection_name="custom_collection",
    )
    retriever.vector_store.add_record(_record("item", (1.0, 0.0)))

    assert retriever.vector_store.collection_name == "custom_collection"
    reopened = ChromaVectorStore(path, "custom_collection")
    assert reopened.count() == 1
    assert retriever.query("query")[0].chunk_id == "item"


def test_candidate_pool_expands_beyond_top_k() -> None:
    class CandidateStore:
        def __init__(self) -> None:
            self.requested_n_results: int | None = None

        def count(self) -> int:
            return 10

        def query_by_embedding(
            self,
            embedding: Sequence[float],
            *,
            n_results: int,
        ) -> tuple:
            self.requested_n_results = n_results
            return tuple(
                type(
                    "Hit",
                    (),
                    {
                        "chunk_id": f"chunk-{index}",
                        "text": f"Passage {index}",
                        "metadata": {
                            "filename": f"paper-{index % 3}.pdf",
                            "source_path": f"papers/paper-{index % 3}.pdf",
                            "page_number": 1,
                        },
                        "distance": 0.1,
                    },
                )()
                for index in range(n_results)
            )

    store = CandidateStore()
    retriever = SemanticRetriever(
        embedder=_StubEmbedder(),
        vector_store=store,  # type: ignore[arg-type]
    )

    results = retriever.query("find research", top_k=2)

    assert store.requested_n_results == 8
    assert len(results) == 2


def test_ordinary_query_uses_source_gap_and_refills_from_relevance_ranking() -> None:
    results = (
        _retrieval_result("a-1", 0.90, source_path="papers/a.pdf"),
        _retrieval_result("a-2", 0.88, source_path="papers/a.pdf"),
        _retrieval_result("b-1", 0.87, source_path="papers/b.pdf"),
        _retrieval_result("b-2", 0.84, source_path="papers/b.pdf"),
        _retrieval_result("c-1", 0.79, source_path="papers/c.pdf"),
    )

    selected = _select_source_diverse_results(
        results,
        top_k=3,
        score_gap=0.10,
    )

    assert [result.chunk_id for result in selected] == ["a-1", "b-1", "a-2"]
    assert not any(result.chunk_id == "c-1" for result in selected)


def test_comparison_query_uses_wider_source_gap_before_refill() -> None:
    class CandidateStore:
        def count(self) -> int:
            return 4

        def query_by_embedding(
            self,
            embedding: Sequence[float],
            *,
            n_results: int,
        ) -> tuple:
            assert n_results == 4
            return (
                type(
                    "Hit",
                    (),
                    {
                        "chunk_id": "a-1",
                        "text": "Best source A passage",
                        "metadata": {
                            "filename": "a.pdf",
                            "source_path": "papers/a.pdf",
                            "page_number": 1,
                        },
                        "distance": 0.05,
                    },
                )(),
                type(
                    "Hit",
                    (),
                    {
                        "chunk_id": "a-2",
                        "text": "Next source A passage",
                        "metadata": {
                            "filename": "a.pdf",
                            "source_path": "papers/a.pdf",
                            "page_number": 2,
                        },
                        "distance": 0.06,
                    },
                )(),
                type(
                    "Hit",
                    (),
                    {
                        "chunk_id": "b-1",
                        "text": "Best source B passage",
                        "metadata": {
                            "filename": "b.pdf",
                            "source_path": "papers/b.pdf",
                            "page_number": 1,
                        },
                        "distance": 0.20,
                    },
                )(),
                type(
                    "Hit",
                    (),
                    {
                        "chunk_id": "b-2",
                        "text": "Next source B passage",
                        "metadata": {
                            "filename": "b.pdf",
                            "source_path": "papers/b.pdf",
                            "page_number": 2,
                        },
                        "distance": 0.21,
                    },
                )(),
            )

    retriever = SemanticRetriever(
        embedder=_StubEmbedder(),
        vector_store=CandidateStore(),  # type: ignore[arg-type]
    )

    ordinary = retriever.query("retrieve relevant sources", top_k=2)
    comparison = retriever.query("Compare source A and source B", top_k=2)

    # B is 0.15 below the best score: outside the ordinary 0.10 gap but
    # inside the comparison 0.20 gap. Refill gives ordinary retrieval A's
    # next-ranked result, while comparison retrieval selects B's representative.
    assert [result.chunk_id for result in ordinary] == ["a-1", "a-2"]
    assert [result.chunk_id for result in comparison] == ["a-1", "b-1"]

    assert _is_comparison_query("Compare RAG and DPR")
    assert _is_comparison_query("What is the difference between RAG and DPR?")
    assert not _is_comparison_query("How does RAG work?")


def test_source_selection_includes_candidate_exactly_at_score_gap_boundary() -> None:
    results = (
        _retrieval_result("a-1", 0.10, source_path="papers/a.pdf"),
        _retrieval_result("a-2", 0.05, source_path="papers/a.pdf"),
        _retrieval_result("b-1", 0.00, source_path="papers/b.pdf"),
    )

    selected = _select_source_diverse_results(
        results,
        top_k=2,
        score_gap=0.10,
    )

    assert results[0].similarity_score - results[2].similarity_score == 0.10
    assert len(results) > 2
    assert [result.chunk_id for result in selected] == ["a-1", "b-1"]


def test_missing_source_metadata_is_refilled_without_losing_ranked_result() -> None:
    results = (
        _retrieval_result("unknown", 0.95, source_path=None),
        _retrieval_result("known", 0.90, source_path="papers/known.pdf"),
        _retrieval_result("known-fill", 0.85, source_path="papers/known.pdf"),
    )

    selected = _select_source_diverse_results(
        results,
        top_k=2,
        score_gap=0.10,
    )

    assert [result.chunk_id for result in selected] == ["known", "unknown"]


def test_all_missing_source_metadata_preserves_ranked_results() -> None:
    results = (
        _retrieval_result("unknown-1", 0.95, source_path=None),
        _retrieval_result("unknown-2", 0.90, source_path=None),
        _retrieval_result("unknown-3", 0.85, source_path=None),
    )

    selected = _select_source_diverse_results(
        results,
        top_k=2,
        score_gap=0.10,
    )

    assert [result.chunk_id for result in selected] == ["unknown-1", "unknown-2"]
