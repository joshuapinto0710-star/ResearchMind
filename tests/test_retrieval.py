"""Tests for semantic query embedding and ChromaDB retrieval."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from src.embeddings import EmbeddedChunk
from src.retrieval import (
    QueryEmbeddingError,
    SemanticRetriever,
    SemanticSearchError,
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

    result = SemanticRetriever(
        embedder=_StubEmbedder(), vector_store=store
    ).query("aligned")[0]

    assert result.distance == pytest.approx(0.0, abs=1e-6)
    assert result.similarity_score == pytest.approx(1.0, abs=1e-6)


def test_filters_matches_by_inclusive_score_threshold(tmp_path: Path) -> None:
    store = _populated_store(tmp_path / "vectors", "threshold")

    results = SemanticRetriever(
        embedder=_StubEmbedder(), vector_store=store
    ).query("research", top_k=3, score_threshold=0.8)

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

    result = SemanticRetriever(
        embedder=_StubEmbedder(), vector_store=store
    ).query("query")[0]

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
