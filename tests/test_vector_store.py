"""Tests for persistent ChromaDB vector storage."""

from pathlib import Path

import pytest

from src.embeddings import EmbeddedChunk
from src.vector_store import (
    ChromaVectorStore,
    DuplicateVectorIDError,
    EmbeddingDimensionError,
    VectorRecordValidationError,
    VectorStorePersistenceError,
)


def _record(
    chunk_id: str = "chunk-1",
    *,
    text: str = "Source passage",
    embedding: tuple[float, ...] = (0.6, 0.8),
    metadata: dict[str, str | int | float | bool | None] | None = None,
) -> EmbeddedChunk:
    return EmbeddedChunk(
        chunk_id=chunk_id,
        embedding=embedding,
        text=text,
        metadata=(
            metadata
            if metadata is not None
            else {
                "filename": "paper.pdf",
                "source_path": "papers/paper.pdf",
                "page_number": 3,
                "chunk_index": 0,
                "title": "Research paper",
                "author": None,
            }
        ),
    )


def test_creates_collection_in_persistent_database(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")

    info = store.collection_info()

    assert info.name == "researchmind_vectors"
    assert info.count == 0
    assert info.embedding_dimension is None
    assert info.metadata["hnsw:space"] == "cosine"
    assert store.list_collections() == ("researchmind_vectors",)


def test_relative_path_is_project_anchored_and_directory_is_created(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src import paths

    project_root = tmp_path / "project"
    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setattr(paths, "PROJECT_ROOT", project_root)
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    store = ChromaVectorStore("data/vectors")

    expected_path = (project_root / "data/vectors").resolve()
    assert store.persist_directory == expected_path
    assert expected_path.is_dir()
    assert store.collection_info().name == "researchmind_vectors"
    assert store.collection_info().metadata["hnsw:space"] == "cosine"


def test_inserts_and_retrieves_single_record_with_metadata(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")
    record = _record()

    store.add_record(record)
    retrieved = store.get_by_id(record.chunk_id)

    assert retrieved is not None
    assert retrieved.chunk_id == record.chunk_id
    assert retrieved.embedding == pytest.approx(record.embedding)
    assert retrieved.text == record.text
    assert retrieved.metadata == record.metadata
    assert store.count() == 1


def test_inserts_batches_and_reports_collection_dimension(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")
    records = [_record("one"), _record("two", text="Second passage")]

    assert store.add_records(records) == 2
    assert store.count() == 2
    assert store.collection_info().embedding_dimension == 2


def test_existing_id_is_rejected_without_modification(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")
    original = _record()
    store.add_record(original)

    with pytest.raises(DuplicateVectorIDError, match="already exists"):
        store.add_record(
            _record("chunk-1", text="Updated passage", metadata={"revision": 2})
        )

    retrieved = store.get_by_id("chunk-1")
    assert retrieved is not None
    assert retrieved.text == original.text
    assert retrieved.metadata == original.metadata
    assert store.count() == 1


def test_rejects_duplicate_ids_inside_batch_before_write(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")

    with pytest.raises(VectorRecordValidationError, match="duplicate chunk IDs"):
        store.add_records([_record("same"), _record("same", text="last")])

    assert store.count() == 0


def test_rejects_inconsistent_batch_dimensions(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")

    with pytest.raises(EmbeddingDimensionError, match="same dimension"):
        store.add_records(
            [
                _record("two", embedding=(1.0, 0.0)),
                _record("three", embedding=(1.0, 0.0, 0.0)),
            ]
        )

    assert store.count() == 0


def test_rejects_dimension_mismatch_with_existing_collection(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")
    store.add_record(_record())

    with pytest.raises(EmbeddingDimensionError, match="collection dimension 2"):
        store.add_record(_record("wrong-dimension", embedding=(1.0, 0.0, 0.0)))

    assert store.count() == 1


@pytest.mark.parametrize(
    "embedding",
    [(), (float("nan"), 1.0), (float("inf"), 1.0), (True, 1.0)],
)
def test_rejects_invalid_embedding_values(
    tmp_path: Path,
    embedding: tuple[float, ...],
) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")

    with pytest.raises(VectorRecordValidationError):
        store.add_record(_record(embedding=embedding))

    assert store.count() == 0


def test_rejects_invalid_metadata(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")

    with pytest.raises(VectorRecordValidationError, match="scalar or None"):
        store.add_record(_record(metadata={"nested": {"value": 1}}))  # type: ignore[arg-type]

    assert store.count() == 0


def test_preserves_empty_metadata(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")
    record = _record(metadata={})

    store.add_record(record)

    retrieved = store.get_by_id(record.chunk_id)
    assert retrieved is not None
    assert retrieved.metadata == {}


def test_reopens_persistent_collection(tmp_path: Path) -> None:
    directory = tmp_path / "vectors"
    first_store = ChromaVectorStore(directory)
    first_store.add_record(_record())

    reopened_store = ChromaVectorStore(directory)

    assert reopened_store.count() == 1
    assert reopened_store.get_by_id("chunk-1") is not None


def test_missing_record_returns_none(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "vectors")

    assert store.get_by_id("missing") is None


def test_explicit_record_and_collection_deletion(tmp_path: Path) -> None:
    directory = tmp_path / "vectors"
    store = ChromaVectorStore(directory)
    store.add_record(_record())

    assert store.delete_record("chunk-1")
    assert not store.delete_record("chunk-1")
    assert store.count() == 0

    store.add_record(_record())
    store.delete_collection()
    assert store.list_collections() == ()

    recreated = ChromaVectorStore(directory)
    assert recreated.count() == 0


def test_reports_database_initialization_error(tmp_path: Path) -> None:
    database_path = tmp_path / "not-a-directory"
    database_path.write_text("not a database directory", encoding="utf-8")

    with pytest.raises(VectorStorePersistenceError, match="Could not open collection"):
        ChromaVectorStore(database_path)
