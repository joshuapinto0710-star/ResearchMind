"""Persistent ChromaDB storage for precomputed document embeddings."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import chromadb

from src.paths import PROJECT_ROOT, resolve_project_path

logger = logging.getLogger(__name__)

DEFAULT_PERSIST_DIRECTORY = PROJECT_ROOT / "data" / "vector_store"
DEFAULT_COLLECTION_NAME = "researchmind_vectors"
_EMPTY_METADATA_KEY = "_researchmind_empty_metadata"
_METADATA_JSON_KEY = "_researchmind_metadata_json"

MetadataValue = str | int | float | bool | None


class VectorStoreError(RuntimeError):
    """Base exception for vector storage failures."""


class VectorRecordValidationError(VectorStoreError, ValueError):
    """Raised when a record is invalid for ChromaDB storage."""


class EmbeddingDimensionError(VectorRecordValidationError):
    """Raised when vectors in a batch or collection have different widths."""


class DuplicateVectorIDError(VectorRecordValidationError):
    """Raised when a record ID already exists in the collection."""


class VectorStorePersistenceError(VectorStoreError):
    """Raised when ChromaDB cannot persist or read collection data."""


class _VectorRecordInput(Protocol):
    @property
    def chunk_id(self) -> str: ...

    @property
    def embedding(self) -> Sequence[float]: ...

    @property
    def text(self) -> str: ...

    @property
    def metadata(self) -> Mapping[str, MetadataValue]: ...


@dataclass(frozen=True, slots=True)
class StoredVectorRecord:
    """A record retrieved from ChromaDB."""

    chunk_id: str
    embedding: tuple[float, ...]
    text: str
    metadata: dict[str, MetadataValue]


@dataclass(frozen=True, slots=True)
class CollectionInfo:
    """Basic inspection details for the active collection."""

    name: str
    count: int
    embedding_dimension: int | None
    metadata: dict[str, object]


@dataclass(frozen=True, slots=True)
class VectorSearchHit:
    """A stored vector record and its ChromaDB distance."""

    chunk_id: str
    text: str
    metadata: dict[str, MetadataValue]
    distance: float


def _validate_metadata(
    metadata: Mapping[str, MetadataValue],
) -> dict[str, MetadataValue]:
    if not isinstance(metadata, Mapping):
        raise VectorRecordValidationError("metadata must be a mapping")

    validated: dict[str, MetadataValue] = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            raise VectorRecordValidationError("metadata keys must be non-empty strings")
        if key == "chroma:document":
            raise VectorRecordValidationError(
                "metadata key 'chroma:document' is reserved by ChromaDB"
            )
        if key == _EMPTY_METADATA_KEY:
            raise VectorRecordValidationError(
                f"metadata key {_EMPTY_METADATA_KEY!r} is reserved internally"
            )
        if key == _METADATA_JSON_KEY:
            raise VectorRecordValidationError(
                f"metadata key {_METADATA_JSON_KEY!r} is reserved internally"
            )
        if value is not None and not isinstance(value, (str, int, float, bool)):
            raise VectorRecordValidationError(
                f"metadata value for {key!r} must be a scalar or None"
            )
        if isinstance(value, float) and not math.isfinite(value):
            raise VectorRecordValidationError(
                f"metadata value for {key!r} must be finite"
            )
        validated[key] = value
    return validated


def _restore_metadata(
    metadata: Mapping[str, MetadataValue] | None,
    chunk_id: str,
) -> dict[str, MetadataValue]:
    restored = dict(metadata or {})
    restored.pop(_EMPTY_METADATA_KEY, None)
    metadata_json = restored.pop(_METADATA_JSON_KEY, None)
    if metadata_json is not None:
        try:
            return _validate_metadata(json.loads(metadata_json))
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise VectorStorePersistenceError(
                f"Stored metadata for record {chunk_id!r} is invalid"
            ) from exc
    return restored


def _validate_record(record: _VectorRecordInput) -> StoredVectorRecord:
    chunk_id = record.chunk_id
    if not isinstance(chunk_id, str) or not chunk_id.strip():
        raise VectorRecordValidationError("chunk_id must be a non-empty string")
    if not isinstance(record.text, str):
        raise VectorRecordValidationError("record text must be a string")

    vector = _validate_embedding(record.embedding)
    metadata = _validate_metadata(record.metadata)
    return StoredVectorRecord(
        chunk_id=chunk_id,
        embedding=vector,
        text=record.text,
        metadata=metadata,
    )


def _validate_embedding(embedding: Sequence[float]) -> tuple[float, ...]:
    if not isinstance(embedding, Sequence) or isinstance(embedding, (str, bytes)):
        raise VectorRecordValidationError("embedding must be a non-empty sequence")
    if not embedding:
        raise VectorRecordValidationError("embedding must not be empty")

    vector: list[float] = []
    for index, value in enumerate(embedding):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise VectorRecordValidationError(
                f"embedding value at index {index} must be numeric"
            )
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise VectorRecordValidationError(
                f"embedding value at index {index} must be finite"
            )
        vector.append(numeric_value)

    return tuple(vector)


class ChromaVectorStore:
    """Persistent local vector storage for precomputed embeddings.

    Existing IDs are rejected, avoiding ChromaDB's metadata merge behavior
    from silently retaining stale fields. Database contents are never cleared
    automatically.
    """

    def __init__(
        self,
        persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        self.persist_directory = resolve_project_path(persist_directory)
        self.collection_name = collection_name
        self._deleted = False

        try:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self.persist_directory))
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )
        except Exception as exc:
            logger.exception(
                "Unable to open ChromaDB collection %s at %s",
                collection_name,
                self.persist_directory,
            )
            raise VectorStorePersistenceError(
                f"Could not open collection {collection_name!r} at "
                f"{str(self.persist_directory)!r}: {exc}"
            ) from exc

    def _ensure_active(self) -> None:
        if self._deleted:
            raise VectorStoreError(
                "This store's collection was deleted; create a new store instance"
            )

    def _existing_dimension(self) -> int | None:
        self._ensure_active()
        try:
            if self._collection.count() == 0:
                return None
            result = self._collection.get(limit=1, include=["embeddings"])
            embeddings = result.get("embeddings")
            if embeddings is None or len(embeddings) == 0:
                raise VectorStorePersistenceError(
                    "Collection contains records but returned no stored embeddings"
                )
            return len(embeddings[0])
        except VectorStorePersistenceError:
            raise
        except Exception as exc:
            logger.exception(
                "Unable to inspect embedding dimensions for %s",
                self.collection_name,
            )
            raise VectorStorePersistenceError(
                f"Could not inspect collection {self.collection_name!r}: {exc}"
            ) from exc

    def add_record(self, record: _VectorRecordInput) -> None:
        """Insert one record by its deterministic chunk ID."""

        self.add_records([record])

    def add_records(self, records: Iterable[_VectorRecordInput]) -> int:
        """Insert records as one validated batch.

        Returns the number of records written. IDs already in the collection
        and duplicate IDs within ``records`` raise before the write.
        """

        self._ensure_active()
        validated = [_validate_record(record) for record in records]
        if not validated:
            return 0

        ids = [record.chunk_id for record in validated]
        if len(ids) != len(set(ids)):
            raise VectorRecordValidationError(
                "record batch contains duplicate chunk IDs"
            )

        dimensions = {len(record.embedding) for record in validated}
        if len(dimensions) != 1:
            raise EmbeddingDimensionError(
                "all embeddings in a batch must have the same dimension"
            )
        batch_dimension = dimensions.pop()
        existing_dimension = self._existing_dimension()
        if existing_dimension is not None and batch_dimension != existing_dimension:
            raise EmbeddingDimensionError(
                f"embedding dimension {batch_dimension} does not match the "
                f"collection dimension {existing_dimension}"
            )

        try:
            existing = self._collection.get(ids=ids, include=["metadatas"])
            existing_ids = existing.get("ids", [])
        except Exception as exc:
            logger.exception("Unable to check existing IDs in %s", self.collection_name)
            raise VectorStorePersistenceError(
                f"Could not check record IDs in collection {self.collection_name!r}: {exc}"
            ) from exc
        if existing_ids:
            raise DuplicateVectorIDError(
                f"record ID already exists: {existing_ids[0]!r}"
            )

        metadatas: list[dict[str, MetadataValue]] = []
        for record in validated:
            metadata = dict(record.metadata)
            metadata[_METADATA_JSON_KEY] = json.dumps(
                record.metadata,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            metadatas.append(metadata)

        try:
            self._collection.upsert(
                ids=ids,
                embeddings=[list(record.embedding) for record in validated],
                documents=[record.text for record in validated],
                metadatas=metadatas,
            )
        except Exception as exc:
            logger.exception(
                "Unable to write %d records to collection %s",
                len(validated),
                self.collection_name,
            )
            raise VectorStorePersistenceError(
                f"Could not write records to collection {self.collection_name!r}: {exc}"
            ) from exc

        logger.info(
            "Inserted %d vector records into collection %s",
            len(validated),
            self.collection_name,
        )
        return len(validated)

    def get_by_id(self, chunk_id: str) -> StoredVectorRecord | None:
        """Retrieve one stored record, or return ``None`` if absent."""

        self._ensure_active()
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise VectorRecordValidationError("chunk_id must be a non-empty string")
        try:
            result = self._collection.get(
                ids=[chunk_id],
                include=["documents", "embeddings", "metadatas"],
            )
        except Exception as exc:
            logger.exception("Unable to retrieve vector record %s", chunk_id)
            raise VectorStorePersistenceError(
                f"Could not retrieve record {chunk_id!r}: {exc}"
            ) from exc

        ids = result.get("ids", [])
        if not ids:
            return None
        metadata = _restore_metadata(
            (result.get("metadatas") or [{}])[0],
            chunk_id,
        )
        embeddings = result.get("embeddings")
        documents = result.get("documents")
        if embeddings is None or documents is None:
            raise VectorStorePersistenceError(
                f"Stored record {chunk_id!r} is missing its embedding or text"
            )
        return StoredVectorRecord(
            chunk_id=ids[0],
            embedding=tuple(float(value) for value in embeddings[0]),
            text=documents[0],
            metadata=metadata,
        )

    def query_by_embedding(
        self,
        embedding: Sequence[float],
        *,
        n_results: int,
    ) -> tuple[VectorSearchHit, ...]:
        """Return nearest records and raw Chroma distances for a query vector."""

        self._ensure_active()
        if isinstance(n_results, bool) or not isinstance(n_results, int):
            raise TypeError("n_results must be an integer")
        if n_results <= 0:
            raise ValueError("n_results must be greater than zero")
        query = _validate_embedding(embedding)
        dimension = self._existing_dimension()
        if dimension is None:
            return ()
        if len(query) != dimension:
            raise EmbeddingDimensionError(
                f"query embedding dimension {len(query)} does not match the "
                f"collection dimension {dimension}"
            )
        result_count = min(n_results, self.count())
        if result_count == 0:
            return ()
        try:
            result = self._collection.query(
                query_embeddings=[list(query)],
                n_results=result_count,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            logger.exception(
                "Vector query failed for collection %s", self.collection_name
            )
            raise VectorStorePersistenceError(
                f"Could not query collection {self.collection_name!r}: {exc}"
            ) from exc

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        if not (len(ids) == len(documents) == len(metadatas) == len(distances)):
            raise VectorStorePersistenceError(
                "ChromaDB returned incomplete vector query results"
            )
        hits: list[VectorSearchHit] = []
        for chunk_id, text, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
            strict=True,
        ):
            if text is None or distance is None:
                raise VectorStorePersistenceError(
                    f"ChromaDB returned an incomplete record for {chunk_id!r}"
                )
            hits.append(
                VectorSearchHit(
                    chunk_id=chunk_id,
                    text=text,
                    metadata=_restore_metadata(metadata, chunk_id),
                    distance=float(distance),
                )
            )
        return tuple(hits)

    def count(self) -> int:
        """Return the number of records in the active collection."""

        self._ensure_active()
        try:
            return self._collection.count()
        except Exception as exc:
            logger.exception("Unable to count records in %s", self.collection_name)
            raise VectorStorePersistenceError(
                f"Could not count records in collection {self.collection_name!r}: {exc}"
            ) from exc

    def collection_info(self) -> CollectionInfo:
        """Return collection name, count, metadata, and vector dimension."""

        self._ensure_active()
        try:
            metadata = dict(self._collection.metadata or {})
            count = self._collection.count()
        except Exception as exc:
            logger.exception("Unable to inspect collection %s", self.collection_name)
            raise VectorStorePersistenceError(
                f"Could not inspect collection {self.collection_name!r}: {exc}"
            ) from exc
        return CollectionInfo(
            name=self.collection_name,
            count=count,
            embedding_dimension=self._existing_dimension(),
            metadata=metadata,
        )

    def list_collections(self) -> tuple[str, ...]:
        """List collection names in this persistent database."""

        try:
            collections = self._client.list_collections()
            return tuple(
                item if isinstance(item, str) else item.name for item in collections
            )
        except Exception as exc:
            logger.exception("Unable to list ChromaDB collections")
            raise VectorStorePersistenceError(
                f"Could not list collections: {exc}"
            ) from exc

    def delete_record(self, chunk_id: str) -> bool:
        """Explicitly delete one record; return whether it existed."""

        self._ensure_active()
        existing = self.get_by_id(chunk_id)
        if existing is None:
            return False
        try:
            self._collection.delete(ids=[chunk_id])
            return True
        except Exception as exc:
            logger.exception("Unable to delete vector record %s", chunk_id)
            raise VectorStorePersistenceError(
                f"Could not delete record {chunk_id!r}: {exc}"
            ) from exc

    def delete_collection(self) -> None:
        """Explicitly delete this collection and prevent reuse of this instance."""

        self._ensure_active()
        try:
            self._client.delete_collection(self.collection_name)
        except Exception as exc:
            logger.exception("Unable to delete collection %s", self.collection_name)
            raise VectorStorePersistenceError(
                f"Could not delete collection {self.collection_name!r}: {exc}"
            ) from exc
        self._deleted = True
