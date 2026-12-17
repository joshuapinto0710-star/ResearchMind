"""CPU-based sentence embeddings for ResearchMind document chunks."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from threading import Lock
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from src.chunking import DocumentChunk

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 32


class EmbeddingError(RuntimeError):
    """Base exception for embedding generation failures."""


class ModelLoadingError(EmbeddingError):
    """Raised when the configured sentence-transformer cannot be loaded."""


class EmbeddingInferenceError(EmbeddingError):
    """Raised when the model fails to produce valid embeddings."""


class InputTooLongError(EmbeddingError):
    """Raised before inference when text would be truncated by the model."""


class TokenLimitUnavailableError(EmbeddingError):
    """Raised when the model limit or tokenizer cannot be inspected safely."""


class _SentenceEncoder(Protocol):
    max_seq_length: int | None

    @property
    def tokenizer(self) -> object: ...

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
    ) -> object: ...

    def get_embedding_dimension(self) -> int | None: ...


ModelLoader = Callable[[str], _SentenceEncoder]
EmbeddingVector = tuple[float, ...]


@dataclass(frozen=True, slots=True)
class EmbeddedChunk:
    """An embedded chunk retaining its ID, text, and source metadata."""

    chunk_id: str
    embedding: EmbeddingVector
    text: str
    metadata: dict[str, str | int | None]


def _load_sentence_transformer(model_name: str) -> _SentenceEncoder:
    """Import and construct the transformer only when inference is requested."""

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


def _validate_batch_size(batch_size: int) -> None:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero")


class SentenceTransformerEmbedder:
    """Create normalized embeddings and retain source chunk information.

    The model is loaded on the first non-empty embedding request and reused
    for subsequent requests made through this instance. It is configured for
    CPU inference; unit tests can inject a model loader to avoid model downloads.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        batch_size: int = DEFAULT_BATCH_SIZE,
        *,
        max_input_tokens: int | None = None,
        model_loader: ModelLoader | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        _validate_batch_size(batch_size)
        if max_input_tokens is not None:
            if isinstance(max_input_tokens, bool) or not isinstance(
                max_input_tokens, int
            ):
                raise TypeError("max_input_tokens must be an integer or None")
            if max_input_tokens <= 0:
                raise ValueError("max_input_tokens must be greater than zero")
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_input_tokens = max_input_tokens
        self._model_loader = (
            model_loader if model_loader is not None else _load_sentence_transformer
        )
        self._model: _SentenceEncoder | None = None
        self._model_lock = Lock()
        self._embedding_dimension: int | None = None

    @property
    def embedding_dimension(self) -> int | None:
        """Return the validated vector width, or ``None`` before first use."""

        return self._embedding_dimension

    def _get_model(self) -> _SentenceEncoder:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    try:
                        self._model = self._model_loader(self.model_name)
                    except Exception as exc:
                        logger.exception(
                            "Failed to load embedding model %s",
                            self.model_name,
                        )
                        raise ModelLoadingError(
                            f"Could not load embedding model {self.model_name!r}: {exc}"
                        ) from exc
                    logger.info("Loaded embedding model %s", self.model_name)
        return self._model

    def _normalize_vectors(
        self,
        vectors: object,
        expected_count: int,
        expected_dimension: int | None,
    ) -> tuple[EmbeddingVector, ...]:
        try:
            matrix: NDArray[np.float32] = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise EmbeddingInferenceError(
                "Embedding model returned non-numeric vectors"
            ) from exc

        if matrix.ndim == 1 and expected_count == 1:
            matrix = matrix.reshape(1, -1)
        if matrix.ndim != 2 or matrix.shape[0] != expected_count:
            raise EmbeddingInferenceError(
                "Embedding model returned an unexpected output shape"
            )
        if matrix.shape[1] == 0 or not np.isfinite(matrix).all():
            raise EmbeddingInferenceError(
                "Embedding model returned empty or non-finite vectors"
            )
        if (
            expected_dimension is not None
            and matrix.shape[1] != expected_dimension
        ):
            raise EmbeddingInferenceError(
                "Embedding model returned a vector dimension inconsistent "
                "with its declared or previously observed dimension"
            )

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise EmbeddingInferenceError(
                "Embedding model returned a zero-length vector"
            )
        normalized = matrix / norms
        self._embedding_dimension = matrix.shape[1]
        return tuple(
            tuple(float(value) for value in row)
            for row in normalized
        )

    def _validate_text_lengths(
        self,
        model: _SentenceEncoder,
        texts: Sequence[str],
    ) -> int:
        model_limit = getattr(model, "max_seq_length", None)
        if model_limit is not None and (
            isinstance(model_limit, bool)
            or not isinstance(model_limit, int)
            or model_limit <= 0
        ):
            raise TokenLimitUnavailableError(
                "Embedding model exposes an invalid max_seq_length"
            )
        if model_limit is None and self.max_input_tokens is None:
            raise TokenLimitUnavailableError(
                "Cannot verify truncation safety: model has no max_seq_length; "
                "configure max_input_tokens explicitly"
            )

        limits = [
            limit
            for limit in (model_limit, self.max_input_tokens)
            if limit is not None
        ]
        effective_limit = min(limits)
        tokenizer = getattr(model, "tokenizer", None)
        if not callable(tokenizer):
            raise TokenLimitUnavailableError(
                "Cannot verify truncation safety: model tokenizer is unavailable"
            )

        for index, text in enumerate(texts):
            try:
                encoded = tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                )
                if not isinstance(encoded, Mapping):
                    raise TypeError("tokenizer output is not a mapping")
                token_ids = encoded.get("input_ids")
                if not isinstance(token_ids, Sequence) or isinstance(
                    token_ids,
                    (str, bytes),
                ):
                    raise TypeError("tokenizer output has no input_ids sequence")
                token_count = len(token_ids)
            except Exception as exc:
                raise EmbeddingInferenceError(
                    f"Could not count input wordpieces for batch item {index}"
                ) from exc

            if token_count > effective_limit:
                raise InputTooLongError(
                    f"Input at batch index {index} has {token_count} wordpieces, "
                    f"exceeding the safe limit of {effective_limit}; model "
                    "inference would truncate it. Reduce the chunk size or "
                    "split the input before embedding."
                )

        return effective_limit

    def embed_text(self, text: str) -> EmbeddingVector:
        """Return one normalized embedding vector for non-empty text."""

        return self.embed_texts([text])[0]

    def embed_texts(
        self,
        texts: Iterable[str],
        *,
        batch_size: int | None = None,
    ) -> tuple[EmbeddingVector, ...]:
        """Embed multiple texts in a model-managed batch.

        An empty iterable returns an empty tuple without loading the model.
        Empty or whitespace-only entries are rejected so output positions
        always correspond directly to meaningful input texts.
        """

        effective_batch_size = self.batch_size if batch_size is None else batch_size
        _validate_batch_size(effective_batch_size)
        if isinstance(texts, str):
            raise TypeError("texts must be an iterable of strings, not one string")
        text_list = list(texts)
        if not text_list:
            return ()
        if any(not isinstance(text, str) for text in text_list):
            raise TypeError("every text to embed must be a string")
        if any(not text.strip() for text in text_list):
            raise ValueError("texts to embed must not be empty")

        model = self._get_model()
        self._validate_text_lengths(model, text_list)
        declared_dimension = model.get_embedding_dimension()
        if declared_dimension is not None and (
            isinstance(declared_dimension, bool)
            or not isinstance(declared_dimension, int)
            or declared_dimension <= 0
        ):
            raise EmbeddingInferenceError(
                "Embedding model exposes an invalid embedding dimension"
            )
        expected_dimension = (
            self._embedding_dimension
            if self._embedding_dimension is not None
            else declared_dimension
        )
        try:
            output = model.encode(
                text_list,
                batch_size=effective_batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=False,
            )
        except Exception as exc:
            logger.exception("Embedding inference failed for %d texts", len(text_list))
            raise EmbeddingInferenceError(
                f"Embedding model {self.model_name!r} failed during inference: {exc}"
            ) from exc

        vectors = self._normalize_vectors(
            output,
            len(text_list),
            expected_dimension,
        )
        logger.info("Generated embeddings for %d texts", len(text_list))
        return vectors

    def embed_chunks(
        self,
        chunks: Iterable[DocumentChunk],
        *,
        batch_size: int | None = None,
    ) -> tuple[EmbeddedChunk, ...]:
        """Embed chunks while preserving IDs, source metadata, and original text."""

        chunk_list = list(chunks)
        if not chunk_list:
            _validate_batch_size(self.batch_size if batch_size is None else batch_size)
            return ()

        vectors = self.embed_texts(
            (chunk.text for chunk in chunk_list),
            batch_size=batch_size,
        )
        return tuple(
            EmbeddedChunk(
                chunk_id=chunk.chunk_id,
                embedding=vector,
                text=chunk.text,
                metadata=dict(chunk.metadata),
            )
            for chunk, vector in zip(chunk_list, vectors, strict=True)
        )
