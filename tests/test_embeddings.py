"""Unit tests for normalized sentence-transformer embeddings."""

from collections.abc import Sequence
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from src.chunking import DocumentChunk
from src.embeddings import (
    DEFAULT_MODEL_NAME,
    EmbeddedChunk,
    EmbeddingInferenceError,
    InputTooLongError,
    ModelLoadingError,
    SentenceTransformerEmbedder,
)
from src.ingestion import IngestedDocument, PageText


class FakeTokenizer:
    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        truncation: bool,
    ) -> dict[str, list[int]]:
        assert truncation is False
        token_count = len(text.split())
        if add_special_tokens:
            token_count += 2
        return {"input_ids": list(range(token_count))}


class FakeSentenceModel:
    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions
        self.max_seq_length = 256
        self.tokenizer = FakeTokenizer()
        self.calls: list[tuple[list[str], int]] = []

    def get_embedding_dimension(self) -> int:
        return self.dimensions

    def encode(
        self,
        sentences: Sequence[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
    ) -> np.ndarray:
        del show_progress_bar, convert_to_numpy, normalize_embeddings
        texts = list(sentences)
        self.calls.append((texts, batch_size))
        return np.asarray(
            [np.arange(1, self.dimensions + 1) + len(text) for text in texts],
            dtype=np.float32,
        )


def _chunk(
    chunk_id: str = "chunk-1",
    text: str = "A source passage",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        metadata={
            "filename": "paper.pdf",
            "source_path": "papers/paper.pdf",
            "page_number": 4,
            "chunk_index": 2,
            "title": "Research paper",
        },
    )


def test_loads_model_lazily_and_reuses_instance() -> None:
    model = FakeSentenceModel(dimensions=2)
    loader = Mock(return_value=model)
    embedder = SentenceTransformerEmbedder(model_loader=loader)

    assert loader.call_count == 0
    assert embedder.embed_texts([]) == ()
    assert loader.call_count == 0

    embedder.embed_text("first text")
    embedder.embed_text("second text")

    loader.assert_called_once_with(DEFAULT_MODEL_NAME)
    assert len(model.calls) == 2


def test_embeds_single_text_as_normalized_float_vector() -> None:
    model = FakeSentenceModel(dimensions=2)
    embedder = SentenceTransformerEmbedder(model_loader=lambda _: model)

    embedding = embedder.embed_text("research text")

    assert len(embedding) == 2
    assert all(type(value) is float for value in embedding)
    assert np.linalg.norm(embedding) == pytest.approx(1.0)


def test_embeds_batch_with_configured_batch_size() -> None:
    model = FakeSentenceModel(dimensions=3)
    embedder = SentenceTransformerEmbedder(
        batch_size=2,
        model_loader=lambda _: model,
    )

    vectors = embedder.embed_texts(["first", "second", "third"])

    assert len(vectors) == 3
    assert model.calls == [(["first", "second", "third"], 2)]
    assert all(np.linalg.norm(vector) == pytest.approx(1.0) for vector in vectors)


def test_returns_default_model_embedding_dimension() -> None:
    model = FakeSentenceModel()
    embedder = SentenceTransformerEmbedder(model_loader=lambda _: model)

    embedding = embedder.embed_text("one sentence")

    assert len(embedding) == 384
    assert embedder.embedding_dimension == 384


def test_embedded_chunks_preserve_text_ids_and_metadata() -> None:
    chunk = _chunk()
    embedder = SentenceTransformerEmbedder(
        model_loader=lambda _: FakeSentenceModel(dimensions=2)
    )

    result = embedder.embed_chunks([chunk])

    assert len(result) == 1
    embedded = result[0]
    assert isinstance(embedded, EmbeddedChunk)
    assert embedded.chunk_id == chunk.chunk_id
    assert embedded.text == chunk.text
    assert embedded.metadata == chunk.metadata
    assert embedded.metadata is not chunk.metadata


def test_empty_chunk_and_text_batches_do_not_load_model() -> None:
    loader = Mock()
    embedder = SentenceTransformerEmbedder(model_loader=loader)

    assert embedder.embed_chunks([]) == ()
    assert embedder.embed_texts([]) == ()
    assert loader.call_count == 0


@pytest.mark.parametrize("batch_size", [0, -1])
def test_rejects_invalid_batch_size(batch_size: int) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        SentenceTransformerEmbedder(batch_size=batch_size)


def test_rejects_invalid_per_call_batch_size() -> None:
    embedder = SentenceTransformerEmbedder(model_loader=lambda _: FakeSentenceModel())

    with pytest.raises(ValueError, match="batch_size"):
        embedder.embed_texts(["text"], batch_size=0)


def test_rejects_empty_text_entries() -> None:
    embedder = SentenceTransformerEmbedder(model_loader=lambda _: FakeSentenceModel())

    with pytest.raises(ValueError, match="must not be empty"):
        embedder.embed_texts([" "])


def test_rejects_input_that_would_exceed_model_limit() -> None:
    model = FakeSentenceModel(dimensions=2)
    embedder = SentenceTransformerEmbedder(model_loader=lambda _: model)
    over_limit_text = " ".join(["term"] * 255)

    with pytest.raises(InputTooLongError, match="257 wordpieces"):
        embedder.embed_text(over_limit_text)

    assert not model.calls


def test_accepts_text_at_exact_model_limit() -> None:
    model = FakeSentenceModel(dimensions=2)
    embedder = SentenceTransformerEmbedder(model_loader=lambda _: model)
    at_limit_text = " ".join(["term"] * 254)

    embedding = embedder.embed_text(at_limit_text)

    assert len(embedding) == 2
    assert len(model.calls) == 1


def test_supports_a_stricter_configured_token_limit() -> None:
    model = FakeSentenceModel(dimensions=2)
    embedder = SentenceTransformerEmbedder(
        max_input_tokens=8,
        model_loader=lambda _: model,
    )

    with pytest.raises(InputTooLongError, match="safe limit of 8"):
        embedder.embed_text("one two three four five six seven")

    assert not model.calls


def test_chunker_default_can_produce_text_over_model_limit() -> None:
    from src.chunking import chunk_documents

    document = IngestedDocument(
        filename="paper.pdf",
        source_path="papers/paper.pdf",
        pages=(PageText(page_number=1, text="a " * 300),),
        metadata={"page_count": 1},
    )
    chunks = chunk_documents([document])
    model = FakeSentenceModel(dimensions=2)
    embedder = SentenceTransformerEmbedder(model_loader=lambda _: model)

    assert len(chunks) == 1
    assert len(chunks[0].text) < 1000
    with pytest.raises(InputTooLongError):
        embedder.embed_chunks(chunks)
    assert not model.calls


def test_rejects_vector_dimension_change_between_batches() -> None:
    model = FakeSentenceModel(dimensions=2)
    embedder = SentenceTransformerEmbedder(model_loader=lambda _: model)
    embedder.embed_text("first batch")
    model.dimensions = 3

    with pytest.raises(EmbeddingInferenceError, match="dimension inconsistent"):
        embedder.embed_text("second batch")


def test_reports_model_loading_errors() -> None:
    def fail_loading(_: str) -> Any:
        raise OSError("model files unavailable")

    embedder = SentenceTransformerEmbedder(model_loader=fail_loading)

    with pytest.raises(ModelLoadingError, match="model files unavailable"):
        embedder.embed_text("text")


def test_reports_inference_errors() -> None:
    class BrokenModel(FakeSentenceModel):
        def encode(
            self,
            sentences: Sequence[str],
            *,
            batch_size: int,
            show_progress_bar: bool,
            convert_to_numpy: bool,
            normalize_embeddings: bool,
        ) -> object:
            raise RuntimeError("inference failed")

    embedder = SentenceTransformerEmbedder(
        model_loader=lambda _: BrokenModel(dimensions=2)
    )

    with pytest.raises(EmbeddingInferenceError, match="inference failed"):
        embedder.embed_text("text")


def test_embedding_is_deterministic_for_same_model_and_input() -> None:
    model = FakeSentenceModel(dimensions=3)
    embedder = SentenceTransformerEmbedder(model_loader=lambda _: model)

    first = embedder.embed_text("repeatable text")
    second = embedder.embed_text("repeatable text")

    assert first == second
