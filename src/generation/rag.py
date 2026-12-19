"""Retrieval-augmented grounded question answering."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from src.generation.config import GenerationSettings
from src.generation.context import (
    BuiltContext,
    ContextBuilder,
    ContextConstructionError,
)
from src.generation.llm import (
    GroundedAnswerPayload,
    LLMError,
    MalformedLLMResponseError,
    create_answer_client,
)
from src.retrieval import RetrievalError, RetrievalResult, SemanticRetriever

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT_ANSWER = (
    "I do not have enough retrieved source information to answer this question."
)


class GenerationError(RuntimeError):
    """Base exception for RAG pipeline failures."""


class GenerationRetrievalError(GenerationError):
    """Raised when semantic retrieval fails during answer generation."""


class _Retriever(Protocol):
    def query(
        self,
        query: str,
        *,
        top_k: int,
        score_threshold: float | None,
    ) -> tuple[RetrievalResult, ...]: ...


class _AnswerClient(Protocol):
    def generate(
        self,
        question: str,
        context_json: str,
        allowed_chunk_ids: tuple[str, ...],
    ) -> GroundedAnswerPayload: ...


class SourceReference(BaseModel):
    """Citation metadata for a retrieved chunk used to answer the question."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    filename: str | None = None
    source_path: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    similarity_score: float | None = None


class RetrievalMetadata(BaseModel):
    """Retrieval and context-budget details associated with an answer."""

    model_config = ConfigDict(frozen=True)

    top_k: int = Field(gt=0)
    score_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    retrieved_count: int = Field(ge=0)
    context_source_count: int = Field(ge=0)
    context_character_count: int = Field(ge=0)
    context_character_budget: int = Field(gt=0)
    omitted_chunk_ids: tuple[str, ...] = ()
    duplicate_chunk_ids: tuple[str, ...] = ()


class ModelInformation(BaseModel):
    """Model identity used for answer generation."""

    model_config = ConfigDict(frozen=True)

    provider: str = "gemini"
    name: str


class GenerationResponse(BaseModel):
    """Structured answer with source references and retrieval metadata."""

    model_config = ConfigDict(frozen=True)

    question: str
    answer: str
    insufficient_context: bool
    sources: tuple[SourceReference, ...]
    retrieval: RetrievalMetadata
    model: ModelInformation


class RAGGenerator:
    """Retrieve source chunks and generate an answer grounded in those chunks."""

    def __init__(
        self,
        *,
        settings: GenerationSettings | None = None,
        retriever: _Retriever | None = None,
        llm_client: _AnswerClient | None = None,
        context_builder: ContextBuilder | None = None,
    ) -> None:
        self.settings = GenerationSettings() if settings is None else settings
        self.llm_client = (
            create_answer_client(self.settings) if llm_client is None else llm_client
        )
        self.retriever = SemanticRetriever() if retriever is None else retriever
        self.context_builder = (
            ContextBuilder(self.settings.context_char_budget)
            if context_builder is None
            else context_builder
        )

    def close(self) -> None:
        """Release resources held by the answer client, if supported."""

        close = getattr(self.llm_client, "close", None)
        if callable(close):
            close()

    def _retrieval_metadata(
        self,
        retrieved_count: int,
        context: BuiltContext,
        *,
        top_k: int,
        score_threshold: float | None,
    ) -> RetrievalMetadata:
        return RetrievalMetadata(
            top_k=top_k,
            score_threshold=score_threshold,
            retrieved_count=retrieved_count,
            context_source_count=len(context.sources),
            context_character_count=context.character_count,
            context_character_budget=self.context_builder.character_budget,
            omitted_chunk_ids=context.omitted_chunk_ids,
            duplicate_chunk_ids=context.duplicate_chunk_ids,
        )

    @staticmethod
    def _source_reference(result: RetrievalResult) -> SourceReference:
        return SourceReference(
            chunk_id=result.chunk_id,
            filename=result.source_filename,
            source_path=result.source_path,
            page_number=result.page_number,
            similarity_score=result.similarity_score,
        )

    def answer(self, question: str) -> GenerationResponse:
        """Answer one question using only retrieved and context-budgeted sources."""

        if not isinstance(question, str):
            raise TypeError("question must be a string")
        if not question.strip():
            raise ValueError("question must not be empty or whitespace-only")

        top_k = self.settings.top_k
        score_threshold = self.settings.score_threshold
        try:
            retrieved = self.retriever.query(
                question,
                top_k=top_k,
                score_threshold=score_threshold,
            )
        except RetrievalError as exc:
            logger.exception("Semantic retrieval failed for RAG question")
            raise GenerationRetrievalError(
                f"Could not retrieve context for question: {exc}"
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected retrieval failure for RAG question")
            raise GenerationRetrievalError(
                f"Could not retrieve context for question: {exc}"
            ) from exc

        return self.answer_with_retrieval(
            question,
            retrieved,
            top_k=top_k,
            score_threshold=score_threshold,
        )

    def answer_with_retrieval(
        self,
        question: str,
        retrieved: Iterable[RetrievalResult],
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> GenerationResponse:
        """Generate an answer from existing retrieval results without searching again."""

        if not isinstance(question, str):
            raise TypeError("question must be a string")
        if not question.strip():
            raise ValueError("question must not be empty or whitespace-only")
        retrieved_results = tuple(retrieved)
        effective_top_k = self.settings.top_k if top_k is None else top_k

        try:
            context = self.context_builder.build(retrieved_results)
        except ContextConstructionError:
            raise
        except Exception as exc:
            logger.exception("Could not construct RAG context")
            raise ContextConstructionError(
                f"Could not construct answer context: {exc}"
            ) from exc

        retrieval_metadata = self._retrieval_metadata(
            len(retrieved_results),
            context,
            top_k=effective_top_k,
            score_threshold=score_threshold,
        )
        if not context.sources:
            logger.info("No retrieved sources fit the context budget")
            return GenerationResponse(
                question=question,
                answer=INSUFFICIENT_CONTEXT_ANSWER,
                insufficient_context=True,
                sources=(),
                retrieval=retrieval_metadata,
                model=ModelInformation(
                    provider=self.settings.provider, name=self.settings.active_model
                ),
            )

        allowed_chunk_ids = tuple(source.chunk_id for source in context.sources)
        try:
            answer = self.llm_client.generate(
                question,
                context.content,
                allowed_chunk_ids,
            )
        except LLMError:
            raise
        except Exception as exc:
            logger.exception("Unexpected answer generation failure")
            raise LLMError(f"Answer generation failed ({type(exc).__name__})") from exc

        source_by_id = {source.chunk_id: source for source in context.sources}
        unprovided_ids = set(answer.supporting_chunk_ids) - source_by_id.keys()
        if unprovided_ids:
            raise MalformedLLMResponseError(
                "Answer generation returned a source ID that was not provided"
            )
        if not answer.insufficient_context and not answer.supporting_chunk_ids:
            raise MalformedLLMResponseError(
                "A supported answer must cite at least one retrieved chunk"
            )
        citations = tuple(
            self._source_reference(source_by_id[chunk_id])
            for chunk_id in dict.fromkeys(answer.supporting_chunk_ids)
        )
        return GenerationResponse(
            question=question,
            answer=answer.answer,
            insufficient_context=answer.insufficient_context,
            sources=citations,
            retrieval=retrieval_metadata,
            model=ModelInformation(
                provider=self.settings.provider, name=self.settings.active_model
            ),
        )
