"""Tests for the bounded LangGraph research workflow."""

from __future__ import annotations

from collections.abc import Sequence
from types import FunctionType

import pytest
from pydantic import SecretStr

from src.agents import ResearchWorkflow, evaluate_retrieval
from src.agents.workflow import _exception_diagnostics
from src.generation import (
    GenerationResponse,
    GenerationSettings,
    GroundedAnswerPayload,
    LLMAPIError,
    LLMAuthenticationError,
    LLMTimeoutError,
    ModelInformation,
    RAGGenerator,
    RetrievalMetadata,
    SourceReference,
)
from src.retrieval import RetrievalResult


def _result(
    chunk_id: str = "chunk-1",
    score: float = 0.9,
    *,
    text: str = "The study observed an improvement.",
) -> RetrievalResult:
    metadata = {
        "filename": "study.pdf",
        "source_path": "papers/study.pdf",
        "page_number": 6,
        "topic": "clinical research",
    }
    return RetrievalResult(
        chunk_id=chunk_id,
        text=text,
        source_filename="study.pdf",
        source_path="papers/study.pdf",
        page_number=6,
        metadata=metadata,
        similarity_score=score,
        distance=1.0 - score,
    )


def _response(
    query: str,
    retrieved: Sequence[RetrievalResult],
    *,
    sources: tuple[SourceReference, ...] | None = None,
) -> GenerationResponse:
    references = sources
    if references is None:
        references = tuple(
            SourceReference(
                chunk_id=item.chunk_id,
                filename=item.source_filename,
                source_path=item.source_path,
                page_number=item.page_number,
                similarity_score=item.similarity_score,
            )
            for item in retrieved[:1]
        )
    empty = not retrieved
    return GenerationResponse(
        question=query,
        answer=(
            "I do not have enough retrieved source information to answer."
            if empty
            else "The study observed an improvement."
        ),
        insufficient_context=empty,
        sources=references,
        retrieval=RetrievalMetadata(
            top_k=5,
            retrieved_count=len(retrieved),
            context_source_count=len(retrieved),
            context_character_count=sum(len(item.text) for item in retrieved),
            context_character_budget=16000,
        ),
        model=ModelInformation(name="mock-model"),
    )


class _Retriever:
    def __init__(self, batches: Sequence[Sequence[RetrievalResult]]) -> None:
        self.batches = [tuple(batch) for batch in batches]
        self.queries: list[str] = []
        self.top_ks: list[int] = []
        self.error: Exception | None = None

    def query(
        self,
        query: str,
        *,
        top_k: int,
        score_threshold: float | None,
    ) -> tuple[RetrievalResult, ...]:
        self.queries.append(query)
        self.top_ks.append(top_k)
        if self.error is not None:
            raise self.error
        index = min(len(self.queries) - 1, len(self.batches) - 1)
        return self.batches[index]


class _RAGGenerator:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[RetrievalResult, ...]]] = []
        self.error: Exception | None = None
        self.override_response: GenerationResponse | None = None

    def answer_with_retrieval(
        self,
        question: str,
        retrieved: Sequence[RetrievalResult],
        *,
        top_k: int,
        score_threshold: float | None,
    ) -> GenerationResponse:
        records = tuple(retrieved)
        self.calls.append((question, records))
        if self.error is not None:
            raise self.error
        return self.override_response or _response(question, records)


class _Phase6AnswerClient:
    def generate(
        self,
        question: str,
        context_json: str,
        allowed_chunk_ids: Sequence[str],
    ) -> GroundedAnswerPayload:
        return GroundedAnswerPayload(
            answer="The study observed an improvement.",
            insufficient_context=False,
            supporting_chunk_ids=[allowed_chunk_ids[0]],
        )


def _workflow(
    batches: Sequence[Sequence[RetrievalResult]],
    *,
    max_retries: int = 1,
    min_similarity: float = 0.25,
    rag: _RAGGenerator | None = None,
) -> tuple[ResearchWorkflow, _Retriever, _RAGGenerator]:
    retriever = _Retriever(batches)
    answer_generator = _RAGGenerator() if rag is None else rag
    workflow = ResearchWorkflow(
        retriever=retriever,
        rag_generator=answer_generator,
        settings=GenerationSettings(api_key=SecretStr("test-key")),
        min_similarity=min_similarity,
        max_retries=max_retries,
    )
    return workflow, retriever, answer_generator


def test_initializes_langgraph_workflow() -> None:
    workflow, _, _ = _workflow([[_result()]])

    assert workflow.graph is not None
    assert workflow.max_retries == 1


def test_processes_query_and_preserves_original_text_and_source_metadata() -> None:
    workflow, retriever, _ = _workflow([[_result()]])
    original_query = "  What   did the study observe?  "

    result = workflow.run(original_query)

    assert result["original_query"] == original_query
    assert result["analyzed_query"] == "What did the study observe?"
    assert retriever.queries == ["What did the study observe?"]
    assert result["retrieved_documents"][0].metadata["topic"] == "clinical research"
    assert result["retrieval_scores"] == (0.9,)
    assert result["completed"] is True
    assert result["completion_status"] == "completed"


@pytest.mark.parametrize("query", ["", " \n "])
def test_rejects_empty_query_without_retrieval(query: str) -> None:
    workflow, retriever, _ = _workflow([[_result()]])

    result = workflow.run(query)

    assert result["completion_status"] == "invalid_query"
    assert result["error"]["code"] == "invalid_query"
    assert result["retrieval_attempt_count"] == 0
    assert retriever.queries == []


def test_successful_retrieval_evaluation_and_answer_generation() -> None:
    workflow, retriever, rag = _workflow([[_result()]])

    result = workflow.run("study outcome")

    assert retriever.top_ks == [5]
    assert result["retrieval_evaluation"]["sufficient"] is True
    assert result["retrieval_evaluation"]["reason"] == "score_threshold_met"
    assert result["retrieval_attempt_count"] == 1
    assert len(rag.calls) == 1
    assert rag.calls[0][1] == (_result(),)
    assert result["generated_response"].answer == "The study observed an improvement."


def test_workflow_reuses_phase6_generator_without_second_retrieval() -> None:
    retriever = _Retriever([[_result()]])
    settings = GenerationSettings(api_key=SecretStr("test-key"), top_k=4)
    rag = RAGGenerator(
        settings=settings,
        retriever=retriever,  # type: ignore[arg-type]
        llm_client=_Phase6AnswerClient(),  # type: ignore[arg-type]
    )
    workflow = ResearchWorkflow(
        retriever=retriever,
        rag_generator=rag,
        settings=settings,
        top_k=2,
    )

    result = workflow.run("study outcome")

    assert retriever.queries == ["study outcome"]
    assert retriever.top_ks == [2]
    assert result["generated_response"].retrieval.top_k == 2
    assert result["source_citations"][0].chunk_id == "chunk-1"


def test_evaluator_detects_weak_scores_without_claiming_factuality() -> None:
    evaluation = evaluate_retrieval([_result(score=0.1)], min_similarity=0.25)

    assert evaluation["sufficient"] is False
    assert evaluation["reason"] == "weak_scores"
    assert evaluation["best_similarity_score"] == 0.1


def test_empty_retrieval_is_insufficient() -> None:
    evaluation = evaluate_retrieval([], min_similarity=0.25)

    assert evaluation["sufficient"] is False
    assert evaluation["reason"] == "no_results"
    assert evaluation["best_similarity_score"] is None


def test_insufficient_results_trigger_one_safe_query_retry() -> None:
    workflow, retriever, rag = _workflow(
        [[_result(score=0.1)], [_result("strong", score=0.8)]]
    )

    result = workflow.run("study outcome")

    assert retriever.queries == [
        "study outcome",
        "study outcome supporting evidence",
    ]
    assert result["retrieval_attempt_count"] == 2
    assert result["retrieval_evaluation"]["sufficient"] is True
    assert len(rag.calls) == 1
    assert rag.calls[0][1][0].chunk_id == "strong"


def test_retry_limit_zero_performs_only_initial_retrieval() -> None:
    workflow, retriever, rag = _workflow(
        [[_result(score=0.1)]],
        max_retries=0,
    )

    result = workflow.run("study outcome")

    assert retriever.queries == ["study outcome"]
    assert result["retrieval_attempt_count"] == 1
    assert result["completion_status"] == "insufficient_context"
    assert rag.calls == [("study outcome", ())]


def test_retry_cap_prevents_unbounded_workflow_loop() -> None:
    workflow, retriever, _ = _workflow(
        [[_result(score=0.0)]],
        max_retries=3,
    )

    result = workflow.run("unrelated question")

    assert result["retrieval_attempt_count"] == 4
    assert len(retriever.queries) == 4
    assert result["completion_status"] == "insufficient_context"


def test_configurable_threshold_changes_routing() -> None:
    workflow, retriever, _ = _workflow(
        [[_result(score=0.4)]],
        max_retries=0,
        min_similarity=0.5,
    )

    result = workflow.run("study")

    assert result["completion_status"] == "insufficient_context"
    assert retriever.queries == ["study"]


def test_source_citations_are_preserved_and_validated() -> None:
    workflow, _, _ = _workflow([[_result()]])

    result = workflow.run("study result")

    assert result["source_citations"][0].chunk_id == "chunk-1"
    assert result["source_citations"][0].filename == "study.pdf"
    assert result["source_citations"][0].page_number == 6


def test_rejects_citation_to_unknown_chunk() -> None:
    rag = _RAGGenerator()
    rag.override_response = _response(
        "study",
        [_result()],
        sources=(SourceReference(chunk_id="unknown", filename="fake.pdf"),),
    )
    workflow, _, _ = _workflow([[_result()]], rag=rag)

    result = workflow.run("study")

    assert result["completion_status"] == "failed"
    assert result["error"]["code"] == "citation_validation_failure"
    assert result["source_citations"] == ()


def test_rejects_fabricated_filename_or_page() -> None:
    rag = _RAGGenerator()
    rag.override_response = _response(
        "study",
        [_result()],
        sources=(
            SourceReference(
                chunk_id="chunk-1",
                filename="invented.pdf",
                page_number=99,
                similarity_score=0.9,
            ),
        ),
    )
    workflow, _, _ = _workflow([[_result()]], rag=rag)

    result = workflow.run("study")

    assert result["completion_status"] == "failed"
    assert result["error"]["code"] == "citation_validation_failure"


def test_retrieval_failures_return_structured_error() -> None:
    workflow, retriever, _ = _workflow([[]])
    retriever.error = RuntimeError("internal path or secret")

    result = workflow.run("study")

    assert result["completion_status"] == "failed"
    assert result["error"]["code"] == "retrieval_failure"
    assert "secret" not in result["error"]["message"]
    assert result["error"]["exception_class"] == "RuntimeError"
    assert "workflow.py:" in result["error"]["traceback_location"]
    assert "internal path or secret" not in str(result["error"])
    assert result["retrieval_attempt_count"] == 1


def test_chained_exception_diagnostic_points_to_root_cause() -> None:
    def root_cause() -> None:
        raise ValueError("private provider detail")

    def wrapper(origin) -> None:
        try:
            origin()
        except Exception as exc:
            raise RuntimeError("private wrapper detail") from exc

    origin = FunctionType(
        root_cause.__code__.replace(co_filename="src/generation/provider.py"),
        globals(),
    )
    wrapped = FunctionType(
        wrapper.__code__.replace(co_filename="src/agents/workflow.py"),
        globals(),
    )

    with pytest.raises(RuntimeError) as caught:
        wrapped(origin)

    exception_class, location = _exception_diagnostics(caught.value)

    assert exception_class == "ValueError"
    assert (
        location == f"provider.py:{root_cause.__code__.co_firstlineno + 1}:root_cause"
    )


@pytest.mark.parametrize(
    ("exception", "expected_code"),
    [
        (LLMAPIError("private detail"), "llm_failure"),
        (LLMTimeoutError("private detail"), "llm_timeout"),
        (LLMAuthenticationError("private detail"), "llm_authentication_failure"),
    ],
)
def test_llm_failures_return_structured_error(
    exception: Exception,
    expected_code: str,
) -> None:
    rag = _RAGGenerator()
    rag.error = exception
    workflow, _, _ = _workflow([[_result()]], rag=rag)

    result = workflow.run("study")

    assert result["completion_status"] == "failed"
    assert result["error"]["code"] == expected_code
    assert "private detail" not in result["error"]["message"]
    assert result["retrieved_documents"][0].chunk_id == "chunk-1"


def test_invalid_workflow_state_routes_to_structured_failure() -> None:
    workflow, _, _ = _workflow([[_result()]])

    state = workflow.graph.invoke({})

    assert state["completion_status"] == "failed"
    assert state["completed"] is True
    assert state["error"]["code"] == "invalid_workflow_state"


def test_retry_configuration_is_bounded() -> None:
    with pytest.raises(ValueError, match="max_retries"):
        _workflow([[]], max_retries=4)
