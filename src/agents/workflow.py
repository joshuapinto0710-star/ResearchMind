"""Bounded LangGraph workflow for retrieval-grounded research answers."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Sequence
from typing import Literal, NotRequired, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph

from src.generation import (
    GenerationResponse,
    GenerationSettings,
    LLMAuthenticationError,
    LLMError,
    LLMTimeoutError,
    RAGGenerator,
    SourceReference,
)
from src.retrieval import RetrievalResult, SemanticRetriever

logger = logging.getLogger(__name__)

DEFAULT_AGENT_TOP_K = 5
DEFAULT_MIN_SIMILARITY = 0.25
DEFAULT_MAX_RETRIES = 1
MAX_ALLOWED_RETRIES = 3

CompletionStatus = Literal[
    "running",
    "completed",
    "insufficient_context",
    "invalid_query",
    "failed",
]


class WorkflowErrorInfo(TypedDict):
    """Safe, structured workflow error without internal exception details."""

    code: str
    message: str
    exception_class: NotRequired[str]
    traceback_location: NotRequired[str]


class RetrievalEvaluation(TypedDict):
    """Heuristic retrieval sufficiency assessment from cosine scores."""

    sufficient: bool
    reason: str
    result_count: int
    qualifying_result_count: int
    best_similarity_score: float | None


class WorkflowState(TypedDict, total=False):
    """Typed shared state; graph nodes return only the fields they update."""

    original_query: str | None
    analyzed_query: str
    retrieval_query: str
    retrieved_documents: tuple[RetrievalResult, ...]
    retrieval_scores: tuple[float, ...]
    retrieval_attempt_count: int
    retrieval_evaluation: RetrievalEvaluation | None
    retrieval_sufficient: bool | None
    generated_response: GenerationResponse | None
    source_citations: tuple[SourceReference, ...]
    error: WorkflowErrorInfo | None
    completion_status: CompletionStatus
    completed: bool


class _Retriever(Protocol):
    def query(
        self,
        query: str,
        *,
        top_k: int,
        score_threshold: float | None,
    ) -> tuple[RetrievalResult, ...]: ...


class _RAGGenerator(Protocol):
    def answer_with_retrieval(
        self,
        question: str,
        retrieved: Sequence[RetrievalResult],
        *,
        top_k: int,
        score_threshold: float | None,
    ) -> GenerationResponse: ...


class AgentWorkflowResponse(TypedDict):
    """Final response with the answer, workflow state, and retrieval attempts."""

    original_query: str | None
    analyzed_query: str | None
    generated_response: GenerationResponse | None
    retrieved_documents: tuple[RetrievalResult, ...]
    retrieval_scores: tuple[float, ...]
    retrieval_attempt_count: int
    retrieval_evaluation: RetrievalEvaluation | None
    source_citations: tuple[SourceReference, ...]
    error: WorkflowErrorInfo | None
    completion_status: CompletionStatus
    completed: bool


def _exception_diagnostics(exc: Exception) -> tuple[str, str | None]:
    """Return only a safe exception class and application traceback location."""

    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        chain.append(current)
        seen.add(id(current))
        current = current.__cause__ or current.__context__

    root = chain[-1]
    exception_class = type(root).__name__
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", exception_class):
        exception_class = "Exception"

    def is_project_frame(filename: str) -> bool:
        components = filename.replace("\\", "/").lower().split("/")
        return any(component in {"api", "app", "src"} for component in components)

    # Use only the root cause traceback; later exceptions in the chain may add
    # wrapper frames that point only to the workflow's catch boundary.
    frames: list[tuple[str, int, str]] = []
    for chained_exception in reversed(chain):
        traceback = chained_exception.__traceback__
        while traceback is not None:
            code = traceback.tb_frame.f_code
            frames.append((code.co_filename, traceback.tb_lineno, code.co_name))
            traceback = traceback.tb_next
        if frames:
            break

    frame = next((item for item in reversed(frames) if is_project_frame(item[0])), None)
    if frame is None and frames:
        frame = frames[-1]
    if frame is None:
        return exception_class, None

    filename, line_number, function = frame
    safe_filename = filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1]
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", safe_filename):
        safe_filename = "unknown.py"
    if not re.fullmatch(r"[A-Za-z0-9_<>.-]{1,128}", function):
        function = "unknown"
    return exception_class, f"{safe_filename}:{line_number}:{function}"


def _workflow_error(
    code: str,
    message: str,
    exc: Exception | None = None,
) -> WorkflowErrorInfo:
    """Build a client-safe workflow error with optional safe diagnostics."""

    error: WorkflowErrorInfo = {"code": code, "message": message}
    if exc is not None:
        exception_class, traceback_location = _exception_diagnostics(exc)
        error["exception_class"] = exception_class
        if traceback_location is not None:
            error["traceback_location"] = traceback_location
    return error


def evaluate_retrieval(
    results: Sequence[RetrievalResult],
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> RetrievalEvaluation:
    """Assess retrieval strength by score threshold, not factual relevance."""

    if isinstance(min_similarity, bool) or not isinstance(min_similarity, (int, float)):
        raise TypeError("min_similarity must be a number")
    if not math.isfinite(min_similarity) or not -1.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be finite and between -1 and 1")
    if not results:
        return {
            "sufficient": False,
            "reason": "no_results",
            "result_count": 0,
            "qualifying_result_count": 0,
            "best_similarity_score": None,
        }

    scores = [result.similarity_score for result in results]
    valid_scores = [score for score in scores if math.isfinite(score)]
    qualifying = [score for score in valid_scores if score >= min_similarity]
    best_score = max(valid_scores) if valid_scores else None
    if qualifying:
        return {
            "sufficient": True,
            "reason": "score_threshold_met",
            "result_count": len(results),
            "qualifying_result_count": len(qualifying),
            "best_similarity_score": best_score,
        }
    return {
        "sufficient": False,
        "reason": "weak_scores",
        "result_count": len(results),
        "qualifying_result_count": 0,
        "best_similarity_score": best_score,
    }


class ResearchWorkflow:
    """Controlled graph: analyze, retrieve, evaluate, optionally retry, answer."""

    def __init__(
        self,
        *,
        retriever: _Retriever | None = None,
        rag_generator: _RAGGenerator | None = None,
        settings: GenerationSettings | None = None,
        top_k: int | None = None,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self.settings = GenerationSettings() if settings is None else settings
        self.top_k = self.settings.top_k if top_k is None else top_k
        self.min_similarity = min_similarity
        self.max_retries = max_retries
        self._validate_configuration()

        self.retriever = SemanticRetriever() if retriever is None else retriever
        self.rag_generator = (
            RAGGenerator(settings=self.settings, retriever=self.retriever)
            if rag_generator is None
            else rag_generator
        )
        self.graph = self._build_graph()

    def close(self) -> None:
        """Release resources held by the RAG generator, if supported."""

        close = getattr(self.rag_generator, "close", None)
        if callable(close):
            close()

    def _validate_configuration(self) -> None:
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int):
            raise TypeError("top_k must be an integer")
        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int):
            raise TypeError("max_retries must be an integer")
        if not 0 <= self.max_retries <= MAX_ALLOWED_RETRIES:
            raise ValueError(f"max_retries must be between 0 and {MAX_ALLOWED_RETRIES}")
        if isinstance(self.min_similarity, bool) or not isinstance(
            self.min_similarity, (int, float)
        ):
            raise TypeError("min_similarity must be a number")
        if (
            not math.isfinite(self.min_similarity)
            or not -1.0 <= self.min_similarity <= 1.0
        ):
            raise ValueError("min_similarity must be finite and between -1 and 1")

    def _build_graph(self):
        builder = StateGraph(WorkflowState)
        builder.add_node("query_analysis", self._query_analysis_node)
        builder.add_node("semantic_retrieval", self._retrieval_node)
        builder.add_node("retrieval_evaluation", self._evaluation_node)
        builder.add_node("prepare_retry", self._prepare_retry_node)
        builder.add_node("answer_generation", self._answer_generation_node)
        builder.add_node("citation_validation", self._citation_validation_node)
        builder.add_node("insufficient_context", self._insufficient_context_node)
        builder.add_node("error_handler", self._error_handler_node)

        builder.add_edge(START, "query_analysis")
        builder.add_conditional_edges(
            "query_analysis",
            self._route_after_analysis,
            {"retrieve": "semantic_retrieval", "error": "error_handler"},
        )
        builder.add_conditional_edges(
            "semantic_retrieval",
            self._route_after_retrieval,
            {"evaluate": "retrieval_evaluation", "error": "error_handler"},
        )
        builder.add_conditional_edges(
            "retrieval_evaluation",
            self._route_after_evaluation,
            {
                "answer": "answer_generation",
                "retry": "prepare_retry",
                "insufficient": "insufficient_context",
                "error": "error_handler",
            },
        )
        builder.add_edge("prepare_retry", "semantic_retrieval")
        builder.add_conditional_edges(
            "answer_generation",
            self._route_after_generation,
            {"validate": "citation_validation", "error": "error_handler"},
        )
        builder.add_edge("citation_validation", END)
        builder.add_edge("insufficient_context", END)
        builder.add_edge("error_handler", END)
        return builder.compile()

    @staticmethod
    def _query_analysis_node(state: WorkflowState) -> dict[str, object]:
        if "original_query" not in state:
            return {
                "error": {
                    "code": "invalid_workflow_state",
                    "message": "Workflow state is missing the original query.",
                },
                "completion_status": "failed",
            }
        query = state.get("original_query")
        if not isinstance(query, str):
            return {
                "error": {
                    "code": "invalid_query",
                    "message": "Query must be a string.",
                },
                "completion_status": "invalid_query",
            }
        normalized = " ".join(query.split())
        if not normalized:
            return {
                "error": {
                    "code": "invalid_query",
                    "message": "Query must not be empty or whitespace-only.",
                },
                "completion_status": "invalid_query",
            }
        return {
            "analyzed_query": normalized,
            "retrieval_query": normalized,
            "error": None,
            "completion_status": "running",
        }

    def _retrieval_node(self, state: WorkflowState) -> dict[str, object]:
        attempts = state.get("retrieval_attempt_count", 0)
        query = state.get("retrieval_query")
        if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 0:
            return {
                "error": {
                    "code": "invalid_workflow_state",
                    "message": "Workflow retrieval attempt state is invalid.",
                },
                "completion_status": "failed",
            }
        if not isinstance(query, str) or not query.strip():
            return {
                "error": {
                    "code": "invalid_workflow_state",
                    "message": "Workflow retrieval query is missing.",
                },
                "completion_status": "failed",
            }
        try:
            results = tuple(
                self.retriever.query(
                    query,
                    top_k=self.top_k,
                    score_threshold=None,
                )
            )
            if any(not isinstance(result, RetrievalResult) for result in results):
                raise TypeError("retriever returned an invalid result")
        except Exception as exc:  # noqa: BLE001 - node boundary returns safe state.
            logger.error("Semantic retrieval node failed (%s)", type(exc).__name__)
            return {
                "retrieved_documents": (),
                "retrieval_scores": (),
                "retrieval_attempt_count": attempts + 1,
                "error": _workflow_error(
                    "retrieval_failure", "Semantic retrieval failed.", exc
                ),
                "completion_status": "failed",
            }
        return {
            "retrieved_documents": results,
            "retrieval_scores": tuple(result.similarity_score for result in results),
            "retrieval_attempt_count": attempts + 1,
            "error": None,
            "completion_status": "running",
        }

    def _evaluation_node(self, state: WorkflowState) -> dict[str, object]:
        results = state.get("retrieved_documents", ())
        try:
            evaluation = evaluate_retrieval(
                results,
                min_similarity=self.min_similarity,
            )
        except Exception as exc:  # noqa: BLE001 - node boundary returns safe state.
            logger.error("Retrieval evaluation failed (%s)", type(exc).__name__)
            return {
                "error": _workflow_error(
                    "retrieval_evaluation_failure",
                    "Retrieved context could not be evaluated.",
                    exc,
                ),
                "completion_status": "failed",
            }
        return {
            "retrieval_evaluation": evaluation,
            "retrieval_sufficient": evaluation["sufficient"],
        }

    @staticmethod
    def _prepare_retry_node(state: WorkflowState) -> dict[str, object]:
        analyzed_query = state.get("analyzed_query")
        if not isinstance(analyzed_query, str) or not analyzed_query:
            return {
                "error": {
                    "code": "invalid_workflow_state",
                    "message": "Cannot retry without an analyzed query.",
                },
                "completion_status": "failed",
            }
        return {
            "retrieval_query": f"{analyzed_query} supporting evidence",
            "retrieved_documents": (),
            "retrieval_scores": (),
            "retrieval_evaluation": None,
            "retrieval_sufficient": None,
        }

    def _answer_generation_node(self, state: WorkflowState) -> dict[str, object]:
        query = state.get("original_query")
        if not isinstance(query, str):
            return {
                "error": {
                    "code": "invalid_workflow_state",
                    "message": "Cannot generate an answer without the original query.",
                },
                "completion_status": "failed",
            }
        try:
            response = self.rag_generator.answer_with_retrieval(
                query,
                state.get("retrieved_documents", ()),
                top_k=self.top_k,
                score_threshold=None,
            )
        except LLMTimeoutError as exc:
            logger.error("Answer generation timed out (%s)", type(exc).__name__)
            return {
                "error": _workflow_error(
                    "llm_timeout", "Answer generation timed out.", exc
                ),
                "completion_status": "failed",
            }
        except LLMAuthenticationError as exc:
            logger.error(
                "Answer generation authentication failed (%s)", type(exc).__name__
            )
            return {
                "error": _workflow_error(
                    "llm_authentication_failure",
                    "Answer generation could not authenticate.",
                    exc,
                ),
                "completion_status": "failed",
            }
        except LLMError as exc:
            logger.error("Answer generation failed (%s)", type(exc).__name__)
            return {
                "error": _workflow_error(
                    "llm_failure", "Answer generation failed.", exc
                ),
                "completion_status": "failed",
            }
        except Exception as exc:  # noqa: BLE001 - node boundary returns safe state.
            logger.error(
                "Unexpected answer generation failure (%s)", type(exc).__name__
            )
            return {
                "error": _workflow_error(
                    "generation_failure", "Answer generation failed.", exc
                ),
                "completion_status": "failed",
            }
        return {
            "generated_response": response,
            "error": None,
            "completion_status": "running",
        }

    @staticmethod
    def _citation_error(message: str) -> dict[str, object]:
        return {
            "error": {
                "code": "citation_validation_failure",
                "message": message,
            },
            "completion_status": "failed",
            "completed": True,
        }

    def _citation_validation_node(self, state: WorkflowState) -> dict[str, object]:
        response = state.get("generated_response")
        if response is None:
            return self._citation_error("Generated response is missing.")
        retrieved = state.get("retrieved_documents", ())
        omitted = set(response.retrieval.omitted_chunk_ids)
        provided = {
            result.chunk_id: result
            for result in retrieved
            if result.chunk_id not in omitted
        }
        if not response.insufficient_context and not response.sources:
            return self._citation_error(
                "Supported answer does not include a source citation."
            )
        for citation in response.sources:
            result = provided.get(citation.chunk_id)
            if result is None:
                return self._citation_error(
                    "Answer cited a chunk that was not supplied for generation."
                )
            if (
                citation.filename != result.source_filename
                or citation.source_path != result.source_path
                or citation.page_number != result.page_number
                or (
                    citation.similarity_score is not None
                    and not math.isclose(
                        citation.similarity_score,
                        result.similarity_score,
                        rel_tol=0.0,
                        abs_tol=1e-9,
                    )
                )
            ):
                return self._citation_error(
                    "Answer citation metadata does not match the retrieved source."
                )
        return {
            "source_citations": response.sources,
            "completion_status": (
                "insufficient_context" if response.insufficient_context else "completed"
            ),
            "completed": True,
            "error": None,
        }

    def _insufficient_context_node(self, state: WorkflowState) -> dict[str, object]:
        query = state.get("original_query")
        if not isinstance(query, str):
            return {
                "error": {
                    "code": "invalid_workflow_state",
                    "message": "Cannot form an insufficient-context response.",
                },
                "completion_status": "failed",
                "completed": True,
            }
        try:
            response = self.rag_generator.answer_with_retrieval(
                query,
                (),
                top_k=self.top_k,
                score_threshold=None,
            )
        except Exception as exc:  # noqa: BLE001 - node boundary returns safe state.
            logger.error(
                "Insufficient-context response failed (%s)", type(exc).__name__
            )
            return {
                "error": _workflow_error(
                    "generation_failure",
                    "Could not form an insufficient-context response.",
                    exc,
                ),
                "completion_status": "failed",
                "completed": True,
            }
        return {
            "generated_response": response,
            "source_citations": (),
            "completion_status": "insufficient_context",
            "completed": True,
            "error": None,
        }

    @staticmethod
    def _error_handler_node(state: WorkflowState) -> dict[str, object]:
        status = state.get("completion_status", "failed")
        if status == "running":
            status = "failed"
        return {"completion_status": status, "completed": True}

    @staticmethod
    def _route_after_analysis(state: WorkflowState) -> str:
        return "error" if state.get("error") else "retrieve"

    @staticmethod
    def _route_after_retrieval(state: WorkflowState) -> str:
        return "error" if state.get("error") else "evaluate"

    def _route_after_evaluation(self, state: WorkflowState) -> str:
        if state.get("error"):
            return "error"
        evaluation = state.get("retrieval_evaluation")
        attempts = state.get("retrieval_attempt_count", 0)
        if (
            evaluation is None
            or isinstance(attempts, bool)
            or not isinstance(attempts, int)
        ):
            return "error"
        if evaluation["sufficient"]:
            return "answer"
        if attempts <= self.max_retries:
            return "retry"
        return "insufficient"

    @staticmethod
    def _route_after_generation(state: WorkflowState) -> str:
        if state.get("error") or state.get("generated_response") is None:
            return "error"
        return "validate"

    def run(self, query: str) -> AgentWorkflowResponse:
        """Run the bounded workflow and return structured state, errors, and answer."""

        initial_state: WorkflowState = {
            "original_query": query if isinstance(query, str) else None,
            "retrieval_attempt_count": 0,
            "retrieved_documents": (),
            "retrieval_scores": (),
            "retrieval_evaluation": None,
            "retrieval_sufficient": None,
            "generated_response": None,
            "source_citations": (),
            "error": None,
            "completion_status": "running",
            "completed": False,
        }
        try:
            state = self.graph.invoke(initial_state)
        except Exception as exc:  # noqa: BLE001 - graph boundary returns safe state.
            logger.error("Agent workflow failed unexpectedly (%s)", type(exc).__name__)
            state = {
                **initial_state,
                "error": _workflow_error(
                    "workflow_failure",
                    "The research workflow could not be completed.",
                    exc,
                ),
                "completion_status": "failed",
                "completed": True,
            }
        return {
            "original_query": state.get("original_query"),
            "analyzed_query": state.get("analyzed_query"),
            "generated_response": state.get("generated_response"),
            "retrieved_documents": state.get("retrieved_documents", ()),
            "retrieval_scores": state.get("retrieval_scores", ()),
            "retrieval_attempt_count": state.get("retrieval_attempt_count", 0),
            "retrieval_evaluation": state.get("retrieval_evaluation"),
            "source_citations": state.get("source_citations", ()),
            "error": state.get("error"),
            "completion_status": state.get("completion_status", "failed"),
            "completed": state.get("completed", False),
        }
