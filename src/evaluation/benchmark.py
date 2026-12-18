"""Retrieval-only and explicitly enabled full-workflow benchmarks."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from src.evaluation.dataset import EvaluationDataset
from src.evaluation.metrics import (
    evaluate_answer,
    evaluate_citations,
    evaluate_retrieval,
    metrics_dict,
)
from src.evaluation.performance import PerformanceMetrics, measure_call
from src.evaluation.report import EvaluationReport

logger = logging.getLogger(__name__)
DEFAULT_REPORT_DIRECTORY = "artifacts/evaluations"


class _Retriever(Protocol):
    def query(
        self, query: str, *, top_k: int, score_threshold: float | None = None
    ) -> Sequence[Any]: ...


def _mean(values: Sequence[float | None]) -> float | None:
    available = [value for value in values if value is not None]
    return sum(available) / len(available) if available else None


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def _safe_configuration(configuration: Mapping[str, Any]) -> dict[str, Any]:
    """Omit secret-like settings before writing report metadata."""

    secret_pattern = re.compile(
        r"(api.?key|secret|password|token|credential)", re.IGNORECASE
    )

    def sanitize(key: str, value: Any) -> Any:
        if secret_pattern.search(key):
            return "[redacted]"
        if isinstance(value, Mapping):
            return {
                str(child_key): sanitize(str(child_key), child)
                for child_key, child in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [sanitize("", item) for item in value]
        if value.__class__.__name__ == "SecretStr":
            return "[redacted]"
        return value

    return {key: sanitize(key, value) for key, value in configuration.items()}


class _TimedEmbedder:
    def __init__(self, embedder: Any) -> None:
        self.embedder = embedder
        self.elapsed: float | None = None

    def embed_text(self, text: str) -> Any:
        result, self.elapsed = measure_call(lambda: self.embedder.embed_text(text))
        return result


class _TimedRetriever:
    def __init__(self, retriever: Any) -> None:
        self.retriever = retriever
        self.elapsed = 0.0
        self.embedding_elapsed: float | None = None

    def query(
        self, query: str, *, top_k: int, score_threshold: float | None = None
    ) -> Any:
        embedder = getattr(self.retriever, "embedder", None)
        timed_embedder = _TimedEmbedder(embedder) if embedder is not None else None
        if timed_embedder is not None:
            self.retriever.embedder = timed_embedder
        try:
            result, elapsed = measure_call(
                lambda: self.retriever.query(
                    query,
                    top_k=top_k,
                    score_threshold=score_threshold,
                )
            )
            self.elapsed += elapsed
            if timed_embedder is not None and timed_embedder.elapsed is not None:
                self.embedding_elapsed = (
                    self.embedding_elapsed or 0.0
                ) + timed_embedder.elapsed
            return result
        finally:
            if timed_embedder is not None:
                self.retriever.embedder = embedder


class _TimedGenerator:
    def __init__(self, generator: Any) -> None:
        self.generator = generator
        self.elapsed: float | None = None

    def answer_with_retrieval(self, *args: Any, **kwargs: Any) -> Any:
        result, self.elapsed = measure_call(
            lambda: self.generator.answer_with_retrieval(*args, **kwargs)
        )
        return result


class BenchmarkRunner:
    """Run a reproducible dataset against existing retrieval/workflow objects.

    By default only retrieval is invoked. ``full_pipeline=True`` must be set
    explicitly and requires a workflow with a ``run`` method.
    """

    def __init__(
        self,
        dataset: EvaluationDataset,
        retriever: _Retriever,
        *,
        workflow: Any | None = None,
        score_threshold: float | None = None,
        model_configuration: Mapping[str, Any] | None = None,
        retrieval_configuration: Mapping[str, Any] | None = None,
    ) -> None:
        self.dataset = dataset
        self.retriever = retriever
        self.workflow = workflow
        self.score_threshold = score_threshold
        inferred_models: dict[str, Any] = {}
        embedder = getattr(retriever, "embedder", None)
        embedding_model = getattr(embedder, "model_name", None)
        if isinstance(embedding_model, str) and embedding_model:
            inferred_models["embedding_model"] = embedding_model
        settings = getattr(workflow, "settings", None)
        answer_model = getattr(settings, "active_model", None)
        answer_provider = getattr(settings, "provider", None)
        if isinstance(answer_model, str) and answer_model:
            inferred_models["answer_model"] = answer_model
        if isinstance(answer_provider, str) and answer_provider:
            inferred_models["answer_provider"] = answer_provider
        self.model_configuration = {
            **inferred_models,
            **dict(model_configuration or {}),
        }
        vector_store = getattr(retriever, "vector_store", None)
        inferred_retrieval: dict[str, Any] = {}
        collection_name = getattr(vector_store, "collection_name", None)
        if isinstance(collection_name, str) and collection_name:
            inferred_retrieval["collection_name"] = collection_name
        self.retrieval_configuration = {
            **inferred_retrieval,
            **dict(retrieval_configuration or {}),
        }

    def run(
        self,
        *,
        top_k_values: Sequence[int] = (1, 3, 5),
        full_pipeline: bool = False,
        output_directory: str | Path | None = DEFAULT_REPORT_DIRECTORY,
    ) -> EvaluationReport:
        """Evaluate configured K values and optionally invoke the answer workflow."""

        ks = tuple(top_k_values)
        if not ks or any(
            isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in ks
        ):
            raise ValueError("top_k_values must contain positive integers")
        if len(set(ks)) != len(ks):
            raise ValueError("top_k_values must be unique")
        if full_pipeline and self.workflow is None:
            raise ValueError("full_pipeline=True requires a workflow")

        rows: list[dict[str, Any]] = []
        timings_by_k: dict[int, list[float]] = {k: [] for k in ks}
        answers: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        all_performance: list[PerformanceMetrics] = []

        for sample in self.dataset.samples:
            retrieval_by_k: dict[str, dict[str, Any]] = {}
            last_results: Sequence[Any] = ()
            query_embedding_seconds: float | None = None
            for k in ks:
                timed_retriever = _TimedRetriever(self.retriever)
                results, elapsed = measure_call(
                    lambda sample=sample, k=k, timed_retriever=timed_retriever: (
                        timed_retriever.query(
                            sample.question,
                            top_k=k,
                            score_threshold=self.score_threshold,
                        )
                    )
                )
                timings_by_k[k].append(elapsed)
                query_embedding_seconds = timed_retriever.embedding_elapsed
                last_results = results
                metric = evaluate_retrieval(sample, results, k=k)
                retrieval_by_k[str(k)] = metrics_dict(metric)

            answer_text: str | None = None
            source_citations: Sequence[Any] = ()
            attempt_count = 0
            workflow_seconds = 0.0
            if full_pipeline:
                original_retriever = getattr(self.workflow, "retriever", None)
                original_generator = getattr(self.workflow, "rag_generator", None)
                timed_workflow_retriever = (
                    _TimedRetriever(original_retriever)
                    if original_retriever is not None
                    else None
                )
                timed_generator = (
                    _TimedGenerator(original_generator)
                    if original_generator is not None
                    else None
                )
                try:
                    if timed_workflow_retriever is not None:
                        self.workflow.retriever = timed_workflow_retriever
                    if timed_generator is not None:
                        self.workflow.rag_generator = timed_generator
                    workflow_result, workflow_seconds = measure_call(
                        lambda sample=sample: self.workflow.run(sample.question)
                    )
                finally:
                    if timed_workflow_retriever is not None:
                        self.workflow.retriever = original_retriever
                    if timed_generator is not None:
                        self.workflow.rag_generator = original_generator
                generated = workflow_result.get("generated_response")
                answer_text = getattr(generated, "answer", None)
                last_results = workflow_result.get("retrieved_documents", last_results)
                source_citations = workflow_result.get("source_citations", ())
                attempt_count = int(workflow_result.get("retrieval_attempt_count", 0))

            answer_metrics = (
                metrics_dict(evaluate_answer(sample, answer_text))
                if full_pipeline
                else {
                    "answer_present": None,
                    "reference_complete": None,
                    "reference_keyword_coverage": None,
                    "expected_answer_coverage": None,
                    "answer_relevance": None,
                }
            )
            citation_metrics = (
                metrics_dict(evaluate_citations(sample, source_citations, last_results))
                if full_pipeline
                else {
                    "citation_present": None,
                    "citation_validity": None,
                    "metadata_consistency": None,
                    "known_source_coverage": None,
                }
            )
            answers.append(answer_metrics)
            citations.append(citation_metrics)
            performance = PerformanceMetrics(
                query_embedding_seconds=(
                    timed_workflow_retriever.embedding_elapsed
                    if full_pipeline and timed_workflow_retriever is not None
                    else query_embedding_seconds
                ),
                retrieval_seconds=(
                    timed_workflow_retriever.elapsed
                    if full_pipeline and timed_workflow_retriever is not None
                    else timings_by_k[ks[-1]][-1]
                ),
                answer_generation_seconds=(
                    timed_generator.elapsed
                    if full_pipeline and timed_generator is not None
                    else None
                ),
                total_workflow_seconds=workflow_seconds,
                retrieved_chunk_count=len(last_results),
                retrieval_attempt_count=attempt_count if full_pipeline else 0,
            )
            all_performance.append(performance)
            rows.append(
                {
                    "question_id": sample.question_id,
                    "retrieval_by_k": retrieval_by_k,
                    "answer_metrics": answer_metrics,
                    "citation_metrics": citation_metrics,
                    "performance": metrics_dict(performance),
                }
            )

        aggregate_retrieval = {
            str(k): {
                "precision_at_k": _mean(
                    [row["retrieval_by_k"][str(k)]["precision_at_k"] for row in rows]
                ),
                "recall_at_k": _mean(
                    [row["retrieval_by_k"][str(k)]["recall_at_k"] for row in rows]
                ),
                "mrr": _mean(
                    [row["retrieval_by_k"][str(k)]["reciprocal_rank"] for row in rows]
                ),
                "hit_rate_at_k": _mean(
                    [row["retrieval_by_k"][str(k)]["hit_rate_at_k"] for row in rows]
                ),
            }
            for k in ks
        }
        answer_aggregate = {
            key: (
                _mean([float(item[key]) for item in answers if item[key] is not None])
                if full_pipeline
                else None
            )
            for key in (
                "answer_present",
                "reference_complete",
                "reference_keyword_coverage",
                "expected_answer_coverage",
                "answer_relevance",
            )
        }
        for key in ("answer_present", "reference_complete"):
            answer_aggregate[key] = (
                _mean([float(item[key]) for item in answers if item[key] is not None])
                if full_pipeline
                else None
            )
        citation_aggregate = {
            key: (
                _mean([float(item[key]) for item in citations if item[key] is not None])
                if full_pipeline
                else None
            )
            for key in (
                "citation_present",
                "citation_validity",
                "metadata_consistency",
                "known_source_coverage",
            )
        }
        latency_values = [
            item.total_workflow_seconds
            for item in all_performance
            if item.total_workflow_seconds
        ]
        latency_aggregate = {
            "retrieval_mean_seconds": _mean(
                [value for values in timings_by_k.values() for value in values]
            ),
            "query_embedding_mean_seconds": _mean(
                [item.query_embedding_seconds for item in all_performance]
            ),
            "answer_generation_mean_seconds": _mean(
                [item.answer_generation_seconds for item in all_performance]
            ),
            "mean_retrieved_chunk_count": _mean(
                [float(item.retrieved_chunk_count) for item in all_performance]
            ),
            "mean_retrieval_attempt_count": _mean(
                [float(item.retrieval_attempt_count) for item in all_performance]
            ),
            "workflow_mean_seconds": _mean(latency_values),
            "workflow_p50_seconds": _percentile(latency_values, 0.50),
            "workflow_p95_seconds": _percentile(latency_values, 0.95),
        }
        logger.info(
            "Completed benchmark %s across %d questions",
            self.dataset.dataset_id,
            len(rows),
        )
        report = EvaluationReport(
            dataset_id=self.dataset.dataset_id,
            evaluated_samples=len(rows),
            top_k_values=ks,
            retrieval_metrics=aggregate_retrieval,
            answer_metrics=answer_aggregate,
            citation_metrics=citation_aggregate,
            latency_metrics=latency_aggregate,
            model_configuration=_safe_configuration(self.model_configuration),
            retrieval_configuration=_safe_configuration(
                {
                    **self.retrieval_configuration,
                    "score_threshold": self.score_threshold,
                    "top_k_values": list(ks),
                    "full_pipeline": full_pipeline,
                }
            ),
            per_question=tuple(rows),
        )
        if output_directory is not None:
            from datetime import UTC, datetime

            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
            dataset_slug = (
                re.sub(r"[^A-Za-z0-9._-]+", "_", self.dataset.dataset_id).strip("._")
                or "dataset"
            )
            stem = f"{dataset_slug}_{stamp}"
            report.save_json(Path(output_directory) / f"{stem}.json")
            report.save_csv(Path(output_directory) / f"{stem}.csv")
        return report
