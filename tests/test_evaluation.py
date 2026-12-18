"""Synthetic, deterministic evaluation tests; no models or paid APIs are used."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from src.evaluation import (
    BenchmarkRunner,
    EvaluationDataset,
    EvaluationReport,
    EvaluationSample,
    evaluate_answer,
    evaluate_citations,
    evaluate_retrieval,
    measure_call,
)
from src.generation import GenerationSettings


def _sample(**overrides: object) -> EvaluationSample:
    fields: dict[str, object] = {
        "question_id": "q1",
        "question": "What is the result?",
        "expected_answer": "The result is 42.",
        "relevant_source_document": "study.pdf",
        "relevant_page_number": 2,
        "relevant_chunk_ids": ("c1", "c2"),
        "reference_keywords": ("result", "42"),
    }
    fields.update(overrides)
    return EvaluationSample(**fields)


def _result(
    chunk_id: str, page: int = 2, filename: str = "study.pdf"
) -> SimpleNamespace:
    return SimpleNamespace(
        chunk_id=chunk_id,
        source_filename=filename,
        source_path="data/study.pdf",
        page_number=page,
        metadata={
            "filename": filename,
            "source_path": "data/study.pdf",
            "page_number": page,
        },
        text="synthetic evidence",
    )


def test_dataset_validation_and_duplicate_ids() -> None:
    sample = _sample()
    assert sample.question == "What is the result?"
    with pytest.raises(ValidationError):
        EvaluationDataset(dataset_id="demo", samples=(sample, sample))
    with pytest.raises(ValidationError):
        EvaluationSample(question_id=" ", question="Question")


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
def test_dataset_save_and_load(tmp_path: Path, suffix: str) -> None:
    dataset = EvaluationDataset(dataset_id="synthetic", samples=(_sample(),))
    path = dataset.save(tmp_path / f"dataset{suffix}")
    assert EvaluationDataset.load(path) == dataset
    with pytest.raises(FileExistsError):
        dataset.save(path)


def test_dataset_load_json(tmp_path: Path) -> None:
    path = tmp_path / "dataset.json"
    path.write_text(
        json.dumps({"dataset_id": "tiny", "samples": [_sample().model_dump()]}),
        encoding="utf-8",
    )
    assert EvaluationDataset.load(path).samples[0].question_id == "q1"


def test_precision_recall_mrr_and_hit_rate_at_k() -> None:
    metrics = evaluate_retrieval(
        _sample(), [_result("other"), _result("c2"), _result("c1")], k=2
    )
    assert metrics.precision_at_k == 0.5
    assert metrics.recall_at_k == 0.5
    assert metrics.reciprocal_rank == 0.5
    assert metrics.hit_rate_at_k == 1.0


def test_empty_retrieval_and_missing_ground_truth() -> None:
    metrics = evaluate_retrieval(_sample(), [], k=3)
    assert metrics.precision_at_k == 0
    assert metrics.recall_at_k == 0
    assert metrics.reciprocal_rank == 0
    assert metrics.hit_rate_at_k == 0
    unlabelled = evaluate_retrieval(
        _sample(
            relevant_chunk_ids=(),
            relevant_source_document=None,
            relevant_page_number=None,
        ),
        [],
        k=1,
    )
    assert unlabelled.recall_at_k is None


def test_no_relevant_hits_and_invalid_k() -> None:
    metrics = evaluate_retrieval(_sample(), [_result("other")], k=1)
    assert metrics.precision_at_k == metrics.hit_rate_at_k == 0
    with pytest.raises(ValueError):
        evaluate_retrieval(_sample(), [], k=0)


def test_reference_keyword_coverage_and_answer_presence() -> None:
    metrics = evaluate_answer(_sample(), "The result reached 42.")
    assert metrics.answer_present
    assert metrics.reference_complete
    assert metrics.reference_keyword_coverage == 1
    assert metrics.expected_answer_coverage is not None
    assert not evaluate_answer(_sample(), " ").answer_present


def test_citation_presence_validity_and_source_metadata() -> None:
    result = _result("c1")
    citation = SimpleNamespace(
        chunk_id="c1", filename="study.pdf", source_path="data/study.pdf", page_number=2
    )
    metrics = evaluate_citations(_sample(), [citation], [result])
    assert metrics.citation_present
    assert metrics.citation_validity == 1
    assert metrics.metadata_consistency == 1
    assert metrics.known_source_coverage == 0.5


def test_invalid_and_inconsistent_citations() -> None:
    citation = SimpleNamespace(
        chunk_id="missing", filename="wrong.pdf", source_path="wrong", page_number=99
    )
    metrics = evaluate_citations(_sample(), [citation], [_result("c1")])
    assert metrics.citation_validity == 0
    assert metrics.metadata_consistency == 0
    assert not evaluate_citations(_sample(), [], []).citation_present


def test_known_source_citation_coverage_without_chunk_labels() -> None:
    sample = _sample(relevant_chunk_ids=())
    metrics = evaluate_citations(
        sample,
        [SimpleNamespace(chunk_id="c2", filename="study.pdf", page_number=2)],
        [_result("c1"), _result("c2")],
    )
    assert metrics.known_source_coverage == 1


def test_source_page_relevance_when_chunk_ids_unknown() -> None:
    sample = _sample(relevant_chunk_ids=())
    metrics = evaluate_retrieval(sample, [_result("c1", page=3), _result("c2")], k=2)
    assert metrics.precision_at_k == 0.5
    assert metrics.recall_at_k is None


def test_performance_measurement_returns_result_and_duration() -> None:
    value, elapsed = measure_call(lambda: 42)
    assert value == 42
    assert elapsed >= 0


def test_runner_measures_query_embedding_when_exposed(tmp_path: Path) -> None:
    class Embedder:
        def embed_text(self, query: str) -> list[float]:
            return [1.0]

    class Retriever:
        embedder = Embedder()

        def query(
            self, query: str, *, top_k: int, score_threshold: float | None = None
        ):
            self.embedder.embed_text(query)
            return (_result("c1"),)

    report = BenchmarkRunner(
        EvaluationDataset(dataset_id="timed", samples=(_sample(),)), Retriever()
    ).run(top_k_values=(1,), output_directory=str(tmp_path))
    assert report.per_question[0]["performance"]["query_embedding_seconds"] >= 0


def test_retrieval_only_runner_aggregates_and_never_calls_workflow(
    tmp_path: Path,
) -> None:
    dataset = EvaluationDataset(dataset_id="synth", samples=(_sample(),))
    retriever = Mock()
    retriever.query.return_value = (_result("c1"), _result("other"))
    workflow = Mock()
    report = BenchmarkRunner(dataset, retriever, workflow=workflow).run(
        top_k_values=(1, 2), output_directory=str(tmp_path)
    )
    assert report.evaluated_samples == 1
    assert report.retrieval_metrics["1"]["precision_at_k"] == 1
    assert report.retrieval_metrics["2"]["recall_at_k"] == 0.5
    assert report.answer_metrics["answer_present"] is None
    workflow.run.assert_not_called()
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert len(list(tmp_path.glob("*.csv"))) == 1


def test_full_pipeline_is_opt_in_and_collects_answer_metrics(tmp_path: Path) -> None:
    dataset = EvaluationDataset(dataset_id="full", samples=(_sample(),))
    retriever = Mock()
    retriever.query.return_value = (_result("c1"),)
    response = SimpleNamespace(answer="The result is 42.")
    workflow = Mock()
    workflow.run.return_value = {
        "generated_response": response,
        "retrieved_documents": (_result("c1"),),
        "source_citations": (
            SimpleNamespace(
                chunk_id="c1",
                filename="study.pdf",
                source_path="data/study.pdf",
                page_number=2,
            ),
        ),
        "retrieval_attempt_count": 1,
    }
    report = BenchmarkRunner(dataset, retriever, workflow=workflow).run(
        top_k_values=(2,), full_pipeline=True, output_directory=str(tmp_path)
    )
    workflow.run.assert_called_once()
    assert report.answer_metrics["answer_present"] == 1
    assert report.citation_metrics["citation_validity"] == 1
    assert report.per_question[0]["performance"]["total_workflow_seconds"] >= 0


def test_full_pipeline_measures_retrieval_and_generation(tmp_path: Path) -> None:
    class Retriever:
        embedder = SimpleNamespace(embed_text=lambda query: [1.0])

        def query(
            self, query: str, *, top_k: int, score_threshold: float | None = None
        ):
            self.embedder.embed_text(query)
            return (_result("c1"),)

    class Generator:
        def answer_with_retrieval(self, *args: object, **kwargs: object):
            return SimpleNamespace(answer="The result is 42.")

    class Workflow:
        def __init__(self):
            self.retriever = Retriever()
            self.rag_generator = Generator()

        def run(self, query: str):
            retrieved = self.retriever.query(query, top_k=1)
            generated = self.rag_generator.answer_with_retrieval(query, retrieved)
            return {
                "generated_response": generated,
                "retrieved_documents": retrieved,
                "source_citations": (),
                "retrieval_attempt_count": 1,
            }

    workflow = Workflow()
    report = BenchmarkRunner(
        EvaluationDataset(dataset_id="timed-full", samples=(_sample(),)),
        workflow.retriever,
        workflow=workflow,
    ).run(top_k_values=(1,), full_pipeline=True, output_directory=str(tmp_path))
    perf = report.per_question[0]["performance"]
    assert perf["query_embedding_seconds"] is not None
    assert perf["answer_generation_seconds"] is not None


def test_full_pipeline_requires_workflow() -> None:
    runner = BenchmarkRunner(
        EvaluationDataset(dataset_id="x", samples=(_sample(),)), Mock()
    )
    with pytest.raises(ValueError, match="requires a workflow"):
        runner.run(full_pipeline=True, output_directory=None)


def test_json_and_csv_report_export(tmp_path: Path) -> None:
    report = EvaluationReport(
        dataset_id="tiny",
        evaluated_samples=1,
        top_k_values=(1,),
        retrieval_metrics={"1": {"precision_at_k": 1.0}},
        answer_metrics={},
        citation_metrics={},
        latency_metrics={},
        model_configuration={},
        retrieval_configuration={},
        per_question=(
            {"question_id": "q1", "retrieval_by_k": {"1": {"precision_at_k": 1.0}}},
        ),
    )
    json_path = report.save_json(tmp_path / "report.json")
    csv_path = report.save_csv(tmp_path / "report.csv")
    assert json.loads(json_path.read_text(encoding="utf-8"))["dataset_id"] == "tiny"
    with csv_path.open(encoding="utf-8", newline="") as source:
        assert next(csv.DictReader(source))["precision_at_k"] == "1.0"
    with pytest.raises(FileExistsError):
        report.save_json(json_path)


def test_runner_redacts_secrets_and_runs_without_api_calls(tmp_path: Path) -> None:
    retriever = Mock()
    retriever.query.return_value = ()
    report = BenchmarkRunner(
        EvaluationDataset(dataset_id="safe", samples=(_sample(),)),
        retriever,
        model_configuration={"model": "fake", "api_key": "must-not-leak"},
    ).run(top_k_values=(1,), output_directory=str(tmp_path))
    assert report.model_configuration["api_key"] == "[redacted]"
    assert "must-not-leak" not in (
        tmp_path / next(p.name for p in tmp_path.glob("*.json"))
    ).read_text(encoding="utf-8")


def test_runner_infers_model_and_collection_configuration() -> None:
    embedder = SimpleNamespace(model_name="test-embedding")
    store = SimpleNamespace(collection_name="test-collection")
    retriever = SimpleNamespace(
        embedder=embedder, vector_store=store, query=lambda *args, **kwargs: ()
    )
    workflow = SimpleNamespace(
        settings=GenerationSettings(
            _env_file=None,
            provider="gemini",
            gemini_model="gemini-test-model",
        )
    )
    report = BenchmarkRunner(
        EvaluationDataset(dataset_id="config", samples=(_sample(),)),
        retriever,
        workflow=workflow,
    ).run(top_k_values=(1,), output_directory=None)
    assert report.model_configuration["embedding_model"] == "test-embedding"
    assert report.model_configuration["answer_provider"] == "gemini"
    assert report.model_configuration["answer_model"] == "gemini-test-model"
    assert report.retrieval_configuration["collection_name"] == "test-collection"
