"""Dataset-driven quality and performance evaluation for ResearchMind."""

from .benchmark import BenchmarkRunner
from .dataset import EvaluationDataset, EvaluationSample
from .metrics import (
    AnswerMetrics,
    CitationMetrics,
    RetrievalMetrics,
    evaluate_answer,
    evaluate_citations,
    evaluate_retrieval,
)
from .performance import PerformanceMetrics, measure_call
from .report import EvaluationReport

__all__ = [
    "AnswerMetrics",
    "BenchmarkRunner",
    "CitationMetrics",
    "EvaluationDataset",
    "EvaluationReport",
    "EvaluationSample",
    "PerformanceMetrics",
    "RetrievalMetrics",
    "evaluate_answer",
    "evaluate_citations",
    "evaluate_retrieval",
    "measure_call",
]
