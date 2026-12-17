"""Structured benchmark reports and safe JSON/CSV exports."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Reproducible aggregate and per-question benchmark outcome."""

    dataset_id: str
    evaluated_samples: int
    top_k_values: tuple[int, ...]
    retrieval_metrics: dict[str, dict[str, float | None]]
    answer_metrics: dict[str, float | None]
    citation_metrics: dict[str, float | None]
    latency_metrics: dict[str, float | None]
    model_configuration: dict[str, Any]
    retrieval_configuration: dict[str, Any]
    per_question: tuple[dict[str, Any], ...]
    evaluation_timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.evaluation_timestamp:
            object.__setattr__(
                self,
                "evaluation_timestamp",
                datetime.now(UTC).isoformat(),
            )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report mapping."""

        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        """Save JSON without overwriting a prior report."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(self.to_dict(), output, ensure_ascii=False, indent=2)
            output.write("\n")
        return target

    def save_csv(self, path: str | Path) -> Path:
        """Save one row per question and K value without overwriting."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8", newline="") as output:
            columns = [
                "question_id",
                "top_k",
                "precision_at_k",
                "recall_at_k",
                "reciprocal_rank",
                "hit_rate_at_k",
                "answer_present",
                "reference_complete",
                "reference_keyword_coverage",
                "expected_answer_coverage",
                "answer_relevance",
                "citation_present",
                "citation_validity",
                "metadata_consistency",
                "known_source_coverage",
                "query_embedding_seconds",
                "retrieval_seconds",
                "answer_generation_seconds",
                "total_workflow_seconds",
                "retrieved_chunk_count",
                "retrieval_attempt_count",
            ]
            writer = csv.DictWriter(output, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for sample in self.per_question:
                for k, values in sample.get("retrieval_by_k", {}).items():
                    row = {"question_id": sample["question_id"], "top_k": k, **values}
                    row.update(sample.get("answer_metrics", {}))
                    row.update(sample.get("citation_metrics", {}))
                    row.update(sample.get("performance", {}))
                    writer.writerow(row)
        return target
