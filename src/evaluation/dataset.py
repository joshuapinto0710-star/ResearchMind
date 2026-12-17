"""Validated evaluation datasets and JSON/JSONL serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator


class EvaluationSample(BaseModel):
    """One labeled research question; labels must come from human review."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    question_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str = ""
    relevant_source_document: str | None = None
    relevant_page_number: int | None = Field(default=None, ge=1)
    relevant_chunk_ids: tuple[str, ...] = ()
    reference_keywords: tuple[str, ...] = ()

    @field_validator("question_id", "question")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty or whitespace-only")
        return cleaned


class EvaluationDataset(BaseModel):
    """A named, versionable collection of ground-truth evaluation samples."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str = Field(min_length=1)
    description: str = ""
    samples: tuple[EvaluationSample, ...]

    @field_validator("dataset_id")
    @classmethod
    def strip_dataset_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("dataset_id must not be empty")
        return cleaned

    @field_validator("samples")
    @classmethod
    def unique_question_ids(
        cls, value: tuple[EvaluationSample, ...]
    ) -> tuple[EvaluationSample, ...]:
        ids = [sample.question_id for sample in value]
        if len(ids) != len(set(ids)):
            raise ValueError("question_id values must be unique within a dataset")
        return value

    @classmethod
    def load(cls, path: str | Path) -> Self:
        """Load a JSON object or JSON Lines dataset based on the file suffix."""

        dataset_path = Path(path)
        text = dataset_path.read_text(encoding="utf-8")
        if dataset_path.suffix.lower() == ".jsonl":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
            if not records:
                raise ValueError("JSONL dataset must contain a header and samples")
            header = records[0]
            if "samples" in header:
                raise ValueError(
                    "JSONL format expects a header followed by sample records"
                )
            return cls.model_validate({**header, "samples": records[1:]})
        return cls.model_validate_json(text)

    def save(self, path: str | Path) -> Path:
        """Save as JSON or JSONL without replacing an existing file."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".jsonl":
            header = {"dataset_id": self.dataset_id, "description": self.description}
            content = (
                "\n".join(
                    [
                        json.dumps(header, ensure_ascii=False),
                        *(sample.model_dump_json() for sample in self.samples),
                    ]
                )
                + "\n"
            )
        else:
            content = self.model_dump_json(indent=2) + "\n"
        with target.open("x", encoding="utf-8", newline="\n") as output:
            output.write(content)
        return target
