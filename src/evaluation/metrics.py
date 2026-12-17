"""Deterministic retrieval, answer, and citation quality metrics."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from src.evaluation.dataset import EvaluationSample


@dataclass(frozen=True, slots=True)
class RetrievalMetrics:
    """Question-level top-K relevance metrics."""

    precision_at_k: float
    recall_at_k: float | None
    reciprocal_rank: float
    hit_rate_at_k: float


@dataclass(frozen=True, slots=True)
class AnswerMetrics:
    """Deterministic answer presence and reference-term coverage metrics."""

    answer_present: bool
    reference_complete: bool | None
    reference_keyword_coverage: float | None
    expected_answer_coverage: float | None
    answer_relevance: float | None


@dataclass(frozen=True, slots=True)
class CitationMetrics:
    """Citation presence, validity, source consistency, and label coverage."""

    citation_present: bool
    citation_validity: float
    metadata_consistency: float
    known_source_coverage: float | None


def _chunk_id(result: Any) -> str | None:
    value = (
        result.get("chunk_id")
        if isinstance(result, Mapping)
        else getattr(result, "chunk_id", None)
    )
    return value if isinstance(value, str) else None


def _metadata(result: Any) -> Mapping[str, Any]:
    value = (
        result.get("metadata", {})
        if isinstance(result, Mapping)
        else getattr(result, "metadata", {})
    )
    return value if isinstance(value, Mapping) else {}


def _source_value(result: Any, field: str, metadata_key: str) -> Any:
    if isinstance(result, Mapping):
        value = result.get(field)
    else:
        value = getattr(result, field, None)
    return _metadata(result).get(metadata_key) if value is None else value


def evaluate_retrieval(
    sample: EvaluationSample,
    results: Sequence[Any],
    *,
    k: int,
) -> RetrievalMetrics:
    """Score ranked results using chunk IDs, then source/page labels if absent.

    With no known relevance labels recall is ``None``; empty results score zero
    for precision, reciprocal rank, and hit rate.
    """

    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    selected = results[:k]
    ids = set(sample.relevant_chunk_ids)
    has_labels = bool(
        ids or sample.relevant_source_document or sample.relevant_page_number
    )

    def relevant(result: Any) -> bool:
        chunk_id = _chunk_id(result)
        if ids:
            return chunk_id in ids
        filename = _source_value(result, "source_filename", "filename")
        page = _source_value(result, "page_number", "page_number")
        return bool(
            (
                sample.relevant_source_document is None
                or filename == sample.relevant_source_document
            )
            and (
                sample.relevant_page_number is None
                or page == sample.relevant_page_number
            )
            and has_labels
        )

    flags = [relevant(result) for result in selected]
    relevant_count = sum(flags)
    first_rank = next(
        (index for index, is_relevant in enumerate(flags, start=1) if is_relevant), None
    )
    recall = relevant_count / len(ids) if ids else None
    return RetrievalMetrics(
        precision_at_k=relevant_count / len(selected) if selected else 0.0,
        recall_at_k=recall,
        reciprocal_rank=1.0 / first_rank if first_rank else 0.0,
        hit_rate_at_k=float(relevant_count > 0),
    )


def _terms(text: str) -> set[str]:
    return set(re.findall(r"[\w]+", text.casefold()))


def _coverage(answer: str, reference: str) -> float | None:
    reference_terms = _terms(reference)
    if not reference_terms:
        return None
    return len(reference_terms & _terms(answer)) / len(reference_terms)


def evaluate_answer(sample: EvaluationSample, answer: str | None) -> AnswerMetrics:
    """Measure answer presence and transparent lexical coverage estimates."""

    text = answer.strip() if isinstance(answer, str) else ""
    keywords = set(sample.reference_keywords)
    keyword_coverage = (
        len({word for word in keywords if word.casefold() in text.casefold()})
        / len(keywords)
        if keywords
        else None
    )
    expected_coverage = _coverage(text, sample.expected_answer)
    return AnswerMetrics(
        answer_present=bool(text),
        reference_complete=(
            None
            if keyword_coverage is None and expected_coverage is None
            else (
                keyword_coverage if keyword_coverage is not None else expected_coverage
            )
            >= 0.5
        ),
        reference_keyword_coverage=keyword_coverage,
        expected_answer_coverage=expected_coverage,
        answer_relevance=keyword_coverage
        if keyword_coverage is not None
        else expected_coverage,
    )


def evaluate_citations(
    sample: EvaluationSample,
    citations: Sequence[Any],
    retrieved: Sequence[Any],
) -> CitationMetrics:
    """Evaluate citations against retrieved records and known sample labels."""

    retrieved_by_id = {key: item for item in retrieved if (key := _chunk_id(item))}
    citation_ids = [_chunk_id(item) for item in citations]
    valid = [chunk_id in retrieved_by_id for chunk_id in citation_ids]
    consistency: list[bool] = []
    for citation, chunk_id in zip(citations, citation_ids, strict=True):
        source = retrieved_by_id.get(chunk_id)
        consistent = source is not None
        if source is not None:
            for field, metadata_key in (
                ("filename", "filename"),
                ("source_path", "source_path"),
                ("page_number", "page_number"),
            ):
                cited_value = (
                    citation.get(field)
                    if isinstance(citation, Mapping)
                    else getattr(citation, field, None)
                )
                source_value = _source_value(
                    source,
                    "source_filename" if field == "filename" else field,
                    metadata_key,
                )
                if cited_value is not None and cited_value != source_value:
                    consistent = False
        consistency.append(consistent)

    expected_ids = set(sample.relevant_chunk_ids)
    if expected_ids:
        known = len(expected_ids & set(citation_ids)) / len(expected_ids)
    elif (
        sample.relevant_source_document is not None
        or sample.relevant_page_number is not None
    ):
        expected_sources = {
            _chunk_id(item)
            for item in retrieved
            if (
                sample.relevant_source_document is None
                or _source_value(item, "source_filename", "filename")
                == sample.relevant_source_document
            )
            and (
                sample.relevant_page_number is None
                or _source_value(item, "page_number", "page_number")
                == sample.relevant_page_number
            )
        }
        known = float(bool(expected_sources & set(citation_ids)))
    else:
        known = None
    return CitationMetrics(
        citation_present=bool(citations),
        citation_validity=sum(valid) / len(valid) if valid else 0.0,
        metadata_consistency=sum(consistency) / len(consistency)
        if consistency
        else 0.0,
        known_source_coverage=known,
    )


def metrics_dict(metrics: Any) -> dict[str, Any]:
    """Convert a metric dataclass to a JSON-compatible mapping."""

    return asdict(metrics)
