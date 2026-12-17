"""Low-overhead timing helpers for benchmark measurements."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


def measure_call(function: Callable[[], T]) -> tuple[T, float]:
    """Return a function result and elapsed wall time in seconds."""

    started = time.perf_counter()
    result = function()
    return result, time.perf_counter() - started


@dataclass(frozen=True, slots=True)
class PerformanceMetrics:
    """Measured stage timings and workflow counts; unavailable timings are None."""

    query_embedding_seconds: float | None = None
    retrieval_seconds: float | None = None
    answer_generation_seconds: float | None = None
    total_workflow_seconds: float = 0.0
    retrieved_chunk_count: int = 0
    retrieval_attempt_count: int = 0
