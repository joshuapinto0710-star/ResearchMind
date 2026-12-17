"""Source-preserving context construction under a character budget."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass

from src.retrieval import RetrievalResult

logger = logging.getLogger(__name__)


class ContextConstructionError(RuntimeError):
    """Raised when retrieved records cannot be serialized into context."""


@dataclass(frozen=True, slots=True)
class BuiltContext:
    """Serialized context plus the exact retrieval results included in it."""

    content: str
    sources: tuple[RetrievalResult, ...]
    omitted_chunk_ids: tuple[str, ...]
    duplicate_chunk_ids: tuple[str, ...]
    character_count: int


class ContextBuilder:
    """Serialize unique retrieval results without truncation or lost attribution."""

    def __init__(self, character_budget: int = 16000) -> None:
        if isinstance(character_budget, bool) or not isinstance(character_budget, int):
            raise TypeError("character_budget must be an integer")
        if character_budget <= 0:
            raise ValueError("character_budget must be greater than zero")
        self.character_budget = character_budget

    @staticmethod
    def _serialize_source(result: RetrievalResult) -> str:
        source = {
            "chunk_id": result.chunk_id,
            "source_filename": result.source_filename,
            "source_path": result.source_path,
            "page_number": result.page_number,
            "similarity_score": result.similarity_score,
            "metadata": result.metadata,
            "text": result.text,
        }
        return json.dumps(source, ensure_ascii=False, separators=(",", ":"))

    def build(self, results: Iterable[RetrievalResult]) -> BuiltContext:
        """Fit whole source records in retrieval order and report those omitted."""

        serialized: list[tuple[RetrievalResult, str]] = []
        source_by_id: dict[str, str] = {}
        duplicate_ids: list[str] = []
        omitted_ids: list[str] = []
        try:
            for result in results:
                source_json = self._serialize_source(result)
                if result.chunk_id in source_by_id:
                    if source_by_id[result.chunk_id] != source_json:
                        raise ContextConstructionError(
                            "Retrieved results contain conflicting content for "
                            f"chunk ID {result.chunk_id!r}"
                        )
                    duplicate_ids.append(result.chunk_id)
                    continue
                source_by_id[result.chunk_id] = source_json
                serialized.append((result, source_json))
        except ContextConstructionError:
            raise
        except Exception as exc:
            logger.exception("Could not serialize retrieval results for context")
            raise ContextConstructionError(
                f"Could not serialize retrieved source context: {exc}"
            ) from exc

        included: list[RetrievalResult] = []
        included_json: list[str] = []
        for result, source_json in serialized:
            candidate = "[" + ",".join((*included_json, source_json)) + "]"
            if len(candidate) > self.character_budget:
                omitted_ids.append(result.chunk_id)
                continue
            included.append(result)
            included_json.append(source_json)

        content = "[" + ",".join(included_json) + "]" if included_json else ""
        current_length = len(content)

        logger.info(
            "Built context with %d sources (%d omitted; %d/%d characters)",
            len(included),
            len(omitted_ids),
            current_length,
            self.character_budget,
        )
        return BuiltContext(
            content=content,
            sources=tuple(included),
            omitted_chunk_ids=tuple(omitted_ids),
            duplicate_chunk_ids=tuple(duplicate_ids),
            character_count=current_length,
        )
