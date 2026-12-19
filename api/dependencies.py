"""FastAPI dependencies for settings, pipeline resources, and workflow."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from app.services import PipelineResources
from src.agents import ResearchWorkflow
from src.config import Settings, get_settings
from src.embeddings import SentenceTransformerEmbedder
from src.retrieval import SemanticRetriever
from src.vector_store import ChromaVectorStore


@lru_cache(maxsize=8)
def _cached_resources(path: str, collection: str) -> PipelineResources:
    """Reuse lazy embedding model and persistent collection handles."""

    return PipelineResources(
        embedder=SentenceTransformerEmbedder(),
        vector_store=ChromaVectorStore(path, collection),
    )


def get_pipeline_resources(
    settings: Annotated[Settings, Depends(get_settings)],
) -> PipelineResources:
    """Return configured embeddings and Chroma resources without loading weights."""

    return _cached_resources(
        str(settings.chroma_persist_directory), settings.chroma_collection_name
    )


def get_research_workflow(
    settings: Annotated[Settings, Depends(get_settings)],
    resources: Annotated[PipelineResources, Depends(get_pipeline_resources)],
) -> Iterator[ResearchWorkflow]:
    """Yield a request-scoped workflow and release its LLM transport afterwards."""

    retriever = SemanticRetriever(
        embedder=resources.embedder,
        vector_store=resources.vector_store,
    )
    workflow = ResearchWorkflow(settings=settings, retriever=retriever)
    try:
        yield workflow
    finally:
        workflow.close()
