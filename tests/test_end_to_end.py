"""Offline end-to-end verification using a fake encoder and fake LLM."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
from fastapi.testclient import TestClient

from api.dependencies import get_pipeline_resources, get_research_workflow
from api.main import create_app
from app.services import PipelineResources
from src.agents import ResearchWorkflow
from src.chunking import chunk_documents
from src.config import Settings, get_settings
from src.embeddings import SentenceTransformerEmbedder
from src.generation import (
    GenerationResponse,
    GenerationSettings,
    GroundedAnswerPayload,
    RAGGenerator,
)
from src.ingestion import ingest_pdfs
from src.retrieval import SemanticRetriever
from src.vector_store import ChromaVectorStore


class _SyntheticEncoder:
    """Deterministic test encoder with a tiny vocabulary-based vector space."""

    max_seq_length = 256

    @property
    def tokenizer(self) -> Any:
        return self._tokenize

    @staticmethod
    def _tokenize(text: str, **_: Any) -> dict[str, list[str]]:
        return {"input_ids": text.split()}

    @staticmethod
    def get_embedding_dimension() -> int:
        return 3

    @staticmethod
    def encode(
        sentences: list[str],
        *,
        batch_size: int,
        show_progress_bar: bool,
        convert_to_numpy: bool,
        normalize_embeddings: bool,
    ) -> np.ndarray:
        vectors = []
        for sentence in sentences:
            terms = set(sentence.casefold().split())
            if terms & {"pulsar", "pulsars"}:
                vectors.append([1.0, 0.0, 0.0])
            elif terms & {"ocean", "tides"}:
                vectors.append([0.0, 1.0, 0.0])
            else:
                vectors.append([0.0, 0.0, 1.0])
        return np.asarray(vectors, dtype=np.float32)


class _CitationLLM:
    """Return a deterministic source citation without any network request."""

    def generate(
        self,
        question: str,
        context_json: str,
        allowed_chunk_ids: tuple[str, ...],
    ) -> GroundedAnswerPayload:
        return GroundedAnswerPayload(
            answer="Pulsars rotate rapidly and emit radio pulses.",
            insufficient_context=False,
            supporting_chunk_ids=[allowed_chunk_ids[0]],
        )


def run_local_workflow(root: Path) -> tuple[dict[str, float], dict[str, Any]]:
    """Run real extraction, chunking, Chroma, retrieval, and graph stages."""

    pdf_path = root / "synthetic_research.pdf"
    pdf = pymupdf.open()
    pdf.set_metadata({"title": "Synthetic astronomy example", "author": "Test"})
    first_page = pdf.new_page()
    first_page.insert_text((72, 72), "The ocean tides rise and fall each day.")
    second_page = pdf.new_page()
    second_page.insert_text(
        (72, 72), "Pulsars rotate rapidly and emit regular radio pulses."
    )
    pdf.save(pdf_path)
    pdf.close()

    timings: dict[str, float] = {}
    started = time.perf_counter()
    ingestion = ingest_pdfs([pdf_path])
    timings["ingestion_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    chunks = chunk_documents(ingestion.documents, chunk_size=300, chunk_overlap=30)
    timings["chunking_seconds"] = time.perf_counter() - started

    embedder = SentenceTransformerEmbedder(model_loader=lambda _: _SyntheticEncoder())
    started = time.perf_counter()
    embedded_chunks = embedder.embed_chunks(chunks)
    timings["mocked_embedding_seconds"] = time.perf_counter() - started

    store = ChromaVectorStore(
        persist_directory=root / "temporary_chroma",
        collection_name="end_to_end_test",
    )
    started = time.perf_counter()
    store.add_records(embedded_chunks)
    timings["vector_insertion_seconds"] = time.perf_counter() - started

    retriever = SemanticRetriever(embedder=embedder, vector_store=store)
    started = time.perf_counter()
    retrieved = retriever.query("How do pulsars rotate?", top_k=2)
    timings["retrieval_seconds"] = time.perf_counter() - started

    settings = GenerationSettings(
        _env_file=None,
        provider="gemini",
        api_key=None,
        gemini_model="offline-test-model",
        top_k=2,
    )
    generator = RAGGenerator(
        settings=settings,
        retriever=retriever,
        llm_client=_CitationLLM(),
    )
    workflow = ResearchWorkflow(
        settings=settings,
        retriever=retriever,
        rag_generator=generator,
        max_retries=0,
    )
    started = time.perf_counter()
    result = workflow.run("How do pulsars rotate?")
    timings["workflow_with_mocked_llm_seconds"] = time.perf_counter() - started

    settings = Settings(
        _env_file=None,
        api_key=None,
        document_storage_directory=root / "api_documents",
        chroma_persist_directory=root / "temporary_chroma",
    )
    resources = PipelineResources(embedder=embedder, vector_store=store)
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: settings
    application.dependency_overrides[get_pipeline_resources] = lambda: resources
    application.dependency_overrides[get_research_workflow] = lambda: workflow
    with TestClient(application) as client:
        api_pdf = pymupdf.open()
        api_pdf.new_page().insert_text(
            (72, 72), "Pulsars can help researchers study dense stars."
        )
        api_pdf_bytes = api_pdf.tobytes()
        api_pdf.close()

        started = time.perf_counter()
        upload_response = client.post(
            "/documents/upload",
            files={"file": ("api_paper.pdf", api_pdf_bytes, "application/pdf")},
        )
        timings["api_upload_response_seconds"] = time.perf_counter() - started
        api_retrieved = retriever.query("How do pulsars rotate?", top_k=2)
        started = time.perf_counter()
        query_response = client.post(
            "/query", json={"question": "How do pulsars rotate?"}
        )
        timings["api_query_response_seconds"] = time.perf_counter() - started
        documents_response = client.get("/documents")

    return timings, {
        "ingestion": ingestion,
        "chunks": chunks,
        "embedded_chunks": embedded_chunks,
        "retrieved": retrieved,
        "workflow": result,
        "store": store,
        "api_upload": upload_response.json(),
        "api_query": query_response.json(),
        "api_document_summary": documents_response.json(),
        "api_retrieved": api_retrieved,
    }


def test_full_local_pipeline_preserves_traceability_and_citations(
    tmp_path: Path,
) -> None:
    timings, run = run_local_workflow(tmp_path)
    ingestion = run["ingestion"]
    chunks = run["chunks"]
    retrieved = run["retrieved"]
    workflow = run["workflow"]

    assert not ingestion.issues
    assert len(ingestion.documents) == 1
    document = ingestion.documents[0]
    assert document.metadata["title"] == "Synthetic astronomy example"
    assert document.metadata["page_count"] == 2
    assert len(document.pages) == 2
    assert {chunk.metadata["page_number"] for chunk in chunks} == {1, 2}
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert all(
        chunk.metadata["source_path"] == str(document.source_path) for chunk in chunks
    )
    assert run["store"].count() == len(chunks) + 1

    assert retrieved
    assert retrieved[0].page_number == 2
    assert retrieved[0].source_filename == "synthetic_research.pdf"
    assert retrieved[0].similarity_score > retrieved[-1].similarity_score
    assert workflow["completion_status"] == "completed"
    response: GenerationResponse = workflow["generated_response"]
    assert response is not None
    assert response.answer.startswith("Pulsars rotate")
    assert response.sources[0].chunk_id == retrieved[0].chunk_id
    assert response.sources[0].page_number == retrieved[0].page_number
    assert response.sources[0].chunk_id in {
        result.chunk_id for result in workflow["retrieved_documents"]
    }
    api_upload = run["api_upload"]
    api_query = run["api_query"]
    assert api_upload["status"] == "success"
    assert api_upload["request_id"]
    assert api_query["answer"].startswith("Pulsars rotate")
    assert api_query["sources"][0]["chunk_id"] in {
        result.chunk_id for result in run["api_retrieved"]
    }
    assert run["api_document_summary"]["record_count"] == run["store"].count()
    assert all(value >= 0 for value in timings.values())


def test_pipeline_reports_invalid_pdf_and_empty_question(tmp_path: Path) -> None:
    invalid_pdf = tmp_path / "invalid.pdf"
    invalid_pdf.write_bytes(b"not a PDF")
    ingestion = ingest_pdfs([invalid_pdf])
    assert not ingestion.documents
    assert ingestion.has_errors

    settings = GenerationSettings(_env_file=None, api_key=None, model="offline-test")
    empty_store = ChromaVectorStore(
        tmp_path / "empty_chroma", collection_name="empty_test"
    )
    embedder = SentenceTransformerEmbedder(model_loader=lambda _: _SyntheticEncoder())
    retriever = SemanticRetriever(embedder=embedder, vector_store=empty_store)
    workflow = ResearchWorkflow(
        settings=settings,
        retriever=retriever,
        rag_generator=RAGGenerator(
            settings=settings,
            retriever=retriever,
            llm_client=_CitationLLM(),
        ),
        max_retries=0,
    )
    result = workflow.run("   ")
    assert result["completion_status"] == "invalid_query"
    assert result["generated_response"] is None
