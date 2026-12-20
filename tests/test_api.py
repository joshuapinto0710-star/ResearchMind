"""API contract tests with fake pipeline services and no external calls."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pymupdf
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from api.dependencies import get_pipeline_resources, get_research_workflow
from api.logging_config import JsonLogFormatter
from api.main import create_app
from app.services import PipelineResources, process_pdf_upload
from src.config import Settings, get_settings
from src.generation import SourceReference
from src.retrieval import RetrievalResult


def _settings(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        provider="openai",
        api_key=SecretStr("test-key"),
        **overrides,
    )


def _pdf_bytes(text: str = "API test research text") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


class FakeStore:
    def __init__(self) -> None:
        self.deleted = False
        self.info_calls = 0

    def collection_info(self):
        self.info_calls += 1
        return SimpleNamespace(
            name="test_collection", count=12, embedding_dimension=384
        )

    def delete(self, *args, **kwargs):
        self.deleted = True


@pytest.fixture
def configured_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from api import routes

    settings = _settings(
        document_storage_directory=tmp_path / "documents",
        chroma_persist_directory=tmp_path / "vectors",
    )
    store = FakeStore()
    resources = PipelineResources(embedder=Mock(), vector_store=store)  # type: ignore[arg-type]
    retriever_result = RetrievalResult(
        chunk_id="chunk-1",
        text="Relevant source passage.",
        source_filename="paper.pdf",
        source_path="data/paper.pdf",
        page_number=3,
        metadata={
            "filename": "paper.pdf",
            "source_path": "data/paper.pdf",
            "page_number": 3,
        },
        similarity_score=0.91,
        distance=0.09,
    )
    citation = SourceReference(
        chunk_id="chunk-1",
        filename="paper.pdf",
        source_path="data/paper.pdf",
        page_number=3,
        similarity_score=0.91,
    )
    generation = SimpleNamespace(answer="Grounded answer.")
    workflow = Mock()
    workflow.run.return_value = {
        "generated_response": generation,
        "source_citations": (citation,),
        "retrieved_documents": (retriever_result,),
        "retrieval_attempt_count": 1,
        "completion_status": "completed",
        "error": None,
    }
    monkeypatch.setattr(
        routes,
        "process_pdf_upload",
        lambda filename, content, **kwargs: SimpleNamespace(
            filename="paper.pdf",
            status="success",
            message="Indexed 1 chunk.",
            page_count=1,
            chunk_count=1,
        ),
    )
    application = create_app()
    application.dependency_overrides[get_settings] = lambda: settings
    application.dependency_overrides[get_pipeline_resources] = lambda: resources
    application.dependency_overrides[get_research_workflow] = lambda: workflow
    with TestClient(application) as client:
        yield client, settings, resources, workflow


def test_root_and_health_endpoints(configured_client) -> None:
    client, _, _, _ = configured_client
    info = client.get("/")
    health = client.get("/health")
    assert info.status_code == 200
    assert info.json() == {"name": "ResearchMind", "version": "0.1.0"}
    assert health.json()["status"] == "ok"
    assert health.headers["x-request-id"] == health.json()["request_id"]


def test_research_workflow_dependency_closes_request_resources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api import dependencies

    workflow = Mock()
    monkeypatch.setattr(dependencies, "SemanticRetriever", lambda **_: Mock())
    monkeypatch.setattr(dependencies, "ResearchWorkflow", lambda **_: workflow)
    resources = PipelineResources(embedder=Mock(), vector_store=FakeStore())  # type: ignore[arg-type]
    dependency = dependencies.get_research_workflow(_settings(), resources)

    assert next(dependency) is workflow
    dependency.close()

    workflow.close.assert_called_once_with()


def test_readiness_checks_config_and_vector_store(configured_client) -> None:
    client, _, _, _ = configured_client
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["ready"]
    assert all(response.json()["checks"].values())


def test_readiness_reports_missing_api_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings(
        _env_file=None, api_key=None, document_storage_directory=tmp_path
    )
    resources = PipelineResources(embedder=Mock(), vector_store=FakeStore())  # type: ignore[arg-type]
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_pipeline_resources] = lambda: resources
    with TestClient(app) as client:
        response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["request_id"]
    assert "api_key" not in response.text.lower()


def test_readiness_accepts_gemini_api_key(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        provider="gemini",
        gemini_api_key=SecretStr("test-gemini-key"),
        document_storage_directory=tmp_path,
    )
    resources = PipelineResources(embedder=Mock(), vector_store=FakeStore())  # type: ignore[arg-type]
    app = create_app()
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_pipeline_resources] = lambda: resources

    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json()["checks"]["llm_credentials_configured"]


def test_pdf_upload_success_delegates_to_pipeline(configured_client) -> None:
    client, _, resources, _ = configured_client
    response = client.post(
        "/documents/upload",
        files={"file": ("paper.pdf", _pdf_bytes(), "application/pdf")},
    )
    assert response.status_code == 201
    assert response.json()["chunk_count"] == 1
    assert response.json()["request_id"]
    assert resources.vector_store.deleted is False


def test_invalid_pdf_is_rejected(
    configured_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    from api import routes
    from app import services

    client, _, _, _ = configured_client
    monkeypatch.setattr(routes, "process_pdf_upload", services.process_pdf_upload)
    response = client.post(
        "/documents/upload",
        files={"file": ("broken.pdf", b"not a PDF", "application/pdf")},
    )
    assert response.status_code == 422
    assert response.json()["code"] == "invalid_pdf"


def test_oversized_upload_is_rejected(configured_client) -> None:
    client, settings, _, _ = configured_client
    settings.upload_max_size_bytes = 10
    response = client.post(
        "/documents/upload",
        files={"file": ("large.pdf", b"%PDF-" + b"x" * 20, "application/pdf")},
    )
    assert response.status_code == 413
    assert response.json()["code"] == "upload_too_large"


def test_upload_rejects_wrong_extension(configured_client) -> None:
    client, _, _, _ = configured_client
    response = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"text", "text/plain")},
    )
    assert response.status_code == 415


def test_query_returns_answer_and_source_passage(configured_client) -> None:
    client, _, _, workflow = configured_client
    response = client.post("/query", json={"question": "What was found?"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Grounded answer."
    assert response.json()["sources"][0]["page_number"] == 3
    assert response.json()["sources"][0]["text"] == "Relevant source passage."
    workflow.run.assert_called_once_with("What was found?")


def test_empty_query_is_rejected_without_echoing_input(configured_client) -> None:
    client, _, _, workflow = configured_client
    response = client.post("/query", json={"question": "   "})
    assert response.status_code == 422
    assert response.json()["request_id"]
    assert "input" not in response.text.lower()
    workflow.run.assert_not_called()


def test_workflow_failure_is_sanitized(configured_client) -> None:
    client, _, _, workflow = configured_client
    workflow.run.side_effect = RuntimeError("internal secret details")
    response = client.post("/query", json={"question": "Question"})
    assert response.status_code == 500
    assert response.json()["message"] == "An unexpected server error occurred."
    assert "internal secret details" not in response.text


def test_workflow_failure_logs_correlated_safe_diagnostics(
    configured_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    from api import routes

    client, _, _, workflow = configured_client
    workflow.run.return_value = {
        "completion_status": "failed",
        "error": {
            "code": "llm_failure",
            "message": "private provider response and prompt",
            "exception_class": "ProviderError",
            "traceback_location": "llm.py:293:generate",
        },
    }
    log_entries: list[dict[str, object]] = []
    formatter = JsonLogFormatter()

    def capture_log(message: str, *args: object, **kwargs: object) -> None:
        record = logging.LogRecord(
            name="api.routes",
            level=logging.ERROR,
            pathname="routes.py",
            lineno=1,
            msg=message,
            args=args,
            exc_info=None,
        )
        record.__dict__.update(kwargs.get("extra", {}))
        log_entries.append(json.loads(formatter.format(record)))

    monkeypatch.setattr(routes.logger, "error", capture_log)

    response = client.post("/query", json={"question": "Question"})

    assert response.status_code == 502
    assert response.json()["message"] == (
        "The research workflow could not complete this question."
    )
    request_id = response.json()["request_id"]
    assert response.headers["x-request-id"] == request_id
    assert "llm_failure" not in response.text
    assert "ProviderError" not in response.text
    assert "private provider response" not in response.text
    assert log_entries == [
        {
            "timestamp": log_entries[0]["timestamp"],
            "level": "ERROR",
            "logger": "api.routes",
            "message": "Research workflow failed",
            "request_id": request_id,
            "failure_code": "llm_failure",
            "exception_class": "ProviderError",
            "traceback_location": "llm.py:293:generate",
        }
    ]
    assert "private provider response" not in json.dumps(log_entries)


def test_document_listing_uses_summary_only(configured_client) -> None:
    client, _, resources, _ = configured_client
    response = client.get("/documents")
    assert response.json()["record_count"] == 12
    assert resources.vector_store.info_calls == 1
    assert resources.vector_store.deleted is False


@pytest.mark.parametrize(
    "values",
    [
        {"API_PORT": 0},
        {"UPLOAD_MAX_SIZE_BYTES": 0},
        {"LOG_LEVEL": "VERBOSE"},
        {"STREAMLIT_API_BASE_URL": "file:///tmp"},
        {"ALLOWED_FILE_TYPES": "txt"},
        {"ALLOWED_FILE_TYPES": "pdf,txt"},
    ],
)
def test_configuration_validation(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **values)


def test_relative_chroma_setting_is_anchored_to_project_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src import paths

    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.chdir(tmp_path)

    settings = Settings(_env_file=None, chroma_persist_directory="data/vectors")

    assert settings.chroma_persist_directory == (tmp_path / "project/data/vectors")
    assert settings.chroma_persist_directory.is_absolute()


def test_relative_document_setting_is_anchored_to_project_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from src import paths

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setattr(paths, "PROJECT_ROOT", tmp_path / "project")
    monkeypatch.chdir(elsewhere)

    settings = Settings(_env_file=None, document_storage_directory="data/documents")

    assert settings.document_storage_directory == (tmp_path / "project/data/documents")
    assert settings.document_storage_directory.is_absolute()


def test_absolute_document_setting_is_preserved(tmp_path: Path) -> None:
    absolute_documents = tmp_path / "documents"

    settings = Settings(
        _env_file=None,
        document_storage_directory=absolute_documents,
    )

    assert settings.document_storage_directory == absolute_documents.resolve()


def test_default_document_setting_remains_project_documents_directory() -> None:
    from src.paths import PROJECT_ROOT

    settings = Settings(_env_file=None)

    assert settings.document_storage_directory == PROJECT_ROOT / "data" / "documents"


def test_upload_writes_relative_storage_under_project_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app import services
    from src import paths

    project_root = tmp_path / "project"
    caller_directory = tmp_path / "caller"
    caller_directory.mkdir()
    monkeypatch.setattr(paths, "PROJECT_ROOT", project_root)
    monkeypatch.chdir(caller_directory)
    monkeypatch.setattr(services, "chunk_documents", lambda documents: (Mock(),))

    content = _pdf_bytes()
    embedder = Mock()
    embedded_chunks = (Mock(),)
    embedder.embed_chunks.return_value = embedded_chunks
    vector_store = Mock()
    digest = hashlib.sha256(content).hexdigest()

    result = process_pdf_upload(
        "paper.pdf",
        content,
        document_directory=Path("data/documents"),
        embedder=embedder,
        vector_store=vector_store,
    )

    expected_file = project_root / "data" / "documents" / digest / "paper.pdf"
    assert result.status == "success"
    assert expected_file.is_file()
    assert expected_file.parent == project_root / "data" / "documents" / digest
    assert vector_store.add_records.call_args.args[0] == embedded_chunks


def test_upload_preserves_absolute_storage_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from app import services

    absolute_directory = tmp_path / "absolute-documents"
    monkeypatch.setattr(services, "chunk_documents", lambda documents: (Mock(),))
    content = _pdf_bytes()
    digest = hashlib.sha256(content).hexdigest()

    result = process_pdf_upload(
        "paper.pdf",
        content,
        document_directory=absolute_directory,
        embedder=Mock(embed_chunks=Mock(return_value=(Mock(),))),
        vector_store=Mock(),
    )

    assert result.status == "success"
    assert (absolute_directory / digest / "paper.pdf").is_file()


def test_api_entrypoint_uses_configured_bind_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from api import __main__ as entrypoint

    monkeypatch.setattr(
        entrypoint,
        "get_settings",
        lambda: SimpleNamespace(api_host="0.0.0.0", api_port=8123),
    )
    run_server = Mock()
    monkeypatch.setattr(entrypoint.uvicorn, "run", run_server)

    entrypoint.main()

    run_server.assert_called_once_with("api.main:app", host="0.0.0.0", port=8123)
