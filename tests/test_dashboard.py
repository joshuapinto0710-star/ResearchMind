"""Focused tests for the Streamlit dashboard and upload service."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pymupdf
import pytest
from streamlit.testing.v1 import AppTest

from app.api_client import APIClientError
from app.services import UploadValidationError, process_pdf_upload


def _pdf_bytes(text: str = "A short research passage.") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), text)
    content = document.tobytes()
    document.close()
    return content


def test_dashboard_renders_with_empty_library(monkeypatch: pytest.MonkeyPatch) -> None:
    import streamlit as st

    from app import api_client

    fake_client = Mock()
    fake_client.documents.return_value = {
        "collection_name": "test_collection",
        "record_count": 0,
        "embedding_dimension": None,
    }
    monkeypatch.setattr(
        api_client,
        "ResearchMindAPIClient",
        lambda base_url, timeout: fake_client,
    )
    st.cache_resource.clear()

    result = AppTest.from_file(
        str(Path(__file__).parents[1] / "app" / "streamlit_app.py")
    ).run()

    assert not result.exception
    assert any(title.value == "ResearchMind" for title in result.title)
    fake_client.documents.assert_called_once()


def test_dashboard_uses_api_for_queries_and_preserves_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit as st

    from app import api_client

    fake_client = Mock()
    fake_client.documents.return_value = {
        "collection_name": "test_collection",
        "record_count": 1,
        "embedding_dimension": 384,
    }
    fake_client.query.return_value = {
        "answer": "An API-grounded answer.",
        "sources": [
            {
                "chunk_id": "chunk-123456789",
                "filename": "paper.pdf",
                "page_number": 2,
                "text": "Cited passage.",
            }
        ],
    }
    monkeypatch.setattr(api_client, "ResearchMindAPIClient", lambda *args: fake_client)
    st.cache_resource.clear()
    result = AppTest.from_file(
        str(Path(__file__).parents[1] / "app" / "streamlit_app.py")
    ).run()
    result.chat_input[0].set_value("What does the paper say?")
    result.run()

    fake_client.query.assert_called_once_with("What does the paper say?")
    assert any("An API-grounded answer." in item.value for item in result.markdown)
    assert (
        result.session_state["researchmind_messages"][-1]["sources"][0]["text"]
        == "Cited passage."
    )


def test_dashboard_displays_request_id_for_query_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit as st

    from app import api_client

    request_id = "b" * 32
    fake_client = Mock()
    fake_client.documents.return_value = {
        "collection_name": "test_collection",
        "record_count": 1,
        "embedding_dimension": 384,
    }
    fake_client.query.side_effect = APIClientError(
        "The research workflow could not complete this question.",
        status_code=502,
        request_id=request_id,
    )
    monkeypatch.setattr(api_client, "ResearchMindAPIClient", lambda *args: fake_client)
    st.cache_resource.clear()

    result = AppTest.from_file(
        str(Path(__file__).parents[1] / "app" / "streamlit_app.py")
    ).run()
    result.chat_input[0].set_value("Which finding is supported?")
    result.run()

    fake_client.query.assert_called_once_with("Which finding is supported?")
    assert any(request_id in item.value for item in result.error)
    assert request_id in result.session_state["researchmind_messages"][-1]["content"]
    assert not any("traceback" in item.value.lower() for item in result.error)


def test_dashboard_shows_safe_backend_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import streamlit as st

    from app import api_client

    fake_client = Mock()
    fake_client.documents.side_effect = APIClientError(
        "The ResearchMind backend is unavailable."
    )
    monkeypatch.setattr(api_client, "ResearchMindAPIClient", lambda *args: fake_client)
    st.cache_resource.clear()
    result = AppTest.from_file(
        str(Path(__file__).parents[1] / "app" / "streamlit_app.py")
    ).run()

    assert any("backend is unavailable" in item.value for item in result.error)


def test_upload_indexes_pdf_through_existing_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app import services

    embedder = Mock()
    embedded = (Mock(),)
    embedder.embed_chunks.return_value = embedded
    store = Mock()
    monkeypatch.setattr(services, "chunk_documents", lambda documents: (Mock(),))

    result = process_pdf_upload(
        "paper.pdf",
        _pdf_bytes(),
        document_directory=tmp_path,
        embedder=embedder,
        vector_store=store,
    )

    assert result.status == "success"
    assert result.chunk_count == 1
    assert store.add_records.call_args.args[0] == embedded
    assert next(tmp_path.rglob("paper.pdf")).is_file()


@pytest.mark.parametrize(
    ("filename", "content", "expected"),
    [
        ("paper.txt", b"not a pdf", "Only PDF files"),
        ("paper.pdf", b"", "uploaded PDF is empty"),
        ("paper.pdf", b"not a pdf", "not a readable PDF"),
    ],
)
def test_upload_validation(
    tmp_path: Path,
    filename: str,
    content: bytes,
    expected: str,
) -> None:
    with pytest.raises(UploadValidationError, match=expected):
        process_pdf_upload(
            filename,
            content,
            document_directory=tmp_path,
            embedder=Mock(),
            vector_store=Mock(),
        )

    assert list(tmp_path.iterdir()) == []
