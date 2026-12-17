"""HTTPX client contract tests for the Streamlit-to-FastAPI boundary."""

from __future__ import annotations

import httpx
import pytest

from app.api_client import APIClientError, ResearchMindAPIClient


def test_http_client_posts_pdf_and_query_to_backend() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/documents/upload"):
            return httpx.Response(
                201, json={"filename": "paper.pdf", "status": "success"}
            )
        return httpx.Response(200, json={"answer": "Grounded", "sources": []})

    client = ResearchMindAPIClient("http://testserver", timeout_seconds=2)
    client._client.close()
    client._client = httpx.Client(
        base_url="http://testserver", transport=httpx.MockTransport(handler)
    )

    upload = client.upload_pdf("paper.pdf", b"%PDF-example")
    answer = client.query("Question?")

    assert upload["status"] == "success"
    assert answer["answer"] == "Grounded"
    assert requests[0].url.path == "/documents/upload"
    assert b"paper.pdf" in requests[0].read()
    assert requests[1].read() == b'{"question":"Question?"}'
    client.close()


@pytest.mark.parametrize(
    ("exception", "message"),
    [
        (httpx.ConnectError("private host"), "backend is unavailable"),
        (httpx.ReadTimeout("timeout"), "backend timed out"),
    ],
)
def test_http_client_sanitizes_connection_failures(
    exception: Exception, message: str
) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        raise exception

    client = ResearchMindAPIClient("http://testserver", timeout_seconds=1)
    client._client.close()
    client._client = httpx.Client(
        base_url="http://testserver", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(APIClientError, match=message) as error:
        client.documents()
    assert "private host" not in str(error.value)
    client.close()


def test_http_client_surfaces_safe_backend_error() -> None:
    transport = httpx.MockTransport(
        lambda _: httpx.Response(
            422,
            json={"code": "invalid_pdf", "message": "Only PDF files are accepted."},
        )
    )
    client = ResearchMindAPIClient("http://testserver")
    client._client.close()
    client._client = httpx.Client(base_url="http://testserver", transport=transport)
    with pytest.raises(APIClientError, match="Only PDF files") as error:
        client.documents()
    assert error.value.status_code == 422
    client.close()
