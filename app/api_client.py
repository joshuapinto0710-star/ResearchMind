"""HTTPX client for the Streamlit-to-FastAPI boundary."""

from __future__ import annotations

from typing import Any

import httpx


class APIClientError(RuntimeError):
    """Safe, user-displayable backend connectivity or response error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class ResearchMindAPIClient:
    """Small synchronous API client used by Streamlit request handlers."""

    def __init__(self, base_url: str, timeout_seconds: float = 300.0) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout_seconds),
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.TimeoutException as exc:
            raise APIClientError(
                "The ResearchMind backend timed out. Please try again."
            ) from exc
        except httpx.RequestError as exc:
            raise APIClientError(
                "The ResearchMind backend is unavailable. Check that the API is running."
            ) from exc
        if response.is_error:
            message = "The backend could not complete the request."
            try:
                payload = response.json()
                if isinstance(payload, dict):
                    message = (
                        payload.get("message")
                        or payload.get("detail", {}).get("message")
                        or message
                    )
            except (ValueError, AttributeError):
                pass
            raise APIClientError(str(message), status_code=response.status_code)
        try:
            payload = response.json()
        except ValueError as exc:
            raise APIClientError("The backend returned an invalid response.") from exc
        if not isinstance(payload, dict):
            raise APIClientError("The backend returned an unexpected response.")
        return payload

    def health(self) -> dict[str, Any]:
        """Read backend liveness status."""

        return self._request("GET", "/health")

    def documents(self) -> dict[str, Any]:
        """Read collection summary."""

        return self._request("GET", "/documents")

    def upload_pdf(self, filename: str, content: bytes) -> dict[str, Any]:
        """Upload one PDF for backend-side processing."""

        return self._request(
            "POST",
            "/documents/upload",
            files={"file": (filename, content, "application/pdf")},
        )

    def query(self, question: str) -> dict[str, Any]:
        """Submit a question to the existing backend research workflow."""

        return self._request("POST", "/query", json={"question": question})

    def close(self) -> None:
        """Close underlying HTTP connections when explicitly requested."""

        self._client.close()
