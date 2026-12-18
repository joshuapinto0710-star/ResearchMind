"""HTTPX client for the Streamlit-to-FastAPI boundary."""

from __future__ import annotations

import re
from typing import Any

import httpx

_REQUEST_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
_GENERIC_RESEARCH_FAILURE = "The research workflow could not complete this question."


class APIClientError(RuntimeError):
    """Safe, user-displayable backend connectivity or response error."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id

    def __str__(self) -> str:
        if self.request_id is None:
            return super().__str__()
        return f"{super().__str__()} (Request ID: {self.request_id})"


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
            request_id: str | None = None
            try:
                payload = response.json()
                if isinstance(payload, dict):
                    detail = payload.get("detail")
                    if payload.get("code") == "research_failed":
                        message = _GENERIC_RESEARCH_FAILURE
                    else:
                        response_message = payload.get("message")
                        if not isinstance(response_message, str) and isinstance(
                            detail, dict
                        ):
                            response_message = detail.get("message")
                        if isinstance(response_message, str) and response_message:
                            message = response_message

                    candidate_id = payload.get("request_id")
                    if candidate_id is None and isinstance(detail, dict):
                        candidate_id = detail.get("request_id")
                    if isinstance(candidate_id, str) and _REQUEST_ID_PATTERN.fullmatch(
                        candidate_id
                    ):
                        request_id = candidate_id
            except (ValueError, AttributeError):
                pass
            raise APIClientError(
                message,
                status_code=response.status_code,
                request_id=request_id,
            )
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
