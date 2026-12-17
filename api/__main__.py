"""Run the API using validated host and port configuration."""

from __future__ import annotations

import uvicorn

from src.config import get_settings


def main() -> None:
    """Start the ASGI server with the configured bind address."""

    settings = get_settings()
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
    )


if __name__ == "__main__":
    main()
