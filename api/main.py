"""FastAPI application factory and request-scoped operational middleware."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.logging_config import configure_logging
from api.routes import router
from api.schemas import ErrorResponse
from src.config import get_settings

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Validate configuration and initialize structured logging at startup."""

    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("ResearchMind API startup configuration validated")
    yield


def create_app() -> FastAPI:
    """Create the API app with configured CORS and safe error responses."""

    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )
    application.include_router(router)

    @application.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception(
                "Unhandled API exception (%s)",
                type(exc).__name__,
                extra={"request_id": request_id},
            )
            response = JSONResponse(
                status_code=500,
                content=ErrorResponse(
                    code="internal_error",
                    message="An unexpected server error occurred.",
                    request_id=request_id,
                ).model_dump(),
            )
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "API request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @application.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        errors = [
            {
                "location": error.get("loc", []),
                "message": error.get("msg", "Invalid request"),
            }
            for error in exc.errors()
        ]
        request_id = getattr(request.state, "request_id", "")
        return JSONResponse(
            status_code=422,
            content={
                "code": "invalid_request",
                "message": "Request validation failed.",
                "errors": errors,
                "request_id": request_id,
            },
        )

    @application.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        content = ErrorResponse(
            code=str(detail.get("code", "request_failed")),
            message=str(detail.get("message", "The request could not be completed.")),
            request_id=getattr(request.state, "request_id", ""),
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=content.model_dump(),
            headers=exc.headers,
        )

    return application


app = create_app()
