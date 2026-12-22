"""Domain errors and handlers that render every failure as an :class:`ErrorResponse`."""

import logging
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from hr_assistant.api.schemas import ErrorBody, ErrorResponse
from hr_assistant.generator import GenerationError

logger = logging.getLogger(__name__)

UNPROCESSABLE = 422
"""Spelled out: the constant was renamed (ENTITY -> CONTENT) across Python/Starlette versions."""


class ApiError(Exception):
    """Base class for errors that map to a specific HTTP status and error code."""

    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    code: str = "internal_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class DocumentNotFoundError(ApiError):
    """A requested document filter does not match any indexed document."""

    status_code = HTTPStatus.NOT_FOUND
    code = "document_not_found"


class InvalidQuestionError(ApiError):
    """The question passed schema validation but was rejected by the service."""

    status_code = UNPROCESSABLE
    code = "invalid_question"


class BenchmarkUnavailableError(ApiError):
    """The benchmark is only defined for the bundled fictional corpus."""

    status_code = HTTPStatus.CONFLICT
    code = "benchmark_unavailable"


class ServiceNotReadyError(ApiError):
    """The index has not been built yet."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    code = "service_not_ready"


def _request_id(request: Request) -> str | None:
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else None


def error_response(
    request: Request,
    status_code: int,
    code: str,
    message: str,
    *,
    details: list[dict[str, Any]] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Build a JSON error response in the standard envelope."""
    body = ErrorResponse(
        error=ErrorBody(code=code, message=message, details=details),
        request_id=_request_id(request),
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json"),
        headers=headers,
    )


def _status_code_name(status_code: int) -> str:
    try:
        return HTTPStatus(status_code).phrase.lower().replace(" ", "_").replace("-", "_")
    except ValueError:
        return "http_error"


def register_exception_handlers(app: FastAPI) -> None:
    """Install handlers so that every error uses the same response envelope."""

    @app.exception_handler(ApiError)
    async def handle_api_error(request: Request, exc: ApiError) -> JSONResponse:
        return error_response(request, exc.status_code, exc.code, exc.message)

    @app.exception_handler(GenerationError)
    async def handle_generation_error(request: Request, exc: GenerationError) -> JSONResponse:
        logger.warning("generation failed", extra={"reason": str(exc)})
        return error_response(
            request,
            HTTPStatus.SERVICE_UNAVAILABLE,
            "generation_unavailable",
            "Local generation service is unavailable.",
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        details = [
            {"loc": list(error.get("loc", ())), "msg": error.get("msg"), "type": error.get("type")}
            for error in exc.errors()
        ]
        return error_response(
            request,
            UNPROCESSABLE,
            "validation_error",
            "Request validation failed.",
            details=details,
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return error_response(
            request,
            exc.status_code,
            _status_code_name(exc.status_code),
            str(exc.detail),
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled error", exc_info=exc)
        return error_response(
            request,
            HTTPStatus.INTERNAL_SERVER_ERROR,
            "internal_error",
            "An unexpected error occurred.",
        )
