import logging
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import OperationalError
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from campus_copilot.api.routes import router
from campus_copilot.api.schemas import ErrorView
from campus_copilot.api.security import RuntimeDep
from campus_copilot.core.config import Settings
from campus_copilot.core.log import configure_logging, request_id
from campus_copilot.core.runtime import Runtime
from campus_copilot.domain.models import DomainError

logger = logging.getLogger(__name__)


def error(code: str, message: str, status: int) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else {}
    correlation = request_id.get()
    if correlation:
        headers["X-Request-ID"] = correlation
    return JSONResponse(
        {"error": {"code": code, "message": message, "request_id": correlation}},
        status_code=status,
        headers=headers,
    )


class RequestEnvelope:
    def __init__(self, app: ASGIApp, upload_limit: int, rate_window: int):
        self.app, self.upload_limit, self.rate_window = app, upload_limit, rate_window

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        start = perf_counter()
        headers = dict(scope.get("headers", []))
        provided = headers.get(b"x-request-id", b"").decode("ascii", "ignore")
        correlation = provided if re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", provided) else uuid4().hex
        token = request_id.set(correlation)
        scope["campus_request_id"] = correlation
        upload = scope["path"].startswith("/api/v1/documents") and scope["method"] in {
            "POST",
            "PUT",
        }
        limit = self.upload_limit + 65536 if upload else 16384
        content_length = headers.get(b"content-length", b"0")
        received = 0
        status = 500

        async def response(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                response_headers = list(message.get("headers", []))
                if not any(key == b"x-request-id" for key, _ in response_headers):
                    response_headers.append((b"x-request-id", correlation.encode()))
                response_headers.append((b"x-content-type-options", b"nosniff"))
                if not any(key == b"cache-control" for key, _ in response_headers):
                    response_headers.append((b"cache-control", b"no-store"))
                if status == 429:
                    response_headers.append((b"retry-after", str(self.rate_window).encode()))
                message["headers"] = response_headers
            await send(message)

        async def bounded() -> Message:
            nonlocal received
            chunk = await receive()
            received += len(chunk.get("body", b""))
            if received > limit:
                raise HTTPException(413, "Request body exceeds the allowed size")
            return chunk

        try:
            if not re.fullmatch(rb"[0-9]{1,12}", content_length):
                await error("invalid_length", "Invalid request length.", 400)(
                    scope, receive, response
                )
            elif int(content_length) > limit:
                await error("body_too_large", "Request body exceeds the allowed size.", 413)(
                    scope, receive, response
                )
            else:
                await self.app(scope, bounded, response)
        finally:
            route = getattr(scope.get("route"), "path", "unmatched")
            logger.info(
                "request_completed",
                extra={
                    "operation": route,
                    "method": scope["method"],
                    "status": status,
                    "duration_ms": round((perf_counter() - start) * 1000, 2),
                },
            )
            request_id.reset(token)


def create_app(
    settings: Settings | None = None,
    runtime_factory: Callable[[Settings], Runtime] = Runtime,
) -> FastAPI:
    settings = settings or Settings()
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = runtime_factory(settings)
        try:
            yield
        finally:
            await app.state.runtime.close()

    app = FastAPI(
        title="Campus Copilot",
        version="1.0.0",
        lifespan=lifespan,
        responses={400: {"model": ErrorView}, 422: {"model": ErrorView}, 503: {"model": ErrorView}},
    )
    app.add_middleware(
        RequestEnvelope, upload_limit=settings.max_upload_bytes, rate_window=settings.rate_window
    )
    app.include_router(router)

    @app.exception_handler(DomainError)
    async def domain_exception(_: Request, exc: DomainError) -> JSONResponse:
        return error(exc.code, str(exc), exc.status)

    @app.exception_handler(RequestValidationError)
    async def validation_exception(_: Request, exc: RequestValidationError) -> JSONResponse:
        fields = sorted({str(item["loc"][-1]) for item in exc.errors() if item["loc"]})
        return error("invalid_request", "Check request fields: " + ", ".join(fields)[:150], 422)

    @app.exception_handler(HTTPException)
    async def http_exception(_: Request, exc: HTTPException) -> JSONResponse:
        return error(
            "body_too_large" if exc.status_code == 413 else "http_error",
            str(exc.detail),
            exc.status_code,
        )

    @app.exception_handler(OperationalError)
    async def database_exception(_: Request, exc: OperationalError) -> JSONResponse:
        logger.error("database_unavailable", extra={"error_category": type(exc).__name__})
        return error("dependency_unavailable", "The database is temporarily unavailable.", 503)

    @app.exception_handler(Exception)
    async def internal_exception(request: Request, exc: Exception) -> JSONResponse:
        correlation = request_id.set(request.scope.get("campus_request_id"))
        try:
            logger.error("request_failed", extra={"error_category": type(exc).__name__})
            return error("internal_error", "The request could not be completed.", 500)
        finally:
            request_id.reset(correlation)

    @app.get("/health", tags=["operations"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", tags=["operations"])
    async def ready(services: RuntimeDep) -> JSONResponse:
        checks = await services.ready()
        return JSONResponse(
            {"ready": all(checks.values()), "checks": checks},
            status_code=200 if all(checks.values()) else 503,
        )

    return app
