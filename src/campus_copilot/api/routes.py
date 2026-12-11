import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import suppress
from dataclasses import asdict
from datetime import date
from pathlib import PurePath
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import StreamingResponse

from campus_copilot.ai.ingestion import digest, validate_format
from campus_copilot.api import schemas as s
from campus_copilot.api.security import AdminDep, RuntimeDep, UserDep, auth_limit
from campus_copilot.application.chat import ChatInput
from campus_copilot.core.log import request_id
from campus_copilot.domain.models import (
    DomainError,
    InvalidDocument,
    Language,
    SearchFilters,
)
from campus_copilot.domain.operations import Upload

router = APIRouter(prefix="/api/v1")
logger = logging.getLogger(__name__)
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=100_000)]


@router.post(
    "/auth/register", status_code=201, dependencies=[Depends(auth_limit)], tags=["authentication"]
)
def register(request: s.Register, services: RuntimeDep) -> s.UserView:
    return s.UserView(
        **asdict(services.auth.register(request.email, request.password.get_secret_value()))
    )


@router.post("/auth/login", dependencies=[Depends(auth_limit)], tags=["authentication"])
def login(request: s.Login, services: RuntimeDep) -> s.Token:
    return s.Token(
        access_token=services.auth.login(request.email, request.password.get_secret_value())
    )


@router.get("/auth/me", tags=["authentication"])
def profile(principal: UserDep) -> s.UserView:
    return s.UserView(**asdict(principal))


def chat_input(data: s.ChatRequest, user: UUID) -> ChatInput:
    return ChatInput(
        user,
        data.question,
        data.conversation_id,
        data.language,
        SearchFilters(data.category, data.document_language),
    )


@router.post("/chat", tags=["chat"])
async def chat(data: s.ChatRequest, principal: UserDep, services: RuntimeDep) -> s.ChatView:
    result = await services.chat.execute(chat_input(data, principal.id))
    return s.ChatView.model_validate(result, from_attributes=True)


def event(kind: str, data: dict) -> str:
    return f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/chat/stream",
    response_class=StreamingResponse,
    tags=["chat"],
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": "Progress and validated result events",
        }
    },
)
async def stream(
    data: s.ChatRequest, principal: UserDep, services: RuntimeDep
) -> StreamingResponse:
    async def events() -> AsyncIterator[str]:
        queue: asyncio.Queue[tuple[str, dict]] = asyncio.Queue(maxsize=8)

        async def progress(stage: str) -> None:
            await queue.put(("progress", {"stage": stage}))

        async def run() -> None:
            try:
                result = await services.chat.execute(chat_input(data, principal.id), progress)
                payload = s.ChatView.model_validate(result, from_attributes=True).model_dump(
                    mode="json"
                )
                await queue.put(("answer", payload))
            except DomainError as exc:
                await queue.put(
                    (
                        "error",
                        {"code": exc.code, "message": str(exc), "request_id": request_id.get()},
                    )
                )
            except Exception as exc:
                logger.error("stream_failed", extra={"error_category": type(exc).__name__})
                await queue.put(
                    (
                        "error",
                        {
                            "code": "internal_error",
                            "message": "The request could not be completed.",
                            "request_id": request_id.get(),
                        },
                    )
                )

        task = asyncio.create_task(run())
        try:
            yield event("progress", {"stage": "accepted"})
            while True:
                try:
                    kind, payload = await asyncio.wait_for(queue.get(), 15)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                yield event(kind, payload)
                if kind in {"answer", "error"}:
                    return
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@router.get("/conversations", response_model=list[s.ConversationView], tags=["conversations"])
def conversations(
    principal: UserDep, services: RuntimeDep, limit: Limit = 25, offset: Offset = 0
) -> Any:
    return services.conversations.list(principal.id, limit, offset)


@router.get(
    "/conversations/{conversation_id}", response_model=s.ConversationDetail, tags=["conversations"]
)
def conversation(
    conversation_id: UUID,
    principal: UserDep,
    services: RuntimeDep,
    limit: Limit = 50,
    offset: Offset = 0,
) -> Any:
    return services.conversations.detail(principal.id, conversation_id, limit, offset)


async def upload_fields(
    services: RuntimeDep,
    file: Annotated[UploadFile, File()],
    title: Annotated[str, Form(min_length=1, max_length=250)],
    source: Annotated[str, Form(min_length=1, max_length=1000)],
    category: Annotated[str, Form(min_length=1, max_length=80, pattern=r"^[a-z0-9_-]+$")],
    language: Annotated[Language | None, Form()] = None,
    published: Annotated[date | None, Form()] = None,
    effective: Annotated[date | None, Form()] = None,
) -> Upload:
    suffix = PurePath(file.filename or "").suffix.casefold()
    format_name = {".pdf": "pdf", ".htm": "html", ".html": "html", ".txt": "txt"}.get(suffix, "")
    raw = await file.read(services.settings.max_upload_bytes + 1)
    if len(raw) > services.settings.max_upload_bytes:
        raise InvalidDocument("Document exceeds the upload limit")
    validate_format(format_name, raw)
    title, source = title.strip(), source.strip()
    if not title or not source or any(not char.isprintable() for char in title + source):
        raise InvalidDocument("Title and source must contain printable text")
    return Upload(
        source, title, category, format_name, raw, digest(raw), language, published, effective
    )


UploadDep = Annotated[Upload, Depends(upload_fields)]


@router.post("/documents", status_code=202, tags=["documents"])
def upload_document(
    principal: AdminDep, services: RuntimeDep, upload: UploadDep
) -> s.IngestionView:
    return s.IngestionView(**asdict(services.documents.stage(principal.id, upload)))


@router.get("/documents", response_model=list[s.DocumentView], tags=["documents"])
def documents(_: AdminDep, services: RuntimeDep, limit: Limit = 25, offset: Offset = 0) -> Any:
    return services.documents.listing(limit, offset)


@router.get("/documents/{document_id}", response_model=s.DocumentDetail, tags=["documents"])
def document(
    document_id: UUID,
    _: AdminDep,
    services: RuntimeDep,
    limit: Limit = 25,
    offset: Offset = 0,
) -> Any:
    return services.documents.detail(document_id, limit, offset)


@router.get(
    "/documents/{document_id}/versions/{version_id}",
    response_model=s.VersionView,
    tags=["documents"],
)
def version(document_id: UUID, version_id: UUID, _: AdminDep, services: RuntimeDep) -> Any:
    return services.documents.processing(document_id, version_id)


@router.put("/documents/{document_id}", status_code=202, tags=["documents"])
def update_document(
    document_id: UUID,
    principal: AdminDep,
    services: RuntimeDep,
    upload: UploadDep,
) -> s.IngestionView:
    return s.IngestionView(**asdict(services.documents.stage(principal.id, upload, document_id)))


@router.post("/documents/{document_id}/reindex", status_code=202, tags=["documents"])
def reindex(document_id: UUID, principal: AdminDep, services: RuntimeDep) -> s.IngestionView:
    return s.IngestionView(
        **asdict(
            services.documents.stage(principal.id, None, document_id, force=True),
        )
    )


@router.delete("/documents/{document_id}", status_code=204, tags=["documents"])
def delete_document(document_id: UUID, _: AdminDep, services: RuntimeDep) -> None:
    services.documents.remove(document_id)


@router.post("/feedback", status_code=201, tags=["feedback"])
def feedback(data: s.FeedbackRequest, principal: UserDep, services: RuntimeDep) -> s.FeedbackView:
    return s.FeedbackView(
        id=services.conversations.feedback(principal.id, data.message_id, data.rating, data.comment)
    )


@router.post("/evaluations", status_code=202, response_model=s.EvaluationView, tags=["evaluations"])
def queue_evaluation(data: s.EvaluationRequest, principal: AdminDep, services: RuntimeDep) -> Any:
    return services.jobs.queue_evaluation(principal.id, data.profile)


@router.get("/evaluations/{run_id}", response_model=s.EvaluationDetail, tags=["evaluations"])
def evaluation(
    run_id: UUID,
    principal: AdminDep,
    services: RuntimeDep,
    limit: Limit = 25,
    offset: Offset = 0,
) -> Any:
    return services.jobs.evaluation(principal.id, run_id, limit, offset)
