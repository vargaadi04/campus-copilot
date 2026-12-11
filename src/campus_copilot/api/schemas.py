from datetime import date, datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field, SecretStr

from campus_copilot.domain.models import Answer, Language, StrictModel


class Register(StrictModel):
    # Password whitespace is intentional. SecretStr also prevents accidental repr exposure.
    model_config = ConfigDict(extra="forbid")
    email: EmailStr = Field(max_length=254)
    password: SecretStr = Field(min_length=12, max_length=128)


class Login(Register):
    password: SecretStr = Field(min_length=1, max_length=128)


class UserView(BaseModel):
    id: UUID
    email: str
    role: str


class Token(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"  # noqa: S105 -- OAuth token scheme.


class ChatRequest(StrictModel):
    question: str = Field(min_length=3, max_length=900)
    conversation_id: UUID | None = None
    language: Language | None = None
    category: str | None = Field(None, min_length=1, max_length=80, pattern=r"^[a-z0-9_-]+$")
    document_language: Language | None = None


class ChatView(BaseModel):
    conversation_id: UUID
    message_id: UUID
    result: Answer
    cached: bool
    elapsed_ms: float


class ConversationView(BaseModel):
    id: UUID
    title: str
    created: datetime
    updated: datetime


class MessageView(BaseModel):
    id: UUID
    role: Literal["user", "assistant"]
    text: str
    created: datetime
    result: Answer | None


class ConversationDetail(ConversationView):
    messages: list[MessageView]


class FeedbackRequest(StrictModel):
    message_id: UUID
    rating: Literal[-1, 1]
    comment: str | None = Field(None, max_length=1000)


class FeedbackView(BaseModel):
    id: UUID


class IngestionView(BaseModel):
    document_id: UUID
    version_id: UUID
    job_id: UUID
    state: str
    duplicate: bool


class VersionView(BaseModel):
    id: UUID
    ordinal: int
    state: str
    title: str
    language: Language | None
    category: str
    published: date | None
    effective: date | None
    content_hash: str
    created: datetime
    indexed: datetime | None
    job_id: UUID
    attempts: int
    error: str | None
    index_profile: dict | None


class DocumentView(BaseModel):
    id: UUID
    source: str
    active_version_id: UUID | None
    created: datetime
    latest: VersionView | None


class DocumentDetail(DocumentView):
    versions: list[VersionView]


class EvaluationRequest(StrictModel):
    profile: Literal["smoke", "full"] = "smoke"


class EvaluationView(BaseModel):
    id: UUID
    job_id: UUID
    state: str
    profile: str


class EvaluationDetail(EvaluationView):
    attempts: int
    error: str | None
    created: datetime
    summary: dict | None
    results: list[dict]


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str | None


class ErrorView(BaseModel):
    error: ErrorDetail
