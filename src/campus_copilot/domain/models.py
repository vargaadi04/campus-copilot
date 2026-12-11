from dataclasses import dataclass, field
from datetime import date
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

type Language = Literal["en", "hu"]
type RetrievalMode = Literal["semantic", "bm25", "hybrid", "hybrid_rerank"]
type AnswerStatus = Literal[
    "answered", "insufficient_evidence", "clarification_required", "generation_failed"
]


class DomainError(Exception):
    code = "invalid_request"
    status = 400


class Missing(DomainError):
    code = "not_found"
    status = 404


class Conflict(DomainError):
    code = "conflict"
    status = 409


class Unavailable(DomainError):
    code = "dependency_unavailable"
    status = 503


class InvalidDocument(DomainError):
    code = "invalid_document"
    status = 422


class Unauthorized(DomainError):
    code = "unauthorized"
    status = 401


class Forbidden(DomainError):
    code = "forbidden"
    status = 403


class RateLimited(DomainError):
    code = "rate_limited"
    status = 429


class Evidence(BaseModel):
    chunk_id: UUID
    document_id: UUID
    version_id: UUID
    title: str
    source: str
    category: str
    language: Language
    section: str | None = None
    page: int | None = None
    published: date | None = None
    effective: date | None = None
    text: str


@dataclass(frozen=True)
class SearchFilters:
    category: str | None = None
    language: Language | None = None


@dataclass(frozen=True)
class Corpus:
    revision: str
    chunks: tuple[Evidence, ...]
    partitions: tuple[str, ...]


@dataclass(frozen=True)
class SearchResult:
    evidence: tuple[Evidence, ...]
    retrieval_ms: float = 0
    reranking_ms: float | None = None
    fallback: str | None = None


class Citation(BaseModel):
    chunk_id: UUID
    document_id: UUID
    document_version_id: UUID
    document_title: str
    source: str
    section: str | None
    page: int | None
    effective: date | None
    excerpt: str


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None


class Answer(BaseModel):
    answer: str
    language: Language
    status: AnswerStatus
    citations: list[Citation] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    attempts: int = 0
    timings_ms: dict[str, float] = Field(default_factory=dict)
    retrieval_fallback: str | None = None
    structured_valid: bool | None = None


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class EvidenceLink(StrictModel):
    ref: int = Field(ge=1)
    quote: str = Field(min_length=12, max_length=400)


class Claim(StrictModel):
    text: str = Field(min_length=3, max_length=450)
    evidence: EvidenceLink


class Draft(StrictModel):
    status: Literal["answered", "insufficient_evidence", "clarification_required"]
    claims: list[Claim] = Field(max_length=5)


class Verification(StrictModel):
    supported: bool
    answers_question: bool
    conflicting: bool


@dataclass(frozen=True)
class ModelReply:
    text: str
    usage: Usage = field(default_factory=Usage)
