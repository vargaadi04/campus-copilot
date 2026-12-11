from dataclasses import dataclass
from datetime import date
from typing import Literal
from uuid import UUID

from campus_copilot.domain.models import Language


@dataclass(frozen=True)
class Principal:
    id: UUID
    email: str
    role: str


@dataclass(frozen=True)
class Upload:
    source: str
    title: str
    category: str
    format: str
    content: bytes
    content_hash: str
    language: Language | None = None
    published: date | None = None
    effective: date | None = None


@dataclass(frozen=True)
class Ingestion:
    document_id: UUID
    version_id: UUID
    job_id: UUID
    state: str
    duplicate: bool = False


@dataclass(frozen=True)
class Lease:
    id: UUID
    attempt: int
    kind: str
    resource: UUID

    @property
    def partition(self) -> str:
        return f"{self.id.hex}_{self.attempt}"


type EvaluationProfile = Literal["smoke", "full"]
