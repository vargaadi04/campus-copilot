from collections.abc import Awaitable, Callable, Sequence
from typing import Protocol
from uuid import UUID

from campus_copilot.domain.models import Corpus, Evidence, ModelReply, SearchFilters

type Progress = Callable[[str], Awaitable[None]]


class LanguageModel(Protocol):
    model: str

    async def generate(self, system: str, user: str, schema: dict) -> ModelReply: ...
    async def ready(self) -> bool: ...


class EmbeddingModel(Protocol):
    name: str
    revision: str
    space: str
    dimension: int

    def query(self, text: str) -> list[float]: ...
    def passages(self, texts: Sequence[str]) -> list[list[float]]: ...
    def fits(self, text: str) -> bool: ...


class CrossEncoder(Protocol):
    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class VectorIndex(Protocol):
    def write(
        self, partition: str, chunks: Sequence[Evidence], vectors: list[list[float]]
    ) -> None: ...
    def search(
        self,
        vector: list[float],
        corpus: Corpus,
        filters: SearchFilters,
        limit: int,
        threshold: float | None,
    ) -> list[UUID]: ...
    def delete(self, partition: str) -> None: ...
