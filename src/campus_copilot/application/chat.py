import asyncio
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any, Protocol
from uuid import UUID

from campus_copilot.ai.prompts import CONTEXT_VERSION, PROMPT_VERSION, VERIFY_VERSION
from campus_copilot.ai.workflow import Workflow
from campus_copilot.core.config import Settings
from campus_copilot.domain.models import (
    Answer,
    Conflict,
    Corpus,
    Language,
    SearchFilters,
    Unavailable,
)
from campus_copilot.domain.ports import Progress

logger = logging.getLogger(__name__)


def cache_key(
    user: UUID,
    question: str,
    history: tuple[str, ...],
    revision: str,
    config: dict[str, Any],
    filters: SearchFilters,
    language: str | None,
) -> str:
    material = json.dumps(
        [
            str(user),
            " ".join(question.split()),
            history,
            revision,
            config,
            asdict(filters),
            language,
        ],
        sort_keys=True,
        ensure_ascii=False,
    )
    return "answer:" + hashlib.sha256(material.encode()).hexdigest()


class CorpusStore(Protocol):
    def snapshot(self) -> Corpus: ...


class ConversationStore(Protocol):
    def context(
        self, user: UUID, conversation: UUID | None, limit: int
    ) -> tuple[int, tuple[str, ...]]: ...
    def append(
        self,
        user: UUID,
        conversation: UUID | None,
        expected_turn: int,
        revision: str,
        question: str,
        result: Answer,
    ) -> tuple[UUID, UUID] | None: ...


class AnswerCache(Protocol):
    async def get(self, key: str) -> Answer | None: ...
    async def set(self, key: str, answer: Answer, ttl: int) -> None: ...


@dataclass(frozen=True)
class ChatInput:
    user: UUID
    question: str
    conversation: UUID | None
    language: Language | None
    filters: SearchFilters


@dataclass(frozen=True)
class ChatOutput:
    conversation_id: UUID
    message_id: UUID
    result: Answer
    cached: bool
    elapsed_ms: float


class Chat:
    def __init__(
        self,
        corpus: CorpusStore,
        conversations: ConversationStore,
        cache: AnswerCache,
        workflow: Workflow,
        settings: Settings,
    ):
        self.corpus = corpus
        self.conversations = conversations
        self.cache = cache
        self.workflow = workflow
        self.settings = settings
        self._slots = asyncio.Semaphore(settings.ai_concurrency)
        self._config = settings.model_dump(
            include={
                "embedding",
                "retrieval_mode",
                "candidates",
                "top_k",
                "dense_threshold",
                "reranker_threshold",
                "llm_provider",
                "llm_model",
                "generation_attempts",
                "reranker_fallback",
                "reranker_timeout",
            }
        )
        self._config.update(
            {
                "embedding_space": workflow.retriever.embedding.space,
                "prompt": PROMPT_VERSION,
                "context": CONTEXT_VERSION,
                "verify": VERIFY_VERSION,
            }
        )

    async def execute(self, request: ChatInput, progress: Progress | None = None) -> ChatOutput:
        start = perf_counter()
        turn, history = await asyncio.to_thread(
            self.conversations.context,
            request.user,
            request.conversation,
            self.settings.history_turns,
        )
        for _ in range(2):
            corpus = await asyncio.to_thread(self.corpus.snapshot)
            key = cache_key(
                request.user,
                request.question,
                history,
                corpus.revision,
                self._config,
                request.filters,
                request.language,
            )
            result = await self.cache.get(key) if self.settings.cache_ttl else None
            cached = result is not None
            if result is None:
                result = await self._generate(request, corpus, history, progress)
            persisted = await asyncio.to_thread(
                self.conversations.append,
                request.user,
                request.conversation,
                turn,
                corpus.revision,
                request.question,
                result,
            )
            if persisted is None:
                continue
            if (
                not cached
                and self.settings.cache_ttl
                and result.status == "answered"
                and not result.retrieval_fallback
            ):
                await self.cache.set(key, result, self.settings.cache_ttl)
            elapsed = (perf_counter() - start) * 1000
            logger.info(
                "chat_completed", extra={"cache_hit": cached, "duration_ms": round(elapsed, 2)}
            )
            return ChatOutput(*persisted, result, cached, elapsed)
        raise Conflict("University sources changed while answering. Send your question again.")

    async def _generate(
        self,
        request: ChatInput,
        corpus: Corpus,
        history: tuple[str, ...],
        progress: Progress | None,
    ) -> Answer:
        try:
            await asyncio.wait_for(self._slots.acquire(), timeout=8)
        except TimeoutError as exc:
            raise Unavailable("The answer service is busy. Please try again.") from exc
        try:
            return await self.workflow.run(
                request.question,
                corpus,
                request.filters,
                self.settings.retrieval_mode,
                language=request.language,
                history=history,
                progress=progress,
            )
        finally:
            self._slots.release()
