import asyncio

import httpx
from qdrant_client import QdrantClient

from campus_copilot.ai.retrieval import Retriever
from campus_copilot.ai.workflow import Workflow
from campus_copilot.application.auth import Auth
from campus_copilot.application.chat import Chat
from campus_copilot.application.documents import IndexDocument
from campus_copilot.core.config import Settings
from campus_copilot.domain.ports import LanguageModel
from campus_copilot.infrastructure.accounts import Accounts
from campus_copilot.infrastructure.conversations import Conversations
from campus_copilot.infrastructure.db import Database
from campus_copilot.infrastructure.documents import Documents
from campus_copilot.infrastructure.jobs import Jobs
from campus_copilot.infrastructure.llm import OllamaModel, OpenAIModel
from campus_copilot.infrastructure.models import SentenceEmbedding, SentenceReranker
from campus_copilot.infrastructure.redis_store import RedisStore
from campus_copilot.infrastructure.vectors import QdrantIndex


def embedding(settings: Settings) -> SentenceEmbedding:
    return SentenceEmbedding(
        settings.embedding,
        settings.hf_cache,
        settings.model_device,
        settings.embedding_batch,
        settings.model_threads,
    )


def reranker(settings: Settings) -> SentenceReranker:
    return SentenceReranker(
        settings.hf_cache,
        settings.model_device,
        settings.embedding_batch,
        settings.model_threads,
    )


class Runtime:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.db = Database(settings.db_url.get_secret_value())
        self.embedding = embedding(settings)
        self.reranker = reranker(settings)
        self.redis = RedisStore(settings.redis_url.get_secret_value(), settings.qdrant_prefix)
        key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
        self.vector_client = QdrantClient(url=settings.qdrant_url, api_key=key, timeout=8)
        self.index = QdrantIndex(
            self.vector_client,
            f"{settings.qdrant_prefix}_{self.embedding.space}",
            self.embedding.dimension,
        )
        self.documents = Documents(self.db.sessions, self.index.name, settings.max_corpus_chunks)
        self.jobs = Jobs(self.db.sessions, settings.job_attempts, settings.job_lease)
        self.conversations = Conversations(self.db.sessions)
        self.auth = Auth(
            Accounts(self.db.sessions),
            settings.jwt_secret.get_secret_value(),
            settings.token_minutes,
        )
        self.ollama = httpx.AsyncClient(
            base_url=settings.ollama_url,
            trust_env=False,
            limits=httpx.Limits(max_connections=8),
        )
        self.model: LanguageModel
        self.external: OpenAIModel | None = None
        if settings.llm_provider == "openai" and settings.openai_api_key:
            self.external = OpenAIModel(
                settings.openai_api_key, settings.llm_model, settings.ai_timeout
            )
            self.model = self.external
        else:
            self.model = OllamaModel(self.ollama, settings.llm_model, settings.ai_timeout)
        self.judge = OllamaModel(self.ollama, settings.judge_model, settings.ai_timeout)
        retriever = Retriever(
            self.embedding,
            self.index,
            self.reranker,
            candidates=settings.candidates,
            top_k=settings.top_k,
            dense_threshold=settings.dense_threshold,
            reranker_threshold=settings.reranker_threshold,
            reranker_timeout=settings.reranker_timeout,
            fallback=settings.reranker_fallback,
        )
        self.workflow = Workflow(retriever, self.model, settings.generation_attempts)
        self.chat = Chat(self.documents, self.conversations, self.redis, self.workflow, settings)
        self.ingest = IndexDocument(self.documents, self.embedding, self.index, settings)

    async def ready(self) -> dict[str, bool]:
        async def vector_ready() -> bool:
            await asyncio.to_thread(self.vector_client.get_collections)
            return True

        values = await asyncio.gather(
            asyncio.to_thread(self.db.ready),
            self.redis.ready(),
            vector_ready(),
            self.model.ready(),
            return_exceptions=True,
        )
        return {
            name: value is True
            for name, value in zip(("postgresql", "redis", "qdrant", "llm"), values, strict=True)
        }

    async def close(self) -> None:
        await self.redis.close()
        await self.ollama.aclose()
        if self.external is not None:
            await self.external.close()
        await asyncio.to_thread(self.vector_client.close)
        await asyncio.to_thread(self.db.close)
