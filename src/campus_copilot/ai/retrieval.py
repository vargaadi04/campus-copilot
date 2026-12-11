import asyncio
import logging
import re
import threading
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from time import perf_counter
from uuid import UUID

from rank_bm25 import BM25Okapi

from campus_copilot.domain.models import (
    Corpus,
    Evidence,
    RetrievalMode,
    SearchFilters,
    SearchResult,
    Unavailable,
)
from campus_copilot.domain.ports import CrossEncoder, EmbeddingModel, VectorIndex

logger = logging.getLogger(__name__)
TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


def tokens(text: str) -> list[str]:
    return TOKEN.findall(unicodedata.normalize("NFC", text).casefold())


def rrf(rankings: Sequence[Sequence[UUID]], offset: int = 60) -> list[UUID]:
    scores: dict[UUID, float] = defaultdict(float)
    for ranking in rankings:
        for index, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (offset + index)
    return sorted(scores, key=lambda key: (-scores[key], key.hex))


class LexicalIndex:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._revision: str | None = None
        self._index: BM25Okapi | None = None
        self._rows: tuple[Evidence, ...] = ()
        self._vocabulary: list[set[str]] = []

    def search(self, query: str, corpus: Corpus, filters: SearchFilters, limit: int) -> list[UUID]:
        terms = tokens(query)
        if not terms or not corpus.chunks:
            return []
        with self._lock:
            if self._revision != corpus.revision:
                self._rows = corpus.chunks
                words = [
                    tokens(f"{row.title} {row.section or ''} {row.text}") for row in self._rows
                ]
                self._index = BM25Okapi(words) if any(words) else None
                self._vocabulary = [set(row) for row in words]
                self._revision = corpus.revision
            if self._index is None:
                return []
            scores = self._index.get_scores(terms)
            unique = set(terms)
            hits = [
                (row.chunk_id, float(score))
                for row, score, vocabulary in zip(self._rows, scores, self._vocabulary, strict=True)
                if unique.intersection(vocabulary) and matches(row, filters)
            ]
        return [key for key, _ in sorted(hits, key=lambda hit: (-hit[1], hit[0].hex))[:limit]]


def matches(chunk: Evidence, filters: SearchFilters) -> bool:
    return (filters.category is None or filters.category == chunk.category) and (
        filters.language is None or filters.language == chunk.language
    )


class Retriever:
    def __init__(
        self,
        embedding: EmbeddingModel,
        index: VectorIndex,
        reranker: CrossEncoder,
        *,
        candidates: int,
        top_k: int,
        dense_threshold: float | None = None,
        reranker_threshold: float | None = None,
        reranker_timeout: float = 20,
        fallback: bool = True,
    ):
        self.embedding = embedding
        self.index = index
        self.reranker = reranker
        self.candidates = candidates
        self.top_k = top_k
        self.dense_threshold = dense_threshold
        self.reranker_threshold = reranker_threshold
        self.reranker_timeout = reranker_timeout
        self.fallback = fallback
        self.lexical = LexicalIndex()
        self._rerank_slot = asyncio.Semaphore(1)

    def _dense(self, query: str, corpus: Corpus, filters: SearchFilters) -> list[UUID]:
        try:
            vector = self.embedding.query(query)
        except ValueError:
            words = query.split()
            while len(words) > 1:
                words = words[: max(1, len(words) * 3 // 4)]
                try:
                    vector = self.embedding.query(" ".join(words))
                    logger.info("embedding_query_shortened", extra={"model": self.embedding.name})
                    break
                except ValueError:
                    continue
            else:
                return []
        return self.index.search(vector, corpus, filters, self.candidates, self.dense_threshold)

    async def retrieve(
        self,
        query: str,
        corpus: Corpus,
        filters: SearchFilters,
        mode: RetrievalMode,
    ) -> SearchResult:
        started = perf_counter()
        if not corpus.chunks:
            return SearchResult(())
        if mode == "semantic":
            ranked = await asyncio.to_thread(self._dense, query, corpus, filters)
        elif mode == "bm25":
            ranked = await asyncio.to_thread(
                self.lexical.search, query, corpus, filters, self.candidates
            )
        else:
            dense, lexical = await asyncio.gather(
                asyncio.to_thread(self._dense, query, corpus, filters),
                asyncio.to_thread(self.lexical.search, query, corpus, filters, self.candidates),
            )
            ranked = rrf([dense, lexical])
        by_id = {row.chunk_id: row for row in corpus.chunks}
        candidates = [
            by_id[key] for key in ranked if key in by_id and matches(by_id[key], filters)
        ][: self.candidates]
        retrieval_ms = (perf_counter() - started) * 1000
        if mode != "hybrid_rerank" or not candidates:
            return SearchResult(tuple(candidates[: self.top_k]), retrieval_ms)
        return await self._rerank(query, candidates, retrieval_ms)

    async def _rerank(
        self,
        query: str,
        candidates: list[Evidence],
        retrieval_ms: float,
    ) -> SearchResult:
        started = perf_counter()
        try:
            async with asyncio.timeout(self.reranker_timeout):
                await self._rerank_slot.acquire()
                task = asyncio.create_task(
                    asyncio.to_thread(
                        self.reranker.score,
                        query,
                        [f"{row.section or row.title}\n{row.text}" for row in candidates],
                    )
                )
                task.add_done_callback(self._release_reranker)
                scores = await asyncio.shield(task)
            pairs = sorted(zip(scores, candidates, strict=True), key=lambda pair: -pair[0])
            hits = tuple(
                row
                for score, row in pairs
                if self.reranker_threshold is None or score >= self.reranker_threshold
            )[: self.top_k]
            reason = None
        except (TimeoutError, RuntimeError, OSError, ValueError, Unavailable) as exc:
            if not self.fallback:
                raise Unavailable("Cross-encoder reranking failed") from exc
            reason = "reranker_timeout" if isinstance(exc, TimeoutError) else "reranker_unavailable"
            logger.warning(reason, extra={"stage": "rerank", "error_category": type(exc).__name__})
            hits = tuple(candidates[: self.top_k])
        return SearchResult(hits, retrieval_ms, (perf_counter() - started) * 1000, reason)

    def _release_reranker(self, task: asyncio.Task[list[float]]) -> None:
        self._rerank_slot.release()
        if not task.cancelled():
            task.exception()
