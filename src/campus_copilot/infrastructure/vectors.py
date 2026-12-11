import threading
from collections.abc import Sequence
from uuid import UUID, uuid5

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from campus_copilot.domain.models import Corpus, Evidence, SearchFilters, Unavailable


class QdrantIndex:
    def __init__(self, client: QdrantClient, name: str, dimension: int):
        self.client = client
        self.name = name
        self.dimension = dimension
        self._initialized = False
        self._lock = threading.Lock()

    def ensure(self) -> None:
        with self._lock:
            if self._initialized:
                return
            if not self.client.collection_exists(self.name):
                try:
                    self.client.create_collection(
                        self.name,
                        vectors_config=models.VectorParams(
                            size=self.dimension,
                            distance=models.Distance.COSINE,
                        ),
                    )
                except Exception:
                    if not self.client.collection_exists(self.name):
                        raise
            params = self.client.get_collection(self.name).config.params.vectors
            if not isinstance(params, models.VectorParams) or (
                params.size != self.dimension or params.distance != models.Distance.COSINE
            ):
                raise ValueError(
                    "Qdrant vector shape or distance differs from the model configuration"
                )
            self._initialized = True

    def write(self, partition: str, chunks: Sequence[Evidence], vectors: list[list[float]]) -> None:
        self.ensure()
        points = [
            models.PointStruct(
                id=str(uuid5(chunk.chunk_id, partition)),
                vector=vector,
                payload={
                    "chunk_id": str(chunk.chunk_id),
                    "partition": partition,
                    "category": chunk.category,
                    "language": chunk.language,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        for offset in range(0, len(points), 128):
            self.client.upsert(self.name, points[offset : offset + 128], wait=True)

    def search(
        self,
        vector: list[float],
        corpus: Corpus,
        filters: SearchFilters,
        limit: int,
        threshold: float | None,
    ) -> list[UUID]:
        if not corpus.partitions:
            return []
        try:
            self.ensure()
            conditions: list[models.Condition] = [
                models.FieldCondition(
                    key="partition", match=models.MatchAny(any=list(corpus.partitions))
                ),
            ]
            for key in ("category", "language"):
                if value := getattr(filters, key):
                    conditions.append(
                        models.FieldCondition(key=key, match=models.MatchValue(value=value))
                    )
            result = self.client.query_points(
                self.name,
                query=vector,
                query_filter=models.Filter(must=conditions),
                limit=limit,
                score_threshold=threshold,
                with_payload=["chunk_id"],
            )
        except ApiException as exc:
            raise Unavailable("Vector retrieval is temporarily unavailable") from exc
        return [UUID(str(point.payload["chunk_id"])) for point in result.points if point.payload]

    def delete(self, partition: str) -> None:
        if self.client.collection_exists(self.name):
            self.client.delete(
                self.name,
                wait=True,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="partition", match=models.MatchValue(value=partition)
                            )
                        ]
                    )
                ),
            )
