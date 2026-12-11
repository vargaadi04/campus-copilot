import math
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from campus_copilot.domain.models import Unavailable

MODEL_SPECS = {
    "e5": (
        "intfloat/multilingual-e5-small",
        "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        512,
    ),
    "minilm": (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "e8f8c211226b894fcb81acc59f3b34ba3efd5f42",
        128,
    ),
}
RERANKER = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RERANKER_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


class SentenceEmbedding:
    dimension = 384

    def __init__(self, key: str, cache: Path, device: str, batch: int, threads: int):
        self.name, self.revision, self.limit = MODEL_SPECS[key]
        self.space = f"{key}_{self.revision[:10]}"
        self.key = key
        self.cache = cache
        self.device = device
        self.batch = batch
        self.threads = threads
        self._model: Any = None
        self._lock = threading.RLock()

    def load(self) -> Any:
        with self._lock:
            if self._model is None:
                import torch
                from sentence_transformers import SentenceTransformer

                torch.set_num_threads(self.threads)
                try:
                    model = SentenceTransformer(
                        self.name,
                        revision=self.revision,
                        device=self.device,
                        cache_folder=str(self.cache),
                        trust_remote_code=False,
                        model_kwargs={"use_safetensors": True},
                    )
                except (OSError, RuntimeError, ValueError) as exc:
                    raise Unavailable("Embedding model could not be initialized") from exc
                if model.get_embedding_dimension() != self.dimension:
                    raise Unavailable("Embedding model dimension disagrees with configuration")
                model.max_seq_length = self.limit
                self._model = model
            return self._model

    def fits(self, text: str) -> bool:
        prefix = "passage: " if self.key == "e5" else ""
        return len(self.load().tokenizer.encode(prefix + text, verbose=False)) <= self.limit

    def _encode(self, texts: Sequence[str], prefix: str) -> list[list[float]]:
        augmented = [prefix + text for text in texts]
        with self._lock:
            model = self.load()
            if any(
                len(model.tokenizer.encode(text, verbose=False)) > self.limit for text in augmented
            ):
                raise ValueError("Text exceeds the embedding model's token limit")
            try:
                vectors = model.encode(
                    augmented,
                    normalize_embeddings=True,
                    batch_size=self.batch,
                    show_progress_bar=False,
                ).tolist()
            except (OSError, RuntimeError, ValueError) as exc:
                raise Unavailable("Embedding inference failed") from exc
        return vectors

    def query(self, text: str) -> list[float]:
        return self._encode([text], "query: " if self.key == "e5" else "")[0]

    def passages(self, texts: Sequence[str]) -> list[list[float]]:
        return self._encode(texts, "passage: " if self.key == "e5" else "")


class SentenceReranker:
    def __init__(self, cache: Path, device: str, batch: int, threads: int):
        self.cache = cache
        self.device = device
        self.batch = batch
        self.threads = threads
        self._model: Any = None
        self._lock = threading.RLock()

    def load(self) -> Any:
        with self._lock:
            if self._model is None:
                import torch
                from sentence_transformers import CrossEncoder

                torch.set_num_threads(self.threads)
                self._model = CrossEncoder(
                    RERANKER,
                    revision=RERANKER_REVISION,
                    device=self.device,
                    cache_folder=str(self.cache),
                    max_length=512,
                    trust_remote_code=False,
                    model_kwargs={"use_safetensors": True},
                )
            return self._model

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        with self._lock:
            scores = self.load().predict(
                [(query, text) for text in texts],
                batch_size=self.batch,
                show_progress_bar=False,
            )
        result = [float(score) for score in scores]
        if len(result) != len(texts) or not all(math.isfinite(score) for score in result):
            raise Unavailable("Cross-encoder returned invalid scores")
        return result
