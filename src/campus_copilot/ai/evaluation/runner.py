from __future__ import annotations

import asyncio
import logging
import platform
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import uuid5

import httpx
from qdrant_client import QdrantClient

from campus_copilot.ai.evaluation.dataset import Case, load_cases, load_samples
from campus_copilot.ai.evaluation.judges import RUBRIC_VERSION, assess
from campus_copilot.ai.evaluation.metrics import (
    averages,
    distribution,
    generation_metrics,
    matched,
    retrieval_metrics,
)
from campus_copilot.ai.prompts import CONTEXT_VERSION, PROMPT_VERSION, VERIFY_VERSION
from campus_copilot.ai.retrieval import Retriever
from campus_copilot.ai.workflow import Workflow, contextualize
from campus_copilot.application.documents import extract_evidence
from campus_copilot.core.config import Settings
from campus_copilot.core.runtime import Runtime, embedding
from campus_copilot.domain.models import (
    Answer,
    Corpus,
    Evidence,
    RetrievalMode,
    SearchFilters,
    Unavailable,
)
from campus_copilot.domain.operations import EvaluationProfile
from campus_copilot.domain.ports import EmbeddingModel
from campus_copilot.infrastructure.models import RERANKER, RERANKER_REVISION
from campus_copilot.infrastructure.vectors import QdrantIndex

if TYPE_CHECKING:
    from campus_copilot.ai.evaluation.ragas_metrics import RagasMetrics

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Variant:
    name: str
    embedding: str
    strategy: str
    words: int
    overlap: int
    mode: RetrievalMode
    k: int
    generate: bool = False

    @property
    def layout(self) -> tuple[str, str, int, int]:
        return self.embedding, self.strategy, self.words, self.overlap


VARIANTS = (
    Variant("e5-recursive-semantic-k5", "e5", "recursive", 72, 14, "semantic", 5),
    Variant("e5-recursive-bm25-k5", "e5", "recursive", 72, 14, "bm25", 5),
    Variant("e5-recursive-hybrid-k5", "e5", "recursive", 72, 14, "hybrid", 5),
    Variant("e5-recursive-rerank-k5", "e5", "recursive", 72, 14, "hybrid_rerank", 5),
    Variant("minilm-recursive-rerank-k5", "minilm", "recursive", 72, 14, "hybrid_rerank", 5, True),
    Variant("e5-fixed-rerank-k5", "e5", "fixed", 22, 5, "hybrid_rerank", 5),
    Variant("e5-recursive-rerank-k3", "e5", "recursive", 72, 14, "hybrid_rerank", 3),
)


def _build(
    settings: Settings,
    variant: Variant,
    encoder: EmbeddingModel,
    path: Path,
) -> tuple[Corpus, QdrantIndex]:
    rows: list[Evidence] = []
    config = settings.model_copy(
        update={
            "chunk_words": variant.words,
            "chunk_strategy": variant.strategy,
            "chunk_overlap": variant.overlap,
        }
    )
    for doc_id, upload in load_samples(settings.data_dir, include_adversarial=True):
        version = uuid5(doc_id, f"{upload.content_hash}:{variant.layout}")
        chunks, _ = extract_evidence(upload, doc_id, version, encoder, config)
        rows.extend(chunks)
    client = QdrantClient(path=str(path))
    try:
        index = QdrantIndex(client, f"benchmark_{encoder.space}", encoder.dimension)
        vectors = encoder.passages([row.text for row in rows])
        index.write("benchmark", rows, vectors)
    except Exception:
        client.close()
        raise
    return Corpus(str(variant.layout), tuple(rows), ("benchmark",)), index


async def run(
    runtime: Runtime,
    profile: EvaluationProfile,
    *,
    judge_enabled: bool = True,
    ragas_enabled: bool = False,
    retrieval_only: bool = False,
    generation_smoke: bool = False,
) -> dict:
    started = perf_counter()
    settings = runtime.settings
    cases = load_cases(settings.data_dir, smoke=profile == "smoke")
    encoders: dict[str, EmbeddingModel] = {
        key: runtime.embedding
        if key == settings.embedding
        else embedding(settings.model_copy(update={"embedding": key}))
        for key in ("e5", "minilm")
    }
    scorers = None
    if ragas_enabled and not retrieval_only:
        try:
            from campus_copilot.ai.evaluation.ragas_metrics import RagasMetrics
        except ModuleNotFoundError as exc:
            raise Unavailable("Install the evaluation extra to calculate Ragas metrics") from exc
        scorers = RagasMetrics(runtime.judge, encoders["e5"])
    if not retrieval_only and not await runtime.model.ready():
        raise Unavailable("Install the configured generation model before evaluating")
    if not retrieval_only and (judge_enabled or scorers) and not await runtime.judge.ready():
        raise Unavailable("Install the configured local judge before evaluating")
    results: list[dict] = []
    summaries: dict[str, dict] = {}
    layouts: dict[tuple[str, str, int, int], tuple[Corpus, QdrantIndex]] = {}
    with TemporaryDirectory(prefix="campus-eval-") as directory:
        try:
            for variant in VARIANTS:
                encoder = encoders[variant.embedding]
                if variant.layout not in layouts:
                    path = Path(directory) / str(len(layouts))
                    layouts[variant.layout] = await asyncio.to_thread(
                        _build, settings, variant, encoder, path
                    )
                corpus, index = layouts[variant.layout]
                if missing := [
                    f"{case.id}/{anchor.contains}"
                    for case in cases
                    for anchor in case.evidence
                    if not any(matched(row, anchor) for row in corpus.chunks)
                ]:
                    raise ValueError(
                        "Reference passage could not be resolved: " + ", ".join(missing)
                    )
                retriever = Retriever(
                    encoder,
                    index,
                    runtime.reranker,
                    candidates=12,
                    top_k=variant.k,
                    reranker_timeout=max(settings.reranker_timeout, 60),
                    fallback=False,
                )
                workflow = Workflow(retriever, runtime.model, settings.generation_attempts)
                rows = []
                answers: list[tuple[Case, Answer, tuple[Evidence, ...], dict]] = []
                for case in cases:
                    row, answer, evidence = await _case(
                        case,
                        variant,
                        corpus,
                        retriever,
                        workflow,
                        generate=variant.generate
                        and not retrieval_only
                        and (not generation_smoke or case.smoke),
                    )
                    rows.append(row)
                    if answer is not None:
                        if answer.status == "answered":
                            answers.append((case, answer, evidence, row))
                        logger.info(
                            "evaluation_generation_completed",
                            extra={
                                "operation": case.id,
                                "status": row["response"]["status"],
                                "duration_ms": row.get("end_to_end_ms"),
                            },
                        )
                # Finish generator calls before switching Ollama to the judge model.
                for case, answer, evidence, row in answers:
                    await _score(case, answer, evidence, row, runtime, judge_enabled, scorers)
                    logger.info("evaluation_scoring_completed", extra={"operation": case.id})
                summaries[variant.name] = _summary(variant, encoder, len(corpus.chunks), rows)
                results.extend(rows)
                logger.info("evaluation_configuration_completed", extra={"operation": variant.name})
        finally:
            for _, index in layouts.values():
                await asyncio.to_thread(index.client.close)
    summary = {
        "profile": profile,
        "cases": len(cases),
        "answerable_cases": sum(case.answerable for case in cases),
        "languages": dict(Counter(case.language for case in cases)),
        "dataset": "49 agent-authored cases referencing 13 original synthetic sources. No human review.",
        "generated_at": datetime.now(UTC).isoformat(),
        "host": {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "model_device": settings.model_device,
            "model_threads": settings.model_threads,
        },
        "provider": settings.llm_provider,
        "model": runtime.model.model,
        "judge_model": runtime.judge.model,
        "ollama": await _model_metadata(runtime) if not retrieval_only else None,
        "judge_enabled": judge_enabled and not retrieval_only,
        "ragas_enabled": scorers is not None,
        "generation_sample": "none"
        if retrieval_only
        else ("smoke" if generation_smoke or profile == "smoke" else "full"),
        "generator_prompt": PROMPT_VERSION,
        "verifier_prompt": VERIFY_VERSION,
        "judge_prompt": RUBRIC_VERSION,
        "judge_scope": "answered",
        "generation_retrieval": "live_workflow",
        "scoring_order": "after_generation",
        "context_prompt": CONTEXT_VERSION,
        "reranker": RERANKER,
        "reranker_revision": RERANKER_REVISION,
        "evaluation_ms": round((perf_counter() - started) * 1000, 3),
        "external_api_cost": None,
        "cache_hit_rate": None,
        "configurations": summaries,
    }
    return {"summary": summary, "cases": results}


async def _model_metadata(runtime: Runtime) -> dict:
    wanted = {runtime.model.model, runtime.judge.model}
    metadata: dict = {"version": None, "models": {}}
    try:
        version = await runtime.ollama.get("/api/version", timeout=3)
        version.raise_for_status()
        metadata["version"] = version.json().get("version")
        tags = await runtime.ollama.get("/api/tags", timeout=3)
        tags.raise_for_status()
        metadata["models"] = {
            model["name"]: model["digest"]
            for model in tags.json().get("models", [])
            if model.get("name") in wanted
        }
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        logger.warning("evaluation_model_metadata_unavailable")
    return metadata


async def _case(
    case: Case,
    variant: Variant,
    corpus: Corpus,
    retriever: Retriever,
    workflow: Workflow,
    *,
    generate: bool,
) -> tuple[dict, Answer | None, tuple[Evidence, ...]]:
    query = contextualize(case.question, case.history)
    row: dict = {"configuration": variant.name, "case_id": case.id, "errors": {}}
    try:
        found = await retriever.retrieve(query, corpus, SearchFilters(), variant.mode)
    except (Unavailable, RuntimeError, OSError, ValueError) as exc:
        row["errors"]["retrieval"] = type(exc).__name__
        return row, None, ()
    row.update(
        {
            "retrieved_ids": [str(item.chunk_id) for item in found.evidence],
            "retrieved_sources": [item.source for item in found.evidence],
            "retrieval_ms": found.retrieval_ms,
            "reranking_ms": found.reranking_ms,
        }
    )
    if case.answerable and case.evidence:
        row["retrieval_metrics"] = retrieval_metrics(found.evidence, case.evidence, variant.k)
    if not generate:
        return row, None, ()
    started = perf_counter()
    try:
        response, evidence = await workflow.run_with_evidence(
            case.question,
            corpus,
            SearchFilters(),
            variant.mode,
            history=case.history,
            language=case.language,
        )
    except (Unavailable, RuntimeError, OSError, ValueError) as exc:
        row["errors"]["generation"] = type(exc).__name__
        return row, None, ()
    row.update(
        {
            "response": response.model_dump(mode="json"),
            "generation_ms": response.timings_ms["generation"],
            "end_to_end_ms": (perf_counter() - started) * 1000,
            "generation_evidence_ids": [str(item.chunk_id) for item in evidence],
            "generation_metrics": generation_metrics(case, response, evidence),
        }
    )
    if response.status == "generation_failed":
        row["errors"]["generation"] = "provider_unavailable"
    return row, response, evidence


async def _score(
    case: Case,
    response: Answer,
    evidence: tuple[Evidence, ...],
    row: dict,
    runtime: Runtime,
    judge_enabled: bool,
    scorers: RagasMetrics | None,
) -> None:
    if judge_enabled:
        try:
            row["judge"] = (await assess(runtime.judge, case, response)).model_dump()
        except Exception as exc:
            row["errors"]["judge"] = type(exc).__name__
    if scorers is not None:
        query = contextualize(case.question, case.history)
        passages = [item.text[:1800] for item in evidence]
        values, errors = await scorers.score(query, case.reference, response.answer, passages)
        row["ragas"] = values
        row["errors"].update({f"ragas_{key}": value for key, value in errors.items()})


def _summary(variant: Variant, encoder: EmbeddingModel, size: int, rows: list[dict]) -> dict:
    return {
        "mode": variant.mode,
        "embedding": encoder.name,
        "embedding_revision": encoder.revision,
        "dimensions": encoder.dimension,
        "chunk_strategy": variant.strategy,
        "chunk_words": variant.words,
        "overlap": variant.overlap,
        "candidates": 12,
        "k": variant.k,
        "corpus_chunks": size,
        "retrieval": averages(
            [row["retrieval_metrics"] for row in rows if "retrieval_metrics" in row]
        ),
        "generation": averages(
            [row["generation_metrics"] for row in rows if "generation_metrics" in row]
        ),
        "judge": averages([row["judge"] for row in rows if "judge" in row]),
        "ragas": averages([row["ragas"] for row in rows if "ragas" in row]),
        "latency_ms": {
            key: distribution([row[key] for row in rows if isinstance(row.get(key), (int, float))])
            for key in ("retrieval_ms", "reranking_ms", "generation_ms", "end_to_end_ms")
        },
        "usage": {
            kind: distribution(
                [
                    row["response"]["usage"][kind]
                    for row in rows
                    if row.get("response", {}).get("usage", {}).get(kind) is not None
                ]
            )
            for kind in ("input_tokens", "output_tokens")
        },
        "failures": dict(Counter(key for row in rows for key in row["errors"])),
    }
