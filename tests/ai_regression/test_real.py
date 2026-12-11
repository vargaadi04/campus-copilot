import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from campus_copilot.ai.evaluation.runner import VARIANTS, _build, run
from campus_copilot.core.config import Settings
from campus_copilot.core.runtime import Runtime, embedding
from campus_copilot.domain.models import SearchFilters

pytestmark = pytest.mark.real_model


@pytest.fixture
async def models():
    if os.environ.get("CAMPUS_RUN_REAL_MODELS") != "1":
        pytest.skip("Set CAMPUS_RUN_REAL_MODELS=1 and initialize the local models")
    runtime = Runtime(Settings())
    try:
        assert await runtime.model.ready(), "Configured Ollama generator must be installed"
        yield runtime
    finally:
        await runtime.close()


def test_both_multilingual_embedding_models_and_cross_encoder(models: Runtime) -> None:
    for key in ("e5", "minilm"):
        encoder = embedding(models.settings.model_copy(update={"embedding": key}))
        hu = encoder.query("Mikor van a vizsga?")
        en = encoder.query("When is the examination?")
        assert len(hu) == len(en) == 384
        assert sum(value * value for value in hu) == pytest.approx(1.0, abs=1e-4)
        assert hu != en
    scores = models.reranker.score(
        "Mikor van a vizsga?", ["A vizsga holnap van.", "Nyitva van a könyvtár."]
    )
    assert scores[0] > scores[1]


async def test_real_bilingual_generation_and_abstention(models: Runtime) -> None:
    variant = next(variant for variant in VARIANTS if variant.generate)
    with TemporaryDirectory() as directory:
        corpus, index = _build(models.settings, variant, models.embedding, Path(directory))
        try:
            models.workflow.retriever.index = index
            for question, language, key_fact, expected_source in (
                (
                    "How many credits does a full-time bachelor's student normally register for in a semester?",
                    "en",
                    "30 credits",
                    "sample:academic-en",
                ),
                ("Mikor zárul a tárgyfelvételi időszak?", "hu", "16:00", "sample:academic-hu"),
            ):
                candidate = await models.workflow.retriever.retrieve(
                    question, corpus, SearchFilters(), "semantic"
                )
                assert candidate.evidence and expected_source in {
                    row.source for row in candidate.evidence
                }
                response = await models.workflow.run(
                    question, corpus, SearchFilters(), "hybrid_rerank", language=language
                )
                assert response.structured_valid is True
                assert response.status == "answered", response
                assert key_fact in response.answer
                assert response.language == language
                assert any(cite.source == expected_source for cite in response.citations)
            follow_up = await models.workflow.run(
                "And with academic adviser approval?",
                corpus,
                SearchFilters(category="regulation"),
                "hybrid_rerank",
                language="en",
                history=(
                    "How many credits does a full-time bachelor's student normally register for in a semester?",
                ),
            )
            assert follow_up.status == "answered", follow_up
            assert "36 credits" in follow_up.answer
            assert "contextualizing" in follow_up.timings_ms
            assert any(cite.source == "sample:academic-en" for cite in follow_up.citations)
            response = await models.workflow.run(
                "What is the university's discount when buying a new graphics card?",
                corpus,
                SearchFilters(),
                "hybrid_rerank",
                language="en",
            )
            assert response.status == "insufficient_evidence" and not response.citations
        finally:
            index.client.close()


async def test_real_retrieval_benchmark_completes(models: Runtime) -> None:
    result = await run(models, "smoke", retrieval_only=True)
    assert len(result["summary"]["configurations"]) == 7
    assert all(not row["errors"] for row in result["cases"])
    selection = result["summary"]["configurations"]["minilm-recursive-rerank-k5"]
    assert selection["retrieval"]["recall"]["mean"] >= 0.8
