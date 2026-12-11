import pytest
from pydantic import ValidationError

from campus_copilot.ai.evaluation.judges import RubricVerdict


def test_judge_rejects_inconsistent_support_measurement() -> None:
    with pytest.raises(ValidationError, match="Support flag conflicts"):
        RubricVerdict.model_validate({"correct": True, "supported": True, "unsupported_claims": 1})
    valid = RubricVerdict.model_validate(
        {"correct": False, "supported": True, "unsupported_claims": 0}
    )
    assert valid.unsupported_claims == 0


async def test_generation_benchmark_uses_workflow_retrieval() -> None:
    from uuid import uuid4

    from conftest import FakeModel

    from campus_copilot.ai.evaluation.dataset import Anchor, Case
    from campus_copilot.ai.evaluation.runner import VARIANTS, _case
    from campus_copilot.ai.workflow import Workflow
    from campus_copilot.domain.models import Corpus, Evidence, SearchResult

    passage = Evidence(
        chunk_id=uuid4(),
        version_id=uuid4(),
        document_id=uuid4(),
        title="Credits",
        source="sample:credits",
        category="regulation",
        language="en",
        section="Degree",
        text="A standard semester requires 30 credits.",
    )

    class RecordingRetriever:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def retrieve(self, query: str, *args: object) -> SearchResult:
            self.queries.append(query)
            if "Previous topic:" in query:
                return SearchResult(())
            return SearchResult((passage,))

    case = Case(
        id="follow-up",
        language="en",
        category="regulation",
        difficulty="basic",
        question="And how many credits?",
        reference=passage.text,
        answerable=True,
        evidence=[Anchor(source="sample:credits", section="Degree", contains="30 credits")],
        key_facts=[["30 credits"]],
        history=["How does the degree work?"],
        smoke=True,
        provenance="synthetic unit test",
    )
    retriever = RecordingRetriever()
    workflow = Workflow(retriever, FakeModel(), attempts=2)
    row, answer, evidence = await _case(
        case,
        next(variant for variant in VARIANTS if variant.generate),
        Corpus("1", (passage,), ()),
        retriever,
        workflow,
        generate=True,
    )
    assert row["retrieval_metrics"]["recall"] == 0
    assert row["generation_metrics"]["citation_validity"] == 1
    assert answer is not None and answer.status == "answered"
    assert evidence == (passage,)
    assert retriever.queries[1] == "And how many credits?\nHow many credits are required?"
