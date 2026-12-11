import json
from datetime import date
from pathlib import Path
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import Field, TypeAdapter

from campus_copilot.ai.ingestion import digest
from campus_copilot.domain.models import Language, StrictModel
from campus_copilot.domain.operations import Upload


class Sample(StrictModel):
    file: str
    source: str
    title: str
    category: str
    language: Language
    published: date | None = None
    effective: date | None = None


class Anchor(StrictModel):
    source: str
    section: str
    contains: str
    grade: int = Field(1, ge=1, le=3)


class Case(StrictModel):
    id: str
    language: Language
    category: str
    difficulty: str
    question: str
    reference: str
    answerable: bool
    evidence: list[Anchor]
    key_facts: list[list[str]]
    history: list[str]
    smoke: bool
    provenance: str


def load_cases(base: Path, *, smoke: bool = False) -> list[Case]:
    path = base / "evaluation" / "reference.json"
    cases = TypeAdapter(list[Case]).validate_json(path.read_bytes())
    if len(cases) != len({row.id for row in cases}):
        raise ValueError("Reference case identifiers must be unique")
    return [case for case in cases if case.smoke or not smoke]


def load_samples(base: Path, include_adversarial: bool = False) -> list[tuple[UUID, Upload]]:
    result = []
    directories = ("samples", "fixtures") if include_adversarial else ("samples",)
    for name in directories:
        folder = base / name
        samples = TypeAdapter(list[Sample]).validate_python(
            json.loads((folder / "manifest.json").read_text())
        )
        for sample in samples:
            if Path(sample.file).name != sample.file:
                raise ValueError("Manifest files must reside in the selected sample directory")
            path = folder / sample.file
            raw = path.read_bytes()
            result.append(
                (
                    uuid5(NAMESPACE_URL, sample.source),
                    Upload(
                        sample.source,
                        sample.title,
                        sample.category,
                        path.suffix[1:],
                        raw,
                        digest(raw),
                        sample.language,
                        sample.published,
                        sample.effective,
                    ),
                )
            )
    return result
