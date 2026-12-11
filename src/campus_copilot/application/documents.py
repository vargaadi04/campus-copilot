from typing import Protocol
from uuid import UUID, uuid5

from campus_copilot.ai.ingestion import chunk, detect, parse
from campus_copilot.core.config import Settings
from campus_copilot.domain.models import Evidence, Language
from campus_copilot.domain.operations import Lease, Upload
from campus_copilot.domain.ports import EmbeddingModel, VectorIndex


class IngestionStore(Protocol):
    def ingestion_data(self, lease: Lease) -> tuple[UUID, Upload]: ...
    def record_stage(self, lease: Lease) -> bool: ...
    def activate(
        self,
        lease: Lease,
        evidence: list[Evidence],
        language: Language,
        profile: dict,
    ) -> bool: ...


def extract_evidence(
    upload: Upload,
    doc_id: UUID,
    version_id: UUID,
    embedding: EmbeddingModel,
    settings: Settings,
) -> tuple[list[Evidence], Language]:
    sections = parse(upload.content, upload.format, settings.max_pdf_pages, settings.max_text_chars)
    language = upload.language or detect(" ".join(part.text for part in sections)[:8000])
    passages = chunk(
        sections,
        strategy=settings.chunk_strategy,
        size=settings.chunk_words,
        overlap=settings.chunk_overlap,
        fits=embedding.fits,
        limit=settings.max_chunks,
    )
    return [
        Evidence(
            chunk_id=uuid5(version_id, str(index)),
            document_id=doc_id,
            version_id=version_id,
            title=upload.title,
            source=upload.source,
            section=part.heading,
            page=part.page,
            language=upload.language or detect(part.text, language),
            category=upload.category,
            published=upload.published,
            effective=upload.effective,
            text=part.text,
        )
        for index, part in enumerate(passages)
    ], language


class IndexDocument:
    def __init__(
        self,
        store: IngestionStore,
        embedding: EmbeddingModel,
        index: VectorIndex,
        settings: Settings,
    ):
        self.store = store
        self.embedding = embedding
        self.index = index
        self.settings = settings

    def execute(self, lease: Lease) -> bool:
        doc_id, upload = self.store.ingestion_data(lease)
        rows, language = extract_evidence(
            upload, doc_id, lease.resource, self.embedding, self.settings
        )
        vectors = self.embedding.passages([row.text for row in rows])
        if not self.store.record_stage(lease):
            return False
        self.index.write(lease.partition, rows, vectors)
        return self.store.activate(
            lease,
            rows,
            language,
            {
                "embedding": self.embedding.name,
                "revision": self.embedding.revision,
                "dimensions": self.embedding.dimension,
                "strategy": self.settings.chunk_strategy,
                "words": self.settings.chunk_words,
                "overlap": self.settings.chunk_overlap,
                "requested_language": upload.language,
            },
        )
