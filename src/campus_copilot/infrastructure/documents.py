import threading
from collections.abc import Sequence
from datetime import timedelta
from typing import cast
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from campus_copilot.domain.models import (
    Conflict,
    Corpus,
    Evidence,
    InvalidDocument,
    Language,
    Missing,
)
from campus_copilot.domain.operations import Ingestion, Lease, Upload
from campus_copilot.infrastructure.schema import (
    Chunk,
    CorpusState,
    Document,
    Job,
    VectorStage,
    Version,
    utcnow,
)


class Documents:
    def __init__(self, sessions: sessionmaker[Session], collection: str, max_corpus_chunks: int):
        self.sessions = sessions
        self.collection = collection
        self.max_corpus_chunks = max_corpus_chunks
        self._lock = threading.Lock()
        self._snapshot: Corpus | None = None

    def revision(self) -> str:
        with self.sessions() as session:
            return str(session.get_one(CorpusState, 1).revision)

    def snapshot(self) -> Corpus:
        with self._lock, self.sessions() as session, session.begin():
            # A shared row lock makes revision, active versions and chunk rows one snapshot.
            state = session.scalars(
                select(CorpusState).where(CorpusState.id == 1).with_for_update(read=True)
            ).one()
            revision = str(state.revision)
            if self._snapshot is not None and self._snapshot.revision == revision:
                return self._snapshot
            result = session.execute(
                select(Chunk, Version, Document.source)
                .join(Version, Chunk.version_id == Version.id)
                .join(Document, Document.active_id == Version.id)
                .where(Document.deleted.is_(None))
                .order_by(Chunk.id)
            )
            chunks: list[Evidence] = []
            partitions: set[str] = set()
            for chunk, version, source in result:
                chunks.append(
                    Evidence(
                        chunk_id=chunk.id,
                        document_id=version.document_id,
                        version_id=version.id,
                        title=version.title,
                        category=version.category,
                        source=source,
                        language=cast(Language, chunk.language),
                        page=chunk.page,
                        section=chunk.section,
                        published=version.published,
                        effective=version.effective,
                        text=chunk.text,
                    )
                )
                if version.partition and version.collection == self.collection:
                    partitions.add(version.partition)
            self._snapshot = Corpus(revision, tuple(chunks), tuple(sorted(partitions)))
            return self._snapshot

    def stage(
        self,
        principal: UUID,
        upload: Upload | None,
        document_id: UUID | None = None,
        *,
        force: bool = False,
    ) -> Ingestion:
        try:
            with self.sessions.begin() as session:
                document: Document | None
                if document_id is not None:
                    document = self._get_document(session, document_id, lock=True)
                elif upload is not None:
                    document = session.scalar(
                        select(Document).where(Document.source == upload.source).with_for_update()
                    )
                    if document is None:
                        document = Document(source=upload.source, uploader=principal)
                        session.add(document)
                        session.flush()
                    elif document.deleted is not None:
                        # Reusing a retired source preserves identity and historical citations.
                        document.deleted = None
                else:
                    raise InvalidDocument("Document upload data is required")
                latest = self._latest(session, document.id)
                active = session.get(Version, document.active_id) if document.active_id else None
                if upload is None:
                    current = active or latest
                    if current is None:
                        raise Conflict("Document has no version to re-index")
                    upload = Upload(
                        document.source,
                        current.title,
                        current.category,
                        current.format,
                        current.raw,
                        current.content_hash,
                        cast(Language | None, current.language),
                        current.published,
                        current.effective,
                    )
                elif upload.source != document.source:
                    raise Conflict("A document's source identifier cannot change")
                if latest and latest.state in {"pending", "processing"}:
                    if not force and self._same(latest, upload):
                        return self._ingestion(session, latest, duplicate=True)
                    raise Conflict("A document version is already being processed")
                if not force and active and self._same(active, upload):
                    return self._ingestion(session, active, duplicate=True)
                if document_id is None and active:
                    raise Conflict("This source already exists. Update the existing document.")
                version = Version(
                    document_id=document.id,
                    ordinal=(latest.ordinal if latest else 0) + 1,
                    title=upload.title,
                    format=upload.format,
                    category=upload.category,
                    language=upload.language,
                    published=upload.published,
                    effective=upload.effective,
                    raw=upload.content,
                    content_hash=upload.content_hash,
                )
                session.add(version)
                session.flush()
                session.add(Job(version_id=version.id, kind="ingestion"))
                session.flush()
                return self._ingestion(session, version)
        except IntegrityError as exc:
            raise Conflict("Another upload created this document. Retry the request.") from exc

    @staticmethod
    def _same(version: Version, upload: Upload) -> bool:
        return (
            version.content_hash == upload.content_hash
            and version.format == upload.format
            and version.title == upload.title
            and version.category == upload.category
            and (version.profile or {}).get("requested_language", version.language)
            == upload.language
            and version.published == upload.published
            and version.effective == upload.effective
        )

    @staticmethod
    def _latest(session: Session, document_id: UUID) -> Version | None:
        return session.scalar(
            select(Version)
            .where(Version.document_id == document_id)
            .order_by(Version.ordinal.desc())
            .limit(1)
        )

    @staticmethod
    def _get_document(session: Session, doc_id: UUID, *, lock: bool = False) -> Document:
        row = session.get(Document, doc_id, with_for_update=lock)
        if row is None or row.deleted is not None:
            raise Missing("Document not found")
        return row

    @staticmethod
    def _ingestion(session: Session, version: Version, *, duplicate: bool = False) -> Ingestion:
        job = session.scalars(select(Job).where(Job.version_id == version.id)).one()
        return Ingestion(version.document_id, version.id, job.id, version.state, duplicate)

    def listing(self, limit: int, offset: int) -> list[dict]:
        with self.sessions() as session:
            result = session.scalars(
                select(Document)
                .where(Document.deleted.is_(None))
                .order_by(Document.created.desc(), Document.id)
                .offset(offset)
                .limit(limit)
            )
            return [self._document_view(session, document) for document in result]

    def detail(self, document_id: UUID, limit: int, offset: int) -> dict:
        with self.sessions() as session:
            document = self._get_document(session, document_id)
            versions = session.scalars(
                select(Version)
                .where(Version.document_id == document_id)
                .order_by(Version.ordinal.desc())
                .offset(offset)
                .limit(limit)
            )
            return {
                **self._document_view(session, document),
                "versions": [self._version_view(session, version) for version in versions],
            }

    def processing(self, document_id: UUID, version_id: UUID) -> dict:
        with self.sessions() as session:
            self._get_document(session, document_id)
            version = session.get(Version, version_id)
            if version is None or version.document_id != document_id:
                raise Missing("Document version not found")
            return self._version_view(session, version)

    def _document_view(self, session: Session, document: Document) -> dict:
        version = self._latest(session, document.id)
        return {
            "id": document.id,
            "source": document.source,
            "active_version_id": document.active_id,
            "created": document.created,
            "latest": self._version_view(session, version) if version else None,
        }

    @staticmethod
    def _version_view(session: Session, version: Version) -> dict:
        job = session.scalars(select(Job).where(Job.version_id == version.id)).one()
        return {
            "id": version.id,
            "ordinal": version.ordinal,
            "state": version.state,
            "title": version.title,
            "language": version.language,
            "category": version.category,
            "published": version.published,
            "effective": version.effective,
            "content_hash": version.content_hash,
            "created": version.created,
            "indexed": version.indexed,
            "job_id": job.id,
            "attempts": job.attempts,
            "error": job.error,
            "index_profile": version.profile,
        }

    def remove(self, document_id: UUID) -> None:
        with self.sessions.begin() as session:
            document = self._get_document(session, document_id, lock=True)
            state = session.get_one(CorpusState, 1, with_for_update=True)
            document.deleted = utcnow()
            document.active_id = None
            state.revision += 1
            session.execute(
                update(Version)
                .where(
                    Version.document_id == document.id,
                    Version.state != "deleted",
                )
                .values(state="deleted")
            )

    def ingestion_data(self, lease: Lease) -> tuple[UUID, Upload]:
        with self.sessions() as session:
            version = session.get_one(Version, lease.resource)
            document = session.get_one(Document, version.document_id)
            if document.deleted or version.state == "deleted":
                raise InvalidDocument("Document was deleted while processing")
            return document.id, Upload(
                document.source,
                version.title,
                version.category,
                version.format,
                version.raw,
                version.content_hash,
                cast(Language | None, version.language),
                version.published,
                version.effective,
            )

    def record_stage(self, lease: Lease) -> bool:
        with self.sessions.begin() as session:
            if not self.owns(session, lease):
                return False
            session.add(
                VectorStage(
                    partition=lease.partition,
                    collection=self.collection,
                    job_id=lease.id,
                    attempt=lease.attempt,
                )
            )
            return True

    @staticmethod
    def owns(session: Session, lease: Lease) -> Job | None:
        job = session.get(Job, lease.id, with_for_update=True)
        if (
            job
            and job.state == "processing"
            and job.attempts == lease.attempt
            and job.lease_until is not None
            and job.lease_until > utcnow()
        ):
            return job
        return None

    def activate(
        self,
        lease: Lease,
        evidence: Sequence[Evidence],
        language: Language,
        profile: dict,
    ) -> bool:
        with self.sessions.begin() as session:
            job = self.owns(session, lease)
            if job is None:
                return False
            version = session.get_one(Version, lease.resource)
            document = session.get_one(Document, version.document_id, with_for_update=True)
            session.refresh(version)
            if document.deleted or version.state == "deleted":
                version.state, job.state = "deleted", "failed"
                job.error, job.lease_until = "Document was deleted", None
                return False
            state = session.get_one(CorpusState, 1, with_for_update=True)
            size = (
                session.scalar(
                    select(func.count(Chunk.id))
                    .join(Document, Document.active_id == Chunk.version_id)
                    .where(Document.id != document.id, Document.deleted.is_(None))
                )
                or 0
            )
            if size + len(evidence) > self.max_corpus_chunks:
                raise InvalidDocument("Active corpus exceeds the configured chunk limit")
            session.add_all(
                [
                    Chunk(
                        id=row.chunk_id,
                        position=index,
                        version_id=version.id,
                        text=row.text,
                        page=row.page,
                        section=row.section,
                        language=row.language,
                    )
                    for index, row in enumerate(evidence)
                ]
            )
            version.language, version.partition = language, lease.partition
            version.collection, version.profile = self.collection, profile
            version.indexed, version.state = utcnow(), "indexed"
            document.active_id = version.id
            job.state, job.error, job.lease_until = "succeeded", None, None
            state.revision += 1
            return True

    def garbage(self, limit: int) -> list[tuple[str, str]]:
        # The grace period gives a fenced-out writer time to finish its bounded upserts.
        with self.sessions() as session:
            rows = session.execute(
                select(VectorStage.collection, VectorStage.partition)
                .join(Job, VectorStage.job_id == Job.id)
                .outerjoin(Version, VectorStage.partition == Version.partition)
                .outerjoin(Document, Document.active_id == Version.id)
                .where(
                    Document.id.is_(None),
                    (Job.state != "processing") | (Job.attempts != VectorStage.attempt),
                    VectorStage.created < utcnow() - timedelta(minutes=10),
                )
                .limit(limit)
            )
            return [(row.collection, row.partition) for row in rows]

    def forget_stage(self, partition: str) -> None:
        with self.sessions.begin() as session:
            if stage := session.get(VectorStage, partition):
                session.delete(stage)
