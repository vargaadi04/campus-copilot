from datetime import timedelta
from uuid import UUID

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session, sessionmaker

from campus_copilot.domain.models import Missing
from campus_copilot.domain.operations import EvaluationProfile, Lease
from campus_copilot.infrastructure.documents import Documents
from campus_copilot.infrastructure.schema import (
    EvaluationResult,
    EvaluationRun,
    Job,
    Version,
    utcnow,
)


class Jobs:
    def __init__(self, sessions: sessionmaker[Session], attempts: int, lease_seconds: int):
        self.sessions = sessions
        self.max_attempts = attempts
        self.lease = timedelta(seconds=lease_seconds)

    def claim(self) -> Lease | None:
        now = utcnow()
        with self.sessions.begin() as session:
            available = or_(
                and_(Job.state == "pending", Job.available <= now),
                and_(Job.state == "processing", Job.lease_until <= now),
            )
            # Bound how many terminal/expired records one poll can encounter.
            jobs = session.scalars(
                select(Job)
                .where(available)
                .order_by(Job.available, Job.id)
                .limit(8)
                .with_for_update(skip_locked=True)
            )
            for job in jobs:
                version = session.get_one(Version, job.version_id) if job.version_id else None
                if version and version.state == "deleted":
                    self._finish(job, "Document was deleted")
                    continue
                if job.attempts >= self.max_attempts:
                    self._finish(job, "Worker lease expired on the final attempt")
                    if version:
                        self._set_version_state(session, version.id, "failed")
                    continue
                job.attempts += 1
                job.state, job.lease_until = "processing", now + self.lease
                if version:
                    self._set_version_state(session, version.id, "processing")
                resource = job.version_id if job.kind == "ingestion" else job.evaluation_id
                if resource is None:
                    raise RuntimeError("Claimed job is missing its resource reference")
                return Lease(job.id, job.attempts, job.kind, resource)
            return None

    @staticmethod
    def _set_version_state(session: Session, version: UUID, state: str) -> None:
        session.execute(
            update(Version)
            .where(Version.id == version, Version.state != "deleted")
            .values(state=state)
        )

    @staticmethod
    def _finish(job: Job, error: str) -> None:
        job.state, job.error, job.lease_until = "failed", error, None

    def renew(self, lease: Lease) -> bool:
        with self.sessions.begin() as session:
            job = Documents.owns(session, lease)
            if job is None:
                return False
            job.lease_until = utcnow() + self.lease
            return True

    def fail(self, lease: Lease, message: str, *, permanent: bool) -> None:
        with self.sessions.begin() as session:
            job = Documents.owns(session, lease)
            if job is None:
                return
            terminal = permanent or job.attempts >= self.max_attempts
            if terminal:
                self._finish(job, message)
            else:
                job.error, job.lease_until = message, None
                job.state, job.available = "pending", utcnow() + timedelta(seconds=2**job.attempts)
            if job.version_id:
                self._set_version_state(
                    session, job.version_id, "failed" if terminal else "pending"
                )

    def queue_evaluation(self, user: UUID, profile: EvaluationProfile) -> dict:
        with self.sessions.begin() as session:
            row = EvaluationRun(requested_by=user, profile=profile)
            session.add(row)
            session.flush()
            job = Job(evaluation_id=row.id, kind="evaluation")
            session.add(job)
            session.flush()
            return {"id": row.id, "job_id": job.id, "state": job.state, "profile": profile}

    def evaluation_profile(self, lease: Lease) -> EvaluationProfile:
        with self.sessions() as session:
            value = session.get_one(EvaluationRun, lease.resource).profile
            return "full" if value == "full" else "smoke"

    def finish_evaluation(self, lease: Lease, result: dict) -> bool:
        with self.sessions.begin() as session:
            job = Documents.owns(session, lease)
            if job is None:
                return False
            row = session.get_one(EvaluationRun, lease.resource)
            row.summary = result["summary"]
            session.add_all(
                [
                    EvaluationResult(
                        run_id=row.id,
                        configuration=item["configuration"],
                        case_key=item["case_id"],
                        result=item,
                    )
                    for item in result["cases"]
                ]
            )
            job.state, job.error, job.lease_until = "succeeded", None, None
            return True

    def evaluation(self, user: UUID, run_id: UUID, limit: int, offset: int) -> dict:
        with self.sessions() as session:
            row = session.get(EvaluationRun, run_id)
            if row is None or row.requested_by != user:
                raise Missing("Evaluation not found")
            job = session.scalars(select(Job).where(Job.evaluation_id == run_id)).one()
            cases = session.scalars(
                select(EvaluationResult.result)
                .where(EvaluationResult.run_id == run_id)
                .order_by(EvaluationResult.configuration, EvaluationResult.case_key)
                .offset(offset)
                .limit(limit)
            )
            return {
                "id": run_id,
                "job_id": job.id,
                "state": job.state,
                "profile": row.profile,
                "attempts": job.attempts,
                "error": job.error,
                "created": row.created,
                "summary": row.summary,
                "results": list(cases),
            }
