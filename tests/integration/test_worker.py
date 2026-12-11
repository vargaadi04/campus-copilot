import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from uuid import uuid4

import pytest
from conftest import register_user, stage
from fastapi.testclient import TestClient
from sqlalchemy import update

from campus_copilot.domain.models import RateLimited
from campus_copilot.infrastructure.schema import Job, utcnow

pytestmark = pytest.mark.integration


def test_concurrent_claims_assign_one_worker(app_client: TestClient) -> None:
    admin = register_user(app_client, "admin@example.com", admin=True)
    uploaded = stage(app_client, admin, b"# Degree\nA standard semester requires 30 credits.")
    assert uploaded.status_code == 202
    jobs = app_client.app.state.runtime.jobs
    with ThreadPoolExecutor(max_workers=4) as workers:
        attempts = [workers.submit(jobs.claim) for _ in range(4)]
        leases = [lease for attempt in attempts if (lease := attempt.result()) is not None]
    assert len(leases) == 1
    assert str(leases[0].id) == uploaded.json()["job_id"]
    assert leases[0].attempt == 1


def test_expired_worker_attempt_is_fenced(app_client: TestClient) -> None:
    admin = register_user(app_client, "admin@example.com", admin=True)
    uploaded = stage(app_client, admin, b"# Degree\nA standard semester requires 30 credits.")
    assert uploaded.status_code == 202
    runtime = app_client.app.state.runtime
    first = runtime.jobs.claim()
    assert first and first.attempt == 1
    assert runtime.documents.record_stage(first)
    with runtime.db.sessions.begin() as session:
        session.execute(
            update(Job)
            .where(Job.id == first.id)
            .values(lease_until=utcnow() - timedelta(seconds=1))
        )
    assert not runtime.jobs.renew(first)
    assert not runtime.documents.activate(first, [], "en", {})
    second = runtime.jobs.claim()
    assert second and second.attempt == 2 and second.partition != first.partition
    assert not runtime.jobs.renew(first)
    assert not runtime.documents.activate(first, [], "en", {})
    assert runtime.ingest.execute(second)
    corpus = runtime.documents.snapshot()
    assert corpus.partitions == (second.partition,)
    assert len(corpus.chunks) == 1


def test_atomic_rate_limit(app_client: TestClient) -> None:
    runtime = app_client.app.state.runtime
    identity = str(uuid4())

    async def charge() -> bool:
        try:
            await runtime.redis.limit("test", identity, 5, 6)
        except RateLimited:
            return False
        return True

    async def charges() -> int:
        return sum(await asyncio.gather(*(charge() for _ in range(20))))

    assert app_client.portal and app_client.portal.call(charges) == 5


def test_redis_rate_limit_fails_closed(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from redis.exceptions import ConnectionError

    token = register_user(app_client)

    async def unavailable(*args: object, **kwargs: object) -> None:
        raise ConnectionError("isolated test dependency outage")

    monkeypatch.setattr(app_client.app.state.runtime.redis.client, "execute_command", unavailable)
    response = app_client.get("/api/v1/conversations", headers=token)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "dependency_unavailable"


def test_deleted_claim_cannot_reactivate_reuploaded_source(app_client: TestClient) -> None:
    admin = register_user(app_client, "admin@example.com", admin=True)
    original = stage(app_client, admin, b"# Degree\nA standard semester requires 30 credits.")
    assert original.status_code == 202
    doc_id = original.json()["document_id"]
    runtime = app_client.app.state.runtime
    stale = runtime.jobs.claim()
    assert stale is not None
    assert runtime.documents.record_stage(stale)

    removed = app_client.delete(f"/api/v1/documents/{doc_id}", headers=admin)
    assert removed.status_code == 204
    replacement = stage(app_client, admin, b"# Degree\nA standard semester requires 24 credits.")
    assert replacement.status_code == 202
    assert replacement.json()["document_id"] == doc_id
    assert replacement.json()["version_id"] != original.json()["version_id"]
    assert not runtime.documents.activate(stale, [], "en", {})

    current = runtime.jobs.claim()
    assert current is not None and runtime.ingest.execute(current)
    corpus = runtime.documents.snapshot()
    assert corpus.partitions == (current.partition,)
    assert len(corpus.chunks) == 1
    assert "24 credits" in corpus.chunks[0].text
