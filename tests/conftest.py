import json
import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from secrets import token_urlsafe
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.engine import make_url

from campus_copilot.ai.workflow import Workflow
from campus_copilot.application.chat import Chat
from campus_copilot.application.documents import IndexDocument
from campus_copilot.core.config import Settings
from campus_copilot.core.runtime import Runtime
from campus_copilot.domain.models import Draft, ModelReply
from campus_copilot.infrastructure.db import Database
from campus_copilot.main import create_app
from campus_copilot.workers.worker import process


class FakeEmbedding:
    name = "deterministic-lexical-vector"
    revision = "test"
    space = "fake_test"
    dimension = 384

    def query(self, text: str) -> list[float]:
        # A nonzero real vector for Qdrant integration tests, with all semantics supplied by fixtures.
        return [1.0, *[0.0] * (self.dimension - 1)]

    def passages(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.query(text) for text in texts]

    def fits(self, text: str) -> bool:
        return len(text.split()) <= 200


class FakeModel:
    model = "deterministic-test-model"

    async def ready(self) -> bool:
        return True

    async def generate(self, system: str, user: str, schema: dict) -> ModelReply:
        data = json.loads(user)
        if set(schema["properties"]) == {"question"}:
            return ModelReply('{"question":"How many credits are required?"}')
        if "supported" in schema["properties"]:
            return ModelReply('{"supported":true,"answers_question":true,"conflicting":false}')
        for passage in data["evidence"]:
            quote = passage["passage"].split(". ")[0].rstrip(".") + "."
            if "credits" in quote and "credit" in data["question"].casefold():
                return ModelReply(
                    json.dumps(
                        {
                            "status": "answered",
                            "claims": [
                                {
                                    "text": quote,
                                    "evidence": {"ref": passage["ref"], "quote": quote},
                                },
                            ],
                        }
                    )
                )
        return ModelReply(Draft(status="insufficient_evidence", claims=[]).model_dump_json())


@pytest.fixture(scope="session")
def integration_settings() -> Settings:
    url = os.environ.get("CAMPUS_TEST_DB_URL")
    if not url:
        pytest.skip("Set CAMPUS_TEST_DB_URL to a dedicated PostgreSQL database ending in _test")
    database = make_url(url).database or ""
    if not database.endswith("_test") or url == Settings().db_url.get_secret_value():
        pytest.fail("Integration tests require a dedicated database ending in _test")
    return Settings(
        db_url=SecretStr(url),
        jwt_secret=SecretStr(token_urlsafe(48)),
        redis_url=SecretStr(
            os.environ.get("CAMPUS_TEST_REDIS_URL", Settings().redis_url.get_secret_value())
        ),
        qdrant_url=os.environ.get("CAMPUS_TEST_QDRANT_URL", Settings().qdrant_url),
        qdrant_prefix=f"campustest_{uuid4().hex[:12]}",
        retrieval_mode="hybrid",
        requests_per_window=90,
        auth_per_window=100,
        rate_window=30,
    )


@pytest.fixture(scope="session")
def migrated(integration_settings: Settings) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CAMPUS_DB_URL", integration_settings.db_url.get_secret_value())
        patch.setenv("CAMPUS_JWT_SECRET", integration_settings.jwt_secret.get_secret_value())
        command.upgrade(Config("alembic.ini"), "head")
        command.check(Config("alembic.ini"))


def create_runtime(settings: Settings) -> Runtime:
    runtime = Runtime(settings)
    runtime.model = FakeModel()
    runtime.workflow = Workflow(
        runtime.workflow.retriever, runtime.model, settings.generation_attempts
    )
    runtime.workflow.retriever.embedding = FakeEmbedding()
    runtime.chat = Chat(
        runtime.documents, runtime.conversations, runtime.redis, runtime.workflow, settings
    )
    runtime.ingest = IndexDocument(runtime.documents, FakeEmbedding(), runtime.index, settings)
    return runtime


def reset_test_rows(settings: Settings) -> None:
    db = Database(settings.db_url.get_secret_value())
    try:
        with db.engine.begin() as connection:
            connection.execute(
                text(
                    "TRUNCATE vector_stages, jobs, citations, feedback, evaluation_results, evaluation_runs, "
                    "document_chunks, document_versions, documents, messages, conversations, users"
                )
            )
            connection.execute(text("UPDATE corpus_state SET revision = revision + 1 WHERE id=1"))
    finally:
        db.close()


@pytest.fixture
def app_client(integration_settings: Settings, migrated: None) -> Iterator[TestClient]:
    settings = integration_settings.model_copy(
        update={"qdrant_prefix": f"campustest_{uuid4().hex[:12]}"}
    )
    reset_test_rows(settings)
    with TestClient(create_app(settings, create_runtime), raise_server_exceptions=False) as client:
        try:
            yield client
        finally:
            runtime = client.app.state.runtime
            if runtime.vector_client.collection_exists(runtime.index.name):
                runtime.vector_client.delete_collection(runtime.index.name)


def register_user(
    client: TestClient, email: str = "learner@example.com", *, admin: bool = False
) -> dict:
    password = token_urlsafe(24)
    if admin:
        client.app.state.runtime.auth.register(email, password, role="admin")
    else:
        response = client.post("/api/v1/auth/register", json={"email": email, "password": password})
        assert response.status_code == 201, response.text
    result = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert result.status_code == 200, result.text
    return {"Authorization": f"Bearer {result.json()['access_token']}"}


@contextmanager
def worker_run(client: TestClient) -> Iterator[Runtime]:
    runtime = client.app.state.runtime
    assert client.portal is not None
    yield runtime
    lease = runtime.jobs.claim()
    assert lease is not None
    client.portal.call(process, runtime, lease)


def stage(
    client: TestClient, headers: dict, data: bytes, path: str = "", *, filename: str = "rules.txt"
):
    return client.request(
        "PUT" if path else "POST",
        "/api/v1/documents" + path,
        headers=headers,
        data={
            "title": "Synthetic credit policy",
            "source": "fixture:credit",
            "category": "regulation",
            "language": "en",
            "published": "2026-03-10",
            "effective": "2026-04-01",
        },
        files={"file": (filename, data)},
    )
