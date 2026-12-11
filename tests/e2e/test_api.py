import pytest
from conftest import register_user, stage, worker_run
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration
API = "/api/v1"


def test_student_workflow_and_versioned_citations(app_client: TestClient) -> None:
    admin = register_user(app_client, "admin@example.com", admin=True)
    student = register_user(app_client)
    with worker_run(app_client):
        uploaded = stage(
            app_client, admin, b"# Credit load\nA standard semester requires 30 credits."
        )
        assert uploaded.status_code == 202, uploaded.text
    document = uploaded.json()["document_id"]
    initial_version = uploaded.json()["version_id"]
    done = app_client.get(f"{API}/documents/{document}/versions/{initial_version}", headers=admin)
    assert done.json()["state"] == "indexed"
    assert done.json()["index_profile"]["embedding"] == "deterministic-lexical-vector"
    assert done.json()["effective"] == "2026-04-01"

    duplicate = stage(app_client, admin, b"# Credit load\nA standard semester requires 30 credits.")
    assert duplicate.json()["duplicate"]
    assert duplicate.json()["version_id"] == initial_version
    question = {"question": "What is the standard credit load?", "language": "en"}
    first = app_client.post(f"{API}/chat", headers=student, json=question)
    assert first.status_code == 200, first.text
    data = first.json()
    assert data["result"]["status"] == "answered"
    assert data["result"]["citations"][0]["document_version_id"] == initial_version
    assert data["result"]["citations"][0]["section"] == "Credit load"
    assert data["result"]["citations"][0]["source"] == "fixture:credit"
    assert "30 credits" in data["result"]["answer"] and not data["cached"]
    assert app_client.post(f"{API}/chat", headers=student, json=question).json()["cached"]

    conversation = data["conversation_id"]
    follow = app_client.post(
        f"{API}/chat/stream",
        headers=student,
        json={"question": "And how many credits?", "conversation_id": conversation},
    )
    assert follow.status_code == 200
    assert "event: progress" in follow.text and "event: answer" in follow.text
    assert "text/event-stream" in follow.headers["content-type"]
    assert follow.text.index("event: progress") < follow.text.index("event: answer")
    review = app_client.post(
        f"{API}/feedback",
        headers=student,
        json={
            "message_id": data["message_id"],
            "rating": 1,
            "comment": "Accurate citation",
        },
    )
    assert review.status_code == 201
    assert (
        len(
            app_client.get(f"{API}/conversations/{conversation}", headers=student).json()[
                "messages"
            ]
        )
        == 4
    )

    with worker_run(app_client):
        corrupt = stage(app_client, admin, b"Missing markup", f"/{document}", filename="rules.html")
        assert corrupt.status_code == 202
    info = app_client.get(f"{API}/documents/{document}", headers=admin).json()
    assert info["latest"]["state"] == "failed"
    assert info["active_version_id"] == initial_version

    with worker_run(app_client):
        updated = stage(
            app_client,
            admin,
            b"# Credit load\nA standard semester requires 26 credits.",
            f"/{document}",
        )
        assert updated.status_code == 202
    current = app_client.post(f"{API}/chat", headers=student, json=question).json()
    assert "26 credits" in current["result"]["answer"]
    assert not current["cached"]
    assert current["result"]["citations"][0]["document_version_id"] == updated.json()["version_id"]
    history = app_client.get(f"{API}/conversations/{conversation}", headers=student).json()[
        "messages"
    ]
    assert history[1]["result"]["citations"][0]["document_version_id"] == initial_version

    with worker_run(app_client):
        reindex = app_client.post(f"{API}/documents/{document}/reindex", headers=admin)
        assert reindex.status_code == 202
        assert reindex.json()["version_id"] != updated.json()["version_id"]
    removed = app_client.delete(f"{API}/documents/{document}", headers=admin)
    assert removed.status_code == 204
    absent = app_client.post(f"{API}/chat", headers=student, json=question).json()
    assert absent["result"]["status"] == "insufficient_evidence"
    assert absent["result"]["citations"] == [] and not absent["cached"]


def test_evaluation_queue_persistence(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def evaluate(*args: object, **kwargs: object) -> dict:
        return {
            "summary": {"cases": 1},
            "cases": [
                {
                    "configuration": "integration",
                    "case_id": "basic",
                    "response": {"status": "answered"},
                }
            ],
        }

    monkeypatch.setattr("campus_copilot.workers.worker.evaluate", evaluate)
    admin = register_user(app_client, "admin@example.com", admin=True)
    other_admin = register_user(app_client, "other-admin@example.com", admin=True)
    with worker_run(app_client):
        job = app_client.post(f"{API}/evaluations", headers=admin, json={"profile": "smoke"})
        assert job.status_code == 202
        assert job.json()["state"] == "pending"
    route = f"{API}/evaluations/{job.json()['id']}"
    failure = app_client.get(route, headers=other_admin)
    assert failure.status_code == 404
    result = app_client.get(route, headers=admin)
    assert result.json()["state"] == "succeeded"
    assert result.json()["results"][0]["case_id"] == "basic"
