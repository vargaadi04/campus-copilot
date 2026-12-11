from uuid import uuid4

import pytest
from conftest import register_user, stage, worker_run
from fastapi.testclient import TestClient

pytestmark = pytest.mark.integration
API = "/api/v1"


def test_bad_token_registration_role_and_student_admin_restrictions(app_client: TestClient) -> None:
    injected = app_client.post(
        f"{API}/auth/register",
        json={
            "email": "visitor@example.com",
            "password": "unprivileged-test-password",
            "role": "admin",
        },
    )
    assert injected.status_code == 422
    invalid = app_client.get(f"{API}/conversations", headers={"Authorization": "Bearer invalid"})
    assert invalid.status_code == 401 and invalid.headers["www-authenticate"] == "Bearer"
    student = register_user(app_client)
    assert stage(app_client, student, b"Plain text document").status_code == 403
    assert app_client.get(f"{API}/documents", headers=student).status_code == 403
    assert app_client.post(f"{API}/evaluations", headers=student, json={}).status_code == 403


def test_conversation_feedback_and_cache_remain_user_scoped(app_client: TestClient) -> None:
    admin = register_user(app_client, "admin@example.com", admin=True)
    a = register_user(app_client, "alpha@example.com")
    b = register_user(app_client, "bravo@example.com")
    with worker_run(app_client):
        assert (
            stage(
                app_client, admin, b"# Credits\nA standard semester requires 30 credits."
            ).status_code
            == 202
        )
    question = {"question": "What is the standard credit load?"}
    first = app_client.post(f"{API}/chat", json=question, headers=a).json()
    assert first["result"]["status"] == "answered"
    assert not app_client.post(f"{API}/chat", json=question, headers=b).json()["cached"]
    assert (
        app_client.get(f"{API}/conversations/{first['conversation_id']}", headers=b).status_code
        == 404
    )
    assert (
        app_client.post(
            f"{API}/chat", json={**question, "conversation_id": first["conversation_id"]}, headers=b
        ).status_code
        == 404
    )
    assert (
        app_client.post(
            f"{API}/feedback", json={"message_id": first["message_id"], "rating": 1}, headers=b
        ).status_code
        == 404
    )


def test_malformed_upload_and_oversized_input(app_client: TestClient) -> None:
    admin = register_user(app_client, "admin@example.com", admin=True)
    assert stage(app_client, admin, b"Not a PDF.", filename="policy.pdf").status_code == 422
    assert stage(app_client, admin, b"Bare binary\x00", filename="policy.txt").status_code == 422
    assert (
        stage(
            app_client, admin, b"MZThis is an inert test fixture", filename="policy.exe"
        ).status_code
        == 422
    )
    assert (
        app_client.post(f"{API}/chat", headers=admin, json={"question": "x" * 901}).status_code
        == 422
    )
    request_id = str(uuid4())
    oversized = app_client.post(
        f"{API}/chat",
        headers={**admin, "X-Request-ID": request_id},
        json={"question": "x" * 17_000},
    )
    assert oversized.status_code == 413
    assert oversized.json()["error"]["request_id"] == request_id
    assert oversized.headers["x-content-type-options"] == "nosniff"
