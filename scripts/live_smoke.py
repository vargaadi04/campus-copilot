import argparse
import io
import json
from getpass import getpass
from time import monotonic, sleep
from uuid import uuid4

import httpx
from gradio_client import Client
from reportlab.pdfgen import canvas

from campus_copilot.api.schemas import ChatView

ENGLISH = (
    "How many credits does a full-time bachelor's student normally register for in a semester?"
)
HUNGARIAN = "Mikor zárul a tárgyfelvételi időszak?"


def login(api: httpx.Client, email: str, password: str) -> dict[str, str]:
    response = api.post(
        "auth/login", json={"email": email, "password": password}
    ).raise_for_status()
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def verify_answer(answer: ChatView, fact: str, language: str) -> None:
    result = answer.result
    require(
        result.status == "answered", f"Expected an answer in {language}, received {result.status}"
    )
    require(fact in result.answer, f"Expected fact {fact!r} in the {language} answer")
    require(
        result.language == language and bool(result.citations),
        "Expected citations in the requested language",
    )


def stream(api: httpx.Client, headers: dict[str, str], question: str) -> tuple[ChatView, list[str]]:
    progress = []
    with api.stream(
        "POST", "chat/stream", headers=headers, json={"question": question, "language": "hu"}
    ) as response:
        response.raise_for_status()
        kind = ""
        for line in response.iter_lines():
            if line.startswith("event: "):
                kind = line[7:]
            elif line.startswith("data: "):
                data = json.loads(line[6:])
                if kind == "progress":
                    progress.append(data["stage"])
                elif kind == "answer":
                    return ChatView.model_validate(data), progress
                elif kind == "error":
                    raise RuntimeError(data["message"])
    raise RuntimeError("The live stream ended before returning a validated answer")


def wait_for_version(
    api: httpx.Client, admin: dict[str, str], path: str, version_id: str, expected: str
) -> None:
    until = monotonic() + 60
    while monotonic() < until:
        result = api.get(f"{path}/versions/{version_id}", headers=admin).raise_for_status().json()
        if result["state"] not in {"pending", "processing"}:
            require(result["state"] == expected, f"Unexpected document state {result['state']}")
            return
        sleep(1)
    raise RuntimeError(f"Timed out waiting for document state {expected}")


def verify_pdf(
    api: httpx.Client, admin: dict[str, str], student: dict[str, str], suffix: str
) -> dict[str, float]:
    file = io.BytesIO()
    pdf = canvas.Canvas(file)
    pdf.drawString(40, 710, "The synthetic Faculty Study Archive opens at 09:00 on weekdays.")
    pdf.save()
    source = f"verification:archive-{suffix}"
    metadata = {
        "title": "Faculty Study Archive policy",
        "source": source,
        "category": f"verify_{suffix}",
        "language": "en",
    }
    files = {"file": ("sample.pdf", file.getvalue(), "application/pdf")}
    payload = {
        "question": "When does the Faculty Study Archive open on weekdays?",
        "category": metadata["category"],
        "language": "en",
    }

    def ask() -> ChatView:
        response = api.post("chat", headers=student, json=payload).raise_for_status()
        return ChatView.model_validate_json(response.content)

    upload = (
        api.post("documents", headers=admin, files=files, data=metadata).raise_for_status().json()
    )
    path = f"documents/{upload['document_id']}"
    try:
        wait_for_version(api, admin, path, upload["version_id"], "indexed")
        duplicate = (
            api.post("documents", headers=admin, files=files, data=metadata)
            .raise_for_status()
            .json()
        )
        require(
            duplicate["duplicate"] and duplicate["version_id"] == upload["version_id"],
            "Expected duplicate upload to reuse the current version",
        )
        initial = ask()
        verify_answer(initial, "09:00", "en")
        require(
            any(cite.page == 1 and cite.source == source for cite in initial.result.citations),
            "Expected the original PDF page and source in the citation",
        )
        hit = ask()
        require(hit.cached and not initial.cached, "Expected a cold answer followed by a cache hit")

        failed = (
            api.put(
                path,
                headers=admin,
                files={"file": ("broken.html", b"Missing markup")},
                data=metadata,
            )
            .raise_for_status()
            .json()
        )
        wait_for_version(api, admin, path, failed["version_id"], "failed")
        active = api.get(path, headers=admin).raise_for_status().json()["active_version_id"]
        require(active == upload["version_id"], "Failed ingestion displaced the previous version")

        change = (
            api.put(
                path,
                headers=admin,
                files={
                    "file": ("policy.txt", b"The Faculty Study Archive opens at 10:30 on weekdays.")
                },
                data=metadata,
            )
            .raise_for_status()
            .json()
        )
        wait_for_version(api, admin, path, change["version_id"], "indexed")
        updated = ask()
        verify_answer(updated, "10:30", "en")
        require(
            not updated.cached
            and all(
                str(cite.document_version_id) == change["version_id"]
                for cite in updated.result.citations
            ),
            "Expected a fresh answer citing the updated version",
        )
        reindex = api.post(f"{path}/reindex", headers=admin).raise_for_status().json()
        wait_for_version(api, admin, path, reindex["version_id"], "indexed")
        require(reindex["version_id"] != change["version_id"], "Expected a new reindexed version")
    finally:
        api.delete(path, headers=admin).raise_for_status()
    absent = ask()
    require(
        absent.result.status == "insufficient_evidence"
        and not absent.result.citations
        and not absent.cached,
        "Deleted evidence remained retrievable or cached",
    )
    return {"pdf_cold_ms": initial.elapsed_ms, "pdf_cache_hit_ms": hit.elapsed_ms}


def verify_access(
    api: httpx.Client, student: dict[str, str], conversation_id: str, suffix: str
) -> None:
    email, password = f"verification-second-{suffix}@example.com", uuid4().hex
    api.post("auth/register", json={"email": email, "password": password}).raise_for_status()
    other = login(api, email, password)
    require(
        api.get(f"conversations/{conversation_id}", headers=other).status_code == 404,
        "A second user could read a conversation",
    )
    require(
        api.get("documents", headers=student).status_code == 403,
        "A student could access document administration",
    )
    require(api.get("auth/me").status_code == 401, "Missing credentials were accepted")
    require(
        api.post("chat", headers=student, json={"question": "?"}).status_code == 422,
        "Malformed chat was accepted",
    )
    codes = [api.get("conversations", headers=other).status_code for _ in range(31)]
    require(429 in codes and set(codes) <= {200, 429}, "Expected the user rate limit to apply")


def verify_evaluation(api: httpx.Client, admin: dict[str, str]) -> dict[str, str | int]:
    job = (
        api.post("evaluations", headers=admin, json={"profile": "smoke"}).raise_for_status().json()
    )
    path = f"evaluations/{job['id']}"
    until = monotonic() + 1800
    while monotonic() < until:
        state = api.get(path, headers=admin, params={"limit": 1}).raise_for_status().json()
        if state["state"] == "succeeded":
            summary = state["summary"]
            failures = [
                kind
                for configuration in summary["configurations"].values()
                for kind in configuration["failures"]
            ]
            require(
                summary["cases"] == 12 and len(summary["configurations"]) == 7,
                "Expected the complete smoke evaluation",
            )
            require(not failures, f"Smoke evaluation encountered errors: {failures}")
            result = api.get(path, headers=admin, params={"limit": 100}).raise_for_status().json()
            cases = result["results"]
            require(len(cases) == 84, "Expected one persisted row per case and configuration")
            require(sum("response" in row for row in cases) == 12, "Expected 12 generation results")
            return {
                "evaluation_id": job["id"],
                "evaluation_cases": summary["cases"],
                "evaluation_variants": 7,
                "evaluation_persisted_rows": len(cases),
                "evaluation_attempts": state["attempts"],
            }
        require(state["state"] != "failed", "The background evaluation failed")
        sleep(10)
    raise RuntimeError("Timed out waiting for the background evaluation")


def verify_ui(url: str, email: str, password: str) -> bool:
    ui = Client(url, verbose=False, analytics_enabled=False, httpx_kwargs={"trust_env": False})
    profile = ui.predict(email, password, api_name="/sign_in")
    require("Signed in" in str(profile), "Gradio sign-in failed")
    rendered = ui.predict(ENGLISH, "English", [], api_name="/ask")
    return "30 credits" in str(rendered) and "Sources" in str(rendered)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Exercise the live local application with the sample corpus"
    )
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument("--gradio")
    parser.add_argument("--admin-email", required=True)
    parser.add_argument(
        "--evaluation", action="store_true", help="Wait for the real worker benchmark"
    )
    args = parser.parse_args()
    admin_password = getpass("Verification administrator password: ")
    run_id = uuid4().hex[:12]
    student_email, student_password = f"verification-{run_id}@example.com", uuid4().hex
    with httpx.Client(base_url=args.api, timeout=330, trust_env=False) as service:
        require(service.get("/ready").raise_for_status().json()["ready"], "API not ready")
    with httpx.Client(base_url=args.api + "/api/v1/", timeout=330, trust_env=False) as api:
        admin = login(api, args.admin_email, admin_password)
        api.post(
            "auth/register", json={"email": student_email, "password": student_password}
        ).raise_for_status()
        student = login(api, student_email, student_password)
        question = {"question": ENGLISH, "language": "en"}
        initial = api.post("chat", headers=student, json=question).raise_for_status()
        english = ChatView.model_validate_json(initial.content)
        verify_answer(english, "30 credits", "en")
        cached = ChatView.model_validate_json(
            api.post("chat", headers=student, json=question).raise_for_status().content
        )
        require(cached.cached, "The second identical request must hit Redis")
        hungarian, progress = stream(api, student, HUNGARIAN)
        verify_answer(hungarian, "16:00", "hu")
        require(
            "validating" in progress, "Expected validation progress before the final SSE payload"
        )
        api.post(
            "feedback", headers=student, json={"message_id": english.message_id.hex, "rating": 1}
        ).raise_for_status()
        history = (
            api.get(f"conversations/{english.conversation_id}", headers=student)
            .raise_for_status()
            .json()
        )
        require(len(history["messages"]) == 2, "Expected the conversation pair in PostgreSQL")
        ui = verify_ui(args.gradio, student_email, student_password) if args.gradio else None
        pdf = verify_pdf(api, admin, student, run_id)
        verify_access(api, student, str(english.conversation_id), run_id)
    if ui is False:
        raise SystemExit("Gradio did not render the cached cited answer")
    result: dict[str, float | bool | str | None] = {
        "readiness": True,
        "english": True,
        "hungarian_sse": True,
        "redis_cache": True,
        "feedback_persisted": True,
        "history_persisted": True,
        "pdf_page_citation": True,
        "document_lifecycle": True,
        "access_and_rate_limits": True,
        **pdf,
        "gradio": ui,
        "english_elapsed_ms": english.elapsed_ms,
        "english_cache_hit_ms": cached.elapsed_ms,
        "conversation_id": str(english.conversation_id),
        "hungarian_elapsed_ms": hungarian.elapsed_ms,
    }
    if args.evaluation:
        with httpx.Client(base_url=args.api + "/api/v1/", timeout=330, trust_env=False) as api:
            result.update(verify_evaluation(api, admin))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
