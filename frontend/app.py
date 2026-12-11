import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from tempfile import gettempdir
from typing import Any
from uuid import UUID

import gradio as gr
import httpx

API = os.environ.get("CAMPUS_API_URL", "http://127.0.0.1:8000").rstrip("/") + "/api/v1"
LIMITS = httpx.Timeout(165, connect=5)
STAGES = {
    "accepted": "Question received",
    "contextualizing": "Resolving the follow-up",
    "retrieving": "Searching university sources",
    "generating": "Drafting a grounded answer",
    "validating": "Checking claims and citations",
}


def client(session: dict | None = None) -> httpx.Client:
    token = (session or {}).get("token")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return httpx.Client(base_url=API, headers=headers, timeout=LIMITS, trust_env=False)


def checked(response: httpx.Response) -> Any:
    if response.is_error:
        payload = response.json().get("error", {})
        raise ValueError(payload.get("message", "The backend could not complete the request."))
    return response.json() if response.content else None


def feedback_notice(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPError):
        return "The Campus Copilot API is unavailable. Try again when it is back online."
    return str(exc)


def escape_markdown(text: str) -> str:
    return re.sub(r"([\\`*_{\[\]<>|])", r"\\\1", text)


def render(result: dict) -> str:
    draft = escape_markdown(result["answer"])
    citations = []
    for cite in result.get("citations", []):
        details = [cite["document_title"]]
        if cite.get("page") is not None:
            details.append(f"p. {cite['page']}")
        if cite.get("section"):
            details.append(cite["section"])
        details.append(cite["source"])
        citations.append(
            f"- {escape_markdown(' · '.join(details))}\n  > {escape_markdown(cite['excerpt'])}"
        )
    if citations:
        return draft + "\n\n**Sources**\n\n" + "\n".join(dict.fromkeys(citations))
    return draft


def load_choices(session: dict) -> list[tuple[str, str]]:
    if not session.get("token"):
        return []
    with client(session) as api:
        rows = checked(api.get("conversations"))
    return [(row["title"], row["id"]) for row in rows]


def authenticate(email: str, password: str, *, register: bool) -> tuple:
    try:
        with client() as api:
            if register:
                checked(api.post("auth/register", json={"email": email, "password": password}))
            token = checked(api.post("auth/login", json={"email": email, "password": password}))[
                "access_token"
            ]
        session = {"token": token}
        with client(session) as api:
            profile = checked(api.get("auth/me"))
        session["role"] = profile["role"]
        return (
            session,
            "Signed in as " + escape_markdown(profile["email"]),
            gr.update(choices=load_choices(session), value=None),
            [],
            gr.update(visible=profile["role"] == "admin"),
            "",
            None,
        )
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return (
            {},
            feedback_notice(exc),
            gr.update(choices=[], value=None),
            [],
            gr.update(visible=False),
            "",
            None,
        )


def logout() -> tuple:
    return (
        {},
        "Signed out.",
        gr.update(choices=[], value=None),
        [],
        gr.update(visible=False),
        "",
        None,
        None,
    )


def refresh(session: dict) -> tuple[dict, str]:
    try:
        return gr.update(choices=load_choices(session), value=session.get("conversation")), ""
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return gr.update(), feedback_notice(exc)


def open_conversation(conversation_id: str | None, session: dict) -> tuple:
    state = {**session, "conversation": conversation_id, "message": None}
    if not conversation_id:
        return [], state, ""
    try:
        with client(session) as api:
            row = checked(api.get(f"conversations/{conversation_id}"))
        messages = []
        for message in row["messages"]:
            result = message.get("result")
            messages.append(
                {
                    "role": message["role"],
                    "content": render(result) if result else escape_markdown(message["text"]),
                }
            )
            if result:
                state["message"] = message["id"]
        return messages, state, ""
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return [], {**session, "conversation": None, "message": None}, feedback_notice(exc)


def new_conversation(session: dict) -> tuple:
    return [], {**session, "conversation": None, "message": None}, "", gr.update(value=None)


def reply(
    question: str,
    language: str,
    history: list[dict],
    session: dict,
) -> Iterator[tuple[list[dict], dict, str, str]]:
    if not session.get("token"):
        yield history, session, "Sign in to ask a question.", question
        return
    if not question.strip():
        yield history, session, "Enter a question.", question
        return
    pending = [*history, {"role": "user", "content": escape_markdown(question.strip())}]
    yield pending, session, "Connecting to Campus Copilot", ""
    try:
        with (
            client(session) as api,
            api.stream(
                "POST",
                "chat/stream",
                json={
                    "question": question,
                    "conversation_id": session.get("conversation"),
                    "language": None
                    if language == "Auto"
                    else ("hu" if language == "Magyar" else "en"),
                },
            ) as response,
        ):
            if response.is_error:
                response.read()
                checked(response)
            event = ""
            for line in response.iter_lines():
                if line.startswith("event: "):
                    event = line[7:]
                elif line.startswith("data: "):
                    payload = json.loads(line[6:])
                    if event == "progress":
                        yield pending, session, STAGES.get(payload["stage"], "Working"), ""
                    elif event == "error":
                        raise ValueError(payload["message"])
                    elif event == "answer":
                        state = {
                            **session,
                            "conversation": payload["conversation_id"],
                            "message": payload["message_id"],
                        }
                        result = payload["result"]
                        notice = (
                            "Search ranking used a fallback."
                            if result.get("retrieval_fallback")
                            else ""
                        )
                        yield (
                            [*pending, {"role": "assistant", "content": render(result)}],
                            state,
                            notice,
                            "",
                        )
                        return
        raise ValueError("The connection ended before Campus Copilot returned an answer.")
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        yield history, session, feedback_notice(exc), question


def rate(rating: int, comment: str, session: dict) -> str:
    if not session.get("message"):
        return "There is no reply to rate."
    try:
        with client(session) as api:
            checked(
                api.post(
                    "feedback",
                    json={
                        "message_id": session["message"],
                        "rating": rating,
                        "comment": comment or None,
                    },
                )
            )
        return "Feedback saved."
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        return feedback_notice(exc)


def manage(
    action: str,
    session: dict,
    document_id: str,
    source: str,
    title: str,
    category: str,
    file_path: str | None,
    confirm_delete: bool,
) -> Any:
    try:
        if session.get("role") != "admin":
            raise ValueError("Sign in as an administrator.")
        with client(session) as api:
            if action == "List documents":
                return checked(api.get("documents"))
            if action != "Upload" and not document_id:
                raise ValueError("Enter a document ID.")
            route = f"documents/{UUID(document_id)}" if document_id else "documents"
            if action == "View status":
                return checked(api.get(route))
            if action == "Re-index":
                return checked(api.post(f"{route}/reindex"))
            if action == "Delete":
                if not confirm_delete:
                    raise ValueError("Confirm document deletion before running this action.")
                checked(api.delete(route))
                return {"state": "deleted"}
            if not file_path:
                raise ValueError("Choose a PDF, HTML or text file.")
            uploaded = Path(file_path).resolve(strict=True)
            storage = Path(
                os.environ.get("GRADIO_TEMP_DIR", str(Path(gettempdir()) / "gradio"))
            ).resolve()
            if not uploaded.is_relative_to(storage):
                raise ValueError("Choose a file uploaded through this form.")
            with uploaded.open("rb") as file:
                return checked(
                    api.request(
                        "POST" if action == "Upload" else "PUT",
                        "documents" if action == "Upload" else route,
                        data={"source": source, "title": title, "category": category},
                        files={"file": (uploaded.name, file)},
                    )
                )
    except (httpx.HTTPError, ValueError, KeyError, OSError) as exc:
        return {"error": feedback_notice(exc)}


def interface() -> gr.Blocks:
    with gr.Blocks(
        title="Campus Copilot", analytics_enabled=False, delete_cache=(3600, 3600)
    ) as app:
        session = gr.State({})
        gr.Markdown(
            "# Campus Copilot\nAsk your university documents in English or Magyar.", elem_id="intro"
        )
        with gr.Row():
            with gr.Column(scale=1, min_width=250):
                with gr.Accordion("Account", open=True):
                    email = gr.Textbox(label="Email", type="email", max_length=254)
                    password = gr.Textbox(label="Password", type="password", max_length=128)
                    with gr.Row():
                        login_button = gr.Button("Sign in", variant="primary")
                        register_button = gr.Button("Register")
                    signout = gr.Button("Sign out", variant="secondary")
                    account = gr.Markdown("Sign in to start.")
                with gr.Accordion("Conversations", open=True):
                    conversations = gr.Dropdown(label="Open a conversation", interactive=True)
                    with gr.Row():
                        new = gr.Button("New chat")
                        refresh_button = gr.Button("Refresh")
            with gr.Column(scale=3, min_width=340):
                chat = gr.Chatbot(
                    height=430,
                    label="University assistant",
                    placeholder="How many credits can I take?",
                    allow_file_downloads=False,
                    feedback_options=None,
                    layout="bubble",
                )
                question = gr.Textbox(label="Question", max_length=900, lines=2)
                with gr.Row():
                    language = gr.Radio(
                        ["Auto", "English", "Magyar"], value="Auto", label="Reply language", scale=3
                    )
                    ask = gr.Button("Ask", variant="primary", scale=1)
                status = gr.Markdown()
                with gr.Accordion("Rate the latest reply", open=False):
                    comment = gr.Textbox(label="Optional feedback", max_length=1000)
                    with gr.Row():
                        up = gr.Button("Helpful")
                        down = gr.Button("Needs work")
        with gr.Group(visible=False) as admin:
            gr.Markdown("## Document management")
            with gr.Row():
                action = gr.Dropdown(
                    ["List documents", "View status", "Upload", "Update", "Re-index", "Delete"],
                    value="List documents",
                    label="Action",
                )
                document_id = gr.Textbox(label="Document ID")
            with gr.Row():
                source = gr.Textbox(label="Source identifier")
                title = gr.Textbox(label="Title")
                category = gr.Textbox(label="Category", value="regulation")
            upload = gr.File(label="Document", file_types=[".pdf", ".html", ".htm", ".txt"])
            confirm_delete = gr.Checkbox(label="Confirm document deletion", value=False)
            inspect = gr.Button("Run action")
            admin_response = gr.JSON(label="Document status")
        account_outputs = [session, account, conversations, chat, admin, password, admin_response]
        login_button.click(
            lambda e, p: authenticate(e, p, register=False),
            [email, password],
            account_outputs,
            api_name="sign_in",
        )
        register_button.click(
            lambda e, p: authenticate(e, p, register=True),
            [email, password],
            account_outputs,
            api_name="create_account",
        )
        signout.click(logout, outputs=[*account_outputs, upload])
        refresh_button.click(refresh, [session], [conversations, status])
        conversations.input(open_conversation, [conversations, session], [chat, session, status])
        new.click(new_conversation, [session], [chat, session, status, conversations])

        def refresh_choices(state: dict) -> dict:
            return refresh(state)[0]

        for trigger, endpoint in ((ask.click, "ask"), (question.submit, "ask_from_keyboard")):
            trigger(
                reply,
                [question, language, chat, session],
                [chat, session, status, question],
                concurrency_limit=4,
                api_name=endpoint,
            ).success(refresh_choices, [session], [conversations])
        up.click(lambda c, state: rate(1, c, state), [comment, session], status)
        down.click(lambda c, state: rate(-1, c, state), [comment, session], status)
        inspect.click(
            manage,
            [action, session, document_id, source, title, category, upload, confirm_delete],
            admin_response,
        )
    return app


if __name__ == "__main__":
    interface().queue(max_size=32).launch(
        server_name=os.environ.get("CAMPUS_UI_HOST", "127.0.0.1"),
        server_port=int(os.environ.get("CAMPUS_UI_PORT", "7860")),
        share=False,
        enable_monitoring=False,
        max_file_size="8mb",
        theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
        css=".gradio-container {max-width: 1160px !important; margin: auto;} #intro {padding: 20px 0 8px;}",
        blocked_paths=[str(Path(".env").resolve()), str(Path(".local").resolve())],
    )
