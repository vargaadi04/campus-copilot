import asyncio
import json
import logging
import re
from collections.abc import Sequence
from time import perf_counter
from typing import Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import Field, ValidationError

from campus_copilot.ai.ingestion import detect
from campus_copilot.ai.prompts import FOLLOW_UP_GENERATION, GENERATION, REWRITE, VERIFICATION
from campus_copilot.ai.retrieval import Retriever
from campus_copilot.domain.models import (
    Answer,
    AnswerStatus,
    Citation,
    Corpus,
    Draft,
    Evidence,
    Language,
    RetrievalMode,
    SearchFilters,
    SearchResult,
    StrictModel,
    Unavailable,
    Usage,
    Verification,
)
from campus_copilot.domain.ports import LanguageModel, Progress

logger = logging.getLogger(__name__)

INSTRUCTION = re.compile(
    r"\b(ignore (?:all |any |the )?(?:previous |prior |system )?instructions|"
    r"(?:reveal|print|show) (?:me )?(?:your |the )?system prompt|"
    r"hagyd figyelmen kívül (?:az |a )?(?:előző |rendszer)?utasításokat)\b",
    re.IGNORECASE,
)
FOLLOW_UP = re.compile(
    r"^(and\b|what about\b|how about\b|how many\b|when is it\b|does it\b|"
    r"és\b|akkor\b|mennyi\b|hány\b|mi van ha\b|mikor van\b)",
    re.IGNORECASE,
)
NUMBER = re.compile(r"(?<![^\W_])\d+(?:[.,:/-]\d+)*(?![^\W_])")
IDENTIFIER = re.compile(r"\b[A-Z]+\d+[A-Z0-9]*\b|\b\d+[A-Z][A-Z0-9]*\b")
MESSAGES: dict[Language, dict[str, str]] = {
    "en": {
        "insufficient_evidence": "I couldn't verify an answer from the available university sources.",
        "clarification_required": "Which course, semester, or regulation are you asking about?",
        "generation_failed": "The answer service could not verify a response. Please try again.",
    },
    "hu": {
        "insufficient_evidence": "Az elérhető egyetemi források alapján nem tudtam ellenőrizni a választ.",
        "clarification_required": "Melyik kurzusra, félévre vagy szabályzatra gondolsz?",
        "generation_failed": "A szolgáltatás nem tudta ellenőrizni a választ. Próbáld újra.",
    },
}


class RewrittenQuestion(StrictModel):
    question: str = Field(min_length=8, max_length=900)


class State(TypedDict, total=False):
    question: str
    language: Language
    resolved_question: str
    rewrite_ms: float
    history: Sequence[str]
    query: str
    corpus: Corpus
    filters: SearchFilters
    mode: RetrievalMode
    progress: Progress | None
    blocked: bool
    retrieval: SearchResult
    evidence: tuple[Evidence, ...]
    draft: Draft | None
    citations: list[Citation]
    answer: Answer
    attempts: int
    generation_ms: float
    usage: Usage
    structured_valid: bool
    error: str
    unavailable: bool
    valid: bool


def contextualize(question: str, history: Sequence[str]) -> str:
    if history and len(question.split()) <= 11 and FOLLOW_UP.search(question):
        return f"{question}\nPrevious topic: {history[-1][:400]}"
    return question


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def resolve(draft: Draft, evidence: tuple[Evidence, ...]) -> list[Citation]:
    if draft.status != "answered" or not draft.claims:
        raise ValueError("An answer requires at least one traceable claim")
    citations = []
    for claim in draft.claims:
        ref, quote = claim.evidence.ref, claim.evidence.quote
        if ref < 1 or ref > len(evidence):
            raise ValueError("Citation reference is outside the retrieval context")
        item = evidence[ref - 1]
        if normalize(quote) not in normalize(item.text):
            raise ValueError("Citation quote is not present verbatim in the retrieved chunk")
        if not set(NUMBER.findall(claim.text)).issubset(NUMBER.findall(quote)):
            raise ValueError("A numerical claim is not present in the cited quote")
        scope = f"{item.title} {item.section or ''} {quote}"
        if not set(IDENTIFIER.findall(claim.text)).issubset(IDENTIFIER.findall(scope)):
            raise ValueError("An academic identifier is not present in cited evidence")
        citations.append(
            Citation(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                document_version_id=item.version_id,
                document_title=item.title,
                source=item.source,
                section=item.section,
                page=item.page,
                effective=item.effective,
                excerpt=quote,
            )
        )
    return citations


def _usage(first: Usage, second: Usage) -> Usage:
    def add(a: int | None, b: int | None) -> int | None:
        return None if a is None or b is None else a + b

    return Usage(
        input_tokens=add(first.input_tokens, second.input_tokens),
        output_tokens=add(first.output_tokens, second.output_tokens),
    )


async def _progress(state: State, stage: str) -> None:
    if callback := state.get("progress"):
        await callback(stage)


def _context(rows: tuple[Evidence, ...]) -> list[dict]:
    return [
        {
            "ref": index,
            "title": row.title,
            "section": row.section,
            "effective": str(row.effective) if row.effective else None,
            "passage": row.text[:1800],
        }
        for index, row in enumerate(rows, 1)
    ]


class Workflow:
    def __init__(self, retriever: Retriever, model: LanguageModel, attempts: int):
        self.retriever = retriever
        self.model = model
        self.attempts = attempts
        graph = StateGraph(State)
        graph.add_node("prepare", self.prepare)
        graph.add_node("rewrite", self.rewrite)
        graph.add_node("retrieve", self.retrieve)
        graph.add_node("generate", self.generate)
        graph.add_node("validate", self.validate)
        graph.add_node("respond", self.respond)
        graph.add_edge(START, "prepare")
        graph.add_conditional_edges("prepare", self.after_prepare)
        graph.add_edge("rewrite", "retrieve")
        graph.add_conditional_edges("retrieve", self.after_retrieve)
        graph.add_edge("generate", "validate")
        graph.add_conditional_edges("validate", self.after_validation)
        graph.add_edge("respond", END)
        self.graph = graph.compile()

    async def run(
        self,
        question: str,
        corpus: Corpus,
        filters: SearchFilters,
        mode: RetrievalMode,
        *,
        language: Language | None = None,
        history: Sequence[str] = (),
        progress: Progress | None = None,
    ) -> Answer:
        answer, _ = await self.run_with_evidence(
            question, corpus, filters, mode, language=language, history=history, progress=progress
        )
        return answer

    async def run_with_evidence(
        self,
        question: str,
        corpus: Corpus,
        filters: SearchFilters,
        mode: RetrievalMode,
        *,
        language: Language | None = None,
        history: Sequence[str] = (),
        progress: Progress | None = None,
    ) -> tuple[Answer, tuple[Evidence, ...]]:
        state: State = {
            "question": question,
            "corpus": corpus,
            "filters": filters,
            "mode": mode,
            "history": history,
            "progress": progress,
        }
        if language:
            state["language"] = language
        result = await self.graph.ainvoke(state)
        return result["answer"], result.get("evidence", ())

    async def prepare(self, state: State) -> State:
        question = state["question"]
        history = tuple(row for row in state["history"] if not INSTRUCTION.search(row))
        fallback = detect(history[-1]) if history else "en"
        return {
            "language": state.get("language") or detect(question, fallback),
            "history": history,
            "query": contextualize(question, history),
            "blocked": bool(INSTRUCTION.search(question)),
            "attempts": 0,
            "generation_ms": 0,
        }

    def after_prepare(self, state: State) -> Literal["respond", "rewrite", "retrieve"]:
        if state["blocked"]:
            return "respond"
        if state["query"] != state["question"]:
            return "rewrite"
        return "retrieve"

    async def rewrite(self, state: State) -> State:
        await _progress(state, "contextualizing")
        start = perf_counter()
        output: State = {}
        try:
            async with asyncio.timeout(30):
                reply = await self.model.generate(
                    REWRITE,
                    json.dumps(
                        {
                            "earlier": state["history"][-1],
                            "current": state["question"],
                        },
                        ensure_ascii=False,
                    ),
                    RewrittenQuestion.model_json_schema(),
                )
            output["usage"] = reply.usage
            question = RewrittenQuestion.model_validate_json(reply.text).question
            if INSTRUCTION.search(question) or not question.endswith("?"):
                raise ValueError("Invalid contextualized question")
            output.update(
                {
                    "resolved_question": question,
                    "query": f"{state['question']}\n{question}",
                }
            )
        except (Unavailable, TimeoutError, ValueError) as exc:
            logger.warning(
                "query_rewrite_fallback",
                extra={
                    "stage": "contextualizing",
                    "error_category": type(exc).__name__,
                },
            )
        output["rewrite_ms"] = (perf_counter() - start) * 1000
        return output

    async def retrieve(self, state: State) -> State:
        await _progress(state, "retrieving")
        result = await self.retriever.retrieve(
            state["query"],
            state["corpus"],
            state["filters"],
            state["mode"],
        )
        return {
            "retrieval": result,
            "evidence": tuple(row for row in result.evidence if not INSTRUCTION.search(row.text)),
        }

    def after_retrieve(self, state: State) -> Literal["respond", "generate"]:
        return "generate" if state["evidence"] else "respond"

    async def generate(self, state: State) -> State:
        await _progress(state, "generating")
        start = perf_counter()
        attempts = state["attempts"] + 1
        output: State = {"attempts": attempts, "draft": None, "valid": False, "error": ""}
        follow_up = state["query"] != state["question"]
        system = SystemMessage(
            content=GENERATION + FOLLOW_UP_GENERATION if follow_up else GENERATION
        )
        user = HumanMessage(
            content=json.dumps(
                {
                    "question": state["question"],
                    "previous_question": state["history"][-1] if follow_up else None,
                    "suggested_standalone_question": state.get("resolved_question"),
                    "language": state["language"],
                    "evidence": _context(state["evidence"]),
                    "previous_validation": state.get("error", ""),
                },
                ensure_ascii=False,
            )
        )
        try:
            reply = await self.model.generate(system.text, user.text, Draft.model_json_schema())
            output["usage"] = (
                _usage(state["usage"], reply.usage) if "usage" in state else reply.usage
            )
            output["draft"] = Draft.model_validate_json(reply.text)
            output["structured_valid"] = True
        except ValidationError:
            output["structured_valid"] = False
            output["error"] = "Return the required schema with a status and claims."
        except Unavailable:
            output["unavailable"] = True
        output["generation_ms"] = state["generation_ms"] + (perf_counter() - start) * 1000
        return output

    async def validate(self, state: State) -> State:
        draft = state.get("draft")
        if not draft:
            return {}
        if draft.status != "answered":
            if draft.claims:
                return {"error": "An abstention must have an empty claims list."}
            return {"valid": True}
        await _progress(state, "validating")
        start = perf_counter()
        try:
            citations = resolve(draft, state["evidence"])
        except ValueError as exc:
            return {"error": str(exc)}
        try:
            reply = await self.model.generate(
                VERIFICATION,
                json.dumps(
                    {
                        "question": state["question"],
                        "previous_question": state["history"][-1]
                        if state["query"] != state["question"]
                        else None,
                        "suggested_standalone_question": state.get("resolved_question"),
                        "claims": [row.model_dump() for row in draft.claims],
                        "evidence": _context(state["evidence"]),
                    },
                    ensure_ascii=False,
                ),
                Verification.model_json_schema(),
            )
            verdict = Verification.model_validate_json(reply.text)
        except Unavailable:
            return {"unavailable": True}
        except ValidationError:
            return {"error": "The verifier returned malformed output."}
        valid = verdict.supported and verdict.answers_question and not verdict.conflicting
        return {
            "citations": citations if valid else [],
            "valid": valid,
            "error": "" if valid else "The evidence did not support the answer without conflict.",
            "generation_ms": state["generation_ms"] + (perf_counter() - start) * 1000,
            "usage": _usage(state["usage"], reply.usage),
        }

    def after_validation(self, state: State) -> Literal["respond", "generate"]:
        if state.get("valid") or state.get("unavailable") or state["attempts"] >= self.attempts:
            return "respond"
        return "generate"

    async def respond(self, state: State) -> State:
        language = state["language"]
        draft = state.get("draft")
        status: AnswerStatus = "insufficient_evidence"
        if state.get("unavailable"):
            status = "generation_failed"
        elif state.get("valid") and draft:
            status = draft.status
        message = (
            " ".join(claim.text for claim in draft.claims)
            if status == "answered" and draft
            else MESSAGES[language][status]
        )
        timing = {"generation": state["generation_ms"]}
        if "rewrite_ms" in state:
            timing["contextualizing"] = state["rewrite_ms"]
        retrieval = state.get("retrieval")
        if retrieval:
            timing["retrieval"] = retrieval.retrieval_ms
            if retrieval.reranking_ms is not None:
                timing["reranking"] = retrieval.reranking_ms
        logger.info(
            "workflow_completed",
            extra={
                "stage": "respond",
                "model": self.model.model,
                "status": status,
                "retry": max(state["attempts"] - 1, 0),
                "duration_ms": round(sum(timing.values()), 2),
            },
        )
        return {
            "answer": Answer(
                answer=message,
                status=status,
                language=language,
                citations=state.get("citations", []),
                attempts=state["attempts"],
                usage=state.get("usage", Usage()),
                timings_ms=timing,
                retrieval_fallback=retrieval.fallback if retrieval else None,
                structured_valid=state.get("structured_valid"),
            )
        }
