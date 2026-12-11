import argparse
import asyncio
import json
from dataclasses import asdict
from getpass import getpass
from pathlib import Path

from pydantic import EmailStr, TypeAdapter, ValidationError

from campus_copilot.ai.evaluation.dataset import load_samples
from campus_copilot.core.config import Settings
from campus_copilot.core.log import configure_logging
from campus_copilot.core.runtime import Runtime, embedding, reranker
from campus_copilot.domain.models import DomainError
from campus_copilot.infrastructure.accounts import Accounts


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Manage Campus Copilot development and evaluation")
    commands = root.add_subparsers(dest="command", required=True)
    create = commands.add_parser(
        "bootstrap-admin", help="Create an administrator using an interactive password"
    )
    create.add_argument("--email", required=True)
    load = commands.add_parser("seed", help="Queue the original synthetic sample documents")
    load.add_argument("--admin-email", required=True)
    load.add_argument("--include-adversarial", action="store_true")
    commands.add_parser("worker", help="Run the durable ingestion and evaluation worker")
    models = commands.add_parser(
        "models", help="Warm the configured multilingual models and check Ollama"
    )
    models.add_argument("--all-embeddings", action="store_true")
    commands.add_parser("gc", help="Collect obsolete Qdrant staging partitions")
    benchmark = commands.add_parser("evaluate", help="Run the isolated, real-model benchmark")
    benchmark.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    benchmark.add_argument("--ragas", action="store_true")
    benchmark.add_argument("--no-judge", action="store_true")
    benchmark.add_argument("--retrieval-only", action="store_true")
    benchmark.add_argument("--generation-smoke", action="store_true")
    benchmark.add_argument("--output", type=Path)
    return root


async def execute(args: argparse.Namespace, settings: Settings) -> None:
    if args.command == "worker":
        from campus_copilot.workers.worker import serve

        await serve(settings)
        return
    runtime = Runtime(settings)
    try:
        if args.command == "bootstrap-admin":
            email = TypeAdapter(EmailStr).validate_python(args.email)
            password = getpass("Administrator password: ")
            if not 12 <= len(password) <= 128 or password != getpass("Confirm password: "):
                raise ValueError("Passwords must match and contain 12–128 characters")
            user = runtime.auth.register(email, password, role="admin")
            print(json.dumps(asdict(user), default=str))
        elif args.command == "seed":
            identity = TypeAdapter(EmailStr).validate_python(args.admin_email).casefold()
            account = Accounts(runtime.db.sessions).authenticate_data(identity)
            if account is None or account[0].role != "admin":
                raise ValueError("Create the administrator before seeding")
            for _, upload in load_samples(settings.data_dir, args.include_adversarial):
                item = runtime.documents.stage(account[0].id, upload)
                print(json.dumps({"source": upload.source, **asdict(item)}, default=str))
        elif args.command == "models":
            encoder = embedding(settings)
            ranker = reranker(settings)
            await asyncio.to_thread(encoder.load)
            if args.all_embeddings:
                for key in ("e5", "minilm"):
                    if key != settings.embedding:
                        alternative = embedding(settings.model_copy(update={"embedding": key}))
                        await asyncio.to_thread(alternative.load)
            await asyncio.to_thread(ranker.load)
            state = {
                "embedding": encoder.name,
                "revision": encoder.revision,
                "generation_ready": await runtime.model.ready(),
                "judge_ready": await runtime.judge.ready(),
            }
            print(json.dumps(state))
            if not state["generation_ready"] or not state["judge_ready"]:
                raise ValueError("Pull the configured Ollama generation and judge models")
        elif args.command == "gc":
            from campus_copilot.workers.worker import collect

            print(json.dumps({"removed_partitions": await asyncio.to_thread(collect, runtime)}))
        elif args.command == "evaluate":
            from campus_copilot.ai.evaluation.runner import run

            results = await run(
                runtime,
                args.profile,
                judge_enabled=not args.no_judge,
                ragas_enabled=args.ragas,
                retrieval_only=args.retrieval_only,
                generation_smoke=args.generation_smoke,
            )
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                payload = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)
                args.output.write_text(payload + "\n", encoding="utf-8")
            print(json.dumps(results["summary"], ensure_ascii=False, indent=2, allow_nan=False))
            if any(
                row
                for row in results["cases"]
                if row["errors"].get("retrieval") or row["errors"].get("generation")
            ):
                raise ValueError("The benchmark recorded retrieval or generation errors")
    finally:
        await runtime.close()


def main() -> None:
    args = parser().parse_args()
    configure_logging()
    try:
        asyncio.run(execute(args, Settings()))
    except (DomainError, ValueError, ValidationError, FileNotFoundError) as exc:
        if isinstance(exc, ValidationError):
            raise SystemExit("Check required configuration or input fields.") from None
        raise SystemExit(str(exc)) from None
    except KeyboardInterrupt:
        raise SystemExit(130) from None
