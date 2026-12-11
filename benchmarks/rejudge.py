import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

from campus_copilot.ai.evaluation.dataset import load_cases
from campus_copilot.ai.evaluation.judges import RUBRIC_VERSION, assess
from campus_copilot.ai.evaluation.metrics import averages
from campus_copilot.core.config import Settings
from campus_copilot.core.runtime import Runtime
from campus_copilot.domain.models import Answer, Unavailable


async def rejudge(source: Path, output: Path) -> None:
    data = json.loads(source.read_bytes())
    runtime = Runtime(Settings())
    started = perf_counter()
    try:
        cases = {case.id: case for case in load_cases(runtime.settings.data_dir)}
        if not await runtime.judge.ready():
            raise Unavailable("Install the configured local judge before rescoring")
        rows = []
        for row in data["cases"]:
            if row.get("response", {}).get("status") != "answered":
                continue
            response = Answer.model_validate(row["response"])
            result = {
                "case_id": row["case_id"],
                "configuration": row["configuration"],
                "original": row.get("judge"),
                "review": None,
                "error": None,
            }
            try:
                assessed = await assess(runtime.judge, cases[row["case_id"]], response)
                result["review"] = assessed.model_dump()
            except (ValidationError, Unavailable) as exc:
                result["error"] = type(exc).__name__
            rows.append(result)
            print(result["case_id"], result["review"] or result["error"], flush=True)
        summary = {
            "rubric": RUBRIC_VERSION,
            "judged_at": datetime.now(UTC).isoformat(),
            "compared_to": data["summary"]["judge_prompt"],
            "corpus_run": data["summary"]["generated_at"],
            "model": runtime.judge.model,
            "cases": len(rows),
            "elapsed_ms": round((perf_counter() - started) * 1000, 3),
            "replayed_judge": averages([row["review"] for row in rows if row["review"]]),
            "original_judge_on_same_cases": averages(
                [row["original"] for row in rows if row["original"]]
            ),
        }
        output.write_text(
            json.dumps({"summary": summary, "cases": rows}, indent=2, allow_nan=False) + "\n"
        )
    finally:
        await runtime.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply the refined local judge to saved answered cases"
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asyncio.run(rejudge(args.input, args.output))


if __name__ == "__main__":
    main()
