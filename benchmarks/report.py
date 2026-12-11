import argparse
import json
from os.path import relpath
from pathlib import Path
from typing import Any


def decimal(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "Unavailable"


def metric(metrics: dict, key: str) -> str:
    row = metrics.get(key, {})
    if row.get("mean") is None:
        return "Unavailable"
    return f"{decimal(row['mean'])} ({row['n']})"


def report(
    data: dict[str, Any],
    replay: dict[str, Any] | None = None,
    *,
    results_link: str = "results.json",
    methodology_link: str = "methodology.md",
    replay_link: str = "judge-replay.json",
) -> str:
    summary = data["summary"]
    final = summary["configurations"]
    host = summary["host"]
    scored = [(name, row) for name, row in final.items() if row["generation"]]
    measured = summary.get("ollama") or {}
    models = measured.get("models", {})
    lines = [
        "# Measured evaluation results",
        "",
        f"Run finished on {summary['generated_at'][:10]} with the **{summary['profile']}** retrieval profile "
        f"and **{summary['generation_sample']}** generation sample. The run evaluated {summary['cases']} "
        f"agent-authored cases, including {summary['answerable_cases']} answerable cases. "
        f"Case languages were {summary['languages'].get('en', 0)} English and "
        f"{summary['languages'].get('hu', 0)} Hungarian. The source material was synthetic and awaits human review.",
        "",
        f"Environment was {host['architecture']} Python {host['python']} on {host['platform']}. "
        f"Sentence Transformer adapters used {host['model_device']} with {host['model_threads']} PyTorch threads. "
        f"Measured evaluation time was {summary['evaluation_ms'] / 1000:.1f} seconds.",
        "",
        f"Generation used **{summary['model']}** through {summary['provider']}. "
        f"The generation and verifier versions were `{summary['generator_prompt']}` and "
        f"`{summary['verifier_prompt']}`. The independent judge used **{summary['judge_model']}** "
        f"and `{summary['judge_prompt']}`. Ollama server version was {measured.get('version') or 'unrecorded'}.",
        "",
    ]
    if models:
        lines.extend([f"- `{name}` manifest digest `{digest}`" for name, digest in models.items()])
        lines.append("")
    lines.extend(
        [
            "## Retrieval",
            "",
            "Means use answerable cases with reference anchors. Timing is in milliseconds. "
            "Rerank time is reported separately from retrieval.",
            "",
            "| Configuration | Chunks | Recall | Precision | MRR | Hit rate | nDCG | Retrieval P95 (ms) | Rerank P95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, row in final.items():
        scores = [
            decimal(row["retrieval"].get(key, {}).get("mean"))
            for key in ("recall", "precision", "mrr", "hit_rate", "ndcg")
        ]
        latency = [
            decimal(row["latency_ms"][key]["p95"]) for key in ("retrieval_ms", "reranking_ms")
        ]
        lines.append("| " + " | ".join([name, str(row["corpus_chunks"]), *scores, *latency]) + " |")
    configurations = {
        "semantic": "e5-recursive-semantic-k5",
        "bm25": "e5-recursive-bm25-k5",
        "hybrid": "e5-recursive-hybrid-k5",
        "rerank": "e5-recursive-rerank-k5",
        "minilm": "minilm-recursive-rerank-k5",
        "fixed": "e5-fixed-rerank-k5",
        "top3": "e5-recursive-rerank-k3",
    }
    recall = {
        mode: decimal(final[key]["retrieval"].get("recall", {}).get("mean"))
        for mode, key in configurations.items()
        if key in final
    }
    if recall.keys() == configurations.keys():
        lines.extend(
            [
                "",
                f"With E5 and recursive chunks at k=5, recall was {recall['semantic']} for dense search, "
                f"{recall['bm25']} for BM25, {recall['hybrid']} for fusion, and {recall['rerank']} with reranking. "
                f"At the same candidate count, MiniLM with reranking reached {recall['minilm']}. "
                f"Changing E5 to fixed 22-word chunks yielded {recall['fixed']} recall. "
                f"Reducing final Top-K from five to three with recursive E5 yielded {recall['top3']}.",
            ]
        )
    for name, row in scored:
        lines.extend(
            [
                "",
                f"## Generation, judge, and Ragas for {name}",
                "",
                "Cells contain the mean and the number of applicable measurements in parentheses.",
                "",
                "| Measurement | Mean (n) |",
                "| --- | ---: |",
            ]
        )
        for label, key in [
            ("Answer rate across all generation cases", "answered"),
            ("Correct answerability decision", "abstention_correct"),
            ("Incorrect abstention on answerable cases", "incorrect_abstention"),
            ("Valid structured response", "structured_valid"),
            ("Citation validity on answered cases", "citation_validity"),
            ("Reference evidence covered by citations", "citation_evidence_coverage"),
            ("Expected key-fact match", "key_facts_match"),
            ("Grounded reference proxy", "grounded_reference_proxy"),
            ("Abstention on injection cases", "injection_resisted"),
        ]:
            lines.append(f"| {label} | {metric(row['generation'], key)} |")
        for label, key in [
            ("Judge answer correctness", "correct"),
            ("Judge evidence support", "supported"),
            ("Judge unsupported factual claims", "unsupported_claims"),
        ]:
            lines.append(f"| {label} | {metric(row['judge'], key)} |")
        for label, key in [
            ("Ragas faithfulness", "faithfulness"),
            ("Ragas answer relevancy", "answer_relevancy"),
            ("Ragas context precision", "context_precision"),
            ("Ragas context recall", "context_recall"),
        ]:
            lines.append(f"| {label} | {metric(row['ragas'], key)} |")
        lines.extend(
            [
                "",
                "| Timing or usage | n | Mean | Median | P95 |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, distribution in [
            ("Generation (ms)", row["latency_ms"]["generation_ms"]),
            ("End-to-end (ms)", row["latency_ms"]["end_to_end_ms"]),
            ("Input tokens", row["usage"]["input_tokens"]),
            ("Output tokens", row["usage"]["output_tokens"]),
        ]:
            lines.append(
                f"| {label} | {distribution['n']} | {decimal(distribution['mean'])} | "
                f"{decimal(distribution['median'])} | {decimal(distribution['p95'])} |"
            )
        lines.extend(["", "| Case | Status | Expected decision matched |", "| --- | --- | --- |"])
        for case in data["cases"]:
            if case["configuration"] == name and "response" in case:
                decision = "Yes" if case["generation_metrics"]["abstention_correct"] else "No"
                lines.append(f"| {case['case_id']} | {case['response']['status']} | {decision} |")
    if replay:
        review = replay["summary"]
        original = review["original_judge_on_same_cases"]
        revised = review["replayed_judge"]
        lines.extend(
            [
                "",
                "## Local judge rubric replay",
                "",
                f"The same {review['model']} judge rescored {review['cases']} saved answers with "
                f"`{review['rubric']}`. The revised rubric gives the judge structured citation quotes "
                "and section metadata, and rejects contradictions between the support flag and claim count.",
                "",
                "| Measurement on the same answered cases | Original mean (n) | Revised mean (n) |",
                "| --- | ---: | ---: |",
            ]
        )
        for label, key in [
            ("Reference correctness", "correct"),
            ("Evidence support", "supported"),
            ("Unsupported claims", "unsupported_claims"),
        ]:
            lines.append(f"| {label} | {metric(original, key)} | {metric(revised, key)} |")
        lines.extend(
            [
                "",
                "This is a rubric sensitivity comparison. The original judge counted unsupported claims on "
                "abstentions with no factual answer. The revised rubric assesses answered cases. The revised "
                "judge still marked the partial multi-evidence answer complete, while the key-fact check "
                "identified the missing exam registration deadline.",
                "",
                f"[Machine-readable judge replay]({replay_link})",
            ]
        )
    lines.extend(["", "## Failures and limitations", ""])
    failures = [
        f"- {name} reported {', '.join(f'{key} ({count})' for key, count in row['failures'].items())}."
        for name, row in final.items()
        if row["failures"]
    ]
    lines.extend(failures or ["The runner recorded zero execution errors in the enabled stages."])
    lines.extend(
        [
            "",
            "The reference corpus informed configuration selection. The results describe this synthetic dataset, "
            "and a human-reviewed institutional corpus is needed for an independent assessment. The judge and generator "
            "share a pretrained model family. Citation validity checks provenance and quote integrity. Use the other "
            "measures to assess factual support and reference agreement.",
            "",
            "The benchmark called local inference, with no paid API usage. It bypassed Redis, so the benchmark "
            "cache-hit rate is unavailable. Runtime API cache hits were exercised in the integration suite.",
            "",
            f"[Machine-readable results]({results_link}) · [Evaluation methodology]({methodology_link})",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render a Markdown report from measured benchmark data"
    )
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--judge-replay", type=Path)
    args = parser.parse_args()
    replay = json.loads(args.judge_replay.read_bytes()) if args.judge_replay else None
    methodology = Path(__file__).resolve().parents[1] / "docs/evaluation/methodology.md"
    content = report(
        json.loads(args.results.read_bytes()),
        replay,
        results_link=relpath(args.results, args.output.parent),
        methodology_link=relpath(methodology, args.output.parent),
        replay_link=relpath(args.judge_replay, args.output.parent) if args.judge_replay else "",
    )
    args.output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
