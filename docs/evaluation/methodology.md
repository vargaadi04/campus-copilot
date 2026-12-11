# Evaluation methodology

The reference set contains 49 agent-authored questions and 13 original synthetic sources. The set includes 43 answerable cases. Its sources model an imaginary university and contain no student records. The 9 ordinary source files are in `data/samples/`. The 4 special fixtures cover conflicting notices, a superseded term, and indirect injection. Each JSON case references an original source, heading, and evidence string where applicable. Independent human review is pending. To evaluate real institutional materials, ingest locally obtained copies or write a separate manifest when redistribution rights allow it.

The **smoke** profile has 12 cases, split evenly between answerable and unanswerable. The **full** profile has all 49. `--generation-smoke` combines full retrieval measurement with generation for the smoke subset. Retrieval compares four E5 strategies on the same passages and Top-K, then varies one of the embedding model, the chunk strategy and size together, or Top-K. Only the selected production-style configuration runs generation per execution. The benchmark builds temporary Qdrant collections apart from the live corpus and caches.

```bash
mkdir -p .local/evaluation
HF_HUB_OFFLINE=1 RAGAS_DO_NOT_TRACK=true uv run --locked --all-extras campus evaluate \
  --profile full --ragas --output .local/evaluation/full.json
uv run --locked python benchmarks/report.py .local/evaluation/full.json .local/evaluation/full.md
```

## Retrieval metrics

Expected evidence is keyed by source, heading, and an exact normalized passage fragment. A chunk can match an anchor across chunk layouts. Repeated overlapping matches count once. Recall is the fraction of reference anchors found in the Top-K. Precision is the fraction of Top-K ranks that add a new reference match. Hit rate counts at least one match, and MRR uses the reciprocal rank of the first match. nDCG compares discounted gains from retrieved ranks to the ideal ordering of reference grades. Full-run retrieval averages use the 43 answerable cases with anchors.

## Generation metrics

The deterministic measurements include status and abstention correctness, valid response structure, citation identity and excerpt checks, matching reference evidence, and expected key-fact string checks. A grounded-reference proxy requires valid citations, all reference anchors cited, and expected facts present. This proxy measures agreement with the synthetic reference and can miss unsupported details or paraphrases that use different strings.

The archived benchmark used `campus-judge-v1`. Replaying the same answered cases exposed sensitivity to rubric wording and citation context. Current runs use Qwen2.5 1.5B with `campus-judge-v2` on answered cases for reference correctness, evidence support, and a count of unsupported claims. A deterministic metric scores abstention separately. Standalone retrieval comparisons use deterministic topic hints so every configuration starts from the same query. Generation executes the live LangGraph path, including contextual query rewriting. The generation result stores the IDs of the evidence actually supplied to the workflow and scores citations and context against those passages. The runner finishes the generation phase before switching Ollama to the judge and Ragas model. The judge and generator are different model sizes from the same pretrained family. Ragas 0.4.4 uses the local structured adapter for faithfulness, answer relevancy, context precision, and context recall on answered cases. Answer relevancy uses one reverse-generated question and multilingual E5 embeddings. Each scorer reports its valid sample count. Failed measurements retain their error category in the case row.

Stage timing uses a monotonic wall clock. Retrieval includes embedding and filtering, and reranking is timed separately. Generation includes the generator and successful verifier calls. End-to-end time measures the benchmark query through a final answer and excludes the independent judge and Ragas scoring. Evaluation run time includes those metrics. P95 uses nearest-rank percentiles. Local Ollama token counters are recorded when available. External API cost and answer-cache hit rate are unavailable in the isolated benchmark.

Use the JSON output for individual assumptions, citations, source orders, latencies, and scoring errors. The dataset informed the choice of the default embedding. Benchmark differences describe this synthetic corpus and need confirmation on an independent, human-reviewed set.

The archived benchmark ran alongside the native API and real-model checks for part of its scoring phase. Its generation latencies can include time queued in Ollama. The local model and sample counts are documented to make repeat measurements interpretable. [Ragas 0.4 metrics documentation](https://docs.ragas.io/en/v0.4.4/howtos/migrations/migrate_from_v03_to_v04/)
