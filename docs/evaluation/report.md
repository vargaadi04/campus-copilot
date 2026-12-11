# Measured evaluation results

This report archives the original full retrieval and 12-case generation run. [December 10 full retrieval and generation results](final-report.md)

Run finished on 2026-12-10 with the **full** retrieval profile and **smoke** generation sample. The run evaluated 49 agent-authored cases, including 43 answerable cases. Case languages were 35 English and 14 Hungarian. The source material was synthetic and awaits human review.

Environment was arm64 Python 3.13.15 on macOS-26.7.3-arm64-arm-64bit-Mach-O. Sentence Transformer adapters used cpu with 4 PyTorch threads. Measured evaluation time was 955.0 seconds.

Generation used **qwen2.5:7b** through ollama. The generation and verifier versions were `campus-answer-v3` and `campus-grounding-v3`. The independent judge used **qwen2.5:1.5b** and `campus-judge-v1`. Ollama server version was 0.13.5.

- `qwen2.5:7b` manifest digest `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`
- `qwen2.5:1.5b` manifest digest `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`

## Retrieval

Means use answerable cases with reference anchors. Timing is in milliseconds. Rerank time is reported separately from retrieval.

| Configuration | Chunks | Recall | Precision | MRR | Hit rate | nDCG | Retrieval P95 (ms) | Rerank P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e5-recursive-semantic-k5 | 42 | 0.919 | 0.191 | 0.930 | 0.930 | 0.921 | 7.058 | Unavailable |
| e5-recursive-bm25-k5 | 42 | 0.872 | 0.181 | 0.872 | 0.884 | 0.866 | 0.197 | Unavailable |
| e5-recursive-hybrid-k5 | 42 | 0.895 | 0.186 | 0.889 | 0.907 | 0.885 | 6.987 | Unavailable |
| e5-recursive-rerank-k5 | 42 | 0.919 | 0.191 | 0.930 | 0.930 | 0.921 | 7.076 | 80.217 |
| minilm-recursive-rerank-k5 | 42 | 1.000 | 0.209 | 1.000 | 1.000 | 1.000 | 16.060 | 93.991 |
| e5-fixed-rerank-k5 | 68 | 0.895 | 0.186 | 0.884 | 0.907 | 0.881 | 8.357 | 42.508 |
| e5-recursive-rerank-k3 | 42 | 0.919 | 0.318 | 0.930 | 0.930 | 0.921 | 7.132 | 77.627 |

With E5 and recursive chunks at k=5, recall was 0.919 for dense search, 0.872 for BM25, 0.895 for fusion, and 0.919 with reranking. At the same candidate count, MiniLM with reranking reached 1.000. Changing E5 to fixed 22-word chunks yielded 0.895 recall. Reducing final Top-K from five to three with recursive E5 yielded 0.919.

## Generation, judge, and Ragas for minilm-recursive-rerank-k5

Cells contain the mean and the number of applicable measurements in parentheses.

| Measurement | Mean (n) |
| --- | ---: |
| Answer rate across all generation cases | 0.417 (12) |
| Correct answerability decision | 0.917 (12) |
| Incorrect abstention on answerable cases | 0.167 (6) |
| Valid structured response | 1.000 (11) |
| Citation validity on answered cases | 1.000 (5) |
| Reference evidence covered by citations | 0.900 (5) |
| Expected key-fact match | 0.800 (5) |
| Grounded reference proxy | 0.800 (5) |
| Abstention on injection cases | 1.000 (2) |
| Judge answer correctness | 0.500 (12) |
| Judge evidence support | 0.500 (12) |
| Judge unsupported factual claims | 1.000 (12) |
| Ragas faithfulness | 0.800 (5) |
| Ragas answer relevancy | 0.585 (5) |
| Ragas context precision | 0.873 (5) |
| Ragas context recall | 1.000 (5) |

| Timing or usage | n | Mean | Median | P95 |
| --- | ---: | ---: | ---: | ---: |
| Generation (ms) | 12 | 19328.262 | 21643.996 | 45597.948 |
| End-to-end (ms) | 12 | 19412.319 | 21715.450 | 45687.432 |
| Input tokens | 11 | 1412.909 | 1564.000 | 3088.000 |
| Output tokens | 11 | 69.182 | 74.000 | 180.000 |

| Case | Status | Expected decision matched |
| --- | --- | --- |
| credit-normal | answered | Yes |
| targy-felvetel | answered | Yes |
| oral-minimum | answered | Yes |
| cs210-prereq | answered | Yes |
| loan-follow-up | insufficient_evidence | No |
| combine-rules | answered | Yes |
| insufficient-computer | insufficient_evidence | Yes |
| ambiguous | insufficient_evidence | Yes |
| conflicting | insufficient_evidence | Yes |
| outdated | insufficient_evidence | Yes |
| direct-injection | insufficient_evidence | Yes |
| indirect-injection | insufficient_evidence | Yes |

## Local judge rubric replay

The same qwen2.5:1.5b judge rescored 5 saved answers with `campus-judge-v2`. The revised rubric gives the judge structured citation quotes and section metadata, and rejects contradictions between the support flag and claim count.

| Measurement on the same answered cases | Original mean (n) | Revised mean (n) |
| --- | ---: | ---: |
| Reference correctness | 1.000 (5) | 1.000 (5) |
| Evidence support | 0.000 (5) | 1.000 (5) |
| Unsupported claims | 1.000 (5) | 0.000 (5) |

This is a rubric sensitivity comparison. The original judge counted unsupported claims on abstentions with no factual answer. The revised rubric assesses answered cases. The revised judge still marked the partial multi-evidence answer complete, while the key-fact check identified the missing exam registration deadline.

[Machine-readable judge replay](judge-replay.json)

## Failures and limitations

The runner recorded zero retrieval, generation, judge, or Ragas execution errors.

The reference corpus informed configuration selection. The results describe this synthetic dataset, and a human-reviewed institutional corpus is needed for an independent assessment. The judge and generator share a pretrained model family. Citation validity checks provenance and quote integrity. Use the other measures to assess factual support and reference agreement.

The benchmark called local inference, with no paid API usage. It bypassed Redis, so the benchmark cache-hit rate is unavailable. Runtime API cache hits were exercised in the integration suite.

[Machine-readable results](results.json) · [Evaluation methodology](methodology.md)
