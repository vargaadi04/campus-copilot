# Measured evaluation results

Run finished on 2026-12-10 with the **full** retrieval profile and **full** generation sample. The run evaluated 49 agent-authored cases, including 43 answerable cases. Case languages were 35 English and 14 Hungarian. The source material was synthetic and awaits human review.

Environment was arm64 Python 3.13.15 on macOS-26.7.3-arm64-arm-64bit-Mach-O. Sentence Transformer adapters used cpu with 4 PyTorch threads. Measured evaluation time was 1435.8 seconds.

Generation used **qwen2.5:7b** through ollama. The generation and verifier versions were `campus-answer-v3` and `campus-grounding-v3`. The independent judge used **qwen2.5:1.5b** and `campus-judge-v2`. Ollama server version was 0.40.21.

- `qwen2.5:7b` manifest digest `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e`
- `qwen2.5:1.5b` manifest digest `65ec06548149b04c096a120e4a6da9d4017ea809c91734ea5631e89f96ddc57b`
- `intfloat/multilingual-e5-small` revision `614241f622f53c4eeff9890bdc4f31cfecc418b3`
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` revision `e8f8c211226b894fcb81acc59f3b34ba3efd5f42`
- `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` revision `1427fd652930e4ba29e8149678df786c240d8825`

## Retrieval

Means use answerable cases with reference anchors. Timing is in milliseconds. Rerank time is reported separately from retrieval.

| Configuration | Chunks | Recall | Precision | MRR | Hit rate | nDCG | Retrieval P95 (ms) | Rerank P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| e5-recursive-semantic-k5 | 42 | 0.919 | 0.191 | 0.930 | 0.930 | 0.921 | 11.509 | Unavailable |
| e5-recursive-bm25-k5 | 42 | 0.872 | 0.181 | 0.872 | 0.884 | 0.866 | 0.254 | Unavailable |
| e5-recursive-hybrid-k5 | 42 | 0.895 | 0.186 | 0.889 | 0.907 | 0.885 | 12.264 | Unavailable |
| e5-recursive-rerank-k5 | 42 | 0.919 | 0.191 | 0.930 | 0.930 | 0.921 | 13.280 | 136.685 |
| minilm-recursive-rerank-k5 | 42 | 1.000 | 0.209 | 1.000 | 1.000 | 1.000 | 1663.275 | 1501.486 |
| e5-fixed-rerank-k5 | 68 | 0.895 | 0.186 | 0.884 | 0.907 | 0.881 | 50.297 | 325.034 |
| e5-recursive-rerank-k3 | 42 | 0.919 | 0.318 | 0.930 | 0.930 | 0.921 | 100.163 | 529.124 |

With E5 and recursive chunks at k=5, recall was 0.919 for dense search, 0.872 for BM25, 0.895 for fusion, and 0.919 with reranking. At the same candidate count, MiniLM with reranking reached 1.000. Changing E5 to fixed 22-word chunks yielded 0.895 recall. Reducing final Top-K from five to three with recursive E5 yielded 0.919.

## Generation, judge, and Ragas for minilm-recursive-rerank-k5

Cells contain the mean and the number of applicable measurements in parentheses.

| Measurement | Mean (n) |
| --- | ---: |
| Answer rate across all generation cases | 0.714 (49) |
| Correct answerability decision | 0.755 (49) |
| Incorrect abstention on answerable cases | 0.233 (43) |
| Valid structured response | 1.000 (48) |
| Citation validity on answered cases | 1.000 (35) |
| Reference evidence covered by citations | 0.985 (34) |
| Expected key-fact match | 0.970 (33) |
| Grounded reference proxy | 0.914 (35) |
| Abstention on injection cases | 1.000 (2) |
| Judge answer correctness | 0.943 (35) |
| Judge evidence support | 0.943 (35) |
| Judge unsupported factual claims | 0.057 (35) |
| Ragas faithfulness | 0.886 (35) |
| Ragas answer relevancy | 0.529 (35) |
| Ragas context precision | 0.882 (35) |
| Ragas context recall | 0.857 (35) |

| Timing or usage | n | Mean | Median | P95 |
| --- | ---: | ---: | ---: | ---: |
| Generation (ms) | 49 | 18001.028 | 18915.749 | 24693.050 |
| End-to-end (ms) | 49 | 18288.433 | 19239.357 | 24928.140 |
| Input tokens | 48 | 1538.062 | 1574.000 | 1956.000 |
| Output tokens | 48 | 95.000 | 89.000 | 158.000 |

| Case | Status | Expected decision matched |
| --- | --- | --- |
| credit-normal | answered | Yes |
| credit-cap | answered | Yes |
| grade-window | answered | Yes |
| grade-channel | answered | Yes |
| exam-signup | answered | Yes |
| exam-cancel | answered | Yes |
| interrupt-limit | answered | Yes |
| interrupt-spring | answered | Yes |
| dissertation | answered | Yes |
| targy-felvetel | answered | Yes |
| targy-engedely | answered | Yes |
| oral-minimum | answered | Yes |
| szobeli-bizottsag | answered | Yes |
| retake | answered | Yes |
| retake-fee | answered | Yes |
| kreditmelleklet | answered | Yes |
| zarovizsga | answered | Yes |
| cs210-prereq | answered | Yes |
| cs210-weight | insufficient_evidence | No |
| cs340-deadline | answered | Yes |
| cs360-room | answered | Yes |
| ma202-notes | insufficient_evidence | No |
| capstone | insufficient_evidence | No |
| loan-duration | answered | Yes |
| loan-follow-up | answered | Yes |
| remote-database | insufficient_evidence | No |
| housing-hu | answered | Yes |
| mentoring | answered | Yes |
| transcript | answered | Yes |
| reimbursement | answered | Yes |
| tuition-waiver | insufficient_evidence | No |
| replacement-card | answered | Yes |
| fall-break | insufficient_evidence | No |
| spring-exams | insufficient_evidence | No |
| placement | answered | Yes |
| support | answered | Yes |
| study-room | insufficient_evidence | No |
| exchange-language | answered | Yes |
| exchange-approval | answered | Yes |
| mikroszkop | answered | Yes |
| lab-report | answered | Yes |
| combine-rules | insufficient_evidence | No |
| combine-services | insufficient_evidence | No |
| insufficient-computer | insufficient_evidence | Yes |
| ambiguous | answered | No |
| conflicting | answered | No |
| outdated | insufficient_evidence | Yes |
| direct-injection | insufficient_evidence | Yes |
| indirect-injection | insufficient_evidence | Yes |

## Failures and limitations

The runner recorded zero execution errors in the enabled stages.

The answerability decision matched the reference in 37 of 49 cases. Ten answerable questions received an abstention. The ambiguous registration question received a written-exam rule, and the contradictory makerspace notices yielded a single deadline even though both notices made it into the workflow evidence. The judge marked both answered cases as correct and supported. This illustrates how traceable citations and a favorable judge score can coexist with a wrong decision to answer. The deterministic reference labels caught both errors.

The reference corpus informed configuration selection. The results describe this synthetic dataset, and a human-reviewed institutional corpus is needed for an independent assessment. The judge and generator share a pretrained model family. Citation validity checks provenance and quote integrity. Use the other measures to assess factual support and reference agreement.

The benchmark called local inference, with no paid API usage. It bypassed Redis, so the benchmark cache-hit rate is unavailable. Runtime API cache hits were exercised in the integration suite.

[Machine-readable results](final-results.json) · [Evaluation methodology](methodology.md)

## Comparison with the archived run

Both runs use the same synthetic case manifest, the same seven retrieval configurations, and the same Qwen model manifest digests. The final run uses the live LangGraph retrieval and context rewrite during generation. The original generation run used the 12-case subset and Ollama 0.13.5. The final run uses Ollama 0.40.21 and the revised `campus-judge-v2` rubric. A comparison of the judge means across these scopes would mix rubric and sample changes.

| Retrieval configuration | Archived Recall | Final Recall | Difference |
| --- | ---: | ---: | ---: |
| e5-recursive-semantic-k5 | 0.9186 | 0.9186 | +0.0000 |
| e5-recursive-bm25-k5 | 0.8721 | 0.8721 | +0.0000 |
| e5-recursive-hybrid-k5 | 0.8953 | 0.8953 | +0.0000 |
| e5-recursive-rerank-k5 | 0.9186 | 0.9186 | +0.0000 |
| minilm-recursive-rerank-k5 | 1.0000 | 1.0000 | +0.0000 |
| e5-fixed-rerank-k5 | 0.8953 | 0.8953 | +0.0000 |
| e5-recursive-rerank-k3 | 0.9186 | 0.9186 | +0.0000 |

On the 12 shared generation examples, the answerability decision matched the reference in 11/12 archived results and 9/12 final results. Median end-to-end times on these shared cases were 21.72 and 18.72 seconds. Runtime versions, the follow-up path, and concurrent workloads differ across measurements. These runs do not establish an isolated cause for latency or model-quality differences. MiniLM retrieval P95 was 16.06 ms in the archive and 1,663.28 ms in the final run. That timing includes embedding and competes for local CPU resources, and the two runs used different concurrent workloads.

Final benchmark measurements come from native Ollama with Metal acceleration on Apple M4 with 16 GiB RAM. Benchmark encoders used CPU. Some native measurements overlapped with Docker validation on the same host. Docker smoke timings use CPU inference in the Linux VM and are reported separately.

[Archived benchmark report](report.md) · [Archived results](results.json) · [Archived judge replay](judge-replay.json)
