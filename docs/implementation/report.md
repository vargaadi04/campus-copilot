# Campus Copilot implementation and verification

Campus Copilot runs as a local, bilingual university RAG application. FastAPI provides authenticated operations, Gradio provides the student and administrator interface, and a database-backed worker processes document and evaluation jobs. PostgreSQL owns accounts, evidence metadata, conversations, and document lifecycle. Qdrant stores isolated vector collections and Redis handles throttling and the short-lived answer cache. Ollama is the default language model provider, with an opt-in OpenAI adapter.

## December 10, 2026 verification

The host was an Apple M4 Mac with 16 GiB RAM. Docker Desktop ran Linux ARM64 with 7.748 GiB allocated to the VM, Docker Engine 29.10.1, and Compose 5.8.1. The checks used a fresh source copy with independently generated credentials and a Compose project with five new named volumes. The local Git index has no commits, so the clean copy used the current tracked and unignored source files. Existing native data and Docker volumes were kept.

| Change | Evidence and locations |
| --- | --- |
| Linux ARM64 build | `pyproject.toml` and `uv.lock` select the CPU PyTorch index for both supported Linux architectures. The ARM64 build succeeded. `Dockerfile` mounts the uv cache during build, so it remains outside the resulting image layers. The app image went from 5.80 GB to 3.31 GB as reported by Docker across the two QA builds. |
| Patched infrastructure | `docker-compose.yml`, `.gitlab-ci.yml`, and `scripts/native-macos.sh` specify the updated services where applicable. `qdrant-client` tracks the server minor version. The Docker PostgreSQL volume uses the 18-series data directory and reached revision `0001`. The clean model volume fetched both default Ollama model manifests. |
| Expired job ownership | `Documents.owns` checks job state, attempt, and unexpired ownership while holding the job row lock. `tests/integration/test_worker.py` rejects renewal and activation before a replacement claim and verifies the replacement can finish. A second test verifies that four simultaneous claims yield one lease. |
| Live generation evaluation | `Workflow.run_with_evidence` exposes the evidence used by the normal graph. `_case` in `ai/evaluation/runner.py` uses that evidence for generation scoring and retains the controlled retrieval query for seven-way comparison. `tests/unit/test_evaluation.py` exercises a follow-up that requires a rewrite to find its passage. |
| Timeout contract | `tests/unit/test_llm.py` verifies that the Ollama adapter passes the configured HTTP read timeout and maps a provider read timeout to a typed unavailable error. |
| Reproducible checks | `scripts/live_smoke.py` exercises the real document lifecycle and optional durable evaluation. `make benchmark` runs all 49 generation cases. `benchmarks/report.py` links to the actual input artifact. |

The macOS and Linux ARM64 deterministic suites each passed all 44 selected tests, with 3 real-model cases deselected in those runs. Each run covered 34 unit and AI-contract cases and 10 PostgreSQL, Redis, Qdrant, deterministic API E2E, and security cases. Linux Python 3.13.18 completed the suite in 15.10 seconds. Statement coverage for `campus_copilot` was 79% with 528 of 2,470 statements uncovered. Lock verification, installed dependency consistency, Ruff lint and formatting, and mypy passed. Mypy checked 52 source files. The raw Python dependency audit exited 1 for two entries sharing one advisory ID on the same package. The scoped CI audit exited 0 with that exception. [Security and scope](../architecture/security.md)

The first live Docker chat failed while Ollama was still loading the 7B model. The API's 65-second HTTP timeout caused Ollama to cancel the load. Compose now allows up to 180 seconds per model call and retains the native 65-second default. Gradio now receives SIGINT from Compose, which its server shutdown loop handles. The complete container flow and failure recovery timings are captured separately from the native evaluation.

The repeated Docker flow passed with the default 7B model on CPU. Nine seeded text and HTML sources became indexed. FastAPI returned a quoted English answer and a Hungarian SSE answer. Gradio signed in both roles, rendered a cited answer, and retrieved live document and version status. The smoke checks verified feedback, private history, student access restrictions, invalid request handling, and HTTP 429 behavior. A PDF upload returned page 1 provenance. A duplicate upload reused the version, a failed HTML replacement preserved the active PDF, and an indexed text replacement changed both the answer and cited version on a cache miss. Re-indexing added another version. Deletion removed the source from fresh retrieval.

| Docker API timing | Initial successful smoke | Final reduced-batch smoke |
| --- | ---: | ---: |
| First cited English answer with cold loading | 187.86 s | 44.04 s |
| Identical English request with cache hit | 8.39 ms | 7.99 ms |
| Hungarian SSE answer | 180.19 s | 37.46 s |
| PDF citation answer with warm models and cold answer cache | 78.59 s | 15.60 s |
| Identical PDF question with cache hit | 5.50 ms | 2.89 ms |

Both smoke runs used the 7.748 GiB Docker VM. The first scripted sequence had 3 cache hits in 8 chat requests and deliberately included repeated queries, a source update, and a source deletion. Native evaluation was active on the host for part of that run. Differences in host load and model state limit comparison between smoke runs. The separate migration database passed `upgrade head`, `alembic check`, `downgrade base`, and a second upgrade. It finished at revision `0001`.

All seven long-running services restarted with the same five volumes. PostgreSQL retained 10 conversations, one feedback record and 41 chunk rows at the restart checkpoint. Redis recovered an AOF verification marker, and an uncached cited answer returned in 47.51 seconds after recovery. Gradio logged its handled SIGINT shutdown. A prior restart probe reached an overly short 150-second timeout in the test client even though the API ultimately produced an answer. The repeated probe used a client timeout longer than the model workflow.

Stopping Redis caused authenticated requests to fail closed. Stopping PostgreSQL surfaced HTTP 503. Stopping Qdrant made `/ready` and uncached retrieval return 503. A document submitted during that interruption indexed on worker attempt 2 after Qdrant returned. Stopping Ollama produced `generation_failed` with empty citations and a failed model readiness check. Service recovery was checked after each interruption. Fault injection was confined to the scratch Compose project.

The first Docker evaluation exceeded the VM's memory budget. Docker recorded an out-of-memory event for Ollama, and the daemon stopped responding. After Docker Desktop restarted, PostgreSQL still held the evaluation and its first claim. The Compose profile now defaults to a batch size of four for embeddings and reranking and limits glibc's allocation arenas to two. The QA probe expired the interrupted test lease in PostgreSQL to avoid waiting out the normal lease duration. The worker reclaimed the same job and finished on attempt 2 in 363.54 seconds. The API returned all 84 persisted rows for 12 cases across seven configurations, including 12 generation results and zero execution errors.

After recovery, `CAMPUS_MODEL_DOWNLOAD_OFFLINE=1 docker compose up --no-build --wait` completed from the populated model volumes. The migration and model initialization jobs exited successfully, and all long-running services passed Compose readiness. The complete bilingual HTTP and Gradio smoke sequence passed again on the final reduced-batch profile.

A separate clean start used the final source and configuration, a new credential file, and five newly created volumes. `docker compose up --build --wait` took 4 minutes 44.86 seconds with the Docker build cache available. Both Ollama weights and the Hugging Face weights were downloaded into empty volumes. All three initialization jobs exited with code 0, PostgreSQL reached Alembic revision `0001`, the API returned readiness for all four dependencies, and Gradio returned HTTP success. The QA stacks were stopped after verification and their volumes were retained.

The three real-model pytest cases passed natively in 146.26 seconds with Ollama 0.40.21. Both multilingual embeddings, the cross-encoder, bilingual grounded answers, a qualified follow-up, and the isolated real retrieval benchmark were covered. An older native Qdrant instance emitted client-version warnings when the test fixtures constructed runtimes. Those cases used embedded Qdrant for benchmark and generation data. Server integration against Qdrant 1.20.3 passed in the Docker suite.

The project has no authorized GitLab remote or runner in this workspace. The local checks exercise the configured jobs' tools. Execution within GitLab, runner service provisioning, and Docker-in-Docker privileges still require a configured runner. The manual real-model job requires the local weights, Ollama access, and required runtime environment variables.

The verification workspace retains the execution evidence under `.local/final-qa/`, including `docker-ci-final.log`, `pytest-real-final.log`, `docker-dependency-audit.log`, `docker-evaluation-result.json`, `docker-smoke-result.json`, and `release-final-cold.log`. The detailed benchmark results are part of the project documentation. [Final benchmark data](../evaluation/final-results.json)

## Implementation and review

| Phase | Delivered and reviewed |
| --- | --- |
| Discovery | Inspected the empty workspace, local toolchain, hardware, available dependencies, and model metadata. Locked the dependency graph with uv. |
| Ingestion and backend | Implemented PDF, HTML and UTF-8 text ingestion, immutable versions, duplicate detection, staged activation, deletion, and re-indexing. Added FastAPI schemas, JWT authentication, ownership, feedback, and migrations. |
| Retrieval and generation | Implemented dense and BM25 retrieval, rank fusion, metadata filters, two pinned multilingual models, two chunk layouts, a multilingual cross-encoder, and typed LangGraph routing. Verified server-resolved citations and refusal paths. |
| Evaluation | Wrote 49 reference cases over 13 original synthetic sources. Implemented controlled retrieval benchmarking, deterministic answer and citation metrics, a local structured judge, four Ragas scorers, and JSON and Markdown artifacts. |
| Reliability and infrastructure | Added durable jobs with lease fencing, Redis throttles and cache revisions, structured logs, health checks, bounded parsing, a Gradio frontend, Docker Compose, and GitLab CI. |
| Final review | Checked SQL transactions, authorization, retry/cancellation behavior, prompt/data boundaries, provenance, resource limits, tests, and setup instructions. Added regression checks for false rejection of course identifiers and inference waiting past a reranker timeout. |

The default generator changed from Qwen2.5 3B to 7B after the first real-model trial abstained on all six answerable smoke cases. The default embedding changed to MiniLM after the controlled synthetic comparison. The production-style validation flow retains a bounded retry for schema, citation, or factual verification failures.

## Archived native verification

The host was Apple M4 arm64, 16 GiB RAM, and Python 3.13.15. PostgreSQL 18.6, Redis 8.2.3, Qdrant 1.16.2, and Ollama 0.13.5 ran in the project-local native environment. Ollama reported GPU execution for the 7B model on this host. The benchmark embeddings and cross-encoder ran on CPU.

| Check | Result |
| --- | --- |
| Deterministic unit and AI contracts | 32 passed |
| PostgreSQL, Redis and Qdrant integration, deterministic API E2E and security | 9 passed |
| Backend statement coverage | 77% across the 41 deterministic tests |
| Real-model regression | 3 passed in 97.2 seconds in the final run. Both multilingual encoders, the cross-encoder, bilingual cited answers, a qualified follow-up, abstention, and the real retrieval benchmark ran. |
| Migrations | Upgrade reached revision 0001. Alembic reported schema parity. Upgrade and downgrade were exercised on the isolated pre-seed database. |
| Ruff and mypy | Lint and formatting checks passed. Mypy passed for 52 source files. |
| Dependency lock and consistency | `uv lock --check` and `uv pip check` passed. |
| Docker Compose | At baseline, standalone Compose v2 validated the configuration and the daemon was unavailable. The December verification above used Docker Desktop. |
| GitLab CI | The baseline pipeline definition parsed and its native equivalents ran locally. No GitLab runner executed the pipeline. |

The live smoke check exercised the normal FastAPI, Gradio, and worker entry points. It passed readiness, student registration and login, a cited English reply, a validated Hungarian SSE reply, Redis cache reuse, SQL-backed conversation history and feedback, Gradio sign-in and source rendering, and an uploaded PDF that produced a page 1 citation. The smoke check removed its own PDF afterward. Under concurrent benchmark load, the first English and Hungarian HTTP replies took 41.4 and 58.7 seconds, respectively. A separate authenticated evaluation request ran all 12 smoke cases across seven configurations. Its durable job advanced from pending to processing and succeeded on its first attempt in 379.3 seconds. The API returned its persisted case results with zero configured execution errors.

## Evaluation

The December full run completed all 343 retrieval case/configuration combinations and all 49 generation cases with the final evaluation workflow. The judge and all four Ragas scorers returned results for all 35 answered cases. The runner recorded zero execution errors. The model answered 33 of 43 answerable questions and abstained on 4 of 6 unanswerable ones. All 35 returned answers had valid citations. The ambiguous registration and conflicting notice cases still need stronger answerability and conflict detection. The earlier smoke subset achieved 11/12 correct answerability decisions, compared with 9/12 for the final run on those same cases. [Full results and measured comparison](../evaluation/final-report.md)

### Archived baseline

The measured run compared seven configurations over 49 cases (35 English and 14 Hungarian). On the 43 answerable retrieval cases, the selected MiniLM hybrid reranker reached Recall@5 of 1.000, compared with 0.919 for E5 semantic retrieval, 0.872 for BM25, and 0.895 for E5 hybrid fusion. The miniature corpus informed the default choice, so these numbers are descriptive.

The 12-case generation sample answered five of six answerable questions and abstained on all six unanswerable questions. All five answers returned valid citations. Four matched all required reference facts. The model omitted one rule in a two-part question and abstained on a Hungarian follow-up. Median end-to-end response time was 21.7 seconds and P95 was 45.7 seconds under some concurrent Ollama load.

The final workflow adds a bounded context rewrite and keeps the original follow-up question primary. In a separate live regression, Campus Copilot returned the normal 30-credit rule, then correctly cited the 36-credit maximum when the user asked “And with academic adviser approval?”. The archived 49-case benchmark predates this rewrite. The targeted check and the final real-model regression used the revised workflow. The original measurements remain archived.

The original judge rubric returned implausible unsupported-claim counts. The revised rubric rescored five saved answers using their citation quotes and section metadata. It assessed all five as supported, but still missed the incomplete two-part response. The key-fact metric exposed that omission. The 49-case benchmark results retain the original judge readings. The replay records the revised judgments separately.

See the [measured evaluation](../evaluation/report.md), [machine-readable results](../evaluation/results.json), [judge replay](../evaluation/judge-replay.json), and [methodology](../evaluation/methodology.md) for model revisions, sample counts, timings, and scores.

## Security and remaining work

Verified role enforcement, invalid and expired bearer tokens, private conversation and feedback ownership, per-user cache isolation, atomic Redis throttling, bounded uploads, direct and indirect prompt injection fixtures, source quote checking, fabricated citation rejection, and active-version filtering. The raw Python dependency audit reported PYSEC-2026-2447 twice for the same unpatched Ragas dependency, `diskcache`. Campus Copilot supplies in-memory adapters and leaves that disk storage feature disabled. The scoped audit passed with the advisory exception documented. [Security design](../architecture/security.md)

The OpenAI adapter has no live paid-provider verification. The dataset awaits independent human review and has synthetic provenance. The default conversation context uses bounded recent questions. OCR, institution identity verification, and automated retention and erasure are outside the implemented local scope.

The project remains in the workspace. Development created no Git commits, remote repositories, package uploads, or deployments. Runtime credentials were generated locally and excluded from project artifacts.

## Acceptance status by capability

| Status | Capability |
| --- | --- |
| Executed successfully | Clean ARM64 image build and Compose initialization, project-local volume creation, health checks, actual PDF/HTML/TXT indexing, versioning and deletion, English and Hungarian grounding, SSE, the real Gradio client, authorization, Redis cache and rate limits, PostgreSQL and Qdrant integration tests, Docker evaluation recovery with 84 persisted rows, and the 49-case native benchmark with all seven retrieval configurations and all applicable Ragas and judge scores. |
| Implemented with documented accuracy limits | The conditional graph can ask for clarification or abstain and rejects invalid citations. The final reference set exposed incorrect ambiguity and conflict decisions and missed answers. The benchmark labels capture those outcomes independently of the judge. |
| Configured without end-to-end verification | GitLab runner execution with Docker-in-Docker privileges, paid OpenAI inference with user credentials, and migration of a pre-existing older Qdrant volume. |
| Outside the current delivery | OCR for scanned PDFs, a dedicated evaluation dashboard, institution identity verification, human-reviewed evaluation data, production hosting, and an automated retention policy. |

The execution results establish the local portfolio workflow and its measured quality limits. They do not establish correctness for all answerability conditions or readiness for academic decision-making.

## Files changed in the final QA pass

- Runtime and dependencies — `Dockerfile`, `docker-compose.yml`, `.gitlab-ci.yml`, `pyproject.toml`, `uv.lock`, `Makefile`, and `scripts/native-macos.sh`.
- Workflow and ownership — `src/campus_copilot/ai/workflow.py`, `src/campus_copilot/ai/evaluation/runner.py`, and `src/campus_copilot/infrastructure/documents.py`.
- Verification — `tests/unit/test_evaluation.py`, `tests/unit/test_llm.py`, `tests/integration/test_worker.py`, `scripts/live_smoke.py`, and `benchmarks/report.py`.
- Documentation and evidence — `README.md`, `docs/architecture/overview.md`, `docs/architecture/security.md`, this report, `docs/implementation/progress.md`, `docs/evaluation/methodology.md`, `docs/evaluation/report.md`, and the new final evaluation report and JSON results.

## Repeat the setup and checks

```bash
python3 scripts/create_env.py
docker compose up --build
docker compose exec api alembic upgrade head
docker compose run --rm ollama-models
docker compose run --rm hf-models
docker compose exec api campus bootstrap-admin --email admin@example.com
docker compose exec api campus seed --admin-email admin@example.com
```

Open Gradio on http://127.0.0.1:7860. For the verified native setup, follow the [native setup](../../README.md#native-setup).

```bash
uv sync --locked --all-extras
make lint format type test
uv run python scripts/test_local.py -m 'not real_model' --cov=campus_copilot
HF_HUB_OFFLINE=1 CAMPUS_RUN_REAL_MODELS=1 make real
HF_HUB_OFFLINE=1 RAGAS_DO_NOT_TRACK=true make evaluate
HF_HUB_OFFLINE=1 RAGAS_DO_NOT_TRACK=true make benchmark
uv run python benchmarks/rejudge.py docs/evaluation/results.json docs/evaluation/judge-replay.json
uv run python benchmarks/report.py docs/evaluation/results.json docs/evaluation/report.md \
  --judge-replay docs/evaluation/judge-replay.json
```

The GitLab service integration job requires isolated PostgreSQL, Redis, and Qdrant containers. The build job uses a privileged Docker-in-Docker runner. The manual real-model job requires a runner with preloaded Ollama and Hugging Face model caches, enough memory, and local application settings. GitLab CI contains no deploy or artifact-upload step.

## Portfolio-ready experience

- Built a local bilingual university RAG assistant using FastAPI, Gradio, LangGraph, Ollama, and multilingual Sentence Transformers.
- Implemented durable, versioned ingestion using PostgreSQL and Qdrant with atomic activation, recoverable job leases, and historical citation snapshots.
- Implemented and benchmarked semantic, BM25, hybrid rank fusion, and multilingual cross-encoder retrieval across two encoders and two chunk layouts.
- Verified JWT role enforcement, private conversation isolation, Redis rate limiting, and corpus-aware caching against isolated PostgreSQL, Redis, and Qdrant services.
