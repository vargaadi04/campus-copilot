# Campus Copilot

Campus Copilot answers student questions in Hungarian and English using a university document corpus. Students can check each factual claim against its source. When evidence is missing or conflicting, the assistant can abstain or ask for clarification.

The local stack combines FastAPI, Gradio, PostgreSQL, Redis, Qdrant, Sentence Transformers, and Ollama. BM25 and dense retrieval can be run independently or fused with Reciprocal Rank Fusion. A multilingual cross-encoder can rerank the fused candidates. LangGraph routes requests through structured generation, quote and citation checks, and factual verification. An isolated evaluation runner measures retrieval, answer quality, and latency.

## Quick start with Docker

Use Docker Engine with the Compose plugin and Python 3 for the credential generator. For the default 7B generator, budget 16 GB of host RAM, about 8 GiB for the Docker Desktop VM on macOS, and at least 25 GB of free disk for images, weights, and build cache. The Linux image uses CPU PyTorch on ARM64 and x86-64. First-time setup can take several minutes. On resource-constrained systems, `CAMPUS_LLM_MODEL=qwen2.5:3b` selects a smaller model with lower measured answer coverage in the earlier smoke trial.

```bash
python3 scripts/create_env.py
docker compose up --build
```

Compose runs Alembic and fetches the configured Ollama and Hugging Face models before starting the API and worker. Once model downloads are cached, `CAMPUS_MODEL_DOWNLOAD_OFFLINE=1` makes Hugging Face initialization use the cache. First-time setup requires network access. The API binds to [127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) and Gradio to [127.0.0.1:7860](http://127.0.0.1:7860). Infrastructure services stay on the Compose network.

Run `docker compose ps -a` to inspect startup and `curl -fsS http://127.0.0.1:8000/ready` to check PostgreSQL, Redis, Qdrant, and the configured model. The `migrate`, `ollama-models`, and `hf-models` services should exit with code 0 after setup. Docker uses PostgreSQL 18.7, Redis 8.2.13, Qdrant 1.20.3, and Ollama 0.40.21.

Create an administrator, then queue the original synthetic documents. Replace the sample email with the administrator account you want to use.

```bash
docker compose exec api campus bootstrap-admin --email admin@example.com
docker compose exec api campus seed --admin-email admin@example.com
docker compose logs -f worker
```

The worker indexes documents asynchronously. In Gradio, sign in and open **Document management** to see job states. A student can create an account using **Register**. Ask “How many credits does a full-time bachelor's student normally register for in a semester?” or “Mikor zárul a tárgyfelvételi időszak?”. Replies include the source identifier, title, section, and PDF page when available.

```bash
docker compose exec api alembic upgrade head
docker compose run --rm ollama-models
docker compose run --rm hf-models
docker compose stop
```

For an existing native `.env`, create a separate Compose file with `python3 scripts/create_env.py --output .env.compose` and use `docker compose --env-file .env.compose up --build`. Use the same environment file for subsequent Compose commands. Container startup requires a running Docker daemon. The implementation report records the local verification status.

For an isolated demo, add `-p campus-copilot-demo` to each Compose command. Compose assigns a separate network and new named volumes for that project. Stop any existing app using ports 8000 or 7860 before starting the demo. `docker compose stop` preserves the volumes. For pre-existing Qdrant data, follow the upstream stepwise migration guidance before changing the server version, or rebuild the index from retained PostgreSQL documents in a separate environment. [Qdrant upgrade guidance](https://qdrant.tech/documentation/guides/upgrades/)

## Native setup

Use Python 3.13 and uv. On an Apple Silicon Mac with PostgreSQL tools and a C build toolchain already available, the optional script downloads pinned Ollama and Qdrant binaries and builds Redis within `.local/`. The project services bind only to loopback and use their own data directories. Configure `.env` manually when using other installations.

```bash
uv sync --locked --all-extras
python3 scripts/create_env.py --native-macos
bash scripts/native-macos.sh install
bash scripts/native-macos.sh start
OLLAMA_HOST=127.0.0.1:51434 .local/tools/ollama-0.40.21/ollama pull qwen2.5:7b
OLLAMA_HOST=127.0.0.1:51434 .local/tools/ollama-0.40.21/ollama pull qwen2.5:1.5b
HF_HOME="$PWD/.local/cache/hf" HF_HUB_DISABLE_TELEMETRY=1 uv run campus models --all-embeddings
uv run alembic upgrade head
uv run campus bootstrap-admin --email admin@example.com
uv run campus seed --admin-email admin@example.com
```

Run the following commands in separate terminals from the project root.

```bash
HF_HUB_OFFLINE=1 uv run uvicorn campus_copilot.main:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log --no-proxy-headers
HF_HUB_OFFLINE=1 RAGAS_DO_NOT_TRACK=true uv run campus worker
uv run --extra frontend python frontend/app.py
```

Stop the foreground application processes with Ctrl-C, then run `bash scripts/native-macos.sh stop` for script-managed services. PostgreSQL uses port 55439, Redis 56379, Qdrant HTTP 56333, and Ollama 51434 in the native setup.

## Configure and verify

| Setting | Default or purpose |
| --- | --- |
| `CAMPUS_DB_URL` and `CAMPUS_JWT_SECRET` | Required for native execution. Use a PostgreSQL psycopg URL and a generated secret. |
| `CAMPUS_REDIS_URL` and `CAMPUS_QDRANT_URL` | Default to local ports 6379 and 6333. |
| `CAMPUS_OLLAMA_URL` | Defaults to local port 11434. |
| `CAMPUS_LLM_MODEL` and `CAMPUS_JUDGE_MODEL` | `qwen2.5:7b` and `qwen2.5:1.5b`. |
| `CAMPUS_EMBEDDING` | `minilm` or `e5`. Re-index the active documents after switching models. |
| `CAMPUS_EMBEDDING_BATCH` | Batch size shared by the embedding adapter and cross-encoder. Compose defaults to 4 to limit memory use while the 7B model is loaded. Native execution defaults to 16. |
| `CAMPUS_CHUNK_STRATEGY` | `recursive` or `fixed`. Defaults to 72 words with 14 words of overlap. Re-index to apply changes. |
| `CAMPUS_RETRIEVAL_MODE` | `semantic`, `bm25`, `hybrid`, or `hybrid_rerank`. |
| `CAMPUS_CANDIDATES`, `CAMPUS_TOP_K` | 12 candidates and 5 final chunks by default. Thresholds are optional and model-dependent. |
| `CAMPUS_AI_TIMEOUT` | 65 seconds per model call in the native setup. Compose defaults to 180 seconds for cold CPU model loads. |
| `CAMPUS_MAX_UPLOAD_BYTES`, `CAMPUS_MAX_PDF_PAGES` | The defaults are 8 MiB and 150 pages. |
| `CAMPUS_CACHE_TTL`, `CAMPUS_REQUESTS_PER_WINDOW` | Five-minute answer cache and 30 authenticated requests per 60-second window. |
| `CAMPUS_LLM_PROVIDER`, `CAMPUS_ALLOW_EXTERNAL_AI` | Select `openai`, set explicit consent to `true`, configure `CAMPUS_OPENAI_API_KEY`, and choose a compatible model to opt in on native runs. The default is local Ollama. |
| `CAMPUS_API_URL`, `CAMPUS_UI_HOST`, `CAMPUS_UI_PORT` | Gradio backend URL and listener settings. Native Gradio defaults to local port 7860. |

All backend settings and bounds are defined in [config.py](src/campus_copilot/core/config.py). A single Compose profile exposes only API and UI ports. For additional Compose runtime settings, extend the app environment mapping.

```bash
make lint format type test
uv run python scripts/test_local.py -m 'not real_model' --cov=campus_copilot
CAMPUS_RUN_REAL_MODELS=1 HF_HUB_OFFLINE=1 make real
HF_HUB_OFFLINE=1 RAGAS_DO_NOT_TRACK=true make evaluate
HF_HUB_OFFLINE=1 RAGAS_DO_NOT_TRACK=true make benchmark
```

The native integration test command uses the isolated `campus_test` database and temporary Qdrant collections. For other infrastructure, set `CAMPUS_TEST_DB_URL`, `CAMPUS_TEST_REDIS_URL`, and `CAMPUS_TEST_QDRANT_URL` before `make integration`. The test database name must end in `_test`. `make benchmark` runs all 49 generation cases and all seven retrieval configurations with the judge and Ragas. `--generation-smoke` limits generation to the 12 reference smoke cases while keeping the full retrieval comparison.

After the synthetic documents reach `indexed`, exercise the HTTP, Gradio, and worker entry points from a host terminal. The script prompts for the demo administrator password and creates isolated synthetic student accounts and a temporary document. Add `--evaluation` to wait for the real 12-case evaluation job and its persisted results.

```bash
uv sync --locked --all-extras
uv run --locked --all-extras python scripts/live_smoke.py \
  --admin-email admin@example.com --gradio http://127.0.0.1:7860 --evaluation
```

In a running Compose application, the following commands write the benchmark inside the worker container and copy it to the workspace.

```bash
docker compose exec worker campus evaluate --profile smoke --ragas --output /tmp/campus-smoke.json
mkdir -p .local/evaluation
docker compose cp worker:/tmp/campus-smoke.json .local/evaluation/compose-smoke.json
```

## Benchmark results

The December 10, 2026 run measured seven retrieval configurations and 49 generation cases on the synthetic corpus. MiniLM hybrid retrieval with reranking reached Recall@5 of 1.000 on the 43 answerable cases. Generation answered 33 of 43 answerable questions and abstained on 4 of 6 unanswerable questions. All 35 answers had valid citations. Median generation-path time was 19.24 seconds on native Apple M4 inference. The two incorrect answerability decisions on unanswerable questions involved ambiguity and conflicting sources. [Full benchmark, judge, Ragas, and archived comparison](docs/evaluation/final-report.md)

## API and implementation

Use `POST /api/v1/auth/register` and `POST /api/v1/auth/login` for a student account and bearer token. `POST /api/v1/chat` returns the validated result. `POST /api/v1/chat/stream` emits progress followed by the validated result or an error. Admins can upload PDF, UTF-8 HTML, and UTF-8 text via `POST /api/v1/documents` or the UI. Supply the official source identifier along with any known publication or effective date.

- [API examples and contracts](docs/api.md)
- [Data flow, persistence, lifecycle, and LangGraph](docs/architecture/overview.md)
- [Security controls and threat model](docs/architecture/security.md)
- [Architecture decisions](docs/decisions/decisions.md)
- [Evaluation methodology and dataset provenance](docs/evaluation/methodology.md)
- [Measured benchmark results](docs/evaluation/final-report.md)
- [Implementation and verification report](docs/implementation/report.md)

`src/campus_copilot/` contains the API, use cases, domain contracts, AI pipeline and infrastructure adapters. `frontend/` contains the API-driven Gradio client. `migrations/`, `data/`, `tests/` and `benchmarks/` hold schema history, synthetic sources and references, regression tests, and the evaluation entry point.

## Troubleshooting

- If `/ready` returns 503, inspect its dependency checklist. Make sure PostgreSQL migrations ran and the selected Ollama model is installed.
- If a document fails, open its version status for the worker error. Scanned PDFs require OCR before upload. A failed replacement leaves the preceding active version available.
- If semantic search is empty after a model switch, re-index documents under the selected embedding configuration. Avoid sharing the same database with workers configured for different embedding profiles.
- When the first chat is slow, check model loading and reranker timing. Native Ollama can use Apple Silicon acceleration. Docker on macOS typically runs inference inside its Linux environment and has different performance.
- Your samples represent a fictional institution. Provide authoritative local university sources and have a human review answers before using the system for academic decisions.
