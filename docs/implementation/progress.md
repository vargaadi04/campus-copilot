# Implementation progress

The project implements the layered FastAPI backend, asynchronous document lifecycle, bilingual LangGraph workflow, API-driven Gradio client, evaluation tooling, Compose stack, and local GitLab CI configuration. [Architecture](../architecture/overview.md)

## Verification record

- The original native implementation completed the deterministic suite, three real-model regressions, a bilingual HTTP and Gradio smoke check, and a 12-case durable evaluation job. The original evaluation ran all 49 retrieval cases across seven configurations and generated answers for the 12-case smoke subset. [Archived benchmark](../evaluation/report.md)
- The December 10, 2026 verification used Docker Desktop on Apple M4 with 16 GiB of host RAM and a 7.748 GiB Linux ARM64 VM. Docker and native test state are isolated. Existing native data and Compose volumes were retained.
- The QA changes include CPU PyTorch on Linux ARM64, security patch versions of the infrastructure images, expiry enforcement in the worker lease, and live LangGraph retrieval during generation evaluation. [Implementation report](report.md)
- The QA run passed 44 deterministic cases on native macOS and Linux ARM64, plus three native real-model cases. The final benchmark recorded all 343 retrieval case/configuration combinations, 49 generation results, and judge and Ragas scores for all 35 answered cases. [Full evaluation report](../evaluation/final-report.md)
- The default Docker stack passed a real multilingual smoke run and restart check. The isolated interruption exercises verified readiness, error behavior, and a successful worker retry after Qdrant returned. [Docker verification](report.md#december-10-2026-verification)
- The Docker evaluation initially ran out of VM memory. The reduced-batch profile completed the recovered job on its second attempt and persisted all 84 results. [Docker verification](report.md#december-10-2026-verification)
- The final release profile passed both an offline restart and a clean source-copy build with five new volumes. The clean start downloaded the default weights, migrated the database, and reached readiness in 4 minutes 44.86 seconds on this host. [Docker verification](report.md#december-10-2026-verification)

## Resume local verification

Python tooling, native binaries, credentials, and model caches can live under the ignored `.local/` and `.venv/` directories. Native PostgreSQL uses port 55439, Redis 56379, Qdrant HTTP 56333, and Ollama 51434. Keep `.env`, demo account credentials, and local service data out of source artifacts.

Use the [Docker quick start](../../README.md#quick-start-with-docker), the [verification commands](../../README.md#configure-and-verify), and the [benchmark methodology](../evaluation/methodology.md) for a new run. The workspace has a local Git index for reviewing the diff. No commits or remotes were created during final verification.
