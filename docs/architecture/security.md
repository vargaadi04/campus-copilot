# Security

The intended boundary is one local operator, authenticated university users, and an institution-wide approved corpus. Students can use shared published evidence and their own conversations. Administrators control the shared corpus and their own evaluation runs. The API checks roles and ownership in application code and SQL. It never uses the model's output to authorize an operation.

## Controls exercised

- JWT validation requires issuer, audience, subject, issuance, not-before, and expiration claims with a fixed HS256 algorithm. PostgreSQL supplies the current role on every authenticated request. Argon2id hashes passwords. The CLI uses a hidden password prompt for administrator creation.
- Redis applies atomic per-user and pre-authentication throttles. The documented Uvicorn entry points ignore proxy headers. A deployment with a reverse proxy must explicitly configure its trusted proxy addresses. Redis failure denies authenticated and authentication actions.
- The API limits body size before processing and bounds multipart file content, PDF page count, extracted text, and chunk count. Plain text and HTML require UTF-8. HTML extraction discards active elements and never evaluates scripts or fetches URLs. PDF uses scoped compressed-stream limits with external JBIG2 decoding disabled.
- Prompt inputs and passages remain data with explicit delimiters. The assistant has no tool execution surface. Known injection patterns are filtered, outputs must pass schemas, source references and quote checks run on the server, and a separate verifier call checks facts. Tests cover direct and indirect injection, forged citation IDs, unsupported numbers, and unsafe or oversized uploads.
- Cache keys include caller identity and corpus revision. SQL ownership checks precede any conversation cache lookup. Historical citations contain only excerpts already visible to the conversation owner.
- Service telemetry is disabled in the documented local inference setup. Structured application logs record IDs, stages, timings, and error categories. Credentials, bearer tokens, raw chat, and raw documents stay out of structured logs.

## Boundaries for wider use

The project uses loopback HTTP by default. A deployment beyond this boundary needs HTTPS, managed credentials, access reviews, and isolation for infrastructure services. Registration uses email as an account identifier without enrollment verification or a confirmation email. The dataset and regression tests exercise specific prompt injection patterns. Adversarial content and reasoning failures remain possible. Human review is required for consequential university decisions.

Versions and source content remain in PostgreSQL after retrieval retirement. Historical conversation records and citations are also retained. Operators introducing personal or protected information need a retention and erasure policy. Uploaded PDFs are handled by a dedicated worker with parser budgets. Stronger PDF isolation would require a subprocess with OS-level resource limits and a sandbox.

The raw local Python dependency audit reported PYSEC-2026-2447/CVE-2025-69872 twice for `diskcache 5.6.3`, a transitive dependency of Ragas. The advisory lists a CVSS 4 score of 5.2 and had no fixed version at verification. Campus Copilot supplies in-memory adapters and leaves Ragas disk cache storage disabled. `make audit` shows the raw result. The GitLab dependency audit scopes its exception to that advisory. This audit covers installed Python packages. [Dependency advisory](https://osv.dev/vulnerability/PYSEC-2026-2447)

PyPI-based auditing skipped the `torch 2.15.0+cpu` wheel from the PyTorch CPU index. A separate advisory query for the base `torch==2.15.0` release returned no known vulnerabilities. The uv lock includes the platform wheel hashes. The Python audit does not inventory operating-system packages in the container images.

The Compose infrastructure pins PostgreSQL 18.7, Redis 8.2.13, Qdrant 1.20.3, and Ollama 0.40.21 to include the published security fixes available on December 10, 2026. Data services stay on the project network. Ollama runs with cloud features disabled and the Hugging Face initialization step is the only app container that downloads HF weights. [PostgreSQL release](https://www.postgresql.org/about/news/postgresql-187-1712-1616-1520-1425-and-19-rc-2-released-3442/) · [Redis release](https://github.com/redis/redis/releases/tag/8.2.13) · [Qdrant release](https://github.com/qdrant/qdrant/releases/tag/v1.20.3) · [Ollama release](https://github.com/ollama/ollama/releases/tag/v0.40.21)

The OpenAI adapter requires explicit configuration and consent. The configured provider receives the question and relevant corpus excerpts when external inference is enabled. All delivered evaluation evidence comes from local Ollama. The external adapter was checked by static analysis. Live provider integration requires separate credentials and authorization.
