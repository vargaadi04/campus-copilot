# Campus Copilot architecture

```mermaid
flowchart LR
    UI[Gradio] --> API[FastAPI v1]
    API --> APP[Application services]
    APP --> GRAPH[LangGraph]
    GRAPH --> RET[Dense search, BM25, RRF, reranker]
    GRAPH --> LLM[Language model port]
    APP --> PG[(PostgreSQL)]
    APP --> CACHE[(Redis)]
    RET --> V[(Qdrant)]
    RET --> PG
    LLM --> O[Ollama]
    LLM -. explicit consent .-> X[OpenAI]
    W[Durable worker] --> PG
    W --> V
    W --> E[Isolated benchmark]
```

The API handles input validation, HTTP status, JWT extraction, and SSE. Application code owns use cases and persistence boundaries. Domain modules define the evidence, canonical citation, lease, and provider contracts. The composition root supplies SQL, cache, model, and vector implementations. Files within each layer are grouped by behavior. Dedicated subpackages are reserved for the evaluation subsystem and other code with multiple related modules.

FastAPI offloads SQL and inference work to threads or uses asynchronous clients. PyTorch models load lazily once per process. Ollama requests have bounded timeouts and retry one HTTP 503 with a short backoff. Reranking has a timeout, a bounded execution slot, and an observable fallback. A Qdrant failure or exhausted model provider request yields a dependency error or explicit generation failure.

## Persistence

| Table | Responsibility and relationships |
| --- | --- |
| `users` | Unique case-folded email, Argon2id hash, and constrained student/admin role |
| `conversations` | Owner, short display title, timestamps, optimistic turn counter |
| `messages` and `citations` | Ordered chat records and server-resolved citation snapshots linked to historical chunks |
| `feedback` | One updatable ±1 rating per user and assistant message |
| `documents` and `document_versions` | Unique source identifier, active version pointer, immutable source bytes, content hash, metadata, ordinal, and lifecycle state |
| `document_chunks` | Text and provenance per immutable version, including page and section when available |
| `corpus_state` | Singleton cache revision and synchronization point for corpus mutations |
| `jobs` and `vector_stages` | Durable claim attempts, lease expiry, retry eligibility, vector partition catalog |
| `evaluation_runs` and `evaluation_results` | Benchmark owner, profile, summary, and one result per case and configuration |

Alembic creates the schema and the corpus singleton. Chat reads owner-scoped user turns before inference and opens a short transaction afterward to commit the pair of messages and citations. A per-conversation counter detects overlapping turns. The corpus revision is checked again inside the commit. If documents changed during inference or a cache read, the service tries once against the new snapshot.

## Indexing lifecycle

```mermaid
stateDiagram-v2
    [*] --> Pending
    Pending --> Processing: claim a lease
    Processing --> Pending: transient failure and backoff
    Processing --> Failed: permanent failure or exhausted attempts
    Processing --> Indexed: acknowledged Qdrant write and SQL activation
    Indexed --> Deleted: document retired
    Pending --> Deleted: document retired
    Processing --> Deleted: document retired
    Failed --> Deleted: document retired
```

PostgreSQL is the authority for visibility. An ingestion job creates text and vectors for its version, records an attempt-specific staging partition, and writes Qdrant points with acknowledgment. Activation then inserts the chunk rows, flips the document pointer, increments the corpus revision, and completes the job in a single PostgreSQL transaction. A request searches only partitions associated with current pointers and resolves Qdrant hits against PostgreSQL evidence. A failed update therefore preserves the prior version. Old citations retain their metadata and source quotes.

The worker claims jobs with `FOR UPDATE SKIP LOCKED` and renews the lease while processing. A locked job row must match the attempt and still have time remaining before it can renew, stage, activate, or complete an evaluation. An expired lease can be reclaimed. Retries write different partitions and retain stable chunk IDs within a version. The worker periodically removes inactive terminal staging partitions after a grace period. `campus gc` can run the same sweep manually. A failed collection sweep is retried in later polls. Restore PostgreSQL and Qdrant backups together or re-index stored documents to rebuild missing vectors.

Content is normalized to Unicode NFC. Readers preserve HTML and text headings and derive PDF pages from physical page positions. Originals stay in PostgreSQL for re-indexing. Recursive chunking prefers sentence boundaries inside heading sections. Fixed chunking uses word windows inside the same sections. Both can shorten passages to fit the selected tokenizer, cap document pages and text, and keep configured overlap within the window. OCR and remote fetching are outside the ingestion pipeline.

## Retrieval and generation

Dense search uses cosine FP32 vectors. E5 uses normalized 384-dimensional vectors and `query:` or `passage:` prefixes with a 512-token input budget. MiniLM uses normalized 384-dimensional vectors with a 128-token input budget and no prefixes. Their Qdrant collection names contain the model key and pinned revision. Long passages are shortened before embedding. Overlong queries are trimmed from the tail, and the event is logged. The default cross-encoder evaluates the query and passage together with a 512-token pair limit. Generation receives at most 1,800 characters per retrieved passage inside a 6,144-token Ollama context. [MiniLM model card](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) · [Multilingual E5-small model card](https://huggingface.co/intfloat/multilingual-e5-small) · [Cross-encoder model card](https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1)

BM25Okapi rebuilds a process-local index when the active corpus revision changes. Tokenization case-folds Unicode and preserves Hungarian accents. It uses no Hungarian stemming, lemmatization, or compound splitting. The parser applies category and language filters in both retrievers. Hybrid mode fuses ranks with RRF at offset 60, and rerank mode scores the top candidates with the cross-encoder.

```mermaid
flowchart LR
    Start --> Prepare
    Prepare -->|blocked instruction| Abstain
    Prepare -->|contextual follow-up| Rewrite
    Prepare --> Retrieve
    Rewrite --> Retrieve
    Retrieve -->|empty usable evidence| Abstain
    Retrieve --> Generate
    Generate --> Validate
    Validate -->|valid answer or abstention| Respond
    Validate -->|repairable and budget remains| Generate
    Validate -->|unsupported or conflicting| Abstain
    Validate -->|provider failure| ServiceError
```

Language and a bounded previous user question help contextualize follow-ups. A guarded rewrite node turns an elliptical follow-up into a standalone question. It falls back to the original question with the previous topic if the call times out or returns an invalid rewrite. Previous assistant messages never become evidence. A claim references a retrieved chunk by a prompt-local integer. The server verifies the quote against the chunk and checks digit-form values before resolving canonical citation metadata. A second structured model call checks entailment, relevance, and contradictions across the visible evidence. Dates are stored as given. There is no general policy for superseding an expired rule when documents omit effective or expiry information. Conflicting and outdated cases depend on retrieved context and verification.

Redis uses atomic fixed-window throttles and expires only validated successful answer entries. Cache material includes the user, normalized question, user-turn history, corpus revision, language, filters, settings, model space, and prompt versions. Separate per-user keys and the revision check at commit prevent cross-user and stale answers. Redis throttling fails closed. Cache errors are logged and generation can proceed if the throttle succeeded.

## Runtime and evaluation isolation

Compose initializes PostgreSQL with an Alembic job and prepares Ollama and Hugging Face model volumes before the API accepts traffic. The worker shares the API configuration and model files. Its own process loads the weights for indexing on demand. Compose limits embedding and reranking batches to four by default and limits glibc's allocation arenas to two. Ollama runs one model with one parallel generation request. The API and frontend publish loopback ports. The data services have internal Compose DNS names and named volumes. The Linux image uses the CPU PyTorch wheel on ARM64 and x86-64.

The benchmark runs the same graph as the API for generation and records its selected evidence. Controlled retrieval comparisons use temporary local Qdrant collections. The runner completes generation before starting sampled or full applicable scoring to avoid repeated 7B and 1.5B model switches. The isolated benchmark bypasses HTTP request caching. [Evaluation methodology](../evaluation/methodology.md)
