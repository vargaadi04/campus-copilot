# Architecture decision records

All decisions below are implemented. The measured model and retrieval trade-offs appear in the benchmark report.

| Record | Decision | Consequence |
| --- | --- | --- |
| ADR-01 PostgreSQL | Use relational persistence with Alembic and explicit transactions for accounts, documents, conversations, and evaluations. | Active versions and chat commit boundaries have a single source of truth. Long model calls run outside SQL transactions. |
| ADR-02 Qdrant | Use cosine collections isolated by embedding model and revision. | Model changes require re-indexing. PostgreSQL resolves the authoritative text and citation fields. |
| ADR-03 Hybrid search | Use BM25Okapi, dense top-k, and RRF with a fixed rank offset. | Rankings combine independently of their incompatible raw score ranges. |
| ADR-04 Multilingual encoders | Ship revision-pinned MiniLM and E5-small. Start with MiniLM after the controlled synthetic comparison. | Both run locally on CPU. E5's prefixes and each model's token budget require distinct preprocessing. |
| ADR-05 Reranking | Run a multilingual cross-encoder on a bounded fused candidate list. | Gains depend on candidate recall. Fallbacks and timeout costs remain observable. |
| ADR-06 Generation | Compile a typed LangGraph with conditional routing and bounded repairs. | Evaluation can exercise abstention, unavailable providers, invalid references, and accepted answers as separate paths. |
| ADR-07 Cross-store consistency | Stage vector writes under a leased job attempt and activate atomically in PostgreSQL. | Obsolete partitions can be collected later. Historical metadata stays accessible from message citations. |
| ADR-08 Answer cache | Use a short-lived Redis key bound to corpus revision, user, history, model, configuration, and prompts. | Corpus updates invalidate logically at commit without scanning Redis. |
| ADR-09 Inference | Use local Ollama by default. Supply an explicitly enabled OpenAI adapter. | Local benchmarking uses zero paid inference. The 7B default trades memory and time for better answer coverage than the first 3B run. |
| ADR-10 Citations | Require a per-claim verbatim quote and a retrieved reference, then verify factual support. | The server controls citation metadata. Semantic support still depends on the verifier and retrieval quality. |
| ADR-11 Evaluation | Use stable, provenance-bearing anchors with an independent evaluation runner and a smaller separate local judge. | Different chunk layouts can be scored against the same facts. Subjective measures and synthetic provenance stay explicit. |
