# Agent memory and context graphs: the landscape (December 2026)

Compiled for Thirdwheel's context graph (see `04_context_graph.md`). All benchmark numbers are reported by vendors or authors; no independent leaderboard exists.

## Systems

| System | Model, updates, time | Retrieval | Isolation | Needs | License / status |
|---|---|---|---|---|---|
| [Graphiti](https://github.com/getzep/graphiti) / [Zep](https://arxiv.org/abs/2501.13956) | Episodes → entities and fact edges → communities. Bi-temporal edges (valid/invalid + created/expired). An LLM invalidates contradicted edges. Entity dedupe: exact → MinHash → LLM | BM25 + cosine + BFS, RRF/MMR/cross-encoder | `group_id` only; reference servers allow any caller any group | Neo4j/FalkorDB/Neptune, embedder, several LLM calls per write | Apache-2.0, 0.29 (pre-1.0); self-hosted Zep CE deprecated |
| [Mem0](https://docs.mem0.ai/migration/) | Since Apr 2026: single-pass add-only extraction. The ADD/UPDATE/DELETE/NOOP step from the [paper](https://arxiv.org/abs/2504.19413) is no longer the default. Graph memory removed from the OSS SDK | Semantic + BM25 + entity boost; optional rerank | user/agent/run ids | Vector store + embedder | Apache-2.0, 2.2 |
| [Cognee](https://github.com/topoteretes/cognee) | Entities, relations and chunks; ontologies | Graph / vector / hybrid | Tenants, roles, per-dataset permissions | Postgres-as-graph is a demo feature | Apache-2.0 |
| [GraphRAG](https://github.com/microsoft/graphrag) | Batch extraction, community reports | Global / local / DRIFT | None | Costly indexing | MIT, maintenance mode |
| [LightRAG](https://github.com/HKUDS/LightRAG) | Entity/relation graph + chunks, incremental | local/global/hybrid/mix | `workspace` | Postgres + Apache AGE, embeddings | MIT |
| [HippoRAG 2](https://arxiv.org/abs/2502.14802) | Triples; phrase and passage nodes | Personalized PageRank (damping 0.5) | None | Embedding model | MIT, research |
| [A-MEM](https://arxiv.org/abs/2502.12110) | Zettelkasten notes; links; memory evolution | kNN | None | Chroma + MiniLM | MIT, research |
| [Letta](https://github.com/letta-ai/letta) | Self-edited memory blocks; git-backed memory; sleep-time consolidation | Agent tools | Shared blocks | — | Apache-2.0; V1 server retired |
| [LangMem](https://github.com/langchain-ai/langmem) | Semantic / episodic / procedural | Store search | Namespaces | LangGraph store | MIT, pre-1.0 |
| [MIRIX-2.0](https://arxiv.org/abs/2611.12068) | Typed stores; full records as truth; offline merges | Postgres BM25 + vectors | Per user | Postgres | Apache-2.0 |
| [MemoryOS](https://arxiv.org/abs/2506.06326) / [MemOS](https://github.com/MemTensor/MemOS) | Tiers promoted by "heat" | Embeddings | Per user | Embedder | Apache-2.0 |
| [Memobase](https://github.com/memodb-io/memobase) | Profile slots + event timeline; batch extraction | Profile + events | Per user | FastAPI + Postgres + Redis | Apache-2.0 |
| [Supermemory](https://github.com/supermemoryai/supermemory) | Newer supersedes older; temporary facts expire | Hybrid | `containerTag` | Hosted or binary | MIT |
| [Mastra Observational Memory](https://mastra.ai/research/observational-memory) | Background agents append dated, prioritized notes | None: the log stays in context | Per thread | TypeScript | 2026 |
| [Neo4j agent-memory](https://github.com/neo4j-labs/agent-memory) | Short/long-term + reasoning traces | Vector + text + graph | Per user reads; MCP unauthenticated | Neo4j 5.26+ | Labs beta |
| [MIRA OS](https://github.com/taylorsatula/mira-OSS) | One endless thread; segments condensed into notes; decay by activity days; entity hubs | Lite mode: BM25 + graph traversal, no embeddings | Single user | Postgres 17, Valkey, Vault | **AGPL-3.0** (borrow ideas only) |

Infrastructure notes:
- **Kuzu** (embedded graph database) was archived in Oct 2025; LadybugDB is a fork.
- **Neo4j Relate** (embedded) launched in Nov 2026.
- **Apache AGE**, **pgvector** and a true BM25 extension (pg_textsearch, ParadeDB) each need a custom image on Railway.
- Postgres `ts_rank` has no IDF weighting, so compute BM25 in Python.

## What "Mira" most likely is

**MIRA OS** (taylorsatula/mira-OSS; Show HN, about 480 stars, AGPL). It is a persistent assistant with Postgres memory and decay counted in activity days. Its retrieval boosts links, entity types and upcoming dates, and its lite mode uses BM25 plus graph traversal with no embeddings. Possible confusions: MIRIX, claude-mira3, and the consumer "Mira" companion apps. Nothing named Mira exists in the owner's repositories; Mosaic has a character called Amira and a model alias called meera-memory.

## Benchmarks

- **[LongMemEval](https://arxiv.org/abs/2410.10813)** (500 questions):
  - Categories: information extraction, multi-session reasoning, temporal reasoning, knowledge updates, abstention.
  - Useful findings: index per conversational round; add extracted facts to the search keys (+9.4% recall); expand time references in the query; have the model list relevant notes before answering (up to +10 points).
- **[LoCoMo](https://arxiv.org/abs/2402.17753)** (about 300 turns, up to 35 sessions): disputed. Full context (about 73%) beat Mem0-graph (about 68%), and a filesystem agent scored 74%.
- **[BEAM](https://arxiv.org/abs/2510.27246)** (128K to 10M tokens): contradictions, ordering, updates, abstention.
- **[HaluMem](https://arxiv.org/abs/2511.03506):** invented memories at the extraction, update and answer stages; every system scored under 70% on answers.
- **[PersonaMem](https://arxiv.org/abs/2504.14225):** models track preference changes but apply the latest one only 30–50% of the time.
- **[EverMemBench](https://arxiv.org/abs/2602.01313)** (multi-party): who-said-what is hard; temporal reasoning needs explicit "this replaced that" links.
- **Simple baselines are competitive:**
  - Full context beats RAG memory for roughly the first 150 conversations ([ConvoMem](https://arxiv.org/abs/2511.10523)).
  - Plain BM25 is competitive in multi-party chat ([GroupMemBench](https://arxiv.org/abs/2605.14498)).

## Practices adopted for Thirdwheel

- Enforce visibility in the fetch, not the prompt ([ConfAIde](https://arxiv.org/abs/2310.17884)). Visibility comes from session type and explicit, revocable consent, never from an LLM classifier alone.
- Anything derived from facts takes the most restrictive visibility of its inputs.
- Verbatim-quote grounding; record who said it ("A says B…" is A's account).
- Bi-temporal supersession instead of overwriting; forget means actually deleting.
- Hybrid lexical + graph retrieval, plus pinned critical facts and upcoming dates.
- Evaluation categories: recall, multi-session, temporal/update, preference, abstention, forget compliance, consent, and leakage (target 0, checked in code).
