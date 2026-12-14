# HydraBrain — Go-To-Market, OSS Contribution & X Article Package

## 1. Go-To-Market (50% of Judging Weight)

### The Buyer & Burning Pain
- **Primary ICP:** VP of Engineering, Staff/Principal Engineers, Technical Program Managers, and M&A Technical Due Diligence teams at 150–5,000 person software companies.
- **Concrete painful moment:** Inheriting a product, triaging a P0 customer escalation, or running M&A technical due diligence across Slack, GitHub PRs, Jira/Bug trackers, PRDs, and meeting transcripts.
- **Why incumbents fail (Glean, ChatGPT Enterprise, Notion AI):** Flat vector RAG retrieves similar-looking snippets. It fails catastrophically on:
  1. **Cross-system multi-hop joins** (*"Which engineer authored the most PR fixes for bugs customers later reopened?"* — Vector RAG scores **0%**).
  2. **Entity disambiguation** (98.87% of employees in HERB share colliding names; vector search merges two Alice Davises into one).
  3. **Temporal supersession** (citing a reverted PR or a superseded v1 PRD because its wording looks identical to v3).
  4. **The precision–abstention trap** (even with identical abstention prompts, Vector RAG either falsely abstains on **53.5%–56.6%** of answerable questions on Gemini 4 Neon / GPT-6.3 Astra or hallucinates on **55.6%** of unanswerable questions on Claude Opus 4.5; HydraBrain proves 0 qualifying paths exist and emits a `CERTIFIED ABSTENTION`).

### Pricing & Unit Economics
- **Wedge:** Self-serve **Read-Only MCP Server** (`make mcp`) plugging directly into Claude Code, Cursor, and Codex over a company's GitHub + Slack + Docs workspace (zero write permissions, isolated HydraDB namespace per product/repo).
- **Pricing:**
  - **Team:** $499/mo (up to 5 product namespaces, GitHub + Slack + Docs connectors, MCP + Evidence-Path Studio).
  - **Enterprise:** $2,500–$8,000/mo ($30k–$96k ACV) with SSO, per-product ACL isolation, audit-ready citation exports, and bitemporal `as_of` compliance replay.
- **Infra advantage of HydraDB:** Object-storage-native graph persistence cuts always-on graph DB hosting cost by >5× vs RAM-bound Neo4j clusters, allowing one isolated namespace per product/customer.

---

## 2. Verified SelfGraph OSS PR Candidates ($50 Bonus Prize)

Both verified live against `hydra-db/selfgraph@main` (commit `ab2c77bb`) with runnable regression tests in `tests/test_selfgraph_hydradb.py`:
1. **PR #1 (Correctness + Performance):** Fix `HydraDBStore.create_edges` (`src/selfgraph/stores/hydradb.py:1009-1024`) missing `AND NOT (NOT r.id IN $ids)` predicate in its probe query (causing false-positive synchronous `REMOVE` write flushes on every new edge once a source has any retired edge) + batching `$sources`/`ends` by `_SEEK_BATCH` / `_WRITE_BATCH`.
2. **PR #2 (O(N+E) → O(namespaces) Scalability):** Replace full-graph row streaming in `HydraDBStore.count_nodes_by_ns` and `count_edges_by_ns` (`src/selfgraph/stores/hydradb.py:917-936`) with HydraDB 0.5.0 native server-side `count(*)` aggregation.

---

## 3. Published X Article Package ($50 Bonus Prize)

Full publication-ready draft: **[docs/X_ARTICLE.md](X_ARTICLE.md)** (backed by **[docs/MULTI_MODEL_BENCHMARK_REPORT.md](MULTI_MODEL_BENCHMARK_REPORT.md)** and **[docs/multi_model_benchmark.json](multi_model_benchmark.json)**).

**Title:** *"Why Enterprise RAG Fails Even With Frontier Models — And How a Bitemporal Knowledge Graph Beats It Across Gemini, GPT, and Claude"*
- Leads with the 3-model same-LLM held-out benchmark (`n = 240`, uniform v2 scorer): **Gemini 4 Neon 67.47%** (vs. 47.01% Vector RAG), **OpenAI GPT-6.3 Astra 66.89%** (vs. 45.57%), **Claude Opus 4.5 53.82%** (vs. 23.33%), **2.59×–2.84× Answerable F1**, **100% URL F1** (Neon/Astra), **90–94% PR F1**, **−52.5% median input tokens**, and **−38% cost/Q** — plus **30/30 (100%)** deterministic product wins (`n = 1,514`, **41.19%** vs. 9.82% held-out).
- Walks through 3 side-by-side Evidence-Path Studio failure modes (multi-hop reopened bug attribution in `ContextForce`, bitemporal `as_of=2026-07-05` PRD supersession in `ActionGenie`, and certified abstention vs. silent hallucination) with live Cloudflare Studio + Fumadocs links and zero-key `make eval` / `make eval-score` reproduction commands.
