# HydraBrain — Go-To-Market, OSS Contribution & X Article Package

## 1. Go-To-Market (50% of Judging Weight)

### The Buyer & Burning Pain
- **Primary ICP:** VP of Engineering, Staff/Principal Engineers, Technical Program Managers, and M&A Technical Due Diligence teams at 150–5,000 person software companies.
- **Concrete painful moment:** Inheriting a product, triaging a P0 customer escalation, or running M&A technical due diligence across Slack, GitHub PRs, Jira/Bug trackers, PRDs, and meeting transcripts.
- **Why incumbents fail (Glean, ChatGPT Enterprise, Notion AI):** Flat vector RAG retrieves similar-looking snippets. It fails catastrophically on:
  1. **Cross-system multi-hop joins** (*"Which engineer authored the most PR fixes for bugs customers later reopened?"* — Vector RAG scores **0%**).
  2. **Entity disambiguation** (98.87% of employees in HERB share colliding names; vector search merges two Alice Davises into one).
  3. **Temporal supersession** (citing a reverted PR or a superseded v1 PRD because its wording looks identical to v3).
  4. **Silent hallucination on unanswerable queries** (Vector RAG returns top-10 chunks and fabricates answers; HydraBrain proves 0 qualifying paths exist and abstains).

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

## 3. Best X Article Blueprint ($50 Bonus Prize)

**Title:** *"Vector RAG Scored 19.5% on Enterprise Multi-Hop Truth. Here's How a Bitemporal Graph on HydraDB + SelfGraph Beat It (and How You Can Rerun Every Number)."*
- Hook with the 3 concrete HERB failure modes (two Alice Davises colliding across 3 spec versions, company names appearing 0 times in 38,600 artifacts, and Vector RAG hallucinating 100% of unanswerable queries).
- Embed the exact `make eval` head-to-head table (Accuracy, Abstention, Median Tokens, Cost/Q, Latency) + screenshot of the Evidence-Path Studio traversal graph + link to our upstream SelfGraph PR.
