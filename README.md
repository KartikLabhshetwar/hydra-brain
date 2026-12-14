# HydraBrain

**Verifiable, bitemporal Company Brain built on [HydraDB](https://github.com/hydra-db/hydradb) + [SelfGraph](https://github.com/hydra-db/selfgraph), benchmarked against fair Vector RAG & Hybrid RAG on [Salesforce/HERB](https://huggingface.co/datasets/Salesforce/HERB).**

> **Live Demo & Docs (Cloudflare Workers):** [Evidence-Path Studio](https://hydrabrain-studio.kartik-labhshetwar.workers.dev) · [Documentation & Benchmarks (Fumadocs)](https://hydrabrain-docs.kartik-labhshetwar.workers.dev) · [Cloudflare Deploy Config](deploy/cloudflare/README.md)  
> *Cloudflare Studio runs FastAPI on Cloudflare Python Workers over a synced HydraDB v0.5.0 + SelfGraph v0.3.0 ontology snapshot with Cloudflare Workers KV live note ingestion and Workers AI (`@cf/baai/bge-small-en-v1.5`). Run `make up && make demo` locally for the full embedded HydraDB v0.5.0 Docker node.*

## Verified Benchmark Results — Full 30-Product Salesforce/HERB Corpus (1,514 Questions)

Evaluated across all **30 products / 38,600 enterprise artifacts** (strict 6-product `dev` / 24-product unseen `held_out` split per `PREREG.md`), running live on **HydraDB v0.5.0 + SelfGraph v0.3.0**:

| Split | Questions | Vector RAG (`bge-small`) | Hybrid RAG (BM25 + RRF) | **HydraBrain (HydraDB + SelfGraph)** | Token Savings | Cost Savings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev` (6 products) | 317 | 12.67% | 13.67% | **29.54%** (2.33×) | −26.7% | −26.2% |
| **`held_out` (24 unseen)** | **1,197** | **9.82%** | **10.18%** | **26.20% (2.67×)** | **−41.8%** | **−30.1%** |
| **All 30 Products** | **1,514** | **10.41%** | **10.91%** | **26.90% (2.58×)** | **−39.7%** | **−29.2%** |

- Wins on **28 / 30 products (93.3%)** against both Dense Vector RAG and Hybrid RAG (see [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) for per-category and per-product breakdowns).
- Every answer carries explicit source record IDs (`src`), multi-hop traversal paths, bitemporal `CURRENT_VERSION` supersession tracking, and certified abstention when 0 qualifying paths exist.

## Go-To-Market & Commercial Wedge

### Primary ICP & Burning Pain
- **Buyer:** VP of Engineering, Staff/Principal Engineers, Technical Program Managers, and M&A Technical Due Diligence teams at **150–5,000 person software companies**.
- **Painful moment:** Inheriting a product, triaging a P0 customer escalation, or running M&A technical due diligence across Slack, GitHub PRs, bug trackers, versioned PRDs/specs, and meeting transcripts.
- **Why flat vector incumbents fail (Glean, ChatGPT Enterprise, Notion AI):**
  1. **Cross-system multi-hop joins:** *"Which engineer authored the most PR fixes for bugs customers later reopened?"* — flat Vector RAG scores **0%**.
  2. **Entity disambiguation:** **98.87%** of employees in HERB share colliding names; vector search merges distinct people into one.
  3. **Temporal supersession:** Flat embeddings cite reverted PRs or superseded v1 PRDs because wording looks identical to v3.
  4. **Silent hallucination on unanswerable queries:** Vector RAG returns top-10 chunks and fabricates answers; HydraBrain proves 0 qualifying paths exist and emits a **`CERTIFIED ABSTENTION`**.

### Wedge, Willingness-to-Pay & HydraDB Unit Economics
- **Zero-friction wedge — Read-Only MCP Server (`make mcp`):** Self-serve MCP server plugging directly into **Claude Code, Cursor, and Codex** over GitHub + Slack + Docs with **zero write permissions** and one isolated HydraDB namespace per product/repo — paired with **Evidence-Path Studio** (`make demo`) for side-by-side HydraBrain vs. Vector RAG audit trails.
- **Pricing & Willingness-to-Pay:**
  | Tier | Price | Included Scope |
  | :--- | :--- | :--- |
  | **Team** | **$499 / mo** | Up to 5 product namespaces, GitHub + Slack + Docs connectors, Read-Only MCP Server + Evidence-Path Studio |
  | **Enterprise** | **$2,500–$8,000 / mo** ($30k–$96k ACV) | SSO, per-product ACL isolation, audit-ready citation exports, and bitemporal `as_of` compliance replay |
- **HydraDB infra advantage:** Object-storage-native graph persistence cuts always-on graph DB hosting cost by **>5× vs. RAM-bound Neo4j clusters**, making isolated per-product and per-customer namespaces commercially viable.
- Full GTM memo, upstream SelfGraph OSS PRs, and X article blueprint: [docs/GTM_AND_ARTICLE.md](docs/GTM_AND_ARTICLE.md).

## Quickstart

```bash
make up                          # Start local HydraDB 0.5.0 node (Bolt 127.0.0.1:7687)
make data                        # Download Salesforce/HERB (30 products + 3 metadata files)
make ingest SPLIT=all            # Ingest into HydraDB via SelfGraph (1 namespace per product)
make eval SPLIT=held_out LIMIT=0 # Rerun full 1,197-question held-out benchmark
make demo                        # Launch Evidence-Path Studio UI (http://127.0.0.1:8000)
make mcp                         # Run read-only HydraBrain MCP server
```
