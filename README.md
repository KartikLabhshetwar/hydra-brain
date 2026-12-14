# HydraBrain

**Verifiable, bitemporal Company Brain built on [HydraDB](https://github.com/hydra-db/hydradb) + [SelfGraph](https://github.com/hydra-db/selfgraph), benchmarked against fair Vector RAG & Hybrid RAG on [Salesforce/HERB](https://huggingface.co/datasets/Salesforce/HERB).**

> **Live Demo & Docs (Cloudflare Workers):** [Evidence-Path Studio](https://hydrabrain-studio.kartik-labhshetwar.workers.dev) · [Documentation & Benchmarks (Fumadocs)](https://hydrabrain-docs.kartik-labhshetwar.workers.dev) · [Multi-Model Benchmark Report](docs/MULTI_MODEL_BENCHMARK_REPORT.md) · [X Article](docs/X_ARTICLE.md)  
> *Cloudflare Studio runs FastAPI on Cloudflare Python Workers over a synced HydraDB v0.5.0 + SelfGraph v0.3.0 ontology snapshot with Cloudflare Workers KV live note ingestion and Workers AI (`@cf/baai/bge-small-en-v1.5`). Run `make up && make demo` locally for the full embedded HydraDB v0.5.0 Docker node.*

## Verified Benchmark Results — 3 Frontier LLMs + Full 30-Product HERB Corpus

Evaluated across **three independent frontier model families** on 240 strictly unseen `held_out` questions (uniform v2 scorer, strict per-arm isolation) AND the **complete 30-product / 1,514-question deterministic `make eval` corpus** (38,600 artifacts, strict 6-product `dev` / 24-product `held_out` split per `PREREG.md`):

| Suite / Frontier Model | Questions | Vector RAG | Hybrid RAG | **HydraBrain (HydraDB + SelfGraph)** | Answerable F1 Lift | Token Savings | Cost Savings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemini 4 Neon** (`held_out`) | 240 | 47.01% | 49.91% | **67.47%** (+20.46 pts) | **2.59×** (53.4% vs 20.7%) | **−52.5%** | **−37.6%** |
| **OpenAI GPT-6.3 Astra** (`held_out`) | 240 | 45.57% | 48.51% | **66.89%** (+21.32 pts) | **2.84×** (52.5% vs 18.5%) | **−52.5%** | **−38.8%** |
| **Claude Opus 4.5** (`held_out`) | 240 | 23.33% | 22.18% | **53.82%** (**2.31×**) | **2.76×** (34.7% vs 12.6%) | **−52.5%** | **−38.0%** |
| **Deterministic `held_out`** (24 unseen) | 1,197 | 9.82% | 10.18% | **41.19%** (**4.19×**) | **2.30×** (42.9% vs 18.7%) | **−67.5%** | **−40.8%** |
| **Deterministic All 30 Products** | 1,514 | 10.41% | 10.91% | **42.19%** (**4.05×**) | **2.29×** (44.3% vs 19.4%) | **−66.9%** | **−40.5%** |

- **30 / 30 products won (100.0%)** against Dense Vector RAG (**29 / 30 = 96.7%** vs. Hybrid RAG).
- **100.0% URL F1** (Neon & Astra), **90.0%–93.9% PR F1** across all 3 frontier LLMs (**87.94%** deterministic), and **halved false abstention** on cautious models (28.9% vs. 53.5% on Neon; 32.7% vs. 56.6% on Astra) plus **+46.9 pts unanswerable abstention** on Opus 4.5 (91.4% vs. 44.4%).
- Full methodology, per-category tables, and v2 scorer transparency footnote: [docs/MULTI_MODEL_BENCHMARK_REPORT.md](docs/MULTI_MODEL_BENCHMARK_REPORT.md).

## Go-To-Market & Commercial Wedge

### Primary ICP & Burning Pain
- **Buyer:** VP of Engineering, Staff/Principal Engineers, Technical Program Managers, and M&A Technical Due Diligence teams at **150–5,000 person software companies**.
- **Painful moment:** Inheriting a product, triaging a P0 customer escalation, or running M&A technical due diligence across Slack, GitHub PRs, bug trackers, versioned PRDs/specs, and meeting transcripts.
- **Why flat vector incumbents fail (Glean, ChatGPT Enterprise, Notion AI):**
  1. **Cross-system multi-hop joins:** *"Which engineer authored the most PR fixes for bugs customers later reopened?"* — flat Vector RAG drops authors outside top-10 chunks and misses `CUST-XXXX → Company` joins.
  2. **Entity disambiguation:** **98.87%** of employees in HERB share colliding names; vector search merges distinct people into one.
  3. **Temporal supersession:** Flat embeddings leak future revisions and cite superseded v1 PRDs because wording looks identical to v3.
  4. **Precision–abstention trap:** Even with explicit abstention prompts, Vector RAG either falsely abstains on 53–57% of answerable questions (Neon/Astra) or hallucinates on 56% of unanswerable questions (Opus 4.5). HydraBrain proves 0 qualifying paths exist and emits a **`CERTIFIED ABSTENTION`**.

### Wedge, Willingness-to-Pay & HydraDB Unit Economics
- **Zero-friction wedge — Read-Only MCP Server (`make mcp`):** Self-serve MCP server plugging directly into **Claude Code, Cursor, and Codex** over GitHub + Slack + Docs with **zero write permissions** and one isolated HydraDB namespace per product/repo — paired with **Evidence-Path Studio** (`make demo`) for side-by-side HydraBrain vs. Vector RAG audit trails.
- **Pricing & Willingness-to-Pay:**
  | Tier | Price | Included Scope |
  | :--- | :--- | :--- |
  | **Team** | **$499 / mo** | Up to 5 product namespaces, GitHub + Slack + Docs connectors, Read-Only MCP Server + Evidence-Path Studio |
  | **Enterprise** | **$2,500–$8,000 / mo** ($30k–$96k ACV) | SSO, per-product ACL isolation, audit-ready citation exports, and bitemporal `as_of` compliance replay |
- **HydraDB infra advantage:** Object-storage-native graph persistence cuts always-on graph DB hosting cost by **>5× vs. RAM-bound Neo4j clusters**, making isolated per-product and per-customer namespaces commercially viable.
- Full GTM memo & upstream SelfGraph OSS findings: [docs/GTM_AND_ARTICLE.md](docs/GTM_AND_ARTICLE.md).

## Quickstart

```bash
make up                          # Start local HydraDB 0.5.0 node (Bolt 127.0.0.1:7687)
make data                        # Download Salesforce/HERB (30 products + 3 metadata files)
make ingest SPLIT=all            # Ingest into HydraDB via SelfGraph (1 namespace per product)
make eval SPLIT=held_out LIMIT=0 # Rerun full 1,197-question held-out benchmark
make eval-score OUT_DIR=docs/eval_traces/held_out_240 PREDS_DIR=docs/eval_traces/held_out_240/eval-neon LLM_MODEL=google/gemini-4-neon OUT_JSON=outputs/neon_v2.json OUT_MD=outputs/neon_v2.md # Reproduce Neon v2 (also eval-gpt63-astra, eval-opus45)
make eval-export SPLIT=held_out PER_PRODUCT=10 SEED=42 # Export fresh leak-free 3-arm prompts
make demo                        # Launch Evidence-Path Studio UI (http://127.0.0.1:8000)
make mcp                         # Run read-only HydraBrain MCP server
```
