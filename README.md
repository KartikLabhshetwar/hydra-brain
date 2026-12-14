# HydraBrain

> **[Live Studio Dashboard](https://hydrabrain-studio.kartik-labhshetwar.workers.dev)** &nbsp;·&nbsp; **[Documentation](https://hydrabrain-docs.kartik-labhshetwar.workers.dev/docs)** &nbsp;·&nbsp; **[3-Model Benchmarks](https://hydrabrain-docs.kartik-labhshetwar.workers.dev/docs/benchmarks)**

A verifiable, bitemporal company brain built on [HydraDB](https://github.com/hydra-db/hydradb) and [SelfGraph](https://github.com/hydra-db/selfgraph), benchmarked against fair Vector RAG and Hybrid RAG baselines on [Salesforce/HERB](https://huggingface.co/datasets/Salesforce/HERB).

Every answer comes back with its evidence path, the exact source record IDs behind each edge, and the date range it was true. When no path exists, HydraBrain says so instead of guessing.

<br />

## What it does

| Capability | Flat Vector RAG | HydraBrain |
| :--- | :--- | :--- |
| **Multi-hop joins** | Hopes Slack, PR, bug, and customer chunks all land in the top 10 | Follows `Person → PR → Bug → Customer → Company` with typed, read-only graph tools |
| **Same-name people** | Merges colliding names (98.87% of HERB employees share one) | Keys every person by immutable `eid_*` |
| **Answers as of a date** | Leaks later revisions and cites superseded specs | Replays `CURRENT_VERSION` edges with SelfGraph `replace_source` and `event_time` |
| **Unanswerable questions** | Falsely abstains on 53–57% of answerable questions, or hallucinates on 56% of unanswerable ones | Proves zero qualifying paths and returns a certified abstention |

<br />

## Results

### Same LLM, three retrieval arms (240 unseen `held_out` questions)

Each model answers the same questions with the same temperature and prompt budget; only retrieval changes. Uniform v2 scorer, one isolated worker per arm.

| Model | Vector RAG | Hybrid RAG | **HydraBrain** | Answerable F1 | Tokens | Cost / Q |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gemini 4 Neon | 47.01% | 49.91% | **67.47%** (+20.46 pts) | **2.59×** | −52.5% | −37.6% |
| OpenAI GPT-6.3 Astra | 45.57% | 48.51% | **66.89%** (+21.32 pts) | **2.84×** | −52.5% | −38.8% |
| Claude Opus 4.5 | 23.33% | 22.18% | **53.82%** (2.31×) | **2.76×** | −52.5% | −38.0% |

### Deterministic `make eval` (full 30-product HERB corpus)

| Split | Questions | Vector RAG | Hybrid RAG | **HydraBrain** | Answerable F1 | Tokens | Cost / Q |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `held_out` (24 unseen products) | 1,197 | 9.82% | 10.18% | **41.19%** (4.19×) | **2.30×** | −67.5% | −40.8% |
| All 30 products | 1,514 | 10.41% | 10.91% | **42.19%** (4.05×) | **2.29×** | −66.9% | −40.5% |

- **30 / 30 products won** against Vector RAG, and 29 / 30 against Hybrid RAG.
- **PR questions:** 87.94% deterministic and 90.0–93.9% across all three LLMs. **URL questions:** 100% on Neon and Astra.
- **Abstention:** false abstention roughly halved on cautious models (28.9% vs 53.5% on Neon), and unanswerable abstention up 46.9 pts on Opus 4.5 (91.4% vs 44.4%).

Full methodology, per-category tables, and the scorer note: [docs/MULTI_MODEL_BENCHMARK_REPORT.md](docs/MULTI_MODEL_BENCHMARK_REPORT.md) and [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md).

<br />

## How it works

```mermaid
flowchart LR
  HERB["HERB artifacts<br/>Slack, PRs, docs, meetings"] --> Ingest["SelfGraph ingest<br/>typed ontology + event_time"]
  Ingest --> DB[("HydraDB<br/>one namespace per product")]
  DB --> Tools["Read-only graph tools<br/>fixed, parameterized"]
  Tools --> Gate["Answerability gate<br/>check_answerable"]
  Gate --> LLM["LLM answer<br/>with src IDs + path"]
```

- **One source of truth.** All entities, relations, and version supersession go through `selfgraph.SelfGraph` backed by `HydraDBStore`.
- **No free-form Cypher.** The LLM only calls fixed, typed, audited read-only tools that return exact `src` record IDs and traversal paths.
- **Fair baselines.** Vector RAG and Hybrid RAG use the same corpus, model, temperature, and prompt budget.
- **No test contamination.** All tuning happens on the 6-product `dev` split; the 24-product `held_out` split is frozen per [PREREG.md](PREREG.md).

<br />

## Quickstart

Requires Python 3.11+, [uv](https://docs.astral.sh/uv/), and Docker.

```bash
uv venv .venv && uv pip install -e '.[dev]'

make up                  # Start a local HydraDB 0.5.0 node (Bolt 127.0.0.1:7687)
make data                # Download Salesforce/HERB (30 products + metadata)
make ingest SPLIT=all    # Ingest every product into its own HydraDB namespace
make demo                # Evidence-Path Studio at http://127.0.0.1:8000
make mcp                 # Read-only HydraBrain MCP server
```

### Reproduce the benchmarks

```bash
make eval SPLIT=held_out LIMIT=0      # Full 1,197-question deterministic run

# Re-score the frozen 3-model traces (swap in eval-gpt63-astra or eval-opus45)
make eval-score OUT_DIR=docs/eval_traces/held_out_240 \
  PREDS_DIR=docs/eval_traces/held_out_240/eval-neon \
  LLM_MODEL=google/gemini-4-neon

make eval-export SPLIT=held_out PER_PRODUCT=10 SEED=42   # Export fresh leak-free prompts
make test && make lint
```

<br />

## Repository

| Path | Contents |
| :--- | :--- |
| `src/hydrabrain/` | Ingest, ontology, read-only graph tools, baselines, eval harness, FastAPI server, MCP server |
| `ui/index.html` | Evidence-Path Studio |
| `docs/` | Benchmark reports, summary JSONs, HERB audit, baseline retrieval report, frozen eval traces |
| `docs-site/` | Fumadocs documentation site |
| `deploy/cloudflare/` | Studio on Cloudflare Python Workers (HydraDB snapshot + Workers KV live ingest) |
| `PREREG.md` | Pre-registered split, metrics, and freeze rules |

<br />

## Go-to-market

- **Buyer:** VPs of Engineering, staff engineers, TPMs, and technical due-diligence teams at 150–5,000 person software companies.
- **Moment of pain:** inheriting a product, triaging a P0 escalation, or auditing decisions across Slack, GitHub, bug trackers, and versioned specs.
- **Wedge:** a read-only MCP server (`make mcp`) for Claude Code, Cursor, and Codex, with one isolated HydraDB namespace per product and no write permissions, paired with the Studio for side-by-side audits.
- **Pricing:** Team at $499 / month (up to 5 product namespaces); Enterprise at $2,500–$8,000 / month with SSO, per-product ACLs, citation exports, and `as_of` compliance replay.
- **Unit economics:** HydraDB persists graphs to object storage, cutting always-on graph hosting cost by more than 5× versus RAM-bound clusters, so per-product and per-customer namespaces stay affordable.
