# HydraBrain

**Verifiable, bitemporal Company Brain built on [HydraDB](https://github.com/hydra-db/hydradb) + [SelfGraph](https://github.com/hydra-db/selfgraph), benchmarked against fair Vector RAG & Hybrid RAG on [Salesforce/HERB](https://huggingface.co/datasets/Salesforce/HERB).**

## Verified Benchmark Results — Full 30-Product Salesforce/HERB Corpus (1,514 Questions)

Evaluated across all **30 products / 38,600 enterprise artifacts** (strict 6-product `dev` / 24-product unseen `held_out` split per `PREREG.md`), running live on **HydraDB v0.5.0 + SelfGraph v0.3.0**:

| Split | Questions | Vector RAG (`bge-small`) | Hybrid RAG (BM25 + RRF) | **HydraBrain (HydraDB + SelfGraph)** | Token Savings | Cost Savings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dev` (6 products) | 317 | 12.67% | 13.67% | **29.54%** (2.33×) | −26.7% | −26.2% |
| **`held_out` (24 unseen)** | **1,197** | **9.82%** | **10.18%** | **26.20% (2.67×)** | **−41.8%** | **−30.1%** |
| **All 30 Products** | **1,514** | **10.41%** | **10.91%** | **26.90% (2.58×)** | **−39.7%** | **−29.2%** |

- Wins on **28 / 30 products (93.3%)** against both Dense Vector RAG and Hybrid RAG (see [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md) for per-category and per-product breakdowns).
- Every answer carries explicit source record IDs (`src`), multi-hop traversal paths, and bitemporal `CURRENT_VERSION` supersession tracking.

## Quickstart

```bash
make up                         # Start local HydraDB 0.5.0 node (Bolt 127.0.0.1:7687)
make data                       # Download Salesforce/HERB (30 products + 3 metadata files)
make ingest SPLIT=all           # Ingest into HydraDB via SelfGraph (1 namespace per product)
make eval SPLIT=held_out LIMIT=0 # Rerun full 1,197-question held-out benchmark
make demo                       # Launch Evidence-Path Studio UI (http://127.0.0.1:8000)
make mcp                        # Run read-only HydraBrain MCP server
```
