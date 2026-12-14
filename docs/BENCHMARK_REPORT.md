# HydraBrain — Full 30-Product Salesforce/HERB Deterministic Benchmark Report

> **Looking for the unified 3-model frontier LLM + 30-product report?** See [docs/MULTI_MODEL_BENCHMARK_REPORT.md](MULTI_MODEL_BENCHMARK_REPORT.md) (**Gemini 4 Neon** 67.47%, **OpenAI GPT-6.3 Astra** 66.89%, **Claude Opus 4.5** 53.82%) and [docs/multi_model_benchmark.json](multi_model_benchmark.json).

**Dataset:** [Salesforce/HERB](https://huggingface.co/datasets/Salesforce/HERB) (30 enterprise products · 38,600 heterogeneous artifacts · **1,514 total questions**: 815 answerable + 699 unanswerable).  
**Engine:** HydraDB v0.5.0 (`ghcr.io/hydra-db/hydradb:latest`) + SelfGraph v0.3.0 (`HydraDBStore`), evaluated on `main` @ `da3226e` across 5 isolated parallel cloud HydraDB nodes.

---

## 1. Strictly Held-Out Split — 24 Unseen Products (`n = 1,197`: 630 Answerable, 567 Unanswerable)

| Arm | Overall % | Answerable % | Unans. Abstention % | False Abst. % | Med Input Tokens | Mean Input Tokens | Mean Cost / Q | p50 / p95 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector_rag` (`BAAI/bge-small-en-v1.5`) | 9.82% | 18.65% | 0.00% | 0.00% | 1,835 | 2,006.2 | $0.000370 | 22.2 / 34.1 ms |
| `hybrid_rag` (BM25 + Dense + RRF) | 10.18% | 19.34% | 0.00% | 0.00% | 2,203 | 2,158.5 | $0.000392 | 48.0 / 78.5 ms |
| **`hydrabrain` (HydraDB + SelfGraph)** | **41.19%** | **42.87%** | **39.33%** | 7.46% | **597** | **1,228.7** | **$0.000219** | 1,061.3 / 1,637.6 ms |

- **Overall lift:** **+31.37 pts (4.19×)** over Dense Vector RAG and **+31.01 pts (4.05×)** over Hybrid RAG.
- **Efficiency lift:** **−67.5% median input tokens** vs. Vector RAG (**−72.9%** vs. Hybrid RAG) and **−40.8% cost/Q** (**−44.1%** vs. Hybrid RAG).

### Per-Category Breakdown on 24 Held-Out Products (`n = 1,197`)

| Category | Count | `vector_rag` | `hybrid_rag` | **`hydrabrain`** | Lift vs. Vector RAG |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `pr` (PR approval, revert & review joins) | 122 | 19.87% | 12.56% | **87.94%** | **+68.07 pts (4.43×)** |
| `company` (multi-hop `CUST-XXXX → Company`) | 99 | 34.10% | 35.59% | **50.13%** | +16.03 pts |
| `person` (disambiguated `eid_*`) | 201 | 21.91% | 26.50% | **43.02%** | +21.11 pts |
| `unanswerable` (certified abstention) | 567 | 0.00% | 0.00% | **39.33%** | +39.33 pts |
| `url` (competitor & prev-release demos) | 16 | 2.95% | 13.99% | **30.46%** | +27.51 pts (10.3×) |
| `content` (feature & release synthesis) | 192 | 7.80% | 8.22% | **11.37%** | +3.57 pts |

---

## 2. Full Corpus — All 30 Products (`n = 1,514`: 815 Answerable, 699 Unanswerable)

| Split | Questions | `vector_rag` | `hybrid_rag` | **`hydrabrain`** | Ratio vs. Vector RAG |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dev` (6 products) | 317 | 12.67% | 13.67% | **45.94%** | **3.63×** (+33.27 pts) |
| `held_out` (24 unseen products) | 1,197 | 9.82% | 10.18% | **41.19%** | **4.19×** (+31.37 pts) |
| **All 30 Products Combined** | **1,514** | **10.41%** | **10.91%** | **42.19%** | **4.05×** (+31.78 pts) |

- **Win rate across products:** **30 / 30 products (100.0%)** vs. Vector RAG and **29 / 30 (96.7%)** vs. Hybrid RAG.
- **Top held-out product lifts:** `CollaborationForce` (**79.81%** vs. 22.93%, +56.88 pts), `ExplainabilityForce` (**74.36%** vs. 12.94%, +61.42 pts), `WorkFlowGenie` (**72.84%** vs. 12.11%, +60.73 pts), `CoachForce` (**70.41%** vs. 19.89%, +50.52 pts), `SupportForce` (**67.63%** vs. 16.70%, +50.93 pts), `InsightForce` (**58.75%** vs. 6.71%, +52.04 pts).

---

## 3. Reproducing Every Number

```bash
make up
make data
make ingest SPLIT=all
make eval SPLIT=held_out LIMIT=0
```
