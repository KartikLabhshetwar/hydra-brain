# HydraBrain — Full 30-Product Salesforce/HERB Benchmark Report

**Dataset:** [Salesforce/HERB](https://huggingface.co/datasets/Salesforce/HERB) (30 enterprise products · 38,600 heterogeneous artifacts across Slack, GitHub PRs, versioned documents, meeting transcripts, meeting chats, URLs, employees, and customers · **1,514 total questions**: 815 answerable + 699 unanswerable).

**Engine:** HydraDB v0.5.0 (`ghcr.io/hydra-db/hydradb:latest`) + SelfGraph v0.3.0 (`HydraDBStore`, typed 11-entity / 18-relation enterprise ontology, bitemporal `CURRENT_VERSION` supersession, isolated per-product namespaces `herb_<product>`).

**Evaluation Mode:** Reproducible 3-arm head-to-head comparison (`make eval`) in deterministic zero-LLM mode (`gpt-4o-mini` cost pricing model, `top_k=10` for retrieval arms) across all 30 products sharded across 5 independent cloud HydraDB nodes.

---

## 1. Strictly Held-Out Split — 24 Unseen Products (`n = 1,197` Questions: 630 Answerable, 567 Unanswerable)

| Arm | Overall % | Answerable % | Unanswerable Abstention % | Med Input Tokens | Mean Input Tokens | Mean Cost / Q | p50 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `vector_rag` (`BAAI/bge-small-en-v1.5`) | 9.82% | 18.65% | 0.00% | 1,861 | 2,034.0 | $0.000375 | 22.1 ms |
| `hybrid_rag` (BM25 + Dense + RRF) | 10.18% | 19.34% | 0.00% | 2,237 | 2,189.2 | $0.000397 | 43.7 ms |
| **`hydrabrain` (HydraDB + SelfGraph)** | **26.20%** | **26.45%** | **25.93%** | **1,083** | **1,467.8** | **$0.000262** | **986.7 ms** |

- **Overall lift:** **+16.38 pts (2.67×)** over Dense Vector RAG and **+16.02 pts (2.57×)** over Hybrid RAG.
- **Efficiency lift:** **−41.8% median input tokens** vs. Vector RAG (**−51.6%** vs. Hybrid RAG) and **−30.1% cost/question** (**−34.0%** vs. Hybrid RAG).

### Per-Category Breakdown on 24 Held-Out Products (`n = 1,197`)

| Category | Count | `vector_rag` | `hybrid_rag` | **`hydrabrain`** | Lift vs. Vector RAG |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `company` (multi-hop `CUST-XXXX → Company`) | 99 | 34.10% | 35.59% | **48.48%** | +14.38 pts |
| `person` (disambiguated `eid_*`) | 201 | 21.91% | 26.50% | **36.85%** | +14.94 pts |
| `url` (competitor & prev-release demos) | 16 | 2.95% | 13.99% | **30.46%** | +27.51 pts (10.3×) |
| `unanswerable` (certified abstention) | 567 | 0.00% | 0.00% | **25.93%** | +25.93 pts |
| `pr` (PR + revert joins) | 122 | 19.87% | 12.56% | 14.42% | −5.45 pts |
| `content` (feature & release synthesis) | 192 | 7.80% | 8.22% | **11.49%** | +3.69 pts |

---

## 2. Full Corpus — All 30 Products (`n = 1,514` Questions: 815 Answerable, 699 Unanswerable)

| Split | Questions | `vector_rag` | `hybrid_rag` | **`hydrabrain`** | Ratio vs. Vector RAG |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `dev` (6 products) | 317 | 12.67% | 13.67% | **29.54%** | **2.33×** (+16.87 pts) |
| `held_out` (24 unseen products) | 1,197 | 9.82% | 10.18% | **26.20%** | **2.67×** (+16.38 pts) |
| **All 30 Products Combined** | **1,514** | **10.41%** | **10.91%** | **26.90%** | **2.58×** (+16.49 pts) |

- **Win rate across products:** HydraBrain beats Vector RAG on **28 / 30 products (93.3%)** and Hybrid RAG on **28 / 30 products (93.3%)**.
- **Top product lifts:** `ActionGenie` (**71.3%** vs. 19.5%, +51.9 pts), `SupportForce` (**59.9%** vs. 16.7%, +43.2 pts), `InsightForce` (**45.4%** vs. 6.7%, +38.7 pts), `CollaborationForce` (**56.0%** vs. 22.9%, +33.1 pts), `FlowForce` (**51.0%** vs. 18.0%, +33.0 pts), `AutoTuneForce` (**36.1%** vs. 6.1%, +30.0 pts), `SearchForce` (**37.1%** vs. 8.2%, +29.0 pts), `FeedbackForce` (**32.2%** vs. 3.3%, +28.9 pts).

---

## 3. Reproducing Every Number

```bash
make up
make data
make ingest SPLIT=all
make eval SPLIT=held_out LIMIT=0
```
