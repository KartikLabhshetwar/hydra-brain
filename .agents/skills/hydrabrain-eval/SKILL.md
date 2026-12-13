---
name: hydrabrain-eval
description: Reproducible benchmark and fairness rules for evaluating HydraBrain (HydraDB + SelfGraph) against Vector RAG and Hybrid RAG on Salesforce/HERB.
---

# HydraBrain Benchmark & Fairness Protocol

1. Same corpus, same LLM across HydraBrain, Dense Vector RAG, and Hybrid RAG.
2. Tune ONLY on the 6 dev products; keep the 24 held_out products strictly frozen per PREREG.md.
3. Report overall score, answerable F1, unanswerable abstention accuracy, median/mean input tokens, USD cost/query, and p50/p95 latency.
