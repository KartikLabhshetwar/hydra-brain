# HydraBrain — Agent Engineering Rules

## Architecture invariants
1. **HydraDB + SelfGraph is the single source of truth** for the graph arm: all entity/relation ingestion, ontology grounding, temporal supersession (`replace_source=True`, `event_time`, `as_of`), and answerability checks run through `selfgraph.SelfGraph` backed by `HydraDBStore`.
2. **Parameterized read-only graph tools only**: the LLM agent NEVER writes free-form Cypher; it calls fixed, typed, audited read-only tools returning exact source record IDs (`src`) and traversal paths.
3. **Fair baseline invariant**: Vector RAG and Hybrid RAG operate on the exact same HERB product artifact corpus and the exact same LLM model/temperature/prompt budget as HydraBrain.
4. **No test-set contamination**: all prompt/tool tuning happens exclusively on the 6-product `dev` split; the 24-product `held_out` split is strictly frozen per `PREREG.md`.
5. **Reproducibility**: `make eval` must rerun all reported metrics (accuracy, answerable/unanswerable split, input/output tokens, USD cost/query, p50/p95 latency) cleanly from scratch.
