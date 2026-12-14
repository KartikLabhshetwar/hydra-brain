# HydraBrain Studio — Cloudflare Python Workers Deployment

Deploys **HydraBrain Evidence-Path Studio** (`ui/index.html` + FastAPI backend) directly on **Cloudflare Python Workers** with **Workers Static Assets**, **Workers KV**, and **Workers AI (`@cf/baai/bge-small-en-v1.5`)**.

## Architecture & Transparency

- **Why Python Workers (Path B)?** Cloudflare Containers requires the Workers Paid plan; on the Workers Free plan, native Rust binaries (HydraDB v0.5.0) cannot run directly inside a Worker isolate.
- **Synced HydraDB + SelfGraph Snapshot:** `build_snapshot.py` connects to your live local HydraDB v0.5.0 + SelfGraph v0.3.0 node (`make up && make ingest SPLIT=dev`) and exports the exact ontology state (entities, active + retired bitemporal `CURRENT_VERSION` / `SUPERSEDES` edges, `src` provenance IDs) and precomputed `BAAI/bge-small-en-v1.5` chunk embeddings for all 6 `dev` products (`ActionGenie`, `ContextForce`, `LeadForce`, `MonitorForce`, `PersonalizeForce`, `VizForce`).
- **Deploy-Time Memory Snapshot:** Enabled via `python_dedicated_snapshot` so top-level ontology + NumPy vector index load at deploy time, keeping per-request CPU time well under the 10 ms Free-plan limit.
- **Live SelfGraph Ingest & Bitemporal Supersession:** `POST /api/ingest/note` extracts typed ontology nodes & edges, computes live `@cf/baai/bge-small-en-v1.5` embeddings via Cloudflare Workers AI, retires prior active edges under `replace_source=True`, mirrors the note into Vector RAG for cross-arm parity, and persists state in **Cloudflare Workers KV** (`HYDRABRAIN_LIVE_NOTES`).
- **Local Live HydraDB Path Unchanged:** Running `make up && make demo` continues to serve `src/hydrabrain/api/server.py` directly against the live local HydraDB v0.5.0 Docker node.

## Rebuild Snapshot & Deploy

```bash
# 1. Start local HydraDB v0.5.0, download HERB, ingest the 6 dev products
make up
make data
make ingest SPLIT=dev

# 2. Sync ui/index.html and export the HydraDB + BGE-small snapshot
.venv/bin/python deploy/cloudflare/build_snapshot.py

# 3. Deploy FastAPI + Static Assets to Cloudflare Workers
cd deploy/cloudflare
uv run pywrangler deploy
```
