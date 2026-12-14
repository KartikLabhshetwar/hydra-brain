"""Export a compact synced HydraDB + SelfGraph ontology and BGE-small vector snapshot for Cloudflare Python Workers.

Run locally after `make up && make data && make ingest SPLIT=dev`:
    .venv/bin/python deploy/cloudflare/build_snapshot.py

Transparency note:
Cloudflare Workers Free plan does not support Cloudflare Containers (needed to run the native
HydraDB v0.5.0 Rust binary). This script exports the live HydraDB v0.5.0 + SelfGraph v0.3.0
ontology state (entities, active + retired bitemporal relations, provenance src IDs) and
precomputed BAAI/bge-small-en-v1.5 embeddings for the 6 dev products so the Cloudflare Python
Worker can serve FastAPI + Workers Static Assets + Workers KV live ingest + Workers AI queries
within Free-plan limits, while local `make up && make demo` remains 100% live HydraDB.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from hydrabrain.api.server import _get_embedder, _get_flattener, _get_vector_retriever
from hydrabrain.config import DATA_DIR, OUTPUTS_DIR, ROOT_DIR
from hydrabrain.data.loader import load_metadata, resolve_split
from hydrabrain.tools.graph_tools import HydraBrainTools

DEPLOY_DIR = Path(__file__).resolve().parent
BUNDLE_PY_PATH = DEPLOY_DIR / "src" / "snapshot_bundle.py"
PUBLIC_DIR = DEPLOY_DIR / "public"

_EID_RE = re.compile(r"\beid_[0-9a-fA-F]{8}\b")
_PR_LINK_RE = re.compile(r"https://github\.com/salesforce/[^/\s\]\),\">]+/pull/\d+")
_URL_RE = re.compile(r"https?://[^\s\]\),\">]+")
_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")

PRESET_QUESTIONS: list[str] = [
    "Find the employee IDs of engineers who authored maximum number of PRs in ContextForce for bug fixes that are now reopened by customers.",
    "Disambiguate all employees named Ian Miller in ActionGenie and show their roles and document provenance.",
    "What is the current version of the Product Requirements Document for ActionGenie as of 2026-07-05?",
    "What is the current version of the Product Requirements Document for ActionGenie as of 2026-06-29?",
    "What is the current version of the Product Requirements Document for ActionGenie as of 2026-07-08?",
    "What is the current version of the Technical Specifications Document for ActionGenie as of 2026-07-16?",
    "Find names of companies that reported bugs that were later determined to not require any fixes in ActionGenie?",
    "Find employee IDs of the authors and key reviewers of the Market Research Report for the ActionGenie product?",
    "What is the current version of the Product Requirements Document for LeadForce as of 2026-08-15?",
    "Find the employee IDs of engineers who authored PRs in LeadForce for bug fixes that are now reopened by customers.",
    "Find all PR links submitted by eid_8c5414f1 in LeadForce?",
]


def _load_multi_model_payload() -> dict[str, Any]:
    mm_path = ROOT_DIR / "docs" / "multi_model_benchmark.json"
    if mm_path.exists():
        return json.loads(mm_path.read_text(encoding="utf-8"))
    return {}


def _load_benchmark_payload() -> dict[str, Any]:
    payload: dict[str, Any] = {}
    fallback = ROOT_DIR / "docs" / "benchmark_summary.json"
    live_path = OUTPUTS_DIR / "eval_results.json"
    if fallback.exists():
        payload = json.loads(fallback.read_text(encoding="utf-8"))
    elif live_path.exists():
        payload = json.loads(live_path.read_text(encoding="utf-8"))
    mm = _load_multi_model_payload()
    if mm and "multi_model" not in payload:
        payload["multi_model"] = mm
    return payload


def _ms_or_iso(v: Any) -> str | None:
    if isinstance(v, (int, float)) and v > 0:
        return datetime.fromtimestamp(v / 1000.0, tz=UTC).isoformat()
    if isinstance(v, str) and v.strip():
        try:
            dt = datetime.fromisoformat(v)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return dt.isoformat()
        except ValueError:
            return None
    return None


def _extract_doc_props(doc_obj: dict[str, Any]) -> dict[str, Any]:
    pj = doc_obj.get("properties_json")
    if isinstance(pj, str) and pj.strip():
        try:
            parsed = json.loads(pj)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    raw = doc_obj.get("properties")
    return raw if isinstance(raw, dict) else {}


async def _export_ontology(dev_products: list[str]) -> dict[str, Any]:
    products_out: dict[str, Any] = {}
    for prod in dev_products:
        async with HydraBrainTools(prod) as tools:
            graph = tools._shared_graph
            ns = tools.namespace
            ents, _ = await tools._load_namespace_snapshot(graph, include_invalidated=True)

            # Query exact SelfGraph Evidence nodes to preserve relation -> source_id lineage
            ev_res = await graph.run_cypher(
                "MATCH (e:Evidence) WHERE NOT e.ns <> $ns RETURN e.doc AS doc",
                {"ns": ns},
            )
            rel_sources: dict[str, set[str]] = {}
            for row in ev_res.rows:
                raw_doc = row.get("doc")
                if not isinstance(raw_doc, str) or not raw_doc:
                    continue
                ev_doc = json.loads(raw_doc)
                tid = str(ev_doc.get("target_id") or "")
                sid = str(ev_doc.get("source_id") or "")
                if tid and sid:
                    rel_sources.setdefault(tid, set()).add(sid)

            rel_res = await graph.run_cypher(
                "MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE NOT r.ns <> $ns "
                "RETURN r.sid AS rsid, a.sid AS src_sid, r.etype AS etype, b.sid AS dst_sid, "
                "r.is_current AS is_current, r.fa AS fa, r.tb AS tb, r.doc AS doc",
                {"ns": ns},
            )
            exported_rels: list[dict[str, Any]] = []
            for row in rel_res.rows:
                raw_doc = row.get("doc")
                doc_obj = json.loads(raw_doc) if isinstance(raw_doc, str) and raw_doc else {}
                rsid = str(row.get("rsid") or doc_obj.get("id") or "")
                is_current = bool(row.get("is_current", True))
                ev_time = _ms_or_iso(doc_obj.get("event_time")) or _ms_or_iso(row.get("fa"))
                inv_time = (
                    None
                    if is_current
                    else (
                        _ms_or_iso(row.get("tb"))
                        or _ms_or_iso(doc_obj.get("invalidated_at"))
                        or datetime.now(UTC).isoformat()
                    )
                )
                exported_rels.append(
                    {
                        "from_entity": row["src_sid"],
                        "type": row.get("etype") or doc_obj.get("type", ""),
                        "to_entity": row["dst_sid"],
                        "properties": _extract_doc_props(doc_obj),
                        "event_time": ev_time,
                        "invalidated_at": inv_time,
                        "source_ids": sorted(rel_sources.get(rsid, ())),
                    }
                )

        products_out[prod] = {
            "entities": [
                {
                    "id": e.id,
                    "type": e.type,
                    "name": e.name,
                    "aliases": list(e.aliases or []),
                    "properties": dict(e.properties or {}),
                }
                for e in ents.values()
            ],
            "relations": exported_rels,
        }
        print(
            f"[snapshot] {prod:18s}: entities={len(ents):4d} rels={len(exported_rels):4d} "
            f"retired={sum(1 for r in exported_rels if r['invalidated_at'] is not None):2d} "
            f"with_source={sum(1 for r in exported_rels if r['source_ids']):4d}"
        )
    return products_out


def _export_vectors(
    dev_products: list[str],
    known_companies: set[str],
) -> tuple[dict[str, Any], bytes, dict[str, list[float]]]:
    _get_flattener()
    embedder = _get_embedder()
    chunks_meta: dict[str, Any] = {}
    emb_blocks: list[bytes] = []
    offset = 0
    dim = 384

    for prod in dev_products:
        retriever = _get_vector_retriever(prod)
        chunks = retriever.index.chunks
        embs = retriever.index.embeddings
        dim = int(embs.shape[1]) if embs.ndim == 2 and embs.shape[0] > 0 else 384
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        unit_embs = embs / norms
        q_embs = np.clip(np.round(unit_embs * 127.0), -127, 127).astype(np.int8)
        raw_bytes = q_embs.tobytes()
        emb_blocks.append(raw_bytes)

        rows: list[dict[str, Any]] = []
        for ch in chunks:
            text = ch.text
            tl = text.lower()
            meta = dict(ch.metadata or {})
            date_str = str(meta.get("date") or meta.get("timestamp") or meta.get("created_at") or "")
            if not date_str:
                dm = _DATE_RE.search(text[:300])
                if dm:
                    date_str = dm.group(1)
            snippet = re.sub(r"\s+", " ", text).strip()
            snippet = snippet[:340] + ("…" if len(snippet) > 340 else "")
            rows.append(
                {
                    "chunk_id": ch.chunk_id,
                    "artifact_id": ch.artifact_id,
                    "artifact_type": ch.artifact_type,
                    "token_count": int(ch.token_count),
                    "date": date_str[:19] if date_str else None,
                    "snippet": snippet,
                    "eids": sorted(set(_EID_RE.findall(text))),
                    "companies": sorted(c for c in known_companies if c.lower() in tl),
                    "pr_links": sorted(set(_PR_LINK_RE.findall(text))),
                    "urls": sorted(set(_URL_RE.findall(text))),
                }
            )
        chunks_meta[prod] = {
            "offset": offset,
            "count": len(rows),
            "dim": dim,
            "embedding_model": embedder.name,
            "chunks": rows,
        }
        offset += len(rows)
        print(f"[vectors]  {prod:18s}: chunks={len(rows):4d} int8_kb={len(raw_bytes)/1024:6.1f}")

    # Pre-compute exact BGE-small query embeddings for presets and time-travel questions
    q_embs_arr = embedder.embed_queries(PRESET_QUESTIONS)
    q_norms = np.linalg.norm(q_embs_arr, axis=1, keepdims=True)
    q_norms = np.where(q_norms == 0, 1.0, q_norms)
    q_unit = q_embs_arr / q_norms
    preset_vectors = {
        q: [round(float(x), 5) for x in q_unit[i]]
        for i, q in enumerate(PRESET_QUESTIONS)
    }
    return chunks_meta, b"".join(emb_blocks), preset_vectors


def main() -> None:
    BUNDLE_PY_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Sync Studio static frontend from ui/index.html
    src_ui = ROOT_DIR / "ui" / "index.html"
    dst_ui = PUBLIC_DIR / "index.html"
    shutil.copy2(src_ui, dst_ui)
    print(f"[ui] Synced {src_ui} -> {dst_ui} ({dst_ui.stat().st_size:,} bytes)")

    dev_products = resolve_split("dev", DATA_DIR)
    held_out_products = resolve_split("held_out", DATA_DIR)
    meta = load_metadata(DATA_DIR)
    known_companies = {c["company"] for c in meta["customers"] if c.get("company")}

    # 2. Export live HydraDB + SelfGraph ontology snapshot
    ontology_products = asyncio.run(_export_ontology(dev_products))
    ontology_payload = {
        "synced_at": datetime.now(UTC).isoformat(),
        "source_engine": "HydraDB v0.5.0 + SelfGraph v0.3.0 (synced ontology snapshot + Workers KV live overlay)",
        "dev_split": dev_products,
        "held_out_split": held_out_products,
        "total_products": len(dev_products) + len(held_out_products),
        "employees": meta["employees"],
        "customers": meta["customers"],
        "benchmark": _load_benchmark_payload(),
        "multi_model_benchmark": _load_multi_model_payload(),
        "products": ontology_products,
    }
    ont_gz = gzip.compress(
        json.dumps(ontology_payload, separators=(",", ":")).encode("utf-8"),
        compresslevel=9,
    )

    # 3. Export BAAI/bge-small-en-v1.5 quantized vector index + chunk metadata
    chunks_meta, emb_bytes, preset_vectors = _export_vectors(dev_products, known_companies)
    chunks_gz = gzip.compress(
        json.dumps(chunks_meta, separators=(",", ":")).encode("utf-8"),
        compresslevel=9,
    )
    embs_gz = gzip.compress(emb_bytes, compresslevel=6)
    presets_gz = gzip.compress(
        json.dumps(preset_vectors, separators=(",", ":")).encode("utf-8"),
        compresslevel=9,
    )

    # Emit as a pure Python module so Cloudflare pywrangler bundles it natively
    # and python_dedicated_snapshot materializes the store once at deploy time.
    bundle_src = (
        '"""Generated synced HydraDB + BGE-small snapshot bundle for Cloudflare Python Workers."""\n\n'
        f'ONTOLOGY_GZ_B64 = "{base64.b64encode(ont_gz).decode("ascii")}"\n'
        f'CHUNKS_GZ_B64 = "{base64.b64encode(chunks_gz).decode("ascii")}"\n'
        f'EMBS_GZ_B64 = "{base64.b64encode(embs_gz).decode("ascii")}"\n'
        f'PRESETS_GZ_B64 = "{base64.b64encode(presets_gz).decode("ascii")}"\n'
    )
    BUNDLE_PY_PATH.write_text(bundle_src, encoding="utf-8")
    print(
        f"[out] snapshot_bundle.py = {BUNDLE_PY_PATH.stat().st_size/1024:.1f} KB "
        f"(ont={len(ont_gz)/1024:.1f}KB chunks={len(chunks_gz)/1024:.1f}KB "
        f"embs={len(embs_gz)/1024:.1f}KB presets={len(presets_gz)/1024:.1f}KB)"
    )


if __name__ == "__main__":
    main()
