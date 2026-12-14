"""Cloudflare Python Worker serving HydraBrain Evidence-Path Studio (FastAPI + Static Assets + KV + AI)."""

from __future__ import annotations

import base64
import json
import logging
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from snapshot_engine import (
    _DATE_RE,
    _EID_RE,
    SnapshotStore,
    build_as_of_view,
    build_live_chunk,
    extract_component_hint,
    extract_live_note_facts,
    extract_person_name_query,
    find_doc_query,
    find_role_filter,
    make_note_ids,
    parse_iso_dt,
    run_vector_rag_comparison,
    summarize_hydrabrain,
    tool_bug_board,
    tool_check_answerable_gate,
    tool_doc_people,
    tool_graph_retrieve,
    tool_pr_board,
    tool_resolve_entity,
    tool_timeline_as_of,
    tool_url_lookup,
)

logger = logging.getLogger(__name__)

# Loaded once at deploy time and captured by python_dedicated_snapshot for <2ms request CPU time
STORE = SnapshotStore()
_MEM_LIVE_NOTES: dict[str, list[dict[str, Any]]] = {}
_MAX_LIVE_NOTES_PER_PRODUCT = 40

app = FastAPI(title="HydraBrain Studio API (Cloudflare Python Worker)", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    product: str = "ActionGenie"
    question: str
    as_of: str | None = None
    use_latest: bool = False
    top_k: int = Field(default=10, ge=1, le=20)


class IngestNoteRequest(BaseModel):
    product: str = "ActionGenie"
    text: str = Field(min_length=5, max_length=8000)
    source_type: str = "slack"
    source_id: str | None = None
    event_time: str | None = None
    replace_source: bool = False


def _get_env(request: Request) -> Any:
    return request.scope.get("env")


async def _load_live_notes(env: Any, product: str) -> list[dict[str, Any]]:
    kv = getattr(env, "HYDRABRAIN_LIVE_NOTES", None) if env is not None else None
    if kv is not None:
        try:
            raw = await kv.get(f"live_notes:{product}")
            if raw:
                parsed = json.loads(str(raw))
                if isinstance(parsed, list):
                    _MEM_LIVE_NOTES[product] = parsed
                    return parsed
        except Exception as exc:  # noqa: BLE001 - KV proxy errors vary across Pyodide/JS runtime
            logger.warning("KV load failed for %s: %s", product, exc)
    return list(_MEM_LIVE_NOTES.get(product, []))


async def _save_live_notes(env: Any, product: str, records: list[dict[str, Any]]) -> None:
    trimmed = records[-_MAX_LIVE_NOTES_PER_PRODUCT:]
    _MEM_LIVE_NOTES[product] = trimmed
    kv = getattr(env, "HYDRABRAIN_LIVE_NOTES", None) if env is not None else None
    if kv is not None:
        try:
            await kv.put(f"live_notes:{product}", json.dumps(trimmed, separators=(",", ":")))
        except Exception as exc:  # noqa: BLE001 - KV proxy errors vary across Pyodide/JS runtime
            logger.warning("KV save failed for %s: %s", product, exc)


async def _embed_with_workers_ai(env: Any, text: str, *, is_query: bool) -> np.ndarray | None:
    ai = getattr(env, "AI", None) if env is not None else None
    if ai is None:
        return None
    prompt = (
        f"Represent this sentence for searching relevant passages: {text}"
        if is_query
        else text
    )
    try:
        try:
            import js
            from pyodide.ffi import to_js

            payload = to_js({"text": [prompt]}, dict_converter=js.Object.fromEntries)
            res = await ai.run("@cf/baai/bge-small-en-v1.5", payload)
        except ImportError:
            res = await ai.run("@cf/baai/bge-small-en-v1.5", {"text": [prompt]})
        if hasattr(res, "to_py"):
            res = res.to_py()
        data = res.get("data") if isinstance(res, dict) else None
        if data and isinstance(data, list) and len(data) > 0:
            vec = np.asarray(data[0], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                return vec / norm
    except Exception as exc:  # noqa: BLE001 - Workers AI JS proxy exceptions
        logger.warning("Workers AI embedding failed: %s", exc)
        return None
    return None


async def _resolve_query_vector(env: Any, question: str) -> tuple[np.ndarray | None, str]:
    cached = STORE.preset_vectors.get(question.strip().lower())
    if cached is not None:
        return cached, "BAAI/bge-small-en-v1.5"
    live_vec = await _embed_with_workers_ai(env, question, is_query=True)
    if live_vec is not None:
        return live_vec, "BAAI/bge-small-en-v1.5 (Workers AI)"
    return None, "BAAI/bge-small-en-v1.5 (lexical fallback)"


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "mode": "cloudflare_python_worker_hydradb_snapshot",
        "source_engine": STORE.source_engine,
        "vector_backend": "BAAI/bge-small-en-v1.5 (precomputed chunk index + Cloudflare Workers AI)",
        "products": STORE.total_products,
        "dev_split": STORE.dev_split,
        "snapshot_products": sorted(STORE.products.keys()),
        "snapshot_synced_at": STORE.synced_at,
    }


@app.get("/api/products")
async def products() -> dict[str, Any]:
    return {"dev": STORE.dev_split, "held_out": STORE.held_out_split}


@app.get("/api/benchmark")
async def benchmark() -> dict[str, Any]:
    if not STORE.benchmark:
        raise HTTPException(status_code=404, detail="Benchmark summary not bundled")
    return STORE.benchmark


@app.get("/api/timeline")
async def timeline(
    request: Request,
    product: str = Query("ActionGenie"),
    as_of: str | None = Query(None),
) -> dict[str, Any]:
    if not STORE.has_product(product):
        raise HTTPException(status_code=404, detail=f"Product '{product}' not in dev snapshot")
    live_records = await _load_live_notes(_get_env(request), product)
    return tool_timeline_as_of(STORE, product, live_records, as_of_iso=as_of)


@app.get("/api/graph/subgraph")
async def subgraph(
    request: Request,
    product: str = Query("ActionGenie"),
    query: str = Query("Market Research Report"),
) -> dict[str, Any]:
    if not STORE.has_product(product):
        raise HTTPException(status_code=404, detail=f"Product '{product}' not in dev snapshot")
    live_records = await _load_live_notes(_get_env(request), product)
    res = tool_doc_people(STORE, product, live_records, query)
    if not res["employee_ids"]:
        return tool_bug_board(STORE, product, live_records)
    return res


@app.post("/api/query")
async def query_endpoint(req: QueryRequest, request: Request) -> dict[str, Any]:
    if not STORE.has_product(req.product):
        raise HTTPException(status_code=404, detail=f"Product '{req.product}' not in dev snapshot")

    env = _get_env(request)
    live_records = await _load_live_notes(env, req.product)

    ql = req.question.lower()
    doc_kw = find_doc_query(req.question)
    role_filter = find_role_filter(req.question)
    person_name = extract_person_name_query(req.question)
    mentioned_eids = _EID_RE.findall(req.question)
    mentioned_comp = next((c for c in STORE.known_companies if c.lower() in ql), None)

    asks_for_people = any(k in ql for k in ("author", "reviewer", "reviewed", "wrote", "employee id"))
    asks_for_version = (
        any(
            k in ql
            for k in (
                "current version",
                "which version",
                "what version",
                "supersede",
                "superseded",
                "timeline",
                "bitemporal",
            )
        )
        or ("version" in ql and doc_kw is not None)
    ) and not asks_for_people

    effective_as_of: str | None = None
    if not req.use_latest:
        if req.as_of and req.as_of.strip():
            effective_as_of = req.as_of.strip()
        elif asks_for_version:
            dm = _DATE_RE.search(req.question)
            if dm:
                effective_as_of = dm.group(1)

    query_kind = "general"
    tl: dict[str, Any] | None = None

    if asks_for_version:
        query_kind = "bitemporal"
        tl = tool_timeline_as_of(STORE, req.product, live_records, as_of_iso=effective_as_of)
        as_of_view = build_as_of_view(tl, effective_as_of, doc_filter=doc_kw)
        hb = {**tl, **as_of_view}
    elif person_name and any(
        k in ql for k in ("disambiguate", "duplicate", "named", "who is", "collision", "same name")
    ):
        query_kind = "disambiguation"
        hb = tool_resolve_entity(STORE, req.product, live_records, person_name, entity_type="Person", limit=15)
        entities, rels, _ = STORE.get_graph_with_overlay(req.product, live_records)
        matched_ids = {m["id"] for m in hb.get("matches", [])}
        traversal: list[dict[str, Any]] = []
        evidence_ids: set[str] = set()
        by_person_rels: dict[str, list[dict[str, Any]]] = {mid: [] for mid in matched_ids}
        for m in hb.get("matches", []):
            props = m.get("properties") or {}
            eid = props.get("eid") or m["id"].removeprefix("person:")
            role = props.get("role", "Employee")
            traversal.append(
                {
                    "from": f"query:{person_name}",
                    "from_label": f'Name: "{person_name}"',
                    "type": "DISAMBIGUATED_TO",
                    "to": m["id"],
                    "to_label": f"{person_name} [{eid}] · {role}",
                    "src": [eid],
                }
            )
        for r in rels:
            if r["from_entity"] in matched_ids and r["type"] in ("AUTHORED", "REVIEWED", "OPENED", "ASSIGNED_TO"):
                dst = entities.get(r["to_entity"])
                srcs = list((r.get("properties") or {}).get("src") or [])
                evidence_ids.update(srcs)
                if len(by_person_rels[r["from_entity"]]) < 2 and dst is not None:
                    p_ent = entities.get(r["from_entity"])
                    p_props = (p_ent.get("properties") or {}) if p_ent else {}
                    p_eid = p_props.get("eid") or r["from_entity"].removeprefix("person:")
                    p_role = p_props.get("role", "")
                    edge_obj = {
                        "from": r["from_entity"],
                        "from_label": f"{person_name} [{p_eid}] · {p_role}",
                        "type": r["type"],
                        "to": r["to_entity"],
                        "to_label": dst["name"],
                        "src": srcs,
                    }
                    by_person_rels[r["from_entity"]].append(edge_obj)
                    traversal.append(edge_obj)
        hb["name_collisions_disambiguated"] = {
            person_name: [
                (m.get("properties") or {}).get("eid") or m["id"].removeprefix("person:")
                for m in hb.get("matches", [])
            ]
        }
        hb["evidence_ids"] = sorted(evidence_ids)
        hb["traversal_path"] = traversal
    elif asks_for_people and doc_kw:
        rev_only = ("reviewed" in ql or "reviewer" in ql) and not ("author" in ql or "wrote" in ql)
        hb = tool_doc_people(STORE, req.product, live_records, doc_kw, role_filter=role_filter, reviewers_only=rev_only)
        if hb.get("name_collisions_disambiguated"):
            query_kind = "disambiguation"
    elif "reopen" in ql:
        query_kind = "reopened_multihop"
        hb = tool_bug_board(STORE, req.product, live_records, reopened_only=True)
    elif any(k in ql for k in ("not require", "dismiss", "no fix", "didn't need fix", "didn’t need fix")):
        hb = tool_bug_board(STORE, req.product, live_records, dismissed_only=True)
    elif "revert" in ql or (("pr" in ql or "pull request" in ql) and (mentioned_eids or mentioned_comp)):
        hb = tool_pr_board(
            STORE,
            req.product,
            live_records,
            reverted_only="revert" in ql,
            author_eid=mentioned_eids[0] if mentioned_eids else None,
            company=mentioned_comp,
        )
    elif any(k in ql for k in ("bug", "issue")) and any(
        k in ql for k in ("company", "companies", "affected", "resolved", "unresolved", "engineer", "employee")
    ):
        comp_hint = extract_component_hint(req.question)
        unres = "unresolved" in ql
        res_only = ("resolved" in ql) and not unres and not comp_hint
        hb = tool_bug_board(
            STORE,
            req.product,
            live_records,
            resolved_only=res_only,
            unresolved_only=unres,
            component=comp_hint,
            company=mentioned_comp,
        )
    elif "url" in ql or "demo" in ql:
        hb = tool_url_lookup(STORE, req.product, live_records)
    else:
        hb = tool_graph_retrieve(STORE, req.product, live_records, req.question)

    gate = tool_check_answerable_gate(STORE, req.product, live_records, req.question)
    if effective_as_of and tl is None:
        tl = tool_timeline_as_of(STORE, req.product, live_records, as_of_iso=effective_as_of)

    hb_answer, hb_abstained, hb_input_tokens = summarize_hydrabrain(hb, req.question)
    hb["answer"] = hb_answer
    hb["abstained"] = hb_abstained
    hb["verdict"] = "CERTIFIED ABSTENTION" if hb_abstained else "VERIFIED PATH"
    hb["input_tokens"] = hb_input_tokens

    q_vec, emb_label = await _resolve_query_vector(env, req.question)
    vector_rag = run_vector_rag_comparison(
        STORE,
        req.product,
        req.question,
        req.top_k,
        query_vec=q_vec,
        embedding_model_label=emb_label,
        live_records=live_records,
        as_of=effective_as_of,
        hydrabrain_result=hb,
        hydrabrain_abstained=hb_abstained,
        query_kind=query_kind,
    )

    vr_tokens = vector_rag["input_tokens"]
    token_savings_pct = (
        round((1.0 - (hb_input_tokens / vr_tokens)) * 100.0, 1) if vr_tokens > 0 else 0.0
    )

    return {
        "product": req.product,
        "question": req.question,
        "as_of": effective_as_of,
        "query_kind": query_kind,
        "hydrabrain": hb,
        "vector_rag": vector_rag,
        "comparison": {
            "hydrabrain_verdict": hb["verdict"],
            "vector_rag_verdict": vector_rag["verdict"],
            "hydrabrain_abstained": hb_abstained,
            "vector_rag_abstained": vector_rag["abstained"],
            "hydrabrain_input_tokens": hb_input_tokens,
            "vector_rag_input_tokens": vr_tokens,
            "token_savings_pct": token_savings_pct,
        },
        "answerability": gate,
        "timeline": tl,
    }


@app.post("/api/ingest/note")
async def ingest_note_endpoint(req: IngestNoteRequest, request: Request) -> dict[str, Any]:
    if not STORE.has_product(req.product):
        raise HTTPException(status_code=404, detail=f"Product '{req.product}' not in dev snapshot")

    t0 = time.perf_counter()
    env = _get_env(request)
    ev_dt = parse_iso_dt(req.event_time) or datetime.now(UTC)
    source_id, artifact_id = make_note_ids(
        product=req.product,
        text=req.text,
        source_type=req.source_type,
        source_id_in=req.source_id,
        ev_dt=ev_dt,
    )
    entities, relations, suggested_query = extract_live_note_facts(
        STORE,
        product=req.product,
        text=req.text,
        source_type=req.source_type,
        event_time_iso=ev_dt.isoformat(),
        artifact_id=artifact_id,
    )

    existing_records = await _load_live_notes(env, req.product)
    prior = next(
        (r for r in existing_records if r.get("artifact_id") == artifact_id and r.get("source_id") == source_id),
        None,
    )
    deduplicated = prior is not None
    effective_event_time = (
        str(prior.get("event_time", ev_dt.isoformat())) if deduplicated else ev_dt.isoformat()
    )
    notice: str | None = None
    if deduplicated and effective_event_time != ev_dt.isoformat():
        notice = (
            f"Identical text already ingested under source_id '{source_id}' at {effective_event_time}; "
            "retained the existing source version rather than registering a new event_time."
        )

    retired_count = 0
    if not deduplicated:
        note_vec = await _embed_with_workers_ai(env, req.text.strip(), is_query=False)
        emb_b64: str | None = None
        if note_vec is not None:
            q_vec = np.clip(np.round(note_vec * 127.0), -127, 127).astype(np.int8)
            emb_b64 = base64.b64encode(q_vec.tobytes()).decode("ascii")
        new_record = {
            "product": req.product,
            "source_id": source_id,
            "artifact_id": artifact_id,
            "source_type": req.source_type,
            "event_time": effective_event_time,
            "replace_source": req.replace_source,
            "text": req.text.strip(),
            "entities": entities,
            "relations": relations,
            "chunk": build_live_chunk(
                STORE,
                product=req.product,
                artifact_id=artifact_id,
                source_type=req.source_type,
                event_time_iso=effective_event_time,
                text=req.text.strip(),
            ),
            "embedding_b64": emb_b64,
        }
        updated_records = [*existing_records, new_record]
        _, _, retired_count = STORE.get_graph_with_overlay(
            req.product, updated_records, include_invalidated=True
        )
        await _save_live_notes(env, req.product, updated_records)

    ent_by_id = {e["id"]: e for e in entities}
    traversal_path = [
        {
            "from": r["from_entity"],
            "from_label": ent_by_id.get(r["from_entity"], {}).get("name", r["from_entity"]),
            "type": r["type"],
            "to": r["to_entity"],
            "to_label": ent_by_id.get(r["to_entity"], {}).get("name", r["to_entity"]),
            "src": r["properties"].get("src", [artifact_id]),
        }
        for r in relations
    ]

    return {
        "status": "ingested",
        "product": req.product,
        "namespace": f"herb_{req.product.lower()}",
        "source_id": source_id,
        "artifact_id": artifact_id,
        "event_time": effective_event_time,
        "requested_event_time": ev_dt.isoformat(),
        "deduplicated": deduplicated,
        "notice": notice,
        "replace_source": req.replace_source,
        "entities_created": entities,
        "relations_created": relations,
        "entity_count": len(entities),
        "relation_count": len(relations),
        "retired_count": retired_count,
        "traversal_path": traversal_path,
        "suggested_query": suggested_query,
        "suggested_as_of": ev_dt.isoformat()[:10] if req.source_type == "doc_version" else None,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


try:
    from workers import WorkerEntrypoint

    class Default(WorkerEntrypoint):
        async def fetch(self, request: Any) -> Any:
            import asgi

            return await asgi.fetch(app, request.js_object, self.env)
except ImportError:
    # Allows running FastAPI TestClient verification outside the Cloudflare Workers runtime
    pass
