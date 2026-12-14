"""FastAPI backend serving Evidence-Path Studio UI and live HydraDB + SelfGraph endpoints."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from selfgraph import HydraDBStore, SelfGraph

from hydrabrain.baseline.rag import (
    ArtifactChunk,
    DenseVectorRetriever,
    DeterministicHashEmbeddingBackend,
    EmbeddingBackend,
    FastEmbedBackend,
    HERBCorpusIndex,
    HERBDirectory,
    HERBFlattener,
    count_tokens,
)
from hydrabrain.config import DATA_DIR, OUTPUTS_DIR, ROOT_DIR, get_settings
from hydrabrain.data.loader import list_products, load_metadata, load_product, resolve_split
from hydrabrain.graph.ingest import product_namespace
from hydrabrain.graph.ontology import build_enterprise_schema
from hydrabrain.tools.graph_tools import HydraBrainTools

app = FastAPI(title="HydraBrain API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STUDIO_HTML = ROOT_DIR / "ui" / "index.html"
VECTOR_CACHE_DIR = ROOT_DIR / ".hydradb" / "vector_cache"
LIVE_NOTES_DIR = ROOT_DIR / ".hydradb" / "live_notes"

_EID_RE = re.compile(r"\beid_[0-9a-fA-F]{8}\b")
_PR_LINK_RE = re.compile(r"https://github\.com/salesforce/[^/\s\]\),\">]+/pull/\d+")
_URL_RE = re.compile(r"https?://[^\s\]\),\">]+")
_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_CUST_RE = re.compile(r"\bCUST-\d{4}\b")
_PR_NUM_RE = re.compile(r"\bPR#?\s*(\d+)\b", re.IGNORECASE)
_QUOTED_TITLE_RE = re.compile(r"""['"]([^'"]{6,100})['"]""")
_VERSION_TAG_RE = re.compile(r"\b(v\d+(?:\.\d+)?|base|final|latest|new)\b", re.IGNORECASE)

# Explicit phrase patterns for actor role extraction (never inferred from mention order)
_AUTHOR_PHRASE_RE = re.compile(
    r"\b(?:authored|written|created|drafted)\s+by\s+([^.;\n]+?)(?=\b(?:and\s+(?:reviewed|approved|opened)|reviewed\s+by|approved\s+by|opened\s+by)\b|[.;\n]|$)",
    re.IGNORECASE,
)
_REVIEWER_PHRASE_RE = re.compile(
    r"\b(?:reviewed|approved)\s+by\s+([^.;\n]+?)(?=\b(?:and\s+(?:authored|written|opened)|authored\s+by|written\s+by|opened\s+by)\b|[.;\n]|$)",
    re.IGNORECASE,
)
_OPENED_PHRASE_RE = re.compile(
    r"\b(?:opened|submitted|authored)\s+by\s+([^.;\n]+?)(?=\b(?:and\s+(?:reviewed|approved)|reviewed\s+by|approved\s+by)\b|[.;\n]|$)",
    re.IGNORECASE,
)
_ASSIGNED_PHRASE_RE = re.compile(
    r"\b(?:assigned\s+to|owner:?)\s+([^.;\n]+?)(?=[.;\n]|$)",
    re.IGNORECASE,
)

# Word-boundary lifecycle status patterns (negation-safe)
_UNRESOLVED_RE = re.compile(
    r"\b(?:unresolved|not\s+(?:yet\s+)?resolved|still\s+open|not\s+(?:yet\s+)?fixed|unfixed|not\s+(?:yet\s+)?merged|unmerged|no\s+fix\s+(?:yet|available|deployed)|pending\s+fix)\b",
    re.IGNORECASE,
)
_RESOLVED_RE = re.compile(r"\b(?:resolved|fixed|merged)\b", re.IGNORECASE)
_REOPENED_RE = re.compile(r"\breopen(?:ed|ing|s)?\b", re.IGNORECASE)
_DISMISSED_RE = re.compile(
    r"\b(?:not\s+a\s+bug|no\s+fix\s+(?:is\s+)?(?:needed|required)|does\s+not\s+require\s+(?:a\s+)?fix|doesn['’]t\s+require\s+(?:a\s+)?fix|dismissed|won['’]t\s+fix|invalid\s+bug)\b",
    re.IGNORECASE,
)

_DOC_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("market research report", "market research report"),
    ("product vision document", "product vision document"),
    ("product requirements document", "product requirements document"),
    ("technical specifications document", "technical specifications document"),
    ("technical specification", "technical specifications document"),
    ("system design document", "system design document"),
    ("tech spec", "technical specifications document"),
    ("prd", "product requirements document"),
)

_ROLE_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("product manager", "Product Manager"),
    ("chief product officer", "Chief Product Officer"),
    ("qa specialist", "QA Specialist"),
    ("ux researcher", "UX Researcher"),
    ("ux designer", "UX Designer"),
    ("software engineer", "Software Engineer"),
    ("engineering lead", "Engineering Lead"),
    ("engineering manager", "Engineering Manager"),
    ("data scientist", "Data Scientist"),
    ("marketing manager", "Marketing Manager"),
    ("security engineer", "Security Engineer"),
)

_EMBEDDER: EmbeddingBackend | None = None
_DIRECTORY: HERBDirectory | None = None
_FLATTENER: HERBFlattener | None = None
_KNOWN_COMPANIES: set[str] | None = None
_VECTOR_RETRIEVER_CACHE: dict[tuple[str, str], DenseVectorRetriever] = {}
_LIVE_INGESTED_CHUNKS: dict[str, list[ArtifactChunk]] = {}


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


def _get_embedder() -> EmbeddingBackend:
    global _EMBEDDER
    backend_mode = os.getenv("HYDRABRAIN_VECTOR_BACKEND", "fastembed").strip().lower()
    if _EMBEDDER is not None:
        is_hash = isinstance(_EMBEDDER, DeterministicHashEmbeddingBackend)
        if (backend_mode == "hash" and is_hash) or (backend_mode != "hash" and not is_hash):
            return _EMBEDDER
    if backend_mode == "hash":
        _EMBEDDER = DeterministicHashEmbeddingBackend(dim=256)
    else:
        _EMBEDDER = FastEmbedBackend()
    return _EMBEDDER


def _get_flattener() -> HERBFlattener:
    global _DIRECTORY, _FLATTENER
    if _FLATTENER is None:
        _DIRECTORY = HERBDirectory.from_files(
            DATA_DIR / "metadata" / "employee.json",
            DATA_DIR / "metadata" / "customers_data.json",
        )
        _FLATTENER = HERBFlattener(directory=_DIRECTORY, enrich_metadata=True)
    return _FLATTENER


def _get_known_companies() -> set[str]:
    global _KNOWN_COMPANIES
    if _KNOWN_COMPANIES is None:
        meta = load_metadata(DATA_DIR)
        _KNOWN_COMPANIES = {c["company"] for c in meta["customers"] if c.get("company")}
    return _KNOWN_COMPANIES


def _invalidate_vector_cache(product: str) -> None:
    for key in [k for k in _VECTOR_RETRIEVER_CACHE if k[0] == product]:
        del _VECTOR_RETRIEVER_CACHE[key]


def _live_notes_path(product: str) -> Path:
    LIVE_NOTES_DIR.mkdir(parents=True, exist_ok=True)
    safe_prod = re.sub(r"[^a-zA-Z0-9._-]+", "_", product)
    return LIVE_NOTES_DIR / f"{safe_prod}.jsonl"


def _read_persisted_live_notes(product: str) -> list[dict[str, Any]]:
    path = _live_notes_path(product)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            aid = str(rec.get("artifact_id", ""))
            if aid and aid not in seen_ids:
                seen_ids.add(aid)
                records.append(rec)
    except (OSError, ValueError):
        return []
    return records


def _build_chunks_for_live_record(rec: dict[str, Any]) -> list[ArtifactChunk]:
    flattener = _get_flattener()
    artifact_type_map = {
        "slack": "slack",
        "incident": "slack",
        "pr": "prs",
        "doc_version": "documents",
    }
    source_type = str(rec.get("source_type", "slack"))
    art_type = artifact_type_map.get(source_type, "documents")
    artifact_id = str(rec["artifact_id"])
    event_time_iso = str(rec.get("event_time", ""))
    body = str(rec.get("text", "")).strip()
    header_lines = [
        f"[Artifact Type: {art_type} | Artifact ID: {artifact_id}]",
        f"Date: {event_time_iso}",
        f"Source Type: {source_type}",
    ]
    header_lines.extend(flattener._mention_lines(body))
    return flattener._make_chunks(
        product=str(rec["product"]),
        artifact_type=art_type,
        artifact_id=artifact_id,
        occurrence_index=0,
        header_lines=header_lines,
        body=body,
        metadata={"date": event_time_iso, "source_type": source_type, "live_ingest": True},
    )


def _load_live_vector_chunks(product: str) -> list[ArtifactChunk]:
    """Load persisted + in-memory live-ingested chunks so restarts preserve cross-arm corpus parity."""
    if product not in _LIVE_INGESTED_CHUNKS:
        loaded: list[ArtifactChunk] = []
        for rec in _read_persisted_live_notes(product):
            loaded.extend(_build_chunks_for_live_record(rec))
        _LIVE_INGESTED_CHUNKS[product] = loaded
    return list(_LIVE_INGESTED_CHUNKS[product])


def _register_live_vector_chunks(
    req: IngestNoteRequest,
    source_id: str,
    artifact_id: str,
    event_time_iso: str,
) -> dict[str, Any] | None:
    """Persist and mirror live-ingested text into the Vector RAG corpus.

    Returns the prior record if an identical (source_id, artifact_id) was already persisted.
    """
    persisted = _read_persisted_live_notes(req.product)
    prior = next(
        (r for r in persisted if r.get("artifact_id") == artifact_id and r.get("source_id") == source_id),
        None,
    )
    record = {
        "product": req.product,
        "source_id": source_id,
        "artifact_id": artifact_id,
        "source_type": req.source_type,
        "event_time": event_time_iso,
        "text": req.text.strip(),
    }
    if prior is None:
        try:
            with _live_notes_path(req.product).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except OSError:
            pass

    existing = _load_live_vector_chunks(req.product)
    existing_ids = {c.chunk_id for c in existing}
    added = False
    for ch in _build_chunks_for_live_record(record):
        if ch.chunk_id not in existing_ids:
            existing.append(ch)
            existing_ids.add(ch.chunk_id)
            added = True
    _LIVE_INGESTED_CHUNKS[req.product] = existing
    if added:
        _invalidate_vector_cache(req.product)
    return prior


def _get_vector_retriever(product: str) -> DenseVectorRetriever:
    embedder = _get_embedder()
    cache_key = (product, embedder.name)
    if cache_key in _VECTOR_RETRIEVER_CACHE:
        return _VECTOR_RETRIEVER_CACHE[cache_key]

    flattener = _get_flattener()
    base_chunks = flattener.flatten_product_dict(
        load_product(product, DATA_DIR), product_name=product
    )
    live_chunks = _load_live_vector_chunks(product)

    base_precomputed: np.ndarray | None = None
    safe_backend = re.sub(r"[^a-zA-Z0-9._-]+", "_", embedder.name)
    cache_file: Path | None = None
    if not isinstance(embedder, DeterministicHashEmbeddingBackend):
        VECTOR_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = VECTOR_CACHE_DIR / f"{product}__{safe_backend}.npy"
        if cache_file.exists():
            try:
                loaded = np.load(cache_file)
                if loaded.ndim == 2 and loaded.shape[0] == len(base_chunks):
                    base_precomputed = loaded
            except (OSError, ValueError):
                base_precomputed = None

    if base_precomputed is None:
        base_embs = embedder.embed_passages([c.text for c in base_chunks])
        if cache_file is not None and base_embs.size > 0:
            try:
                np.save(cache_file, base_embs)
            except OSError:
                pass
    else:
        base_embs = base_precomputed

    if live_chunks:
        live_embs = embedder.embed_passages([c.text for c in live_chunks])
        all_chunks = base_chunks + live_chunks
        all_embs = np.vstack([base_embs, live_embs]) if base_embs.size > 0 else live_embs
    else:
        all_chunks = base_chunks
        all_embs = base_embs

    index = HERBCorpusIndex(all_chunks, embedder, precomputed_embeddings=all_embs)
    retriever = DenseVectorRetriever(index)
    _VECTOR_RETRIEVER_CACHE[cache_key] = retriever
    return retriever


def _find_doc_query(question: str) -> str | None:
    ql = question.lower()
    for needle, canonical in _DOC_KEYWORDS:
        if needle in ql:
            return canonical
    return None


def _find_role_filter(question: str) -> str | None:
    ql = question.lower()
    for needle, canonical in _ROLE_KEYWORDS:
        if needle in ql or f"{needle}s" in ql:
            return canonical
    return None


def _extract_component_hint(question: str) -> str | None:
    patterns = (
        r"issues?\s+(?:in|with)\s+(?:the\s+)?(.+?)(?:\s+(?:in|of|for)\s+[A-Z][A-Za-z0-9]+|\s+issue|\?|$)",
        r"(?:affected by|resolved)\s+(?:the\s+)?(.+?)\s+issues?\b",
    )
    for pat in patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            cand = m.group(1).strip(" ?.,")
            low = cand.lower()
            if (
                len(cand) >= 5
                and low not in ("issues", "bugs", "customer bugs", "the issues")
                and not low.startswith(("bugs ", "customer ", "maximum ", "the maximum "))
            ):
                return cand
    return None


def _extract_person_name_query(question: str) -> str | None:
    patterns = (
        r"(?:named|called|disambiguate(?:\s+all)?(?:\s+employees)?(?:\s+named)?)\s+([A-Z][a-z]+\s+[A-Z][a-z]+)",
        r"who\s+is\s+([A-Z][a-z]+\s+[A-Z][a-z]+)",
    )
    for pat in patterns:
        m = re.search(pat, question)
        if m:
            return m.group(1).strip()
    return None


def _parse_iso_dt(raw: str | None, *, end_of_day: bool = False) -> datetime | None:
    if not raw:
        return None
    s = raw.strip()
    if len(s) == 10 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        s = f"{s}T23:59:59+00:00" if end_of_day else f"{s}T00:00:00+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _build_as_of_view(
    timeline: dict[str, Any],
    as_of_iso: str | None,
    doc_filter: str | None = None,
) -> dict[str, Any]:
    as_of_dt = _parse_iso_dt(as_of_iso, end_of_day=True)
    active_versions: list[dict[str, Any]] = []
    retired_versions: list[dict[str, Any]] = []
    future_versions: list[dict[str, Any]] = []
    traversal: list[dict[str, Any]] = []
    evidence_ids: set[str] = set()

    for edge in timeline.get("version_edges", []):
        to_label = str(edge.get("to", ""))
        from_label = str(edge.get("from", ""))
        if doc_filter and doc_filter not in to_label.lower() and doc_filter not in from_label.lower():
            continue
        srcs = list(edge.get("src") or [])
        rel_type = edge.get("relation_type", "")

        if rel_type == "SUPERSEDES":
            traversal.append(
                {
                    "from": f"doc:{from_label}",
                    "from_label": from_label,
                    "type": "SUPERSEDES",
                    "to": f"doc:{to_label}",
                    "to_label": to_label,
                    "src": srcs,
                }
            )
            evidence_ids.update(srcs)
            continue

        if rel_type != "CURRENT_VERSION":
            continue

        ev_dt = _parse_iso_dt(edge.get("event_time"))
        inv_dt = _parse_iso_dt(edge.get("invalidated_at"))
        if as_of_dt is not None:
            if ev_dt is not None and ev_dt > as_of_dt:
                status = "FUTURE_AT_AS_OF"
                future_versions.append({**edge, "status_at_as_of": status})
            elif inv_dt is not None and inv_dt <= as_of_dt:
                status = "RETIRED_BEFORE_AS_OF"
                retired_versions.append({**edge, "status_at_as_of": status})
            else:
                status = "ACTIVE_AT_AS_OF"
                active_versions.append({**edge, "status_at_as_of": status})
        else:
            if edge.get("is_retired"):
                status = "RETIRED"
                retired_versions.append({**edge, "status_at_as_of": status})
            else:
                status = "ACTIVE"
                active_versions.append({**edge, "status_at_as_of": status})

        evidence_ids.update(srcs)
        traversal.append(
            {
                "from": f"product:{from_label}",
                "from_label": from_label,
                "type": f"CURRENT_VERSION ({'ACTIVE' if status.startswith('ACTIVE') else ('FUTURE' if status.startswith('FUTURE') else 'RETIRED')})",
                "to": f"doc:{to_label}",
                "to_label": to_label,
                "src": srcs,
                "is_retired": not status.startswith("ACTIVE"),
            }
        )

    active_versions.sort(key=lambda x: str(x.get("event_time") or ""))
    retired_versions.sort(key=lambda x: str(x.get("event_time") or ""))
    future_versions.sort(key=lambda x: str(x.get("event_time") or ""))

    return {
        "as_of": as_of_iso,
        "doc_filter": doc_filter,
        "active_versions": active_versions,
        "retired_versions": retired_versions,
        "future_versions": future_versions,
        "evidence_ids": sorted(evidence_ids),
        "traversal_path": traversal,
    }


def _run_vector_rag_comparison(
    product: str,
    question: str,
    top_k: int,
    *,
    as_of: str | None,
    hydrabrain_result: dict[str, Any],
    hydrabrain_abstained: bool,
    query_kind: str,
) -> dict[str, Any]:
    retriever = _get_vector_retriever(product)
    t0 = time.perf_counter()
    items = retriever.retrieve(question, top_k=top_k, deduplicate_by_artifact=True)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    combined_text = "\n\n".join(it.chunk.text for it in items)
    input_tokens = count_tokens(f"{question}\n{combined_text}")
    known_companies = _get_known_companies()

    extracted_eids = sorted(set(_EID_RE.findall(combined_text)))
    extracted_companies = sorted(c for c in known_companies if c.lower() in combined_text.lower())
    extracted_pr_links = sorted(set(_PR_LINK_RE.findall(combined_text)))
    extracted_urls = sorted(set(_URL_RE.findall(combined_text)))

    as_of_dt = _parse_iso_dt(as_of, end_of_day=True)
    future_leak_ids: list[str] = []
    retired_leak_ids: list[str] = []
    chunk_rows: list[dict[str, Any]] = []

    retired_set = {
        s
        for v in (hydrabrain_result.get("retired_versions") or [])
        for s in (v.get("src") or [])
    }
    future_set = {
        s
        for v in (hydrabrain_result.get("future_versions") or [])
        for s in (v.get("src") or [])
    }

    for it in items:
        meta = dict(it.chunk.metadata or {})
        date_str = str(meta.get("date") or meta.get("timestamp") or meta.get("created_at") or "")
        if not date_str:
            dm = _DATE_RE.search(it.chunk.text[:300])
            if dm:
                date_str = dm.group(1)

        flags: list[str] = []
        if as_of_dt is not None:
            c_dt = _parse_iso_dt(date_str[:10]) if date_str else None
            if it.chunk.artifact_id in future_set or (c_dt is not None and c_dt > as_of_dt):
                flags.append(f"FUTURE LEAK (> {as_of})")
                future_leak_ids.append(it.chunk.artifact_id)
            if it.chunk.artifact_id in retired_set:
                flags.append("SUPERSEDED / RETIRED VERSION")
                retired_leak_ids.append(it.chunk.artifact_id)
        elif it.chunk.artifact_id in retired_set:
            flags.append("SUPERSEDED / RETIRED VERSION")
            retired_leak_ids.append(it.chunk.artifact_id)

        snippet = re.sub(r"\s+", " ", it.chunk.text).strip()
        chunk_rows.append(
            {
                "rank": it.rank,
                "score": round(it.score, 4),
                "artifact_id": it.chunk.artifact_id,
                "artifact_type": it.chunk.artifact_type,
                "chunk_id": it.chunk.chunk_id,
                "token_count": it.chunk.token_count,
                "date": date_str[:19] if date_str else None,
                "flags": flags,
                "snippet": snippet[:340] + ("…" if len(snippet) > 340 else ""),
            }
        )

    # Derive verdicts and diagnostics strictly from checked retrieval observations
    failure_modes: list[str] = []
    observed_gap = False

    if hydrabrain_abstained and items:
        observed_gap = True
        verdict = "HALLUCINATION RISK · NO ABSTENTION GATE"
        failure_modes.append(
            f"Retrieval has no abstention gate: returned top-{len(items)} chunks ({input_tokens:,} tokens) despite 0 qualifying HydraDB paths."
        )
        if extracted_companies and ("company" in question.lower() or "companies" in question.lower()):
            noun = "company name" if len(extracted_companies) == 1 else "company names"
            failure_modes.append(
                f"Retrieved chunks contain {len(extracted_companies)} unverified {noun} ({', '.join(extracted_companies[:5])}) from unrelated bug-channel context."
            )
        elif extracted_eids:
            noun = "employee ID" if len(extracted_eids) == 1 else "employee IDs"
            failure_modes.append(
                f"Retrieved chunks contain {len(extracted_eids)} unverified {noun} ({', '.join(extracted_eids[:5])}) that do not satisfy the query constraints."
            )
    elif query_kind == "bitemporal":
        if future_leak_ids or retired_leak_ids:
            observed_gap = True
            verdict = "TEMPORALLY BLIND TOP-K"
            if future_leak_ids:
                failure_modes.append(
                    f"Leaked {len(future_leak_ids)} future artifact(s) dated after {as_of}: {', '.join(future_leak_ids[:3])}."
                )
            if retired_leak_ids:
                failure_modes.append(
                    f"Retrieved {len(retired_leak_ids)} retired/superseded version(s): {', '.join(retired_leak_ids[:3])}."
                )
        else:
            verdict = "NO TEMPORAL FILTER (TOP-K)"
            failure_modes.append(
                f"Dense retrieval applies no as_of={as_of or 'latest'} filter (0 temporal leaks observed in these top-{len(items)} chunks)."
            )
    elif query_kind == "disambiguation":
        if hydrabrain_result.get("matches"):
            resolved_eids = {
                m.get("properties", {}).get("eid") or str(m.get("id", "")).removeprefix("person:")
                for m in hydrabrain_result["matches"]
            }
        else:
            resolved_eids = set(hydrabrain_result.get("employee_ids") or [])
        missing_eids = sorted(resolved_eids - set(extracted_eids))
        extra_eids = sorted(set(extracted_eids) - resolved_eids)
        if missing_eids or extra_eids:
            observed_gap = True
            verdict = "UNRESOLVED NAME COLLISIONS"
            if missing_eids:
                failure_modes.append(
                    f"Missed {len(missing_eids)} matching employee ID(s) in top-{len(items)} chunks: {', '.join(missing_eids[:5])}."
                )
            if extra_eids:
                failure_modes.append(
                    f"Mixed {len(extra_eids)} unrelated employee ID(s) into top-{len(items)} context: {', '.join(extra_eids[:5])}."
                )
        else:
            verdict = "UNSTRUCTURED TOP-K (NO ENTITY GRAPH)"
            failure_modes.append(
                f"All {len(resolved_eids)} employee IDs appeared in top-{len(items)} text chunks, but without canonical Person disambiguation or typed provenance edges."
            )
    elif query_kind == "reopened_multihop":
        gold_top = set(hydrabrain_result.get("top_pr_authors_tied") or [])
        hit_top = sorted(gold_top & set(extracted_eids))
        miss_top = sorted(gold_top - set(extracted_eids))
        extra_eids = sorted(set(extracted_eids) - gold_top)
        if miss_top or extra_eids:
            observed_gap = True
            verdict = "MISSED MULTI-HOP JOIN"
            if gold_top and miss_top:
                failure_modes.append(
                    f"Retrieved only {len(hit_top)}/{len(gold_top)} verified top reopened-bug PR authors in top-{len(items)} chunks"
                    f" (missed: {', '.join(miss_top[:5])})."
                )
            elif gold_top and extra_eids:
                noun = "employee ID" if len(extra_eids) == 1 else "employee IDs"
                failure_modes.append(
                    f"Found all {len(gold_top)}/{len(gold_top)} top authors, but mixed with {len(extra_eids)} non-top {noun} without graph aggregation."
                )
            if extra_eids and (miss_top or not gold_top):
                failure_modes.append(
                    f"Pulled {len(extra_eids)} non-top employee ID(s) into top-{len(items)} context without PR-to-reopened-Bug aggregation."
                )
        else:
            verdict = "FLAT TOP-K (NO GRAPH AGGREGATION)"
            failure_modes.append(
                "Flat chunks contain candidate IDs but cannot verify or rank distinct PR counts across reopened bug events."
            )
    else:
        verdict = "FLAT TOP-K SIMILARITY"
        failure_modes.append(
            f"Retrieved top-{len(items)} nearest chunks ({input_tokens:,} tokens) without typed ontology joins or source-path verification."
        )

    # Build a grounded, deterministic preview of what dense retrieval surfaces
    if hydrabrain_abstained and items:
        if extracted_companies and ("company" in question.lower() or "companies" in question.lower()):
            answer_text = (
                f"Unverified company mentions in top-{len(items)} retrieved chunks: "
                + ", ".join(extracted_companies[:8])
            )
        elif extracted_eids:
            answer_text = (
                f"Unverified employee ID mentions in top-{len(items)} retrieved chunks: "
                + ", ".join(extracted_eids[:8])
            )
        else:
            answer_text = (
                f"Returned top-{len(items)} nearest chunks without an abstention gate: "
                f"{chunk_rows[0]['artifact_id']}"
            )
    elif query_kind == "bitemporal":
        doc_ids = [c["artifact_id"] for c in chunk_rows if c["artifact_type"] == "documents"][:4]
        answer_text = (
            "Top retrieved document artifacts (unfiltered by as_of): "
            + (", ".join(doc_ids) if doc_ids else ", ".join(c["artifact_id"] for c in chunk_rows[:4]))
        )
    elif "company" in question.lower() or "companies" in question.lower():
        answer_text = (
            "Company mentions in top-k chunks: "
            + (", ".join(extracted_companies[:8]) if extracted_companies else "None found in top-k chunks")
        )
    elif extracted_eids:
        answer_text = "Employee ID mentions in top-k chunks: " + ", ".join(extracted_eids[:10])
    elif extracted_pr_links:
        answer_text = "PR link mentions in top-k chunks: " + ", ".join(extracted_pr_links[:5])
    else:
        answer_text = chunk_rows[0]["snippet"] if chunk_rows else "No chunks retrieved."

    return {
        "arm": "vector_rag",
        "embedding_model": retriever.index.embedder.name,
        "top_k": top_k,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "abstained": len(items) == 0,
        "observed_gap": observed_gap,
        "verdict": verdict,
        "answer": answer_text,
        "failure_modes": failure_modes,
        "retrieved_artifact_ids": [c["artifact_id"] for c in chunk_rows],
        "extracted_candidates": {
            "employee_ids": extracted_eids[:15],
            "companies": extracted_companies[:15],
            "pr_links": extracted_pr_links[:10],
            "urls": extracted_urls[:10],
        },
        "chunks": chunk_rows,
    }


def _summarize_hydrabrain(
    hb: dict[str, Any],
    question: str,
) -> tuple[str, bool, int]:
    tool = hb.get("tool", "")
    abstained = False
    answer = ""

    if tool == "doc_people":
        eids = hb.get("employee_ids") or []
        abstained = len(eids) == 0
        if abstained:
            answer = (
                f"CERTIFIED ABSTENTION — 0 matching people found in HydraDB for "
                f"'{hb.get('doc_query', '')}' under the requested role/relation constraints."
            )
        else:
            collisions = hb.get("name_collisions_disambiguated") or {}
            col_note = (
                f" | Disambiguated name collisions: {json.dumps(collisions)}" if collisions else ""
            )
            answer = f"Verified {len(eids)} distinct employee IDs: {', '.join(eids)}{col_note}"
    elif tool == "resolve_entity":
        matches = hb.get("matches") or []
        abstained = len(matches) == 0
        if abstained:
            answer = f"CERTIFIED ABSTENTION — 0 matching entities found for '{hb.get('query', '')}'."
        else:
            parts = []
            for m in matches:
                props = m.get("properties") or {}
                eid = props.get("eid") or str(m.get("id", "")).removeprefix("person:")
                role = props.get("role") or m.get("type", "")
                org = props.get("org") or ""
                loc = props.get("location") or ""
                meta_str = ", ".join(p for p in (role, org, loc) if p)
                parts.append(f"{eid} ({meta_str})" if meta_str else eid)
            answer = (
                f"Disambiguated {len(matches)} distinct canonical identities for "
                f"'{hb.get('query', '')}': " + " · ".join(parts)
            )
    elif tool == "bug_board":
        bug_count = int(hb.get("bug_count", 0))
        abstained = bug_count == 0
        ql = question.lower()
        if abstained:
            answer = (
                "CERTIFIED ABSTENTION — HydraDB verified 0 qualifying bugs matching the "
                "reopened/dismissed/component constraints (0 hallucinated entities)."
            )
        elif "reopen" in ql and ("author" in ql or "engineer" in ql or "employee" in ql):
            top = hb.get("top_pr_authors_tied") or []
            answer = (
                f"Verified across {bug_count} reopened bugs: top PR authors tied at max distinct PRs = "
                + (", ".join(top) if top else "none")
                + f" | Impacted companies: {', '.join(hb.get('impacted_companies') or [])}"
            )
        elif "company" in ql or "companies" in ql:
            comps = hb.get("impacted_companies") or []
            answer = (
                f"Verified {len(comps)} impacted companies across {bug_count} bugs: "
                + ", ".join(comps)
            )
        else:
            top = hb.get("top_pr_authors_tied") or []
            answer = (
                f"Verified {bug_count} bugs | Top PR authors: {', '.join(top)} | "
                f"Companies: {', '.join(hb.get('impacted_companies') or [])}"
            )
    elif tool == "pr_board":
        count = int(hb.get("count", 0))
        abstained = count == 0
        if abstained:
            answer = "CERTIFIED ABSTENTION — 0 qualifying PRs found in HydraDB."
        else:
            links = hb.get("links") or []
            answer = f"Verified {count} PR(s): {', '.join(links[:6])}"
    elif tool == "timeline_as_of":
        active = hb.get("active_versions") or []
        retired = hb.get("retired_versions") or []
        future = hb.get("future_versions") or []
        abstained = len(active) == 0 and len(retired) == 0
        as_of_lbl = hb.get("as_of") or "latest"
        active_names = [v["to"] for v in active]
        answer = (
            f"As of {as_of_lbl}: {len(active)} ACTIVE version(s) "
            f"[{', '.join(active_names[:4])}] · {len(retired)} RETIRED before {as_of_lbl} · "
            f"{len(future)} FUTURE (excluded)."
        )
    elif tool == "url_lookup":
        urls = hb.get("urls") or []
        abstained = len(urls) == 0
        answer = (
            "CERTIFIED ABSTENTION — 0 qualifying URLs found in HydraDB."
            if abstained
            else f"Verified {len(urls)} URL(s): {', '.join(u['link'] for u in urls[:5] if u.get('link'))}"
        )
    else:
        ev = hb.get("evidence") or []
        abstained = len(ev) == 0
        answer = (
            "CERTIFIED ABSTENTION — 0 grounded evidence paths found in HydraDB."
            if abstained
            else str(hb.get("context", ""))[:360]
        )

    # Count complete untruncated comparable payload (excluding UI-only SVG layout arrays)
    compact_payload = {
        k: v
        for k, v in hb.items()
        if k not in ("traversal_path", "version_edges")
    }
    input_tokens = count_tokens(f"{question}\n{json.dumps(compact_payload, default=str)}")
    return answer, abstained, input_tokens


def _slug_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:56] or "note"


def _extract_eids_from_pattern(pattern: re.Pattern[str], text: str) -> list[str]:
    found: list[str] = []
    for m in pattern.finditer(text):
        for eid in _EID_RE.findall(m.group(1)):
            if eid not in found:
                found.append(eid)
    return found


def _extract_live_note_facts(
    req: IngestNoteRequest,
    artifact_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Turn pasted Slack/PR/incident/spec text into typed SelfGraph ontology entities & relations."""
    meta = load_metadata(DATA_DIR)
    employees: dict[str, dict[str, Any]] = meta["employees"]
    customers_by_id: dict[str, dict[str, Any]] = {c["id"]: c for c in meta["customers"]}
    known_companies = _get_known_companies()

    text = req.text.strip()
    tl = text.lower()
    prod_nid = f"product:{req.product.lower()}"

    entities: dict[str, dict[str, Any]] = {
        prod_nid: {
            "id": prod_nid,
            "type": "Product",
            "name": req.product,
            "properties": {},
            "aliases": [req.product],
        }
    }
    relations: list[dict[str, Any]] = []
    rel_keys: set[tuple[str, str, str]] = set()

    def add_ent(
        nid: str,
        etype: str,
        name: str,
        props: dict[str, Any] | None = None,
        aliases: list[str] | None = None,
    ) -> None:
        if nid not in entities:
            entities[nid] = {
                "id": nid,
                "type": etype,
                "name": name,
                "properties": dict(props or {}),
                "aliases": list(dict.fromkeys(aliases or [])),
            }

    def add_rel(src: str, rtype: str, dst: str, extra: dict[str, Any] | None = None) -> None:
        key = (src, rtype, dst)
        if key in rel_keys:
            return
        rel_keys.add(key)
        props = dict(extra or {})
        props["src"] = [artifact_id]
        relations.append(
            {
                "from_entity": src,
                "type": rtype,
                "to_entity": dst,
                "properties": props,
            }
        )

    # 1. Resolve mentioned employees (eid_*) and parse explicit role phrases
    person_nids: list[str] = []
    for eid in dict.fromkeys(_EID_RE.findall(text)):
        info = employees.get(eid, {})
        full_name = info.get("name", eid)
        p_nid = f"person:{eid}"
        add_ent(
            p_nid,
            "Person",
            f"{full_name} ({eid})",
            {
                "eid": eid,
                "full_name": full_name,
                "role": info.get("role", ""),
                "org": info.get("org", ""),
                "location": info.get("location", ""),
            },
            aliases=[eid, full_name],
        )
        add_rel(p_nid, "WORKS_ON", prod_nid)
        person_nids.append(p_nid)

    explicit_authors = [f"person:{e}" for e in _extract_eids_from_pattern(_AUTHOR_PHRASE_RE, text)]
    explicit_reviewers = [f"person:{e}" for e in _extract_eids_from_pattern(_REVIEWER_PHRASE_RE, text)]
    explicit_openers = [f"person:{e}" for e in _extract_eids_from_pattern(_OPENED_PHRASE_RE, text)]
    explicit_assignees = [f"person:{e}" for e in _extract_eids_from_pattern(_ASSIGNED_PHRASE_RE, text)]

    # 2. Resolve mentioned customers (CUST-XXXX) and companies
    company_nids: list[str] = []
    for cid in dict.fromkeys(_CUST_RE.findall(text)):
        cinfo = customers_by_id.get(cid, {})
        comp = cinfo.get("company", "")
        c_nid = f"customer:{cid.lower()}"
        add_ent(
            c_nid,
            "Customer",
            f"{cinfo.get('name', cid)} ({cid})",
            {"customer_id": cid, "company": comp, "role": cinfo.get("role", "")},
            aliases=[cid],
        )
        if comp:
            comp_nid = f"company:{_slug_id(comp)}"
            add_ent(comp_nid, "Company", comp, {}, aliases=[comp])
            add_rel(c_nid, "BELONGS_TO", comp_nid)
            if comp_nid not in company_nids:
                company_nids.append(comp_nid)

    for comp in sorted(known_companies):
        if comp.lower() in tl:
            comp_nid = f"company:{_slug_id(comp)}"
            add_ent(comp_nid, "Company", comp, {}, aliases=[comp])
            if comp_nid not in company_nids:
                company_nids.append(comp_nid)

    # 3. Document version / supersession extraction
    doc_kw = _find_doc_query(text)
    doc_nid: str | None = None
    if req.source_type == "doc_version" or (
        doc_kw
        and any(k in tl for k in ("version", "supersede", "authored", "reviewed", "v2", "v3", "v4", "update"))
    ):
        doc_type = (doc_kw or "Product Requirements Document").title()
        vm = _VERSION_TAG_RE.search(text)
        stage = vm.group(1).lower() if vm else "live"
        doc_nid = f"document:{artifact_id}"
        add_ent(
            doc_nid,
            "Document",
            f"{doc_type} [{stage}] ({artifact_id})",
            {
                "doc_type": doc_type,
                "version_stage": stage,
                "date": req.event_time or datetime.now(UTC).isoformat(),
                "artifact_id": artifact_id,
            },
            aliases=[artifact_id, doc_type],
        )
        add_rel(prod_nid, "CURRENT_VERSION", doc_nid, {"doc_type": doc_type})
        for p_nid in explicit_authors:
            add_rel(p_nid, "AUTHORED", doc_nid)
        for p_nid in explicit_reviewers:
            add_rel(p_nid, "REVIEWED", doc_nid)

    # 4. PR extraction
    pr_links = list(dict.fromkeys(_PR_LINK_RE.findall(text)))
    pr_nums = list(dict.fromkeys(_PR_NUM_RE.findall(text)))
    pr_nids: list[str] = []
    for plink in pr_links:
        num = int(plink.rsplit("/", 1)[-1])
        pr_nid = f"pr:{req.product.lower()}:{num}"
        add_ent(
            pr_nid,
            "PR",
            f"PR#{num} (live ingest)",
            {
                "number": num,
                "link": plink,
                "title": text[:90],
                "is_internal": True,
                "is_revert": "revert" in tl,
                "artifact_id": artifact_id,
                "created_at": req.event_time or datetime.now(UTC).isoformat(),
            },
            aliases=[plink, f"PR#{num}"],
        )
        pr_nids.append(pr_nid)
    if not pr_nids and pr_nums:
        num = int(pr_nums[0])
        pr_nid = f"pr:{req.product.lower()}:{num}"
        link = f"https://github.com/salesforce/{req.product}/pull/{num}"
        add_ent(
            pr_nid,
            "PR",
            f"PR#{num} (live ingest)",
            {
                "number": num,
                "link": link,
                "title": text[:90],
                "is_internal": True,
                "is_revert": "revert" in tl,
                "artifact_id": artifact_id,
                "created_at": req.event_time or datetime.now(UTC).isoformat(),
            },
            aliases=[link, f"PR#{num}"],
        )
        pr_nids.append(pr_nid)

    for pr_nid in pr_nids:
        for opener_nid in explicit_openers:
            add_rel(opener_nid, "OPENED", pr_nid)
        for rev_nid in explicit_reviewers:
            add_rel(rev_nid, "REVIEWED", pr_nid)

    # 5. Bug / incident extraction (with negation-safe status parsing)
    bug_nid: str | None = None
    is_bug = req.source_type == "incident" or any(
        k in tl for k in ("bug", "incident", "escalation", "p0", "reopen", "regression", "outage")
    )
    if is_bug and doc_nid is None:
        qm = _QUOTED_TITLE_RE.search(text)
        bug_title = qm.group(1) if qm else text.splitlines()[0][:72]
        is_unresolved = bool(_UNRESOLVED_RE.search(text))
        reopened = bool(_REOPENED_RE.search(text))
        dismissed = (not is_unresolved) and bool(_DISMISSED_RE.search(text))
        resolved = (
            not is_unresolved
            and not reopened
            and not dismissed
            and (bool(_RESOLVED_RE.search(text)) or bool(pr_nids))
        )
        status = (
            "reopened"
            if reopened
            else ("dismissed" if dismissed else ("resolved" if resolved else "open"))
        )
        bug_nid = f"bug:{req.product.lower()}:{_slug_id(bug_title)}"
        add_ent(
            bug_nid,
            "Bug",
            bug_title,
            {
                "channel": f"live-{req.source_type}",
                "status": status,
                "reopened": reopened,
                "dismissed": dismissed,
                "artifact_id": artifact_id,
            },
            aliases=[bug_title, artifact_id],
        )
        ev_type = status.upper() if status != "open" else "REPORTED"
        ev_nid = f"bugevent:{artifact_id}:{ev_type.lower()}"
        ev_ts = req.event_time or datetime.now(UTC).isoformat()
        add_ent(
            ev_nid,
            "BugEvent",
            f"{ev_type} @ {ev_ts[:16]}",
            {"event_type": ev_type, "timestamp": ev_ts, "artifact_id": artifact_id, "text": text[:240]},
        )
        add_rel(bug_nid, "HAS_EVENT", ev_nid)
        for comp_nid in company_nids:
            add_rel(bug_nid, "IMPACTS", comp_nid)
        for pr_nid in pr_nids:
            add_rel(pr_nid, "FIXES", bug_nid)
        for asg_nid in explicit_assignees:
            add_rel(bug_nid, "ASSIGNED_TO", asg_nid)

    # Fallback Topic entity if user pasted arbitrary prose without structured markers
    if len(relations) == 0:
        topic_title = text.splitlines()[0][:64]
        t_nid = f"topic:{artifact_id}"
        add_ent(t_nid, "Topic", topic_title, {"artifact_id": artifact_id}, aliases=[topic_title])
        if doc_nid:
            add_rel(doc_nid, "CURRENT_STATE", t_nid)
        else:
            d_nid = f"document:{artifact_id}"
            add_ent(
                d_nid,
                "Document",
                f"Live Note ({artifact_id})",
                {
                    "doc_type": req.source_type,
                    "date": req.event_time or datetime.now(UTC).isoformat(),
                    "artifact_id": artifact_id,
                },
            )
            add_rel(prod_nid, "CURRENT_VERSION", d_nid)
            add_rel(d_nid, "CURRENT_STATE", t_nid)

    # Suggest an immediate follow-up query for Evidence Explorer
    if doc_nid is not None:
        ev_date = (req.event_time or datetime.now(UTC).isoformat())[:10]
        suggested_query = (
            f"What is the current version of the {doc_kw or 'Product Requirements Document'} "
            f"for {req.product} as of {ev_date}?"
        )
    elif bug_nid is not None and bool(_REOPENED_RE.search(text)):
        suggested_query = (
            f"Find the employee IDs of engineers who authored PRs in {req.product} "
            f"for bug fixes that are now reopened by customers."
        )
    elif bug_nid is not None:
        suggested_query = f"Find the names of companies affected by bugs in {req.product}?"
    elif pr_nids and explicit_openers:
        eid_0 = explicit_openers[0].removeprefix("person:")
        suggested_query = f"Find all PR links submitted by {eid_0} in {req.product}?"
    else:
        suggested_query = f"Summarize recent updates and provenance for {req.product}"

    return list(entities.values()), relations, suggested_query


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    if STUDIO_HTML.exists():
        return STUDIO_HTML.read_text()
    return "<h1>HydraBrain API Running</h1><p>UI bundle not yet copied to ui/index.html</p>"


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "products": len(list_products(DATA_DIR)),
        "dev_split": resolve_split("dev", DATA_DIR),
    }


@app.get("/api/products")
async def products() -> dict[str, Any]:
    return {"dev": resolve_split("dev", DATA_DIR), "held_out": resolve_split("held_out", DATA_DIR)}


def _load_multi_model_benchmark() -> dict[str, Any] | None:
    mm_path = ROOT_DIR / "docs" / "multi_model_benchmark.json"
    if mm_path.exists():
        return json.loads(mm_path.read_text(encoding="utf-8"))
    return None


@app.get("/api/benchmark")
async def benchmark() -> dict[str, Any]:
    payload: dict[str, Any] | None = None
    path = OUTPUTS_DIR / "eval_results.json"
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        fallback = ROOT_DIR / "docs" / "benchmark_summary.json"
        if fallback.exists():
            payload = json.loads(fallback.read_text(encoding="utf-8"))
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail="Run make eval first to generate outputs/eval_results.json",
        )
    mm = _load_multi_model_benchmark()
    if mm is not None and "multi_model" not in payload:
        payload = {**payload, "multi_model": mm}
    return payload


@app.get("/api/benchmark/multi-model")
async def benchmark_multi_model() -> dict[str, Any]:
    mm = _load_multi_model_benchmark()
    if mm is None:
        raise HTTPException(
            status_code=404,
            detail="docs/multi_model_benchmark.json not found",
        )
    return mm


@app.get("/api/timeline")
async def timeline(
    product: str = Query("ActionGenie"),
    as_of: str | None = Query(None),
) -> dict[str, Any]:
    async with HydraBrainTools(product) as tools:
        return await tools.timeline_as_of(as_of_iso=as_of)


@app.get("/api/graph/subgraph")
async def subgraph(
    product: str = Query("ActionGenie"),
    query: str = Query("Market Research Report"),
) -> dict[str, Any]:
    async with HydraBrainTools(product) as tools:
        res = await tools.doc_people(query)
        if not res["employee_ids"]:
            return await tools.bug_board()
        return res


@app.post("/api/query")
async def query_endpoint(req: QueryRequest) -> dict[str, Any]:
    ql = req.question.lower()
    doc_kw = _find_doc_query(req.question)
    role_filter = _find_role_filter(req.question)
    person_name = _extract_person_name_query(req.question)
    mentioned_eids = _EID_RE.findall(req.question)
    known_companies = _get_known_companies()
    mentioned_comp = next((c for c in known_companies if c.lower() in ql), None)

    # Explicit version/timeline intent only — never hijack author/reviewer/bug/PR questions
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

    async with HydraBrainTools(req.product) as tools:
        if asks_for_version:
            query_kind = "bitemporal"
            tl = await tools.timeline_as_of(as_of_iso=effective_as_of)
            as_of_view = _build_as_of_view(tl, effective_as_of, doc_filter=doc_kw)
            hb = {**tl, **as_of_view}
        elif person_name and any(
            k in ql for k in ("disambiguate", "duplicate", "named", "who is", "collision", "same name")
        ):
            query_kind = "disambiguation"
            hb = await tools.resolve_entity(person_name, entity_type="Person", limit=15)
            entities, rels = await tools._load_namespace_snapshot(tools._shared_graph)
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
                if r.from_entity in matched_ids and r.type in ("AUTHORED", "REVIEWED", "OPENED", "ASSIGNED_TO"):
                    dst = entities.get(r.to_entity)
                    srcs = list((r.properties or {}).get("src") or [])
                    evidence_ids.update(srcs)
                    if len(by_person_rels[r.from_entity]) < 2 and dst is not None:
                        p_ent = entities.get(r.from_entity)
                        p_props = (p_ent.properties or {}) if p_ent else {}
                        p_eid = p_props.get("eid") or r.from_entity.removeprefix("person:")
                        p_role = p_props.get("role", "")
                        edge_obj = {
                            "from": r.from_entity,
                            "from_label": f"{person_name} [{p_eid}] · {p_role}",
                            "type": r.type,
                            "to": r.to_entity,
                            "to_label": dst.name,
                            "src": srcs,
                        }
                        by_person_rels[r.from_entity].append(edge_obj)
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
            hb = await tools.doc_people(doc_kw, role_filter=role_filter, reviewers_only=rev_only)
            if hb.get("name_collisions_disambiguated"):
                query_kind = "disambiguation"
        elif "reopen" in ql:
            query_kind = "reopened_multihop"
            hb = await tools.bug_board(reopened_only=True)
        elif any(k in ql for k in ("not require", "dismiss", "no fix", "didn't need fix", "didn’t need fix")):
            hb = await tools.bug_board(dismissed_only=True)
        elif "revert" in ql or (("pr" in ql or "pull request" in ql) and (mentioned_eids or mentioned_comp)):
            hb = await tools.pr_board(
                reverted_only="revert" in ql,
                author_eid=mentioned_eids[0] if mentioned_eids else None,
                company=mentioned_comp,
            )
        elif any(k in ql for k in ("bug", "issue")) and any(
            k in ql for k in ("company", "companies", "affected", "resolved", "unresolved", "engineer", "employee")
        ):
            comp_hint = _extract_component_hint(req.question)
            unres = "unresolved" in ql
            res_only = ("resolved" in ql) and not unres and not comp_hint
            hb = await tools.bug_board(
                resolved_only=res_only,
                unresolved_only=unres,
                component=comp_hint,
                company=mentioned_comp,
            )
        elif "url" in ql or "demo" in ql:
            hb = await tools.url_lookup()
        else:
            hb = await tools.graph_retrieve_and_verify(req.question)

        gate = await tools.check_answerable_gate(req.question)
        if effective_as_of and tl is None:
            tl = await tools.timeline_as_of(as_of_iso=effective_as_of)

    hb_answer, hb_abstained, hb_input_tokens = _summarize_hydrabrain(hb, req.question)
    hb["answer"] = hb_answer
    hb["abstained"] = hb_abstained
    hb["verdict"] = "CERTIFIED ABSTENTION" if hb_abstained else "VERIFIED PATH"
    hb["input_tokens"] = hb_input_tokens

    vector_rag = _run_vector_rag_comparison(
        req.product,
        req.question,
        req.top_k,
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
async def ingest_note_endpoint(req: IngestNoteRequest) -> dict[str, Any]:
    """Turn raw pasted text into typed HydraDB nodes & edges live via SelfGraph."""
    t0 = time.perf_counter()
    ev_dt = _parse_iso_dt(req.event_time) or datetime.now(UTC)
    doc_kw = _find_doc_query(req.text)

    if req.source_id and req.source_id.strip():
        source_id = req.source_id.strip()
    elif req.source_type == "doc_version" and doc_kw:
        source_id = f"doc_series:{req.product.lower()}:{_slug_id(doc_kw)}"
    else:
        # Include normalized event_time in default source_id so re-ingesting with a corrected timestamp registers a new version
        content_sig = hashlib.sha256(
            f"{req.product}|{req.source_type}|{ev_dt.isoformat()}|{req.text.strip()}".encode()
        ).hexdigest()[:10]
        source_id = f"live:{req.product.lower()}:{content_sig}"

    # Deterministic content-addressed artifact_id prevents duplicate Document versions on identical (source_id, text) repeats
    artifact_hash = hashlib.sha256(
        f"{req.product}|{source_id}|{req.source_type}|{req.text.strip()}".encode()
    ).hexdigest()[:10]
    artifact_id = f"live_{req.source_type}_{artifact_hash}"

    entities, relations, suggested_query = _extract_live_note_facts(req, artifact_id)

    settings = get_settings()
    namespace = product_namespace(req.product)
    schema = build_enterprise_schema()
    store = HydraDBStore(settings.hydradb_uri, auth=settings.hydradb_token)

    async with SelfGraph(
        store=store,
        namespace=namespace,
        schema=schema,
        schema_mode="warn",
        contradiction="supersede",
    ) as graph:
        insert_res = await graph.insert.text(
            req.text,
            source_id=source_id,
            event_time=ev_dt,
            replace_source=req.replace_source,
            facts={"entities": entities, "relations": relations},
        )

    # Persist & mirror the live note into Vector RAG's corpus so restarts keep cross-arm parity
    prior_rec = _register_live_vector_chunks(req, source_id, artifact_id, ev_dt.isoformat())
    deduplicated = prior_rec is not None
    effective_event_time = (
        str(prior_rec.get("event_time", ev_dt.isoformat())) if deduplicated else ev_dt.isoformat()
    )
    notice: str | None = None
    if deduplicated and effective_event_time != ev_dt.isoformat():
        notice = (
            f"Identical text already ingested under source_id '{source_id}' at {effective_event_time}; "
            "SelfGraph retained the existing source version rather than registering a new event_time."
        )

    retired_count = (
        len(insert_res.source_diff.retired)
        if insert_res.source_diff and insert_res.source_diff.retired
        else 0
    )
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
        "namespace": namespace,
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
