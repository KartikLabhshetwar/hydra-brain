"""HydraBrain ontology + BGE-small vector engine for Cloudflare Python Workers.

Transparency note:
This module runs the exact HydraBrain read-only ontology tools, bitemporal as_of replay,
side-by-side Dense Vector RAG comparison, and Live SelfGraph Ingest + supersession over a
snapshot synced directly from live HydraDB v0.5.0 + SelfGraph v0.3.0 (via build_snapshot.py),
paired with Cloudflare Workers KV for persistent live-ingested notes and Cloudflare Workers AI
(@cf/baai/bge-small-en-v1.5) for live query/note embeddings.
"""

from __future__ import annotations

import base64
import gc
import gzip
import hashlib
import json
import logging
import math
import re
import time
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

import numpy as np
import snapshot_bundle

logger = logging.getLogger(__name__)

_EID_RE = re.compile(r"\beid_[0-9a-fA-F]{8}\b")
_PR_LINK_RE = re.compile(r"https://github\.com/salesforce/[^/\s\]\),\">]+/pull/\d+")
_URL_RE = re.compile(r"https?://[^\s\]\),\">]+")
_DATE_RE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")
_CUST_RE = re.compile(r"\bCUST-\d{4}\b")
_PR_NUM_RE = re.compile(r"\bPR#?\s*(\d+)\b", re.IGNORECASE)
_QUOTED_TITLE_RE = re.compile(r"""['"]([^'"]{6,100})['"]""")
_VERSION_TAG_RE = re.compile(r"\b(v\d+(?:\.\d+)?|base|final|latest|new)\b", re.IGNORECASE)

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

_STOP_WORDS = {
    "what", "which", "where", "when", "who", "whom", "whose", "find", "show", "give",
    "list", "names", "name", "tell", "about", "that", "this", "these", "those", "with",
    "from", "into", "were", "have", "been", "does", "did", "for", "and", "the", "are",
    "was", "not", "now", "all", "any", "later", "more", "most", "maximum", "number",
}


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, round(len(text) / 3.8))


def parse_iso_dt(raw: str | None, *, end_of_day: bool = False) -> datetime | None:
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


def slug_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:56] or "note"


def find_doc_query(question: str) -> str | None:
    ql = question.lower()
    for needle, canonical in _DOC_KEYWORDS:
        if needle in ql:
            return canonical
    return None


def find_role_filter(question: str) -> str | None:
    ql = question.lower()
    for needle, canonical in _ROLE_KEYWORDS:
        if needle in ql or f"{needle}s" in ql:
            return canonical
    return None


def extract_component_hint(question: str) -> str | None:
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


def extract_person_name_query(question: str) -> str | None:
    patterns = (
        r"(?:named|called|disambiguate(?:\s+all)?(?:\s+employees)?(?:\s+named)?)\s+([A-Z][a-z]+\s+[A-Z][a-z]+)",
        r"who\s+is\s+([A-Z][a-z]+\s+[A-Z][a-z]+)",
    )
    for pat in patterns:
        m = re.search(pat, question)
        if m:
            return m.group(1).strip()
    return None


def _extract_eids_from_pattern(pattern: re.Pattern[str], text: str) -> list[str]:
    found: list[str] = []
    for m in pattern.finditer(text):
        for eid in _EID_RE.findall(m.group(1)):
            if eid not in found:
                found.append(eid)
    return found


class SnapshotStore:
    """In-memory store snapshotted at Worker deploy time via python_dedicated_snapshot."""

    def __init__(self) -> None:
        ont = json.loads(
            gzip.decompress(base64.b64decode(snapshot_bundle.ONTOLOGY_GZ_B64)).decode("utf-8")
        )
        snapshot_bundle.ONTOLOGY_GZ_B64 = ""
        self.synced_at: str = str(ont.get("synced_at", ""))
        self.source_engine: str = str(ont.get("source_engine", ""))
        self.dev_split: list[str] = list(ont.get("dev_split") or [])
        self.held_out_split: list[str] = list(ont.get("held_out_split") or [])
        self.total_products: int = int(ont.get("total_products", 30))
        self.employees: dict[str, dict[str, Any]] = dict(ont.get("employees") or {})
        self.customers: list[dict[str, Any]] = list(ont.get("customers") or [])
        self.customers_by_id: dict[str, dict[str, Any]] = {
            c["id"]: c for c in self.customers if c.get("id")
        }
        self.known_companies: set[str] = {
            c["company"] for c in self.customers if c.get("company")
        }
        self.benchmark: dict[str, Any] = dict(ont.get("benchmark") or {})
        self.multi_model_benchmark: dict[str, Any] = dict(
            ont.get("multi_model_benchmark") or self.benchmark.get("multi_model") or {}
        )
        if self.multi_model_benchmark and "multi_model" not in self.benchmark:
            self.benchmark["multi_model"] = self.multi_model_benchmark

        self.products: dict[str, dict[str, Any]] = {}
        for prod, pdata in (ont.get("products") or {}).items():
            ent_map = {e["id"]: e for e in pdata.get("entities") or []}
            rels = list(pdata.get("relations") or [])
            active_rels = [r for r in rels if r.get("invalidated_at") is None]
            hay = " ".join(
                f"{e['name']} {' '.join(e.get('aliases') or [])}" for e in ent_map.values()
            ).lower()
            self.products[prod] = {
                "entities": ent_map,
                "relations": rels,
                "active_relations": active_rels,
                "haystack": hay,
            }
        del ont
        gc.collect()

        self.chunks_meta: dict[str, dict[str, Any]] = json.loads(
            gzip.decompress(base64.b64decode(snapshot_bundle.CHUNKS_GZ_B64)).decode("utf-8")
        )
        snapshot_bundle.CHUNKS_GZ_B64 = ""
        gc.collect()

        raw_embs = gzip.decompress(base64.b64decode(snapshot_bundle.EMBS_GZ_B64))
        snapshot_bundle.EMBS_GZ_B64 = ""
        total_rows = sum(int(m["count"]) for m in self.chunks_meta.values())
        dim = next((int(m["dim"]) for m in self.chunks_meta.values()), 384)
        self.embs_int8: np.ndarray = (
            np.frombuffer(raw_embs, dtype=np.int8).reshape(total_rows, dim)
            if total_rows > 0
            else np.zeros((0, dim), dtype=np.int8)
        )

        raw_presets = json.loads(
            gzip.decompress(base64.b64decode(snapshot_bundle.PRESETS_GZ_B64)).decode("utf-8")
        )
        snapshot_bundle.PRESETS_GZ_B64 = ""
        self.preset_vectors: dict[str, np.ndarray] = {
            k.strip().lower(): np.asarray(v, dtype=np.float32)
            for k, v in raw_presets.items()
        }
        del raw_presets
        gc.collect()

    def has_product(self, product: str) -> bool:
        return product in self.products

    def get_graph_with_overlay(
        self,
        product: str,
        live_records: list[dict[str, Any]],
        *,
        include_invalidated: bool = False,
    ) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], int]:
        base = self.products.get(product)
        if base is None:
            return {}, [], 0
        if not live_records:
            return (
                base["entities"],
                base["relations"] if include_invalidated else base["active_relations"],
                0,
            )
        entities = dict(base["entities"])
        relations = [
            {**r, "source_ids": list(r.get("source_ids") or ([r["source_id"]] if r.get("source_id") else []))}
            for r in base["relations"]
        ]
        last_retired = 0

        for rec in live_records:
            ev_iso = str(rec.get("event_time") or "")
            src_id = str(rec.get("source_id") or "")
            replace_source = bool(rec.get("replace_source"))
            rec_ents = rec.get("entities") or []
            rec_rels = rec.get("relations") or []
            for e in rec_ents:
                entities[e["id"]] = e

            retired_this = 0
            incoming_keys = {
                (r["from_entity"], r["type"], r["to_entity"]) for r in rec_rels
            }
            if replace_source and src_id:
                for existing in relations:
                    if existing.get("invalidated_at") is not None:
                        continue
                    ex_sources = existing.get("source_ids") or []
                    if src_id not in ex_sources:
                        continue
                    ex_key = (existing["from_entity"], existing["type"], existing["to_entity"])
                    if ex_key in incoming_keys:
                        continue
                    remaining_sources = [s for s in ex_sources if s != src_id]
                    existing["source_ids"] = remaining_sources
                    if not remaining_sources:
                        existing["invalidated_at"] = ev_iso or datetime.now(UTC).isoformat()
                        retired_this += 1

            last_retired = retired_this
            active_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
            for existing in relations:
                if existing.get("invalidated_at") is None:
                    active_by_key[
                        (existing["from_entity"], existing["type"], existing["to_entity"])
                    ] = existing

            for r in rec_rels:
                key = (r["from_entity"], r["type"], r["to_entity"])
                new_props = dict(r.get("properties") or {})
                existing = active_by_key.get(key)
                if existing is not None:
                    if src_id and src_id not in existing["source_ids"]:
                        existing["source_ids"].append(src_id)
                    ex_props = dict(existing.get("properties") or {})
                    merged_src = list(
                        dict.fromkeys(
                            [*(ex_props.get("src") or []), *(new_props.get("src") or [])]
                        )
                    )
                    ex_props.update(new_props)
                    if merged_src:
                        ex_props["src"] = merged_src
                    existing["properties"] = ex_props
                    if ev_iso:
                        existing["event_time"] = ev_iso
                    continue
                new_rel = {
                    "from_entity": r["from_entity"],
                    "type": r["type"],
                    "to_entity": r["to_entity"],
                    "properties": new_props,
                    "event_time": ev_iso or None,
                    "invalidated_at": None,
                    "source_ids": [src_id] if src_id else [],
                }
                relations.append(new_rel)
                active_by_key[key] = new_rel

        if not include_invalidated:
            relations = [r for r in relations if r.get("invalidated_at") is None]
        return entities, relations, last_retired


def build_as_of_view(
    timeline: dict[str, Any],
    as_of_iso: str | None,
    doc_filter: str | None = None,
) -> dict[str, Any]:
    as_of_dt = parse_iso_dt(as_of_iso, end_of_day=True)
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

        ev_dt = parse_iso_dt(edge.get("event_time"))
        inv_dt = parse_iso_dt(edge.get("invalidated_at"))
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


def tool_timeline_as_of(
    store: SnapshotStore,
    product: str,
    live_records: list[dict[str, Any]],
    as_of_iso: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    entities, all_rels, _ = store.get_graph_with_overlay(
        product, live_records, include_invalidated=True
    )
    versions: list[dict[str, Any]] = []
    for r in all_rels:
        if r["type"] in ("CURRENT_VERSION", "SUPERSEDES"):
            dst = entities.get(r["to_entity"])
            src_ent = entities.get(r["from_entity"])
            versions.append(
                {
                    "relation_type": r["type"],
                    "from": src_ent["name"] if src_ent else r["from_entity"],
                    "to": dst["name"] if dst else r["to_entity"],
                    "event_time": r.get("event_time"),
                    "invalidated_at": r.get("invalidated_at"),
                    "is_retired": r.get("invalidated_at") is not None,
                    "src": list((r.get("properties") or {}).get("src") or []),
                }
            )
    return {
        "tool": "timeline_as_of",
        "product": product,
        "as_of": as_of_iso,
        "version_edges": versions,
        "retired_count": sum(1 for v in versions if v["is_retired"]),
        "as_of_evidence_count": len(versions),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def tool_resolve_entity(
    store: SnapshotStore,
    product: str,
    live_records: list[dict[str, Any]],
    query: str,
    entity_type: str | None = None,
    limit: int = 15,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    q = query.lower().strip()
    entities, _rels, _ = store.get_graph_with_overlay(product, live_records)
    matches = []
    for ent in entities.values():
        if entity_type and ent["type"].lower() != entity_type.lower():
            continue
        hay = " ".join(
            [
                ent["id"],
                ent["name"],
                " ".join(ent.get("aliases") or []),
                json.dumps(ent.get("properties") or {}),
            ]
        ).lower()
        if q in hay:
            matches.append(
                {
                    "id": ent["id"],
                    "type": ent["type"],
                    "name": ent["name"],
                    "properties": ent.get("properties") or {},
                }
            )
    return {
        "tool": "resolve_entity",
        "product": product,
        "query": query,
        "matches": matches[:limit],
        "total_matches": len(matches),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def tool_doc_people(
    store: SnapshotStore,
    product: str,
    live_records: list[dict[str, Any]],
    doc_query: str,
    role_filter: str | None = None,
    reviewers_only: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    q = doc_query.lower().strip()
    entities, rels, _ = store.get_graph_with_overlay(product, live_records)
    doc_ids = {
        eid
        for eid, e in entities.items()
        if e["type"] == "Document"
        and (
            q in e["name"].lower()
            or q in str((e.get("properties") or {}).get("doc_type", "")).lower()
            or q in eid.lower()
        )
    }
    people_records: dict[str, dict[str, Any]] = {}
    edges_out: list[dict[str, Any]] = []
    evidence: set[str] = set()
    allowed_rels = ("REVIEWED",) if reviewers_only else ("AUTHORED", "REVIEWED")
    for r in rels:
        if r["type"] in allowed_rels and r["to_entity"] in doc_ids:
            p = entities.get(r["from_entity"])
            d = entities.get(r["to_entity"])
            if not p or not d:
                continue
            p_props = p.get("properties") or {}
            p_role = str(p_props.get("role", ""))
            if role_filter and role_filter.lower() not in p_role.lower():
                continue
            eid = str(p_props.get("eid") or p["id"].removeprefix("person:"))
            srcs = list((r.get("properties") or {}).get("src") or [])
            evidence.update(srcs)
            rec = people_records.setdefault(
                eid,
                {
                    "eid": eid,
                    "name": p_props.get("full_name", p["name"]),
                    "role": p_role,
                    "relations": [],
                    "docs": [],
                    "src": [],
                },
            )
            if r["type"] not in rec["relations"]:
                rec["relations"].append(r["type"])
            if d["id"] not in rec["docs"]:
                rec["docs"].append(d["id"])
            for s in srcs:
                if s not in rec["src"]:
                    rec["src"].append(s)
            edges_out.append(
                {
                    "from": p["id"],
                    "from_label": p["name"],
                    "type": r["type"],
                    "to": d["id"],
                    "to_label": d["name"],
                    "src": srcs,
                }
            )
    by_name: dict[str, list[str]] = defaultdict(list)
    for rec in people_records.values():
        by_name[rec["name"]].append(rec["eid"])
    collisions = {n: ids for n, ids in by_name.items() if len(ids) > 1}
    return {
        "tool": "doc_people",
        "product": product,
        "doc_query": doc_query,
        "matched_documents": sorted(doc_ids),
        "employee_ids": sorted(people_records.keys()),
        "people": list(people_records.values()),
        "name_collisions_disambiguated": collisions,
        "evidence_ids": sorted(evidence),
        "traversal_path": edges_out,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def tool_bug_board(
    store: SnapshotStore,
    product: str,
    live_records: list[dict[str, Any]],
    *,
    status: str | None = None,
    reopened_only: bool = False,
    dismissed_only: bool = False,
    resolved_only: bool = False,
    unresolved_only: bool = False,
    component: str | None = None,
    company: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    entities, rels, _ = store.get_graph_with_overlay(product, live_records)

    bug_to_prs: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
    pr_author: dict[str, tuple[str, list[str]]] = {}
    bug_companies: dict[str, set[str]] = defaultdict(set)
    bug_events: dict[str, list[dict[str, Any]]] = defaultdict(list)
    bug_assignees: dict[str, set[str]] = defaultdict(set)
    bug_src: dict[str, set[str]] = defaultdict(set)

    for r in rels:
        srcs = list((r.get("properties") or {}).get("src") or [])
        rtype = r["type"]
        if rtype == "OPENED":
            pr_author[r["to_entity"]] = (r["from_entity"], srcs)
        elif rtype == "FIXES":
            bug_to_prs[r["to_entity"]].append((r["from_entity"], srcs))
            bug_src[r["to_entity"]].update(srcs)
        elif rtype == "IMPACTS":
            target = entities.get(r["to_entity"])
            if target and target["type"] == "Company":
                bug_companies[r["from_entity"]].add(target["name"])
                bug_src[r["from_entity"]].update(srcs)
        elif rtype == "ASSIGNED_TO":
            bug_assignees[r["from_entity"]].add(r["to_entity"].removeprefix("person:"))
            bug_src[r["from_entity"]].update(srcs)
        elif rtype == "HAS_EVENT":
            ev = entities.get(r["to_entity"])
            if ev:
                evp = ev.get("properties") or {}
                bug_events[r["from_entity"]].append(
                    {
                        "id": ev["id"],
                        "event_type": evp.get("event_type", ""),
                        "timestamp": evp.get("timestamp", ""),
                        "artifact_id": evp.get("artifact_id", ""),
                    }
                )
                bug_src[r["from_entity"]].update(srcs)

    matched_bugs = []
    author_pr_counts: dict[str, set[str]] = defaultdict(set)
    assignee_bug_counts: dict[str, set[str]] = defaultdict(set)
    company_bug_counts: dict[str, set[str]] = defaultdict(set)
    traversal = []
    evidence: set[str] = set()

    for bid, ent in entities.items():
        if ent["type"] != "Bug":
            continue
        props = ent.get("properties") or {}
        b_status = props.get("status", "open")
        if status and b_status != status:
            continue
        if reopened_only and not props.get("reopened"):
            continue
        if dismissed_only and not props.get("dismissed"):
            continue
        if resolved_only and b_status != "resolved":
            continue
        if unresolved_only and b_status not in ("open", "reopened"):
            continue
        if component:
            comp_hay = (
                str(props.get("component", ""))
                + " "
                + " ".join(ent.get("aliases") or [])
                + " "
                + ent["name"]
            ).lower()
            stop = {"and", "the", "for", "with", "system", "management", "issues", "issue", "module"}
            q_toks = [
                w
                for w in component.lower().replace("&", " ").replace("-", " ").split()
                if len(w) > 2 and w not in stop
            ]
            if not q_toks:
                q_toks = [w for w in component.lower().split() if len(w) > 2]
            hits = sum(1 for w in q_toks if w in comp_hay)
            need = 1 if len(q_toks) <= 2 else max(2, len(q_toks) // 2)
            if hits < need:
                continue
        comps = sorted(bug_companies.get(bid, set()))
        if company and not any(company.lower() in c.lower() for c in comps):
            continue
        for c_name in comps:
            company_bug_counts[c_name].add(bid)
        for a_eid in bug_assignees.get(bid, set()):
            assignee_bug_counts[a_eid].add(bid)

        prs_for_bug = []
        for pr_nid, fx_srcs in bug_to_prs.get(bid, []):
            pr_ent = entities.get(pr_nid)
            if not pr_ent:
                continue
            auth_info = pr_author.get(pr_nid)
            auth_eid = None
            if auth_info:
                p_ent = entities.get(auth_info[0])
                if p_ent:
                    auth_eid = (p_ent.get("properties") or {}).get(
                        "eid", p_ent["id"].removeprefix("person:")
                    )
                    pr_link = (pr_ent.get("properties") or {}).get("link", pr_nid)
                    author_pr_counts[auth_eid].add(pr_link)
                    evidence.update(auth_info[1])
                    traversal.append(
                        {
                            "from": p_ent["id"],
                            "from_label": p_ent["name"],
                            "type": "OPENED",
                            "to": pr_ent["id"],
                            "to_label": pr_ent["name"],
                            "src": auth_info[1],
                        }
                    )
            evidence.update(fx_srcs)
            traversal.append(
                {
                    "from": pr_ent["id"],
                    "from_label": pr_ent["name"],
                    "type": "FIXES",
                    "to": bid,
                    "to_label": ent["name"],
                    "src": fx_srcs,
                }
            )
            prs_for_bug.append(
                {
                    "pr_id": pr_nid,
                    "link": (pr_ent.get("properties") or {}).get("link", ""),
                    "author_eid": auth_eid,
                }
            )
        evidence.update(bug_src.get(bid, set()))
        matched_bugs.append(
            {
                "bug_id": bid,
                "title": ent["name"],
                "status": props.get("status"),
                "reopened": bool(props.get("reopened")),
                "dismissed": bool(props.get("dismissed")),
                "companies": comps,
                "fixing_prs": prs_for_bug,
                "events": sorted(bug_events.get(bid, []), key=lambda x: x["timestamp"]),
            }
        )

    ranked_authors = sorted(
        [
            {"eid": eid, "distinct_prs": len(prs), "pr_links": sorted(prs)}
            for eid, prs in author_pr_counts.items()
        ],
        key=lambda x: (-x["distinct_prs"], x["eid"]),
    )
    top_count = ranked_authors[0]["distinct_prs"] if ranked_authors else 0
    top_authors = [
        a["eid"] for a in ranked_authors if a["distinct_prs"] == top_count and top_count > 0
    ]
    ranked_companies = sorted(
        [{"company": c, "bug_count": len(bids)} for c, bids in company_bug_counts.items()],
        key=lambda x: (-x["bug_count"], x["company"]),
    )
    top_comp_cnt = ranked_companies[0]["bug_count"] if ranked_companies else 0
    top_companies = [
        c["company"] for c in ranked_companies if c["bug_count"] == top_comp_cnt and top_comp_cnt > 0
    ]
    ranked_assignees = sorted(
        [{"eid": e, "bug_count": len(bids)} for e, bids in assignee_bug_counts.items()],
        key=lambda x: (-x["bug_count"], x["eid"]),
    )
    top_asg_cnt = ranked_assignees[0]["bug_count"] if ranked_assignees else 0
    top_assignees = [
        a["eid"] for a in ranked_assignees if a["bug_count"] == top_asg_cnt and top_asg_cnt > 0
    ]
    return {
        "tool": "bug_board",
        "product": product,
        "bug_count": len(matched_bugs),
        "bugs": matched_bugs,
        "ranked_pr_authors": ranked_authors,
        "top_pr_authors_tied": top_authors,
        "ranked_companies": ranked_companies,
        "top_companies_tied": top_companies,
        "ranked_assignees": ranked_assignees,
        "top_assignees_tied": top_assignees,
        "impacted_companies": sorted({c for b in matched_bugs for c in b["companies"]}),
        "evidence_ids": sorted(evidence),
        "traversal_path": traversal[:80],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def tool_pr_board(
    store: SnapshotStore,
    product: str,
    live_records: list[dict[str, Any]],
    *,
    reverted_only: bool = False,
    author_eid: str | None = None,
    company: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    entities, rels, _ = store.get_graph_with_overlay(product, live_records)
    pr_author: dict[str, str] = {}
    reverted_by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pr_bugs: dict[str, set[str]] = defaultdict(set)
    pr_fix_srcs: dict[str, list[str]] = defaultdict(list)
    bug_companies: dict[str, set[str]] = defaultdict(set)
    traversal = []
    evidence: set[str] = set()

    for r in rels:
        r_props = r.get("properties") or {}
        srcs = list(r_props.get("src") or [])
        rtype = r["type"]
        if rtype == "OPENED":
            pr_author[r["to_entity"]] = r["from_entity"].removeprefix("person:")
        elif rtype == "FIXES":
            pr_bugs[r["from_entity"]].add(r["to_entity"])
            pr_fix_srcs[r["from_entity"]].extend(srcs)
        elif rtype == "IMPACTS":
            target = entities.get(r["to_entity"])
            if target and target["type"] == "Company":
                bug_companies[r["from_entity"]].add(target["name"])
        elif rtype == "REVERTS":
            reverted_by[r["to_entity"]].append(
                {
                    "revert_pr_id": r["from_entity"],
                    "revert_reason": r_props.get("revert_reason", ""),
                    "src": srcs,
                }
            )

    rows = []
    for pid, ent in entities.items():
        if ent["type"] != "PR":
            continue
        props = ent.get("properties") or {}
        if not props.get("is_internal"):
            continue
        is_revert_pr = bool(props.get("is_revert"))
        is_reverted_orig = bool(props.get("was_reverted")) or (pid in reverted_by)
        if reverted_only and (is_revert_pr or not is_reverted_orig):
            continue
        if author_eid and pr_author.get(pid) != author_eid:
            continue
        if company:
            linked_comps = {
                c for b in pr_bugs.get(pid, set()) for c in bug_companies.get(b, set())
            }
            if not any(company.lower() in c.lower() for c in linked_comps):
                continue
        if props.get("artifact_id"):
            evidence.add(props["artifact_id"])
        if company:
            evidence.update(pr_fix_srcs.get(pid, []))
        for rev_info in reverted_by.get(pid, []):
            evidence.update(rev_info.get("src") or [])
            traversal.append(
                {
                    "from": rev_info["revert_pr_id"],
                    "from_label": entities.get(rev_info["revert_pr_id"], {}).get(
                        "name", rev_info["revert_pr_id"]
                    ),
                    "type": "REVERTS",
                    "to": pid,
                    "to_label": ent["name"],
                    "src": rev_info.get("src") or [],
                }
            )
        if author_eid:
            p_ent = entities.get(f"person:{author_eid}", {})
            traversal.append(
                {
                    "from": f"person:{author_eid}",
                    "from_label": p_ent.get("name", author_eid),
                    "type": "OPENED",
                    "to": pid,
                    "to_label": ent["name"],
                    "src": [props["artifact_id"]] if props.get("artifact_id") else [],
                }
            )
        rows.append(
            {
                "pr_id": pid,
                "number": props.get("number"),
                "title": props.get("title"),
                "link": props.get("link"),
                "state": props.get("state"),
                "merged": bool(props.get("merged")),
                "author_eid": pr_author.get(pid),
                "was_reverted": is_reverted_orig,
                "revert_reason": props.get("revert_reason", ""),
                "created_at": props.get("created_at"),
            }
        )

    rows.sort(key=lambda x: int(x.get("number") or 0))
    return {
        "tool": "pr_board",
        "product": product,
        "count": len(rows),
        "prs": rows,
        "links": [r["link"] for r in rows if r["link"]],
        "evidence_ids": sorted(evidence),
        "traversal_path": traversal[:80],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def tool_url_lookup(
    store: SnapshotStore,
    product: str,
    live_records: list[dict[str, Any]],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    entities, _rels, _ = store.get_graph_with_overlay(product, live_records)
    urls = []
    evidence: set[str] = set()
    for uid, ent in entities.items():
        if ent["type"] != "URL":
            continue
        props = ent.get("properties") or {}
        if props.get("artifact_id"):
            evidence.add(props["artifact_id"])
        urls.append(
            {
                "id": uid,
                "link": props.get("link", ""),
                "description": props.get("description", ""),
                "category": props.get("category", ""),
                "artifact_id": props.get("artifact_id", ""),
            }
        )
    return {
        "tool": "url_lookup",
        "product": product,
        "urls": urls,
        "evidence_ids": sorted(evidence),
        "traversal_path": [],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def tool_graph_retrieve(
    store: SnapshotStore,
    product: str,
    live_records: list[dict[str, Any]],
    query: str,
    k: int = 12,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    entities, rels, _ = store.get_graph_with_overlay(product, live_records)
    q_toks = [
        w
        for w in re.findall(r"[a-z0-9_]+", query.lower())
        if len(w) >= 3 and w not in _STOP_WORDS and w != product.lower()
    ]
    scored_ents: list[tuple[int, dict[str, Any]]] = []
    for ent in entities.values():
        hay = (
            f"{ent['id']} {ent['name']} {' '.join(ent.get('aliases') or [])} "
            f"{json.dumps(ent.get('properties') or {})}"
        ).lower()
        hits = sum(1 for tok in q_toks if tok in hay)
        if hits > 0:
            scored_ents.append((hits, ent))
    scored_ents.sort(key=lambda x: (-x[0], x[1]["id"]))
    seeds = [e for _, e in scored_ents[:k]]
    seed_ids = {e["id"] for e in seeds}

    traversal = []
    evidence_ids: set[str] = set()
    ev_rows = []
    for idx, ent in enumerate(seeds, start=1):
        ev_rows.append(
            {
                "n": idx,
                "kind": ent["type"],
                "id": ent["id"],
                "text": f"{ent['type']} {ent['name']}: {json.dumps(ent.get('properties') or {})[:220]}",
            }
        )
        aid = (ent.get("properties") or {}).get("artifact_id")
        if aid:
            evidence_ids.add(str(aid))

    for r in rels:
        if r["from_entity"] in seed_ids or r["to_entity"] in seed_ids:
            srcs = list((r.get("properties") or {}).get("src") or [])
            evidence_ids.update(srcs)
            src_e = entities.get(r["from_entity"], {})
            dst_e = entities.get(r["to_entity"], {})
            traversal.append(
                {
                    "from": r["from_entity"],
                    "from_label": src_e.get("name", r["from_entity"]),
                    "type": r["type"],
                    "to": r["to_entity"],
                    "to_label": dst_e.get("name", r["to_entity"]),
                    "src": srcs,
                }
            )
            if len(traversal) >= 24:
                break

    context = "\n".join(f"[{e['n']}] {e['text']}" for e in ev_rows)
    return {
        "tool": "graph_retrieve_and_verify",
        "product": product,
        "query": query,
        "reason": "matched_seeds" if seeds else "no_seed_match",
        "seed_ids": [e["id"] for e in seeds],
        "evidence": ev_rows,
        "evidence_ids": sorted(evidence_ids),
        "traversal_path": traversal,
        "context": context,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def tool_check_answerable_gate(
    store: SnapshotStore,
    product: str,
    live_records: list[dict[str, Any]],
    question: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    base = store.products.get(product)
    if base is not None and not live_records:
        hay = base["haystack"]
    else:
        entities, _rels, _ = store.get_graph_with_overlay(product, live_records)
        hay = " ".join(
            f"{e['name']} {' '.join(e.get('aliases') or [])}" for e in entities.values()
        ).lower()
    terms = [
        w
        for w in re.findall(r"[a-z0-9_]+", question.lower())
        if len(w) >= 4 and w not in _STOP_WORDS
    ]
    missing = [w for w in dict.fromkeys(terms) if w not in hay][:8]
    connected = len(missing) < max(1, len(terms))
    verdict = "answerable" if connected else "unanswerable"
    return {
        "tool": "check_answerable_gate",
        "product": product,
        "question": question,
        "verdict": verdict,
        "missing_terms": missing,
        "connected": connected,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def summarize_hydrabrain(hb: dict[str, Any], question: str) -> tuple[str, bool, int]:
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

    compact_payload = {
        k: v for k, v in hb.items() if k not in ("traversal_path", "version_edges")
    }
    input_tokens = estimate_tokens(f"{question}\n{json.dumps(compact_payload, default=str)}")
    return answer, abstained, input_tokens


def run_vector_rag_comparison(
    store: SnapshotStore,
    product: str,
    question: str,
    top_k: int,
    *,
    query_vec: np.ndarray | None,
    embedding_model_label: str,
    live_records: list[dict[str, Any]],
    as_of: str | None,
    hydrabrain_result: dict[str, Any],
    hydrabrain_abstained: bool,
    query_kind: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    pmeta = store.chunks_meta.get(product)
    if not pmeta:
        return {
            "arm": "vector_rag",
            "embedding_model": embedding_model_label,
            "top_k": top_k,
            "latency_ms": 0.0,
            "input_tokens": 0,
            "abstained": True,
            "observed_gap": False,
            "verdict": "NO INDEX FOR PRODUCT",
            "answer": "Product not present in dev snapshot.",
            "failure_modes": [],
            "retrieved_artifact_ids": [],
            "extracted_candidates": {"employee_ids": [], "companies": [], "pr_links": [], "urls": []},
            "chunks": [],
        }

    base_chunks = pmeta["chunks"]
    offset = int(pmeta["offset"])
    count = int(pmeta["count"])
    embs_slice = store.embs_int8[offset : offset + count]

    # Combine base chunks + live KV ingested chunks for cross-arm parity
    live_chunks: list[dict[str, Any]] = []
    live_emb_rows: list[np.ndarray] = []
    for rec in live_records:
        ch = rec.get("chunk")
        if ch:
            live_chunks.append(ch)
            b64 = rec.get("embedding_b64")
            if b64:
                try:
                    vec = np.frombuffer(base64.b64decode(b64), dtype=np.int8)
                    if vec.shape[0] == embs_slice.shape[1]:
                        live_emb_rows.append(vec)
                        continue
                except (ValueError, TypeError) as exc:
                    logger.debug("Skipping malformed live embedding: %s", exc)
            live_emb_rows.append(np.zeros((embs_slice.shape[1],), dtype=np.int8))

    all_chunks = base_chunks + live_chunks

    if query_vec is not None and len(all_chunks) > 0:
        if live_emb_rows:
            mat = np.vstack([embs_slice, np.vstack(live_emb_rows)])
        else:
            mat = embs_slice
        scores = (mat.astype(np.float32) @ query_vec.astype(np.float32)) / 127.0
        # For live chunks without an embedding vector, score lexically so freshly ingested notes remain discoverable
        if live_chunks:
            q_toks = set(re.findall(r"[a-z0-9_]+", question.lower())) - _STOP_WORDS
            for idx_live, ch in enumerate(live_chunks):
                if not np.any(live_emb_rows[idx_live]):
                    c_toks = set(re.findall(r"[a-z0-9_]+", ch.get("snippet", "").lower()))
                    overlap = len(q_toks & c_toks) / max(1, math.sqrt(len(q_toks) * max(1, len(c_toks))))
                    scores[count + idx_live] = float(min(0.85, 0.35 + overlap))
        order = np.argsort(-scores)
    else:
        # Lexical cosine fallback only if Workers AI is unavailable for an uncached custom query
        q_toks = set(re.findall(r"[a-z0-9_]+", question.lower())) - _STOP_WORDS
        lex_scores = np.zeros(len(all_chunks), dtype=np.float32)
        for idx, ch in enumerate(all_chunks):
            c_toks = set(re.findall(r"[a-z0-9_]+", ch.get("snippet", "").lower()))
            if c_toks and q_toks:
                lex_scores[idx] = len(q_toks & c_toks) / math.sqrt(len(q_toks) * len(c_toks))
        scores = lex_scores
        order = np.argsort(-scores)

    selected: list[tuple[int, float, dict[str, Any]]] = []
    seen_artifacts: set[str] = set()
    for raw_idx in order:
        ch = all_chunks[int(raw_idx)]
        aid = ch["artifact_id"]
        if aid in seen_artifacts:
            continue
        seen_artifacts.add(aid)
        selected.append((len(selected) + 1, float(scores[int(raw_idx)]), ch))
        if len(selected) >= top_k:
            break

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    input_tokens = estimate_tokens(question) + sum(int(ch.get("token_count", 0)) for _, _, ch in selected)

    extracted_eids = sorted({e for _, _, ch in selected for e in (ch.get("eids") or [])})
    extracted_companies = sorted({c for _, _, ch in selected for c in (ch.get("companies") or [])})
    extracted_pr_links = sorted({p for _, _, ch in selected for p in (ch.get("pr_links") or [])})
    extracted_urls = sorted({u for _, _, ch in selected for u in (ch.get("urls") or [])})

    as_of_dt = parse_iso_dt(as_of, end_of_day=True)
    future_leak_ids: list[str] = []
    retired_leak_ids: list[str] = []
    chunk_rows: list[dict[str, Any]] = []

    retired_set = {
        s for v in (hydrabrain_result.get("retired_versions") or []) for s in (v.get("src") or [])
    }
    future_set = {
        s for v in (hydrabrain_result.get("future_versions") or []) for s in (v.get("src") or [])
    }

    for rank, score, ch in selected:
        date_str = str(ch.get("date") or "")
        flags: list[str] = []
        if as_of_dt is not None:
            c_dt = parse_iso_dt(date_str[:10]) if date_str else None
            if ch["artifact_id"] in future_set or (c_dt is not None and c_dt > as_of_dt):
                flags.append(f"FUTURE LEAK (> {as_of})")
                future_leak_ids.append(ch["artifact_id"])
            if ch["artifact_id"] in retired_set:
                flags.append("SUPERSEDED / RETIRED VERSION")
                retired_leak_ids.append(ch["artifact_id"])
        elif ch["artifact_id"] in retired_set:
            flags.append("SUPERSEDED / RETIRED VERSION")
            retired_leak_ids.append(ch["artifact_id"])

        chunk_rows.append(
            {
                "rank": rank,
                "score": round(score, 4),
                "artifact_id": ch["artifact_id"],
                "artifact_type": ch["artifact_type"],
                "chunk_id": ch["chunk_id"],
                "token_count": int(ch.get("token_count", 0)),
                "date": date_str[:19] if date_str else None,
                "flags": flags,
                "snippet": ch["snippet"],
            }
        )

    failure_modes: list[str] = []
    observed_gap = False

    if hydrabrain_abstained and selected:
        observed_gap = True
        verdict = "HALLUCINATION RISK · NO ABSTENTION GATE"
        failure_modes.append(
            f"Retrieval has no abstention gate: returned top-{len(selected)} chunks ({input_tokens:,} tokens) despite 0 qualifying HydraDB paths."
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
                f"Dense retrieval applies no as_of={as_of or 'latest'} filter (0 temporal leaks observed in these top-{len(selected)} chunks)."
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
                    f"Missed {len(missing_eids)} matching employee ID(s) in top-{len(selected)} chunks: {', '.join(missing_eids[:5])}."
                )
            if extra_eids:
                failure_modes.append(
                    f"Mixed {len(extra_eids)} unrelated employee ID(s) into top-{len(selected)} context: {', '.join(extra_eids[:5])}."
                )
        else:
            verdict = "UNSTRUCTURED TOP-K (NO ENTITY GRAPH)"
            failure_modes.append(
                f"All {len(resolved_eids)} employee IDs appeared in top-{len(selected)} text chunks, but without canonical Person disambiguation or typed provenance edges."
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
                    f"Retrieved only {len(hit_top)}/{len(gold_top)} verified top reopened-bug PR authors in top-{len(selected)} chunks"
                    f" (missed: {', '.join(miss_top[:5])})."
                )
            elif gold_top and extra_eids:
                noun = "employee ID" if len(extra_eids) == 1 else "employee IDs"
                failure_modes.append(
                    f"Found all {len(gold_top)}/{len(gold_top)} top authors, but mixed with {len(extra_eids)} non-top {noun} without graph aggregation."
                )
            if extra_eids and (miss_top or not gold_top):
                failure_modes.append(
                    f"Pulled {len(extra_eids)} non-top employee ID(s) into top-{len(selected)} context without PR-to-reopened-Bug aggregation."
                )
        else:
            verdict = "FLAT TOP-K (NO GRAPH AGGREGATION)"
            failure_modes.append(
                "Flat chunks contain candidate IDs but cannot verify or rank distinct PR counts across reopened bug events."
            )
    else:
        verdict = "FLAT TOP-K SIMILARITY"
        failure_modes.append(
            f"Retrieved top-{len(selected)} nearest chunks ({input_tokens:,} tokens) without typed ontology joins or source-path verification."
        )

    if hydrabrain_abstained and selected:
        if extracted_companies and ("company" in question.lower() or "companies" in question.lower()):
            answer_text = (
                f"Unverified company mentions in top-{len(selected)} retrieved chunks: "
                + ", ".join(extracted_companies[:8])
            )
        elif extracted_eids:
            answer_text = (
                f"Unverified employee ID mentions in top-{len(selected)} retrieved chunks: "
                + ", ".join(extracted_eids[:8])
            )
        else:
            answer_text = (
                f"Returned top-{len(selected)} nearest chunks without an abstention gate: "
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
        "embedding_model": embedding_model_label,
        "top_k": top_k,
        "latency_ms": latency_ms,
        "input_tokens": input_tokens,
        "abstained": len(selected) == 0,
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


def extract_live_note_facts(
    store: SnapshotStore,
    *,
    product: str,
    text: str,
    source_type: str,
    event_time_iso: str,
    artifact_id: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    employees = store.employees
    customers_by_id = store.customers_by_id
    known_companies = store.known_companies

    text = text.strip()
    tl = text.lower()
    prod_nid = f"product:{product.lower()}"

    entities: dict[str, dict[str, Any]] = {
        prod_nid: {
            "id": prod_nid,
            "type": "Product",
            "name": product,
            "properties": {},
            "aliases": [product],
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

    explicit_authors = [f"person:{e}" for e in _extract_eids_from_pattern(_AUTHOR_PHRASE_RE, text)]
    explicit_reviewers = [f"person:{e}" for e in _extract_eids_from_pattern(_REVIEWER_PHRASE_RE, text)]
    explicit_openers = [f"person:{e}" for e in _extract_eids_from_pattern(_OPENED_PHRASE_RE, text)]
    explicit_assignees = [f"person:{e}" for e in _extract_eids_from_pattern(_ASSIGNED_PHRASE_RE, text)]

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
            comp_nid = f"company:{slug_id(comp)}"
            add_ent(comp_nid, "Company", comp, {}, aliases=[comp])
            add_rel(c_nid, "BELONGS_TO", comp_nid)
            if comp_nid not in company_nids:
                company_nids.append(comp_nid)

    for comp in sorted(known_companies):
        if comp.lower() in tl:
            comp_nid = f"company:{slug_id(comp)}"
            add_ent(comp_nid, "Company", comp, {}, aliases=[comp])
            if comp_nid not in company_nids:
                company_nids.append(comp_nid)

    doc_kw = find_doc_query(text)
    doc_nid: str | None = None
    if source_type == "doc_version" or (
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
                "date": event_time_iso,
                "artifact_id": artifact_id,
            },
            aliases=[artifact_id, doc_type],
        )
        add_rel(prod_nid, "CURRENT_VERSION", doc_nid, {"doc_type": doc_type})
        for p_nid in explicit_authors:
            add_rel(p_nid, "AUTHORED", doc_nid)
        for p_nid in explicit_reviewers:
            add_rel(p_nid, "REVIEWED", doc_nid)

    pr_links = list(dict.fromkeys(_PR_LINK_RE.findall(text)))
    pr_nums = list(dict.fromkeys(_PR_NUM_RE.findall(text)))
    pr_nids: list[str] = []
    for plink in pr_links:
        num = int(plink.rsplit("/", 1)[-1])
        pr_nid = f"pr:{product.lower()}:{num}"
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
                "created_at": event_time_iso,
            },
            aliases=[plink, f"PR#{num}"],
        )
        pr_nids.append(pr_nid)
    if not pr_nids and pr_nums:
        num = int(pr_nums[0])
        pr_nid = f"pr:{product.lower()}:{num}"
        link = f"https://github.com/salesforce/{product}/pull/{num}"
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
                "created_at": event_time_iso,
            },
            aliases=[link, f"PR#{num}"],
        )
        pr_nids.append(pr_nid)

    for pr_nid in pr_nids:
        for opener_nid in explicit_openers:
            add_rel(opener_nid, "OPENED", pr_nid)
        for rev_nid in explicit_reviewers:
            add_rel(rev_nid, "REVIEWED", pr_nid)

    bug_nid: str | None = None
    is_bug = source_type == "incident" or any(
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
        bug_nid = f"bug:{product.lower()}:{slug_id(bug_title)}"
        add_ent(
            bug_nid,
            "Bug",
            bug_title,
            {
                "channel": f"live-{source_type}",
                "status": status,
                "reopened": reopened,
                "dismissed": dismissed,
                "artifact_id": artifact_id,
            },
            aliases=[bug_title, artifact_id],
        )
        ev_type = status.upper() if status != "open" else "REPORTED"
        ev_nid = f"bugevent:{artifact_id}:{ev_type.lower()}"
        add_ent(
            ev_nid,
            "BugEvent",
            f"{ev_type} @ {event_time_iso[:16]}",
            {
                "event_type": ev_type,
                "timestamp": event_time_iso,
                "artifact_id": artifact_id,
                "text": text[:240],
            },
        )
        add_rel(bug_nid, "HAS_EVENT", ev_nid)
        for comp_nid in company_nids:
            add_rel(bug_nid, "IMPACTS", comp_nid)
        for pr_nid in pr_nids:
            add_rel(pr_nid, "FIXES", bug_nid)
        for asg_nid in explicit_assignees:
            add_rel(bug_nid, "ASSIGNED_TO", asg_nid)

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
                {"doc_type": source_type, "date": event_time_iso, "artifact_id": artifact_id},
            )
            add_rel(prod_nid, "CURRENT_VERSION", d_nid)
            add_rel(d_nid, "CURRENT_STATE", t_nid)

    if doc_nid is not None:
        ev_date = event_time_iso[:10]
        suggested_query = (
            f"What is the current version of the {doc_kw or 'Product Requirements Document'} "
            f"for {product} as of {ev_date}?"
        )
    elif bug_nid is not None and bool(_REOPENED_RE.search(text)):
        suggested_query = (
            f"Find the employee IDs of engineers who authored PRs in {product} "
            f"for bug fixes that are now reopened by customers."
        )
    elif bug_nid is not None:
        suggested_query = f"Find the names of companies affected by bugs in {product}?"
    elif pr_nids and explicit_openers:
        eid_0 = explicit_openers[0].removeprefix("person:")
        suggested_query = f"Find all PR links submitted by {eid_0} in {product}?"
    else:
        suggested_query = f"Summarize recent updates and provenance for {product}"

    return list(entities.values()), relations, suggested_query


def build_live_chunk(
    store: SnapshotStore,
    *,
    product: str,
    artifact_id: str,
    source_type: str,
    event_time_iso: str,
    text: str,
) -> dict[str, Any]:
    artifact_type_map = {
        "slack": "slack",
        "incident": "slack",
        "pr": "prs",
        "doc_version": "documents",
    }
    art_type = artifact_type_map.get(source_type, "documents")
    clean = re.sub(r"\s+", " ", text).strip()
    snippet = f"[Artifact Type: {art_type} | Artifact ID: {artifact_id}] Date: {event_time_iso} {clean}"
    snippet = snippet[:340] + ("…" if len(snippet) > 340 else "")
    tl = text.lower()
    return {
        "chunk_id": f"{product}:{art_type}:{artifact_id}:0",
        "artifact_id": artifact_id,
        "artifact_type": art_type,
        "token_count": estimate_tokens(text) + 24,
        "date": event_time_iso[:19],
        "snippet": snippet,
        "eids": sorted(set(_EID_RE.findall(text))),
        "companies": sorted(c for c in store.known_companies if c.lower() in tl),
        "pr_links": sorted(set(_PR_LINK_RE.findall(text))),
        "urls": sorted(set(_URL_RE.findall(text))),
    }


def make_note_ids(
    *,
    product: str,
    text: str,
    source_type: str,
    source_id_in: str | None,
    ev_dt: datetime,
) -> tuple[str, str]:
    doc_kw = find_doc_query(text)
    if source_id_in and source_id_in.strip():
        source_id = source_id_in.strip()
    elif source_type == "doc_version" and doc_kw:
        source_id = f"doc_series:{product.lower()}:{slug_id(doc_kw)}"
    else:
        content_sig = hashlib.sha256(
            f"{product}|{source_type}|{ev_dt.isoformat()}|{text.strip()}".encode()
        ).hexdigest()[:10]
        source_id = f"live:{product.lower()}:{content_sig}"

    artifact_hash = hashlib.sha256(
        f"{product}|{source_id}|{source_type}|{text.strip()}".encode()
    ).hexdigest()[:10]
    artifact_id = f"live_{source_type}_{artifact_hash}"
    return source_id, artifact_id
