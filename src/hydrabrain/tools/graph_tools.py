"""10 fixed, parameterized, read-only graph tools backed by live HydraDB + SelfGraph."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

from selfgraph import HydraDBStore, SelfGraph, check_citations

from hydrabrain.config import get_settings
from hydrabrain.graph.ingest import product_namespace
from hydrabrain.graph.ontology import build_enterprise_schema


def _parse_doc_props(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and "properties" in parsed and isinstance(parsed["properties"], dict):
                return parsed["properties"]
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


class HydraBrainTools:
    """Parameterized, read-only Company Brain toolset over one isolated product namespace."""

    def __init__(self, product_name: str) -> None:
        self.product_name = product_name
        self.namespace = product_namespace(product_name)
        self.settings = get_settings()
        self._schema = build_enterprise_schema()
        self._shared_graph: SelfGraph | None = None

    async def __aenter__(self) -> "HydraBrainTools":
        store = HydraDBStore(self.settings.hydradb_uri, auth=self.settings.hydradb_token)
        self._shared_graph = SelfGraph(store=store, namespace=self.namespace, schema=self._schema)
        await self._shared_graph.__aenter__()
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._shared_graph is not None:
            await self._shared_graph.__aexit__(exc_type, exc, tb)
            self._shared_graph = None

    def _open_graph(self) -> Any:
        if self._shared_graph is not None:
            from contextlib import asynccontextmanager
            @asynccontextmanager
            async def _reuse():
                yield self._shared_graph
            return _reuse()
        store = HydraDBStore(self.settings.hydradb_uri, auth=self.settings.hydradb_token)
        return SelfGraph(store=store, namespace=self.namespace, schema=self._schema)

    async def _load_namespace_snapshot(self, graph: SelfGraph, include_invalidated: bool = False) -> tuple[dict[str, Any], list[Any]]:
        from types import SimpleNamespace
        from datetime import datetime, timezone

        ent_res = await graph.run_cypher(
            "MATCH (n:Entity) WHERE NOT n.ns <> $ns RETURN n.sid AS sid, n.type AS type, n.name AS name, n.doc AS doc",
            {"ns": self.namespace},
        )
        rel_where = "NOT r.ns <> $ns" if include_invalidated else "NOT r.ns <> $ns AND r.is_current = true"
        rel_res = await graph.run_cypher(
            f"MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE {rel_where} RETURN a.sid AS src_sid, r.etype AS etype, b.sid AS dst_sid, r.is_current AS is_current, r.fa AS fa, r.tb AS tb, r.doc AS doc",
            {"ns": self.namespace},
        )

        def _extract_props(doc_obj: dict[str, Any]) -> dict[str, Any]:
            pj = doc_obj.get("properties_json")
            if isinstance(pj, str) and pj.strip():
                try:
                    return json.loads(pj)
                except Exception:
                    return {}
            return doc_obj.get("properties") or {}

        entities: dict[str, Any] = {}
        for row in ent_res.rows:
            doc_obj = json.loads(row["doc"]) if isinstance(row.get("doc"), str) and row["doc"] else {}
            entities[row["sid"]] = SimpleNamespace(
                id=row["sid"],
                type=row.get("type") or doc_obj.get("type", ""),
                name=row.get("name") or doc_obj.get("name", ""),
                aliases=doc_obj.get("aliases") or [],
                properties=_extract_props(doc_obj),
            )

        def _ms_to_dt(v: Any) -> datetime | None:
            if isinstance(v, (int, float)) and v > 0:
                return datetime.fromtimestamp(v / 1000.0, tz=timezone.utc)
            if isinstance(v, str) and v:
                try:
                    return datetime.fromisoformat(v.replace("Z", "+00:00"))
                except ValueError:
                    return None
            return None

        rels = []
        for row in rel_res.rows:
            doc_obj = json.loads(row["doc"]) if isinstance(row.get("doc"), str) and row["doc"] else {}
            inv = None if row.get("is_current", True) else (_ms_to_dt(row.get("tb")) or _ms_to_dt(doc_obj.get("invalidated_at")) or datetime.now(timezone.utc))
            rels.append(
                SimpleNamespace(
                    from_entity=row["src_sid"],
                    type=row.get("etype") or doc_obj.get("type", ""),
                    to_entity=row["dst_sid"],
                    properties=_extract_props(doc_obj),
                    event_time=_ms_to_dt(doc_obj.get("event_time")) or _ms_to_dt(row.get("fa")),
                    invalidated_at=inv,
                )
            )
        return entities, rels

    async def resolve_entity(self, query: str, entity_type: str | None = None, limit: int = 15) -> dict[str, Any]:
        """Resolve people (including duplicate full-name collisions), docs, bugs, PRs, customers, or companies."""
        t0 = time.perf_counter()
        q = query.lower().strip()
        async with self._open_graph() as graph:
            entities, _ = await self._load_namespace_snapshot(graph)
        matches = []
        for ent in entities.values():
            if entity_type and ent.type.lower() != entity_type.lower():
                continue
            hay = ' '.join([ent.id, ent.name, ' '.join(ent.aliases or []), json.dumps(ent.properties or {})]).lower()
            if q in hay:
                matches.append({
                    "id": ent.id,
                    "type": ent.type,
                    "name": ent.name,
                    "properties": ent.properties,
                })
        return {
            "tool": "resolve_entity",
            "product": self.product_name,
            "query": query,
            "matches": matches[:limit],
            "total_matches": len(matches),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    async def doc_people(self, doc_query: str, role_filter: str | None = None, reviewers_only: bool = False) -> dict[str, Any]:
        """Return all deduplicated employee IDs (authors + reviewers) across all versions of a document."""
        t0 = time.perf_counter()
        q = doc_query.lower().strip()
        async with self._open_graph() as graph:
            entities, rels = await self._load_namespace_snapshot(graph)
        doc_ids = {
            eid for eid, e in entities.items()
            if e.type == "Document" and (q in e.name.lower() or q in str((e.properties or {}).get("doc_type", "")).lower() or q in eid.lower())
        }
        people_records: dict[str, dict[str, Any]] = {}
        edges_out = []
        evidence: set[str] = set()
        allowed_rels = ("REVIEWED",) if reviewers_only else ("AUTHORED", "REVIEWED")
        for r in rels:
            if r.type in allowed_rels and r.to_entity in doc_ids:
                p = entities.get(r.from_entity)
                d = entities.get(r.to_entity)
                if not p or not d:
                    continue
                p_role = (p.properties or {}).get("role", "")
                if role_filter and role_filter.lower() not in p_role.lower():
                    continue
                eid = (p.properties or {}).get("eid", p.id.removeprefix("person:"))
                srcs = (r.properties or {}).get("src", [])
                evidence.update(srcs)
                rec = people_records.setdefault(eid, {
                    "eid": eid,
                    "name": (p.properties or {}).get("full_name", p.name),
                    "role": (p.properties or {}).get("role", ""),
                    "relations": [],
                    "docs": [],
                    "src": [],
                })
                if r.type not in rec["relations"]:
                    rec["relations"].append(r.type)
                if d.id not in rec["docs"]:
                    rec["docs"].append(d.id)
                for s in srcs:
                    if s not in rec["src"]:
                        rec["src"].append(s)
                edges_out.append({
                    "from": p.id, "from_label": p.name, "type": r.type,
                    "to": d.id, "to_label": d.name, "src": srcs,
                })
        # Detect same-name collisions in result
        by_name: dict[str, list[str]] = defaultdict(list)
        for rec in people_records.values():
            by_name[rec["name"]].append(rec["eid"])
        collisions = {n: ids for n, ids in by_name.items() if len(ids) > 1}
        return {
            "tool": "doc_people",
            "product": self.product_name,
            "doc_query": doc_query,
            "matched_documents": sorted(doc_ids),
            "employee_ids": sorted(people_records.keys()),
            "people": list(people_records.values()),
            "name_collisions_disambiguated": collisions,
            "evidence_ids": sorted(evidence),
            "traversal_path": edges_out,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    async def bug_board(
        self,
        status: str | None = None,
        reopened_only: bool = False,
        dismissed_only: bool = False,
        resolved_only: bool = False,
        unresolved_only: bool = False,
        component: str | None = None,
        company: str | None = None,
    ) -> dict[str, Any]:
        """Multi-hop join: Person -> OPENED -> PR -> FIXES -> Bug -> HAS_EVENT / IMPACTS -> Customer -> Company."""
        t0 = time.perf_counter()
        async with self._open_graph() as graph:
            entities, rels = await self._load_namespace_snapshot(graph)

        pr_to_bugs: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
        bug_to_prs: dict[str, list[tuple[str, list[str]]]] = defaultdict(list)
        pr_author: dict[str, tuple[str, list[str]]] = {}
        bug_companies: dict[str, set[str]] = defaultdict(set)
        bug_events: dict[str, list[dict[str, Any]]] = defaultdict(list)
        bug_assignees: dict[str, set[str]] = defaultdict(set)
        bug_src: dict[str, set[str]] = defaultdict(set)

        for r in rels:
            srcs = (r.properties or {}).get("src", [])
            if r.type == "OPENED":
                pr_author[r.to_entity] = (r.from_entity, srcs)
            elif r.type == "FIXES":
                pr_to_bugs[r.from_entity].append((r.to_entity, srcs))
                bug_to_prs[r.to_entity].append((r.from_entity, srcs))
                bug_src[r.to_entity].update(srcs)
            elif r.type == "IMPACTS":
                target = entities.get(r.to_entity)
                if target and target.type == "Company":
                    bug_companies[r.from_entity].add(target.name)
                    bug_src[r.from_entity].update(srcs)
            elif r.type == "ASSIGNED_TO":
                bug_assignees[r.from_entity].add(r.to_entity.removeprefix("person:"))
                bug_src[r.from_entity].update(srcs)
            elif r.type == "HAS_EVENT":
                ev = entities.get(r.to_entity)
                if ev:
                    bug_events[r.from_entity].append({
                        "id": ev.id,
                        "event_type": (ev.properties or {}).get("event_type", ""),
                        "timestamp": (ev.properties or {}).get("timestamp", ""),
                        "artifact_id": (ev.properties or {}).get("artifact_id", ""),
                    })
                    bug_src[r.from_entity].update(srcs)

        matched_bugs = []
        author_pr_counts: dict[str, set[str]] = defaultdict(set)
        author_bug_counts: dict[str, set[str]] = defaultdict(set)
        assignee_bug_counts: dict[str, set[str]] = defaultdict(set)
        company_bug_counts: dict[str, set[str]] = defaultdict(set)
        traversal = []
        evidence: set[str] = set()

        for bid, ent in entities.items():
            if ent.type != "Bug":
                continue
            props = ent.properties or {}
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
                comp_hay = (str(props.get("component", "")) + " " + " ".join(ent.aliases or []) + " " + ent.name).lower()
                stop = {"and", "the", "for", "with", "system", "management", "issues", "issue", "module"}
                q_toks = [w for w in component.lower().replace("&", " ").replace("-", " ").split() if len(w) > 2 and w not in stop]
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
                        auth_eid = (p_ent.properties or {}).get("eid", p_ent.id.removeprefix("person:"))
                        pr_link = (pr_ent.properties or {}).get("link", pr_nid)
                        author_pr_counts[auth_eid].add(pr_link)
                        author_bug_counts[auth_eid].add(bid)
                        evidence.update(auth_info[1])
                        traversal.append({
                            "from": p_ent.id, "from_label": p_ent.name, "type": "OPENED",
                            "to": pr_ent.id, "to_label": pr_ent.name, "src": auth_info[1],
                        })
                evidence.update(fx_srcs)
                traversal.append({
                    "from": pr_ent.id, "from_label": pr_ent.name, "type": "FIXES",
                    "to": bid, "to_label": ent.name, "src": fx_srcs,
                })
                prs_for_bug.append({
                    "pr_id": pr_nid,
                    "link": (pr_ent.properties or {}).get("link", ""),
                    "author_eid": auth_eid,
                })
            evidence.update(bug_src.get(bid, set()))
            matched_bugs.append({
                "bug_id": bid,
                "title": ent.name,
                "status": props.get("status"),
                "reopened": bool(props.get("reopened")),
                "dismissed": bool(props.get("dismissed")),
                "companies": comps,
                "fixing_prs": prs_for_bug,
                "events": sorted(bug_events.get(bid, []), key=lambda x: x["timestamp"]),
            })

        ranked_authors = sorted(
            [{"eid": eid, "distinct_prs": len(prs), "pr_links": sorted(prs)} for eid, prs in author_pr_counts.items()],
            key=lambda x: (-x["distinct_prs"], x["eid"]),
        )
        top_count = ranked_authors[0]["distinct_prs"] if ranked_authors else 0
        top_authors = [a["eid"] for a in ranked_authors if a["distinct_prs"] == top_count and top_count > 0]
        ranked_companies = sorted(
            [{"company": c, "bug_count": len(bids)} for c, bids in company_bug_counts.items()],
            key=lambda x: (-x["bug_count"], x["company"]),
        )
        top_comp_cnt = ranked_companies[0]["bug_count"] if ranked_companies else 0
        top_companies = [c["company"] for c in ranked_companies if c["bug_count"] == top_comp_cnt and top_comp_cnt > 0]
        ranked_assignees = sorted(
            [{"eid": e, "bug_count": len(bids)} for e, bids in assignee_bug_counts.items()],
            key=lambda x: (-x["bug_count"], x["eid"]),
        )
        top_asg_cnt = ranked_assignees[0]["bug_count"] if ranked_assignees else 0
        top_assignees = [a["eid"] for a in ranked_assignees if a["bug_count"] == top_asg_cnt and top_asg_cnt > 0]
        return {
            "tool": "bug_board",
            "product": self.product_name,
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

    async def pr_board(
        self,
        reverted_only: bool = False,
        internal_only: bool = True,
        topic_query: str | None = None,
        author_eid: str | None = None,
        company: str | None = None,
    ) -> dict[str, Any]:
        """Query PRs, explicitly distinguishing original reverted PRs from their revert PRs via REVERTS edges."""
        t0 = time.perf_counter()
        async with self._open_graph() as graph:
            entities, rels = await self._load_namespace_snapshot(graph)
        pr_author: dict[str, str] = {}
        reverted_by: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pr_bugs: dict[str, set[str]] = defaultdict(set)
        bug_companies: dict[str, set[str]] = defaultdict(set)
        traversal = []
        evidence: set[str] = set()
        for r in rels:
            srcs = (r.properties or {}).get("src", [])
            if r.type == "OPENED":
                pr_author[r.to_entity] = r.from_entity.removeprefix("person:")
            elif r.type == "FIXES":
                pr_bugs[r.from_entity].add(r.to_entity)
                evidence.update(srcs)
            elif r.type == "IMPACTS":
                target = entities.get(r.to_entity)
                if target and target.type == "Company":
                    bug_companies[r.from_entity].add(target.name)
            elif r.type == "REVERTS":
                reverted_by[r.to_entity].append({"revert_pr_id": r.from_entity, "src": srcs})
                evidence.update(srcs)
                traversal.append({
                    "from": r.from_entity, "type": "REVERTS", "to": r.to_entity, "src": srcs,
                })
        rows = []
        for pid, ent in entities.items():
            if ent.type != "PR":
                continue
            props = ent.properties or {}
            if internal_only and not props.get("is_internal"):
                continue
            is_reverted_orig = bool(props.get('was_reverted')) or (pid in reverted_by)
            if reverted_only and not is_reverted_orig:
                continue
            if author_eid and pr_author.get(pid) != author_eid:
                continue
            if company:
                linked_comps = {c for b in pr_bugs.get(pid, set()) for c in bug_companies.get(b, set())}
                if not any(company.lower() in c.lower() for c in linked_comps):
                    continue
            if topic_query:
                hay = f"{props.get('title', '')} {props.get('summary', '')}".lower()
                if not any(tok in hay for tok in topic_query.lower().split() if len(tok) > 2):
                    continue
            if props.get("artifact_id"):
                evidence.add(props["artifact_id"])
            rows.append({
                "pr_id": pid,
                "number": props.get("number"),
                "title": props.get("title"),
                "link": props.get("link"),
                "author_eid": pr_author.get(pid),
                "was_reverted": is_reverted_orig,
                "is_revert_pr": bool(props.get("is_revert")),
                "reverted_by": reverted_by.get(pid, []),
                "created_at": props.get("created_at"),
            })
        return {
            "tool": "pr_board",
            "product": self.product_name,
            "count": len(rows),
            "prs": rows,
            "links": [r["link"] for r in rows if r["link"]],
            "evidence_ids": sorted(evidence),
            "traversal_path": traversal,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    async def customer_impact(self, dismissed_only: bool = False, reopened_only: bool = False) -> dict[str, Any]:
        """Join Company <- BELONGS_TO <- Customer (CUST-XXXX) <- IMPACTS <- Bug."""
        return await self.bug_board(reopened_only=reopened_only, dismissed_only=dismissed_only)

    async def timeline_as_of(self, as_of_iso: str | None = None) -> dict[str, Any]:
        """Inspect bitemporal document supersession chains and active vs retired facts as of a timestamp."""
        t0 = time.perf_counter()
        as_of_dt = None
        if as_of_iso:
            as_of_dt = datetime.fromisoformat(as_of_iso.replace("Z", "+00:00"))
            if as_of_dt.tzinfo is None:
                as_of_dt = as_of_dt.replace(tzinfo=timezone.utc)
        async with self._open_graph() as graph:
            entities, all_rels = await self._load_namespace_snapshot(graph, include_invalidated=True)
            active_retrieval = await graph.retrieve(f'{self.product_name} document version', depth=2, k=10, as_of=as_of_dt, numbered=True)
        versions = []
        for r in all_rels:
            if r.type in ("CURRENT_VERSION", "SUPERSEDES"):
                dst = entities.get(r.to_entity)
                src_ent = entities.get(r.from_entity)
                versions.append({
                    "relation_type": r.type,
                    "from": src_ent.name if src_ent else r.from_entity,
                    "to": dst.name if dst else r.to_entity,
                    "event_time": r.event_time.isoformat() if r.event_time else None,
                    "invalidated_at": r.invalidated_at.isoformat() if r.invalidated_at else None,
                    "is_retired": r.invalidated_at is not None,
                    "src": (r.properties or {}).get("src", []),
                })
        return {
            "tool": "timeline_as_of",
            "product": self.product_name,
            "as_of": as_of_iso,
            "version_edges": versions,
            "retired_count": sum(1 for v in versions if v["is_retired"]),
            "as_of_evidence_count": len(active_retrieval.evidence or []),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    async def url_lookup(self, category: str | None = None, query: str | None = None) -> dict[str, Any]:
        """Retrieve competitor demos, internal previous-release demos, and reference URLs."""
        t0 = time.perf_counter()
        async with self._open_graph() as graph:
            entities, _ = await self._load_namespace_snapshot(graph)
        urls = []
        for uid, ent in entities.items():
            if ent.type != "URL":
                continue
            props = ent.properties or {}
            if category and props.get("category") != category:
                continue
            if query and query.lower() not in f"{props.get('link', '')} {props.get('description', '')}".lower():
                continue
            urls.append({
                "id": uid, "link": props.get("link", ""),
                "description": props.get("description", ""),
                "category": props.get("category", ""),
                "artifact_id": props.get("artifact_id", ""),
            })
        return {
            "tool": "url_lookup",
            "product": self.product_name,
            "urls": urls,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    async def check_answerable_gate(self, question: str) -> dict[str, Any]:
        """Run SelfGraph LLM-free check_answerable abstention gate over HydraDB."""
        t0 = time.perf_counter()
        async with self._open_graph() as graph:
            report = await graph.check_answerable(question)
        return {
            "tool": "check_answerable_gate",
            "product": self.product_name,
            "question": question,
            "verdict": report.verdict,
            "missing_terms": list(report.missing),
            "connected": bool(report.connected),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    async def graph_retrieve_and_verify(self, query: str, depth: int = 2, k: int = 12) -> dict[str, Any]:
        """Run SelfGraph numbered retrieval + subgraph path extraction over HydraDB."""
        t0 = time.perf_counter()
        async with self._open_graph() as graph:
            res = await graph.retrieve(query, depth=depth, k=k, numbered=True)
        return {
            "tool": "graph_retrieve_and_verify",
            "product": self.product_name,
            "query": query,
            "reason": res.reason,
            "seed_ids": [s.id for s in (res.seeds or [])],
            "evidence": [{"n": e.n, "kind": e.kind, "id": e.id, "text": e.text[:300]} for e in (res.evidence or [])],
            "context": res.context,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def verify_answer_citations(self, answer: str, retrieval_result: Any) -> dict[str, Any]:
        """Verify every inline [n] citation in an LLM answer against SelfGraph evidence."""
        rep = check_citations(answer, retrieval_result)
        return {
            "ok": rep.ok,
            "unknown": list(rep.unknown),
            "uncited_count": len(rep.uncited),
            "unsupported_count": len(rep.unsupported),
        }

    async def feature_board(
        self,
        topic_query: str | None = None,
        reverted_only: bool = False,
        reason_filter: str | None = None,
    ) -> dict[str, Any]:
        """Retrieve product features, reverted PRs (security vs product direction), and document content from HydraDB."""
        t0 = time.perf_counter()
        async with self._open_graph() as graph:
            entities, rels = await self._load_namespace_snapshot(graph)
        reverts_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rels:
            if r.type == "REVERTS":
                rev_ent = entities.get(r.from_entity)
                reverts_map[r.to_entity].append({
                    "revert_pr": rev_ent.name if rev_ent else r.from_entity,
                    "summary": ((rev_ent.properties or {}).get("summary", "") if rev_ent else ""),
                    "src": (r.properties or {}).get("src", []),
                })
        stop = {'what', 'new', 'features', 'feature', 'related', 'have', 'been', 'added', 'could', 'not', 'due', 'change', 'temporarily', 'delayed', 'eventually', 'the', 'for', 'with', 'about', 'that', 'were', 'are'}
        q_toks = [w for w in (topic_query or '').lower().replace('-', ' ').split() if len(w) > 2 and w not in stop and w != self.product_name.lower()]
        matched = []
        evidence: set[str] = set()
        for eid, ent in entities.items():
            if ent.type != "PR":
                continue
            props = ent.properties or {}
            if not props.get("is_internal") or props.get("is_revert"):
                continue
            was_rev = bool(props.get('was_reverted')) or (eid in reverts_map)
            if reverted_only and not was_rev:
                continue
            rev_notes = ' '.join(x['revert_pr'] + ' ' + x['summary'] for x in reverts_map.get(eid, []))
            hay = f"{props.get('title', '')} {props.get('summary', '')} {rev_notes}".lower()
            if reason_filter:
                rf_toks = [w for w in reason_filter.lower().split() if len(w) > 3]
                if not any(w in hay for w in rf_toks):
                    continue
            score = sum(1 for w in q_toks if w in hay) if q_toks else 1
            if q_toks and score == 0:
                continue
            if props.get("artifact_id"):
                evidence.add(props["artifact_id"])
            matched.append({
                "score": score,
                "title": props.get("title", ""),
                "summary": props.get("summary", ""),
                "link": props.get("link", ""),
                "was_reverted": was_rev,
                "reverts": reverts_map.get(eid, []),
            })
        matched.sort(key=lambda x: (-x["score"], x["title"]))
        top = matched[:10]
        summary_lines = [f"- {m['title']}: {m['summary']}" for m in top]
        return {
            "tool": "feature_board",
            "product": self.product_name,
            "count": len(top),
            "features": top,
            "text": "\n".join(summary_lines),
            "evidence_ids": sorted(evidence),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
