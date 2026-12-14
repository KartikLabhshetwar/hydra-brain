"""10 fixed, parameterized, read-only graph tools backed by live HydraDB + SelfGraph."""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from datetime import UTC, datetime
from types import TracebackType
from typing import Any, Self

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
        except (json.JSONDecodeError, TypeError):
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

    async def __aenter__(self) -> Self:
        store = HydraDBStore(self.settings.hydradb_uri, auth=self.settings.hydradb_token)
        self._shared_graph = SelfGraph(store=store, namespace=self.namespace, schema=self._schema)
        await self._shared_graph.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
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
                except (json.JSONDecodeError, TypeError):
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
                return datetime.fromtimestamp(v / 1000.0, tz=UTC)
            if isinstance(v, str) and v:
                try:
                    return datetime.fromisoformat(v)
                except ValueError:
                    return None
            return None

        rels = []
        for row in rel_res.rows:
            doc_obj = json.loads(row["doc"]) if isinstance(row.get("doc"), str) and row["doc"] else {}
            inv = None if row.get("is_current", True) else (_ms_to_dt(row.get("tb")) or _ms_to_dt(doc_obj.get("invalidated_at")) or datetime.now(UTC))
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

    @staticmethod
    def _topic_match_score(
        topic_query: str,
        haystack: str,
        product_name: str,
    ) -> tuple[bool, float]:
        """Score whether a PR (title + summary + sprint-review context) matches a feature topic."""
        stop = {
            "the", "for", "with", "and", "that", "were", "was", "are", "not",
            "feature", "features", "implementing", "implement", "developing",
            "develop", "updating", "update", "refining", "refine", "ensuring",
            "ensure", "better", "robust", "related", "links", "link", "prs",
            "pull", "request", "requests", "approved", "unapproved", "reverted",
            "need", "needs", "closed", "close", "merged", "merge", "due",
            "changes", "change", "product", "direction", "introduced", "bugs",
            "bug", "because", "they", "from", "into", "this", "our",
        }
        keep_short = {"ai", "ui", "ux", "ml", "db", "qa"}
        prod_low = product_name.lower()
        raw_toks = re.findall(r"[a-z0-9]+", topic_query.lower())
        toks = [
            w
            for w in raw_toks
            if (len(w) >= 3 or w in keep_short) and w not in stop and w != prod_low
        ]
        if not toks:
            toks = [w for w in raw_toks if (len(w) >= 2) and w != prod_low]
        if not toks:
            return True, 1.0

        def _tok_in(tok: str, text: str) -> bool:
            if len(tok) <= 3:
                return bool(re.search(rf"\b{re.escape(tok)}\b", text))
            if tok in text:
                return True
            # Simple stem tolerance (e.g. "enhancements" <-> "enhancement", "optimizing" <-> "optimization")
            return len(tok) >= 6 and tok[:5] in text

        phrase = " ".join(toks)
        phrase_hit = len(toks) >= 2 and phrase in haystack
        hits = sum(1 for tok in toks if _tok_in(tok, haystack))
        if phrase_hit:
            return True, 50.0 + hits * 2.0
        if len(toks) == 1:
            return hits >= 1, float(hits)
        if len(toks) == 2:
            # For 2-token topics (e.g. "database optimization", "ai engine", "nlp improvements"),
            # require both tokens unless one is an uncommon domain anchor alongside generic word.
            generic_pair = {"improvements", "improvement", "enhancements", "enhancement", "tools", "system", "module", "platform", "integration", "engine"}
            if hits >= 2:
                return True, 20.0 + hits
            non_gen = [t for t in toks if t not in generic_pair]
            if len(non_gen) == 1 and _tok_in(non_gen[0], haystack):
                return True, 10.0
            return False, 0.0
        need = max(2, (len(toks) + 1) // 2)
        if hits >= need:
            return True, 10.0 * (hits / len(toks)) + hits
        return False, 0.0

    async def pr_board(
        self,
        reverted_only: bool = False,
        internal_only: bool = True,
        topic_query: str | None = None,
        author_eid: str | None = None,
        company: str | None = None,
        approved: bool | None = None,
        needs_merge: bool = False,
        needs_close: bool = False,
        revert_reason: str | None = None,
    ) -> dict[str, Any]:
        """Query PRs with approval, merge/close, revert-reason, topic, author, and company filters."""
        t0 = time.perf_counter()
        async with self._open_graph() as graph:
            entities, rels = await self._load_namespace_snapshot(graph)
        pr_author: dict[str, str] = {}
        pr_review_states: dict[str, set[str]] = defaultdict(set)
        reverted_by: dict[str, list[dict[str, Any]]] = defaultdict(list)
        pr_bugs: dict[str, set[str]] = defaultdict(set)
        pr_fix_srcs: dict[str, list[str]] = defaultdict(list)
        pr_meeting_srcs: dict[str, list[str]] = defaultdict(list)
        bug_companies: dict[str, set[str]] = defaultdict(set)
        traversal = []
        evidence: set[str] = set()
        for r in rels:
            r_props = r.properties or {}
            srcs = r_props.get("src", [])
            if r.type == "OPENED":
                pr_author[r.to_entity] = r.from_entity.removeprefix("person:")
            elif r.type == "REVIEWED":
                st = str(r_props.get("state", "")).upper()
                if st:
                    pr_review_states[r.to_entity].add(st)
            elif r.type == "FIXES":
                pr_bugs[r.from_entity].add(r.to_entity)
                pr_fix_srcs[r.from_entity].extend(srcs)
            elif r.type == "DISCUSSED_IN":
                pr_meeting_srcs[r.from_entity].extend(srcs)
            elif r.type == "IMPACTS":
                target = entities.get(r.to_entity)
                if target and target.type == "Company":
                    bug_companies[r.from_entity].add(target.name)
            elif r.type == "REVERTS":
                reverted_by[r.to_entity].append(
                    {
                        "revert_pr_id": r.from_entity,
                        "revert_reason": r_props.get("revert_reason", ""),
                        "src": srcs,
                    }
                )

        scored_rows: list[tuple[float, dict[str, Any], str]] = []
        for pid, ent in entities.items():
            if ent.type != "PR":
                continue
            props = ent.properties or {}
            if internal_only and not props.get("is_internal"):
                continue
            is_revert_pr = bool(props.get("is_revert"))
            is_reverted_orig = bool(props.get("was_reverted")) or (pid in reverted_by)
            if "approved" in props and props["approved"] is not None:
                is_approved = bool(props["approved"])
            else:
                rev_states = set(props.get("review_states") or []) | pr_review_states.get(pid, set())
                is_approved = ("APPROVED" in rev_states) and ("CHANGES_REQUESTED" not in rev_states)
            is_open = str(props.get("state", "")).lower() == "open"
            is_merged = bool(props.get("merged"))
            is_needs_close = bool(props.get("needs_close"))
            is_needs_merge = (
                not is_revert_pr
                and is_approved
                and is_open
                and not is_merged
                and not is_reverted_orig
                and not is_needs_close
            )
            pr_rev_reason = str(props.get("revert_reason") or "")
            if not pr_rev_reason and reverted_by.get(pid):
                pr_rev_reason = str(reverted_by[pid][0].get("revert_reason") or "")

            # Exclude revert PRs themselves when filtering for original feature/reverted/approval PRs
            if is_revert_pr and (
                reverted_only or approved is not None or needs_merge or needs_close or topic_query
            ):
                continue
            if reverted_only and not is_reverted_orig:
                continue
            if revert_reason:
                rr_low = revert_reason.lower().strip()
                rev_hay = f"{pr_rev_reason} {props.get('revert_summary', '')}".lower()
                if rr_low in ("product_direction", "direction"):
                    if pr_rev_reason != "product_direction" and "direction" not in rev_hay:
                        continue
                elif rr_low in ("bugs", "bug"):
                    if pr_rev_reason != "bugs" and "bug" not in rev_hay:
                        continue
                elif rr_low not in rev_hay:
                    continue
            if approved is True and not is_approved:
                continue
            if approved is False and is_approved:
                continue
            if needs_close and not is_needs_close:
                continue
            if needs_merge and not is_needs_merge:
                continue
            if author_eid and pr_author.get(pid) != author_eid:
                continue
            if company:
                linked_comps = {c for b in pr_bugs.get(pid, set()) for c in bug_companies.get(b, set())}
                if not any(company.lower() in c.lower() for c in linked_comps):
                    continue
            topic_sc = 1.0
            if topic_query:
                # For feature-topic PR queries (without company/author), skip bug-fix PRs
                if not company and not author_eid and pid in pr_bugs:
                    continue
                hay = f"{props.get('title', '')} {props.get('summary', '')} {props.get('meeting_context', '')}".lower()
                matched, topic_sc = self._topic_match_score(topic_query, hay, self.product_name)
                if not matched:
                    continue

            scored_rows.append(
                (
                    topic_sc,
                    {
                        "pr_id": pid,
                        "number": props.get("number"),
                        "title": props.get("title"),
                        "link": props.get("link"),
                        "state": props.get("state"),
                        "merged": is_merged,
                        "approved": is_approved,
                        "needs_merge": is_needs_merge,
                        "needs_close": is_needs_close,
                        "author_eid": pr_author.get(pid),
                        "was_reverted": is_reverted_orig,
                        "revert_reason": pr_rev_reason,
                        "is_revert_pr": is_revert_pr,
                        "reverted_by": reverted_by.get(pid, []),
                        "meeting_context": (props.get("meeting_context") or "")[:240],
                        "created_at": props.get("created_at"),
                    },
                    pid,
                )
            )

        scored_rows.sort(key=lambda x: (-x[0], int(x[1].get("number") or 0)))
        rows = []
        for _, row, pid in scored_rows:
            rows.append(row)
            ent = entities[pid]
            props = ent.properties or {}
            if props.get("artifact_id"):
                evidence.add(props["artifact_id"])
            for s in pr_meeting_srcs.get(pid, []):
                evidence.add(s)
            for s in props.get("needs_close_srcs") or []:
                evidence.add(s)
            if company:
                for s in pr_fix_srcs.get(pid, []):
                    evidence.add(s)
            for rev_info in reverted_by.get(pid, []):
                evidence.update(rev_info.get("src") or [])
                traversal.append(
                    {
                        "from": rev_info["revert_pr_id"],
                        "type": "REVERTS",
                        "to": pid,
                        "reason": rev_info.get("revert_reason", ""),
                        "src": rev_info.get("src") or [],
                    }
                )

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
            as_of_dt = datetime.fromisoformat(as_of_iso)
            if as_of_dt.tzinfo is None:
                as_of_dt = as_of_dt.replace(tzinfo=UTC)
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

    @classmethod
    def tool_schemas(cls) -> list[dict[str, Any]]:
        """Return fixed, parameterized, read-only tool JSON schemas (never free-form Cypher)."""
        return [
            {
                "name": "doc_people",
                "description": (
                    "Return deduplicated employee IDs (eid_*) of authors and reviewers across all versions "
                    "of a product document (Market Research Report, Product Vision Document, PRD, "
                    "Technical Specifications Document, System Design Document), disambiguating same-name collisions."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "doc_query": {"type": "string", "description": "Document name or type to look up."},
                        "role_filter": {"type": "string", "description": "Optional employee role filter (e.g. 'Product Manager', 'QA Specialist')."},
                        "reviewers_only": {"type": "boolean", "description": "If true, return only reviewers (exclude sole authors)."},
                    },
                    "required": ["doc_query"],
                },
            },
            {
                "name": "pr_board",
                "description": (
                    "Query internal GitHub Pull Requests for a feature/topic, author, or company, "
                    "supporting approval state (approved vs not approved), open merge/close status "
                    "(needs_merge vs needs_close), and original reverted PRs with revert_reason ('product_direction' or 'bugs')."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "topic_query": {"type": "string", "description": "Feature or topic phrase (e.g. 'database optimization', 'AI Engine')."},
                        "reverted_only": {"type": "boolean", "description": "Return only original PRs that were later reverted."},
                        "revert_reason": {"type": "string", "description": "Optional revert reason filter: 'product_direction' or 'bugs'."},
                        "approved": {"type": "boolean", "description": "Filter by review approval: true for approved PRs, false for unapproved PRs."},
                        "needs_merge": {"type": "boolean", "description": "Return open approved PRs that still need to be merged."},
                        "needs_close": {"type": "boolean", "description": "Return open approved PRs held off due to product direction that need to be closed."},
                        "author_eid": {"type": "string", "description": "Filter by exact employee ID (eid_...)."},
                        "company": {"type": "string", "description": "Filter bug-fix PRs linked to bugs impacting this customer company."},
                    },
                    "required": [],
                },
            },
            {
                "name": "bug_board",
                "description": (
                    "Multi-hop join across Person -> OPENED -> PR -> FIXES -> Bug -> HAS_EVENT / IMPACTS -> Customer -> Company. "
                    "Supports reopened, dismissed (no-fix), resolved, unresolved, component, and company filters, returning ranked authors, assignees, and companies."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "reopened_only": {"type": "boolean"},
                        "dismissed_only": {"type": "boolean"},
                        "resolved_only": {"type": "boolean"},
                        "unresolved_only": {"type": "boolean"},
                        "component": {"type": "string"},
                        "company": {"type": "string"},
                    },
                    "required": [],
                },
            },
            {
                "name": "url_lookup",
                "description": "Retrieve shared internal previous-release demo URLs ('internal_demo') or external/competitor URLs ('external_url').",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "category": {"type": "string", "description": "'internal_demo' or 'external_url'."},
                        "query": {"type": "string", "description": "Optional keyword filter on link or description."},
                    },
                    "required": [],
                },
            },
            {
                "name": "feature_board",
                "description": "Retrieve product features and reverted feature PR summaries (e.g., security vs product direction reasons).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "topic_query": {"type": "string"},
                        "reverted_only": {"type": "boolean"},
                        "reason_filter": {"type": "string"},
                    },
                    "required": [],
                },
            },
            {
                "name": "resolve_entity",
                "description": "Resolve exact canonical entities (Person, Document, PR, Bug, Customer, Company, URL, Meeting) by name, ID, or alias.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "entity_type": {"type": "string"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "timeline_as_of",
                "description": "Inspect bitemporal document supersession chains (base -> final -> latest -> new) and retired facts as of an ISO-8601 timestamp.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "as_of_iso": {"type": "string", "description": "Optional ISO-8601 timestamp."},
                    },
                    "required": [],
                },
            },
            {
                "name": "check_answerable_gate",
                "description": "Run SelfGraph LLM-free check_answerable gate over HydraDB to verify whether the graph contains connected evidence for a question.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                    },
                    "required": ["question"],
                },
            },
            {
                "name": "graph_retrieve_and_verify",
                "description": "Run SelfGraph numbered subgraph retrieval over HydraDB for general content and multi-hop evidence synthesis.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "depth": {"type": "integer"},
                        "k": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            },
        ]

    async def dispatch_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute one fixed, audited, read-only tool by name (never accepts Cypher)."""
        args = dict(arguments or {})
        if name == "doc_people":
            return await self.doc_people(
                doc_query=str(args.get("doc_query", "")),
                role_filter=args.get("role_filter"),
                reviewers_only=bool(args.get("reviewers_only", False)),
            )
        if name == "pr_board":
            approved_val = args.get("approved")
            if approved_val is not None:
                approved_val = bool(approved_val)
            return await self.pr_board(
                reverted_only=bool(args.get("reverted_only", False)),
                internal_only=bool(args.get("internal_only", True)),
                topic_query=args.get("topic_query"),
                author_eid=args.get("author_eid"),
                company=args.get("company"),
                approved=approved_val,
                needs_merge=bool(args.get("needs_merge", False)),
                needs_close=bool(args.get("needs_close", False)),
                revert_reason=args.get("revert_reason"),
            )
        if name == "bug_board":
            return await self.bug_board(
                status=args.get("status"),
                reopened_only=bool(args.get("reopened_only", False)),
                dismissed_only=bool(args.get("dismissed_only", False)),
                resolved_only=bool(args.get("resolved_only", False)),
                unresolved_only=bool(args.get("unresolved_only", False)),
                component=args.get("component"),
                company=args.get("company"),
            )
        if name == "url_lookup":
            return await self.url_lookup(
                category=args.get("category"),
                query=args.get("query"),
            )
        if name == "feature_board":
            return await self.feature_board(
                topic_query=args.get("topic_query"),
                reverted_only=bool(args.get("reverted_only", False)),
                reason_filter=args.get("reason_filter"),
            )
        if name == "resolve_entity":
            return await self.resolve_entity(
                query=str(args.get("query", "")),
                entity_type=args.get("entity_type"),
                limit=int(args.get("limit", 15)),
            )
        if name == "timeline_as_of":
            return await self.timeline_as_of(as_of_iso=args.get("as_of_iso"))
        if name == "check_answerable_gate":
            return await self.check_answerable_gate(question=str(args.get("question", "")))
        if name == "graph_retrieve_and_verify":
            return await self.graph_retrieve_and_verify(
                query=str(args.get("query", "")),
                depth=int(args.get("depth", 2)),
                k=int(args.get("k", 10)),
            )
        raise ValueError(f"Unknown or disallowed HydraBrain tool: {name!r}")
