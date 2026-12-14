"""Deterministic + bitemporal HERB -> HydraDB (via SelfGraph) ingestor."""

from __future__ import annotations

import argparse
import ast
import asyncio
import itertools
import re
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from selfgraph import HydraDBStore, SelfGraph

from hydrabrain.config import DATA_DIR, get_settings
from hydrabrain.data.loader import load_metadata, load_product, resolve_split
from hydrabrain.graph.ontology import build_enterprise_schema

EID_RE = re.compile(r"eid_[0-9a-f]{8}")
CUST_RE = re.compile(r"\bCUST-\d{4}\b")
EXTERNAL_REF_BUG_RE = re.compile(r"(?:\b(?:mysql|elasticsearch|react|kubernetes|spacy|kafka|tensorflow|django|redis|postgres|nginx|docker|pytorch|vue|angular)\b\s+(?:bug|issue)|issue in \w+)", re.IGNORECASE)
BUG_TITLE_RE = re.compile(r"""(?:(?:bug|issue)\s+(?:titled|with)\s+|we have(?: an?| a)?\s+|there['’]s(?: an?| a)?\s+)['"]([^'"]{6,120})['"]""", re.IGNORECASE)
COMPONENT_RE = re.compile(r"(?:affecting|impacting)\s+(?:our\s+|the\s+)?([A-Za-z][A-Za-z0-9 &/-]{4,65}?)(?:\.|,|\s+and\s+i|\s+that\b|$)", re.IGNORECASE)
PR_LINK_RE = re.compile(r"https://github\.com/salesforce/[^/\s>|]+/pull/\d+")
ALL_PR_LINK_RE = re.compile(r"https://github\.com/[^/\s>|]+/[^/\s>|]+/pull/\d+")
REVERT_TITLE_RE = re.compile(r"^Revert PR#\s*(\d+)\s*:", re.IGNORECASE)
PR_NUM_MENTION_RE = re.compile(r"\bPR#\s*(\d+)\b", re.IGNORECASE)
HOLD_OFF_RE = re.compile(
    r"(?:approved but not merged|hold off on merging|not to merge|don['’]t merge|do not merge|close (?:the |this )?pr|change in product direction|product direction has changed)",
    re.IGNORECASE,
)
_PR_TITLE_STOP = frozenset({
    "implement", "implementing", "develop", "developing", "add", "adding",
    "create", "creating", "update", "updating", "enhance", "enhancing",
    "integrate", "integrating", "optimize", "optimizing", "improve", "improving",
    "introduce", "introducing", "design", "designing", "build", "building",
    "setup", "initial", "new", "for", "the", "and", "with", "into", "from",
    "that", "this", "based", "using", "via", "better", "ensure", "ensuring",
    "support", "handle", "handling", "regular", "existing", "selected",
})
DOC_LINK_RE = re.compile(r"https://sf-internal\.slack\.com/archives/docs/[a-z0-9_]+", re.IGNORECASE)
REOPEN_RE = re.compile(r"\breopen(?:ed|ing|s)?\b", re.IGNORECASE)
DISMISS_RE = re.compile(
    r"(?:not a bug|doesn['’]t require a fix|does not require a fix|didn['’]t need fixes|won['’]t fix|dismissed|invalid bug|expected behavior|working as intended|no fix (?:is )?(?:needed|required))",
    re.IGNORECASE,
)
RESOLVE_RE = re.compile(
    r"(?:has been resolved|is now (?:fixed|resolved)|pr (?:is|has been) merged|fix (?:is|has been) (?:merged|deployed))",
    re.IGNORECASE,
)


def product_namespace(product_name: str) -> str:
    return f"herb_{product_name.lower()}"


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.strip())
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _parse_reviews(raw: Any) -> list[dict[str, Any]]:
    if isinstance(raw, list):
        return [r for r in raw if isinstance(r, dict)]
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, list):
                return [r for r in parsed if isinstance(r, dict)]
        except (ValueError, SyntaxError):
            return []
    return []


def _classify_revert_reason(text: str) -> str:
    low = (text or "").lower()
    if any(
        k in low
        for k in (
            "product direction",
            "change in direction",
            "shifted",
            "different set of features",
            "different crm",
            "no longer aligned",
            "no longer applicable",
            "new focus",
            "roadmap",
            "pivot",
        )
    ):
        return "product_direction"
    if any(
        k in low
        for k in (
            "bug",
            "bugs",
            "critical issue",
            "failing",
            "failure",
            "regression",
            "broken",
            "crash",
            "dropping messages",
            "incorrect data",
        )
    ):
        return "bugs"
    return ""


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:64] or "item"


def _doc_stage(doc_id: str) -> tuple[str, int]:
    low = doc_id.lower()
    if low.startswith("new_"):
        return ("new", 3)
    if low.startswith("latest_"):
        return ("latest", 2)
    if low.startswith("final_") or low.endswith("_final"):
        return ("final", 1)
    return ("base", 0)


def extract_product_graph_payload(
    product_name: str,
    product_data: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Extract deterministic entities, relations (with src provenance), and versioned doc texts."""
    employees: dict[str, dict[str, Any]] = metadata["employees"]
    customers_by_id: dict[str, dict[str, Any]] = {c["id"]: c for c in metadata["customers"]}

    entities: dict[str, dict[str, Any]] = {}
    relations: dict[tuple[str, str, str], dict[str, Any]] = {}

    def add_entity(eid: str, etype: str, name: str, properties: dict[str, Any] | None = None, aliases: list[str] | None = None) -> None:
        if eid not in entities:
            entities[eid] = {
                "id": eid,
                "type": etype,
                "name": name,
                "properties": dict(properties or {}),
                "aliases": list(dict.fromkeys(aliases or [])),
            }
        else:
            if properties:
                entities[eid]["properties"].update({k: v for k, v in properties.items() if v is not None and not (k == "component" and v == "")})
            if aliases:
                merged = list(dict.fromkeys(entities[eid]["aliases"] + aliases))
                entities[eid]["aliases"] = merged

    def add_rel(src_id: str, rel_type: str, dst_id: str, artifact_id: str, properties: dict[str, Any] | None = None) -> None:
        key = (src_id, rel_type, dst_id)
        if key not in relations:
            props = dict(properties or {})
            props["src"] = [artifact_id] if artifact_id else []
            relations[key] = {
                "from_entity": src_id,
                "type": rel_type,
                "to_entity": dst_id,
                "properties": props,
            }
        else:
            if artifact_id and artifact_id not in relations[key]["properties"]["src"]:
                relations[key]["properties"]["src"].append(artifact_id)
            if properties:
                for k, v in properties.items():
                    if k != "src" and v is not None:
                        relations[key]["properties"][k] = v

    def ensure_person(emp_id: str) -> str:
        clean_eid = emp_id.strip().strip("'" + '"')
        node_id = f"person:{clean_eid}"
        info = employees.get(clean_eid, {})
        name = info.get("name", clean_eid)
        add_entity(
            node_id,
            "Person",
            f"{name} ({clean_eid})",
            properties={
                "eid": clean_eid,
                "full_name": name,
                "role": info.get("role", ""),
                "org": info.get("org", ""),
                "location": info.get("location", ""),
            },
            aliases=[clean_eid, name],
        )
        return node_id

    # 1. Product node
    prod_id = f"product:{product_name.lower()}"
    has_chats = len(product_data.get("meeting_chats", [])) > 0
    subtype = "S1" if has_chats else ("S2" if len(product_data.get("documents", [])) >= 15 else "S3")
    add_entity(prod_id, "Product", product_name, properties={"subtype": subtype})

    # 2. Documents & version supersession chains
    docs_by_link: dict[str, str] = {}
    docs_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    doc_version_texts: list[dict[str, Any]] = []

    for doc in product_data.get("documents", []):
        art_id = doc["id"]
        doc_nid = f"document:{art_id}"
        stage, stage_rank = _doc_stage(art_id)
        doc_type = doc.get("type", "Document")
        link = doc.get("document_link", "")
        add_entity(
            doc_nid,
            "Document",
            f"{doc_type} [{stage}] ({art_id})",
            properties={
                "doc_type": doc_type,
                "version_stage": stage,
                "stage_rank": stage_rank,
                "date": doc.get("date", ""),
                "link": link,
                "artifact_id": art_id,
                "has_feedback": bool(doc.get("feedback")),
            },
            aliases=[art_id, doc_type, link] if link else [art_id, doc_type],
        )
        if link:
            docs_by_link[link.lower()] = doc_nid
        docs_by_type[doc_type].append(doc)

        author_eid = doc.get("author", "")
        if author_eid and EID_RE.search(author_eid):
            p_nid = ensure_person(EID_RE.search(author_eid).group(0))
            add_rel(p_nid, "AUTHORED", doc_nid, art_id, {"date": doc.get("date", "")})
            add_rel(p_nid, "WORKS_ON", prod_id, art_id)

        # Extract reviewers/mentions from feedback text
        fb = doc.get("feedback", "") or ""
        for m_eid in set(EID_RE.findall(fb)):
            p_nid = ensure_person(m_eid)
            add_rel(p_nid, "REVIEWED", doc_nid, art_id, {"source": "document_feedback"})

    # Chain document versions temporally (base -> final -> latest -> new)
    for doc_type, group in docs_by_type.items():
        ordered = sorted(group, key=lambda d: (_doc_stage(d["id"])[1], d.get("date", ""), d["id"]))
        for prev_doc, curr_doc in itertools.pairwise(ordered):
            add_rel(
                f"document:{curr_doc['id']}",
                "SUPERSEDES",
                f"document:{prev_doc['id']}",
                curr_doc["id"],
                {"from_date": prev_doc.get("date", ""), "to_date": curr_doc.get("date", "")},
            )
        # Prepare SelfGraph insert.text(replace_source=True) versions for bitemporal diffing
        series_source_id = f"doc_series:{product_name.lower()}:{_slug(doc_type)}"
        for idx, d in enumerate(ordered):
            doc_nid = f"document:{d['id']}"
            author_match = EID_RE.search(d.get("author", "") or "")
            author_nid = f"person:{author_match.group(0)}" if author_match else None
            snippet = (d.get("content", "") or "")[:1200]
            doc_version_texts.append(
                {
                    "source_id": series_source_id,
                    "text": f"Document: {doc_type} ({d['id']}) | Date: {d.get('date', '')}" + chr(10) + snippet,
                    "event_time": _parse_iso(d.get("date")),
                    "replace_source": idx > 0,
                    "doc_id": d["id"],
                    "doc_nid": doc_nid,
                    "author_nid": author_nid,
                    "doc_type": doc_type,
                }
            )

    # 3. Pull Requests (internal Salesforce PRs + revert chains + reviews)
    pr_by_link: dict[str, str] = {}
    internal_pr_by_num: dict[int, str] = {}

    for pr in product_data.get("prs", []):
        link = pr.get("link", "")
        is_internal = "github.com/salesforce/" in link
        art_id = pr["id"]
        pr_num = int(pr["number"]) if str(pr.get("number", "")).isdigit() else -1
        title = pr.get("title", "")
        rev_match = REVERT_TITLE_RE.match(title.strip())
        reverts_num = int(rev_match.group(1)) if rev_match else None

        parsed_reviews = _parse_reviews(pr.get("reviews"))
        # Compute latest decisive review state per reviewer ordered by submitted_at
        ordered_reviews = sorted(
            enumerate(parsed_reviews),
            key=lambda item: (str(item[1].get("submitted_at") or ""), item[0]),
        )
        decisive_by_reviewer: dict[str, str] = {}
        all_review_states: set[str] = set()
        for idx_rev, rev in ordered_reviews:
            st = str(rev.get("state") or "").upper()
            if not st:
                continue
            all_review_states.add(st)
            if st in ("APPROVED", "CHANGES_REQUESTED", "DISMISSED"):
                login = ((rev.get("user") or {}).get("login") or f"__anon_{idx_rev}").strip().strip("'" + '"')
                decisive_by_reviewer[login] = st
        effective_states = set(decisive_by_reviewer.values())
        review_states = sorted(all_review_states)
        is_approved = ("APPROVED" in effective_states) and ("CHANGES_REQUESTED" not in effective_states)
        changes_requested = "CHANGES_REQUESTED" in effective_states

        pr_nid = f"pr:{art_id}"
        add_entity(
            pr_nid,
            "PR",
            f"PR#{pr_num}: {title[:90]}",
            properties={
                "number": pr_num,
                "title": title,
                "summary": (pr.get("summary") or "")[:400],
                "link": link,
                "state": pr.get("state", ""),
                "merged": str(pr.get("merged", "")).lower() == "true",
                "approved": is_approved,
                "changes_requested": changes_requested,
                "review_states": review_states,
                "is_internal": is_internal,
                "is_revert": reverts_num is not None,
                "reverts_pr_number": reverts_num,
                "needs_close": False,
                "revert_reason": "",
                "revert_summary": "",
                "meeting_context": "",
                "created_at": pr.get("created_at", ""),
                "artifact_id": art_id,
            },
            aliases=[link, f"PR#{pr_num}", art_id] if link else [art_id],
        )
        if link:
            pr_by_link[link] = pr_nid
        if is_internal and pr_num >= 0:
            internal_pr_by_num[pr_num] = pr_nid

        user_login = (pr.get("user") or {}).get("login", "")
        if EID_RE.fullmatch(user_login.strip().strip("'" + '"')):
            author_nid = ensure_person(user_login)
            add_rel(author_nid, "OPENED", pr_nid, art_id, {"created_at": pr.get("created_at", "")})
            add_rel(author_nid, "WORKS_ON", prod_id, art_id)

        for rev in parsed_reviews:
            rev_login = ((rev.get("user") or {}).get("login") or "").strip().strip("'" + '"')
            if EID_RE.fullmatch(rev_login):
                rev_nid = ensure_person(rev_login)
                add_rel(
                    rev_nid,
                    "REVIEWED",
                    pr_nid,
                    art_id,
                    {"state": rev.get("state", ""), "submitted_at": rev.get("submitted_at", "")},
                )

    # Link revert PRs -> original PRs (preserving revert reason)
    for pr in product_data.get("prs", []):
        link = pr.get("link", "")
        if "github.com/salesforce/" not in link:
            continue
        rev_match = REVERT_TITLE_RE.match((pr.get("title") or "").strip())
        if rev_match:
            orig_num = int(rev_match.group(1))
            orig_nid = internal_pr_by_num.get(orig_num)
            if orig_nid:
                rev_summary = (pr.get("summary") or "")[:400]
                rev_reason = _classify_revert_reason(f"{pr.get('title', '')} {rev_summary}")
                add_rel(
                    f"pr:{pr['id']}",
                    "REVERTS",
                    orig_nid,
                    pr["id"],
                    {
                        "reverted_at": pr.get("created_at", ""),
                        "revert_title": pr.get("title", ""),
                        "revert_reason": rev_reason,
                    },
                )
                entities[orig_nid]["properties"]["was_reverted"] = True
                entities[orig_nid]["properties"]["reverted_by_pr"] = pr["id"]
                if rev_reason:
                    entities[orig_nid]["properties"]["revert_reason"] = rev_reason
                if rev_summary:
                    entities[orig_nid]["properties"]["revert_summary"] = rev_summary

    # 4. Meeting Transcripts & Meeting Chats
    for mt in product_data.get("meeting_transcripts", []):
        art_id = mt["id"]
        mt_nid = f"meeting:{art_id}"
        doc_type = mt.get("document_type", "")
        add_entity(
            mt_nid,
            "Meeting",
            f"Meeting {art_id} ({doc_type})",
            properties={
                "date": mt.get("date", ""),
                "document_type": doc_type,
                "artifact_id": art_id,
            },
            aliases=[art_id],
        )
        participants = mt.get("participants") or []
        matching_docs = docs_by_type.get(doc_type, [])
        for p_eid in participants:
            if EID_RE.search(str(p_eid)):
                p_nid = ensure_person(EID_RE.search(str(p_eid)).group(0))
                add_rel(p_nid, "ATTENDED", mt_nid, art_id, {"date": mt.get("date", "")})
                add_rel(p_nid, "WORKS_ON", prod_id, art_id)
                for md in matching_docs:
                    add_rel(p_nid, "REVIEWED", f"document:{md['id']}", art_id, {"source": "meeting_participant"})
        for md in matching_docs:
            add_rel(f"document:{md['id']}", "DISCUSSED_IN", mt_nid, art_id)

    # Link non-revert internal PRs to sprint-review meeting feature/task context
    sprint_meetings = [
        mt
        for mt in product_data.get("meeting_transcripts", [])
        if mt.get("document_type") == "product-planning" or "product_dev" in mt.get("id", "").lower()
    ]
    if sprint_meetings:
        prod_low = product_name.lower()
        sprint_lines: list[tuple[str, bool, list[str]]] = []
        for mt in sprint_meetings:
            lines = [ln.strip() for ln in (mt.get("transcript") or "").splitlines() if ln.strip()]
            is_kickoff = mt["id"].endswith("_1")
            sprint_lines.append((mt["id"], is_kickoff, lines))

        task_markers = (
            "task",
            "feature",
            "assigned",
            "responsible",
            "pr titled",
            "pr is",
            "moving on",
            "first up",
            "next,",
            "finally,",
            "lastly,",
            "taking over",
        )
        for pr_nid in internal_pr_by_num.values():
            pr_ent = entities.get(pr_nid)
            if not pr_ent:
                continue
            pr_props = pr_ent["properties"]
            if pr_props.get("is_revert"):
                continue
            pr_title = (pr_props.get("title") or "").strip()
            pr_title_low = pr_title.lower()
            if pr_title_low.startswith(("fix ", "fix:", "resolve ")):
                continue
            raw_toks = re.findall(r"[a-z0-9]+", pr_title_low)
            toks = [w for w in raw_toks if len(w) >= 3 and w not in _PR_TITLE_STOP and w != prod_low]
            if not toks:
                toks = [w for w in raw_toks if len(w) >= 3 and w != prod_low]
            if not toks:
                continue

            scored: list[tuple[float, str, str]] = []
            for mt_id, is_kickoff, lines in sprint_lines:
                best_mt_score = 0.0
                best_mt_ctx = ""
                for idx, ln in enumerate(lines):
                    ll = ln.lower()
                    if pr_title_low and pr_title_low in ll:
                        sc = 100.0
                    else:
                        hits = sum(1 for w in toks if w in ll)
                        min_hits = 1 if len(toks) == 1 else 2
                        overlap = hits / len(toks)
                        if hits < min_hits or overlap < 0.5:
                            continue
                        sc = hits * 3.0 + overlap * 10.0
                    if any(mk in ll for mk in task_markers):
                        sc += 4.0
                    if not is_kickoff:
                        sc += 1.5
                    if sc > best_mt_score:
                        best_mt_score = sc
                        after_colon = ll.split(":", 1)[1].strip() if ":" in ll else ll
                        needs_prev = idx > 0 and (
                            after_colon.startswith(
                                ("yes", "sure", "great", "right", "got it", "i confirm", "absolutely", "perfect", "excellent")
                            )
                            or any(
                                p in ll
                                for p in (
                                    "for this task",
                                    "this one",
                                    "pr titled",
                                    "the pr is",
                                    "handling the pr",
                                )
                            )
                        )
                        best_mt_ctx = f"{lines[idx - 1]} {ln}" if needs_prev else ln
                if best_mt_score > 0.0:
                    scored.append((best_mt_score, mt_id, best_mt_ctx))

            if scored:
                scored.sort(key=lambda x: (-x[0], x[1]))
                top_hits = scored[:2]
                ctx_snippets = [ctx[:280] for _, _, ctx in top_hits]
                pr_props["meeting_context"] = " | ".join(ctx_snippets)[:600]
                for _, mt_id, _ in top_hits:
                    mt_nid = f"meeting:{mt_id}"
                    if mt_nid in entities:
                        add_rel(pr_nid, "DISCUSSED_IN", mt_nid, mt_id)

    for mc in product_data.get("meeting_chats", []):
        art_id = mc["id"]
        text = mc.get("text", "") or ""
        for link in DOC_LINK_RE.findall(text):
            doc_nid = docs_by_link.get(link.lower())
            if doc_nid:
                parent_mt = f"meeting:{art_id.removesuffix('_chat')}"
                if parent_mt in entities:
                    add_rel(doc_nid, "DISCUSSED_IN", parent_mt, art_id)

    # 5. URLs
    for url_item in product_data.get("urls", []):
        art_id = url_item["id"]
        link = url_item.get("link", "")
        url_nid = f"url:{art_id}"
        cat = "internal_demo" if "sf-internal.slack.com" in link else "external_url"
        add_entity(
            url_nid,
            "URL",
            link or art_id,
            properties={
                "link": link,
                "description": (url_item.get("description") or "")[:300],
                "category": cat,
                "artifact_id": art_id,
            },
            aliases=[link, art_id] if link else [art_id],
        )

    # 6. Slack Channels: Bugs, Dated BugEvents, Customer/Company links, Doc links, PR links
    slack_by_channel: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for msg in product_data.get("slack", []):
        ch_name = (msg.get("Channel") or {}).get("name", "general")
        slack_by_channel[ch_name].append(msg)

    for ch_name, msgs in slack_by_channel.items():
        # Sort chronologically inside channel
        msgs.sort(key=lambda m: ((m.get("Message") or {}).get("User") or {}).get("timestamp", ""))
        is_bug_channel = ch_name.lower().startswith("bug-")
        is_planning_channel = ch_name.lower().startswith("planning-")
        is_develop_channel = ch_name.lower().startswith("develop-")
        current_bug_nid: str | None = None
        channel_bugs: dict[str, set[str]] = {}
        current_doc_nid: str | None = None
        current_doc_date: str = ""
        event_counter = 0

        for msg in msgs:
            art_id = msg.get("id", "")
            user_obj = (msg.get("Message") or {}).get("User") or {}
            sender_raw = str(user_obj.get("userId", "")).strip().strip("'" + '"')
            text = user_obj.get("text", "") or ""
            ts = user_obj.get("timestamp", "")

            sender_nid: str | None = None
            if EID_RE.fullmatch(sender_raw):
                sender_nid = ensure_person(sender_raw)
                add_rel(sender_nid, "WORKS_ON", prod_id, art_id)

            # Link customers -> companies whenever CUST-XXXX appears
            cust_ids = CUST_RE.findall(text)
            for cid in cust_ids:
                cinfo = customers_by_id.get(cid, {})
                cname = cinfo.get("name", cid)
                company_name = cinfo.get("company", "Unknown")
                c_nid = f"customer:{cid.lower()}"
                comp_nid = f"company:{_slug(company_name)}"
                add_entity(
                    c_nid,
                    "Customer",
                    f"{cname} ({cid})",
                    properties={"customer_id": cid, "company": company_name, "role": cinfo.get("role", "")},
                    aliases=[cid, cname],
                )
                add_entity(comp_nid, "Company", company_name, aliases=[company_name])
                add_rel(c_nid, "BELONGS_TO", comp_nid, art_id)

            # Doc links shared in Slack (authors & reviewers, plus same-thread planning review replies)
            found_doc_links = DOC_LINK_RE.findall(text)
            for dlink in found_doc_links:
                doc_nid = docs_by_link.get(dlink.lower())
                if doc_nid:
                    current_doc_nid = doc_nid
                    current_doc_date = ts[:10]
                    doc_author_nid = None
                    for (s_id, r_t, d_id) in relations:
                        if r_t == "AUTHORED" and d_id == doc_nid:
                            doc_author_nid = s_id
                            break
                    if sender_nid and sender_nid != doc_author_nid:
                        add_rel(sender_nid, "REVIEWED", doc_nid, art_id, {"channel": ch_name, "ts": ts})
                    for m_eid in set(EID_RE.findall(text)):
                        p_nid = ensure_person(m_eid)
                        add_rel(p_nid, "REVIEWED", doc_nid, art_id, {"channel": ch_name, "ts": ts})
            if is_planning_channel and current_doc_nid and not found_doc_links and sender_nid and ts[:10] == current_doc_date:
                add_rel(sender_nid, "REVIEWED", current_doc_nid, art_id, {"channel": ch_name, "ts": ts, "source": "planning_thread"})

            # PR hold-off / close and revert-reason signals inside develop-* channels
            if is_develop_channel:
                mentioned_pr_nids: set[str] = set()
                for m_num in PR_NUM_MENTION_RE.findall(text):
                    nid = internal_pr_by_num.get(int(m_num))
                    if nid:
                        mentioned_pr_nids.add(nid)
                for plink in PR_LINK_RE.findall(text):
                    nid = pr_by_link.get(plink)
                    if nid:
                        mentioned_pr_nids.add(nid)
                for p_nid in mentioned_pr_nids:
                    p_props = entities[p_nid]["properties"]
                    if (
                        not p_props.get("is_revert")
                        and p_props.get("approved")
                        and p_props.get("state") == "open"
                        and not p_props.get("merged")
                        and not p_props.get("was_reverted")
                        and HOLD_OFF_RE.search(text)
                    ):
                        p_props["needs_close"] = True
                        srcs = list(p_props.get("needs_close_srcs") or [])
                        if art_id and art_id not in srcs:
                            srcs.append(art_id)
                        p_props["needs_close_srcs"] = srcs
                    if p_props.get("was_reverted") and not p_props.get("revert_reason"):
                        rr = _classify_revert_reason(text)
                        if rr:
                            p_props["revert_reason"] = rr

            # Bug lifecycle extraction inside bug-* channels (skip external OSS reference mentions)
            if is_bug_channel:
                is_external_ref = bool(EXTERNAL_REF_BUG_RE.search(text)) or (bool(ALL_PR_LINK_RE.search(text)) and not bool(PR_LINK_RE.search(text)))
                title_match = None if is_external_ref else BUG_TITLE_RE.search(text)
                if title_match:
                    bug_title = title_match.group(1).strip()
                    comp_match = COMPONENT_RE.search(text)
                    comp_name = comp_match.group(1).strip() if comp_match else ""
                    current_bug_nid = f"bug:{_slug(ch_name)}:{_slug(bug_title)}"
                    channel_bugs[current_bug_nid] = {
                        w
                        for w in re.findall(r"[a-z0-9]+", bug_title.lower())
                        if len(w) >= 4 and w not in _PR_TITLE_STOP
                    }
                    add_entity(
                        current_bug_nid,
                        "Bug",
                        bug_title,
                        properties={
                            "channel": ch_name,
                            "component": comp_name,
                            "status": "open",
                            "reopened": False,
                            "dismissed": False,
                            "artifact_id": art_id,
                            "reported_at": ts,
                        },
                        aliases=[bug_title, comp_name] if comp_name else [bug_title],
                    )
                    for mentioned_eid in set(EID_RE.findall(text)):
                        if f"person:{mentioned_eid}" != sender_nid:
                            a_nid = ensure_person(mentioned_eid)
                            add_rel(current_bug_nid, "ASSIGNED_TO", a_nid, art_id)
                    event_counter += 1
                    ev_nid = f"bugevent:{_slug(ch_name)}:{event_counter}:reported"
                    add_entity(
                        ev_nid,
                        "BugEvent",
                        f"REPORTED {bug_title[:40]} @ {ts}",
                        properties={"event_type": "REPORTED", "timestamp": ts, "artifact_id": art_id, "text": text[:240]},
                    )
                    add_rel(current_bug_nid, "HAS_EVENT", ev_nid, art_id)
                    if sender_nid:
                        add_rel(current_bug_nid, "REPORTED_BY", sender_nid, art_id)

                if current_bug_nid and not is_external_ref:
                    pr_links_in_msg = PR_LINK_RE.findall(text)
                    target_bug_nid = current_bug_nid
                    if not title_match and channel_bugs and (
                        "bug about " in text.lower()
                        or "issue about " in text.lower()
                        or "bug titled " in text.lower()
                    ):
                        hay_low = text.lower()
                        best_bid = None
                        best_ratio = 0.0
                        for cand_bid, cand_toks in channel_bugs.items():
                            if not cand_toks:
                                continue
                            hits = sum(1 for w in cand_toks if w in hay_low)
                            ratio = hits / len(cand_toks)
                            if hits >= 2 and ratio >= 0.5 and ratio > best_ratio:
                                best_ratio = ratio
                                best_bid = cand_bid
                        if best_bid:
                            target_bug_nid = best_bid

                    for cid in cust_ids:
                        cinfo = customers_by_id.get(cid, {})
                        company_name = cinfo.get("company", "Unknown")
                        add_rel(target_bug_nid, "IMPACTS", f"customer:{cid.lower()}", art_id)
                        add_rel(target_bug_nid, "IMPACTS", f"company:{_slug(company_name)}", art_id)

                    for plink in pr_links_in_msg:
                        pr_nid = pr_by_link.get(plink)
                        if pr_nid:
                            add_rel(pr_nid, "FIXES", target_bug_nid, art_id, {"ts": ts})

                    if DISMISS_RE.search(text):
                        entities[target_bug_nid]["properties"]["dismissed"] = True
                        entities[target_bug_nid]["properties"]["status"] = "dismissed"
                        event_counter += 1
                        ev_nid = f"bugevent:{_slug(ch_name)}:{event_counter}:dismissed"
                        add_entity(
                            ev_nid,
                            "BugEvent",
                            f"DISMISSED @ {ts}",
                            properties={"event_type": "DISMISSED", "timestamp": ts, "artifact_id": art_id, "text": text[:240]},
                        )
                        add_rel(target_bug_nid, "HAS_EVENT", ev_nid, art_id)

                    if pr_links_in_msg or RESOLVE_RE.search(text):
                        event_counter += 1
                        ev_nid = f"bugevent:{_slug(ch_name)}:{event_counter}:resolved"
                        add_entity(
                            ev_nid,
                            "BugEvent",
                            f"RESOLVED @ {ts}",
                            properties={
                                "event_type": "RESOLVED",
                                "timestamp": ts,
                                "artifact_id": art_id,
                                "fix_pr_links": pr_links_in_msg,
                                "text": text[:240],
                            },
                        )
                        add_rel(target_bug_nid, "HAS_EVENT", ev_nid, art_id)
                        if not entities[target_bug_nid]["properties"].get("reopened"):
                            entities[target_bug_nid]["properties"]["status"] = "resolved"

                    if REOPEN_RE.search(text):
                        entities[target_bug_nid]["properties"]["reopened"] = True
                        entities[target_bug_nid]["properties"]["status"] = "reopened"
                        event_counter += 1
                        ev_nid = f"bugevent:{_slug(ch_name)}:{event_counter}:reopened"
                        add_entity(
                            ev_nid,
                            "BugEvent",
                            f"REOPENED @ {ts}",
                            properties={"event_type": "REOPENED", "timestamp": ts, "artifact_id": art_id, "text": text[:240]},
                        )
                        add_rel(target_bug_nid, "HAS_EVENT", ev_nid, art_id)

    return {
        "product": product_name,
        "namespace": product_namespace(product_name),
        "entities": list(entities.values()),
        "relations": list(relations.values()),
        "doc_version_texts": doc_version_texts,
    }


async def ingest_product(product_name: str, data_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Ingest one HERB product into HydraDB via SelfGraph."""
    settings = get_settings()
    metadata = load_metadata(data_dir)
    product_data = load_product(product_name, data_dir)

    t0 = time.perf_counter()
    payload = extract_product_graph_payload(product_name, product_data, metadata)
    schema = build_enterprise_schema()

    store = HydraDBStore(settings.hydradb_uri, auth=settings.hydradb_token)
    async with SelfGraph(
        store=store,
        namespace=payload["namespace"],
        schema=schema,
        schema_mode="warn",
        contradiction="supersede",
    ) as graph:
        res = await graph.insert.facts(
            {"entities": payload["entities"], "relations": payload["relations"]},
            source_id=f"herb:{product_name}",
        )
        # Ingest versioned document text streams with replace_source=True for bitemporal diffing
        superseded_count = 0
        prod_nid = f"product:{product_name.lower()}"
        for dv in payload["doc_version_texts"]:
            tv_res = await graph.insert.text(
                dv["text"],
                source_id=dv["source_id"],
                event_time=dv["event_time"],
                replace_source=dv["replace_source"],
                facts={
                    "entities": [],
                    "relations": [
                        {
                            "from_entity": prod_nid,
                            "type": "CURRENT_VERSION",
                            "to_entity": dv["doc_nid"],
                            "properties": {"src": [dv["doc_id"]], "doc_type": dv["doc_type"]},
                        }
                    ],
                },
            )
            if tv_res.source_diff and tv_res.source_diff.retired:
                superseded_count += len(tv_res.source_diff.retired)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "product": product_name,
        "namespace": payload["namespace"],
        "entities_written": len(res.entities),
        "relations_written": len(res.relations),
        "temporal_doc_versions": len(payload["doc_version_texts"]),
        "retired_temporal_edges": superseded_count,
        "warnings": len(res.warnings),
        "elapsed_ms": round(elapsed_ms, 1),
    }


async def ingest_split(split: str, data_dir: Path = DATA_DIR, products_override: list[str] | None = None) -> list[dict[str, Any]]:
    products = products_override if products_override else resolve_split(split, data_dir)
    results = []
    for p in products:
        stats = await ingest_product(p, data_dir)
        print(
            f"[ingest] {stats['product']:18s} ns={stats['namespace']:24s} "
            f"entities={stats['entities_written']:4d} rels={stats['relations_written']:4d} "
            f"retired={stats['retired_temporal_edges']:2d} time={stats['elapsed_ms']:7.1f}ms"
        )
        results.append(stats)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Salesforce/HERB into HydraDB via SelfGraph")
    parser.add_argument("--split", default="dev", help="dev | held_out | all | <ProductName>")
    parser.add_argument("--products", default="", help="Comma-separated product list overriding --split")
    args = parser.parse_args()
    prods = [p.strip() for p in args.products.split(",") if p.strip()] or None
    asyncio.run(ingest_split(args.split, products_override=prods))


if __name__ == "__main__":
    main()
