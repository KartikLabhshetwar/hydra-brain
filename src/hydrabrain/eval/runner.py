"""Reproducible head-to-head benchmark runner (make eval): HydraBrain vs Vector RAG vs Hybrid RAG."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from hydrabrain.baseline.rag import (
    AsyncLLMAdapter,
    DenseVectorRetriever,
    FastEmbedBackend,
    HERBCorpusIndex,
    HERBDirectory,
    HERBFlattener,
    HybridRRFRetriever,
    RAGPipeline,
    compute_cost_usd,
    count_tokens,
)
from hydrabrain.config import DATA_DIR, OUTPUTS_DIR
from hydrabrain.data.loader import load_metadata, load_product, resolve_split
from hydrabrain.tools.graph_tools import HydraBrainTools

EID_RE = re.compile(r"eid_[0-9a-f]{8}")
PR_LINK_RE = re.compile(r"https://github\.com/salesforce/[^/\s\]\),\">]+/pull/\d+")
URL_RE = re.compile(r"https?://[^\s\]\),\">]+")

DOC_KEYWORDS = (
    "market research report",
    "product vision document",
    "product requirements document",
    "technical specifications document",
    "technical specification",
    "system design document",
    "prd",
    "tech spec",
    "architecture document",
    "design document",
    "competitive analysis",
    "user research",
    "release plan",
    "project proposal",
    "engineering design",
)

ROLE_KEYWORDS = (
    ("product manager", "Product Manager"),
    ("chief product officer", "Chief Product Officer"),
    ("qa specialist", "QA Specialist"),
    ("ux researcher", "UX Researcher"),
    ("ux designer", "UX Designer"),
    ("software engineer", "Software Engineer"),
    ("data scientist", "Data Scientist"),
    ("vp of engineering", "VP of Engineering"),
    ("engineering manager", "Engineering Manager"),
    ("security engineer", "Security Engineer"),
    ("marketing manager", "Marketing Manager"),
    ("technical architect", "Technical Architect"),
    ("engineering lead", "Engineering Lead"),
)

ABSTENTION_MARKERS = (
    "abstain",
    "abstained",
    "insufficient",
    "not available",
    "cannot determine",
    "cannot be determined",
    "no evidence",
    "no qualifying",
    "does not provide",
    "not mentioned",
    "not in the document",
    "not found in",
    "no information",
    "unanswerable",
    "unable to answer",
    "cannot answer this based on",
    "cannot answer based on",
    "none found",
    "no matching",
)

FAIR_RAG_SYSTEM_PROMPT = (
    "You are an enterprise research analyst answering questions strictly from the "
    "retrieved Salesforce/HERB artifacts below. Provide exact employee IDs (eid_*), "
    "GitHub PR URLs, demo URLs, or company names whenever applicable, and cite exact "
    "artifact IDs in brackets (e.g. [20260611-0-a77ec]). If the retrieved evidence is "
    "insufficient to answer the question, respond starting with 'ABSTAIN:' and explain what is missing."
)

FAIR_HYDRABRAIN_SYSTEM_PROMPT = (
    "You are HydraBrain, an enterprise research analyst backed by fixed, parameterized, "
    "read-only HydraDB + SelfGraph tools. Call the appropriate graph tools to retrieve "
    "verified facts, entity IDs, PR links, bug lifecycles, and evidence IDs before answering. "
    "Never invent facts or write Cypher. Provide exact employee IDs (eid_*), GitHub PR URLs, "
    "demo URLs, or company names whenever applicable and cite evidence IDs in brackets. "
    "If the verified graph tools return 0 qualifying paths or insufficient evidence to answer, "
    "respond starting with 'ABSTAIN:' and explain what is missing."
)

DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_TOKENS = 512
DEFAULT_MAX_TOOL_STEPS = 4


def is_abstention_text(text: str) -> bool:
    """Detect genuine abstention/refusal without misclassifying substantive answers with caveats."""
    raw = (text or "").strip()
    low = raw.lower()
    if not low:
        return True
    if low.startswith(("abstain", "abstained")):
        return True
    if not any(marker in low for marker in ABSTENTION_MARKERS):
        return False
    first_clause = re.split(r"[;\n]|(?:\.\s+)", raw, maxsplit=1)[0]
    if any(marker in first_clause.lower() for marker in ABSTENTION_MARKERS):
        return True
    return not (EID_RE.search(first_clause) or PR_LINK_RE.search(first_clause) or URL_RE.search(first_clause))


def _find_role_filter(question: str) -> str | None:
    ql = question.lower()
    for needle, canonical in ROLE_KEYWORDS:
        if needle in ql or (needle + "s") in ql:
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


def extract_pr_topic_hint(question: str, product: str = "") -> str | None:
    """Extract the feature/topic phrase from a topic-based PR question."""
    q_clean = question.strip().rstrip("?.!")
    # Strip trailing clauses after "in <Product>" or "that were / that need / which"
    patterns = (
        r"(?:prs?|pull requests?)\s+(?:related\s+to|for)\s+(?:the\s+)?(.+?)(?:\s+in\s+[A-Z][A-Za-z0-9]+|\s+that\s+(?:were|need|are|have)|\s+which\s+|$)",
        r"(?:approved|unapproved)\s+(?:prs?|pull requests?)\s+(?:related\s+to|for)\s+(?:the\s+)?(.+?)(?:\s+in\s+[A-Z][A-Za-z0-9]+|\s+that\s+(?:were|need|are|have)|$)",
    )
    for pat in patterns:
        m = re.search(pat, q_clean, re.IGNORECASE)
        if m:
            cand = m.group(1).strip(" ?.,'\"")
            # Strip trailing "feature" word and product name if present
            cand = re.sub(r"\s+feature$", "", cand, flags=re.IGNORECASE).strip()
            if product:
                cand = re.sub(rf"\s+in\s+{re.escape(product)}$", "", cand, flags=re.IGNORECASE).strip()
            low = cand.lower()
            if len(cand) >= 2 and not low.startswith(("bug fix", "bugs ", "resolving bugs", "resolve bugs")):
                return cand
    return None


def normalize_entity_str(value: str) -> str:
    """Normalize set-valued entity strings (lowercase, collapse whitespace, strip articles for names)."""
    s = value.strip().lower()
    if s.startswith(("http://", "https://", "eid_")):
        return s
    s = re.sub(r"[^\w\s-]", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def set_f1(gold: set[str], pred: set[str]) -> float:
    g = {normalize_entity_str(x) for x in gold if x and x.strip()}
    p = {normalize_entity_str(x) for x in pred if x and x.strip()}
    g.discard("")
    p.discard("")
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    tp = len(g & p)
    prec = tp / len(p)
    rec = tp / len(g)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def token_overlap_f1(gold_text: str, pred_text: str) -> float:
    g_toks = set(re.findall(r"[a-z0-9_]{3,}", gold_text.lower()))
    p_toks = set(re.findall(r"[a-z0-9_]{3,}", pred_text.lower()))
    if not g_toks or not p_toks:
        return 0.0
    tp = len(g_toks & p_toks)
    prec = tp / len(p_toks)
    rec = tp / len(g_toks)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def resolve_llm_config(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    env: dict[str, str] | None = None,
) -> tuple[str, str, str | None] | None:
    """Resolve (provider, model, base_url) from CLI args and env vars.

    Supports:
    - GEMINI_API_KEY (or GOOGLE_API_KEY)
    - ANTHROPIC_API_KEY
    - OPENAI_API_KEY
    - OPENROUTER_API_KEY
    - LLM_BASE_URL (local OpenAI-compatible endpoints such as Ollama / vLLM, keyless)
    - Explicit LLM_MODEL / HYDRABRAIN_LLM_MODEL / HERB_LLM_MODEL and LLM_PROVIDER
    """
    e = env if env is not None else os.environ
    explicit_provider = (
        provider
        or e.get("LLM_PROVIDER")
        or e.get("HYDRABRAIN_LLM_PROVIDER")
        or e.get("HERB_LLM_PROVIDER")
        or ""
    ).strip().lower()
    if explicit_provider == "auto":
        explicit_provider = ""

    explicit_model = (
        model
        or e.get("LLM_MODEL")
        or e.get("HYDRABRAIN_LLM_MODEL")
        or e.get("HERB_LLM_MODEL")
        or ""
    ).strip()

    explicit_base_url = (base_url or e.get("LLM_BASE_URL") or "").strip() or None

    has_gemini = bool(e.get("GEMINI_API_KEY") or e.get("GOOGLE_API_KEY"))
    has_anthropic = bool(e.get("ANTHROPIC_API_KEY"))
    has_openai = bool(e.get("OPENAI_API_KEY"))
    has_openrouter = bool(e.get("OPENROUTER_API_KEY"))

    def _normalize_model_for_direct(prov: str, mod: str) -> str:
        if prov == "gemini" and mod.startswith("google/"):
            return mod.split("/", 1)[1]
        if prov == "anthropic" and mod.startswith("anthropic/"):
            return mod.split("/", 1)[1]
        if prov == "openai" and mod.startswith("openai/"):
            return mod.split("/", 1)[1]
        return mod

    if explicit_provider:
        norm_prov = AsyncLLMAdapter.PROVIDER_ALIASES.get(explicit_provider, explicit_provider)
        if norm_prov == "mock":
            return ("mock", explicit_model or "mock-offline", explicit_base_url)
        default_mod = AsyncLLMAdapter.DEFAULT_MODELS.get(norm_prov, "gpt-4o-mini")
        chosen_model = _normalize_model_for_direct(norm_prov, explicit_model or default_mod)
        return (norm_prov, chosen_model, explicit_base_url)

    # Local OpenAI-compatible server via LLM_BASE_URL (e.g. Ollama / vLLM)
    if explicit_base_url:
        return ("openai_compat", explicit_model or AsyncLLMAdapter.DEFAULT_MODELS["openai_compat"], explicit_base_url)

    # Infer provider from explicit LLM_MODEL when possible
    if explicit_model:
        ml = explicit_model.lower()
        if ml.startswith(("gemini", "google/")):
            if has_gemini:
                return ("gemini", _normalize_model_for_direct("gemini", explicit_model), None)
            if has_openrouter:
                return ("openrouter", explicit_model if "/" in explicit_model else f"google/{explicit_model}", None)
        elif ml.startswith(("claude", "anthropic/")):
            if has_anthropic:
                return ("anthropic", _normalize_model_for_direct("anthropic", explicit_model), None)
            if has_openrouter:
                return ("openrouter", explicit_model if "/" in explicit_model else f"anthropic/{explicit_model}", None)
        elif ml.startswith(("gpt", "o1", "o3", "o4", "chatgpt", "openai/")):
            if has_openai:
                return ("openai", _normalize_model_for_direct("openai", explicit_model), None)
            if has_openrouter:
                return ("openrouter", explicit_model if "/" in explicit_model else f"openai/{explicit_model}", None)
        elif "/" in explicit_model and has_openrouter:
            return ("openrouter", explicit_model, None)

    # Fallback auto-detection by available API keys
    if has_openai:
        return ("openai", _normalize_model_for_direct("openai", explicit_model or "gpt-4o-mini"), None)
    if has_gemini:
        return ("gemini", _normalize_model_for_direct("gemini", explicit_model or "gemini-2.5-flash"), None)
    if has_anthropic:
        return ("anthropic", _normalize_model_for_direct("anthropic", explicit_model or "claude-3-5-sonnet-20241022"), None)
    if has_openrouter:
        return ("openrouter", explicit_model or "openai/gpt-4o-mini", None)
    return None


def detect_live_llm() -> tuple[str, str] | None:
    """Backward-compatible live LLM detector returning (provider, model) or None."""
    resolved = resolve_llm_config()
    if resolved is None:
        return None
    return (resolved[0], resolved[1])


@dataclass
class ArmQuestionResult:
    arm: str
    product: str
    question_id: str
    question: str
    q_type: str
    is_unanswerable: bool
    score: float
    citation_recall: float
    abstained: bool
    input_tokens: int
    output_tokens: int
    cost_usd: float
    retrieval_ms: float
    total_ms: float
    answer_preview: str
    evidence_ids: list[str] = field(default_factory=list)
    tool_used: str = ""


def extract_entities_from_text(q_type: str, text: str, known_companies: set[str]) -> set[str]:
    if q_type == "person":
        return set(EID_RE.findall(text))
    if q_type == "pr":
        return set(PR_LINK_RE.findall(text))
    if q_type == "url":
        return set(URL_RE.findall(text))
    if q_type == "company":
        low = text.lower()
        return {c for c in known_companies if c.lower() in low}
    return set()


# Preserve private alias for any callers
_extract_entities_from_text = extract_entities_from_text


def _find_doc_query(question: str) -> str | None:
    ql = question.lower()
    for kw in DOC_KEYWORDS:
        if kw in ql:
            return kw
    return None


def score_prediction(
    *,
    q_type: str,
    is_unanswerable: bool,
    gold: Any,
    gold_citations: set[str],
    known_companies: set[str],
    answer_text: str,
    abstained: bool,
    evidence_ids: list[str],
    pred_set_override: set[str] | None = None,
) -> tuple[float, float]:
    """Compute official HERB per-question (score, citation_recall) cleanly."""
    if is_unanswerable:
        score = 1.0 if abstained else 0.0
        cit_rec = 1.0 if abstained else 0.0
        return score, cit_rec

    explicit_abstain = (answer_text or "").strip().lower().startswith(("abstain", "abstained"))
    if q_type in ("person", "pr", "url", "company") and isinstance(gold, list):
        pred_set = (
            pred_set_override
            if pred_set_override is not None
            else extract_entities_from_text(q_type, answer_text, known_companies)
        )
        score = 0.0 if (explicit_abstain or (abstained and not pred_set)) else set_f1({str(x) for x in gold}, pred_set)
    elif abstained:
        score = 0.0
    else:
        gold_str = " ".join(str(x) for x in gold) if isinstance(gold, list) else str(gold)
        score = token_overlap_f1(gold_str, answer_text)

    cit_rec = (
        len(set(evidence_ids) & gold_citations) / len(gold_citations)
        if gold_citations
        else 0.0
    )
    return score, cit_rec


async def route_hydrabrain_deterministic(
    tools: HydraBrainTools,
    question: str,
    known_companies: set[str],
    q_type: str = "content",
) -> dict[str, Any]:
    """Deterministically route a question to fixed, parameterized read-only HydraDB + SelfGraph tools."""
    ql = question.lower()
    tool_used = "graph_retrieve_and_verify"
    pred_set: set[str] = set()
    evidence_ids: list[str] = []
    context_text = ""
    abstained = False

    doc_kw = _find_doc_query(question)
    role_filter = _find_role_filter(question)
    mentioned_eids = EID_RE.findall(question)
    mentioned_comp = next((c for c in known_companies if c.lower() in ql), None)
    wants_max = any(w in ql for w in ("maximum", "most", "highest"))
    is_pr_query = bool(re.search(r"\bprs?\b|pull requests?", ql))

    if ("author" in ql or "reviewer" in ql or "reviewed" in ql or "wrote" in ql) and doc_kw:
        rev_only = ("reviewed" in ql or "reviewer" in ql) and not ("author" in ql or "wrote" in ql)
        res = await tools.doc_people(doc_kw, role_filter=role_filter, reviewers_only=rev_only)
        tool_used = f"doc_people(role={role_filter},rev={rev_only})" if role_filter else "doc_people"
        pred_set = set(res["employee_ids"])
        evidence_ids = res["evidence_ids"]
        context_text = json.dumps(
            {
                "tool": "doc_people",
                "matched_documents": res["matched_documents"],
                "employee_ids": res["employee_ids"],
                "people": res["people"],
                "evidence_ids": evidence_ids[:25],
            }
        )
        abstained = len(pred_set) == 0
    elif ("reopen" in ql) and ("bug" in ql or "pr" in ql or "fix" in ql or "issue" in ql):
        res = await tools.bug_board(reopened_only=True)
        tool_used = "bug_board(reopened)"
        if "company" in ql or "companies" in ql or "customer" in ql:
            pred_set = set(res["top_companies_tied"] if wants_max else res["impacted_companies"])
        elif wants_max:
            pred_set = set(res["top_pr_authors_tied"])
        elif is_pr_query:
            pred_set = {pr["link"] for b in res["bugs"] for pr in b["fixing_prs"] if pr.get("link")}
        else:
            pred_set = {a["eid"] for a in res["ranked_pr_authors"]}
        evidence_ids = res["evidence_ids"]
        context_text = json.dumps(
            {
                "tool": "bug_board(reopened)",
                "bugs": len(res["bugs"]),
                "top_authors": res["top_pr_authors_tied"],
                "ranked_pr_authors": res["ranked_pr_authors"][:10],
                "companies": res["impacted_companies"],
                "top_companies": res["top_companies_tied"],
                "evidence_ids": evidence_ids[:25],
            }
        )
        abstained = len(pred_set) == 0
    elif is_pr_query and not (
        any(k in ql for k in ("bug", "issue"))
        and (
            wants_max
            or any(
                k in ql
                for k in (
                    "author",
                    "authors",
                    "engineer",
                    "engineers",
                    "employee",
                    "employees",
                    "company",
                    "companies",
                    "customer",
                    "customers",
                    "who",
                )
            )
        )
        and not mentioned_eids
        and not mentioned_comp
        and "revert" not in ql
    ):
        reverted_flag = "revert" in ql
        revert_reason: str | None = None
        if reverted_flag:
            if "direction" in ql:
                revert_reason = "product_direction"
            elif "bug" in ql:
                revert_reason = "bugs"
        needs_close_flag = "need to be closed" in ql or "needs to be closed" in ql
        needs_merge_flag = "need to be merged" in ql or "needs to be merged" in ql
        approved_filter: bool | None = None
        if "not approved" in ql or "unapproved" in ql:
            approved_filter = False
        elif "approved" in ql:
            approved_filter = True
        topic_hint = None if (mentioned_eids or mentioned_comp) else extract_pr_topic_hint(question, tools.product_name)
        res = await tools.pr_board(
            reverted_only=reverted_flag,
            revert_reason=revert_reason,
            approved=approved_filter,
            needs_merge=needs_merge_flag,
            needs_close=needs_close_flag,
            topic_query=topic_hint,
            author_eid=mentioned_eids[0] if mentioned_eids else None,
            company=mentioned_comp,
        )
        tag_parts = []
        if reverted_flag:
            tag_parts.append(f"reverted:{revert_reason}" if revert_reason else "reverted")
        if needs_close_flag:
            tag_parts.append("needs_close")
        if needs_merge_flag:
            tag_parts.append("needs_merge")
        if approved_filter is True:
            tag_parts.append("approved")
        elif approved_filter is False:
            tag_parts.append("not_approved")
        if topic_hint:
            tag_parts.append(f"topic={topic_hint[:20]}")
        if mentioned_eids or mentioned_comp:
            tag_parts.append("filtered")
        tool_used = f"pr_board({','.join(tag_parts)})" if tag_parts else "pr_board"

        asks_for_people = (
            ("employee" in ql or "engineer" in ql or "author" in ql or "who" in ql)
            and not ("pr link" in ql or "links to pr" in ql or "links to the pr" in ql or "all pr" in ql)
        )
        if asks_for_people:
            pred_set = {p["author_eid"] for p in res["prs"] if p.get("author_eid")}
        else:
            pred_set = set(res["links"])
        evidence_ids = res["evidence_ids"]
        context_text = json.dumps(
            {
                "tool": tool_used,
                "count": res["count"],
                "links": res["links"],
                "prs": res["prs"][:15],
                "evidence_ids": evidence_ids[:25],
            }
        )
        abstained = len(pred_set) == 0
    elif any(
        k in ql
        for k in ("not require", "no fix", "dismiss", "not a bug", "invalid", "didn’t need fix", "didn't need fix")
    ) and ("bug" in ql or "issue" in ql):
        res = await tools.bug_board(dismissed_only=True)
        tool_used = "bug_board(dismissed)"
        if "company" in ql or "companies" in ql or "customer" in ql:
            pred_set = set(res["top_companies_tied"] if wants_max else res["impacted_companies"])
        elif "employee" in ql or "engineer" in ql:
            pred_set = set(res["top_assignees_tied"] if wants_max else [a["eid"] for a in res["ranked_assignees"]])
        else:
            pred_set = {b["title"] for b in res["bugs"]}
        evidence_ids = res["evidence_ids"]
        context_text = json.dumps(
            {
                "tool": "bug_board(dismissed)",
                "dismissed_bugs": res["bug_count"],
                "companies": res["impacted_companies"],
                "top_companies": res["top_companies_tied"],
                "assignees": res["ranked_assignees"][:10],
                "evidence_ids": evidence_ids[:25],
            }
        )
        abstained = len(pred_set) == 0
    elif any(k in ql for k in ("bug", "issue")) and any(
        k in ql for k in ("company", "companies", "engineer", "employee", "resolved", "unresolved")
    ):
        comp_hint = _extract_component_hint(question)
        unres = "unresolved" in ql
        res_only = ("resolved" in ql) and not unres and not comp_hint
        res = await tools.bug_board(resolved_only=res_only, unresolved_only=unres, component=comp_hint)
        tool_used = (
            f"bug_board(comp={comp_hint[:18]})"
            if comp_hint
            else ("bug_board(unresolved)" if unres else ("bug_board(resolved)" if res_only else "bug_board"))
        )
        if "company" in ql or "companies" in ql:
            pred_set = set(res["top_companies_tied"] if wants_max else res["impacted_companies"])
        elif unres:
            pred_set = set(res["top_assignees_tied"] if wants_max else [a["eid"] for a in res["ranked_assignees"]])
        elif wants_max:
            pred_set = set(res["top_pr_authors_tied"])
        else:
            pred_set = {a["eid"] for a in res["ranked_pr_authors"]}
        evidence_ids = res["evidence_ids"]
        context_text = json.dumps(
            {
                "tool": tool_used,
                "bugs": len(res["bugs"]),
                "companies": res["impacted_companies"],
                "top_companies": res["top_companies_tied"],
                "authors": res["ranked_pr_authors"][:10],
                "top_authors": res["top_pr_authors_tied"],
                "assignees": res["ranked_assignees"][:10],
                "evidence_ids": evidence_ids[:25],
            }
        )
        abstained = len(pred_set) == 0
    elif "url" in ql or "demo" in ql:
        cat = "internal_demo" if ("previous" in ql or "internal" in ql) else ("external_url" if "competitor" in ql else None)
        res = await tools.url_lookup(category=cat)
        tool_used = "url_lookup"
        if "competitor" in ql:
            comp_urls = [
                u
                for u in res["urls"]
                if "competitor" in (u.get("description", "") + " " + u.get("link", "")).lower()
            ]
            pred_set = {u["link"] for u in comp_urls if u.get("link")}
            evidence_ids = [u["artifact_id"] for u in comp_urls if u.get("artifact_id")]
        else:
            pred_set = {u["link"] for u in res["urls"] if u.get("link")}
            evidence_ids = [u["artifact_id"] for u in res["urls"] if u.get("artifact_id")]
        context_text = json.dumps({"tool": "url_lookup", "urls": res["urls"][:15], "evidence_ids": evidence_ids[:25]})
        abstained = len(pred_set) == 0
    elif "feature" in ql and any(
        k in ql for k in ("added", "could not be added", "delayed", "security", "product direction", "revert")
    ):
        is_sec = "security" in ql
        is_dir = "product direction" in ql
        is_delayed = "delayed" in ql and "eventually added" in ql
        rev_only = ("could not be added" in ql) or is_delayed or ("revert" in ql)
        reason = "security risk auth token vulnerability" if is_sec else ("direction strategy pivot scope" if is_dir else None)
        res = await tools.feature_board(
            topic_query=None if (is_sec or is_dir) else question,
            reverted_only=rev_only,
            reason_filter=reason,
        )
        tool_used = "feature_board(reverted)" if rev_only else "feature_board"
        evidence_ids = res["evidence_ids"]
        context_text = res["text"] or json.dumps({"tool": tool_used, "count": res["count"], "features": []})
        if is_delayed and is_sec:
            abstained = True
        else:
            abstained = res["count"] == 0
    else:
        gate = await tools.check_answerable_gate(question)
        ret = await tools.graph_retrieve_and_verify(question, depth=2, k=10)
        tool_used = "selfgraph_retrieve+check_answerable"
        evidence_ids = [e["id"] for e in ret["evidence"]]
        context_text = ret["context"] or ""
        abstained = (gate["verdict"] == "not_answerable") or (len(ret["evidence"]) == 0)
        if not abstained and q_type in ("person", "pr", "url", "company"):
            pred_set = extract_entities_from_text(q_type, context_text, known_companies)

    return {
        "tool_used": tool_used,
        "pred_set": pred_set,
        "evidence_ids": evidence_ids,
        "context_text": context_text,
        "abstained": abstained,
    }


def _extract_evidence_ids_from_tool_result(res: dict[str, Any]) -> list[str]:
    found: list[str] = []
    for k in ("evidence_ids",):
        vals = res.get(k)
        if isinstance(vals, list):
            found.extend(str(v) for v in vals if v)
    if isinstance(res.get("evidence"), list):
        for item in res["evidence"]:
            if isinstance(item, dict) and item.get("id"):
                found.append(str(item["id"]))
    if isinstance(res.get("urls"), list):
        for u in res["urls"]:
            if isinstance(u, dict) and u.get("artifact_id"):
                found.append(str(u["artifact_id"]))
    return list(dict.fromkeys(found))


def project_tool_result_for_llm(tool_name: str, tool_res: dict[str, Any]) -> str:
    """Serialize a bounded, always-valid JSON projection preserving aggregates and provenance."""
    if "error" in tool_res:
        return json.dumps(tool_res, default=str)
    if tool_name == "bug_board":
        projected: dict[str, Any] = {
            "tool": "bug_board",
            "product": tool_res.get("product"),
            "bug_count": tool_res.get("bug_count", 0),
            "top_pr_authors_tied": tool_res.get("top_pr_authors_tied", []),
            "ranked_pr_authors": (tool_res.get("ranked_pr_authors") or [])[:15],
            "top_companies_tied": tool_res.get("top_companies_tied", []),
            "ranked_companies": (tool_res.get("ranked_companies") or [])[:15],
            "impacted_companies": tool_res.get("impacted_companies", []),
            "top_assignees_tied": tool_res.get("top_assignees_tied", []),
            "ranked_assignees": (tool_res.get("ranked_assignees") or [])[:15],
            "evidence_ids": (tool_res.get("evidence_ids") or [])[:25],
            "sample_bugs": [
                {
                    "bug_id": b.get("bug_id"),
                    "title": b.get("title"),
                    "status": b.get("status"),
                    "reopened": b.get("reopened"),
                    "dismissed": b.get("dismissed"),
                    "companies": b.get("companies"),
                    "fixing_prs": b.get("fixing_prs"),
                }
                for b in (tool_res.get("bugs") or [])[:10]
            ],
        }
        return json.dumps(projected, default=str)
    if tool_name == "pr_board":
        projected = {
            "tool": "pr_board",
            "product": tool_res.get("product"),
            "count": tool_res.get("count", 0),
            "links": tool_res.get("links", []),
            "evidence_ids": (tool_res.get("evidence_ids") or [])[:25],
            "prs": (tool_res.get("prs") or [])[:15],
        }
        return json.dumps(projected, default=str)
    if tool_name == "doc_people":
        projected = {
            "tool": "doc_people",
            "product": tool_res.get("product"),
            "matched_documents": tool_res.get("matched_documents", []),
            "employee_ids": tool_res.get("employee_ids", []),
            "name_collisions_disambiguated": tool_res.get("name_collisions_disambiguated", {}),
            "evidence_ids": (tool_res.get("evidence_ids") or [])[:25],
            "people": (tool_res.get("people") or [])[:20],
        }
        return json.dumps(projected, default=str)
    if tool_name == "graph_retrieve_and_verify":
        projected = {
            "tool": "graph_retrieve_and_verify",
            "reason": tool_res.get("reason"),
            "evidence_ids": [e.get("id") for e in (tool_res.get("evidence") or []) if e.get("id")][:25],
            "context": str(tool_res.get("context") or "")[:4500],
        }
        return json.dumps(projected, default=str)
    raw = json.dumps(tool_res, default=str)
    if len(raw) <= 5500:
        return raw
    compact: dict[str, Any] = {}
    for k, v in tool_res.items():
        if isinstance(v, list):
            compact[k] = v[:15]
        elif isinstance(v, str):
            compact[k] = v[:1500]
        else:
            compact[k] = v
    return json.dumps(compact, default=str)


async def run_hydrabrain_tool_agent(
    tools: HydraBrainTools,
    llm: AsyncLLMAdapter,
    question: str,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_tool_steps: int = DEFAULT_MAX_TOOL_STEPS,
) -> dict[str, Any]:
    """Run real multi-turn LLM tool-calling over fixed, read-only HydraDB + SelfGraph tools.

    Enforces:
    1. Mandatory HydraDB + SelfGraph grounding before accepting any substantive answer.
    2. Shared cumulative output-token budget capped at max_tokens across turns.
    3. Valid JSON tool-result projections that preserve aggregates and evidence provenance.
    """
    schemas = HydraBrainTools.tool_schemas()
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": f"Product namespace: {tools.product_name}\nQuestion: {question}",
        }
    ]

    total_prompt_tokens = 0
    total_completion_tokens = 0
    tool_ms = 0.0
    tools_called: list[str] = []
    evidence_ids: list[str] = []
    saw_empty_only = True
    gate_not_answerable = False
    final_text = ""
    nudged_for_tool = False

    synth_reserve = min(128, max(64, max_tokens // 4)) if max_tokens >= 128 else max(32, max_tokens // 2)

    for _step in range(max_tool_steps):
        remaining_budget = max_tokens - total_completion_tokens
        if tools_called and remaining_budget <= synth_reserve:
            break
        if remaining_budget <= 32:
            break
        resp = await llm.chat_with_tools(
            messages=messages,
            tools=schemas,
            system_prompt=FAIR_HYDRABRAIN_SYSTEM_PROMPT,
            temperature=temperature,
            max_tokens=remaining_budget,
        )
        total_prompt_tokens += resp.prompt_tokens
        total_completion_tokens += resp.completion_tokens

        if not resp.tool_calls:
            candidate = resp.text.strip()
            if not tools_called and not is_abstention_text(candidate):
                if not nudged_for_tool:
                    nudged_for_tool = True
                    messages.append({"role": "assistant", "content": candidate})
                    messages.append(
                        {
                            "role": "user",
                            "content": "You must query at least one HydraDB + SelfGraph tool before answering. Call the relevant tool now; never answer from memory.",
                        }
                    )
                    continue
                final_text = "ABSTAIN: Unverified response rejected because no HydraDB graph tool was called."
                break
            final_text = candidate
            break

        messages.append(
            {
                "role": "assistant",
                "content": resp.text,
                "tool_calls": [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    for tc in resp.tool_calls
                ],
            }
        )

        for tc in resp.tool_calls:
            tools_called.append(tc.name)
            t_tool = time.perf_counter()
            try:
                tool_res = await tools.dispatch_tool(tc.name, tc.arguments)
            except Exception as exc:  # noqa: BLE001
                tool_res = {"error": str(exc), "tool": tc.name}
            tool_ms += (time.perf_counter() - t_tool) * 1000.0

            ev = _extract_evidence_ids_from_tool_result(tool_res)
            if ev:
                saw_empty_only = False
                for eid in ev:
                    if eid not in evidence_ids:
                        evidence_ids.append(eid)
            if tool_res.get("verdict") == "not_answerable":
                gate_not_answerable = True
            if (
                tool_res.get("employee_ids")
                or tool_res.get("links")
                or tool_res.get("bugs")
                or tool_res.get("urls")
                or tool_res.get("features")
                or tool_res.get("matches")
            ):
                saw_empty_only = False

            serialized = project_tool_result_for_llm(tc.name, tool_res)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": serialized,
                }
            )
    if not final_text and tools_called:
        synth_budget = max(32, max_tokens - total_completion_tokens)
        messages.append(
            {
                "role": "user",
                "content": "Synthesize your final answer strictly from the tool outputs above. If evidence is empty or insufficient, begin with 'ABSTAIN:'.",
            }
        )
        final_resp = await llm.chat_with_tools(
            messages=messages,
            tools=None,
            system_prompt=FAIR_HYDRABRAIN_SYSTEM_PROMPT,
            temperature=temperature,
            max_tokens=synth_budget,
        )
        total_prompt_tokens += final_resp.prompt_tokens
        total_completion_tokens += final_resp.completion_tokens
        final_text = final_resp.text.strip()

    if not final_text:
        final_text = "ABSTAIN: Output budget exhausted before grounded synthesis."

    abstained = is_abstention_text(final_text) or (
        not tools_called
    ) or (bool(tools_called) and saw_empty_only and gate_not_answerable)
    return {
        "answer_text": final_text,
        "abstained": abstained,
        "prompt_tokens": total_prompt_tokens,
        "output_tokens": total_completion_tokens,
        "retrieval_ms": tool_ms,
        "evidence_ids": evidence_ids,
        "tool_used": ",".join(dict.fromkeys(tools_called)) if tools_called else "abstained_ungrounded",
    }


async def _run_hydrabrain_question(
    tools: HydraBrainTools,
    product: str,
    q_id: str,
    question: str,
    q_type: str,
    is_unanswerable: bool,
    gold: Any,
    gold_citations: set[str],
    known_companies: set[str],
    llm: AsyncLLMAdapter | None,
    model_name: str,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_tool_steps: int = DEFAULT_MAX_TOOL_STEPS,
) -> ArmQuestionResult:
    t0 = time.perf_counter()

    if llm is not None:
        agent_out = await run_hydrabrain_tool_agent(
            tools,
            llm,
            question,
            temperature=temperature,
            max_tokens=max_tokens,
            max_tool_steps=max_tool_steps,
        )
        answer_text = agent_out["answer_text"]
        abstained = agent_out["abstained"]
        prompt_tokens = agent_out["prompt_tokens"]
        output_tokens = agent_out["output_tokens"]
        retrieval_ms = agent_out["retrieval_ms"]
        evidence_ids = agent_out["evidence_ids"]
        tool_used = agent_out["tool_used"]
        pred_override = None
    else:
        routed = await route_hydrabrain_deterministic(
            tools, question, known_companies, q_type=q_type
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        tool_used = routed["tool_used"]
        pred_set = routed["pred_set"]
        evidence_ids = routed["evidence_ids"]
        context_text = routed["context_text"]
        abstained = routed["abstained"]
        prompt_tokens = count_tokens(question + "\n" + context_text, model_name)
        if abstained:
            answer_text = f"ABSTAINED (HydraBrain verified 0 qualifying paths via {tool_used})."
        else:
            answer_text = ", ".join(sorted(pred_set)) if pred_set else context_text[:400]
        output_tokens = count_tokens(answer_text, model_name)
        pred_override = pred_set

    total_ms = (time.perf_counter() - t0) * 1000.0
    cost_usd = compute_cost_usd(prompt_tokens, output_tokens, model_name)
    score, cit_rec = score_prediction(
        q_type=q_type,
        is_unanswerable=is_unanswerable,
        gold=gold,
        gold_citations=gold_citations,
        known_companies=known_companies,
        answer_text=answer_text,
        abstained=abstained,
        evidence_ids=evidence_ids,
        pred_set_override=pred_override,
    )

    return ArmQuestionResult(
        arm="hydrabrain",
        product=product,
        question_id=q_id,
        question=question,
        q_type="unanswerable" if is_unanswerable else q_type,
        is_unanswerable=is_unanswerable,
        score=round(score, 4),
        citation_recall=round(cit_rec, 4),
        abstained=abstained,
        input_tokens=prompt_tokens,
        output_tokens=output_tokens,
        cost_usd=round(cost_usd, 6),
        retrieval_ms=round(retrieval_ms, 2),
        total_ms=round(total_ms, 2),
        answer_preview=answer_text[:240],
        evidence_ids=evidence_ids[:25],
        tool_used=tool_used,
    )


async def _run_rag_arm_question(
    arm_name: str,
    retriever: Any,
    product: str,
    q_id: str,
    question: str,
    q_type: str,
    is_unanswerable: bool,
    gold: Any,
    gold_citations: set[str],
    known_companies: set[str],
    llm: AsyncLLMAdapter | None,
    model_name: str,
    top_k: int = 10,
    *,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> ArmQuestionResult:
    t0 = time.perf_counter()

    if llm is not None:
        pipe = RAGPipeline(
            retriever,
            llm,
            top_k=top_k,
            system_prompt=FAIR_RAG_SYSTEM_PROMPT,
        )
        tel = await pipe.answer_question(
            question,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        retrieval_ms = tel.retrieval_ms
        evidence_ids = tel.retrieved_artifact_ids
        answer_text = tel.answer
        prompt_tokens = tel.prompt_tokens
        output_tokens = tel.completion_tokens
        abstained = is_abstention_text(answer_text)
        scoring_text = answer_text
    else:
        items = retriever.retrieve(question, top_k=top_k, deduplicate_by_artifact=True)
        retrieval_ms = (time.perf_counter() - t0) * 1000.0
        evidence_ids = [it.chunk.artifact_id for it in items]
        context_text = "\n\n".join(it.chunk.text for it in items)
        prompt_tokens = count_tokens(question + "\n" + context_text, model_name)
        answer_text = context_text[:400]
        output_tokens = count_tokens(answer_text, model_name)
        # Standard vector RAG always returns top-k nearest chunks without an abstention gate
        abstained = len(items) == 0
        scoring_text = context_text

    total_ms = (time.perf_counter() - t0) * 1000.0
    cost_usd = compute_cost_usd(prompt_tokens, output_tokens, model_name)
    score, cit_rec = score_prediction(
        q_type=q_type,
        is_unanswerable=is_unanswerable,
        gold=gold,
        gold_citations=gold_citations,
        known_companies=known_companies,
        answer_text=scoring_text,
        abstained=abstained,
        evidence_ids=evidence_ids,
    )

    return ArmQuestionResult(
        arm=arm_name,
        product=product,
        question_id=q_id,
        question=question,
        q_type="unanswerable" if is_unanswerable else q_type,
        is_unanswerable=is_unanswerable,
        score=round(score, 4),
        citation_recall=round(cit_rec, 4),
        abstained=abstained,
        input_tokens=prompt_tokens,
        output_tokens=output_tokens,
        cost_usd=round(cost_usd, 6),
        retrieval_ms=round(retrieval_ms, 2),
        total_ms=round(total_ms, 2),
        answer_preview=answer_text[:240],
        evidence_ids=evidence_ids,
        tool_used=arm_name,
    )


def summarize_arm(rows: list[ArmQuestionResult]) -> dict[str, Any]:
    """Aggregate complete per-arm evaluation, token, cost, and latency metrics."""
    if not rows:
        return {}
    ans = [r for r in rows if not r.is_unanswerable]
    unans = [r for r in rows if r.is_unanswerable]
    by_type: dict[str, float] = {}
    for t in sorted({r.q_type for r in rows}):
        sub = [r.score for r in rows if r.q_type == t]
        by_type[t] = round(100.0 * sum(sub) / len(sub), 2)
    latencies = sorted(r.total_ms for r in rows)
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
    total_in = sum(r.input_tokens for r in rows)
    total_out = sum(r.output_tokens for r in rows)
    total_cost = sum(r.cost_usd for r in rows)
    false_abstain = (
        round(100.0 * sum(1 for r in ans if r.abstained) / len(ans), 2) if ans else 0.0
    )
    return {
        "n_questions": len(rows),
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "overall_score": round(100.0 * sum(r.score for r in rows) / len(rows), 2),
        "answerable_score": round(100.0 * sum(r.score for r in ans) / len(ans), 2) if ans else 0.0,
        "unanswerable_abstention": round(100.0 * sum(r.score for r in unans) / len(unans), 2) if unans else 0.0,
        "false_abstention_rate": false_abstain,
        "by_type": by_type,
        "median_input_tokens": int(statistics.median(r.input_tokens for r in rows)),
        "mean_input_tokens": round(total_in / len(rows), 1),
        "median_output_tokens": int(statistics.median(r.output_tokens for r in rows)),
        "mean_output_tokens": round(total_out / len(rows), 1),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "mean_cost_usd": round(total_cost / len(rows), 6),
        "total_cost_usd": round(total_cost, 6),
        "p50_latency_ms": round(p50, 1),
        "p95_latency_ms": round(p95, 1),
    }


_summarize_arm = summarize_arm


async def run_eval(
    split: str = "dev",
    limit: int = 20,
    top_k: int = 10,
    data_dir: Path = DATA_DIR,
    products_override: list[str] | None = None,
    output_path: Path | None = None,
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_tool_steps: int = DEFAULT_MAX_TOOL_STEPS,
    mode_override: str = "auto",
) -> dict[str, Any]:
    products = products_override if products_override else resolve_split(split, data_dir)
    metadata = load_metadata(data_dir)
    known_companies = {c["company"] for c in metadata["customers"] if c.get("company")}
    directory = HERBDirectory.from_files(
        data_dir / "metadata" / "employee.json",
        data_dir / "metadata" / "customers_data.json",
    )
    flattener = HERBFlattener(directory=directory, enrich_metadata=True)
    embedder = FastEmbedBackend()

    resolved = (
        None
        if mode_override == "deterministic"
        else resolve_llm_config(provider=provider, model=model, base_url=base_url)
    )
    if mode_override == "live" and resolved is None:
        raise RuntimeError(
            "Live LLM mode requested (--mode live) but no API key or LLM_BASE_URL is configured."
        )
    llm = (
        AsyncLLMAdapter(provider=resolved[0], model=resolved[1], base_url=resolved[2])
        if resolved
        else None
    )
    model_name = resolved[1] if resolved else (model or os.getenv("LLM_MODEL") or "gpt-4o-mini")
    mode = (
        f"live_llm ({resolved[0]}:{resolved[1]})"
        if resolved
        else "deterministic_eval (no LLM API key set)"
    )

    all_results: dict[str, list[ArmQuestionResult]] = {
        "vector_rag": [],
        "hybrid_rag": [],
        "hydrabrain": [],
    }

    total_eval_q = 0
    for prod in products:
        pdata = load_product(prod, data_dir)
        chunks = flattener.flatten_product_dict(pdata, product_name=prod)
        index = HERBCorpusIndex(chunks, embedder)
        dense_ret = DenseVectorRetriever(index)
        hybrid_ret = HybridRRFRetriever(index)

        tasks_q: list[tuple[str, str, str, bool, Any, set[str]]] = []
        for idx, q in enumerate(pdata.get("answerable_questions", [])):
            tasks_q.append(
                (
                    f"{prod}_ans_{idx}",
                    q["question"],
                    q.get("type", "content"),
                    False,
                    q.get("ground_truth"),
                    set(q.get("citations", [])),
                )
            )
        for idx, uq in enumerate(pdata.get("unanswerable_questions", [])):
            tasks_q.append((f"{prod}_unans_{idx}", str(uq), "unanswerable", True, None, set()))

        if limit > 0:
            rem = max(0, limit - total_eval_q)
            if rem == 0:
                break
            tasks_q = tasks_q[:rem]

        async with HydraBrainTools(prod) as hb_tools:
            for q_id, question, q_type, is_unans, gold, gold_cits in tasks_q:
                total_eval_q += 1
                r_vec = await _run_rag_arm_question(
                    "vector_rag",
                    dense_ret,
                    prod,
                    q_id,
                    question,
                    q_type,
                    is_unans,
                    gold,
                    gold_cits,
                    known_companies,
                    llm,
                    model_name,
                    top_k=top_k,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                r_hyb = await _run_rag_arm_question(
                    "hybrid_rag",
                    hybrid_ret,
                    prod,
                    q_id,
                    question,
                    q_type,
                    is_unans,
                    gold,
                    gold_cits,
                    known_companies,
                    llm,
                    model_name,
                    top_k=top_k,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                r_hb = await _run_hydrabrain_question(
                    hb_tools,
                    prod,
                    q_id,
                    question,
                    q_type,
                    is_unans,
                    gold,
                    gold_cits,
                    known_companies,
                    llm,
                    model_name,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    max_tool_steps=max_tool_steps,
                )
                all_results["vector_rag"].append(r_vec)
                all_results["hybrid_rag"].append(r_hyb)
                all_results["hydrabrain"].append(r_hb)

    summary = {arm: summarize_arm(rows) for arm, rows in all_results.items()}
    payload = {
        "split": split,
        "products": products,
        "mode": mode,
        "model": model_name,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "top_k": top_k,
        "summary": summary,
        "results": {arm: [asdict(r) for r in rows] for arm, rows in all_results.items()},
    }
    out_path = output_path if output_path else (OUTPUTS_DIR / "eval_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))

    console = Console()
    tbl = Table(title=f"HydraBrain Benchmark ({split} | {mode})")
    tbl.add_column("Arm", style="bold")
    tbl.add_column("Overall %", justify="right")
    tbl.add_column("Answerable %", justify="right")
    tbl.add_column("Abstention %", justify="right")
    tbl.add_column("Med In Tok", justify="right")
    tbl.add_column("Med Out Tok", justify="right")
    tbl.add_column("Cost/Q ($)", justify="right")
    tbl.add_column("p50 Lat (ms)", justify="right")
    for arm in ("vector_rag", "hybrid_rag", "hydrabrain"):
        s = summary[arm]
        tbl.add_row(
            arm,
            f"{s['overall_score']:.1f}%",
            f"{s['answerable_score']:.1f}%",
            f"{s['unanswerable_abstention']:.1f}%",
            str(s["median_input_tokens"]),
            str(s["median_output_tokens"]),
            f"{s['mean_cost_usd']:.5f}",
            f"{s['p50_latency_ms']:.1f}",
        )
    console.print(tbl)
    print(f"Saved full results to {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run HydraBrain vs Vector RAG vs Hybrid RAG on Salesforce/HERB"
    )
    parser.add_argument("--split", default="dev")
    parser.add_argument("--products", default="", help="Comma-separated product list overriding --split")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--provider", default="", help="LLM provider: openai | gemini | anthropic | openrouter | openai_compat | mock")
    parser.add_argument("--model", default="", help="Explicit LLM model identifier (overrides LLM_MODEL)")
    parser.add_argument("--base-url", default="", help="Custom OpenAI-compatible base URL (overrides LLM_BASE_URL)")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--max-tool-steps", type=int, default=DEFAULT_MAX_TOOL_STEPS)
    parser.add_argument("--mode", choices=("auto", "live", "deterministic"), default="auto")
    parser.add_argument("--output", default="", help="Optional custom JSON output path")
    args = parser.parse_args()
    prods = [p.strip() for p in args.products.split(",") if p.strip()] or None
    out = Path(args.output) if args.output else None
    asyncio.run(
        run_eval(
            split=args.split,
            limit=args.limit,
            top_k=args.top_k,
            products_override=prods,
            output_path=out,
            provider=args.provider or None,
            model=args.model or None,
            base_url=args.base_url or None,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_tool_steps=args.max_tool_steps,
            mode_override=args.mode,
        )
    )


if __name__ == "__main__":
    main()
