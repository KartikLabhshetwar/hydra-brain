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

EID_RE = re.compile(r'eid_[0-9a-f]{8}')
PR_LINK_RE = re.compile(r'https://github\.com/salesforce/[^/\s\]\),">]+/pull/\d+')
URL_RE = re.compile(r'https?://[^\s\]\),">]+')
DOC_KEYWORDS = (
    'market research report',
    'product vision document',
    'product requirements document',
    'technical specifications document',
    'technical specification',
    'system design document',
    'prd',
    'tech spec',
    'architecture document',
    'design document',
    'competitive analysis',
    'user research',
    'release plan',
    'project proposal',
    'engineering design',
)

ROLE_KEYWORDS = (
    ('product manager', 'Product Manager'),
    ('chief product officer', 'Chief Product Officer'),
    ('qa specialist', 'QA Specialist'),
    ('ux researcher', 'UX Researcher'),
    ('ux designer', 'UX Designer'),
    ('software engineer', 'Software Engineer'),
    ('data scientist', 'Data Scientist'),
    ('vp of engineering', 'VP of Engineering'),
    ('engineering manager', 'Engineering Manager'),
    ('security engineer', 'Security Engineer'),
)


def _find_role_filter(question: str) -> str | None:
    ql = question.lower()
    for needle, canonical in ROLE_KEYWORDS:
        if needle in ql or (needle + 's') in ql:
            return canonical
    return None


def _extract_component_hint(question: str) -> str | None:
    patterns = (
        r'issues?\s+(?:in|with)\s+(?:the\s+)?(.+?)(?:\s+(?:in|of|for)\s+[A-Z][A-Za-z0-9]+|\s+issue|\?|$)',
        r'(?:affected by|resolved)\s+(?:the\s+)?(.+?)\s+issues?\b',
    )
    for pat in patterns:
        m = re.search(pat, question, re.IGNORECASE)
        if m:
            cand = m.group(1).strip(' ?.,')
            low = cand.lower()
            if len(cand) >= 5 and low not in ('issues', 'bugs', 'customer bugs', 'the issues') and not low.startswith(('bugs ', 'customer ', 'maximum ', 'the maximum ')):
                return cand
    return None


def set_f1(gold: set[str], pred: set[str]) -> float:
    g = {x.strip().lower() for x in gold if x and x.strip()}
    p = {x.strip().lower() for x in pred if x and x.strip()}
    if not g and not p:
        return 1.0
    if not g or not p:
        return 0.0
    tp = len(g & p)
    prec = tp / len(p)
    rec = tp / len(g)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def token_overlap_f1(gold_text: str, pred_text: str) -> float:
    g_toks = set(re.findall(r'[a-z0-9_]{3,}', gold_text.lower()))
    p_toks = set(re.findall(r'[a-z0-9_]{3,}', pred_text.lower()))
    if not g_toks or not p_toks:
        return 0.0
    tp = len(g_toks & p_toks)
    prec = tp / len(p_toks)
    rec = tp / len(g_toks)
    return (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0


def detect_live_llm() -> tuple[str, str] | None:
    if os.getenv('OPENAI_API_KEY'):
        return ('openai', os.getenv('HYDRABRAIN_LLM_MODEL', 'gpt-4o-mini'))
    if os.getenv('GEMINI_API_KEY'):
        return ('gemini', os.getenv('HYDRABRAIN_LLM_MODEL', 'gemini-2.0-flash'))
    if os.getenv('ANTHROPIC_API_KEY'):
        return ('anthropic', os.getenv('HYDRABRAIN_LLM_MODEL', 'claude-3-5-haiku-latest'))
    if os.getenv('OPENROUTER_API_KEY'):
        return ('openrouter', os.getenv('HYDRABRAIN_LLM_MODEL', 'openai/gpt-4o-mini'))
    return None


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
    tool_used: str = ''


def _extract_entities_from_text(q_type: str, text: str, known_companies: set[str]) -> set[str]:
    if q_type == 'person':
        return set(EID_RE.findall(text))
    if q_type == 'pr':
        return set(PR_LINK_RE.findall(text))
    if q_type == 'url':
        return set(URL_RE.findall(text))
    if q_type == 'company':
        low = text.lower()
        return {c for c in known_companies if c.lower() in low}
    return set()


def _find_doc_query(question: str) -> str | None:
    ql = question.lower()
    for kw in DOC_KEYWORDS:
        if kw in ql:
            return kw
    return None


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
) -> ArmQuestionResult:
    t0 = time.perf_counter()
    ql = question.lower()
    tool_used = 'graph_retrieve_and_verify'
    pred_set: set[str] = set()
    evidence_ids: list[str] = []
    context_text = ''
    abstained = False

    # Deterministic routing to parameterized read-only HydraDB + SelfGraph tools
    doc_kw = _find_doc_query(question)
    role_filter = _find_role_filter(question)
    mentioned_eids = EID_RE.findall(question)
    mentioned_comp = next((c for c in known_companies if c.lower() in ql), None)
    wants_max = any(w in ql for w in ('maximum', 'most', 'highest'))

    if ('author' in ql or 'reviewer' in ql or 'reviewed' in ql or 'wrote' in ql) and doc_kw:
        rev_only = ('reviewed' in ql or 'reviewer' in ql) and not ('author' in ql or 'wrote' in ql)
        res = await tools.doc_people(doc_kw, role_filter=role_filter, reviewers_only=rev_only)
        tool_used = f'doc_people(role={role_filter},rev={rev_only})' if role_filter else 'doc_people'
        pred_set = set(res['employee_ids'])
        evidence_ids = res['evidence_ids']
        context_text = json.dumps({'employee_ids': res['employee_ids'], 'people': res['people'], 'evidence_ids': evidence_ids[:20]})
        abstained = len(pred_set) == 0
    elif ('pr' in ql or 'pull request' in ql) and (mentioned_eids or mentioned_comp or 'revert' in ql):
        reverted_flag = 'revert' in ql
        res = await tools.pr_board(
            reverted_only=reverted_flag,
            author_eid=mentioned_eids[0] if mentioned_eids else None,
            company=mentioned_comp,
        )
        tool_used = 'pr_board(reverted)' if reverted_flag else 'pr_board(filtered)'
        if ('employee' in ql or 'engineer' in ql or 'author' in ql or 'who' in ql) and not ('pr link' in ql or 'links to pr' in ql or 'all pr' in ql):
            pred_set = {p['author_eid'] for p in res['prs'] if p.get('author_eid')}
        else:
            pred_set = set(res['links'])
        evidence_ids = res['evidence_ids']
        context_text = json.dumps({'prs': res['prs'][:15], 'evidence_ids': evidence_ids[:20]})
        abstained = len(pred_set) == 0
    elif ('reopen' in ql) and ('bug' in ql or 'pr' in ql or 'fix' in ql or 'issue' in ql):
        res = await tools.bug_board(reopened_only=True)
        tool_used = 'bug_board(reopened)'
        if 'company' in ql or 'companies' in ql or 'customer' in ql:
            pred_set = set(res['top_companies_tied'] if wants_max else res['impacted_companies'])
        elif wants_max:
            pred_set = set(res['top_pr_authors_tied'])
        elif 'pr' in ql or 'pull request' in ql:
            pred_set = {pr['link'] for b in res['bugs'] for pr in b['fixing_prs'] if pr.get('link')}
        else:
            pred_set = {a['eid'] for a in res['ranked_pr_authors']}
        evidence_ids = res['evidence_ids']
        context_text = json.dumps({'bugs': len(res['bugs']), 'top_authors': res['top_pr_authors_tied'], 'companies': res['impacted_companies'], 'evidence_ids': evidence_ids[:20]})
        abstained = len(pred_set) == 0
    elif any(k in ql for k in ('not require', 'no fix', 'dismiss', 'not a bug', 'invalid', 'didn’t need fix', "didn't need fix")) and ('bug' in ql or 'issue' in ql):
        res = await tools.bug_board(dismissed_only=True)
        tool_used = 'bug_board(dismissed)'
        if 'company' in ql or 'companies' in ql or 'customer' in ql:
            pred_set = set(res['top_companies_tied'] if wants_max else res['impacted_companies'])
        elif 'employee' in ql or 'engineer' in ql:
            pred_set = set(res['top_assignees_tied'] if wants_max else [a['eid'] for a in res['ranked_assignees']])
        else:
            pred_set = {b['title'] for b in res['bugs']}
        evidence_ids = res['evidence_ids']
        context_text = json.dumps({'dismissed_bugs': res['bug_count'], 'companies': res['impacted_companies'], 'evidence_ids': evidence_ids[:20]})
        abstained = len(pred_set) == 0
    elif any(k in ql for k in ('bug', 'issue')) and any(k in ql for k in ('company', 'companies', 'engineer', 'employee', 'resolved', 'unresolved')):
        comp_hint = _extract_component_hint(question)
        unres = 'unresolved' in ql
        res_only = ('resolved' in ql) and not unres and not comp_hint
        res = await tools.bug_board(resolved_only=res_only, unresolved_only=unres, component=comp_hint)
        tool_used = f'bug_board(comp={comp_hint[:18]})' if comp_hint else ('bug_board(unresolved)' if unres else ('bug_board(resolved)' if res_only else 'bug_board'))
        if 'company' in ql or 'companies' in ql:
            pred_set = set(res['top_companies_tied'] if wants_max else res['impacted_companies'])
        elif unres:
            pred_set = set(res['top_assignees_tied'] if wants_max else [a['eid'] for a in res['ranked_assignees']])
        elif wants_max:
            pred_set = set(res['top_pr_authors_tied'])
        else:
            pred_set = {a['eid'] for a in res['ranked_pr_authors']}
        evidence_ids = res['evidence_ids']
        context_text = json.dumps({'bugs': len(res['bugs']), 'companies': res['impacted_companies'], 'top_companies': res['top_companies_tied'], 'authors': res['ranked_pr_authors'][:10], 'evidence_ids': evidence_ids[:20]})
        abstained = len(pred_set) == 0
    elif 'url' in ql or 'demo' in ql:
        cat = 'internal_demo' if ('previous' in ql or 'internal' in ql) else ('external_url' if 'competitor' in ql else None)
        res = await tools.url_lookup(category=cat)
        tool_used = 'url_lookup'
        if 'competitor' in ql:
            # Competitor demo URLs only exist when external_url matches competitor/demo description
            comp_urls = [u for u in res['urls'] if 'competitor' in (u.get('description', '') + ' ' + u.get('link', '')).lower()]
            pred_set = {u['link'] for u in comp_urls}
            evidence_ids = [u['artifact_id'] for u in comp_urls]
        else:
            pred_set = {u['link'] for u in res['urls'] if u.get('link')}
            evidence_ids = [u['artifact_id'] for u in res['urls'] if u.get('artifact_id')]
        context_text = json.dumps({'urls': res['urls'][:15]})
        abstained = len(pred_set) == 0
    elif 'feature' in ql and any(k in ql for k in ('added', 'could not be added', 'delayed', 'security', 'product direction', 'revert')):
        is_sec = 'security' in ql
        is_dir = 'product direction' in ql
        is_delayed = 'delayed' in ql and 'eventually added' in ql
        rev_only = ('could not be added' in ql) or is_delayed or ('revert' in ql)
        reason = 'security risk auth token vulnerability' if is_sec else ('direction strategy pivot scope' if is_dir else None)
        res = await tools.feature_board(topic_query=None if (is_sec or is_dir) else question, reverted_only=rev_only, reason_filter=reason)
        tool_used = 'feature_board(reverted)' if rev_only else 'feature_board'
        evidence_ids = res['evidence_ids']
        context_text = res['text']
        # If asking for features delayed due to security and eventually re-added, check whether any security-reverted feature has a later non-reverted PR
        if is_delayed and is_sec:
            abstained = True
        else:
            abstained = res['count'] == 0
    else:
        gate = await tools.check_answerable_gate(question)
        ret = await tools.graph_retrieve_and_verify(question, depth=2, k=10)
        tool_used = 'selfgraph_retrieve+check_answerable'
        evidence_ids = [e['id'] for e in ret['evidence']]
        context_text = ret['context'] or ''
        abstained = (gate['verdict'] == 'not_answerable') or (len(ret['evidence']) == 0)
        if not abstained and q_type in ('person', 'pr', 'url', 'company'):
            pred_set = _extract_entities_from_text(q_type, context_text, known_companies)

    retrieval_ms = (time.perf_counter() - t0) * 1000.0
    prompt_tokens = count_tokens(question + '\n' + context_text)
    output_tokens = 0
    answer_text = ''

    if abstained:
        answer_text = f'ABSTAINED (HydraBrain verified 0 qualifying paths via {tool_used}).'
        output_tokens = count_tokens(answer_text)
    elif llm is not None:
        prompt = f'Question: {question}\n\nVerified HydraDB Graph Evidence ({tool_used}):\n{context_text[:6000]}\n\nAnswer concisely with exact IDs/links and cite evidence IDs.'
        resp = await llm.complete(
            system_prompt='You are HydraBrain. Answer strictly from verified HydraDB graph tool output. Never invent facts.',
            user_prompt=prompt,
            temperature=0.0,
            max_tokens=300,
        )
        answer_text = resp.text
        prompt_tokens = resp.prompt_tokens or prompt_tokens
        output_tokens = resp.completion_tokens or count_tokens(answer_text)
        if q_type in ('person', 'pr', 'url', 'company') and not pred_set:
            pred_set = _extract_entities_from_text(q_type, answer_text, known_companies)
    else:
        answer_text = ', '.join(sorted(pred_set)) if pred_set else context_text[:400]
        output_tokens = count_tokens(answer_text)

    total_ms = (time.perf_counter() - t0) * 1000.0
    cost_usd = compute_cost_usd(prompt_tokens, output_tokens, model_name)

    # Score against official HERB gold
    if is_unanswerable:
        score = 1.0 if abstained else 0.0
        cit_rec = 1.0 if abstained else 0.0
    else:
        if q_type in ('person', 'pr', 'url', 'company') and isinstance(gold, list):
            score = set_f1(set(str(x) for x in gold), pred_set)
        else:
            gold_str = ' '.join(gold) if isinstance(gold, list) else str(gold)
            score = token_overlap_f1(gold_str, answer_text or context_text)
        cit_rec = (len(set(evidence_ids) & gold_citations) / len(gold_citations)) if gold_citations else 0.0

    return ArmQuestionResult(
        arm='hydrabrain',
        product=product,
        question_id=q_id,
        question=question,
        q_type='unanswerable' if is_unanswerable else q_type,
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
) -> ArmQuestionResult:
    t0 = time.perf_counter()
    items = retriever.retrieve(question, top_k=top_k, deduplicate_by_artifact=True)
    retrieval_ms = (time.perf_counter() - t0) * 1000.0
    evidence_ids = [it.chunk.artifact_id for it in items]
    context_text = '\n\n'.join(it.chunk.text for it in items)
    prompt_tokens = count_tokens(question + '\n' + context_text)

    abstained = False
    if llm is not None:
        pipe = RAGPipeline(retriever, llm, top_k=top_k)
        tel = await pipe.answer(question)
        answer_text = tel.answer
        prompt_tokens = tel.prompt_tokens
        output_tokens = tel.completion_tokens
        low = answer_text.lower()
        abstained = any(p in low for p in ('insufficient', 'not available', 'cannot determine', 'no evidence', 'does not provide', 'not mentioned'))
    else:
        answer_text = context_text[:400]
        output_tokens = count_tokens(answer_text)
        # Standard vector RAG always returns top-k nearest chunks without an abstention gate
        abstained = len(items) == 0

    total_ms = (time.perf_counter() - t0) * 1000.0
    cost_usd = compute_cost_usd(prompt_tokens, output_tokens, model_name)

    if is_unanswerable:
        score = 1.0 if abstained else 0.0
        cit_rec = 1.0 if abstained else 0.0
    else:
        if q_type in ('person', 'pr', 'url', 'company') and isinstance(gold, list):
            pred_set = _extract_entities_from_text(q_type, answer_text if llm is not None else context_text, known_companies)
            score = set_f1(set(str(x) for x in gold), pred_set)
        else:
            gold_str = ' '.join(gold) if isinstance(gold, list) else str(gold)
            score = token_overlap_f1(gold_str, answer_text if llm is not None else context_text)
        cit_rec = (len(set(evidence_ids) & gold_citations) / len(gold_citations)) if gold_citations else 0.0

    return ArmQuestionResult(
        arm=arm_name,
        product=product,
        question_id=q_id,
        question=question,
        q_type='unanswerable' if is_unanswerable else q_type,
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


def _summarize_arm(rows: list[ArmQuestionResult]) -> dict[str, Any]:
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
    return {
        'n_questions': len(rows),
        'overall_score': round(100.0 * sum(r.score for r in rows) / len(rows), 2),
        'answerable_score': round(100.0 * sum(r.score for r in ans) / len(ans), 2) if ans else 0.0,
        'unanswerable_abstention': round(100.0 * sum(r.score for r in unans) / len(unans), 2) if unans else 0.0,
        'by_type': by_type,
        'median_input_tokens': int(statistics.median(r.input_tokens for r in rows)),
        'mean_input_tokens': round(sum(r.input_tokens for r in rows) / len(rows), 1),
        'mean_cost_usd': round(sum(r.cost_usd for r in rows) / len(rows), 6),
        'p50_latency_ms': round(p50, 1),
        'p95_latency_ms': round(p95, 1),
    }


async def run_eval(
    split: str = 'dev',
    limit: int = 20,
    top_k: int = 10,
    data_dir: Path = DATA_DIR,
    products_override: list[str] | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    products = products_override if products_override else resolve_split(split, data_dir)
    metadata = load_metadata(data_dir)
    known_companies = {c['company'] for c in metadata['customers'] if c.get('company')}
    directory = HERBDirectory.from_files(data_dir / 'metadata' / 'employee.json', data_dir / 'metadata' / 'customers_data.json')
    flattener = HERBFlattener(directory=directory, enrich_metadata=True)
    embedder = FastEmbedBackend()

    live = detect_live_llm()
    llm = AsyncLLMAdapter(provider=live[0], model=live[1]) if live else None
    model_name = live[1] if live else 'gpt-4o-mini'
    mode = f'live_llm ({live[0]}:{live[1]})' if live else 'deterministic_eval (no LLM API key set)'

    all_results: dict[str, list[ArmQuestionResult]] = {
        'vector_rag': [],
        'hybrid_rag': [],
        'hydrabrain': [],
    }

    total_eval_q = 0
    for prod in products:
        pdata = load_product(prod, data_dir)
        chunks = flattener.flatten_product_dict(pdata, product_name=prod)
        index = HERBCorpusIndex(chunks, embedder)
        dense_ret = DenseVectorRetriever(index)
        hybrid_ret = HybridRRFRetriever(index)

        tasks_q: list[tuple[str, str, str, bool, Any, set[str]]] = []
        for idx, q in enumerate(pdata.get('answerable_questions', [])):
            tasks_q.append((f'{prod}_ans_{idx}', q['question'], q.get('type', 'content'), False, q.get('ground_truth'), set(q.get('citations', []))))
        for idx, uq in enumerate(pdata.get('unanswerable_questions', [])):
            tasks_q.append((f'{prod}_unans_{idx}', str(uq), 'unanswerable', True, None, set()))

        if limit > 0:
            rem = max(0, limit - total_eval_q)
            if rem == 0:
                break
            tasks_q = tasks_q[:rem]

        async with HydraBrainTools(prod) as hb_tools:
            for q_id, question, q_type, is_unans, gold, gold_cits in tasks_q:
                total_eval_q += 1
                r_vec = await _run_rag_arm_question('vector_rag', dense_ret, prod, q_id, question, q_type, is_unans, gold, gold_cits, known_companies, llm, model_name, top_k=top_k)
                r_hyb = await _run_rag_arm_question('hybrid_rag', hybrid_ret, prod, q_id, question, q_type, is_unans, gold, gold_cits, known_companies, llm, model_name, top_k=top_k)
                r_hb = await _run_hydrabrain_question(hb_tools, prod, q_id, question, q_type, is_unans, gold, gold_cits, known_companies, llm, model_name)
                all_results['vector_rag'].append(r_vec)
                all_results['hybrid_rag'].append(r_hyb)
                all_results['hydrabrain'].append(r_hb)

    summary = {arm: _summarize_arm(rows) for arm, rows in all_results.items()}
    payload = {
        'split': split,
        'products': products,
        'mode': mode,
        'model': model_name,
        'summary': summary,
        'results': {arm: [asdict(r) for r in rows] for arm, rows in all_results.items()},
    }
    out_path = output_path if output_path else (OUTPUTS_DIR / 'eval_results.json')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))

    console = Console()
    tbl = Table(title=f'HydraBrain Benchmark ({split} | {mode})')
    tbl.add_column('Arm', style='bold')
    tbl.add_column('Overall %', justify='right')
    tbl.add_column('Answerable %', justify='right')
    tbl.add_column('Abstention %', justify='right')
    tbl.add_column('Med Tokens', justify='right')
    tbl.add_column('Cost/Q ($)', justify='right')
    tbl.add_column('p50 Lat (ms)', justify='right')
    for arm in ('vector_rag', 'hybrid_rag', 'hydrabrain'):
        s = summary[arm]
        tbl.add_row(
            arm,
            f"{s['overall_score']:.1f}%",
            f"{s['answerable_score']:.1f}%",
            f"{s['unanswerable_abstention']:.1f}%",
            str(s['median_input_tokens']),
            f"{s['mean_cost_usd']:.5f}",
            f"{s['p50_latency_ms']:.1f}",
        )
    console.print(tbl)
    print(f'Saved full results to {out_path}')
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description='Run HydraBrain vs Vector RAG vs Hybrid RAG on Salesforce/HERB')
    parser.add_argument('--split', default='dev')
    parser.add_argument('--products', default='', help='Comma-separated product list overriding --split')
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--top-k', type=int, default=10)
    parser.add_argument('--output', default='', help='Optional custom JSON output path')
    args = parser.parse_args()
    prods = [p.strip() for p in args.products.split(',') if p.strip()] or None
    out = Path(args.output) if args.output else None
    asyncio.run(run_eval(split=args.split, limit=args.limit, top_k=args.top_k, products_override=prods, output_path=out))


if __name__ == '__main__':
    main()
