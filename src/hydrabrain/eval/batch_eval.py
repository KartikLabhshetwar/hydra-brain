"""Leak-free per-arm prompt export & official prediction scorer for multi-model HERB benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from hydrabrain.baseline.rag import (
    DEFAULT_MODEL_PRICING,
    DenseVectorRetriever,
    FastEmbedBackend,
    HERBCorpusIndex,
    HERBDirectory,
    HERBFlattener,
    HybridRRFRetriever,
    ModelPricing,
    build_rag_user_prompt,
    compute_cost_usd,
    count_tokens,
)
from hydrabrain.config import DATA_DIR, OUTPUTS_DIR
from hydrabrain.data.loader import load_metadata, load_product, resolve_split
from hydrabrain.eval.runner import (
    FAIR_RAG_SYSTEM_PROMPT,
    ArmQuestionResult,
    is_abstention_text,
    route_hydrabrain_deterministic,
    score_prediction,
    summarize_arm,
)
from hydrabrain.tools.graph_tools import HydraBrainTools

ARMS: tuple[str, ...] = ("vector_rag", "hybrid_rag", "hydrabrain")
QUESTION_TYPES: tuple[str, ...] = (
    "company",
    "person",
    "url",
    "pr",
    "content",
    "unanswerable",
)

BATCH_HYDRABRAIN_SYSTEM_PROMPT = (
    "You are an enterprise research analyst answering questions strictly from the "
    "verified HydraDB + SelfGraph tool output below. Provide exact employee IDs (eid_*), "
    "GitHub PR URLs, demo URLs, or company names whenever applicable, and cite exact "
    "evidence IDs in brackets (e.g. [20260611-0-a77ec]). If the verified graph tool "
    "returned 0 qualifying paths or insufficient evidence to answer the question, "
    "respond starting with 'ABSTAIN:' and explain what is missing."
)


def _proportional_allocate(
    counts: dict[str, int],
    target: int,
) -> dict[str, int]:
    """Allocate target samples proportionally across present strata (largest remainder)."""
    present = {k: v for k, v in counts.items() if v > 0}
    total = sum(present.values())
    if target <= 0 or target >= total:
        return dict(present)

    alloc: dict[str, int] = dict.fromkeys(present, 0)
    if target >= len(present):
        for k in present:
            alloc[k] = 1
        remaining = target - len(present)
    else:
        remaining = target

    if remaining > 0:
        cap = {k: present[k] - alloc[k] for k in present}
        cap_total = sum(cap.values())
        if cap_total > 0:
            exact = {k: (cap[k] / cap_total) * remaining for k in present}
            floors = {k: min(cap[k], math.floor(exact[k])) for k in present}
            for k, f in floors.items():
                alloc[k] += f
            leftover = remaining - sum(floors.values())
            order = sorted(
                present.keys(),
                key=lambda k: (-(exact[k] - floors[k]), -present[k], k),
            )
            for k in order:
                if leftover <= 0:
                    break
                if alloc[k] < present[k]:
                    alloc[k] += 1
                    leftover -= 1
    return alloc


def build_stratified_manifest(
    *,
    split: str = "held_out",
    per_product: int = 10,
    seed: int = 42,
    data_dir: Path = DATA_DIR,
    products_override: list[str] | None = None,
) -> dict[str, Any]:
    """Build a deterministic, stratified question manifest without leaking gold into prompts."""
    products = sorted(products_override) if products_override else sorted(resolve_split(split, data_dir))
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    type_totals: dict[str, int] = dict.fromkeys(QUESTION_TYPES, 0)

    for prod in products:
        pdata = load_product(prod, data_dir)
        buckets: dict[str, list[dict[str, Any]]] = {t: [] for t in QUESTION_TYPES}
        for idx, q in enumerate(pdata.get("answerable_questions", [])):
            qt = str(q.get("type", "content"))
            buckets.setdefault(qt, []).append(
                {
                    "question_id": f"{prod}_ans_{idx}",
                    "product": prod,
                    "question": q["question"],
                    "q_type": qt,
                    "is_unanswerable": False,
                    "gold": q.get("ground_truth"),
                    "gold_citations": list(q.get("citations", [])),
                }
            )
        for idx, uq in enumerate(pdata.get("unanswerable_questions", [])):
            buckets["unanswerable"].append(
                {
                    "question_id": f"{prod}_unans_{idx}",
                    "product": prod,
                    "question": str(uq),
                    "q_type": "unanswerable",
                    "is_unanswerable": True,
                    "gold": None,
                    "gold_citations": [],
                }
            )

        counts = {k: len(v) for k, v in buckets.items() if v}
        alloc = _proportional_allocate(counts, per_product)
        chosen_for_prod: list[dict[str, Any]] = []
        for qt in sorted(alloc.keys()):
            pool = list(buckets[qt])
            rng.shuffle(pool)
            picked = pool[: alloc[qt]]
            chosen_for_prod.extend(picked)
            type_totals[qt] = type_totals.get(qt, 0) + len(picked)
        chosen_for_prod.sort(key=lambda r: r["question_id"])
        items.extend(chosen_for_prod)

    return {
        "split": split,
        "seed": seed,
        "per_product": per_product,
        "products": products,
        "n_questions": len(items),
        "type_counts": {k: v for k, v in type_totals.items() if v > 0},
        "items": items,
    }


def _build_hydrabrain_user_prompt(
    question: str,
    tool_used: str,
    context_text: str,
    abstained_by_gate: bool,
) -> str:
    gate_note = (
        "Gate Status: CERTIFIED_ZERO_PATHS (0 qualifying graph paths found; abstain unless evidence explicitly answers)."
        if abstained_by_gate
        else "Gate Status: VERIFIED_EVIDENCE_FOUND"
    )
    return (
        f"Verified HydraDB + SelfGraph Tool Output ({tool_used}):\n"
        f"{gate_note}\n\n"
        f"{context_text[:8000]}\n\n"
        f"Question: {question}\n"
        "Answer strictly from the verified tool output above with exact IDs/links and evidence citations:"
    )


async def export_batch_prompts(
    *,
    split: str = "held_out",
    per_product: int = 10,
    seed: int = 42,
    top_k: int = 10,
    out_dir: Path = OUTPUTS_DIR / "batch_eval",
    data_dir: Path = DATA_DIR,
    products_override: list[str] | None = None,
) -> dict[str, Any]:
    """Export manifest.json + 3 leak-free per-arm JSONL prompt files."""
    manifest = build_stratified_manifest(
        split=split,
        per_product=per_product,
        seed=seed,
        data_dir=data_dir,
        products_override=products_override,
    )
    metadata = load_metadata(data_dir)
    known_companies = {c["company"] for c in metadata["customers"] if c.get("company")}
    directory = HERBDirectory.from_files(
        data_dir / "metadata" / "employee.json",
        data_dir / "metadata" / "customers_data.json",
    )
    flattener = HERBFlattener(directory=directory, enrich_metadata=True)
    embedder = FastEmbedBackend()

    items_by_prod: dict[str, list[dict[str, Any]]] = {}
    for item in manifest["items"]:
        items_by_prod.setdefault(item["product"], []).append(item)

    arm_records: dict[str, list[dict[str, Any]]] = {arm: [] for arm in ARMS}

    for prod in manifest["products"]:
        prod_items = items_by_prod.get(prod, [])
        if not prod_items:
            continue
        pdata = load_product(prod, data_dir)
        chunks = flattener.flatten_product_dict(pdata, product_name=prod)
        index = HERBCorpusIndex(chunks, embedder)
        dense_ret = DenseVectorRetriever(index)
        hybrid_ret = HybridRRFRetriever(index)

        async with HydraBrainTools(prod) as hb_tools:
            for item in prod_items:
                qid = item["question_id"]
                question = item["question"]

                for arm_name, retriever in (
                    ("vector_rag", dense_ret),
                    ("hybrid_rag", hybrid_ret),
                ):
                    t0 = time.perf_counter()
                    retrieved = retriever.retrieve(
                        question, top_k=top_k, deduplicate_by_artifact=True
                    )
                    ret_ms = (time.perf_counter() - t0) * 1000.0
                    user_prompt = build_rag_user_prompt(question, retrieved)
                    in_tok = count_tokens(FAIR_RAG_SYSTEM_PROMPT) + count_tokens(user_prompt)
                    arm_records[arm_name].append(
                        {
                            "question_id": qid,
                            "product": prod,
                            "arm": arm_name,
                            "question": question,
                            "system_prompt": FAIR_RAG_SYSTEM_PROMPT,
                            "user_prompt": user_prompt,
                            "input_tokens": in_tok,
                            "retrieval_ms": round(ret_ms, 2),
                            "evidence_ids": [r.chunk.artifact_id for r in retrieved],
                            "tool_used": arm_name,
                        }
                    )

                t0 = time.perf_counter()
                routed = await route_hydrabrain_deterministic(
                    hb_tools, question, known_companies, q_type="unknown"
                )
                ret_ms = (time.perf_counter() - t0) * 1000.0
                hb_user_prompt = _build_hydrabrain_user_prompt(
                    question,
                    routed["tool_used"],
                    routed["context_text"],
                    routed["abstained"],
                )
                hb_in_tok = count_tokens(BATCH_HYDRABRAIN_SYSTEM_PROMPT) + count_tokens(
                    hb_user_prompt
                )
                arm_records["hydrabrain"].append(
                    {
                        "question_id": qid,
                        "product": prod,
                        "arm": "hydrabrain",
                        "question": question,
                        "system_prompt": BATCH_HYDRABRAIN_SYSTEM_PROMPT,
                        "user_prompt": hb_user_prompt,
                        "input_tokens": hb_in_tok,
                        "retrieval_ms": round(ret_ms, 2),
                        "evidence_ids": routed["evidence_ids"][:25],
                        "tool_used": routed["tool_used"],
                        "abstained_by_gate": routed["abstained"],
                    }
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    prompt_paths: dict[str, str] = {}
    for arm in ARMS:
        p_path = out_dir / f"prompts_{arm}.jsonl"
        with p_path.open("w", encoding="utf-8") as fh:
            for rec in arm_records[arm]:
                fh.write(json.dumps(rec) + "\n")
        prompt_paths[arm] = str(p_path)

    print(
        f"Exported {manifest['n_questions']} stratified questions across "
        f"{len(manifest['products'])} products ({split}, seed={seed}) to {out_dir}"
    )
    print(f"Type counts: {manifest['type_counts']}")
    return {
        "manifest_path": str(manifest_path),
        "prompt_paths": prompt_paths,
        "n_questions": manifest["n_questions"],
        "type_counts": manifest["type_counts"],
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            rows.append(json.loads(stripped))
    return rows


def format_markdown_report(payload: dict[str, Any]) -> str:
    """Format official scored multi-arm benchmark results as Markdown tables."""
    summary = payload["summary"]
    model = payload["model"]
    split = payload["split"]
    n_q = payload["n_questions"]

    lines: list[str] = [
        f"# HydraBrain Same-LLM Benchmark Report — `{model}`",
        "",
        f"- **Split:** `{split}` (`n = {n_q}` stratified questions across {len(payload['products'])} products, seed={payload['seed']})",
        f"- **Model:** `{model}`",
        "- **Scoring Mode:** Deterministic zero-API-key evaluator (normalized HERB set-F1 for `person`/`company`/`pr`/`url`, token-overlap F1 proxy for `content`, deterministic abstention check for `unanswerable`)",
        "",
        "## Overall Summary",
        "",
        "| Arm | Overall % | Answerable % | Unanswerable Abstention % | False Abstention % | Med In Tok | Mean In Tok | Med Out Tok | Mean Out Tok | Mean Cost / Q ($) | Total Cost ($) | p50 Lat (ms) | p95 Lat (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ARMS:
        s = summary.get(arm)
        if not s:
            continue
        lines.append(
            f"| `{arm}` | {s['overall_score']:.2f}% | {s['answerable_score']:.2f}% | "
            f"{s['unanswerable_abstention']:.2f}% | {s['false_abstention_rate']:.2f}% | "
            f"{s['median_input_tokens']} | {s['mean_input_tokens']:.1f} | "
            f"{s['median_output_tokens']} | {s['mean_output_tokens']:.1f} | "
            f"${s['mean_cost_usd']:.6f} | ${s['total_cost_usd']:.4f} | "
            f"{s['p50_latency_ms']:.1f} | {s['p95_latency_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Category Breakdown (%)",
            "",
            "| Category | `vector_rag` | `hybrid_rag` | `hydrabrain` | Lift vs Vector RAG |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    all_types = sorted(
        {t for s in summary.values() if s for t in s.get("by_type", {})}
    )
    for t in all_types:
        v_sc = summary.get("vector_rag", {}).get("by_type", {}).get(t, 0.0)
        h_sc = summary.get("hybrid_rag", {}).get("by_type", {}).get(t, 0.0)
        hb_sc = summary.get("hydrabrain", {}).get("by_type", {}).get(t, 0.0)
        delta = hb_sc - v_sc
        sign = "+" if delta >= 0 else ""
        lines.append(
            f"| `{t}` | {v_sc:.2f}% | {h_sc:.2f}% | **{hb_sc:.2f}%** | {sign}{delta:.2f} pts |"
        )
    lines.append("")
    return "\n".join(lines)


def score_batch_predictions(
    *,
    manifest_path: Path,
    preds_dir: Path,
    model: str,
    prompts_dir: Path | None = None,
    data_dir: Path = DATA_DIR,
    output_json: Path | None = None,
    output_md: Path | None = None,
    input_price_per_1m: float | None = None,
    output_price_per_1m: float | None = None,
    known_companies_override: set[str] | None = None,
) -> dict[str, Any]:
    """Score per-arm prediction JSONLs against manifest.json deterministically."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if known_companies_override is not None:
        known_companies = known_companies_override
    else:
        metadata = load_metadata(data_dir)
        known_companies = {c["company"] for c in metadata["customers"] if c.get("company")}

    pricing_table = dict(DEFAULT_MODEL_PRICING)
    if input_price_per_1m is not None or output_price_per_1m is not None:
        pricing_table[model] = ModelPricing(
            input_price_per_1m if input_price_per_1m is not None else 0.0,
            output_price_per_1m if output_price_per_1m is not None else 0.0,
        )

    p_dir = prompts_dir if prompts_dir is not None else manifest_path.parent
    all_results: dict[str, list[ArmQuestionResult]] = {}

    for arm in ARMS:
        pred_file = preds_dir / f"preds_{arm}.jsonl"
        if not pred_file.exists():
            continue
        preds_by_qid = {r["question_id"]: r for r in _read_jsonl(pred_file)}
        prompt_file = p_dir / f"prompts_{arm}.jsonl"
        prompts_by_qid = (
            {r["question_id"]: r for r in _read_jsonl(prompt_file)}
            if prompt_file.exists()
            else {}
        )

        arm_rows: list[ArmQuestionResult] = []
        for item in manifest["items"]:
            qid = item["question_id"]
            pred_rec = preds_by_qid.get(qid)
            if pred_rec is None:
                raise KeyError(
                    f"Missing prediction for question_id={qid!r} in {pred_file}"
                )
            prompt_rec = prompts_by_qid.get(qid, {})

            answer_text = str(pred_rec.get("answer") or "")
            abstained = (
                bool(pred_rec["abstained"])
                if "abstained" in pred_rec and pred_rec["abstained"] is not None
                else is_abstention_text(answer_text)
            )
            in_tok = int(
                pred_rec.get("input_tokens")
                if pred_rec.get("input_tokens") is not None
                else prompt_rec.get("input_tokens", 0)
            )
            out_tok = int(
                pred_rec.get("output_tokens")
                if pred_rec.get("output_tokens") is not None
                else count_tokens(answer_text, model)
            )
            ret_ms = float(
                pred_rec.get("retrieval_ms")
                if pred_rec.get("retrieval_ms") is not None
                else prompt_rec.get("retrieval_ms", 0.0)
            )
            if pred_rec.get("total_ms") is not None:
                total_ms = float(pred_rec["total_ms"])
            elif pred_rec.get("llm_ms") is not None:
                total_ms = ret_ms + float(pred_rec["llm_ms"])
            else:
                total_ms = ret_ms

            evidence_ids = list(
                pred_rec.get("evidence_ids")
                if pred_rec.get("evidence_ids") is not None
                else prompt_rec.get("evidence_ids", [])
            )
            tool_used = str(
                pred_rec.get("tool_used") or prompt_rec.get("tool_used") or arm
            )
            cost_usd = compute_cost_usd(in_tok, out_tok, model, pricing_table)
            score, cit_rec = score_prediction(
                q_type=item["q_type"],
                is_unanswerable=bool(item["is_unanswerable"]),
                gold=item["gold"],
                gold_citations=set(item.get("gold_citations") or []),
                known_companies=known_companies,
                answer_text=answer_text,
                abstained=abstained,
                evidence_ids=evidence_ids,
            )
            arm_rows.append(
                ArmQuestionResult(
                    arm=arm,
                    product=item["product"],
                    question_id=qid,
                    question=item["question"],
                    q_type="unanswerable" if item["is_unanswerable"] else item["q_type"],
                    is_unanswerable=bool(item["is_unanswerable"]),
                    score=round(score, 4),
                    citation_recall=round(cit_rec, 4),
                    abstained=abstained,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=round(cost_usd, 6),
                    retrieval_ms=round(ret_ms, 2),
                    total_ms=round(total_ms, 2),
                    answer_preview=answer_text[:240],
                    evidence_ids=evidence_ids[:25],
                    tool_used=tool_used,
                )
            )
        all_results[arm] = arm_rows

    if not all_results:
        raise FileNotFoundError(
            f"No prediction files (preds_<arm>.jsonl) found in {preds_dir}"
        )

    summary = {arm: summarize_arm(rows) for arm, rows in all_results.items()}
    payload = {
        "split": manifest["split"],
        "seed": manifest["seed"],
        "per_product": manifest["per_product"],
        "products": manifest["products"],
        "n_questions": manifest["n_questions"],
        "model": model,
        "scoring_mode": "deterministic_set_f1_and_token_overlap_proxy",
        "summary": summary,
        "results": {arm: [asdict(r) for r in rows] for arm, rows in all_results.items()},
    }

    md_report = format_markdown_report(payload)
    out_json_path = output_json if output_json else (preds_dir / "scored_results.json")
    out_md_path = output_md if output_md else (preds_dir / "scored_report.md")
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    out_md_path.write_text(md_report, encoding="utf-8")
    print(md_report)
    print(f"Saved JSON to {out_json_path} and Markdown to {out_md_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Leak-free per-arm prompt export and official prediction scorer for HydraBrain"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Export stratified manifest + leak-free per-arm prompt JSONLs")
    p_exp.add_argument("--split", default="held_out")
    p_exp.add_argument("--products", default="", help="Optional comma-separated product override")
    p_exp.add_argument("--per-product", type=int, default=10, help="Questions per product (0 = all)")
    p_exp.add_argument("--seed", type=int, default=42)
    p_exp.add_argument("--top-k", type=int, default=10)
    p_exp.add_argument("--out-dir", default=str(OUTPUTS_DIR / "batch_eval"))

    p_sc = sub.add_parser("score", help="Score per-arm prediction JSONLs against manifest.json")
    p_sc.add_argument("--manifest", required=True, help="Path to manifest.json")
    p_sc.add_argument("--preds-dir", required=True, help="Directory holding preds_<arm>.jsonl")
    p_sc.add_argument("--prompts-dir", default="", help="Optional directory holding prompts_<arm>.jsonl")
    p_sc.add_argument("--model", required=True, help="Model name for pricing & reporting")
    p_sc.add_argument("--output-json", default="")
    p_sc.add_argument("--output-md", default="")
    p_sc.add_argument("--input-price-per-1m", type=float, default=None)
    p_sc.add_argument("--output-price-per-1m", type=float, default=None)

    args = parser.parse_args()
    if args.command == "export":
        prods = [p.strip() for p in args.products.split(",") if p.strip()] or None
        asyncio.run(
            export_batch_prompts(
                split=args.split,
                per_product=args.per_product,
                seed=args.seed,
                top_k=args.top_k,
                out_dir=Path(args.out_dir),
                products_override=prods,
            )
        )
    elif args.command == "score":
        score_batch_predictions(
            manifest_path=Path(args.manifest),
            preds_dir=Path(args.preds_dir),
            prompts_dir=Path(args.prompts_dir) if args.prompts_dir else None,
            model=args.model,
            output_json=Path(args.output_json) if args.output_json else None,
            output_md=Path(args.output_md) if args.output_md else None,
            input_price_per_1m=args.input_price_per_1m,
            output_price_per_1m=args.output_price_per_1m,
        )


if __name__ == "__main__":
    main()
