"""Merge sharded 30-product Salesforce/HERB evaluation JSONs into canonical dev/held_out/all reports."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

from hydrabrain.data.loader import DEV_PRODUCTS


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    ans = [r for r in rows if not r['is_unanswerable']]
    unans = [r for r in rows if r['is_unanswerable']]
    by_type: dict[str, dict[str, Any]] = {}
    for t in sorted({r['q_type'] for r in rows}):
        sub = [r['score'] for r in rows if r['q_type'] == t]
        by_type[t] = {'n': len(sub), 'score': round(100.0 * sum(sub) / len(sub), 2)}
    latencies = sorted(r['total_ms'] for r in rows)
    p50 = latencies[len(latencies) // 2]
    p95 = latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))]
    return {
        'n_questions': len(rows),
        'n_answerable': len(ans),
        'n_unanswerable': len(unans),
        'overall_score': round(100.0 * sum(r['score'] for r in rows) / len(rows), 2),
        'answerable_score': round(100.0 * sum(r['score'] for r in ans) / len(ans), 2) if ans else 0.0,
        'unanswerable_abstention': round(100.0 * sum(r['score'] for r in unans) / len(unans), 2) if unans else 0.0,
        'by_type': {k: v['score'] for k, v in by_type.items()},
        'by_type_detail': by_type,
        'false_abstention_rate': round(100.0 * sum(1 for r in ans if r.get('abstained')) / len(ans), 2) if ans else 0.0,
        'median_input_tokens': int(statistics.median(r['input_tokens'] for r in rows)),
        'mean_input_tokens': round(sum(r['input_tokens'] for r in rows) / len(rows), 1),
        'median_output_tokens': int(statistics.median(r.get('output_tokens', 0) for r in rows)),
        'mean_output_tokens': round(sum(r.get('output_tokens', 0) for r in rows) / len(rows), 1),
        'total_input_tokens': sum(r['input_tokens'] for r in rows),
        'total_output_tokens': sum(r.get('output_tokens', 0) for r in rows),
        'mean_cost_usd': round(sum(r['cost_usd'] for r in rows) / len(rows), 6),
        'total_cost_usd': round(sum(r['cost_usd'] for r in rows), 6),
        'p50_latency_ms': round(p50, 1),
        'p95_latency_ms': round(p95, 1),
    }


def merge_shards(shard_paths: list[Path], out_path: Path) -> dict[str, Any]:
    arms = ('vector_rag', 'hybrid_rag', 'hydrabrain')
    combined: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}
    products: list[str] = []
    mode = 'deterministic_eval'
    model = 'gpt-4o-mini'
    for p in shard_paths:
        d = json.loads(p.read_text())
        mode = d.get('mode', mode)
        model = d.get('model', model)
        products.extend(d.get('products', []))
        for a in arms:
            combined[a].extend(d['results'][a])

    dev_set = set(DEV_PRODUCTS)
    split_summaries: dict[str, dict[str, Any]] = {}
    for split_name, pred in (
        ('all_30', lambda r: True),
        ('dev_6', lambda r: r['product'] in dev_set),
        ('held_out_24', lambda r: r['product'] not in dev_set),
    ):
        split_summaries[split_name] = {
            a: summarize_rows([r for r in combined[a] if pred(r)]) for a in arms
        }

    per_product: dict[str, dict[str, float]] = {}
    for prod in sorted(set(products)):
        per_product[prod] = {
            a: summarize_rows([r for r in combined[a] if r['product'] == prod])['overall_score']
            for a in arms
        }

    payload = {
        'split': 'all_30 (6 dev + 24 held_out)',
        'products': sorted(set(products)),
        'mode': mode,
        'model': model,
        'summary': split_summaries['held_out_24'],
        'splits': split_summaries,
        'per_product': per_product,
        'results': combined,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    return payload


if __name__ == '__main__':
    paths = [Path(p) for p in sys.argv[1:-1]]
    out = Path(sys.argv[-1])
    res = merge_shards(paths, out)
    print(json.dumps(res['splits'], indent=2))
