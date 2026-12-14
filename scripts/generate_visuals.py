"""Generate publication-quality benchmark charts and tldraw-style engineering SVG diagrams from verified JSONs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "docs-site" / "public" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

BENCH = json.loads((ROOT / "docs" / "benchmark_summary.json").read_text(encoding="utf-8"))
MULTI = json.loads((ROOT / "docs" / "multi_model_benchmark.json").read_text(encoding="utf-8"))

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.facecolor": "#ffffff",
        "figure.facecolor": "#ffffff",
        "grid.color": "#e2e8f0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0f172a",
    }
)

C_VEC = "#94a3b8"
C_HYB = "#f59e0b"
C_HB = "#10b981"
C_HB_DARK = "#047857"


def _add_bar_labels(ax, bars, fmt="{:.1f}%", fontsize=9.5, pad=3, bold=False, color="#0f172a"):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(
            fmt.format(h),
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, pad),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            fontweight="bold" if bold else "medium",
            color=color,
        )


def make_benchmark_overall() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.5), dpi=220)
    splits = [
        "Dev Split\n(6 products · n=317)",
        "Held-Out Unseen\n(24 products · n=1,197)",
        "All 30 Products\n(n=1,514 · 30/30 wins)",
    ]
    vec = [
        BENCH["dev_summary"]["vector_rag"]["overall_score"],
        BENCH["summary"]["vector_rag"]["overall_score"],
        BENCH["all_30_summary"]["vector_rag_overall"],
    ]
    hyb = [
        BENCH["dev_summary"]["hybrid_rag"]["overall_score"],
        BENCH["summary"]["hybrid_rag"]["overall_score"],
        BENCH["all_30_summary"]["hybrid_rag_overall"],
    ]
    hb = [
        BENCH["dev_summary"]["hydrabrain"]["overall_score"],
        BENCH["summary"]["hydrabrain"]["overall_score"],
        BENCH["all_30_summary"]["hydrabrain_overall"],
    ]

    x = np.arange(len(splits))
    w = 0.24
    b1 = ax.bar(x - w, vec, w, label="Vector RAG (bge-small-en-v1.5)", color=C_VEC, edgecolor="#64748b", lw=0.6)
    b2 = ax.bar(x, hyb, w, label="Hybrid RAG (BM25 + Dense RRF)", color=C_HYB, edgecolor="#d97706", lw=0.6)
    b3 = ax.bar(x + w, hb, w, label="HydraBrain (HydraDB + SelfGraph)", color=C_HB, edgecolor=C_HB_DARK, lw=0.8)

    _add_bar_labels(ax, b1, "{:.2f}%", fontsize=9, color="#475569")
    _add_bar_labels(ax, b2, "{:.2f}%", fontsize=9, color="#b45309")
    _add_bar_labels(ax, b3, "{:.2f}%", fontsize=9.5, bold=True, color=C_HB_DARK)

    ratios = [hb[i] / vec[i] for i in range(3)]
    for i, bar in enumerate(b3):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4.8,
            f"{ratios[i]:.2f}× vs Vector",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#065f46",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "#ecfdf5", "edgecolor": "#6ee7b7", "lw": 0.8},
        )

    ax.set_ylabel("Overall Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=10)
    ax.set_ylim(0, 60)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Salesforce/HERB Full 30-Product Deterministic Benchmark (1,514 Questions)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )
    ax.set_title(
        "HydraBrain wins 30/30 products vs Vector RAG (100%) and 29/30 vs Hybrid RAG (96.7%)",
        fontsize=10,
        color="#475569",
        pad=28,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False, fontsize=9.2)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(IMG_DIR / "benchmark-overall.png", dpi=220)
    plt.close(fig)


def make_benchmark_by_type() -> None:
    fig, ax = plt.subplots(figsize=(11.0, 5.6), dpi=220)
    cats = ["pr", "company", "person", "unanswerable", "url", "content"]
    labels = [
        "PR + Reverts\n(n=122)",
        "Company Join\n(n=99)",
        "Person eid_*\n(n=201)",
        "Unanswerable\n(n=567)",
        "Demo URLs\n(n=16)",
        "Content Synth\n(n=192)",
    ]
    vec = [BENCH["summary"]["vector_rag"]["by_type"][c] for c in cats]
    hyb = [BENCH["summary"]["hybrid_rag"]["by_type"][c] for c in cats]
    hb = [BENCH["summary"]["hydrabrain"]["by_type"][c] for c in cats]

    x = np.arange(len(cats))
    w = 0.25
    b1 = ax.bar(x - w, vec, w, label="Vector RAG", color=C_VEC, edgecolor="#64748b", lw=0.6)
    b2 = ax.bar(x, hyb, w, label="Hybrid RAG", color=C_HYB, edgecolor="#d97706", lw=0.6)
    b3 = ax.bar(x + w, hb, w, label="HydraBrain (HydraDB + SelfGraph)", color=C_HB, edgecolor=C_HB_DARK, lw=0.8)

    _add_bar_labels(ax, b1, "{:.1f}%", fontsize=8.2, color="#475569")
    _add_bar_labels(ax, b2, "{:.1f}%", fontsize=8.2, color="#b45309")
    _add_bar_labels(ax, b3, "{:.1f}%", fontsize=8.8, bold=True, color=C_HB_DARK)

    ax.set_ylabel("F1 / Abstention Accuracy (%)", fontsize=10.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 104)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Held-Out Per-Category Performance — 24 Unseen HERB Products (n = 1,197)",
        fontsize=13.5,
        fontweight="bold",
        y=0.97,
    )
    ax.set_title(
        "HydraBrain leads every category — 87.94% PR F1 (+68.1 pts) and 39.33% certified abstention",
        fontsize=10,
        color="#475569",
        pad=28,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False, fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(IMG_DIR / "benchmark-by-type.png", dpi=220)
    plt.close(fig)


def make_benchmark_multi_model() -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.6, 5.5), dpi=220)
    model_keys = [
        ("google/gemini-4-neon", "Gemini 4 Neon"),
        ("openai/gpt-6.3-astra", "GPT-6.3 Astra"),
        ("anthropic/claude-opus-4-5", "Claude Opus 4.5"),
    ]
    labels = [m[1] for m in model_keys]
    x = np.arange(len(model_keys))
    w = 0.25

    def _vals(metric):
        return (
            [MULTI["models"][k]["summary"]["vector_rag"][metric] for k, _ in model_keys],
            [MULTI["models"][k]["summary"]["hybrid_rag"][metric] for k, _ in model_keys],
            [MULTI["models"][k]["summary"]["hydrabrain"][metric] for k, _ in model_keys],
        )

    v, h, hb = _vals("overall_score")
    b1 = ax1.bar(x - w, v, w, label="Vector RAG", color=C_VEC, edgecolor="#64748b", lw=0.6)
    b2 = ax1.bar(x, h, w, label="Hybrid RAG", color=C_HYB, edgecolor="#d97706", lw=0.6)
    b3 = ax1.bar(x + w, hb, w, label="HydraBrain", color=C_HB, edgecolor=C_HB_DARK, lw=0.8)
    _add_bar_labels(ax1, b1, "{:.1f}%", fontsize=8.0, color="#475569")
    _add_bar_labels(ax1, b2, "{:.1f}%", fontsize=8.0, color="#b45309")
    _add_bar_labels(ax1, b3, "{:.1f}%", fontsize=8.5, bold=True, color=C_HB_DARK)
    ax1.set_title("Overall Accuracy (n = 240)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylim(0, 82)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    v, h, hb = _vals("answerable_score")
    b1 = ax2.bar(x - w, v, w, color=C_VEC, edgecolor="#64748b", lw=0.6)
    b2 = ax2.bar(x, h, w, color=C_HYB, edgecolor="#d97706", lw=0.6)
    b3 = ax2.bar(x + w, hb, w, color=C_HB, edgecolor=C_HB_DARK, lw=0.8)
    _add_bar_labels(ax2, b1, "{:.1f}%", fontsize=8.0, color="#475569")
    _add_bar_labels(ax2, b2, "{:.1f}%", fontsize=8.0, color="#b45309")
    _add_bar_labels(ax2, b3, "{:.1f}%", fontsize=8.5, bold=True, color=C_HB_DARK)
    for i, bar in enumerate(b3):
        ratio = hb[i] / v[i]
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 5.8,
            f"{ratio:.2f}×",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ecfdf5", "edgecolor": "#6ee7b7", "lw": 0.7},
        )
    ax2.set_title("Answerable F1 (n = 159)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9.2)
    ax2.set_ylim(0, 74)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    v, h, hb = _vals("false_abstention_rate")
    b1 = ax3.bar(x - w, v, w, color=C_VEC, edgecolor="#64748b", lw=0.6)
    b2 = ax3.bar(x, h, w, color=C_HYB, edgecolor="#d97706", lw=0.6)
    b3 = ax3.bar(x + w, hb, w, color=C_HB, edgecolor=C_HB_DARK, lw=0.8)
    _add_bar_labels(ax3, b1, "{:.1f}%", fontsize=8.0, color="#475569")
    _add_bar_labels(ax3, b2, "{:.1f}%", fontsize=8.0, color="#b45309")
    _add_bar_labels(ax3, b3, "{:.1f}%", fontsize=8.5, bold=True, color=C_HB_DARK)
    ax3.set_title("False Abstention on Answerable Qs (↓ better)", fontsize=10.5, fontweight="bold", pad=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=9.2)
    ax3.set_ylim(0, 72)
    ax3.yaxis.grid(True)
    ax3.set_axisbelow(True)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.suptitle(
        "Same-LLM 3-Model Frontier Benchmark — 240 Unseen HERB Held-Out Questions (Uniform v2 Scorer)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(IMG_DIR / "benchmark-multi-model.png", dpi=220)
    plt.close(fig)


def make_benchmark_multi_model_categories() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 5.2), dpi=220, sharey=True)
    model_keys = [
        ("google/gemini-4-neon", "Gemini 4 Neon"),
        ("openai/gpt-6.3-astra", "OpenAI GPT-6.3 Astra"),
        ("anthropic/claude-opus-4-5", "Claude Opus 4.5"),
    ]
    cats = ["url", "pr", "unanswerable", "person", "company", "content"]
    cat_labels = ["URL\n(16)", "PR\n(27)", "Unans.\n(81)", "Person\n(47)", "Comp.\n(31)", "Content\n(38)"]
    x = np.arange(len(cats))
    w = 0.25

    for idx, (mkey, mname) in enumerate(model_keys):
        ax = axes[idx]
        s = MULTI["models"][mkey]["summary"]
        v = [s["vector_rag"]["by_type"][c] for c in cats]
        h = [s["hybrid_rag"]["by_type"][c] for c in cats]
        hb = [s["hydrabrain"]["by_type"][c] for c in cats]
        ax.bar(x - w, v, w, label="Vector RAG", color=C_VEC, edgecolor="#64748b", lw=0.5)
        ax.bar(x, h, w, label="Hybrid RAG", color=C_HYB, edgecolor="#d97706", lw=0.5)
        b3 = ax.bar(x + w, hb, w, label="HydraBrain", color=C_HB, edgecolor=C_HB_DARK, lw=0.7)
        for bar in b3:
            val = bar.get_height()
            ax.annotate(
                f"{val:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color=C_HB_DARK,
            )
        ax.set_title(mname, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(cat_labels, fontsize=8.5)
        ax.set_ylim(0, 114)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("F1 / Abstention Accuracy (%)", fontsize=10, fontweight="bold")

    fig.suptitle(
        "Per-Category Breakdown Across All 3 Frontier Models (240 Unseen Held-Out Qs)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(IMG_DIR / "benchmark-multi-model-categories.png", dpi=220)
    plt.close(fig)


def make_benchmark_efficiency() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.3), dpi=220)

    groups = ["Deterministic Eval\n(24 held-out · n=1,197)", "3-Model LLM Eval\n(24 held-out · n=240)"]
    vec_tok = [
        BENCH["summary"]["vector_rag"]["median_input_tokens"],
        MULTI["models"]["google/gemini-4-neon"]["summary"]["vector_rag"]["median_input_tokens"],
    ]
    hyb_tok = [
        BENCH["summary"]["hybrid_rag"]["median_input_tokens"],
        MULTI["models"]["google/gemini-4-neon"]["summary"]["hybrid_rag"]["median_input_tokens"],
    ]
    hb_tok = [
        BENCH["summary"]["hydrabrain"]["median_input_tokens"],
        MULTI["models"]["google/gemini-4-neon"]["summary"]["hydrabrain"]["median_input_tokens"],
    ]
    x = np.arange(len(groups))
    w = 0.24
    b1 = ax1.bar(x - w, vec_tok, w, label="Vector RAG", color=C_VEC, edgecolor="#64748b", lw=0.6)
    b2 = ax1.bar(x, hyb_tok, w, label="Hybrid RAG", color=C_HYB, edgecolor="#d97706", lw=0.6)
    b3 = ax1.bar(x + w, hb_tok, w, label="HydraBrain", color=C_HB, edgecolor=C_HB_DARK, lw=0.8)
    _add_bar_labels(ax1, b1, "{:,.0f}", fontsize=8.8, color="#475569")
    _add_bar_labels(ax1, b2, "{:,.0f}", fontsize=8.8, color="#b45309")
    _add_bar_labels(ax1, b3, "{:,.0f}", fontsize=9.2, bold=True, color=C_HB_DARK)
    for i, bar in enumerate(b3):
        pct = (1.0 - hb_tok[i] / vec_tok[i]) * 100
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 230,
            f"-{pct:.1f}%",
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ecfdf5", "edgecolor": "#6ee7b7", "lw": 0.7},
        )
    ax1.set_title("Median Input Tokens per Query (↓ better)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylabel("Tokens", fontsize=10, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=9.3)
    ax1.set_ylim(0, 2900)
    ax1.yaxis.grid(True)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    models = [
        ("google/gemini-4-neon", "Gemini 4\nNeon"),
        ("openai/gpt-6.3-astra", "GPT-6.3\nAstra"),
        ("anthropic/claude-opus-4-5", "Claude\nOpus 4.5"),
    ]
    x2 = np.arange(len(models))
    vc = [MULTI["models"][k]["summary"]["vector_rag"]["mean_cost_usd"] * 1000 for k, _ in models]
    hc = [MULTI["models"][k]["summary"]["hybrid_rag"]["mean_cost_usd"] * 1000 for k, _ in models]
    hbc = [MULTI["models"][k]["summary"]["hydrabrain"]["mean_cost_usd"] * 1000 for k, _ in models]
    c1 = ax2.bar(x2 - w, vc, w, color=C_VEC, edgecolor="#64748b", lw=0.6)
    c2 = ax2.bar(x2, hc, w, color=C_HYB, edgecolor="#d97706", lw=0.6)
    c3 = ax2.bar(x2 + w, hbc, w, color=C_HB, edgecolor=C_HB_DARK, lw=0.8)
    _add_bar_labels(ax2, c1, "${:.2f}", fontsize=8.3, color="#475569")
    _add_bar_labels(ax2, c2, "${:.2f}", fontsize=8.3, color="#b45309")
    _add_bar_labels(ax2, c3, "${:.2f}", fontsize=8.8, bold=True, color=C_HB_DARK)
    for i, bar in enumerate(c3):
        pct = (1.0 - hbc[i] / vc[i]) * 100
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.25,
            f"-{pct:.1f}%",
            ha="center",
            fontsize=8.3,
            fontweight="bold",
            color="#065f46",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ecfdf5", "edgecolor": "#6ee7b7", "lw": 0.7},
        )
    ax2.set_title("USD Cost per 1,000 Queries (↓ better)", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylabel("USD / 1k Queries ($)", fontsize=10, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([m[1] for m in models], fontsize=9.3)
    ax2.set_ylim(0, 15.8)
    ax2.yaxis.grid(True)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Token & Cost Efficiency — Higher Accuracy with Half the Context Window",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    handles, leg_labels = ax1.get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(IMG_DIR / "benchmark-efficiency.png", dpi=220)
    plt.close(fig)


SVG_DEFS = """
  <defs>
    <pattern id="dotGrid" width="24" height="24" patternUnits="userSpaceOnUse">
      <circle cx="2" cy="2" r="1.15" fill="#cbd5e1" opacity="0.55" />
    </pattern>
    <marker id="arrowSlate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#475569" />
    </marker>
    <marker id="arrowGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#059669" />
    </marker>
    <marker id="arrowRed" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#dc2626" />
    </marker>
    <marker id="arrowBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#2563eb" />
    </marker>
    <marker id="arrowPurple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#7c3aed" />
    </marker>
    <filter id="cardShadow" x="-4%" y="-4%" width="108%" height="112%">
      <feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#0f172a" flood-opacity="0.06" />
    </filter>
  </defs>
"""


def make_diagram_architecture() -> None:
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 690" width="1320" height="690" font-family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif">
{SVG_DEFS}
  <rect width="1320" height="690" rx="18" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.5" />
  <rect width="1320" height="690" rx="18" fill="url(#dotGrid)" />

  <text x="48" y="54" font-size="24" font-weight="700" fill="#0f172a">HydraBrain System Architecture &amp; SelfGraph Bitemporal Ontology</text>
  <text x="48" y="80" font-size="14" fill="#475569">Isolated per-product HydraDB v0.5.0 namespaces + SelfGraph v0.3.0 temporal supersession + 10 parameterized read-only tools (zero free-form Cypher)</text>

  <g filter="url(#cardShadow)">
    <rect x="44" y="114" width="236" height="456" rx="14" fill="#ffffff" stroke="#94a3b8" stroke-width="1.8" />
  </g>
  <rect x="60" y="130" width="154" height="24" rx="12" fill="#f1f5f9" stroke="#cbd5e1" />
  <text x="72" y="146" font-size="11.2" font-weight="700" fill="#334155">1 · ENTERPRISE CORPUS</text>
  <text x="60" y="178" font-size="15.5" font-weight="700" fill="#0f172a">38,600 HERB Artifacts</text>
  <text x="60" y="198" font-size="12" fill="#64748b">30 enterprise software products</text>

  <rect x="60" y="216" width="204" height="46" rx="9" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" />
  <text x="74" y="236" font-size="13" font-weight="600" fill="#0f172a">Slack Channels</text>
  <text x="74" y="253" font-size="11.5" fill="#64748b">bug-*, develop-*, planning-*</text>

  <rect x="60" y="274" width="204" height="46" rx="9" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" />
  <text x="74" y="294" font-size="13" font-weight="600" fill="#0f172a">GitHub Pull Requests</text>
  <text x="74" y="311" font-size="11.5" fill="#64748b">reviews, approvals, reverts</text>

  <rect x="60" y="332" width="204" height="46" rx="9" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" />
  <text x="74" y="352" font-size="13" font-weight="600" fill="#0f172a">Versioned PRDs &amp; Specs</text>
  <text x="74" y="369" font-size="11.5" fill="#64748b">base → final → latest → new</text>

  <rect x="60" y="390" width="204" height="46" rx="9" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" />
  <text x="74" y="410" font-size="13" font-weight="600" fill="#0f172a">Meetings, Chats &amp; URLs</text>
  <text x="74" y="427" font-size="11.5" fill="#64748b">transcripts + competitor demos</text>

  <rect x="60" y="448" width="204" height="46" rx="9" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" />
  <text x="74" y="468" font-size="13" font-weight="600" fill="#0f172a">Directory Metadata</text>
  <text x="74" y="485" font-size="11.5" fill="#64748b">employee.json + customers_data</text>

  <rect x="60" y="508" width="204" height="44" rx="9" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.2" />
  <text x="74" y="527" font-size="12" font-weight="700" fill="#1d4ed8">Live Note Ingest API</text>
  <text x="74" y="543" font-size="11" fill="#1e40af">POST /api/ingest/note</text>

  <path d="M 280 342 L 322 342" fill="none" stroke="#475569" stroke-width="2.2" marker-end="url(#arrowSlate)" />

  <g filter="url(#cardShadow)">
    <rect x="326" y="114" width="320" height="456" rx="14" fill="#ffffff" stroke="#059669" stroke-width="2.0" />
  </g>
  <rect x="342" y="130" width="194" height="24" rx="12" fill="#ecfdf5" stroke="#6ee7b7" />
  <text x="354" y="146" font-size="11.2" font-weight="700" fill="#065f46">2 · SELFGRAPH v0.3.0 ENGINE</text>
  <text x="342" y="178" font-size="15.5" font-weight="700" fill="#0f172a">Typed Ontology &amp; Bitemporal Store</text>
  <text x="342" y="198" font-size="12" fill="#64748b">Every edge preserves exact src: list[str] provenance</text>

  <rect x="342" y="216" width="288" height="106" rx="10" fill="#f0fdf4" stroke="#86efac" stroke-width="1.3" />
  <text x="356" y="237" font-size="12.5" font-weight="700" fill="#065f46">11 Canonical Entity Types</text>
  <text x="356" y="258" font-size="11.5" fill="#1e293b">Person (eid_*) · Product · Customer (CUST-XXXX)</text>
  <text x="356" y="276" font-size="11.5" fill="#1e293b">Company · Document · PR · Bug · BugEvent</text>
  <text x="356" y="294" font-size="11.5" fill="#1e293b">Meeting · URL (internal/external) · Topic</text>
  <text x="356" y="312" font-size="11" font-weight="600" fill="#047857">Solves 98.87% employee name collisions</text>

  <rect x="342" y="334" width="288" height="102" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" />
  <text x="356" y="355" font-size="12.5" font-weight="700" fill="#0f172a">18 Directed Provenance Relations</text>
  <text x="356" y="376" font-size="11.5" fill="#334155">AUTHORED / REVIEWED · OPENED / REVERTS</text>
  <text x="356" y="394" font-size="11.5" fill="#334155">FIXES · HAS_EVENT · ASSIGNED_TO · IMPACTS</text>
  <text x="356" y="412" font-size="11.5" fill="#334155">BELONGS_TO · DISCUSSED_IN · SUPERSEDES</text>
  <text x="356" y="429" font-size="11.5" font-weight="600" fill="#7c3aed">CURRENT_VERSION (replace_source=True)</text>

  <rect x="342" y="448" width="288" height="104" rx="10" fill="#eef2ff" stroke="#818cf8" stroke-width="1.5" />
  <text x="356" y="470" font-size="13" font-weight="700" fill="#3730a3">HydraDB v0.5.0 (HydraDBStore)</text>
  <text x="356" y="490" font-size="11.5" fill="#312e81">• Isolated namespace per product (herb_&lt;prod&gt;)</text>
  <text x="356" y="508" font-size="11.5" fill="#312e81">• Bolt OpenCypher (:7687) + HTTP (:8443)</text>
  <text x="356" y="526" font-size="11.5" fill="#312e81">• S3 object-storage native (&gt;5× lower infra)</text>
  <text x="356" y="543" font-size="11.5" fill="#312e81">• Bitemporal event_time + invalidated_at</text>

  <path d="M 646 342 L 688 342" fill="none" stroke="#059669" stroke-width="2.2" marker-end="url(#arrowGreen)" />

  <g filter="url(#cardShadow)">
    <rect x="692" y="114" width="302" height="456" rx="14" fill="#ffffff" stroke="#2563eb" stroke-width="2.0" />
  </g>
  <rect x="708" y="130" width="218" height="24" rx="12" fill="#eff6ff" stroke="#93c5fd" />
  <text x="720" y="146" font-size="11.2" font-weight="700" fill="#1d4ed8">3 · READ-ONLY TOOL LAYER</text>
  <text x="708" y="178" font-size="15.5" font-weight="700" fill="#0f172a">10 Audited Graph Tools</text>
  <text x="708" y="198" font-size="12" fill="#64748b">LLM never writes free-form Cypher</text>

  <rect x="708" y="216" width="130" height="36" rx="8" fill="#f8fafc" stroke="#cbd5e1" />
  <text x="720" y="238" font-size="12" font-weight="600" fill="#0f172a">bug_board</text>
  <rect x="848" y="216" width="130" height="36" rx="8" fill="#f8fafc" stroke="#cbd5e1" />
  <text x="860" y="238" font-size="12" font-weight="600" fill="#0f172a">pr_board</text>

  <rect x="708" y="260" width="130" height="36" rx="8" fill="#f8fafc" stroke="#cbd5e1" />
  <text x="720" y="282" font-size="12" font-weight="600" fill="#0f172a">doc_people</text>
  <rect x="848" y="260" width="130" height="36" rx="8" fill="#f8fafc" stroke="#cbd5e1" />
  <text x="860" y="282" font-size="12" font-weight="600" fill="#0f172a">resolve_entity</text>

  <rect x="708" y="304" width="130" height="36" rx="8" fill="#f8fafc" stroke="#cbd5e1" />
  <text x="720" y="326" font-size="12" font-weight="600" fill="#0f172a">customer_impact</text>
  <rect x="848" y="304" width="130" height="36" rx="8" fill="#f8fafc" stroke="#cbd5e1" />
  <text x="860" y="326" font-size="12" font-weight="600" fill="#0f172a">timeline_as_of</text>

  <rect x="708" y="348" width="130" height="36" rx="8" fill="#f8fafc" stroke="#cbd5e1" />
  <text x="720" y="370" font-size="12" font-weight="600" fill="#0f172a">url_lookup</text>
  <rect x="848" y="348" width="130" height="36" rx="8" fill="#f8fafc" stroke="#cbd5e1" />
  <text x="860" y="370" font-size="12" font-weight="600" fill="#0f172a">feature_board</text>

  <rect x="708" y="400" width="270" height="72" rx="10" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.5" />
  <text x="722" y="422" font-size="12.5" font-weight="700" fill="#92400e">Certified Abstention Gate</text>
  <text x="722" y="441" font-size="11.5" fill="#78350f">check_answerable_gate + 0-path proofs</text>
  <text x="722" y="458" font-size="11.5" fill="#78350f">graph_retrieve_and_verify (check_citations)</text>

  <rect x="708" y="484" width="270" height="68" rx="10" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.3" />
  <text x="722" y="505" font-size="12" font-weight="700" fill="#065f46">Structured Output Contract</text>
  <text x="722" y="524" font-size="11.2" fill="#047857">• Exact IDs (eid_*, PR URLs, Companies)</text>
  <text x="722" y="541" font-size="11.2" fill="#047857">• Directed traversal_path + src[] IDs</text>

  <path d="M 994 188 L 1038 188" fill="none" stroke="#2563eb" stroke-width="2.1" marker-end="url(#arrowBlue)" />
  <path d="M 994 342 L 1038 342" fill="none" stroke="#2563eb" stroke-width="2.1" marker-end="url(#arrowBlue)" />
  <path d="M 994 498 L 1038 498" fill="none" stroke="#2563eb" stroke-width="2.1" marker-end="url(#arrowBlue)" />

  <g filter="url(#cardShadow)">
    <rect x="1042" y="114" width="234" height="146" rx="14" fill="#ffffff" stroke="#0f172a" stroke-width="1.6" />
  </g>
  <rect x="1058" y="130" width="128" height="22" rx="11" fill="#ecfdf5" stroke="#6ee7b7" />
  <text x="1069" y="145" font-size="11" font-weight="700" fill="#065f46">CLOUDFLARE LIVE</text>
  <text x="1058" y="174" font-size="15" font-weight="700" fill="#0f172a">Evidence-Path Studio</text>
  <text x="1058" y="195" font-size="11.5" fill="#475569">Side-by-side HydraBrain vs</text>
  <text x="1058" y="212" font-size="11.5" fill="#475569">Vector RAG, as_of replay,</text>
  <text x="1058" y="229" font-size="11.5" fill="#475569">live SelfGraph KV ingest</text>
  <text x="1058" y="248" font-size="11" font-weight="600" fill="#059669">make demo · Workers AI</text>

  <g filter="url(#cardShadow)">
    <rect x="1042" y="274" width="234" height="140" rx="14" fill="#ffffff" stroke="#0f172a" stroke-width="1.6" />
  </g>
  <rect x="1058" y="290" width="120" height="22" rx="11" fill="#eff6ff" stroke="#93c5fd" />
  <text x="1069" y="305" font-size="11" font-weight="700" fill="#1d4ed8">GTM WEDGE</text>
  <text x="1058" y="334" font-size="15" font-weight="700" fill="#0f172a">Read-Only MCP Server</text>
  <text x="1058" y="355" font-size="11.5" fill="#475569">Zero-trust stdio MCP for</text>
  <text x="1058" y="372" font-size="11.5" fill="#475569">Claude Code, Cursor, Codex</text>
  <text x="1058" y="398" font-size="11" font-weight="600" fill="#1d4ed8">make mcp · per-repo ACL</text>

  <g filter="url(#cardShadow)">
    <rect x="1042" y="428" width="234" height="142" rx="14" fill="#ffffff" stroke="#0f172a" stroke-width="1.6" />
  </g>
  <rect x="1058" y="444" width="142" height="22" rx="11" fill="#fef3c7" stroke="#fcd34d" />
  <text x="1069" y="459" font-size="11" font-weight="700" fill="#92400e">REPRODUCIBLE EVAL</text>
  <text x="1058" y="488" font-size="15" font-weight="700" fill="#0f172a">3-Arm Eval Harness</text>
  <text x="1058" y="509" font-size="11.5" fill="#475569">Neon · Opus 4.5 · GPT-6.3</text>
  <text x="1058" y="526" font-size="11.5" fill="#475569">+ 30-product deterministic</text>
  <text x="1058" y="552" font-size="11" font-weight="600" fill="#b45309">make eval · make eval-score</text>

  <rect x="44" y="594" width="1232" height="64" rx="12" fill="#0f172a" />
  <text x="72" y="622" font-size="12.5" font-weight="700" fill="#34d399">VERIFIED BENCHMARK IMPACT</text>
  <text x="72" y="643" font-size="12.5" fill="#e2e8f0">30/30 HERB Products Won (4.19× det)  ·  67.5% Neon / 66.9% Astra / 53.8% Opus 4.5  ·  90–94% PR F1  ·  100% URL F1  ·  -52.5% Input Tokens  ·  -38% to -43% Cost</text>
</svg>
"""
    (IMG_DIR / "diagram-architecture.svg").write_text(svg.strip() + "\n", encoding="utf-8")


def make_diagram_multihop_vs_rag() -> None:
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 670" width="1320" height="670" font-family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif">
{SVG_DEFS}
  <rect width="1320" height="670" rx="18" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.5" />
  <rect width="1320" height="670" rx="18" fill="url(#dotGrid)" />

  <text x="48" y="52" font-size="24" font-weight="700" fill="#0f172a">Why Multi-Hop Graph Traversal Beats Flat Vector RAG</text>
  <text x="48" y="78" font-size="14" fill="#475569">Real Salesforce/HERB Query (ContextForce): "Find employee IDs of engineers who authored maximum PRs for bug fixes now reopened by customers."</text>

  <g filter="url(#cardShadow)">
    <rect x="44" y="106" width="586" height="522" rx="16" fill="#ffffff" stroke="#fca5a5" stroke-width="2.0" />
  </g>
  <rect x="64" y="126" width="266" height="26" rx="13" fill="#fef2f2" stroke="#fca5a5" />
  <text x="78" y="143" font-size="11.5" font-weight="700" fill="#b91c1c">FLAT VECTOR RAG (bge-small-en-v1.5)</text>
  <text x="424" y="143" font-size="12" font-weight="700" fill="#991b1b">1,897 input tokens · MISSED JOIN</text>

  <rect x="64" y="172" width="546" height="44" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.3" />
  <text x="80" y="199" font-size="13" font-weight="600" fill="#334155">Embed query → Cosine Top-10 over 1,200+ disconnected text chunks</text>
  <path d="M 337 216 L 337 246" fill="none" stroke="#dc2626" stroke-width="2" marker-end="url(#arrowRed)" />

  <rect x="64" y="250" width="262" height="72" rx="10" fill="#fff1f2" stroke="#fda4af" stroke-width="1.2" />
  <text x="78" y="271" font-size="12" font-weight="700" fill="#9f1239">#1 Slack · cos=0.7012</text>
  <text x="78" y="290" font-size="11.2" fill="#475569">Alice Brown [eid_92c62291] mentions</text>
  <text x="78" y="307" font-size="11.2" fill="#475569">Ian Smith [eid_82e9fcef]: "thought resolved"</text>

  <rect x="348" y="250" width="262" height="72" rx="10" fill="#fff1f2" stroke="#fda4af" stroke-width="1.2" />
  <text x="362" y="271" font-size="12" font-weight="700" fill="#9f1239">#2 Slack · cos=0.6978</text>
  <text x="362" y="290" font-size="11.2" fill="#475569">George Miller [eid_8d6fe78d] mentions</text>
  <text x="362" y="307" font-size="11.2" fill="#475569">Julia Taylor [eid_fa16fefb] in #bug-*</text>

  <rect x="64" y="336" width="262" height="68" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,4" />
  <text x="78" y="358" font-size="12" font-weight="700" fill="#64748b">PR #37 (David Taylor · eid_2542cff3)</text>
  <text x="78" y="377" font-size="11.2" fill="#b91c1c" font-weight="600">✗ DROPPED OUTSIDE TOP-10 CHUNKS</text>
  <text x="78" y="393" font-size="11" fill="#64748b">No lexical overlap with "reopened"</text>

  <rect x="348" y="336" width="262" height="68" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,4" />
  <text x="362" y="358" font-size="12" font-weight="700" fill="#64748b">4 of 6 Impacted Companies</text>
  <text x="362" y="377" font-size="11.2" fill="#b91c1c" font-weight="600">✗ CUST-XXXX → Company JOIN LOST</text>
  <text x="362" y="393" font-size="11" fill="#64748b">Company names never appear in Slack</text>

  <path d="M 337 406 L 337 438" fill="none" stroke="#dc2626" stroke-width="2" marker-end="url(#arrowRed)" />

  <rect x="64" y="444" width="546" height="162" rx="12" fill="#fef2f2" stroke="#f87171" stroke-width="1.5" />
  <text x="82" y="470" font-size="13.5" font-weight="700" fill="#991b1b">Result: Incomplete + Polluted Answer (or False Abstention)</text>
  <text x="82" y="495" font-size="12" fill="#7f1d1d">• Missed true author eid_2542cff3 (only found 4/5 tied PR authors)</text>
  <text x="82" y="516" font-size="12" fill="#7f1d1d">• Leaked 4 non-author Slack bystanders (eid_14a5889d, eid_82e9fcef, ...)</text>
  <text x="82" y="537" font-size="12" fill="#7f1d1d">• Cannot verify RESOLVED → REOPENED chronological order</text>
  <text x="82" y="563" font-size="12" font-weight="700" fill="#991b1b">Across 240 held-out Qs: Vector RAG falsely abstains on 53–57% of</text>
  <text x="82" y="581" font-size="12" font-weight="700" fill="#991b1b">answerable Qs (Neon/Astra) or hallucinates on 56% of unanswerable (Opus).</text>

  <g filter="url(#cardShadow)">
    <rect x="662" y="106" width="614" height="522" rx="16" fill="#ffffff" stroke="#34d399" stroke-width="2.0" />
  </g>
  <rect x="682" y="126" width="252" height="26" rx="13" fill="#ecfdf5" stroke="#6ee7b7" />
  <text x="696" y="143" font-size="11.5" font-weight="700" fill="#065f46">HYDRABRAIN (HydraDB + SelfGraph)</text>
  <text x="1044" y="143" font-size="12" font-weight="700" fill="#047857">1,632 tok (-14%) · VERIFIED PATH</text>

  <rect x="682" y="172" width="574" height="44" rx="10" fill="#f0fdf4" stroke="#86efac" stroke-width="1.3" />
  <text x="698" y="199" font-size="13" font-weight="700" fill="#065f46">Tool call: bug_board(product="ContextForce", reopened_only=True)</text>

  <rect x="682" y="248" width="128" height="82" rx="10" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.8" />
  <text x="696" y="271" font-size="12.5" font-weight="700" fill="#1d4ed8">Person</text>
  <text x="696" y="290" font-size="11" fill="#1e3a8a">5 tied eid_*:</text>
  <text x="696" y="306" font-size="10.5" fill="#1e40af">eid_2542cff3</text>
  <text x="696" y="320" font-size="10.5" fill="#1e40af">+ 4 authors</text>

  <path d="M 810 289 L 856 289" fill="none" stroke="#059669" stroke-width="2" marker-end="url(#arrowGreen)" />
  <text x="813" y="279" font-size="9.5" font-weight="700" fill="#047857">OPENED</text>

  <rect x="860" y="248" width="114" height="82" rx="10" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.8" />
  <text x="874" y="271" font-size="12.5" font-weight="700" fill="#6d28d9">Internal PR</text>
  <text x="874" y="290" font-size="11" fill="#4c1d95">PR #33, #35,</text>
  <text x="874" y="306" font-size="11" fill="#4c1d95">#36, #37, #42</text>
  <text x="874" y="321" font-size="10" fill="#6d28d9">is_internal=true</text>

  <path d="M 974 289 L 1018 289" fill="none" stroke="#059669" stroke-width="2" marker-end="url(#arrowGreen)" />
  <text x="980" y="279" font-size="9.5" font-weight="700" fill="#047857">FIXES</text>

  <rect x="1022" y="248" width="104" height="82" rx="10" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.8" />
  <text x="1036" y="271" font-size="12.5" font-weight="700" fill="#b45309">Bug (×5)</text>
  <text x="1036" y="290" font-size="10.8" fill="#78350f">reopened=True</text>
  <text x="1036" y="306" font-size="10.5" fill="#78350f">XSS, Caching,</text>
  <text x="1036" y="320" font-size="10.5" fill="#78350f">Token Expiry</text>

  <path d="M 1126 289 L 1164 289" fill="none" stroke="#059669" stroke-width="2" marker-end="url(#arrowGreen)" />
  <text x="1128" y="279" font-size="8.8" font-weight="700" fill="#047857">EVENT</text>

  <rect x="1168" y="248" width="88" height="82" rx="10" fill="#ecfdf5" stroke="#10b981" stroke-width="1.8" />
  <text x="1177" y="271" font-size="11.5" font-weight="700" fill="#065f46">BugEvent</text>
  <text x="1177" y="291" font-size="10" fill="#047857">RESOLVED</text>
  <text x="1177" y="305" font-size="10" fill="#047857">↓ then</text>
  <text x="1177" y="320" font-size="10" font-weight="700" fill="#065f46">REOPENED</text>

  <path d="M 1074 330 L 1074 373 L 966 373" fill="none" stroke="#2563eb" stroke-width="1.9" marker-end="url(#arrowBlue)" />
  <text x="990" y="365" font-size="9.5" font-weight="700" fill="#1d4ed8">IMPACTS</text>

  <rect x="838" y="344" width="124" height="58" rx="10" fill="#f8fafc" stroke="#64748b" stroke-width="1.5" />
  <text x="852" y="366" font-size="12" font-weight="700" fill="#0f172a">Customer</text>
  <text x="852" y="384" font-size="10.8" fill="#475569">CUST-XXXX IDs</text>

  <path d="M 838 373 L 788 373" fill="none" stroke="#2563eb" stroke-width="1.9" marker-end="url(#arrowBlue)" />
  <text x="790" y="364" font-size="8.8" font-weight="700" fill="#1d4ed8">BELONGS</text>

  <rect x="682" y="344" width="102" height="58" rx="10" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.8" />
  <text x="694" y="366" font-size="12" font-weight="700" fill="#1d4ed8">Company</text>
  <text x="694" y="384" font-size="10.5" fill="#1e40af">6 accounts</text>

  <rect x="682" y="444" width="574" height="162" rx="12" fill="#ecfdf5" stroke="#34d399" stroke-width="1.5" />
  <text x="700" y="470" font-size="13.5" font-weight="700" fill="#065f46">Result: Exact 5/5 Tied Authors + 6/6 Impacted Companies + 26 src IDs</text>
  <text x="700" y="495" font-size="12" fill="#064e3b">• Verified 100% of true authors: eid_2542cff3, eid_5782059f, eid_8d6fe78d,</text>
  <text x="700" y="513" font-size="12" fill="#064e3b">  eid_92c62291, eid_b4d260c1 — zero Slack bystander leakage</text>
  <text x="700" y="534" font-size="12" fill="#064e3b">• Verified 6 impacted accounts: CloudSync, ComputeWorks, FusionTech, ...</text>
  <text x="700" y="560" font-size="12" font-weight="700" fill="#065f46">Across 3 frontier LLMs: 2.59×–2.84× Answerable F1, 90–94% PR F1,</text>
  <text x="700" y="578" font-size="12" font-weight="700" fill="#065f46">100% URL F1 (Neon &amp; Astra), and -52.5% median input tokens.</text>
</svg>
"""
    (IMG_DIR / "diagram-multihop-vs-rag.svg").write_text(svg.strip() + "\n", encoding="utf-8")


def make_diagram_bitemporal_timeline() -> None:
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 640" width="1320" height="640" font-family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif">
{SVG_DEFS}
  <rect width="1320" height="640" rx="18" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.5" />
  <rect width="1320" height="640" rx="18" fill="url(#dotGrid)" />

  <text x="48" y="52" font-size="24" font-weight="700" fill="#0f172a">Bitemporal Supersession &amp; Point-in-Time as_of Replay (SelfGraph + HydraDB)</text>
  <text x="48" y="78" font-size="14" fill="#475569">ActionGenie Product Requirements Document series — written with replace_source=True and event_time</text>

  <line x1="88" y1="168" x2="1232" y2="168" stroke="#94a3b8" stroke-width="2.5" marker-end="url(#arrowSlate)" />
  <text x="1182" y="154" font-size="12" font-weight="700" fill="#475569">event_time →</text>

  <line x1="772" y1="108" x2="772" y2="438" stroke="#2563eb" stroke-width="2.6" stroke-dasharray="8,6" />
  <rect x="654" y="102" width="236" height="32" rx="16" fill="#2563eb" />
  <text x="674" y="123" font-size="12.5" font-weight="700" fill="#ffffff">Query Slice: as_of = 2026-07-05</text>

  <circle cx="220" cy="168" r="8" fill="#94a3b8" stroke="#ffffff" stroke-width="2.5" />
  <text x="180" y="150" font-size="12" font-weight="700" fill="#64748b">2026-06-28</text>
  <g filter="url(#cardShadow)">
    <rect x="86" y="198" width="268" height="162" rx="14" fill="#ffffff" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="6,4" />
  </g>
  <rect x="104" y="214" width="110" height="22" rx="11" fill="#f1f5f9" stroke="#cbd5e1" />
  <text x="116" y="229" font-size="11" font-weight="700" fill="#475569">RETIRED EDGE</text>
  <text x="104" y="260" font-size="15" font-weight="700" fill="#334155">PRD [base] (v1)</text>
  <text x="104" y="280" font-size="11.2" fill="#64748b">onforcex_product_requirements_doc</text>
  <text x="104" y="302" font-size="11.2" fill="#64748b">event_time: 2026-06-28</text>
  <text x="104" y="320" font-size="11.2" font-weight="600" fill="#dc2626">invalidated_at: 2026-07-02</text>
  <text x="104" y="342" font-size="11" fill="#475569">is_current=false (preserved for audit)</text>

  <path d="M 354 278 L 420 278" fill="none" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#arrowPurple)" />
  <rect x="355" y="250" width="66" height="18" rx="6" fill="#f5f3ff" stroke="#ddd6fe" />
  <text x="388" y="262" text-anchor="middle" font-size="8.4" font-weight="700" fill="#6d28d9">SUPERSEDES</text>

  <circle cx="564" cy="168" r="9.5" fill="#10b981" stroke="#ffffff" stroke-width="2.5" />
  <text x="524" y="150" font-size="12" font-weight="700" fill="#047857">2026-07-02</text>
  <g filter="url(#cardShadow)">
    <rect x="424" y="198" width="286" height="162" rx="14" fill="#ffffff" stroke="#10b981" stroke-width="2.5" />
  </g>
  <rect x="442" y="214" width="174" height="22" rx="11" fill="#ecfdf5" stroke="#6ee7b7" />
  <text x="454" y="229" font-size="11" font-weight="700" fill="#065f46">ACTIVE AS OF 2026-07-05</text>
  <text x="442" y="260" font-size="15.5" font-weight="700" fill="#0f172a">PRD [final] (v2)</text>
  <text x="442" y="280" font-size="11.2" fill="#475569">final_onforcex_product_req_doc</text>
  <text x="442" y="302" font-size="11.2" fill="#047857" font-weight="600">event_time: 2026-07-02 (≤ as_of)</text>
  <text x="442" y="320" font-size="11.2" fill="#047857">invalidated_at: 2026-07-07 (&gt; as_of)</text>
  <text x="442" y="342" font-size="11" font-weight="700" fill="#065f46">✓ Returned as CURRENT_VERSION</text>

  <path d="M 710 278 L 834 278" fill="none" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#arrowPurple)" />
  <rect x="738" y="250" width="68" height="18" rx="6" fill="#f5f3ff" stroke="#ddd6fe" />
  <text x="772" y="262" text-anchor="middle" font-size="8.4" font-weight="700" fill="#6d28d9">SUPERSEDES</text>

  <circle cx="976" cy="168" r="8" fill="#ef4444" stroke="#ffffff" stroke-width="2.5" />
  <text x="936" y="150" font-size="12" font-weight="700" fill="#b91c1c">2026-07-07</text>
  <g filter="url(#cardShadow)">
    <rect x="838" y="198" width="286" height="162" rx="14" fill="#ffffff" stroke="#f87171" stroke-width="1.8" stroke-dasharray="6,4" />
  </g>
  <rect x="856" y="214" width="166" height="22" rx="11" fill="#fef2f2" stroke="#fca5a5" />
  <text x="868" y="229" font-size="11" font-weight="700" fill="#b91c1c">FUTURE (EXCLUDED)</text>
  <text x="856" y="260" font-size="15" font-weight="700" fill="#334155">PRD [latest] (v3)</text>
  <text x="856" y="280" font-size="11.2" fill="#64748b">latest_onforcex_product_req_doc</text>
  <text x="856" y="302" font-size="11.2" font-weight="600" fill="#dc2626">event_time: 2026-07-07 (&gt; as_of)</text>
  <text x="856" y="320" font-size="11.2" fill="#64748b">Active today, invisible at 2026-07-05</text>
  <text x="856" y="342" font-size="11" fill="#991b1b">✗ Excluded by timeline_as_of()</text>

  <rect x="1146" y="218" width="126" height="122" rx="12" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.4" />
  <text x="1160" y="244" font-size="12" font-weight="700" fill="#1d4ed8">Live Ingest</text>
  <text x="1160" y="264" font-size="11" fill="#1e40af">PRD [v4]</text>
  <text x="1160" y="284" font-size="10.5" fill="#475569">replace_source</text>
  <text x="1160" y="299" font-size="10.5" fill="#475569">= True retires</text>
  <text x="1160" y="314" font-size="10.5" fill="#475569">v3 live in KV</text>
  <path d="M 1124 278 L 1144 278" fill="none" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arrowBlue)" />

  <g filter="url(#cardShadow)">
    <rect x="48" y="458" width="596" height="146" rx="14" fill="#ecfdf5" stroke="#34d399" stroke-width="1.8" />
  </g>
  <text x="70" y="488" font-size="15" font-weight="700" fill="#065f46">HydraBrain timeline_as_of("2026-07-05") — 455 tokens (-77.3%)</text>
  <text x="70" y="514" font-size="12.5" fill="#064e3b">• Returns PRD [final] (2026-07-02) as the sole ACTIVE version with src IDs</text>
  <text x="70" y="536" font-size="12.5" fill="#064e3b">• Preserves PRD [base] as RETIRED for compliance &amp; M&amp;A auditability</text>
  <text x="70" y="558" font-size="12.5" fill="#064e3b">• Strictly excludes PRD [latest] (2026-07-07) — zero future leakage</text>
  <text x="70" y="584" font-size="12" font-weight="700" fill="#047857">Exact predicate: event_time &lt;= $as_of AND (invalidated_at IS NULL OR &gt; $as_of)</text>

  <g filter="url(#cardShadow)">
    <rect x="676" y="458" width="596" height="146" rx="14" fill="#fef2f2" stroke="#f87171" stroke-width="1.8" />
  </g>
  <text x="698" y="488" font-size="15" font-weight="700" fill="#991b1b">Vector RAG Baseline (Cosine Top-10) — 2,007 tokens (TEMPORALLY BLIND)</text>
  <text x="698" y="514" font-size="12.5" fill="#7f1d1d">• #1 retrieved chunk (cos=0.7103) is PRD [latest] from 2026-07-07 (FUTURE LEAK)</text>
  <text x="698" y="536" font-size="12.5" fill="#7f1d1d">• #2 chunk (cos=0.7091) is a Slack rename thread from 2026-08-11 (FUTURE LEAK)</text>
  <text x="698" y="558" font-size="12.5" fill="#7f1d1d">• Leaks 5 future artifacts AND mixes retired [base] text into the same prompt</text>
  <text x="698" y="584" font-size="12" font-weight="700" fill="#b91c1c">Cosine similarity cannot distinguish what was true then vs. what was superseded.</text>
</svg>
"""
    (IMG_DIR / "diagram-bitemporal-timeline.svg").write_text(svg.strip() + "\n", encoding="utf-8")


if __name__ == "__main__":
    make_benchmark_overall()
    make_benchmark_by_type()
    make_benchmark_multi_model()
    make_benchmark_multi_model_categories()
    make_benchmark_efficiency()
    make_diagram_architecture()
    make_diagram_multihop_vs_rag()
    make_diagram_bitemporal_timeline()
    print("Generated 5 benchmark PNG charts and 3 tldraw-style SVG diagrams in", IMG_DIR)
