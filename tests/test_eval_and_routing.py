"""Unit tests for multi-provider LLM selection, native tool-calling loop, pr_board routing, metrics, and batch_eval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from hydrabrain.baseline.rag import AsyncLLMAdapter, ModelPricing, compute_cost_usd
from hydrabrain.eval.batch_eval import (
    build_stratified_manifest,
    format_markdown_report,
    score_batch_predictions,
)
from hydrabrain.eval.runner import (
    ArmQuestionResult,
    extract_pr_topic_hint,
    resolve_llm_config,
    route_hydrabrain_deterministic,
    run_hydrabrain_tool_agent,
    summarize_arm,
)
from hydrabrain.tools.graph_tools import HydraBrainTools


def test_resolve_llm_config_providers_and_local_base_url() -> None:
    assert resolve_llm_config(env={}) is None

    cfg_local = resolve_llm_config(
        env={"LLM_BASE_URL": "http://127.0.0.1:11434/v1", "LLM_MODEL": "qwen2.5:14b"}
    )
    assert cfg_local == ("openai_compat", "qwen2.5:14b", "http://127.0.0.1:11434/v1")

    cfg_gem = resolve_llm_config(
        env={
            "OPENAI_API_KEY": "sk-oa",
            "GEMINI_API_KEY": "gm-key",
            "LLM_MODEL": "google/gemini-4-neon",
        }
    )
    assert cfg_gem == ("gemini", "gemini-4-neon", None)

    cfg_ant = resolve_llm_config(
        env={
            "OPENAI_API_KEY": "sk-oa",
            "ANTHROPIC_API_KEY": "ant-key",
            "LLM_MODEL": "claude-opus-4-5",
        }
    )
    assert cfg_ant == ("anthropic", "claude-opus-4-5", None)

    cfg_oa = resolve_llm_config(
        env={"OPENAI_API_KEY": "sk-oa", "LLM_MODEL": "gpt-5.2"}
    )
    assert cfg_oa == ("openai", "gpt-5.2", None)

    cfg_or = resolve_llm_config(
        env={"OPENROUTER_API_KEY": "or-key", "LLM_MODEL": "anthropic/claude-opus-4-5"}
    )
    assert cfg_or == ("openrouter", "anthropic/claude-opus-4-5", None)

    cfg_override = resolve_llm_config(
        provider="openrouter",
        model="google/gemini-4-neon",
        env={"GEMINI_API_KEY": "gm-key", "OPENROUTER_API_KEY": "or-key"},
    )
    assert cfg_override == ("openrouter", "google/gemini-4-neon", None)


@pytest.mark.asyncio
async def test_local_openai_compat_adapter_keyless_and_tool_calling() -> None:
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), dict(request.headers), body))
        if len(captured) == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "pr_board",
                                            "arguments": json.dumps(
                                                {"topic_query": "database optimization", "approved": True}
                                            ),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 110, "completion_tokens": 22, "total_tokens": 132},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": "Approved PR: https://github.com/salesforce/extAIX/pull/1 [pr_1]",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 180, "completion_tokens": 19, "total_tokens": 199},
            },
        )

    adapter = AsyncLLMAdapter(
        provider="openai_compat",
        model="qwen2.5:14b",
        base_url="http://127.0.0.1:11434/v1",
        http_transport=httpx.MockTransport(_handler),
    )

    class _FakeTools:
        product_name = "ContextForce"

        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        async def dispatch_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
            self.calls.append((name, dict(arguments or {})))
            return {
                "tool": "pr_board",
                "count": 1,
                "links": ["https://github.com/salesforce/extAIX/pull/1"],
                "prs": [{"number": 1, "link": "https://github.com/salesforce/extAIX/pull/1", "approved": True}],
                "evidence_ids": ["pr_1"],
            }

    fake_tools = _FakeTools()
    result = await run_hydrabrain_tool_agent(
        fake_tools,  # type: ignore[arg-type]
        adapter,
        "Can you provide links to the approved PRs for the database optimization feature in ContextForce?",
        temperature=0.0,
        max_tokens=256,
        max_tool_steps=4,
    )
    assert len(captured) == 2
    assert captured[0][0] == "http://127.0.0.1:11434/v1/chat/completions"
    assert "tools" in captured[0][2]
    assert fake_tools.calls == [("pr_board", {"topic_query": "database optimization", "approved": True})]
    assert result["abstained"] is False
    assert "https://github.com/salesforce/extAIX/pull/1" in result["answer_text"]
    assert result["prompt_tokens"] == 290
    assert result["output_tokens"] == 41
    assert result["evidence_ids"] == ["pr_1"]
    assert result["tool_used"] == "pr_board"


@pytest.mark.asyncio
async def test_anthropic_native_tool_calling_and_abstention() -> None:
    calls_seen = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls_seen
        calls_seen += 1
        body = json.loads(request.content.decode("utf-8"))
        assert str(request.url).endswith("/messages")
        if calls_seen == 1:
            assert "tools" in body
            return httpx.Response(
                200,
                json={
                    "stop_reason": "tool_use",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_01",
                            "name": "doc_people",
                            "input": {"doc_query": "Market Research Report", "role_filter": "Product Manager", "reviewers_only": True},
                        }
                    ],
                    "usage": {"input_tokens": 140, "output_tokens": 30},
                },
            )
        assert body["messages"][-1]["role"] == "user"
        assert body["messages"][-1]["content"][0]["type"] == "tool_result"
        return httpx.Response(
            200,
            json={
                "stop_reason": "end_turn",
                "content": [
                    {"type": "text", "text": "ABSTAIN: 0 Product Managers reviewed the Market Research Report."}
                ],
                "usage": {"input_tokens": 210, "output_tokens": 16},
            },
        )

    adapter = AsyncLLMAdapter(
        provider="anthropic",
        model="claude-opus-4-5",
        api_key="ant-test",
        http_transport=httpx.MockTransport(_handler),
    )

    class _EmptyDocTools:
        product_name = "ActionGenie"

        async def dispatch_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
            assert name == "doc_people"
            return {"tool": "doc_people", "employee_ids": [], "evidence_ids": []}

    out = await run_hydrabrain_tool_agent(
        _EmptyDocTools(),  # type: ignore[arg-type]
        adapter,
        "Find employee IDs of Product Managers who reviewed the Market Research Report for ActionGenie?",
    )
    assert calls_seen == 2
    assert out["abstained"] is True
    assert out["prompt_tokens"] == 350
    assert out["output_tokens"] == 46
    assert out["tool_used"] == "doc_people"


@pytest.mark.asyncio
async def test_tool_schemas_forbid_cypher_and_dispatch_rejects_unknown() -> None:
    schemas = HydraBrainTools.tool_schemas()
    names = {s["name"] for s in schemas}
    assert "pr_board" in names
    assert "doc_people" in names
    assert "bug_board" in names
    assert "check_answerable_gate" in names
    assert not any("cypher" in n.lower() for n in names)

    tools = HydraBrainTools("ActionGenie")
    with pytest.raises(ValueError, match="Unknown or disallowed"):
        await tools.dispatch_tool("run_cypher", {"query": "MATCH (n) RETURN n"})


def test_pr_topic_hint_and_topic_match_scoring() -> None:
    assert extract_pr_topic_hint(
        "Can you provide links to the approved PRs for the database optimization feature in ContextForce?",
        "ContextForce",
    ) == "database optimization"
    assert extract_pr_topic_hint(
        "Can you provide links to PRs related to the User Interface Module in VizForce that were reverted because they introduced bugs in the product?",
        "VizForce",
    ) == "User Interface Module"

    hit_ok, sc_ok = HydraBrainTools._topic_match_score(
        "AI Engine",
        "implement initial data structures for ai engine",
        "VizForce",
    )
    assert hit_ok is True
    assert sc_ok > 0

    hit_false, _ = HydraBrainTools._topic_match_score(
        "AI Engine",
        "maintain database schema for structured data",
        "VizForce",
    )
    assert hit_false is False


@pytest.mark.asyncio
async def test_deterministic_router_routes_all_pr_variants_to_pr_board() -> None:
    recorded: list[tuple[str, dict[str, Any]]] = []

    class _SpyTools:
        product_name = "LeadForce"

        async def pr_board(self, **kwargs: Any) -> dict[str, Any]:
            recorded.append(("pr_board", kwargs))
            return {
                "count": 1,
                "links": ["https://github.com/salesforce/AIX/pull/34"],
                "prs": [{"link": "https://github.com/salesforce/AIX/pull/34", "author_eid": "eid_11112222"}],
                "evidence_ids": ["pr_34"],
            }

        async def bug_board(self, **kwargs: Any) -> dict[str, Any]:
            recorded.append(("bug_board", kwargs))
            return {
                "bug_count": 0,
                "bugs": [],
                "ranked_pr_authors": [],
                "top_pr_authors_tied": [],
                "impacted_companies": [],
                "top_companies_tied": [],
                "ranked_assignees": [],
                "top_assignees_tied": [],
                "evidence_ids": [],
            }

    spy = _SpyTools()
    known = {"TechCorp", "FusionTech"}

    await route_hydrabrain_deterministic(
        spy,  # type: ignore[arg-type]
        "Could you provide the links to the approved PRs for implementing real-time engagement tracking in LeadForce that need to be closed?",
        known,
    )
    assert recorded[-1][0] == "pr_board"
    assert recorded[-1][1]["approved"] is True
    assert recorded[-1][1]["needs_close"] is True
    assert recorded[-1][1]["needs_merge"] is False
    assert "real-time engagement tracking" in (recorded[-1][1]["topic_query"] or "").lower()

    await route_hydrabrain_deterministic(
        spy,  # type: ignore[arg-type]
        "Can you provide links to the PRs for the AI-driven lead scoring feature in LeadForce that were reverted due to changes in product direction?",
        known,
    )
    assert recorded[-1][0] == "pr_board"
    assert recorded[-1][1]["reverted_only"] is True
    assert recorded[-1][1]["revert_reason"] == "product_direction"

    await route_hydrabrain_deterministic(
        spy,  # type: ignore[arg-type]
        "Can you provide links to PRs for the Security for Customization Engine feature in LeadForce that were not approved?",
        known,
    )
    assert recorded[-1][0] == "pr_board"
    assert recorded[-1][1]["approved"] is False

    out_reopen = await route_hydrabrain_deterministic(
        spy,  # type: ignore[arg-type]
        "Find the employee IDs of engineers who authored maximum number of PRs in LeadForce for bug fixes that are now reopened by customers.",
        known,
    )
    assert recorded[-1][0] == "bug_board"
    assert recorded[-1][1]["reopened_only"] is True
    assert out_reopen["abstained"] is True


def test_summarize_arm_metrics_complete() -> None:
    rows = [
        ArmQuestionResult(
            arm="hydrabrain",
            product="ActionGenie",
            question_id="q1",
            question="Q1",
            q_type="pr",
            is_unanswerable=False,
            score=1.0,
            citation_recall=0.5,
            abstained=False,
            input_tokens=400,
            output_tokens=40,
            cost_usd=0.001,
            retrieval_ms=10.0,
            total_ms=100.0,
            answer_preview="ok",
        ),
        ArmQuestionResult(
            arm="hydrabrain",
            product="ActionGenie",
            question_id="q2",
            question="Q2",
            q_type="person",
            is_unanswerable=False,
            score=0.5,
            citation_recall=0.5,
            abstained=False,
            input_tokens=600,
            output_tokens=80,
            cost_usd=0.002,
            retrieval_ms=20.0,
            total_ms=300.0,
            answer_preview="ok",
        ),
        ArmQuestionResult(
            arm="hydrabrain",
            product="ActionGenie",
            question_id="q3",
            question="Q3",
            q_type="unanswerable",
            is_unanswerable=True,
            score=1.0,
            citation_recall=1.0,
            abstained=True,
            input_tokens=200,
            output_tokens=20,
            cost_usd=0.0005,
            retrieval_ms=5.0,
            total_ms=50.0,
            answer_preview="ABSTAIN",
        ),
    ]
    s = summarize_arm(rows)
    assert s["n_questions"] == 3
    assert s["overall_score"] == pytest.approx(83.33, abs=0.01)
    assert s["answerable_score"] == pytest.approx(75.0, abs=0.01)
    assert s["unanswerable_abstention"] == pytest.approx(100.0, abs=0.01)
    assert s["false_abstention_rate"] == 0.0
    assert s["median_input_tokens"] == 400
    assert s["mean_input_tokens"] == pytest.approx(400.0)
    assert s["median_output_tokens"] == 40
    assert s["mean_output_tokens"] == pytest.approx(46.7, abs=0.1)
    assert s["total_input_tokens"] == 1200
    assert s["total_output_tokens"] == 140
    assert s["total_cost_usd"] == pytest.approx(0.0035, abs=1e-6)
    assert s["p50_latency_ms"] == 100.0
    assert s["p95_latency_ms"] == 300.0


def test_batch_eval_stratified_manifest_and_scorer_roundtrip(tmp_path: Path) -> None:
    m1 = build_stratified_manifest(split="dev", per_product=10, seed=42)
    m2 = build_stratified_manifest(split="dev", per_product=10, seed=42)
    assert m1 == m2
    assert m1["n_questions"] == 60
    assert len(m1["products"]) == 6
    assert set(m1["type_counts"].keys()) == {"company", "content", "person", "pr", "url", "unanswerable"}

    mini_manifest = {
        "split": "synthetic",
        "seed": 42,
        "per_product": 3,
        "products": ["DemoProd"],
        "n_questions": 3,
        "type_counts": {"pr": 1, "person": 1, "unanswerable": 1},
        "items": [
            {
                "question_id": "DemoProd_ans_0",
                "product": "DemoProd",
                "question": "Links to PRs?",
                "q_type": "pr",
                "is_unanswerable": False,
                "gold": ["https://github.com/salesforce/Demo/pull/1"],
                "gold_citations": ["pr_1"],
            },
            {
                "question_id": "DemoProd_ans_1",
                "product": "DemoProd",
                "question": "Who authored PRD?",
                "q_type": "person",
                "is_unanswerable": False,
                "gold": ["eid_aabbccdd"],
                "gold_citations": ["doc_1"],
            },
            {
                "question_id": "DemoProd_unans_0",
                "product": "DemoProd",
                "question": "Competitor demos?",
                "q_type": "unanswerable",
                "is_unanswerable": True,
                "gold": None,
                "gold_citations": [],
            },
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(mini_manifest), encoding="utf-8")

    for arm, answers in (
        (
            "vector_rag",
            [
                ("DemoProd_ans_0", "No PR links here.", 1000, 20, 15.0, 500.0),
                ("DemoProd_ans_1", "Author is eid_aabbccdd [doc_1]", 1000, 20, 15.0, 500.0),
                ("DemoProd_unans_0", "They shared https://example.com/demo", 1000, 20, 15.0, 500.0),
            ],
        ),
        (
            "hydrabrain",
            [
                ("DemoProd_ans_0", "https://github.com/salesforce/Demo/pull/1 [pr_1]", 300, 25, 25.0, 350.0),
                ("DemoProd_ans_1", "eid_aabbccdd [doc_1]", 300, 15, 25.0, 300.0),
                ("DemoProd_unans_0", "ABSTAIN: 0 competitor demo URLs found.", 200, 12, 20.0, 200.0),
            ],
        ),
    ):
        with (tmp_path / f"prompts_{arm}.jsonl").open("w", encoding="utf-8") as fh:
            for qid, _, in_t, _, ret_ms, _ in answers:
                fh.write(
                    json.dumps(
                        {
                            "question_id": qid,
                            "product": "DemoProd",
                            "arm": arm,
                            "question": "q",
                            "system_prompt": "sys",
                            "user_prompt": "usr",
                            "input_tokens": in_t,
                            "retrieval_ms": ret_ms,
                            "evidence_ids": ["pr_1", "doc_1"],
                            "tool_used": arm,
                        }
                    )
                    + "\n"
                )
        with (tmp_path / f"preds_{arm}.jsonl").open("w", encoding="utf-8") as fh:
            for qid, ans, _, out_t, _, llm_ms in answers:
                fh.write(
                    json.dumps(
                        {
                            "question_id": qid,
                            "answer": ans,
                            "output_tokens": out_t,
                            "llm_ms": llm_ms,
                        }
                    )
                    + "\n"
                )

    scored = score_batch_predictions(
        manifest_path=manifest_path,
        preds_dir=tmp_path,
        model="google/gemini-4-neon",
        known_companies_override={"TechCorp"},
    )
    assert scored["summary"]["hydrabrain"]["overall_score"] == 100.0
    assert scored["summary"]["hydrabrain"]["unanswerable_abstention"] == 100.0
    assert scored["summary"]["vector_rag"]["overall_score"] == pytest.approx(33.33, abs=0.01)
    assert scored["summary"]["vector_rag"]["unanswerable_abstention"] == 0.0
    expected_hb_cost = compute_cost_usd(800, 52, "google/gemini-4-neon")
    assert scored["summary"]["hydrabrain"]["total_cost_usd"] == pytest.approx(expected_hb_cost, abs=1e-6)
    md = format_markdown_report(scored)
    assert "google/gemini-4-neon" in md
    assert "| `hydrabrain` | 100.00% |" in md
    assert (tmp_path / "scored_report.md").exists()
    assert (tmp_path / "scored_results.json").exists()
    assert compute_cost_usd(1_000_000, 1_000_000, "custom-model", {"custom-model": ModelPricing(2.0, 8.0)}) == pytest.approx(10.0)
