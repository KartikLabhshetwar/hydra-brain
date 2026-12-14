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
    is_abstention_text,
    project_tool_result_for_llm,
    resolve_llm_config,
    route_hydrabrain_deterministic,
    run_hydrabrain_tool_agent,
    score_prediction,
    summarize_arm,
)
from hydrabrain.graph.ingest import extract_product_graph_payload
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


@pytest.mark.asyncio
async def test_resolved_bug_pr_author_ranking_routes_to_bug_board() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class _SpyTools:
        product_name = "ActionGenie"

        async def pr_board(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(("pr_board", kwargs))
            return {"count": 0, "links": [], "prs": [], "evidence_ids": []}

        async def bug_board(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(("bug_board", kwargs))
            return {
                "bug_count": 2,
                "bugs": [],
                "ranked_pr_authors": [{"eid": "eid_11112222", "distinct_prs": 3}],
                "top_pr_authors_tied": ["eid_11112222"],
                "impacted_companies": ["TechCorp"],
                "top_companies_tied": ["TechCorp"],
                "ranked_assignees": [],
                "top_assignees_tied": [],
                "evidence_ids": ["msg_1"],
            }

    out = await route_hydrabrain_deterministic(
        _SpyTools(),  # type: ignore[arg-type]
        "Find employee IDs of engineers who authored the maximum number of PRs for resolved bug fixes in ActionGenie",
        {"TechCorp"},
    )
    assert calls[-1][0] == "bug_board"
    assert calls[-1][1]["resolved_only"] is True
    assert out["pred_set"] == {"eid_11112222"}


def test_project_tool_result_preserves_bug_board_aggregates_and_valid_json() -> None:
    huge_bugs = [
        {"bug_id": f"bug:{i}", "title": f"Bug {i} " + ("x" * 600), "status": "resolved", "companies": ["TechCorp"], "fixing_prs": []}
        for i in range(25)
    ]
    raw_res = {
        "tool": "bug_board",
        "product": "ActionGenie",
        "bug_count": 25,
        "bugs": huge_bugs,
        "ranked_pr_authors": [{"eid": "eid_aaaaaaaa", "distinct_prs": 5}],
        "top_pr_authors_tied": ["eid_aaaaaaaa"],
        "ranked_companies": [{"company": "TechCorp", "bug_count": 10}],
        "top_companies_tied": ["TechCorp"],
        "impacted_companies": ["TechCorp"],
        "evidence_ids": ["ev_1", "ev_2"],
    }
    projected_str = project_tool_result_for_llm("bug_board", raw_res)
    parsed = json.loads(projected_str)
    assert parsed["top_pr_authors_tied"] == ["eid_aaaaaaaa"]
    assert parsed["top_companies_tied"] == ["TechCorp"]
    assert parsed["evidence_ids"] == ["ev_1", "ev_2"]
    assert len(parsed["sample_bugs"]) == 10


@pytest.mark.asyncio
async def test_tool_agent_rejects_ungrounded_llm_direct_and_enforces_cumulative_budget() -> None:
    seen_max_tokens: list[int] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_max_tokens.append(int(body["max_tokens"]))
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": "The author is eid_deadbeef"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90},
            },
        )

    adapter = AsyncLLMAdapter(
        provider="openai_compat",
        model="local-test",
        base_url="http://127.0.0.1:11434/v1",
        http_transport=httpx.MockTransport(_handler),
    )

    class _NoCallTools:
        product_name = "ActionGenie"

        async def dispatch_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
            raise AssertionError("No tool was called")

    out = await run_hydrabrain_tool_agent(
        _NoCallTools(),  # type: ignore[arg-type]
        adapter,
        "Who authored the PRD?",
        max_tokens=200,
        max_tool_steps=3,
    )
    assert seen_max_tokens == [200, 160]
    assert out["abstained"] is True
    assert out["tool_used"] == "abstained_ungrounded"


def test_incidental_caveat_does_not_zero_valid_entity_answer() -> None:
    ans = "The author is eid_aabbccdd; the review date is not mentioned [doc_1]."
    assert is_abstention_text(ans) is False
    score, _ = score_prediction(
        q_type="person",
        is_unanswerable=False,
        gold=["eid_aabbccdd"],
        gold_citations={"doc_1"},
        known_companies=set(),
        answer_text=ans,
        abstained=is_abstention_text(ans),
        evidence_ids=["doc_1"],
    )
    assert score == 1.0


def test_effective_pr_approval_respects_later_changes_requested_or_dismissed() -> None:
    mini_prod = {
        "documents": [],
        "meeting_transcripts": [],
        "meeting_chats": [],
        "urls": [],
        "slack": [],
        "prs": [
            {
                "id": "pr_revoked",
                "number": "1",
                "title": "Revoked PR",
                "link": "https://github.com/salesforce/Demo/pull/1",
                "state": "open",
                "merged": "False",
                "user": {"login": "eid_11111111"},
                "reviews": [
                    {"state": "APPROVED", "user": {"login": "eid_22222222"}, "submitted_at": "2026-05-01T10:00:00"},
                    {"state": "CHANGES_REQUESTED", "user": {"login": "eid_22222222"}, "submitted_at": "2026-05-02T10:00:00"},
                ],
            },
            {
                "id": "pr_reapproved",
                "number": "2",
                "title": "Re-approved PR",
                "link": "https://github.com/salesforce/Demo/pull/2",
                "state": "open",
                "merged": "False",
                "user": {"login": "eid_11111111"},
                "reviews": [
                    {"state": "CHANGES_REQUESTED", "user": {"login": "eid_22222222"}, "submitted_at": "2026-05-01T10:00:00"},
                    {"state": "APPROVED", "user": {"login": "eid_22222222"}, "submitted_at": "2026-05-02T10:00:00"},
                ],
            },
        ],
    }
    meta = {"employees": {}, "customers": [], "salesforce_team": []}
    pl = extract_product_graph_payload("Demo", mini_prod, meta)
    prs = {e["id"]: e["properties"] for e in pl["entities"] if e["type"] == "PR"}
    assert prs["pr:pr_revoked"]["approved"] is False
    assert prs["pr:pr_revoked"]["changes_requested"] is True
    assert prs["pr:pr_reapproved"]["approved"] is True
    assert prs["pr:pr_reapproved"]["changes_requested"] is False


@pytest.mark.asyncio
async def test_pr_link_question_mentioning_bug_still_routes_to_pr_board() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class _SpyTools:
        product_name = "ActionGenie"

        async def pr_board(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(("pr_board", kwargs))
            return {
                "count": 1,
                "links": ["https://github.com/salesforce/ActionGenie/pull/42"],
                "prs": [{"link": "https://github.com/salesforce/ActionGenie/pull/42", "approved": True}],
                "evidence_ids": ["pr_42"],
            }

        async def bug_board(self, **kwargs: Any) -> dict[str, Any]:
            calls.append(("bug_board", kwargs))
            return {"bug_count": 0, "bugs": [], "ranked_pr_authors": [], "top_pr_authors_tied": [], "impacted_companies": [], "top_companies_tied": [], "evidence_ids": []}

    out = await route_hydrabrain_deterministic(
        _SpyTools(),  # type: ignore[arg-type]
        "Provide links to the approved PRs that address the login bug in ActionGenie",
        set(),
    )
    assert calls[-1][0] == "pr_board"
    assert calls[-1][1]["approved"] is True
    assert out["pred_set"] == {"https://github.com/salesforce/ActionGenie/pull/42"}


@pytest.mark.asyncio
async def test_tool_agent_synthesizes_collected_evidence_when_budget_hits_reserve() -> None:
    turn = 0
    seen_tools_flag: list[bool] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        body = json.loads(request.content.decode("utf-8"))
        seen_tools_flag.append("tools" in body and bool(body["tools"]))
        if turn == 1:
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
                                        "function": {"name": "pr_board", "arguments": "{}"},
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 420, "total_tokens": 520},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "https://github.com/salesforce/ActionGenie/pull/7 [pr_7]"},
                    }
                ],
                "usage": {"prompt_tokens": 140, "completion_tokens": 40, "total_tokens": 180},
            },
        )

    adapter = AsyncLLMAdapter(
        provider="openai_compat",
        model="local-test",
        base_url="http://127.0.0.1:11434/v1",
        http_transport=httpx.MockTransport(_handler),
    )

    class _MockTools:
        product_name = "ActionGenie"

        async def dispatch_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
            return {
                "links": ["https://github.com/salesforce/ActionGenie/pull/7"],
                "evidence_ids": ["pr_7"],
            }

    out = await run_hydrabrain_tool_agent(
        _MockTools(),  # type: ignore[arg-type]
        adapter,
        "Which PRs exist?",
        max_tokens=512,
        max_tool_steps=4,
    )
    assert seen_tools_flag == [True, False]
    assert out["abstained"] is False
    assert "pull/7" in out["answer_text"]
    assert out["output_tokens"] == 460


def test_refusal_citing_nearby_url_still_counts_as_abstention() -> None:
    refusal = (
        "The review date is not in the documents; the closest match is "
        "https://github.com/salesforce/ActionGenie/pull/3"
    )
    assert is_abstention_text(refusal) is True
    score, _ = score_prediction(
        q_type="unanswerable",
        is_unanswerable=True,
        gold=None,
        gold_citations=set(),
        known_companies=set(),
        answer_text=refusal,
        abstained=is_abstention_text(refusal),
        evidence_ids=["pr_3"],
    )
    assert score == 1.0


def test_plain_language_refusal_counts_as_abstention_without_false_positives() -> None:
    assert is_abstention_text("I cannot answer this based on the provided evidence.") is True
    assert is_abstention_text("I cannot answer based on the retrieved documents.") is True
    assert (
        is_abstention_text(
            "eid_46e00bc4 [20260423-4-34688]. Other fields cannot answer based on the logs alone."
        )
        is False
    )
    assert (
        is_abstention_text(
            "https://github.com/salesforce/flowAIX/pull/9 is the approved PR. "
            "I cannot answer based on the record whether it was merged."
        )
        is False
    )
    score, _ = score_prediction(
        q_type="unanswerable",
        is_unanswerable=True,
        gold=None,
        gold_citations=set(),
        known_companies=set(),
        answer_text="I cannot answer this based on the provided evidence.",
        abstained=is_abstention_text("I cannot answer this based on the provided evidence."),
        evidence_ids=[],
    )
    assert score == 1.0
