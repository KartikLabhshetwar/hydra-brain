"""End-to-end verification tests for HydraBrain on live HydraDB + SelfGraph."""

from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from hydrabrain.api.server import app
from hydrabrain.data.loader import load_metadata, load_product, resolve_split
from hydrabrain.graph.ingest import extract_product_graph_payload
from hydrabrain.graph.ontology import build_enterprise_schema
from hydrabrain.tools.graph_tools import HydraBrainTools


def test_enterprise_schema_valid() -> None:
    schema = build_enterprise_schema()
    assert schema.name == "hydrabrain_enterprise"
    assert len(schema.entities) == 11
    assert len(schema.relations) >= 17


def test_deterministic_split_disjoint() -> None:
    dev = set(resolve_split("dev"))
    held = set(resolve_split("held_out"))
    assert len(dev) == 6
    assert len(held) == 24
    assert dev.isdisjoint(held)


def test_actiongenie_extraction_richness() -> None:
    pl = extract_product_graph_payload("ActionGenie", load_product("ActionGenie"), load_metadata())
    types = {e["type"] for e in pl["entities"]}
    rels = {r["type"] for r in pl["relations"]}
    assert {
        "Person",
        "Product",
        "Document",
        "PR",
        "Bug",
        "BugEvent",
        "Customer",
        "Company",
        "Meeting",
        "URL",
    }.issubset(types)
    assert {
        "AUTHORED",
        "REVIEWED",
        "SUPERSEDES",
        "OPENED",
        "REVERTS",
        "FIXES",
        "IMPACTS",
        "BELONGS_TO",
        "HAS_EVENT",
    }.issubset(rels)


@pytest.mark.asyncio
async def test_live_hydradb_doc_people_exact_f1() -> None:
    d = load_product("ActionGenie")
    q0 = next(q for q in d["answerable_questions"] if "Market Research Report" in q["question"])
    gold = set(q0["ground_truth"])
    async with HydraBrainTools("ActionGenie") as tools:
        res = await tools.doc_people("Market Research Report")
        assert set(res["employee_ids"]) == gold
        # Role-filtered unanswerable check: 0 Product Managers reviewed Market Research Report
        pm_res = await tools.doc_people("Market Research Report", role_filter="Product Manager")
        assert pm_res["employee_ids"] == []
        # Bitemporal supersession check
        tl = await tools.timeline_as_of()
        assert tl["retired_count"] > 0


def test_fastapi_health_and_products() -> None:
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["products"] == 30


def test_studio_api_side_by_side_comparison(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYDRABRAIN_VECTOR_BACKEND", "hash")
    client = TestClient(app)

    # 1. Multi-hop reopened bugs (ContextForce)
    r_reopen = client.post(
        "/api/query",
        json={
            "product": "ContextForce",
            "question": (
                "Find the employee IDs of engineers who authored maximum number of PRs "
                "in ContextForce for bug fixes that are now reopened by customers."
            ),
            "top_k": 5,
        },
    )
    assert r_reopen.status_code == 200
    d_reopen = r_reopen.json()
    assert d_reopen["hydrabrain"]["verdict"] == "VERIFIED PATH"
    assert d_reopen["hydrabrain"]["abstained"] is False
    assert d_reopen["hydrabrain"]["bug_count"] > 0
    assert len(d_reopen["hydrabrain"]["traversal_path"]) > 0
    assert len(d_reopen["hydrabrain"]["evidence_ids"]) > 0
    assert d_reopen["vector_rag"]["arm"] == "vector_rag"
    assert len(d_reopen["vector_rag"]["chunks"]) == 5
    assert d_reopen["vector_rag"]["input_tokens"] > 0
    assert "token_savings_pct" in d_reopen["comparison"]

    # 2. Duplicate-name disambiguation (ActionGenie)
    r_dis = client.post(
        "/api/query",
        json={
            "product": "ActionGenie",
            "question": "Disambiguate all employees named Ian Miller in ActionGenie.",
            "top_k": 5,
        },
    )
    assert r_dis.status_code == 200
    d_dis = r_dis.json()
    assert d_dis["query_kind"] == "disambiguation"
    assert d_dis["hydrabrain"]["verdict"] == "VERIFIED PATH"
    assert len(d_dis["hydrabrain"]["matches"]) >= 2
    assert "Ian Miller" in d_dis["hydrabrain"]["name_collisions_disambiguated"]
    assert len(d_dis["vector_rag"]["chunks"]) == 5

    # 3. Bitemporal as_of supersession (ActionGenie)
    r_bt = client.post(
        "/api/query",
        json={
            "product": "ActionGenie",
            "question": "What is the current version of the Product Requirements Document for ActionGenie as of 2026-07-05?",
            "as_of": "2026-07-05",
            "top_k": 5,
        },
    )
    assert r_bt.status_code == 200
    d_bt = r_bt.json()
    assert d_bt["query_kind"] == "bitemporal"
    assert d_bt["as_of"] == "2026-07-05"
    assert len(d_bt["hydrabrain"]["active_versions"]) == 1
    assert len(d_bt["hydrabrain"]["retired_versions"]) == 1
    assert len(d_bt["hydrabrain"]["future_versions"]) == 1
    assert d_bt["vector_rag"]["verdict"] == "TEMPORALLY BLIND TOP-K"

    # 4. Unanswerable certified abstention vs Vector RAG top-k hallucination risk
    r_unans = client.post(
        "/api/query",
        json={
            "product": "ActionGenie",
            "question": (
                "Find names of companies that reported bugs that were later determined "
                "to not require any fixes in ActionGenie?"
            ),
            "top_k": 5,
        },
    )
    assert r_unans.status_code == 200
    d_unans = r_unans.json()
    assert d_unans["hydrabrain"]["abstained"] is True
    assert d_unans["hydrabrain"]["verdict"] == "CERTIFIED ABSTENTION"
    assert d_unans["hydrabrain"]["traversal_path"] == []
    assert d_unans["vector_rag"]["abstained"] is False
    assert "HALLUCINATION RISK" in d_unans["vector_rag"]["verdict"]
    assert len(d_unans["vector_rag"]["chunks"]) == 5


def test_studio_api_live_selfgraph_ingest_and_supersede() -> None:
    client = TestClient(app)
    source_id = f"live:test:leadforce:prd-{uuid4().hex[:8]}"

    # First live text ingest via SelfGraph -> HydraDB
    r1 = client.post(
        "/api/ingest/note",
        json={
            "product": "LeadForce",
            "source_type": "doc_version",
            "source_id": source_id,
            "event_time": "2026-08-10",
            "replace_source": False,
            "text": (
                "Product Requirements Document v4 authored by eid_fd8cecea "
                "and reviewed by eid_bed67c52 for LeadForce."
            ),
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "ingested"
    assert d1["namespace"] == "herb_leadforce"
    assert d1["entity_count"] >= 3
    assert d1["relation_count"] >= 2
    assert len(d1["traversal_path"]) >= 2

    # Second live text ingest with replace_source=True supersedes prior source edges
    r2 = client.post(
        "/api/ingest/note",
        json={
            "product": "LeadForce",
            "source_type": "doc_version",
            "source_id": source_id,
            "event_time": "2026-08-20",
            "replace_source": True,
            "text": (
                "Product Requirements Document v5 supersedes v4, authored by eid_fd8cecea "
                "for LeadForce with bitemporal compliance audit trail."
            ),
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "ingested"
    assert d2["replace_source"] is True
    assert d2["retired_count"] >= 1
    assert "LeadForce" in d2["suggested_query"]
