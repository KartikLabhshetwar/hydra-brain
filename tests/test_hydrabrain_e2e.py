"""End-to-end verification tests for HydraBrain on live HydraDB + SelfGraph."""

from __future__ import annotations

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
    assert {"Person", "Product", "Document", "PR", "Bug", "BugEvent", "Customer", "Company", "Meeting", "URL"}.issubset(types)
    assert {"AUTHORED", "REVIEWED", "SUPERSEDES", "OPENED", "REVERTS", "FIXES", "IMPACTS", "BELONGS_TO", "HAS_EVENT"}.issubset(rels)


@pytest.mark.asyncio
async def test_live_hydradb_doc_people_exact_f1() -> None:
    d = load_product("ActionGenie")
    q0 = [q for q in d["answerable_questions"] if "Market Research Report" in q["question"]][0]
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
