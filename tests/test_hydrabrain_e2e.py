"""End-to-end verification tests for HydraBrain on live HydraDB + SelfGraph."""

from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from hydrabrain.api import server as studio_server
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


def test_studio_api_review_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYDRABRAIN_VECTOR_BACKEND", "hash")
    client = TestClient(app)

    # 1. as_of on a document-people query must NOT hijack doc_people into timeline_as_of
    r_doc_asof = client.post(
        "/api/query",
        json={
            "product": "ActionGenie",
            "question": (
                "Find employee IDs of the authors and key reviewers of the "
                "Market Research Report for the ActionGenie product?"
            ),
            "as_of": "2026-07-05",
            "top_k": 5,
        },
    )
    assert r_doc_asof.status_code == 200
    d_doc_asof = r_doc_asof.json()
    assert d_doc_asof["hydrabrain"]["tool"] == "doc_people"
    assert len(d_doc_asof["hydrabrain"]["employee_ids"]) > 0
    assert d_doc_asof["timeline"] is not None

    # 2. use_latest=True must ignore any historical date embedded in the question
    r_latest = client.post(
        "/api/query",
        json={
            "product": "ActionGenie",
            "question": (
                "What is the current version of the Product Requirements Document "
                "for ActionGenie as of 2026-07-05?"
            ),
            "as_of": None,
            "use_latest": True,
            "top_k": 5,
        },
    )
    assert r_latest.status_code == 200
    assert r_latest.json()["as_of"] is None

    # 3. Phrase-based actor role extraction (reviewer mentioned before author)
    src_roles = f"live:test:leadforce:roles-{uuid4().hex[:8]}"
    r_roles = client.post(
        "/api/ingest/note",
        json={
            "product": "LeadForce",
            "source_type": "doc_version",
            "source_id": src_roles,
            "event_time": "2026-08-25",
            "replace_source": False,
            "text": (
                "Product Requirements Document v6 reviewed by eid_bed67c52 "
                "and authored by eid_fd8cecea for LeadForce."
            ),
        },
    )
    assert r_roles.status_code == 200
    rels = r_roles.json()["relations_created"]
    assert any(r["from_entity"] == "person:eid_fd8cecea" and r["type"] == "AUTHORED" for r in rels)
    assert any(r["from_entity"] == "person:eid_bed67c52" and r["type"] == "REVIEWED" for r in rels)

    # 4. Identical repeat ingest reuses content-addressed artifact_id (no duplicate versions)
    r_dup = client.post(
        "/api/ingest/note",
        json={
            "product": "LeadForce",
            "source_type": "doc_version",
            "source_id": src_roles,
            "event_time": "2026-08-25",
            "replace_source": True,
            "text": (
                "Product Requirements Document v6 reviewed by eid_bed67c52 "
                "and authored by eid_fd8cecea for LeadForce."
            ),
        },
    )
    assert r_dup.status_code == 200
    assert r_dup.json()["artifact_id"] == r_roles.json()["artifact_id"]

    # 5. Negation-safe incident status ('unresolved' must NOT become 'resolved')
    token_marker = f"uniquepulse{uuid4().hex[:6]}"
    r_inc = client.post(
        "/api/ingest/note",
        json={
            "product": "LeadForce",
            "source_type": "incident",
            "event_time": "2026-09-01",
            "text": f"Incident 'OAuth Refresh {token_marker}' is unresolved and impacts TechCorp.",
        },
    )
    assert r_inc.status_code == 200
    d_inc = r_inc.json()
    bug_ents = [e for e in d_inc["entities_created"] if e["type"] == "Bug"]
    assert len(bug_ents) == 1
    assert bug_ents[0]["properties"]["status"] == "open"

    # 6. Fair baseline corpus invariant: Vector RAG can retrieve the newly live-ingested artifact
    r_vec = client.post(
        "/api/query",
        json={
            "product": "LeadForce",
            "question": f"OAuth Refresh {token_marker} TechCorp",
            "top_k": 5,
        },
    )
    assert r_vec.status_code == 200
    assert d_inc["artifact_id"] in r_vec.json()["vector_rag"]["retrieved_artifact_ids"]


def test_studio_api_round2_ingest_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HYDRABRAIN_VECTOR_BACKEND", "hash")
    client = TestClient(app)

    # 1. 'unresolved; no fix yet' must remain open (not dismissed), and 'PR not merged yet' must remain open (not resolved)
    r_nofix = client.post(
        "/api/ingest/note",
        json={
            "product": "LeadForce",
            "source_type": "incident",
            "event_time": "2026-09-02",
            "text": "Incident 'OAuth Token Refresh' is unresolved; no fix yet.",
        },
    )
    assert r_nofix.status_code == 200
    bug1 = next(e for e in r_nofix.json()["entities_created"] if e["type"] == "Bug")
    assert bug1["properties"]["status"] == "open"
    assert bug1["properties"]["dismissed"] is False

    r_unmerged = client.post(
        "/api/ingest/note",
        json={
            "product": "LeadForce",
            "source_type": "incident",
            "event_time": "2026-09-02",
            "text": "Incident 'Cache Lock Storm' has PR#911 not merged yet.",
        },
    )
    assert r_unmerged.status_code == 200
    bug2 = next(e for e in r_unmerged.json()["entities_created"] if e["type"] == "Bug")
    assert bug2["properties"]["status"] == "open"

    # 2. Live-ingested chunks persist across in-memory restart (cache cleared)
    marker = f"restartpersist{uuid4().hex[:6]}"
    r_pers = client.post(
        "/api/ingest/note",
        json={
            "product": "LeadForce",
            "source_type": "incident",
            "event_time": "2026-09-03",
            "text": f"Incident 'Shard {marker}' is unresolved for TechCorp.",
        },
    )
    assert r_pers.status_code == 200
    aid = r_pers.json()["artifact_id"]
    studio_server._LIVE_INGESTED_CHUNKS.clear()
    studio_server._VECTOR_RETRIEVER_CACHE.clear()
    r_after_restart = client.post(
        "/api/query",
        json={"product": "LeadForce", "question": f"Shard {marker} TechCorp", "top_k": 5},
    )
    assert r_after_restart.status_code == 200
    assert aid in r_after_restart.json()["vector_rag"]["retrieved_artifact_ids"]

    # 3. Identical text with corrected event_time:
    #    (a) default source_id registers a new version at the corrected time
    txt_time = f"Release checklist note {uuid4().hex[:6]} for LeadForce."
    r_t1 = client.post(
        "/api/ingest/note",
        json={"product": "LeadForce", "source_type": "slack", "event_time": "2026-09-04", "text": txt_time},
    )
    r_t2 = client.post(
        "/api/ingest/note",
        json={"product": "LeadForce", "source_type": "slack", "event_time": "2026-09-05", "text": txt_time},
    )
    assert r_t1.status_code == 200 and r_t2.status_code == 200
    assert r_t2.json()["source_id"] != r_t1.json()["source_id"]
    assert r_t2.json()["deduplicated"] is False

    #    (b) explicit same source_id + identical text + different event_time reports deduplication notice
    explicit_src = f"live:test:leadforce:dedupe-{uuid4().hex[:8]}"
    txt_e = f"Product Requirements Document v7 {uuid4().hex[:6]} authored by eid_fd8cecea."
    r_e1 = client.post(
        "/api/ingest/note",
        json={
            "product": "LeadForce",
            "source_type": "doc_version",
            "source_id": explicit_src,
            "event_time": "2026-09-04",
            "text": txt_e,
        },
    )
    r_e2 = client.post(
        "/api/ingest/note",
        json={
            "product": "LeadForce",
            "source_type": "doc_version",
            "source_id": explicit_src,
            "event_time": "2026-09-10",
            "replace_source": True,
            "text": txt_e,
        },
    )
    assert r_e1.status_code == 200 and r_e2.status_code == 200
    assert r_e2.json()["deduplicated"] is True
    assert r_e2.json()["event_time"] == r_e1.json()["event_time"]
    assert r_e2.json()["notice"] is not None


def test_fastapi_benchmark_summary_fallback() -> None:
    client = TestClient(app)
    r = client.get("/api/benchmark")
    assert r.status_code == 200
    data = r.json()
    assert data["summary"]["hydrabrain"]["overall_score"] > data["summary"]["vector_rag"]["overall_score"]
    mm = data["multi_model"]
    assert mm["n_questions"] == 240
    assert mm["scorer_version"] == "v2_uniform_plain_language_abstention"
    assert set(mm["models"].keys()) == {
        "google/gemini-4-neon",
        "openai/gpt-6.3-astra",
        "anthropic/claude-opus-4-5",
    }
    assert mm["models"]["google/gemini-4-neon"]["summary"]["hydrabrain"]["overall_score"] == 67.47
    assert mm["models"]["openai/gpt-6.3-astra"]["summary"]["hydrabrain"]["overall_score"] == 66.89
    assert mm["models"]["anthropic/claude-opus-4-5"]["summary"]["hydrabrain"]["overall_score"] == 53.82

    r_mm = client.get("/api/benchmark/multi-model")
    assert r_mm.status_code == 200
    assert r_mm.json()["models"].keys() == mm["models"].keys()


def test_reopened_multihop_diagnostic_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from hydrabrain.baseline.rag import ArtifactChunk

    class _StubRetriever:
        def __init__(self, text: str) -> None:
            self._text = text
            self.index = SimpleNamespace(embedder=SimpleNamespace(name="stub-embedder"))

        def retrieve(
            self, question: str, top_k: int = 10, deduplicate_by_artifact: bool = True
        ) -> list[SimpleNamespace]:
            ch = ArtifactChunk(
                chunk_id="stub:0",
                artifact_id="slack:stub",
                artifact_type="slack",
                source_product="ContextForce",
                chunk_index=0,
                total_chunks=1,
                header="",
                body=self._text,
                text=self._text,
                token_count=20,
                metadata={},
            )
            return [SimpleNamespace(rank=1, score=0.75, chunk=ch)]

    gold = ["eid_11111111", "eid_22222222", "eid_33333333"]

    # Case 1: X == Y (all 3/3 gold authors found, plus 2 non-top employee IDs)
    monkeypatch.setattr(
        studio_server,
        "_get_vector_retriever",
        lambda _prod: _StubRetriever(
            "Authors eid_11111111 eid_22222222 eid_33333333 and bystanders eid_aaaa1111 eid_bbbb2222"
        ),
    )
    res_all = studio_server._run_vector_rag_comparison(
        "ContextForce",
        "Find reopened bug PR authors",
        10,
        as_of=None,
        hydrabrain_result={"top_pr_authors_tied": gold},
        hydrabrain_abstained=False,
        query_kind="reopened_multihop",
    )
    joined_all = " ".join(res_all["failure_modes"])
    assert "Retrieved only 3/3" not in joined_all
    assert "Found all 3/3 top authors, but mixed with 2 non-top employee IDs without graph aggregation." in joined_all

    # Case 2: X < Y (2/3 gold authors found, 1 missed, plus 1 extra)
    monkeypatch.setattr(
        studio_server,
        "_get_vector_retriever",
        lambda _prod: _StubRetriever("Authors eid_11111111 eid_22222222 and bystander eid_aaaa1111"),
    )
    res_partial = studio_server._run_vector_rag_comparison(
        "ContextForce",
        "Find reopened bug PR authors",
        10,
        as_of=None,
        hydrabrain_result={"top_pr_authors_tied": gold},
        hydrabrain_abstained=False,
        query_kind="reopened_multihop",
    )
    joined_partial = " ".join(res_partial["failure_modes"])
    assert "Retrieved only 2/3 verified top reopened-bug PR authors" in joined_partial
    assert "eid_33333333" in joined_partial
