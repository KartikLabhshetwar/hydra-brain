"""Live end-to-end validation suite for SelfGraph 0.3.0 + HydraDB 0.5.0 on Salesforce/HERB (ActionGenie).

Run against a live HydraDB 0.5.0 Docker container:
    pytest -v -s tests/test_selfgraph_hydradb.py
"""

from __future__ import annotations

import asyncio
import json
import os
import statistics
import time
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from neo4j import AsyncGraphDatabase
from selfgraph import (
    Definition,
    EntityType,
    HydraDBStore,
    PropertySpec,
    RelationEndpoint,
    RelationType,
    Schema,
    SelfGraph,
    StoreError,
    ValidationError,
    check_citations,
    entity_id,
    relation_id,
)
from selfgraph.runtime import checked_cypher

# ---------------------------------------------------------------------------
# Configuration & HERB data loading
# ---------------------------------------------------------------------------

HYDRADB_URI = os.environ.get("SELFGRAPH_URI", "bolt://127.0.0.1:7687")
DEFAULT_TOKEN_PATHS = [
    Path(__file__).resolve().parents[1] / ".hydradb" / "auth-token",
    Path(".hydradb/auth-token"),
]


def _load_auth_token() -> str:
    env_tok = os.environ.get("SELFGRAPH_AUTH")
    if env_tok:
        return env_tok.strip()
    for p in DEFAULT_TOKEN_PATHS:
        if p.exists():
            try:
                return p.read_text(encoding="utf-8").strip()
            except PermissionError:
                pass
    return "local-development-token-32-bytes"


HYDRADB_TOKEN = _load_auth_token()
HERB_DIR = Path(
    os.environ.get(
        "HERB_DATA_DIR",
        str(Path(__file__).resolve().parents[1] / "data" / "herb"),
    )
)
HERB_URLS = {
    "ActionGenie.json": "https://huggingface.co/datasets/Salesforce/HERB/resolve/main/products/ActionGenie.json",
    "employee.json": "https://huggingface.co/datasets/Salesforce/HERB/resolve/main/metadata/employee.json",
    "customers_data.json": "https://huggingface.co/datasets/Salesforce/HERB/resolve/main/metadata/customers_data.json",
}

NS_MAIN = "herb_actiongenie_sgtest"
NS_OTHER = "herb_other"
NS_TEMPORAL = "herb_temporal"
NS_CONFLICT = "herb_conflict"
NS_SPY = "herb_bug_spy"


def _ensure_herb_data() -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    local_root = Path(__file__).resolve().parents[1] / "data" / "herb"
    local_ag = local_root / "products" / "ActionGenie.json"
    local_emp = local_root / "metadata" / "employee.json"
    local_cust = local_root / "metadata" / "customers_data.json"
    if local_ag.exists() and local_emp.exists() and local_cust.exists():
        return (
            json.loads(local_ag.read_text(encoding="utf-8")),
            json.loads(local_emp.read_text(encoding="utf-8")),
            json.loads(local_cust.read_text(encoding="utf-8")),
        )
    HERB_DIR.mkdir(parents=True, exist_ok=True)
    for fname, url in HERB_URLS.items():
        path = HERB_DIR / fname
        if not path.exists():
            urllib.request.urlretrieve(url, path)
    ag = json.loads((HERB_DIR / "ActionGenie.json").read_text(encoding="utf-8"))
    emp = json.loads((HERB_DIR / "employee.json").read_text(encoding="utf-8"))
    cust = json.loads((HERB_DIR / "customers_data.json").read_text(encoding="utf-8"))
    return ag, emp, cust


def build_enterprise_schema() -> Schema:
    """Full 11-type Enterprise HERB Ontology with typed relations, synonyms, aliases, and max_count."""
    return Schema(
        name="hydrabrain_herb_enterprise",
        version="1.0.0",
        entities=[
            EntityType(
                name="Person",
                description="Employee or contributor in the enterprise directory",
                aliases=["Employee", "Engineer"],
                synonyms=["team member", "author", "reviewer", "staff", "developer"],
                properties=[
                    PropertySpec(name="employee_id", type="string"),
                    PropertySpec(name="role", type="string"),
                    PropertySpec(name="location", type="string"),
                    PropertySpec(name="org", type="string"),
                ],
                definitions=[
                    Definition(
                        name="Key Reviewer",
                        expression="Person with REVIEWED relation on a Document or PR",
                        synonyms=["key reviewers", "document reviewer"],
                        certified=True,
                    )
                ],
                certified=True,
            ),
            EntityType(
                name="Product",
                description="Enterprise software product such as ActionGenie",
                aliases=["App"],
                synonyms=["offering", "platform", "service"],
                properties=[PropertySpec(name="codename", type="string")],
                certified=True,
            ),
            EntityType(
                name="Document",
                description="Planning or specification document (MRR, PVD, PRD, TSD, SDD)",
                aliases=["Doc", "Spec"],
                synonyms=["report", "market research report", "product vision document", "PRD"],
                properties=[
                    PropertySpec(name="doc_type", type="string"),
                    PropertySpec(name="doc_id", type="string"),
                    PropertySpec(name="date", type="datetime"),
                    PropertySpec(name="document_link", type="string"),
                ],
                certified=True,
            ),
            EntityType(
                name="PR",
                description="GitHub Pull Request",
                aliases=["PullRequest"],
                synonyms=["pull request", "merge request", "patch"],
                properties=[
                    PropertySpec(name="number", type="string"),
                    PropertySpec(name="state", type="string"),
                    PropertySpec(name="merged", type="boolean"),
                    PropertySpec(name="link", type="string"),
                ],
                certified=True,
            ),
            EntityType(
                name="Bug",
                description="Tracked defect or incident",
                aliases=["Defect", "Issue"],
                synonyms=["incident", "ticket", "regression"],
                properties=[
                    PropertySpec(name="severity", type="string"),
                    PropertySpec(name="status", type="string"),
                ],
            ),
            EntityType(
                name="BugEvent",
                description="Lifecycle state transition on a Bug",
                synonyms=["triage event", "status change"],
                properties=[
                    PropertySpec(name="action", type="string"),
                    PropertySpec(name="timestamp", type="datetime"),
                ],
            ),
            EntityType(
                name="Customer",
                description="External customer contact and organization",
                aliases=["Client"],
                synonyms=["account", "enterprise customer", "buyer"],
                properties=[
                    PropertySpec(name="customer_id", type="string"),
                    PropertySpec(name="company", type="string"),
                    PropertySpec(name="role", type="string"),
                ],
            ),
            EntityType(
                name="Meeting",
                description="Recorded planning or review meeting transcript",
                synonyms=["sync", "planning session", "call"],
                properties=[
                    PropertySpec(name="meeting_id", type="string"),
                    PropertySpec(name="document_type", type="string"),
                    PropertySpec(name="date", type="datetime"),
                ],
            ),
            EntityType(
                name="SlackThread",
                description="Slack channel message and thread replies",
                aliases=["SlackMessage"],
                synonyms=["channel thread", "slack discussion", "chat"],
                properties=[
                    PropertySpec(name="channel", type="string"),
                    PropertySpec(name="utterance_id", type="string"),
                ],
            ),
            EntityType(
                name="URL",
                description="External or internal web link shared by the team",
                aliases=["Link"],
                synonyms=["webpage", "resource link", "blog post"],
                properties=[
                    PropertySpec(name="href", type="string"),
                    PropertySpec(name="description", type="string"),
                ],
            ),
            EntityType(
                name="Feature",
                description="Product feature or capability",
                synonyms=["capability", "enhancement", "integration"],
                properties=[PropertySpec(name="category", type="string")],
            ),
        ],
        relations=[
            RelationType(
                type="WORKS_ON",
                aliases=["MEMBER_OF"],
                synonyms=["team member of", "assigned to product"],
                from_=RelationEndpoint(types=["Person"]),
                to=RelationEndpoint(types=["Product"]),
            ),
            RelationType(
                type="AUTHORED",
                aliases=["WROTE"],
                synonyms=["created document", "authored PR", "wrote"],
                from_=RelationEndpoint(types=["Person"]),
                to=RelationEndpoint(types=["Document", "PR", "SlackThread"]),
            ),
            RelationType(
                type="REVIEWED",
                synonyms=["approved", "reviewed document", "reviewed PR"],
                from_=RelationEndpoint(types=["Person"]),
                to=RelationEndpoint(types=["Document", "PR"]),
            ),
            RelationType(
                type="ATTENDED",
                synonyms=["participated in", "joined meeting"],
                from_=RelationEndpoint(types=["Person"]),
                to=RelationEndpoint(types=["Meeting"]),
            ),
            RelationType(
                type="DISCUSSES",
                synonyms=["covers", "about document", "mentions"],
                from_=RelationEndpoint(types=["Meeting", "SlackThread"]),
                to=RelationEndpoint(types=["Document", "Product", "Feature", "Bug"]),
            ),
            RelationType(
                type="BELONGS_TO",
                synonyms=["part of product", "for product"],
                from_=RelationEndpoint(types=["Document", "PR", "Meeting", "SlackThread", "URL", "Feature", "Bug"]),
                to=RelationEndpoint(types=["Product"]),
            ),
            RelationType(
                type="USES_PRODUCT",
                synonyms=["customer of", "adopted"],
                from_=RelationEndpoint(types=["Customer"]),
                to=RelationEndpoint(types=["Product"]),
            ),
            RelationType(
                type="SHARED_LINK",
                from_=RelationEndpoint(types=["SlackThread", "Document"]),
                to=RelationEndpoint(types=["URL"]),
            ),
            RelationType(
                type="HAS_EVENT",
                from_=RelationEndpoint(types=["Bug"]),
                to=RelationEndpoint(types=["BugEvent"]),
            ),
            RelationType(
                type="ASSIGNED_TO",
                description="Single active owner of a Bug (max_count=1 conflict detection)",
                synonyms=["owner", "bug assignee"],
                from_=RelationEndpoint(types=["Bug"], max_count=1),
                to=RelationEndpoint(types=["Person"]),
            ),
            RelationType(
                type="IMPLEMENTS",
                from_=RelationEndpoint(types=["PR"]),
                to=RelationEndpoint(types=["Feature"]),
            ),
        ],
    )


def _new_store() -> HydraDBStore:
    return HydraDBStore(HYDRADB_URI, auth=HYDRADB_TOKEN)


async def _wipe_namespaces(namespaces: list[str]) -> None:
    """Clean test namespaces via direct Bolt DELETE so every test run starts deterministically."""
    driver = AsyncGraphDatabase.driver(HYDRADB_URI, auth=("neo4j", HYDRADB_TOKEN))
    try:
        async with driver.session(database="default") as session:
            for ns in namespaces:
                res = await session.run("MATCH (n) WHERE n.ns = $ns DETACH DELETE n", {"ns": ns})
                await res.consume()
    finally:
        await driver.close()


def _build_actiongenie_facts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Build deterministic SelfGraph facts from real HERB ActionGenie + employee + customer JSON."""
    ag, emp_map, cust_list = _ensure_herb_data()
    cust_map = {c["id"]: c for c in cust_list}

    entities: list[dict[str, Any]] = []
    relations: list[dict[str, Any]] = []
    seen_eids: set[str] = set()

    def add_entity(ent: dict[str, Any]) -> str:
        eid = ent.get("id") or entity_id(ent["type"], ent["name"])
        if eid not in seen_eids:
            seen_eids.add(eid)
            entities.append({**ent, "id": eid})
        return eid

    prod_id = add_entity(
        {
            "id": "product:actiongenie",
            "type": "Product",
            "name": "ActionGenie",
            "aliases": ["onForceX", "onForceX Smart Actions"],
            "properties": {"codename": "onForceX"},
        }
    )

    # Team members (all 66 ActionGenie employees)
    for emp_id in ag["team"]:
        info = emp_map.get(emp_id)
        if not info:
            continue
        pid = add_entity(
            {
                "id": f"person:{emp_id.lower()}",
                "type": "Person",
                "name": info["name"],
                "aliases": [emp_id],
                "external_ids": {"herb_eid": emp_id},
                "properties": {
                    "employee_id": emp_id,
                    "role": info["role"],
                    "location": info["location"],
                    "org": info["org"],
                },
            }
        )
        relations.append(
            {
                "from_entity": pid,
                "type": "WORKS_ON",
                "to_entity": prod_id,
                "evidence": [{"source_id": "ActionGenie.json#team", "quote": f"{emp_id} ({info['name']}) on ActionGenie"}],
            }
        )

    # Customers (all 26 ActionGenie customers)
    for cid in ag["customers"]:
        cinfo = cust_map.get(cid)
        if not cinfo:
            continue
        cust_eid = add_entity(
            {
                "id": f"customer:{cid.lower()}",
                "type": "Customer",
                "name": cinfo["name"],
                "aliases": [cid, cinfo["company"]],
                "external_ids": {"herb_cid": cid},
                "properties": {"customer_id": cid, "company": cinfo["company"], "role": cinfo["role"]},
            }
        )
        relations.append(
            {
                "from_entity": cust_eid,
                "type": "USES_PRODUCT",
                "to_entity": prod_id,
                "evidence": [{"source_id": "ActionGenie.json#customers", "quote": f"{cid} {cinfo['company']}"}],
            }
        )

    # Documents (all 15 ActionGenie documents)
    for doc in ag["documents"]:
        doc_eid = add_entity(
            {
                "id": f"document:{doc['id'].lower()}",
                "type": "Document",
                "name": f"{doc['type']} ({doc['id']})",
                "aliases": [doc["id"], doc["type"]],
                "external_ids": {"herb_doc_id": doc["id"]},
                "properties": {
                    "doc_type": doc["type"],
                    "doc_id": doc["id"],
                    "date": doc["date"],
                    "document_link": doc["document_link"],
                },
            }
        )
        relations.append(
            {
                "from_entity": doc_eid,
                "type": "BELONGS_TO",
                "to_entity": prod_id,
                "event_time": doc["date"],
                "evidence": [{"source_id": doc["id"], "quote": doc["content"][:160]}],
            }
        )
        author_id = doc["author"]
        author_info = emp_map.get(author_id, {"name": author_id, "role": "Unknown", "location": "", "org": ""})
        author_eid = add_entity(
            {
                "id": f"person:{author_id.lower()}",
                "type": "Person",
                "name": author_info["name"],
                "aliases": [author_id],
                "external_ids": {"herb_eid": author_id},
                "properties": {
                    "employee_id": author_id,
                    "role": author_info["role"],
                    "location": author_info["location"],
                    "org": author_info["org"],
                },
            }
        )
        relations.append(
            {
                "from_entity": author_eid,
                "type": "AUTHORED",
                "to_entity": doc_eid,
                "event_time": doc["date"],
                "evidence": [{"source_id": doc["id"], "quote": f"Author: {author_id}"}],
            }
        )

    # Meetings (first 10)
    for mtg in ag["meeting_transcripts"][:10]:
        mtg_eid = add_entity(
            {
                "id": f"meeting:{mtg['id'].lower()}",
                "type": "Meeting",
                "name": f"{mtg['document_type']} Planning ({mtg['id']})",
                "aliases": [mtg["id"]],
                "properties": {
                    "meeting_id": mtg["id"],
                    "document_type": mtg["document_type"],
                    "date": mtg["date"],
                },
            }
        )
        relations.append(
            {
                "from_entity": mtg_eid,
                "type": "BELONGS_TO",
                "to_entity": prod_id,
                "event_time": mtg["date"],
                "evidence": [{"source_id": mtg["id"], "quote": mtg["transcript"][:140]}],
            }
        )
        for part_id in mtg["participants"]:
            pinfo = emp_map.get(part_id, {"name": part_id, "role": "Unknown", "location": "", "org": ""})
            peid = add_entity(
                {
                    "id": f"person:{part_id.lower()}",
                    "type": "Person",
                    "name": pinfo["name"],
                    "aliases": [part_id],
                    "external_ids": {"herb_eid": part_id},
                    "properties": {
                        "employee_id": part_id,
                        "role": pinfo["role"],
                        "location": pinfo["location"],
                        "org": pinfo["org"],
                    },
                }
            )
            relations.append(
                {
                    "from_entity": peid,
                    "type": "ATTENDED",
                    "to_entity": mtg_eid,
                    "event_time": mtg["date"],
                    "evidence": [{"source_id": mtg["id"], "quote": f"Attendee {part_id}"}],
                }
            )
            # Meeting 1 reviewed Market Research Report
            if mtg["id"] == "onForceX_planning_1":
                relations.append(
                    {
                        "from_entity": peid,
                        "type": "REVIEWED",
                        "to_entity": "document:onforcex_market_research_report",
                        "event_time": mtg["date"],
                        "evidence": [{"source_id": mtg["id"], "quote": f"Reviewed Market Research Report in {mtg['id']}"}],
                    }
                )

    # PRs (first 25 including onForceX PRs)
    for pr in ag["prs"][:25]:
        pr_eid = add_entity(
            {
                "id": f"pr:{pr['id'].lower()}",
                "type": "PR",
                "name": pr["title"],
                "aliases": [pr["id"], f"PR #{pr['number']}"],
                "properties": {
                    "number": str(pr["number"]),
                    "state": pr["state"],
                    "merged": str(pr.get("merged", "")).lower() == "true",
                    "link": pr["link"],
                },
            }
        )
        relations.append(
            {
                "from_entity": pr_eid,
                "type": "BELONGS_TO",
                "to_entity": prod_id,
                "event_time": pr["created_at"],
                "evidence": [{"source_id": pr["id"], "quote": pr["summary"][:160]}],
            }
        )
        login = pr["user"]["login"]
        pinfo = emp_map.get(login, {"name": login, "role": "Contributor", "location": "", "org": ""})
        peid = add_entity(
            {
                "id": f"person:{login.lower()}",
                "type": "Person",
                "name": pinfo["name"],
                "aliases": [login],
                "properties": {"employee_id": login, "role": pinfo["role"]},
            }
        )
        relations.append(
            {
                "from_entity": peid,
                "type": "AUTHORED",
                "to_entity": pr_eid,
                "event_time": pr["created_at"],
                "evidence": [{"source_id": pr["id"], "quote": f"PR author {login}"}],
            }
        )

    # URLs (first 10)
    for url in ag["urls"][:10]:
        uid = add_entity(
            {
                "id": f"url:{url['id'].lower()}",
                "type": "URL",
                "name": url["description"][:80],
                "aliases": [url["id"], url["link"]],
                "properties": {"href": url["link"], "description": url["description"]},
            }
        )
        relations.append(
            {
                "from_entity": uid,
                "type": "BELONGS_TO",
                "to_entity": prod_id,
                "evidence": [{"source_id": url["id"], "quote": url["link"]}],
            }
        )

    # SlackThreads (first 15)
    for msg in ag["slack"][:15]:
        sid = add_entity(
            {
                "id": f"slackthread:{msg['id'].lower()}",
                "type": "SlackThread",
                "name": f"#{msg['Channel']['name']} {msg['id']}",
                "aliases": [msg["id"]],
                "properties": {"channel": msg["Channel"]["name"], "utterance_id": msg["id"]},
            }
        )
        relations.append(
            {
                "from_entity": sid,
                "type": "BELONGS_TO",
                "to_entity": prod_id,
                "event_time": msg["Message"]["User"]["timestamp"],
                "evidence": [{"source_id": msg["id"], "quote": msg["Message"]["User"]["text"][:160]}],
            }
        )

    # Feature + Bug + BugEvent entities (exercise all 11 ontology types)
    feat_id = add_entity(
        {
            "id": "feature:third-party-slack-webhooks",
            "type": "Feature",
            "name": "Third-Party Slack App Webhook Integration",
            "properties": {"category": "integrations"},
        }
    )
    relations.append(
        {
            "from_entity": feat_id,
            "type": "BELONGS_TO",
            "to_entity": prod_id,
            "evidence": [{"source_id": ag["prs"][0]["id"], "quote": ag["prs"][0]["summary"][:140]}],
        }
    )
    relations.append(
        {
            "from_entity": f"pr:{ag['prs'][0]['id'].lower()}",
            "type": "IMPLEMENTS",
            "to_entity": feat_id,
            "evidence": [{"source_id": ag["prs"][0]["id"], "quote": ag["prs"][0]["title"]}],
        }
    )

    bug_id = add_entity(
        {
            "id": "bug:ag-101",
            "type": "Bug",
            "name": "Webhook Timeout Bug AG-101",
            "properties": {"severity": "P1", "status": "open"},
        }
    )
    bug_ev_id = add_entity(
        {
            "id": "bugevent:ag-101-opened",
            "type": "BugEvent",
            "name": "AG-101 Opened",
            "properties": {"action": "opened", "timestamp": "2026-06-15T09:00:00Z"},
        }
    )
    relations.extend(
        [
            {
                "from_entity": bug_id,
                "type": "BELONGS_TO",
                "to_entity": prod_id,
                "evidence": [{"source_id": "bug-log-ag-101", "quote": "Webhook timeout on ActionGenie"}],
            },
            {
                "from_entity": bug_id,
                "type": "HAS_EVENT",
                "to_entity": bug_ev_id,
                "event_time": "2026-06-15T09:00:00Z",
                "evidence": [{"source_id": "bug-log-ag-101", "quote": "Opened 2026-06-15"}],
            },
            {
                "from_entity": bug_id,
                "type": "ASSIGNED_TO",
                "to_entity": f"person:{ag['team'][0].lower()}",
                "event_time": "2026-06-15T09:05:00Z",
                "evidence": [{"source_id": "bug-log-ag-101", "quote": f"Assigned to {ag['team'][0]}"}],
            },
        ]
    )

    return {"entities": entities, "relations": relations}, ag


# ---------------------------------------------------------------------------
# Module-level setup: wipe test namespaces and ingest ActionGenie once
# ---------------------------------------------------------------------------

_INGEST_STATE: dict[str, Any] = {}


@pytest.fixture(scope="module", autouse=True)
def populated_hydradb():
    async def _setup():
        await _wipe_namespaces([NS_MAIN, NS_OTHER, NS_TEMPORAL, NS_CONFLICT, NS_SPY])
        facts, ag = _build_actiongenie_facts()
        schema = build_enterprise_schema()
        t0 = time.perf_counter()
        async with SelfGraph(
            store=_new_store(),
            namespace=NS_MAIN,
            schema=schema,
            schema_mode="strict",
            contradiction="supersede",
        ) as g:
            res = await g.insert.facts(facts, source_id="herb:ActionGenie.json")
        elapsed_ms = (time.perf_counter() - t0) * 1000
        _INGEST_STATE.update(
            facts=facts,
            ag=ag,
            schema=schema,
            insert_result=res,
            ingest_ms=elapsed_ms,
        )
        print(
            f"\n[SETUP] Ingested {len(res.entities)} entities and {len(res.relations)} relations "
            f"into namespace={NS_MAIN!r} in {elapsed_ms:.1f}ms (warnings={len(res.warnings)})"
        )

    asyncio.run(_setup())
    yield _INGEST_STATE


# ---------------------------------------------------------------------------
# 1. Namespace isolation
# ---------------------------------------------------------------------------


def test_namespace_isolation():
    async def _run():
        schema = build_enterprise_schema()
        async with SelfGraph(store=_new_store(), namespace=NS_OTHER, schema=schema) as g_other:
            await g_other.insert.facts(
                {
                    "entities": [
                        {"type": "Product", "name": "OtherProd"},
                        {"type": "Person", "name": "Zara Unique"},
                    ],
                    "relations": [
                        {"from_entity": "person:zara-unique", "type": "WORKS_ON", "to_entity": "product:otherprod"}
                    ],
                },
                source_id="other_src",
            )
            # Other namespace must NOT see ActionGenie
            assert await g_other.entities.get("product:actiongenie") is None
            other_ret = await g_other.retrieve("ActionGenie")
            assert all(e.id != "product:actiongenie" for e in other_ret.subgraph.entities)

        async with SelfGraph(store=_new_store(), namespace=NS_MAIN, schema=schema) as g_main:
            # Main namespace must NOT see OtherProd or Zara Unique
            assert await g_main.entities.get("product:otherprod") is None
            assert await g_main.entities.get("person:zara-unique") is None
            assert (await g_main.entities.get("product:actiongenie")) is not None

            # graph.namespaces() lists both with independent counts
            ns_map = {n.namespace: n for n in await g_main.namespaces()}
            assert NS_MAIN in ns_map and NS_OTHER in ns_map
            assert ns_map[NS_OTHER].entities == 2
            assert ns_map[NS_OTHER].relations == 1
            assert ns_map[NS_MAIN].entities >= 150
            assert ns_map[NS_MAIN].relations >= 200
            print(
                f"[NS] {NS_MAIN}: {ns_map[NS_MAIN].entities} entities / {ns_map[NS_MAIN].relations} rels | "
                f"{NS_OTHER}: {ns_map[NS_OTHER].entities} entities / {ns_map[NS_OTHER].relations} rels"
            )

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Custom Enterprise Ontology/Schema: 11 types, aliases, synonyms, max_count
# ---------------------------------------------------------------------------


def test_enterprise_ontology_aliases_synonyms_and_max_count():
    async def _run():
        schema = build_enterprise_schema()

        # Verify all 11 entity types were stored under strict schema in NS_MAIN
        async with SelfGraph(store=_new_store(), namespace=NS_MAIN, schema=schema, schema_mode="strict") as g:
            stored_types: set[str] = set()
            async for ent in g.entities.iterate(limit=500):
                stored_types.add(ent.type)
            expected_11 = {
                "Person",
                "Product",
                "Document",
                "PR",
                "Bug",
                "BugEvent",
                "Customer",
                "Meeting",
                "SlackThread",
                "URL",
                "Feature",
            }
            assert expected_11 <= stored_types, f"Missing entity types: {expected_11 - stored_types}"

            # Synonym seeding: query uses "defect" / "incident" (synonyms/aliases for Bug) & "client" (Customer)
            syn_res = await g.retrieve("incident timeout", seeds="synonyms")
            assert any(e.id == "bug:ag-101" for e in syn_res.subgraph.entities)

        # Test alias canonicalization + strict rejection + max_count warn/supersede/strict in NS_CONFLICT
        async with SelfGraph(
            store=_new_store(),
            namespace=NS_CONFLICT,
            schema=schema,
            schema_mode="strict",
            contradiction="warn",
        ) as g:
            # Type alias "Employee" -> "Person", "Defect" -> "Bug", relation alias "WROTE" -> "AUTHORED"
            res_alias = await g.insert.facts(
                {
                    "entities": [
                        {"type": "Employee", "name": "Dev One"},
                        {"type": "Employee", "name": "Dev Two"},
                        {"type": "Defect", "name": "Crash 7"},
                        {"type": "Doc", "name": "Postmortem 7"},
                    ],
                    "relations": [
                        {"from_entity": "employee:dev-one", "type": "WROTE", "to_entity": "doc:postmortem-7"},
                        {
                            "from_entity": "defect:crash-7",
                            "type": "ASSIGNED_TO",
                            "to_entity": "employee:dev-one",
                            "event_time": "2026-06-01T10:00:00Z",
                        },
                    ],
                }
            )
            types_written = {e.type for e in res_alias.entities}
            assert types_written == {"Person", "Bug", "Document"}
            rel_types_written = {r.type for r in res_alias.relations}
            assert rel_types_written == {"AUTHORED", "ASSIGNED_TO"}

            # Off-schema entity type rejected in strict mode
            with pytest.raises(ValidationError):
                await g.insert.facts({"entities": [{"type": "UnknownAlienType", "name": "X"}]})

            # max_count=1 on Bug -[ASSIGNED_TO]-> Person:
            # (a) strict + warn -> raises ValidationError
            with pytest.raises(ValidationError):
                await g.insert.facts(
                    {
                        "relations": [
                            {
                                "from_entity": "bug:crash-7",
                                "type": "ASSIGNED_TO",
                                "to_entity": "person:dev-two",
                                "event_time": "2026-06-02T10:00:00Z",
                            }
                        ]
                    },
                    schema_mode="strict",
                    contradiction="warn",
                )

            # (b) warn + warn -> allows both and emits contradiction warning
            res_warn = await g.insert.facts(
                {
                    "relations": [
                        {
                            "from_entity": "bug:crash-7",
                            "type": "ASSIGNED_TO",
                            "to_entity": "person:dev-two",
                            "event_time": "2026-06-02T10:00:00Z",
                        }
                    ]
                },
                schema_mode="warn",
                contradiction="warn",
            )
            assert any(w.code == "contradiction" for w in res_warn.warnings), res_warn.warnings

            # (c) strict + supersede -> retires oldest (dev-one), keeps newest (dev-two)
            res_sup = await g.insert.facts(
                {
                    "entities": [{"type": "Person", "name": "Dev Three"}],
                    "relations": [
                        {
                            "from_entity": "bug:crash-7",
                            "type": "ASSIGNED_TO",
                            "to_entity": "person:dev-three",
                            "event_time": "2026-06-03T10:00:00Z",
                        }
                    ],
                },
                schema_mode="strict",
                contradiction="supersede",
            )
            assert any(w.code == "relation_superseded" for w in res_sup.warnings), res_sup.warnings
            current_assignees = (await g.relations.list(from_entity="bug:crash-7", type="ASSIGNED_TO")).items
            assert len(current_assignees) == 1
            assert current_assignees[0].to_entity == "person:dev-three"

            # Retired relations still visible with include_invalidated=True
            all_assignees = (
                await g.relations.list(from_entity="bug:crash-7", type="ASSIGNED_TO", include_invalidated=True)
            ).items
            assert len(all_assignees) == 3
            retired = [r for r in all_assignees if not r.is_current]
            assert len(retired) == 2
            assert all(r.invalidated_at is not None and r.invalidated_by is not None for r in retired)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 3. insert.facts provenance metadata & deterministic idempotent IDs
# ---------------------------------------------------------------------------


def test_insert_facts_provenance_and_deterministic_ids():
    async def _run():
        schema = build_enterprise_schema()
        facts = _INGEST_STATE["facts"]
        ag = _INGEST_STATE["ag"]

        # Deterministic ID formulas
        assert entity_id("Product", "ActionGenie") == "product:actiongenie"
        doc0 = ag["documents"][0]
        author_eid = f"person:{doc0['author'].lower()}"
        doc_eid = f"document:{doc0['id'].lower()}"
        expected_rid = relation_id(author_eid, "AUTHORED", doc_eid)

        async with SelfGraph(store=_new_store(), namespace=NS_MAIN, schema=schema, schema_mode="strict") as g:
            rel = await g.relations.get(expected_rid)
            assert rel is not None
            assert rel.revision == 1
            assert rel.is_current is True

            # Verify evidence preserves HERB source record ID
            ev_page = await g.relations.evidence(expected_rid)
            src_ids = {ev.source_id for ev in ev_page.items}
            assert doc0["id"] in src_ids, f"Expected {doc0['id']} in {src_ids}"

            # Idempotent re-upsert of exact same facts produces 0 new entities & keeps revision=1
            before_count = (await g.namespaces())
            before_main = next(n for n in before_count if n.namespace == NS_MAIN)
            subset = {"entities": facts["entities"][:10], "relations": facts["relations"][:10]}
            await g.insert.facts(subset, source_id="herb:ActionGenie.json")
            after_main = next(n for n in await g.namespaces() if n.namespace == NS_MAIN)
            assert after_main.entities == before_main.entities
            assert after_main.relations == before_main.relations
            rel_after = await g.relations.get(expected_rid)
            assert rel_after is not None and rel_after.revision == 1

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. insert.text + source_id + event_time + replace_source=True + as_of time-travel
# ---------------------------------------------------------------------------


def test_insert_text_replace_source_and_as_of_time_travel():
    async def _run():
        ag = _INGEST_STATE["ag"]
        schema = build_enterprise_schema()
        # Real HERB Market Research Report v1 (2026-06-10) -> final v2 (2026-06-12) -> latest v3 (2026-06-14)
        mrr_docs = [d for d in ag["documents"] if d["type"] == "Market Research Report"]
        assert len(mrr_docs) >= 2
        doc_v1, doc_v2 = mrr_docs[0], mrr_docs[1]

        async with SelfGraph(
            store=_new_store(),
            namespace=NS_TEMPORAL,
            schema=schema,
            schema_mode="strict",
            contradiction="supersede",
        ) as g:
            # T1: 2026-06-10 — draft Market Research Report authored by eid_13fdff84, bug assigned to Alice
            r1 = await g.insert.text(
                doc_v1["content"][:800],
                source_id="mrr:actiongenie",
                event_time="2026-06-10T02:50:00Z",
                metadata={"herb_record_id": doc_v1["id"], "stage": "draft"},
                replace_source=True,
                facts={
                    "entities": [
                        {"id": "product:actiongenie", "type": "Product", "name": "ActionGenie"},
                        {"id": "document:mrr", "type": "Document", "name": "Market Research Report"},
                        {"id": "person:alice-t1", "type": "Person", "name": "Alice T1"},
                        {"id": "person:bob-t2", "type": "Person", "name": "Bob T2"},
                        {"id": "bug:mrr-gap", "type": "Bug", "name": "MRR Gap Bug"},
                    ],
                    "relations": [
                        {"from_entity": "document:mrr", "type": "BELONGS_TO", "to_entity": "product:actiongenie"},
                        {"from_entity": "person:alice-t1", "type": "REVIEWED", "to_entity": "document:mrr"},
                        {"from_entity": "bug:mrr-gap", "type": "ASSIGNED_TO", "to_entity": "person:alice-t1"},
                    ],
                },
            )
            assert r1.source_diff is not None
            assert len(r1.source_diff.added) == 3
            assert r1.source_diff.retired == []
            t1_write_done = r1.created_at

            # T2: 2026-06-12 — final Market Research Report replaces source:
            #   - KEPT: document:mrr BELONGS_TO product:actiongenie
            #   - RETIRED: person:alice-t1 REVIEWED document:mrr, bug:mrr-gap ASSIGNED_TO person:alice-t1
            #   - ADDED: person:bob-t2 REVIEWED document:mrr, bug:mrr-gap ASSIGNED_TO person:bob-t2
            r2 = await g.insert.text(
                doc_v2["content"][:800],
                source_id="mrr:actiongenie",
                event_time="2026-06-12T10:04:00Z",
                metadata={"herb_record_id": doc_v2["id"], "stage": "final"},
                replace_source=True,
                facts={
                    "entities": [
                        {"id": "product:actiongenie", "type": "Product", "name": "ActionGenie"},
                        {"id": "document:mrr", "type": "Document", "name": "Market Research Report"},
                        {"id": "person:bob-t2", "type": "Person", "name": "Bob T2"},
                        {"id": "bug:mrr-gap", "type": "Bug", "name": "MRR Gap Bug"},
                    ],
                    "relations": [
                        {"from_entity": "document:mrr", "type": "BELONGS_TO", "to_entity": "product:actiongenie"},
                        {"from_entity": "person:bob-t2", "type": "REVIEWED", "to_entity": "document:mrr"},
                        {"from_entity": "bug:mrr-gap", "type": "ASSIGNED_TO", "to_entity": "person:bob-t2"},
                    ],
                },
            )
            assert r2.source_diff is not None
            rid_belongs = relation_id("document:mrr", "BELONGS_TO", "product:actiongenie")
            rid_alice_rev = relation_id("person:alice-t1", "REVIEWED", "document:mrr")
            rid_bob_rev = relation_id("person:bob-t2", "REVIEWED", "document:mrr")
            rid_alice_bug = relation_id("bug:mrr-gap", "ASSIGNED_TO", "person:alice-t1")
            rid_bob_bug = relation_id("bug:mrr-gap", "ASSIGNED_TO", "person:bob-t2")

            assert r2.source_diff.kept == [rid_belongs]
            assert set(r2.source_diff.added) == {rid_bob_rev, rid_bob_bug}
            # Note: bug:mrr-gap ASSIGNED_TO alice was retired by max_count=1 supersede BEFORE replace_source ran,
            # while person:alice-t1 REVIEWED document:mrr was retired by replace_source!
            assert rid_alice_rev in r2.source_diff.retired

            # Current state has Bob, NOT Alice
            assert await g.relations.get(rid_alice_rev) is None
            assert await g.relations.get(rid_alice_bug) is None
            assert await g.relations.get(rid_bob_rev) is not None
            assert await g.relations.get(rid_bob_bug) is not None

            # Retired relation versions preserve full audit trail
            alice_versions = await g.relations.versions(rid_alice_rev)
            assert len(alice_versions) == 1
            assert alice_versions[0].is_current is False
            assert alice_versions[0].invalidated_at is not None
            assert alice_versions[0].invalidated_by == r2.source_version

            # TIME-TRAVEL as_of T1 (2026-06-11): must see Alice, NOT Bob!
            hist_ret = await g.retrieve("Market Research Report", as_of="2026-06-11T00:00:00Z", depth=2)
            hist_rids = {r.id for r in hist_ret.subgraph.relations}
            assert rid_alice_rev in hist_rids, f"Missing T1 relation in as_of read: {hist_rids}"
            assert rid_bob_rev not in hist_rids

            hist_nbrs = await g.neighbors("bug:mrr-gap", as_of="2026-06-11T00:00:00Z")
            assert {n.entity.id for n in hist_nbrs.neighbors} == {"person:alice-t1"}

            hist_path = await g.find_path("person:alice-t1", "product:actiongenie", as_of="2026-06-11T00:00:00Z")
            assert hist_path.found is True and len(hist_path.steps) == 2

            # TIME-TRAVEL as_of T2 (2026-06-13): must see Bob, NOT Alice!
            cur_nbrs = await g.neighbors("bug:mrr-gap", as_of="2026-06-13T00:00:00Z")
            assert {n.entity.id for n in cur_nbrs.neighbors} == {"person:bob-t2"}

            # Bitemporal known_at=t1_write_done: sees only what was written by T1!
            known_t1 = await g.neighbors("document:mrr", known_at=t1_write_done)
            assert "person:alice-t1" in {n.entity.id for n in known_t1.neighbors}
            assert "person:bob-t2" not in {n.entity.id for n in known_t1.neighbors}

            # QUIRK VERIFICATION: insert.text(same_text, replace_source=True, facts=new_facts)
            # Because source_version hashes (source_id, sha256(text)) and restated=False,
            # passing IDENTICAL text with DIFFERENT facts does NOT retire previous facts!
            r3_same = await g.insert.text(
                doc_v2["content"][:800],  # exact same text as r2!
                source_id="mrr:actiongenie",
                event_time="2026-06-15T00:00:00Z",
                replace_source=True,
                facts={
                    "entities": [
                        {"id": "document:mrr", "type": "Document", "name": "Market Research Report"},
                        {"id": "person:carol-t3", "type": "Person", "name": "Carol T3"},
                    ],
                    "relations": [
                        {"from_entity": "person:carol-t3", "type": "REVIEWED", "to_entity": "document:mrr"},
                    ],
                },
            )
            assert r3_same.source_version == r2.source_version
            assert r3_same.source_diff is not None
            assert rid_bob_rev not in r3_same.source_diff.retired, "Documented quirk: unchanged text did not retire prior facts"
            print(
                f"[TEMPORAL] r1->r2 source_diff={r2.source_diff.model_dump()} | "
                f"as_of T1 neighbors={[n.entity.id for n in hist_nbrs.neighbors]} | "
                f"as_of T2 neighbors={[n.entity.id for n in cur_nbrs.neighbors]}"
            )

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. check_answerable (LLM-free abstention)
# ---------------------------------------------------------------------------


def test_check_answerable_llm_free_abstention():
    async def _run():
        ag = _INGEST_STATE["ag"]
        schema = build_enterprise_schema()
        async with SelfGraph(store=_new_store(), namespace=NS_MAIN, schema=schema) as g:
            # Verify no LLM is configured
            assert g.tiers["extraction"] != "llm"

            # Answerable: grounded entity + connected relation/type terms
            t0 = time.perf_counter()
            rep_ans = await g.check_answerable(
                "Who reviewed the Market Research Report for ActionGenie?",
                terms=["Market Research Report", "ActionGenie", "REVIEWED"],
            )
            ms_ans = (time.perf_counter() - t0) * 1000
            assert rep_ans.verdict == "answerable", rep_ans.model_dump()
            assert rep_ans.connected is True
            assert rep_ans.missing == []

            # Real HERB answerable question (free-text term extraction)
            herb_ans_q = ag["answerable_questions"][0]["question"]
            rep_herb_ans = await g.check_answerable(herb_ans_q)
            # Some wording like "IDs" may be partial, while core entities ActionGenie + Market Research Report match
            matched_terms = {tc.term for tc in rep_herb_ans.terms if tc.status != "missing"}
            assert any("actiongenie" in t.lower() for t in matched_terms)

            # Unanswerable: real HERB unanswerable question (competitor demos -> missing terms)
            herb_unans_q = ag["unanswerable_questions"][0]
            t0 = time.perf_counter()
            rep_unans_herb = await g.check_answerable(herb_unans_q)
            ms_unans = (time.perf_counter() - t0) * 1000
            assert rep_unans_herb.verdict in ("partial", "not_answerable")
            assert len(rep_unans_herb.missing) > 0

            # Completely absent domain -> strict "not_answerable"
            rep_absent = await g.check_answerable("What is the quantum flux capacitance of MarsBase9?")
            assert rep_absent.verdict == "not_answerable", rep_absent.model_dump()
            assert len(rep_absent.missing) == len(rep_absent.terms)

            print(
                f"[ANSWERABLE] grounded={rep_ans.verdict} ({ms_ans:.1f}ms) | "
                f"herb_unans={rep_unans_herb.verdict} missing={rep_unans_herb.missing} ({ms_unans:.1f}ms) | "
                f"absent={rep_absent.verdict}"
            )

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. graph.retrieve with numbered citations, check_citations, & subgraph paths
# ---------------------------------------------------------------------------


def test_retrieve_numbered_citations_and_path_extraction():
    async def _run():
        schema = build_enterprise_schema()
        async with SelfGraph(store=_new_store(), namespace=NS_MAIN, schema=schema) as g:
            # BFS retrieval with numbered=True
            t0 = time.perf_counter()
            ret_bfs = await g.retrieve(
                "Market Research Report ActionGenie",
                strategy="bfs",
                depth=2,
                k=10,
                numbered=True,
                budget_tokens=3000,
            )
            ms_bfs = (time.perf_counter() - t0) * 1000
            assert ret_bfs.seeds
            assert ret_bfs.evidence is not None and len(ret_bfs.evidence) > 0
            assert "#1" in ret_bfs.context
            assert len(ret_bfs.subgraph.entities) > 0
            assert len(ret_bfs.subgraph.relations) > 0

            # PPR retrieval with numbered=True
            t0 = time.perf_counter()
            ret_ppr = await g.retrieve(
                "Webhook Timeout Bug AG-101 ActionGenie",
                strategy="ppr",
                depth=2,
                numbered=True,
            )
            ms_ppr = (time.perf_counter() - t0) * 1000
            assert ret_ppr.strategy == "ppr"
            assert ret_ppr.evidence is not None and len(ret_ppr.evidence) > 0

            # check_citations: grounded sentence passes, hallucinated number fails
            # Find an evidence entry that mentions ActionGenie
            ag_ev = next((ev for ev in ret_bfs.evidence if "ActionGenie" in ev.text), None)
            assert ag_ev is not None
            rep_good = check_citations(f"ActionGenie appears in the context [{ag_ev.n}].", ret_bfs)
            assert rep_good.ok is True, rep_good.model_dump()

            rep_bad = check_citations("QuantumZephyr shipped in 2099 [999].", ret_bfs)
            assert rep_bad.ok is False
            assert 999 in rep_bad.unknown

            # Multi-hop shortest path: Person (MRR author) -> Document -> Product
            ag = _INGEST_STATE["ag"]
            mrr_author = f"person:{ag['documents'][0]['author'].lower()}"
            t0 = time.perf_counter()
            path = await g.find_path(mrr_author, "product:actiongenie", max_depth=3, direction="out")
            ms_path = (time.perf_counter() - t0) * 1000
            assert path.found is True
            assert 1 <= len(path.steps) <= 2

            print(
                f"[RETRIEVE] bfs={ms_bfs:.1f}ms (seeds={len(ret_bfs.seeds)}, ents={len(ret_bfs.subgraph.entities)}, "
                f"rels={len(ret_bfs.subgraph.relations)}, ev={len(ret_bfs.evidence)}) | "
                f"ppr={ms_ppr:.1f}ms | find_path={ms_path:.1f}ms (hops={len(path.steps)})"
            )

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 7. Direct parameterized read-only OpenCypher over HydraDB Bolt + Latency Matrix
# ---------------------------------------------------------------------------


def test_direct_parameterized_opencypher_and_latencies():
    async def _run():
        async with SelfGraph(store=_new_store(), namespace=NS_MAIN) as g:
            latencies: dict[str, float] = {}

            async def timed(name: str, query: str, params: dict[str, Any]) -> Any:
                # Warm once, measure 3 runs median
                out = await g.run_cypher(query, params)
                runs = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    out = await g.run_cypher(query, params)
                    runs.append((time.perf_counter() - t0) * 1000)
                latencies[name] = statistics.median(runs)
                return out

            # 1. Indexed extra label + WHERE (NOT <> filter + STARTS WITH)
            r_label = await timed(
                "label_scan_person",
                "MATCH (n:Person) WHERE NOT n.ns <> $ns AND n.sid STARTS WITH $prefix RETURN n.sid AS sid, n.name AS name ORDER BY sid LIMIT 10",
                {"ns": NS_MAIN, "prefix": "person:eid_"},
            )
            assert len(r_label.rows) == 10

            # 2. Property map seek {sid: $sid}
            r_seek = await timed(
                "prop_map_seek_sid",
                "MATCH (n:Entity {sid: $sid}) WHERE NOT n.ns <> $ns RETURN n.sid AS sid, n.name AS name, n.type AS etype",
                {"ns": NS_MAIN, "sid": "product:actiongenie"},
            )
            assert len(r_seek.rows) == 1 and r_seek.rows[0]["name"] == "ActionGenie"

            # 3. OPTIONAL MATCH
            r_opt = await timed(
                "optional_match",
                "MATCH (d:Document) WHERE NOT d.ns <> $ns "
                "OPTIONAL MATCH (p:Person)-[r:RELATES]->(d) WHERE NOT r.ns <> $ns AND r.etype = $etype AND r.is_current = true "
                "RETURN d.sid AS doc, p.sid AS reviewer ORDER BY doc LIMIT 25",
                {"ns": NS_MAIN, "etype": "REVIEWED"},
            )
            assert len(r_opt.rows) > 0
            assert any(row["reviewer"] is None for row in r_opt.rows)
            assert any(row["reviewer"] is not None for row in r_opt.rows)

            # 4. GROUP BY count(*) + ORDER BY count(*) DESC
            r_grp = await timed(
                "groupby_count_orderby",
                "MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE NOT r.ns <> $ns AND r.is_current = true "
                "RETURN r.etype AS etype, count(*) AS cnt ORDER BY cnt DESC",
                {"ns": NS_MAIN},
            )
            assert len(r_grp.rows) >= 5
            counts = [row["cnt"] for row in r_grp.rows]
            assert counts == sorted(counts, reverse=True)

            # 5. IN $list filter (working alternative to any())
            r_in = await timed(
                "where_in_list",
                "MATCH (n:Entity) WHERE NOT n.ns <> $ns AND n.type IN $types RETURN n.type AS t, count(*) AS cnt",
                {"ns": NS_MAIN, "types": ["Bug", "BugEvent", "Feature"]},
            )
            assert {row["t"]: row["cnt"] for row in r_in.rows} == {"Bug": 1, "BugEvent": 1, "Feature": 1}

            # 6. RETURN DISTINCT + 2-hop traversal (working alternative to COUNT(DISTINCT ...))
            r_distinct = await timed(
                "return_distinct_2hop",
                "MATCH (p:Person)-[r1:RELATES]->(d:Document)-[r2:RELATES]->(prod:Product {sid: $prod}) "
                "WHERE NOT r1.ns <> $ns AND NOT r2.ns <> $ns AND r1.etype IN $etypes "
                "RETURN DISTINCT p.sid AS person_sid ORDER BY person_sid",
                {"ns": NS_MAIN, "prod": "product:actiongenie", "etypes": ["AUTHORED", "REVIEWED"]},
            )
            assert len(r_distinct.rows) >= 7

            # 7. Directed variable-length path [*1..2]-> WITH fixed source id (required by HydraDB 0.5.0!)
            ag = _INGEST_STATE["ag"]
            mrr_author_sid = f"person:{ag['documents'][0]['author'].lower()}"
            r_varlen = await timed(
                "directed_varlen_fixed_src",
                "MATCH (a:Entity)-[:RELATES*1..2]->(b:Entity) WHERE a.sid = $src AND NOT a.ns <> $ns "
                "RETURN DISTINCT b.sid AS target",
                {"ns": NS_MAIN, "src": mrr_author_sid},
            )
            targets = {row["target"] for row in r_varlen.rows}
            assert "product:actiongenie" in targets, targets

            # Unanchored variable-length source is rejected by HydraDB 0.5.0
            with pytest.raises(StoreError, match="variable-length MATCH requires a fixed source id"):
                await g.run_cypher(
                    "MATCH (pr:PR)-[:RELATES*1..2]->(prod:Product {sid: $prod}) WHERE NOT pr.ns <> $ns "
                    "RETURN DISTINCT pr.sid AS pr_sid LIMIT 10",
                    {"ns": NS_MAIN, "prod": "product:actiongenie"},
                )

            # Direct raw neo4j AsyncGraphDatabase Bolt parameterized read latency
            driver = AsyncGraphDatabase.driver(HYDRADB_URI, auth=("neo4j", HYDRADB_TOKEN))
            try:
                async with driver.session(database="default") as session:
                    bolt_runs = []
                    for _ in range(5):
                        t0 = time.perf_counter()
                        res = await session.run(
                            "MATCH (p:Person)-[r:RELATES]->(d:Document) "
                            "WHERE NOT r.ns <> $ns AND r.etype = $etype AND r.is_current = true "
                            "RETURN p.sid AS person, d.sid AS doc ORDER BY person LIMIT 20",
                            {"ns": NS_MAIN, "etype": "AUTHORED"},
                        )
                        rows = [rec.data() async for rec in res]
                        bolt_runs.append((time.perf_counter() - t0) * 1000)
                    assert len(rows) > 0
                    latencies["raw_bolt_param_read"] = statistics.median(bolt_runs)
            finally:
                await driver.close()

            # 8. Documented HydraDB 0.5.0 UNSUPPORTED OpenCypher clauses (verify exact errors!)
            with pytest.raises(StoreError, match="DISTINCT aggregate arguments are not executable"):
                await g.run_cypher(
                    "MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE NOT r.ns <> $ns RETURN b.sid AS b, count(DISTINCT a.sid) AS c",
                    {"ns": NS_MAIN},
                )

            with pytest.raises(StoreError, match="WHERE currently supports boolean combinations of property comparisons"):
                await g.run_cypher(
                    "MATCH (n:Entity) WHERE NOT n.ns <> $ns AND any(t IN ['Bug', 'PR'] WHERE t = n.type) RETURN n.sid AS sid",
                    {"ns": NS_MAIN},
                )

            with pytest.raises(StoreError, match="variable-length undirected relationships are not executable"):
                await g.run_cypher(
                    "MATCH (a:Entity)-[:RELATES*1..2]-(b:Entity) WHERE a.sid = $sid RETURN b.sid AS b",
                    {"sid": "product:actiongenie"},
                )

            print("\n[OPENCYPHER LATENCIES (median of 3 runs on HydraDB 0.5.0)]:")
            for name, ms in latencies.items():
                print(f"  {name:28s}: {ms:6.2f} ms")

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 8. Verified SelfGraph 0.3.0 / HydraDBStore Bugs & OSS PR Candidate Proofs
# ---------------------------------------------------------------------------


def test_oss_pr_candidates_live_repro():
    async def _run():
        # Proof A (Bug in 0.3.0; fixed on main for _EDGE, still missing _KEY):
        # checked_cypher flags HydraDB's physical :RELATES edge type as "not stored" on 0 rows
        async with SelfGraph(store=_new_store(), namespace=NS_MAIN) as g:
            cc = await checked_cypher(
                g,
                "MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE NOT r.ns <> $ns AND r.etype = 'NO_SUCH_REL' RETURN a.sid",
                {"ns": NS_MAIN},
            )
            assert any("'RELATES' is not stored" in w for w in cc.warnings), cc.warnings

        # Proof B (STILL OPEN ON MAIN): HydraDBStore.count_nodes_by_ns & count_edges_by_ns stream every row
        # into Python Counter even though HydraDB 0.5.0 natively executes grouped count(*)
        async with SelfGraph(store=_new_store(), namespace=NS_MAIN) as g:
            t0 = time.perf_counter()
            old_nodes = await g.store.count_nodes_by_ns("Entity")
            ms_old_n = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            res_n = await g.run_cypher("MATCH (n:Entity) WHERE n.ns IS NOT NULL RETURN n.ns AS ns, count(*) AS n", {})
            new_nodes = {r["ns"]: int(r["n"]) for r in res_n.rows}
            ms_new_n = (time.perf_counter() - t0) * 1000
            assert old_nodes == new_nodes

            t0 = time.perf_counter()
            old_edges = await g.store.count_edges_by_ns("Entity", "Entity", current_only=True)
            ms_old_e = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            res_e = await g.run_cypher(
                "MATCH (a:Entity)-[r:RELATES]->(b:Entity) WHERE r.is_current = true AND r.ns IS NOT NULL "
                "RETURN r.ns AS ns, count(*) AS n",
                {},
            )
            new_edges = {r["ns"]: int(r["n"]) for r in res_e.rows}
            ms_new_e = (time.perf_counter() - t0) * 1000
            assert old_edges == new_edges
            print(
                f"\n[OSS PR #1] count_nodes_by_ns: old={ms_old_n:.2f}ms ({sum(old_nodes.values())} Bolt rows) "
                f"vs agg={ms_new_n:.2f}ms ({len(res_n.rows)} Bolt rows)"
            )
            print(
                f"[OSS PR #1] count_edges_by_ns: old={ms_old_e:.2f}ms ({sum(old_edges.values())} Bolt rows) "
                f"vs agg={ms_new_e:.2f}ms ({len(res_e.rows)} Bolt rows)"
            )

        # Proof C (STILL OPEN ON MAIN): HydraDBStore.create_edges passes unused $ids param and omits
        # r.id IN $ids in its unset-property probe, causing false-positive synchronous REMOVE writes
        schema = Schema(
            entities=[EntityType(name="Bug"), EntityType(name="Person")],
            relations=[
                RelationType(
                    type="ASSIGNED_TO",
                    from_=RelationEndpoint(types=["Bug"], max_count=1),
                    to=RelationEndpoint(types=["Person"]),
                )
            ],
        )
        store = _new_store()
        queries: list[str] = []
        orig_exec = store._exec

        async def spy_exec(q: str, p: Any = None):
            queries.append(q)
            return await orig_exec(q, p)

        store._exec = spy_exec  # type: ignore[method-assign]
        async with SelfGraph(store=store, namespace=NS_SPY, schema=schema, contradiction="supersede") as g:
            await g.insert.facts(
                {
                    "entities": [
                        {"type": "Bug", "name": "SpyBug"},
                        {"type": "Person", "name": "P1"},
                        {"type": "Person", "name": "P2"},
                        {"type": "Person", "name": "P3"},
                    ],
                    "relations": [{"from_entity": "bug:spybug", "type": "ASSIGNED_TO", "to_entity": "person:p1"}],
                }
            )
            # Supersede so bug:spybug has 1 retired edge with invalidated_at IS NOT NULL
            await g.insert.facts(
                {"relations": [{"from_entity": "bug:spybug", "type": "ASSIGNED_TO", "to_entity": "person:p2"}]}
            )
            queries.clear()
            # Insert a brand-new unrelated edge from bug:spybug
            await g.insert.facts(
                {"relations": [{"from_entity": "bug:spybug", "type": "WATCHED_BY", "to_entity": "person:p3"}]},
                schema_mode="off",
            )
            remove_queries = [q for q in queries if "REMOVE" in q]
            assert len(remove_queries) == 1, "Expected false-positive REMOVE write due to missing r.id IN $ids"
            print(f"[OSS PR #2] Reproduced false-positive REMOVE write on brand-new edge (total queries={len(queries)})")

    asyncio.run(_run())
