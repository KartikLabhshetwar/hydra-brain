"""Read-only MCP server exposing HydraBrain parameterized graph tools."""

from __future__ import annotations

import json

from mcp.server.mcpserver import MCPServer

from hydrabrain.tools.graph_tools import HydraBrainTools

mcp = MCPServer("hydrabrain")


@mcp.tool()
async def resolve_entity(product: str, query: str, entity_type: str | None = None) -> str:
    """Resolve people (with duplicate-name eid disambiguation), docs, PRs, bugs, customers, or companies."""
    async with HydraBrainTools(product) as tools:
        return json.dumps(await tools.resolve_entity(query, entity_type=entity_type), indent=2)


@mcp.tool()
async def doc_people(product: str, doc_query: str) -> str:
    """Return deduplicated author and reviewer employee IDs across all versions of a document with evidence IDs."""
    async with HydraBrainTools(product) as tools:
        return json.dumps(await tools.doc_people(doc_query), indent=2)


@mcp.tool()
async def bug_board(product: str, reopened_only: bool = False, dismissed_only: bool = False, company: str | None = None) -> str:
    """Multi-hop join across Person -> PR -> Bug -> BugEvent -> Customer -> Company with evidence IDs."""
    async with HydraBrainTools(product) as tools:
        return json.dumps(await tools.bug_board(reopened_only=reopened_only, dismissed_only=dismissed_only, company=company), indent=2)


@mcp.tool()
async def pr_board(
    product: str,
    reverted_only: bool = False,
    topic_query: str | None = None,
    approved: bool | None = None,
    needs_merge: bool = False,
    needs_close: bool = False,
    revert_reason: str | None = None,
) -> str:
    """Query pull requests by topic, approval, merge/close state, and revert reason via HydraDB."""
    async with HydraBrainTools(product) as tools:
        return json.dumps(
            await tools.pr_board(
                reverted_only=reverted_only,
                topic_query=topic_query,
                approved=approved,
                needs_merge=needs_merge,
                needs_close=needs_close,
                revert_reason=revert_reason,
            ),
            indent=2,
        )


@mcp.tool()
async def timeline_as_of(product: str, as_of_iso: str | None = None) -> str:
    """Inspect bitemporal document supersession chains and active vs retired facts as of a timestamp."""
    async with HydraBrainTools(product) as tools:
        return json.dumps(await tools.timeline_as_of(as_of_iso=as_of_iso), indent=2)


@mcp.tool()
async def check_answerable(product: str, question: str) -> str:
    """Run SelfGraph LLM-free answerability and abstention check over HydraDB."""
    async with HydraBrainTools(product) as tools:
        return json.dumps(await tools.check_answerable_gate(question), indent=2)


if __name__ == "__main__":
    mcp.run()
