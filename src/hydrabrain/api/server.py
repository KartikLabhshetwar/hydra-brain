"""FastAPI backend serving Evidence-Path Studio UI and live HydraDB + SelfGraph endpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from hydrabrain.config import DATA_DIR, OUTPUTS_DIR, ROOT_DIR
from hydrabrain.data.loader import list_products, load_product, resolve_split
from hydrabrain.tools.graph_tools import HydraBrainTools

app = FastAPI(title="HydraBrain API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STUDIO_HTML = ROOT_DIR / "ui" / "index.html"


class QueryRequest(BaseModel):
    product: str = "ActionGenie"
    question: str
    as_of: str | None = None


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    if STUDIO_HTML.exists():
        return STUDIO_HTML.read_text()
    return "<h1>HydraBrain API Running</h1><p>UI bundle not yet copied to ui/index.html</p>"


@app.get("/api/health")
async def health() -> dict[str, Any]:
    return {"status": "ok", "products": len(list_products(DATA_DIR)), "dev_split": resolve_split("dev", DATA_DIR)}


@app.get("/api/products")
async def products() -> dict[str, Any]:
    return {"dev": resolve_split("dev", DATA_DIR), "held_out": resolve_split("held_out", DATA_DIR)}


@app.get("/api/benchmark")
async def benchmark() -> dict[str, Any]:
    path = OUTPUTS_DIR / "eval_results.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run make eval first to generate outputs/eval_results.json")
    return json.loads(path.read_text())


@app.get("/api/timeline")
async def timeline(product: str = Query("ActionGenie"), as_of: str | None = Query(None)) -> dict[str, Any]:
    async with HydraBrainTools(product) as tools:
        return await tools.timeline_as_of(as_of_iso=as_of)


@app.get("/api/graph/subgraph")
async def subgraph(product: str = Query("ActionGenie"), query: str = Query("Market Research Report")) -> dict[str, Any]:
    async with HydraBrainTools(product) as tools:
        res = await tools.doc_people(query)
        if not res['employee_ids']:
            return await tools.bug_board()
        return res


@app.post("/api/query")
async def query_endpoint(req: QueryRequest) -> dict[str, Any]:
    ql = req.question.lower()
    async with HydraBrainTools(req.product) as tools:
        if any(k in ql for k in ("author", "reviewer", "market research", "spec", "prd")):
            doc_q = "market research report" if "market research" in ql else ("prd" if "prd" in ql else "technical specification")
            hb = await tools.doc_people(doc_q)
        elif "reopen" in ql:
            hb = await tools.bug_board(reopened_only=True)
        elif any(k in ql for k in ("not require", "dismiss", "no fix")):
            hb = await tools.bug_board(dismissed_only=True)
        elif "revert" in ql:
            hb = await tools.pr_board(reverted_only=True)
        elif "url" in ql or "demo" in ql:
            hb = await tools.url_lookup()
        else:
            hb = await tools.graph_retrieve_and_verify(req.question)
        gate = await tools.check_answerable_gate(req.question)
        tl = await tools.timeline_as_of(as_of_iso=req.as_of) if req.as_of else None
    return {
        "product": req.product,
        "question": req.question,
        "hydrabrain": hb,
        "answerability": gate,
        "timeline": tl,
    }
