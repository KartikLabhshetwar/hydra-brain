.PHONY: help up down status data ingest test eval eval-dev eval-full demo mcp lint clean

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
PRODUCT ?= ActionGenie
LIMIT ?= 20
SPLIT ?= dev

help:
	@echo "HydraBrain — Prove It: HydraDB Hackathon"
	@echo "  make up         Start local HydraDB 0.5.0 node via Docker"
	@echo "  make down       Stop local HydraDB Docker node"
	@echo "  make data       Download Salesforce/HERB benchmark dataset (30 products + metadata)"
	@echo "  make ingest     Ingest HERB products into HydraDB via SelfGraph (SPLIT=dev|all|PRODUCT)"
	@echo "  make eval       Run reproducible HydraBrain vs Vector RAG vs Hybrid RAG benchmark"
	@echo "  make test       Run full pytest verification suite (unit + live HydraDB integration)"
	@echo "  make demo       Start Evidence-Path Studio UI + FastAPI backend on 127.0.0.1:8000"
	@echo "  make mcp        Run read-only HydraBrain MCP server"
	@echo "  make lint       Run ruff linter and formatter checks"

up:
	@bash scripts/start_hydradb.sh

down:
	@docker rm -f hydradb >/dev/null 2>&1 || true

status:
	@curl -fsS http://127.0.0.1:9090/readyz && echo "HydraDB READY (Bolt 127.0.0.1:7687, HTTP 127.0.0.1:8443)"

data:
	@$(PYTHON) -m hydrabrain.data.download

ingest:
	@$(PYTHON) -m hydrabrain.graph.ingest --split $(SPLIT)

eval:
	@$(PYTHON) -m hydrabrain.eval.runner --split $(SPLIT) --limit $(LIMIT)

eval-full:
	@$(PYTHON) -m hydrabrain.eval.runner --split held_out --limit 0

test:
	@$(PYTEST) -v

demo:
	@$(PYTHON) -m uvicorn hydrabrain.api.server:app --host 127.0.0.1 --port 8000

mcp:
	@$(PYTHON) -m hydrabrain.mcp.server

lint:
	@$(RUFF) check src tests
