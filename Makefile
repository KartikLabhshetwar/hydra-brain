.PHONY: help up down status data ingest test eval eval-dev eval-full eval-export eval-score demo mcp lint clean

PYTHON := .venv/bin/python
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
PRODUCT ?= ActionGenie
LIMIT ?= 20
SPLIT ?= dev
PROVIDER ?=
LLM_MODEL ?=
LLM_BASE_URL ?=
TEMPERATURE ?= 0.0
MAX_TOKENS ?= 512
PER_PRODUCT ?= 10
SEED ?= 42
OUT_DIR ?= outputs/batch_eval
PREDS_DIR ?= $(OUT_DIR)
OUT_JSON ?=
OUT_MD ?=

help:
	@echo "HydraBrain — Prove It: HydraDB Hackathon"
	@echo "  make up          Start local HydraDB 0.5.0 node via Docker"
	@echo "  make down        Stop local HydraDB Docker node"
	@echo "  make data        Download Salesforce/HERB benchmark dataset (30 products + metadata)"
	@echo "  make ingest      Ingest HERB products into HydraDB via SelfGraph (SPLIT=dev|all|PRODUCT)"
	@echo "  make eval        Run reproducible HydraBrain vs Vector RAG vs Hybrid RAG benchmark"
	@echo "  make eval-export Export leak-free stratified per-arm prompt JSONLs (SPLIT=held_out PER_PRODUCT=10 SEED=42)"
	@echo "  make eval-score  Score per-arm prediction JSONLs (OUT_DIR=... PREDS_DIR=... LLM_MODEL=...)"
	@echo "  make test        Run full pytest verification suite (unit + live HydraDB integration)"
	@echo "  make demo        Start Evidence-Path Studio UI + FastAPI backend on 127.0.0.1:8000"
	@echo "  make mcp         Run read-only HydraBrain MCP server"
	@echo "  make lint        Run ruff linter and formatter checks"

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
	@$(PYTHON) -m hydrabrain.eval.runner --split $(SPLIT) --limit $(LIMIT) \
		--temperature $(TEMPERATURE) --max-tokens $(MAX_TOKENS) \
		$(if $(PROVIDER),--provider "$(PROVIDER)",) \
		$(if $(LLM_MODEL),--model "$(LLM_MODEL)",) \
		$(if $(LLM_BASE_URL),--base-url "$(LLM_BASE_URL)",)

eval-full:
	@$(PYTHON) -m hydrabrain.eval.runner --split held_out --limit 0 \
		--temperature $(TEMPERATURE) --max-tokens $(MAX_TOKENS) \
		$(if $(PROVIDER),--provider "$(PROVIDER)",) \
		$(if $(LLM_MODEL),--model "$(LLM_MODEL)",) \
		$(if $(LLM_BASE_URL),--base-url "$(LLM_BASE_URL)",)

eval-export:
	@$(PYTHON) -m hydrabrain.eval.batch_eval export \
		--split $(SPLIT) --per-product $(PER_PRODUCT) --seed $(SEED) --out-dir $(OUT_DIR)

eval-score:
	@$(PYTHON) -m hydrabrain.eval.batch_eval score \
		--manifest $(OUT_DIR)/manifest.json --preds-dir $(PREDS_DIR) --prompts-dir $(OUT_DIR) \
		--model "$(if $(LLM_MODEL),$(LLM_MODEL),gpt-4o-mini)" \
		$(if $(OUT_JSON),--output-json "$(OUT_JSON)",) \
		$(if $(OUT_MD),--output-md "$(OUT_MD)",)

test:
	@$(PYTEST) -v

demo:
	@$(PYTHON) -m uvicorn hydrabrain.api.server:app --host 127.0.0.1 --port 8000

mcp:
	@$(PYTHON) -m hydrabrain.mcp.server

lint:
	@$(RUFF) check src tests
