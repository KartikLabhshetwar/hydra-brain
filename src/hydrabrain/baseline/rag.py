"""Fair, reproducible Vector RAG and Hybrid RAG (BM25 + Dense + RRF) baseline for Salesforce/HERB.

Implements:
- Lossless HERB artifact flattener & token-aware chunker preserving exact artifact IDs
  and structured metadata headers (without leaking product-level oracle team/customers fields
  or product filename into artifact text).
- Arm A: Dense Vector RAG (local fastembed BAAI/bge-small-en-v1.5 or pluggable OpenAI embeddings,
  L2-normalized cosine top-k retrieval).
- Arm B: Hybrid RAG (BM25Okapi + Dense Vector fused via Reciprocal Rank Fusion, k=60).
- Provider-agnostic async LLM adapter (OpenAI, Gemini OpenAI-compatible, Anthropic, OpenRouter,
  plus deterministic offline mock mode for CI).
- Exact per-question telemetry (prompt_tokens, completion_tokens, total_tokens, cost_usd,
  retrieval_ms, llm_ms, total_ms, retrieved_artifact_ids).
- Retrieval citation recall evaluator (Recall@5, Recall@10, Recall@20, Precision@K, Hit@K, MRR,
  broken down by question type).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import httpx
import numpy as np
import tiktoken
from rank_bm25 import BM25Okapi

ARTIFACT_COLLECTIONS: tuple[str, ...] = (
    "slack",
    "documents",
    "meeting_transcripts",
    "meeting_chats",
    "urls",
    "prs",
)

BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_EID_RE = re.compile(r"\beid_[0-9a-fA-F]+\b")
_CUST_RE = re.compile(r"\bCUST-\d+\b")
_BM25_RAW_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")

_TIKTOKEN_CACHE: dict[str, tiktoken.Encoding] = {}


# ---------------------------------------------------------------------------
# Token counting & model pricing
# ---------------------------------------------------------------------------


def get_tiktoken_encoding(model: str = "cl100k_base") -> tiktoken.Encoding:
    """Return a cached tiktoken encoding for a model or encoding name."""
    if model in _TIKTOKEN_CACHE:
        return _TIKTOKEN_CACHE[model]
    try:
        enc = tiktoken.get_encoding(model)
    except (KeyError, ValueError):
        try:
            enc = tiktoken.encoding_for_model(model)
        except (KeyError, ValueError):
            enc = tiktoken.get_encoding("cl100k_base")
    _TIKTOKEN_CACHE[model] = enc
    return enc


def count_tokens(text: str, model: str = "cl100k_base") -> int:
    """Count tokens deterministically with tiktoken."""
    if not text:
        return 0
    return len(get_tiktoken_encoding(model).encode(text, disallowed_special=()))


@dataclass(frozen=True)
class ModelPricing:
    """USD pricing per 1,000,000 tokens."""

    input_per_1m_usd: float
    output_per_1m_usd: float


DEFAULT_MODEL_PRICING: dict[str, ModelPricing] = {
    # OpenAI
    "gpt-6.3-astra": ModelPricing(2.50, 15.00),
    "gpt-5.2": ModelPricing(1.75, 14.00),
    "gpt-5": ModelPricing(1.25, 10.00),
    "gpt-5-mini": ModelPricing(0.25, 2.00),
    "gpt-4o": ModelPricing(2.50, 10.00),
    "gpt-4o-mini": ModelPricing(0.15, 0.60),
    "gpt-4.1": ModelPricing(2.00, 8.00),
    "gpt-4.1-mini": ModelPricing(0.40, 1.60),
    "gpt-4.1-nano": ModelPricing(0.10, 0.40),
    "o3": ModelPricing(2.00, 8.00),
    "o3-mini": ModelPricing(1.10, 4.40),
    "o4-mini": ModelPricing(1.10, 4.40),
    # Google Gemini (OpenAI-compatible endpoint)
    "gemini-4-neon": ModelPricing(1.25, 10.00),
    "gemini-2.5-flash": ModelPricing(0.30, 2.50),
    "gemini-2.5-pro": ModelPricing(1.25, 10.00),
    "gemini-2.0-flash": ModelPricing(0.10, 0.40),
    # Anthropic
    "claude-opus-4-5": ModelPricing(5.00, 25.00),
    "claude-opus-4-5-20251101": ModelPricing(5.00, 25.00),
    "claude-opus-4.5": ModelPricing(5.00, 25.00),
    "claude-opus-4-1": ModelPricing(15.00, 75.00),
    "claude-opus-4": ModelPricing(15.00, 75.00),
    "claude-sonnet-4-5": ModelPricing(3.00, 15.00),
    "claude-sonnet-4-20250514": ModelPricing(3.00, 15.00),
    "claude-3-7-sonnet-20250219": ModelPricing(3.00, 15.00),
    "claude-3-5-sonnet-20241022": ModelPricing(3.00, 15.00),
    "claude-3-5-haiku-20241022": ModelPricing(0.80, 4.00),
    "claude-3-5-haiku-latest": ModelPricing(0.80, 4.00),
    # OpenRouter / provider-prefixed aliases
    "openai/gpt-6.3-astra": ModelPricing(2.50, 15.00),
    "openai/gpt-5.2": ModelPricing(1.75, 14.00),
    "openai/gpt-5": ModelPricing(1.25, 10.00),
    "openai/gpt-4o": ModelPricing(2.50, 10.00),
    "openai/gpt-4o-mini": ModelPricing(0.15, 0.60),
    "google/gemini-4-neon": ModelPricing(1.25, 10.00),
    "google/gemini-2.5-pro": ModelPricing(1.25, 10.00),
    "google/gemini-2.5-flash": ModelPricing(0.30, 2.50),
    "anthropic/claude-opus-4-5": ModelPricing(5.00, 25.00),
    "anthropic/claude-opus-4.5": ModelPricing(5.00, 25.00),
    "anthropic/claude-3.5-sonnet": ModelPricing(3.00, 15.00),
    # Local / Deterministic offline CI mock
    "mock-offline": ModelPricing(0.0, 0.0),
}


def resolve_model_pricing(
    model: str,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> ModelPricing:
    """Resolve model pricing via exact match, suffix after '/', or longest prefix match."""
    table = pricing_table if pricing_table is not None else DEFAULT_MODEL_PRICING
    if model in table:
        return table[model]
    if "/" in model:
        stripped = model.split("/", 1)[1]
        if stripped in table:
            return table[stripped]
    # Longest prefix match (e.g. "gpt-4o-mini-2024-07-18" -> "gpt-4o-mini")
    matches = [k for k in table if model.startswith(k)]
    if matches:
        best = max(matches, key=len)
        return table[best]
    return ModelPricing(0.0, 0.0)


def compute_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    model: str,
    pricing_table: dict[str, ModelPricing] | None = None,
) -> float:
    """Compute exact USD cost for a single LLM call."""
    pricing = resolve_model_pricing(model, pricing_table)
    return (
        (prompt_tokens / 1_000_000.0) * pricing.input_per_1m_usd
        + (completion_tokens / 1_000_000.0) * pricing.output_per_1m_usd
    )


# ---------------------------------------------------------------------------
# Core data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArtifactChunk:
    """Single chunk emitted by the lossless HERB artifact flattener."""

    chunk_id: str
    artifact_id: str
    artifact_type: str
    source_product: str
    chunk_index: int
    total_chunks: int
    header: str
    body: str
    text: str
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedItem:
    """Single ranked retrieval result."""

    rank: int
    score: float
    chunk: ArtifactChunk
    dense_score: float | None = None
    dense_rank: int | None = None
    bm25_score: float | None = None
    bm25_rank: int | None = None


@dataclass(frozen=True)
class HERBQuestion:
    """Parsed answerable question from a HERB product file."""

    question_id: str
    product: str
    question: str
    question_type: str
    ground_truth: Any
    citations: tuple[str, ...]


@dataclass(frozen=True)
class ToolCall:
    """Normalized function/tool call emitted by an LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    """Normalized response from any LLM provider."""

    text: str
    model: str
    provider: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    llm_ms: float
    raw_usage: dict[str, Any] = field(default_factory=dict)
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: str = ""


@dataclass
class QuestionTelemetry:
    """Exact per-question telemetry for reproducible cost/latency/retrieval accounting."""

    question: str
    arm: str
    model: str
    provider: str
    answer: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    retrieval_ms: float
    llm_ms: float
    total_ms: float
    retrieved_artifact_ids: list[str]
    retrieved_chunk_ids: list[str] = field(default_factory=list)
    top_k: int = 10
    question_type: str | None = None
    ground_truth_citations: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# HERB Directory & Lossless Artifact Flattener / Chunker
# ---------------------------------------------------------------------------


def _parse_literal(value: Any) -> Any:
    """Safely parse stringified Python dicts/lists used across HERB JSON fields."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped:
        return value
    if (stripped[0] == "[" and stripped[-1] == "]") or (
        stripped[0] == "{" and stripped[-1] == "}"
    ):
        try:
            return ast.literal_eval(stripped)
        except (ValueError, SyntaxError):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
    return value


class HERBDirectory:
    """Global enterprise metadata directory (metadata/employee.json & customers_data.json).

    Strictly allowed by the HERB RAG evaluation protocol (unlike product-level oracle
    'team' and 'customers' lists, which are NEVER read by this baseline).
    """

    def __init__(
        self,
        employees: dict[str, dict[str, Any]] | None = None,
        customers: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.employees: dict[str, dict[str, Any]] = employees or {}
        self.customers: dict[str, dict[str, Any]] = customers or {}

    @classmethod
    def from_files(
        cls,
        employee_path: str | Path | None = None,
        customers_path: str | Path | None = None,
    ) -> HERBDirectory:
        employees: dict[str, dict[str, Any]] = {}
        customers: dict[str, dict[str, Any]] = {}
        if employee_path and Path(employee_path).exists():
            raw_emp = json.loads(Path(employee_path).read_text(encoding="utf-8"))
            if isinstance(raw_emp, dict):
                employees = raw_emp
            elif isinstance(raw_emp, list):
                for item in raw_emp:
                    eid = item.get("employee_id") or item.get("id")
                    if eid:
                        employees[eid] = item
        if customers_path and Path(customers_path).exists():
            raw_cust = json.loads(Path(customers_path).read_text(encoding="utf-8"))
            if isinstance(raw_cust, list):
                for item in raw_cust:
                    cid = item.get("id")
                    if cid:
                        customers[cid] = item
            elif isinstance(raw_cust, dict):
                customers = raw_cust
        return cls(employees=employees, customers=customers)

    def format_employee(self, eid: str) -> str:
        info = self.employees.get(eid)
        if not info:
            return eid
        name = info.get("name", "")
        role = info.get("role", "")
        org = info.get("org", "")
        loc = info.get("location", "")
        details = ", ".join(p for p in (role, org, loc) if p)
        if name and details:
            return f"{name} ({details}) [{eid}]"
        if name:
            return f"{name} [{eid}]"
        return eid

    def format_customer(self, cid: str) -> str:
        info = self.customers.get(cid)
        if not info:
            return cid
        name = info.get("name", "")
        role = info.get("role", "")
        company = info.get("company", "")
        details = ", ".join(p for p in (role, company) if p)
        if name and details:
            return f"{name} ({details}) [{cid}]"
        if company:
            return f"{company} [{cid}]"
        return cid

    def extract_mentioned_profiles(
        self,
        text: str,
        exclude_eids: set[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        excluded = exclude_eids or set()
        emp_profiles: list[str] = []
        seen_eids: set[str] = set()
        for eid in _EID_RE.findall(text):
            if eid in excluded or eid in seen_eids:
                continue
            seen_eids.add(eid)
            if eid in self.employees:
                emp_profiles.append(self.format_employee(eid))

        cust_profiles: list[str] = []
        seen_cids: set[str] = set()
        for cid in _CUST_RE.findall(text):
            if cid in seen_cids:
                continue
            seen_cids.add(cid)
            if cid in self.customers:
                cust_profiles.append(self.format_customer(cid))
        return emp_profiles, cust_profiles


class HERBFlattener:
    """Lossless flattener and token-aware chunker for Salesforce/HERB product artifacts.

    Design guarantees for an unimpeachably fair RAG baseline:
    1. Preserves every artifact across all 6 collections (slack, documents,
       meeting_transcripts, meeting_chats, urls, prs), including duplicate artifact IDs
       with distinct chunk_ids.
    2. Preserves exact artifact_id and full metadata headers on EVERY chunk.
    3. Optionally resolves employee/customer IDs via metadata/{employee,customers_data}.json.
    4. NEVER reads product-level oracle fields ('team', 'customers') and NEVER leaks
       the product filename into indexed chunk text (so codename hops remain genuine).
    5. Token-aware chunking keeps every chunk within max_chunk_tokens (default 450,
       safely inside BGE's 512-token window) with configurable overlap so ZERO tokens
       are silently truncated by the embedder.
    """

    def __init__(
        self,
        directory: HERBDirectory | None = None,
        *,
        enrich_metadata: bool = True,
        max_chunk_tokens: int = 450,
        overlap_tokens: int = 64,
        tokenizer_model: str = "cl100k_base",
    ) -> None:
        if max_chunk_tokens < 64:
            raise ValueError("max_chunk_tokens must be >= 64")
        if overlap_tokens < 0 or overlap_tokens >= max_chunk_tokens:
            raise ValueError("overlap_tokens must be in [0, max_chunk_tokens)")
        self.directory = directory or HERBDirectory()
        self.enrich_metadata = enrich_metadata
        self.max_chunk_tokens = max_chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.tokenizer_model = tokenizer_model
        self._enc = get_tiktoken_encoding(tokenizer_model)

    def _fmt_emp(self, eid: str) -> str:
        return self.directory.format_employee(eid) if self.enrich_metadata else eid

    def _mention_lines(
        self,
        text: str,
        exclude_eids: set[str] | None = None,
    ) -> list[str]:
        if not self.enrich_metadata or not text:
            return []
        emps, custs = self.directory.extract_mentioned_profiles(
            text, exclude_eids=exclude_eids
        )
        lines: list[str] = []
        if emps:
            lines.append("Mentioned Employees: " + "; ".join(emps))
        if custs:
            lines.append("Mentioned Customers: " + "; ".join(custs))
        return lines

    def _split_body_lossless(self, body: str, max_body_tokens: int) -> list[str]:
        """Split body into overlapping token-bounded chunks without dropping any token."""
        if not body:
            return [""]
        tokens = self._enc.encode(body, disallowed_special=())
        if len(tokens) <= max_body_tokens:
            return [body]

        overlap = min(self.overlap_tokens, max(0, max_body_tokens // 3))

        chunks: list[str] = []
        start = 0
        total = len(tokens)
        while start < total:
            end = min(total, start + max_body_tokens)
            # Snap end slightly backward to a newline boundary if close (only if not final)
            if end < total:
                window_text = self._enc.decode(tokens[start:end])
                last_nl = window_text.rfind("\n")
                if last_nl > int(len(window_text) * 0.72):
                    snapped_tokens = self._enc.encode(
                        window_text[: last_nl + 1], disallowed_special=()
                    )
                    if snapped_tokens and len(snapped_tokens) > overlap:
                        end = start + len(snapped_tokens)
            piece = self._enc.decode(tokens[start:end])
            chunks.append(piece)
            if end >= total:
                break
            next_start = max(start + 1, end - overlap)
            start = next_start
        return chunks

    def _make_chunks(
        self,
        *,
        product: str,
        artifact_type: str,
        artifact_id: str,
        occurrence_index: int,
        header_lines: list[str],
        body: str,
        metadata: dict[str, Any],
    ) -> list[ArtifactChunk]:
        non_empty = [line for line in header_lines if line]
        max_header_tokens = max(48, self.max_chunk_tokens // 3)
        kept_header: list[str] = []
        spill_to_body: list[str] = []
        running_tokens = 0
        for idx_line, line in enumerate(non_empty):
            line_toks = len(self._enc.encode(line + "\n", disallowed_special=()))
            if idx_line == 0 or (running_tokens + line_toks <= max_header_tokens and not spill_to_body):
                kept_header.append(line)
                running_tokens += line_toks
            else:
                spill_to_body.append(line)

        if spill_to_body:
            spill_block = "\n".join(spill_to_body)
            body = f"{spill_block}\n\n{body}" if body else spill_block

        header = "\n".join(kept_header)
        # Reserve 12 tokens for optional "Chunk: i/N\n" suffix
        header_tokens = len(self._enc.encode(header + "\n", disallowed_special=())) + 12
        max_body_tokens = max(96, self.max_chunk_tokens - header_tokens)
        body_parts = self._split_body_lossless(body, max_body_tokens)
        total_chunks = len(body_parts)
        out: list[ArtifactChunk] = []
        dup_suffix = f"::dup{occurrence_index}" if occurrence_index > 0 else ""
        for idx, part in enumerate(body_parts):
            chunk_header = (
                f"{header}\nChunk: {idx + 1}/{total_chunks}"
                if total_chunks > 1
                else header
            )
            full_text = f"{chunk_header}\n{part}" if part else chunk_header
            tok_count = len(self._enc.encode(full_text, disallowed_special=()))
            chunk_id = f"{product}::{artifact_type}::{artifact_id}{dup_suffix}::c{idx}"
            out.append(
                ArtifactChunk(
                    chunk_id=chunk_id,
                    artifact_id=artifact_id,
                    artifact_type=artifact_type,
                    source_product=product,
                    chunk_index=idx,
                    total_chunks=total_chunks,
                    header=chunk_header,
                    body=part,
                    text=full_text,
                    token_count=tok_count,
                    metadata=metadata,
                )
            )
        return out

    def _flatten_slack(
        self, item: dict[str, Any], product: str, occ: int
    ) -> list[ArtifactChunk]:
        aid = str(item["id"])
        channel = _parse_literal(item.get("Channel", {}))
        ch_name = channel.get("name", "") if isinstance(channel, dict) else str(channel)
        ch_id = channel.get("channelID", "") if isinstance(channel, dict) else ""

        msg = _parse_literal(item.get("Message", {}))
        user_obj = msg.get("User", {}) if isinstance(msg, dict) else {}
        if not isinstance(user_obj, dict):
            user_obj = {}
        sender_id = str(user_obj.get("userId", ""))
        timestamp = str(user_obj.get("timestamp", ""))
        text = str(user_obj.get("text", ""))
        utterance_id = str(user_obj.get("utterranceID", ""))
        reactions = msg.get("Reactions", []) if isinstance(msg, dict) else []

        replies_raw = _parse_literal(item.get("ThreadReplies", []))
        reply_lines: list[str] = []
        if isinstance(replies_raw, list) and replies_raw:
            for r in replies_raw:
                rp = _parse_literal(r)
                if isinstance(rp, dict):
                    ru = rp.get("User", rp)
                    r_uid = str(ru.get("userId", "")) if isinstance(ru, dict) else ""
                    r_ts = str(ru.get("timestamp", "")) if isinstance(ru, dict) else ""
                    r_txt = str(ru.get("text", "")) if isinstance(ru, dict) else str(rp)
                    reply_lines.append(
                        f"Reply [{r_ts}] {self._fmt_emp(r_uid)}: {r_txt}"
                    )
                else:
                    reply_lines.append(f"Reply: {rp}")

        body_parts = [text]
        if reactions:
            body_parts.append(f"Reactions: {reactions}")
        if reply_lines:
            body_parts.append("Thread Replies:\n" + "\n".join(reply_lines))
        body = "\n".join(p for p in body_parts if p)

        header_lines = [
            f"[Artifact Type: slack | Artifact ID: {aid}]",
            f"Channel: #{ch_name} ({ch_id})" if ch_id else f"Channel: #{ch_name}",
            f"Sender: {self._fmt_emp(sender_id)}" if sender_id else "",
            f"Timestamp: {timestamp}" if timestamp else "",
        ]
        header_lines.extend(self._mention_lines(body, exclude_eids={sender_id}))

        return self._make_chunks(
            product=product,
            artifact_type="slack",
            artifact_id=aid,
            occurrence_index=occ,
            header_lines=header_lines,
            body=body,
            metadata={
                "channel_name": ch_name,
                "channel_id": ch_id,
                "sender": sender_id,
                "timestamp": timestamp,
                "utterance_id": utterance_id,
            },
        )

    def _flatten_document(
        self, item: dict[str, Any], product: str, occ: int
    ) -> list[ArtifactChunk]:
        aid = str(item["id"])
        doc_type = str(item.get("type", ""))
        date = str(item.get("date", ""))
        author = str(item.get("author", ""))
        link = str(item.get("document_link", ""))
        content = str(item.get("content", ""))
        feedback = item.get("feedback")

        body_parts = [content]
        if feedback:
            body_parts.append(f"\n--- Document Feedback ---\n{feedback}")
        body = "\n".join(p for p in body_parts if p)

        header_lines = [
            f"[Artifact Type: document | Artifact ID: {aid}]",
            f"Document Type: {doc_type}" if doc_type else "",
            f"Author: {self._fmt_emp(author)}" if author else "",
            f"Date: {date}" if date else "",
            f"Link: {link}" if link else "",
        ]
        header_lines.extend(self._mention_lines(body, exclude_eids={author}))

        return self._make_chunks(
            product=product,
            artifact_type="documents",
            artifact_id=aid,
            occurrence_index=occ,
            header_lines=header_lines,
            body=body,
            metadata={
                "type": doc_type,
                "author": author,
                "date": date,
                "document_link": link,
                "has_feedback": bool(feedback),
            },
        )

    def _flatten_meeting_transcript(
        self, item: dict[str, Any], product: str, occ: int
    ) -> list[ArtifactChunk]:
        aid = str(item["id"])
        doc_type = str(item.get("document_type", ""))
        date = str(item.get("date", ""))
        participants_raw = _parse_literal(item.get("participants", []))
        if isinstance(participants_raw, str):
            participants = [participants_raw]
        elif isinstance(participants_raw, list):
            participants = [str(p) for p in participants_raw]
        else:
            participants = []
        transcript = str(item.get("transcript", ""))

        formatted_participants = ", ".join(self._fmt_emp(p) for p in participants)
        header_lines = [
            f"[Artifact Type: meeting_transcript | Artifact ID: {aid}]",
            f"Meeting Topic/Type: {doc_type}" if doc_type else "",
            f"Date: {date}" if date else "",
            f"Participants: {formatted_participants}" if formatted_participants else "",
        ]
        header_lines.extend(
            self._mention_lines(transcript, exclude_eids=set(participants))
        )

        return self._make_chunks(
            product=product,
            artifact_type="meeting_transcripts",
            artifact_id=aid,
            occurrence_index=occ,
            header_lines=header_lines,
            body=transcript,
            metadata={
                "document_type": doc_type,
                "date": date,
                "participants": participants,
            },
        )

    def _flatten_meeting_chat(
        self, item: dict[str, Any], product: str, occ: int
    ) -> list[ArtifactChunk]:
        aid = str(item["id"])
        text = str(item.get("text", ""))
        header_lines = [f"[Artifact Type: meeting_chat | Artifact ID: {aid}]"]
        header_lines.extend(self._mention_lines(text))

        return self._make_chunks(
            product=product,
            artifact_type="meeting_chats",
            artifact_id=aid,
            occurrence_index=occ,
            header_lines=header_lines,
            body=text,
            metadata={},
        )

    def _flatten_url(
        self, item: dict[str, Any], product: str, occ: int
    ) -> list[ArtifactChunk]:
        aid = str(item["id"])
        link = str(item.get("link", ""))
        description = str(item.get("description", ""))
        header_lines = [
            f"[Artifact Type: url | Artifact ID: {aid}]",
            f"URL: {link}" if link else "",
        ]
        body = f"Description: {description}" if description else ""
        return self._make_chunks(
            product=product,
            artifact_type="urls",
            artifact_id=aid,
            occurrence_index=occ,
            header_lines=header_lines,
            body=body,
            metadata={"link": link},
        )

    def _flatten_pr(
        self, item: dict[str, Any], product: str, occ: int
    ) -> list[ArtifactChunk]:
        aid = str(item["id"])
        title = str(item.get("title", ""))
        summary = str(item.get("summary", ""))
        link = str(item.get("link", ""))
        number = str(item.get("number", ""))
        state = str(item.get("state", ""))
        merged = str(item.get("merged", ""))
        mergeable = str(item.get("mergeable", ""))
        created_at = str(item.get("created_at", ""))

        user_obj = _parse_literal(item.get("user", {}))
        author_login = (
            str(user_obj.get("login", ""))
            if isinstance(user_obj, dict)
            else str(user_obj)
        )

        reviews_raw = _parse_literal(item.get("reviews", []))
        review_lines: list[str] = []
        reviewer_ids: set[str] = set()
        if isinstance(reviews_raw, list):
            for rev in reviews_raw:
                rp = _parse_literal(rev)
                if isinstance(rp, dict):
                    r_state = str(rp.get("state", ""))
                    r_user = rp.get("user", {})
                    r_login = (
                        str(r_user.get("login", ""))
                        if isinstance(r_user, dict)
                        else str(r_user)
                    )
                    if r_login:
                        reviewer_ids.add(r_login)
                    r_at = str(rp.get("submitted_at", ""))
                    r_comment = str(rp.get("comment", ""))
                    review_lines.append(
                        f"- Review ({r_state}) by {self._fmt_emp(r_login)} at {r_at}: {r_comment}"
                    )

        body_parts = [f"Summary: {summary}" if summary else ""]
        if review_lines:
            body_parts.append("Reviews:\n" + "\n".join(review_lines))
        body = "\n".join(p for p in body_parts if p)

        header_lines = [
            f"[Artifact Type: pr | Artifact ID: {aid}]",
            f"PR #{number}: {title}" if number else f"Title: {title}",
            f"Author: {self._fmt_emp(author_login)}" if author_login else "",
            f"State: {state} | Merged: {merged} | Mergeable: {mergeable}",
            f"Created At: {created_at}" if created_at else "",
            f"Link: {link}" if link else "",
        ]
        header_lines.extend(
            self._mention_lines(body, exclude_eids={author_login, *reviewer_ids})
        )

        return self._make_chunks(
            product=product,
            artifact_type="prs",
            artifact_id=aid,
            occurrence_index=occ,
            header_lines=header_lines,
            body=body,
            metadata={
                "number": number,
                "title": title,
                "author": author_login,
                "state": state,
                "merged": merged,
                "link": link,
                "created_at": created_at,
            },
        )

    def flatten_product_dict(
        self,
        product_data: dict[str, Any],
        product_name: str,
    ) -> list[ArtifactChunk]:
        """Flatten all 6 artifact collections of one HERB product dict into chunks."""
        handlers = {
            "slack": self._flatten_slack,
            "documents": self._flatten_document,
            "meeting_transcripts": self._flatten_meeting_transcript,
            "meeting_chats": self._flatten_meeting_chat,
            "urls": self._flatten_url,
            "prs": self._flatten_pr,
        }
        chunks: list[ArtifactChunk] = []
        seen_counts: dict[str, int] = defaultdict(int)
        for coll in ARTIFACT_COLLECTIONS:
            handler = handlers[coll]
            for item in product_data.get(coll, []):
                aid = str(item["id"])
                occ = seen_counts[aid]
                seen_counts[aid] += 1
                chunks.extend(handler(item, product_name, occ))
        return chunks

    def flatten_product_file(self, product_path: str | Path) -> list[ArtifactChunk]:
        path = Path(product_path)
        data = json.loads(path.read_text(encoding="utf-8"))
        return self.flatten_product_dict(data, product_name=path.stem)


def load_herb_questions(product_path: str | Path) -> list[HERBQuestion]:
    """Load all answerable_questions from a HERB product JSON file."""
    path = Path(product_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    product = path.stem
    questions: list[HERBQuestion] = []
    for idx, q in enumerate(data.get("answerable_questions", [])):
        raw_cites = _parse_literal(q.get("citations", []))
        if isinstance(raw_cites, str):
            cites_list = [raw_cites]
        elif isinstance(raw_cites, list):
            cites_list = [str(c) for c in raw_cites]
        else:
            cites_list = []
        # Preserve order while deduplicating any repeated citation ID
        unique_cites = tuple(dict.fromkeys(cites_list))
        questions.append(
            HERBQuestion(
                question_id=f"{product}::q{idx}",
                product=product,
                question=str(q["question"]),
                question_type=str(q.get("type", "unknown")),
                ground_truth=_parse_literal(q.get("ground_truth")),
                citations=unique_cites,
            )
        )
    return questions


# ---------------------------------------------------------------------------
# Embedding backends
# ---------------------------------------------------------------------------


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Deterministically L2-normalize a 2D float32 embedding matrix."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / safe_norms).astype(np.float32, copy=False)


class EmbeddingBackend(ABC):
    """Pluggable dense embedding interface."""

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        ...

    def embed_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self.embed_passages(queries)


class FastEmbedBackend(EmbeddingBackend):
    """Local fastembed ONNX backend (default: BAAI/bge-small-en-v1.5)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        query_prefix: str | None = None,
        batch_size: int = 32,
        threads: int | None = None,
    ) -> None:
        from fastembed import TextEmbedding

        self._model_name = model_name
        if query_prefix is None and model_name.lower().startswith("baai/bge-"):
            self._query_prefix = BGE_QUERY_INSTRUCTION
        else:
            self._query_prefix = query_prefix or ""
        self._batch_size = batch_size
        eff_threads = threads if threads is not None else (os.cpu_count() or 4)
        self._model = TextEmbedding(model_name=model_name, threads=eff_threads)

    @property
    def name(self) -> str:
        return f"fastembed:{self._model_name}"

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        # Length-bucketed batching avoids padding short Slack messages to long-doc lengths
        # while returning embeddings in the exact original order.
        order = sorted(range(len(texts)), key=lambda i: (len(texts[i]), i))
        sorted_texts = [texts[i] for i in order]
        sorted_vecs = np.asarray(
            list(self._model.embed(sorted_texts, batch_size=self._batch_size)),
            dtype=np.float32,
        )
        restored = np.empty_like(sorted_vecs)
        for sorted_pos, orig_idx in enumerate(order):
            restored[orig_idx] = sorted_vecs[sorted_pos]
        return l2_normalize(restored)

    def embed_queries(self, queries: Sequence[str]) -> np.ndarray:
        if not queries:
            return np.zeros((0, 0), dtype=np.float32)
        prefixed = [f"{self._query_prefix}{q}" for q in queries]
        vecs = list(self._model.embed(prefixed, batch_size=self._batch_size))
        return l2_normalize(np.asarray(vecs, dtype=np.float32))


class OpenAIEmbeddingBackend(EmbeddingBackend):
    """Pluggable OpenAI / OpenAI-compatible HTTP embeddings backend."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        batch_size: int = 128,
        timeout: float = 60.0,
    ) -> None:
        self._model = model
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self._base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        ).rstrip("/")
        self._batch_size = batch_size
        self._timeout = timeout

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        if not self._api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAIEmbeddingBackend")
        all_vecs: list[list[float]] = []
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        with httpx.Client(timeout=self._timeout) as client:
            for i in range(0, len(texts), self._batch_size):
                batch = list(texts[i : i + self._batch_size])
                resp = client.post(
                    f"{self._base_url}/embeddings",
                    headers=headers,
                    json={"model": self._model, "input": batch},
                )
                resp.raise_for_status()
                payload = resp.json()
                ordered = sorted(payload["data"], key=lambda item: item["index"])
                all_vecs.extend(item["embedding"] for item in ordered)
        return l2_normalize(np.asarray(all_vecs, dtype=np.float32))


class DeterministicHashEmbeddingBackend(EmbeddingBackend):
    """Zero-network deterministic hashed bag-of-tokens embedder for fast unit tests."""

    def __init__(self, dim: int = 256) -> None:
        self._dim = dim

    @property
    def name(self) -> str:
        return f"deterministic-hash:{self._dim}"

    def embed_passages(self, texts: Sequence[str]) -> np.ndarray:
        mat = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in tokenize_for_bm25(text):
                digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                bucket = h % self._dim
                sign = 1.0 if ((h >> 32) & 1) == 0 else -1.0
                mat[row, bucket] += sign
        return l2_normalize(mat)


# ---------------------------------------------------------------------------
# BM25 Tokenizer & Shared Corpus Index + Retrievers (Arm A & Arm B)
# ---------------------------------------------------------------------------


def tokenize_for_bm25(text: str) -> list[str]:
    """Enterprise-aware lexical tokenizer for BM25.

    Preserves exact identifiers (e.g. 'eid_8c5414f1', 'cust-0047', 'onforcex_market_research_report')
    AND emits split sub-tokens (snake_case, kebab-case, camelCase) so both exact ID lookups
    and natural-language queries match cleanly.
    """
    tokens: list[str] = []
    for raw in _BM25_RAW_TOKEN_RE.findall(text):
        lower = raw.lower()
        tokens.append(lower)
        # Emit sub-tokens if raw contains separators or camelCase
        parts = re.split(r"[-_]+", raw)
        sub_tokens: list[str] = []
        for part in parts:
            if not part:
                continue
            pl = part.lower()
            if pl and pl != lower:
                sub_tokens.append(pl)
            camel_parts = _CAMEL_SPLIT_RE.split(part)
            if len(camel_parts) > 1:
                for cp in camel_parts:
                    cl = cp.lower()
                    if cl and cl != lower and cl != pl:
                        sub_tokens.append(cl)
        tokens.extend(sub_tokens)
    return tokens


class HERBCorpusIndex:
    """Shared corpus index backing both Arm A (Dense Vector) and Arm B (Hybrid BM25+RRF)."""

    def __init__(
        self,
        chunks: Sequence[ArtifactChunk],
        embedder: EmbeddingBackend,
        *,
        precomputed_embeddings: np.ndarray | None = None,
    ) -> None:
        self.chunks: list[ArtifactChunk] = list(chunks)
        self.embedder = embedder
        if precomputed_embeddings is not None:
            emb = l2_normalize(precomputed_embeddings)
            if emb.shape[0] != len(self.chunks):
                raise ValueError(
                    f"precomputed_embeddings rows ({emb.shape[0]}) != len(chunks) ({len(self.chunks)})"
                )
            self.embeddings = emb
        else:
            self.embeddings = self.embedder.embed_passages([c.text for c in self.chunks])

        self._bm25_corpus = [tokenize_for_bm25(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(self._bm25_corpus) if self.chunks else None

    def dense_scores(self, query: str) -> np.ndarray:
        if not self.chunks:
            return np.zeros((0,), dtype=np.float32)
        q_vec = self.embedder.embed_queries([query])[0]
        return (self.embeddings @ q_vec).astype(np.float64)

    def bm25_scores(self, query: str) -> np.ndarray:
        if not self.chunks or self.bm25 is None:
            return np.zeros((0,), dtype=np.float64)
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return np.zeros((len(self.chunks),), dtype=np.float64)
        return np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float64)


class BaseRetriever(ABC):
    """Common retriever contract for Arm A and Arm B."""

    arm_name: str

    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        *,
        deduplicate_by_artifact: bool = True,
    ) -> list[RetrievedItem]:
        ...


class DenseVectorRetriever(BaseRetriever):
    """Arm A: Dense Vector RAG (cosine top-k over L2-normalized chunk embeddings)."""

    arm_name = "dense_vector"

    def __init__(self, index: HERBCorpusIndex) -> None:
        self.index = index

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        *,
        deduplicate_by_artifact: bool = True,
    ) -> list[RetrievedItem]:
        if top_k <= 0 or not self.index.chunks:
            return []
        scores = self.index.dense_scores(query)
        order = sorted(
            range(len(self.index.chunks)),
            key=lambda i: (-float(scores[i]), self.index.chunks[i].chunk_id),
        )

        results: list[RetrievedItem] = []
        seen_artifacts: set[str] = set()
        for idx in order:
            chunk = self.index.chunks[idx]
            if deduplicate_by_artifact:
                if chunk.artifact_id in seen_artifacts:
                    continue
                seen_artifacts.add(chunk.artifact_id)
            rank = len(results) + 1
            sc = float(scores[idx])
            results.append(
                RetrievedItem(
                    rank=rank,
                    score=sc,
                    chunk=chunk,
                    dense_score=sc,
                    dense_rank=rank,
                )
            )
            if len(results) >= top_k:
                break
        return results


class HybridRRFRetriever(BaseRetriever):
    """Arm B: Hybrid RAG (BM25 + Dense Vector fused via Reciprocal Rank Fusion, k=60).

    When deduplicate_by_artifact=True (default, MaxP), each unique artifact_id receives
    its best chunk's rank in Dense and its best chunk's rank in BM25 before RRF fusion,
    preventing multi-chunk documents from skewing single-chunk artifact ranks.
    """

    arm_name = "hybrid_rrf"

    def __init__(self, index: HERBCorpusIndex, *, rrf_k: int = 60) -> None:
        if rrf_k <= 0:
            raise ValueError("rrf_k must be > 0")
        self.index = index
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        *,
        deduplicate_by_artifact: bool = True,
    ) -> list[RetrievedItem]:
        if top_k <= 0 or not self.index.chunks:
            return []
        dense_sc = self.index.dense_scores(query)
        bm25_sc = self.index.bm25_scores(query)
        chunks = self.index.chunks

        dense_order = sorted(
            range(len(chunks)),
            key=lambda i: (-float(dense_sc[i]), chunks[i].chunk_id),
        )
        bm25_order = sorted(
            range(len(chunks)),
            key=lambda i: (-float(bm25_sc[i]), chunks[i].chunk_id),
        )

        if not deduplicate_by_artifact:
            dense_ranks = {idx: r + 1 for r, idx in enumerate(dense_order)}
            bm25_ranks = {idx: r + 1 for r, idx in enumerate(bm25_order)}
            fused_indices = sorted(
                range(len(chunks)),
                key=lambda i: (
                    -(
                        1.0 / (self.rrf_k + dense_ranks[i])
                        + 1.0 / (self.rrf_k + bm25_ranks[i])
                    ),
                    -float(dense_sc[i]),
                    chunks[i].chunk_id,
                ),
            )
            results: list[RetrievedItem] = []
            for rank, idx in enumerate(fused_indices[:top_k], start=1):
                dr = dense_ranks[idx]
                br = bm25_ranks[idx]
                rrf_score = 1.0 / (self.rrf_k + dr) + 1.0 / (self.rrf_k + br)
                results.append(
                    RetrievedItem(
                        rank=rank,
                        score=rrf_score,
                        chunk=chunks[idx],
                        dense_score=float(dense_sc[idx]),
                        dense_rank=dr,
                        bm25_score=float(bm25_sc[idx]),
                        bm25_rank=br,
                    )
                )
            return results

        # MaxP artifact-level rank fusion (unbiased across chunk counts)
        dense_art_rank: dict[str, int] = {}
        dense_art_best: dict[str, tuple[int, float]] = {}
        for idx in dense_order:
            aid = chunks[idx].artifact_id
            if aid not in dense_art_rank:
                dense_art_rank[aid] = len(dense_art_rank) + 1
                dense_art_best[aid] = (idx, float(dense_sc[idx]))

        bm25_art_rank: dict[str, int] = {}
        bm25_art_best: dict[str, tuple[int, float]] = {}
        for idx in bm25_order:
            aid = chunks[idx].artifact_id
            if aid not in bm25_art_rank:
                bm25_art_rank[aid] = len(bm25_art_rank) + 1
                bm25_art_best[aid] = (idx, float(bm25_sc[idx]))

        all_aids = list(dense_art_rank.keys())
        fused_aids = sorted(
            all_aids,
            key=lambda aid: (
                -(
                    1.0 / (self.rrf_k + dense_art_rank[aid])
                    + 1.0 / (self.rrf_k + bm25_art_rank[aid])
                ),
                -dense_art_best[aid][1],
                aid,
            ),
        )

        results = []
        for rank, aid in enumerate(fused_aids[:top_k], start=1):
            dr = dense_art_rank[aid]
            br = bm25_art_rank[aid]
            rrf_score = 1.0 / (self.rrf_k + dr) + 1.0 / (self.rrf_k + br)
            # Pick representative chunk from whichever ranker ranked this artifact higher
            chosen_idx = (
                dense_art_best[aid][0] if dr <= br else bm25_art_best[aid][0]
            )
            results.append(
                RetrievedItem(
                    rank=rank,
                    score=rrf_score,
                    chunk=chunks[chosen_idx],
                    dense_score=dense_art_best[aid][1],
                    dense_rank=dr,
                    bm25_score=bm25_art_best[aid][1],
                    bm25_rank=br,
                )
            )
        return results


# ---------------------------------------------------------------------------
# Provider-agnostic Async LLM Adapter
# ---------------------------------------------------------------------------


class AsyncLLMAdapter:
    """Provider-agnostic async LLM client with native tool-calling support.

    Supported providers:
    - 'openai':        OPENAI_API_KEY, OPENAI_BASE_URL (default https://api.openai.com/v1)
    - 'gemini':        GEMINI_API_KEY or GOOGLE_API_KEY, OpenAI-compatible endpoint
                       https://generativelanguage.googleapis.com/v1beta/openai
    - 'anthropic':     ANTHROPIC_API_KEY, https://api.anthropic.com/v1/messages
    - 'openrouter':    OPENROUTER_API_KEY, https://openrouter.ai/api/v1
    - 'openai_compat': Local/custom OpenAI-compatible endpoint via LLM_BASE_URL
                       (e.g., Ollama http://127.0.0.1:11434/v1 or vLLM; API key optional)
    - 'mock':          Deterministic offline mock mode for CI (zero network calls)
    """

    PROVIDER_ALIASES: ClassVar[dict[str, str]] = {
        "local": "openai_compat",
        "ollama": "openai_compat",
        "vllm": "openai_compat",
        "google": "gemini",
    }

    DEFAULT_MODELS: ClassVar[dict[str, str]] = {
        "openai": "gpt-4o-mini",
        "gemini": "gemini-2.5-flash",
        "anthropic": "claude-3-5-sonnet-20241022",
        "openrouter": "openai/gpt-4o-mini",
        "openai_compat": "llama3.1:8b",
        "mock": "mock-offline",
    }

    DEFAULT_BASE_URLS: ClassVar[dict[str, str]] = {
        "openai": "https://api.openai.com/v1",
        "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
        "anthropic": "https://api.anthropic.com/v1",
        "openrouter": "https://openrouter.ai/api/v1",
        "openai_compat": "http://127.0.0.1:11434/v1",
        "mock": "",
    }

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 90.0,
        mock_response_fn: Any | None = None,
        mock_tool_fn: Any | None = None,
        http_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        raw_provider = (
            provider
            or os.environ.get("LLM_PROVIDER")
            or os.environ.get("HYDRABRAIN_LLM_PROVIDER")
            or os.environ.get("HERB_LLM_PROVIDER")
            or "mock"
        ).strip().lower()
        self.provider = self.PROVIDER_ALIASES.get(raw_provider, raw_provider)
        if self.provider not in self.DEFAULT_MODELS:
            raise ValueError(
                f"Unsupported provider '{self.provider}'. Expected one of {sorted(self.DEFAULT_MODELS)}"
            )
        self.model = (
            model
            or os.environ.get("LLM_MODEL")
            or os.environ.get("HYDRABRAIN_LLM_MODEL")
            or os.environ.get("HERB_LLM_MODEL")
            or self.DEFAULT_MODELS[self.provider]
        )
        self.api_key = api_key if api_key is not None else self._resolve_api_key()
        self.base_url = (
            base_url if base_url is not None else self._resolve_base_url()
        ).rstrip("/")
        self.timeout = timeout
        self._mock_response_fn = mock_response_fn
        self._mock_tool_fn = mock_tool_fn
        self._http_transport = http_transport

    def _resolve_api_key(self) -> str:
        if self.provider == "openai":
            return os.environ.get("OPENAI_API_KEY", "")
        if self.provider == "gemini":
            return os.environ.get("GEMINI_API_KEY") or os.environ.get(
                "GOOGLE_API_KEY", ""
            )
        if self.provider == "anthropic":
            return os.environ.get("ANTHROPIC_API_KEY", "")
        if self.provider == "openrouter":
            return os.environ.get("OPENROUTER_API_KEY", "")
        if self.provider == "openai_compat":
            return (
                os.environ.get("LLM_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
                or "local"
            )
        return ""

    def _resolve_base_url(self) -> str:
        if self.provider == "openai":
            return (
                os.environ.get("OPENAI_BASE_URL")
                or os.environ.get("LLM_BASE_URL")
                or self.DEFAULT_BASE_URLS["openai"]
            )
        if self.provider == "gemini":
            return os.environ.get("GEMINI_BASE_URL", self.DEFAULT_BASE_URLS["gemini"])
        if self.provider == "anthropic":
            return os.environ.get(
                "ANTHROPIC_BASE_URL", self.DEFAULT_BASE_URLS["anthropic"]
            )
        if self.provider == "openrouter":
            return os.environ.get(
                "OPENROUTER_BASE_URL", self.DEFAULT_BASE_URLS["openrouter"]
            )
        if self.provider == "openai_compat":
            return (
                os.environ.get("LLM_BASE_URL")
                or os.environ.get("OPENAI_BASE_URL")
                or self.DEFAULT_BASE_URLS["openai_compat"]
            )
        return ""

    def _make_client(self) -> httpx.AsyncClient:
        if self._http_transport is not None:
            return httpx.AsyncClient(
                timeout=self.timeout, transport=self._http_transport
            )
        return httpx.AsyncClient(timeout=self.timeout)

    def _uses_max_completion_tokens(self) -> bool:
        if self.provider != "openai":
            return False
        m = self.model.lower().split("/", 1)[-1]
        return m.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6"))

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        return await self.chat_with_tools(
            messages=[{"role": "user", "content": user_prompt}],
            tools=None,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Backward-compatible alias for generate()."""
        return await self.generate(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
        *,
        system_prompt: str = "",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        if self.provider == "mock":
            return self._generate_mock(
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                t0=t0,
            )

        if self.provider != "openai_compat" and not self.api_key:
            raise RuntimeError(
                f"Missing API key for provider '{self.provider}'. Set the corresponding env var or pass api_key."
            )

        if self.provider == "anthropic":
            return await self._chat_anthropic(
                system_prompt, messages, tools, temperature, max_tokens, t0
            )
        return await self._chat_openai_compat(
            system_prompt, messages, tools, temperature, max_tokens, t0
        )

    def _generate_mock(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None,
        t0: float,
    ) -> LLMResponse:
        prompt_blob = system_prompt + "\n" + json.dumps(messages, default=str)
        if self._mock_tool_fn is not None:
            res = self._mock_tool_fn(system_prompt, messages, tools)
            if isinstance(res, LLMResponse):
                return res
            text = str(res.get("text", ""))
            raw_calls = res.get("tool_calls", [])
            parsed_calls = tuple(
                ToolCall(
                    id=str(tc.get("id", f"call_{i}")),
                    name=str(tc["name"]),
                    arguments=dict(tc.get("arguments") or {}),
                )
                for i, tc in enumerate(raw_calls)
            )
            p_tok = count_tokens(prompt_blob, self.model)
            c_tok = count_tokens(text + json.dumps(raw_calls, default=str), self.model)
            return LLMResponse(
                text=text,
                model=self.model,
                provider="mock",
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                total_tokens=p_tok + c_tok,
                llm_ms=(time.perf_counter() - t0) * 1000.0,
                raw_usage={"mode": "mock"},
                tool_calls=parsed_calls,
                stop_reason="tool_calls" if parsed_calls else "stop",
            )

        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                last_user = m["content"]
                break
        if self._mock_response_fn is not None:
            text = str(self._mock_response_fn(system_prompt, last_user))
        else:
            cited = re.findall(r"Artifact ID:\s*([^\]\|\n]+)", last_user)
            unique_cited = list(dict.fromkeys(c.strip() for c in cited))[:5]
            text = (
                "Offline deterministic mock answer based on retrieved artifacts: "
                + (", ".join(unique_cited) if unique_cited else "none")
            )
        p_tok = count_tokens(system_prompt, self.model) + count_tokens(
            last_user, self.model
        )
        c_tok = count_tokens(text, self.model)
        llm_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            text=text,
            model=self.model,
            provider="mock",
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            llm_ms=llm_ms,
            raw_usage={"mode": "mock"},
            stop_reason="stop",
        )

    @staticmethod
    def _parse_tool_args(raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}

    async def _chat_openai_compat(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        t0: float,
    ) -> LLMResponse:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            headers["HTTP-Referer"] = os.environ.get(
                "OPENROUTER_SITE_URL", "https://hydrabrain.local"
            )
            headers["X-Title"] = os.environ.get("OPENROUTER_APP_NAME", "HydraBrain")

        wire_messages: list[dict[str, Any]] = []
        if system_prompt:
            wire_messages.append({"role": "system", "content": system_prompt})
        for msg in messages:
            role = msg.get("role", "user")
            if role == "assistant" and msg.get("tool_calls"):
                wire_messages.append(
                    {
                        "role": "assistant",
                        "content": msg.get("content") or None,
                        "tool_calls": [
                            {
                                "id": tc["id"],
                                "type": "function",
                                "function": {
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc.get("arguments") or {}),
                                },
                            }
                            for tc in msg["tool_calls"]
                        ],
                    }
                )
            elif role == "tool":
                wire_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg["tool_call_id"],
                        "content": str(msg.get("content", "")),
                    }
                )
            else:
                wire_messages.append(
                    {"role": role, "content": str(msg.get("content", ""))}
                )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": wire_messages,
        }
        if self._uses_max_completion_tokens():
            payload["max_completion_tokens"] = max_tokens
        else:
            payload["temperature"] = temperature
            payload["max_tokens"] = max_tokens

        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get(
                            "parameters", {"type": "object", "properties": {}}
                        ),
                    },
                }
                for t in tools
            ]
            payload["tool_choice"] = "auto"

        async with self._make_client() as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()

        llm_ms = (time.perf_counter() - t0) * 1000.0
        choice = data["choices"][0]
        message = choice.get("message") or {}
        text = str(message.get("content") or "")
        parsed_calls: list[ToolCall] = []
        for idx, tc in enumerate(message.get("tool_calls") or []):
            fn = tc.get("function") or {}
            if fn.get("name"):
                parsed_calls.append(
                    ToolCall(
                        id=str(tc.get("id") or f"call_{idx}"),
                        name=str(fn["name"]),
                        arguments=self._parse_tool_args(fn.get("arguments")),
                    )
                )

        usage = data.get("usage") or {}
        fallback_prompt = count_tokens(
            system_prompt + "\n" + json.dumps(wire_messages, default=str), self.model
        )
        p_tok = int(
            usage.get("prompt_tokens")
            if usage.get("prompt_tokens") is not None
            else fallback_prompt
        )
        c_tok = int(
            usage.get("completion_tokens")
            if usage.get("completion_tokens") is not None
            else count_tokens(text, self.model)
        )
        t_tok = int(
            usage.get("total_tokens")
            if usage.get("total_tokens") is not None
            else p_tok + c_tok
        )
        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.provider,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            llm_ms=llm_ms,
            raw_usage=usage,
            tool_calls=tuple(parsed_calls),
            stop_reason=str(choice.get("finish_reason") or ""),
        )

    async def _chat_anthropic(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None,
        temperature: float,
        max_tokens: int,
        t0: float,
    ) -> LLMResponse:
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        wire_messages: list[dict[str, Any]] = []
        pending_tool_results: list[dict[str, Any]] = []

        def _flush_tool_results() -> None:
            if pending_tool_results:
                wire_messages.append(
                    {"role": "user", "content": list(pending_tool_results)}
                )
                pending_tool_results.clear()

        for msg in messages:
            role = msg.get("role", "user")
            if role == "tool":
                pending_tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": msg["tool_call_id"],
                        "content": str(msg.get("content", "")),
                    }
                )
                continue
            _flush_tool_results()
            if role == "assistant" and msg.get("tool_calls"):
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": str(msg["content"])})
                for tc in msg["tool_calls"]:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": dict(tc.get("arguments") or {}),
                        }
                    )
                wire_messages.append({"role": "assistant", "content": blocks})
            else:
                wire_messages.append(
                    {"role": role, "content": str(msg.get("content", ""))}
                )
        _flush_tool_results()

        payload: dict[str, Any] = {
            "model": self.model,
            "system": system_prompt,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": wire_messages,
        }
        if tools:
            payload["tools"] = [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "input_schema": t.get(
                        "parameters", {"type": "object", "properties": {}}
                    ),
                }
                for t in tools
            ]

        async with self._make_client() as client:
            resp = await client.post(
                f"{self.base_url}/messages", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()

        llm_ms = (time.perf_counter() - t0) * 1000.0
        blocks = data.get("content", [])
        text = "".join(
            b.get("text", "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        )
        parsed_calls = tuple(
            ToolCall(
                id=str(b.get("id") or f"toolu_{i}"),
                name=str(b["name"]),
                arguments=self._parse_tool_args(b.get("input")),
            )
            for i, b in enumerate(blocks)
            if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name")
        )
        usage = data.get("usage") or {}
        fallback_prompt = count_tokens(
            system_prompt + "\n" + json.dumps(wire_messages, default=str), self.model
        )
        p_tok = int(
            usage.get("input_tokens")
            if usage.get("input_tokens") is not None
            else fallback_prompt
        )
        c_tok = int(
            usage.get("output_tokens")
            if usage.get("output_tokens") is not None
            else count_tokens(text, self.model)
        )
        return LLMResponse(
            text=text,
            model=self.model,
            provider=self.provider,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            llm_ms=llm_ms,
            raw_usage=usage,
            tool_calls=parsed_calls,
            stop_reason=str(data.get("stop_reason") or ""),
        )


# ---------------------------------------------------------------------------
# End-to-End RAG Pipeline with Exact Telemetry
# ---------------------------------------------------------------------------

DEFAULT_SYSTEM_PROMPT = (
    "You are an enterprise research analyst answering questions strictly from the "
    "retrieved Salesforce/HERB artifacts below. Cite exact artifact IDs in brackets "
    "(e.g. [20260611-0-a77ec]) for every factual claim. If the retrieved evidence is "
    "insufficient to answer, state clearly what is missing."
)


def build_rag_user_prompt(question: str, items: Sequence[RetrievedItem]) -> str:
    sections: list[str] = ["Retrieved Enterprise Artifacts:"]
    for item in items:
        sections.append(
            f"--- Result #{item.rank} (score={item.score:.4f}) ---\n{item.chunk.text}"
        )
    sections.append(f"\nQuestion: {question}\nAnswer with exact artifact citations:")
    return "\n\n".join(sections)


class RAGPipeline:
    """End-to-end RAG runner pairing a retriever (Arm A or Arm B) with AsyncLLMAdapter."""

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: AsyncLLMAdapter,
        *,
        top_k: int = 10,
        deduplicate_by_artifact: bool = True,
        pricing_table: dict[str, ModelPricing] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.deduplicate_by_artifact = deduplicate_by_artifact
        self.pricing_table = (
            pricing_table if pricing_table is not None else DEFAULT_MODEL_PRICING
        )
        self.system_prompt = system_prompt

    async def answer_question(
        self,
        question: str,
        *,
        top_k: int | None = None,
        question_type: str | None = None,
        ground_truth_citations: Sequence[str] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> QuestionTelemetry:
        k = top_k if top_k is not None else self.top_k
        t_total_start = time.perf_counter()

        t_ret_start = time.perf_counter()
        retrieved = self.retriever.retrieve(
            question,
            top_k=k,
            deduplicate_by_artifact=self.deduplicate_by_artifact,
        )
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        user_prompt = build_rag_user_prompt(question, retrieved)
        llm_resp = await self.llm.generate(
            self.system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        cost_usd = compute_cost_usd(
            llm_resp.prompt_tokens,
            llm_resp.completion_tokens,
            llm_resp.model,
            self.pricing_table,
        )

        return QuestionTelemetry(
            question=question,
            arm=self.retriever.arm_name,
            model=llm_resp.model,
            provider=llm_resp.provider,
            answer=llm_resp.text,
            prompt_tokens=llm_resp.prompt_tokens,
            completion_tokens=llm_resp.completion_tokens,
            total_tokens=llm_resp.total_tokens,
            cost_usd=cost_usd,
            retrieval_ms=retrieval_ms,
            llm_ms=llm_resp.llm_ms,
            total_ms=total_ms,
            retrieved_artifact_ids=[r.chunk.artifact_id for r in retrieved],
            retrieved_chunk_ids=[r.chunk.chunk_id for r in retrieved],
            top_k=k,
            question_type=question_type,
            ground_truth_citations=(
                list(ground_truth_citations) if ground_truth_citations is not None else None
            ),
        )


# ---------------------------------------------------------------------------
# Retrieval Citation Recall Benchmark Evaluator
# ---------------------------------------------------------------------------


@dataclass
class PerQuestionRecall:
    question_id: str
    product: str
    question_type: str
    num_ground_truth: int
    retrieval_ms: float
    recall_at_k: dict[int, float]
    oracle_ceiling_at_k: dict[int, float]
    precision_at_k: dict[int, float]
    hit_at_k: dict[int, float]
    mrr: float
    hits_at_k: dict[int, int]


def evaluate_retrieval_recall(
    retriever: BaseRetriever,
    questions: Sequence[HERBQuestion],
    ks: Sequence[int] = (5, 10, 20),
    *,
    deduplicate_by_artifact: bool = True,
) -> dict[str, Any]:
    """Evaluate Citation Recall@K, Oracle Ceiling@K, Precision@K, Hit@K, and MRR.

    Breaks down metrics overall and by question_type.
    """
    sorted_ks = tuple(sorted(set(ks)))
    max_k = max(sorted_ks)
    per_question: list[PerQuestionRecall] = []

    for q in questions:
        gt_set = set(q.citations)
        t0 = time.perf_counter()
        retrieved = retriever.retrieve(
            q.question,
            top_k=max_k,
            deduplicate_by_artifact=deduplicate_by_artifact,
        )
        ret_ms = (time.perf_counter() - t0) * 1000.0
        ret_ids = [r.chunk.artifact_id for r in retrieved]

        recall_at_k: dict[int, float] = {}
        oracle_at_k: dict[int, float] = {}
        precision_at_k: dict[int, float] = {}
        hit_at_k: dict[int, float] = {}
        hits_at_k: dict[int, int] = {}

        for k in sorted_ks:
            top_ids = set(ret_ids[:k])
            hits = len(top_ids & gt_set)
            hits_at_k[k] = hits
            recall_at_k[k] = hits / len(gt_set) if gt_set else 0.0
            oracle_at_k[k] = min(k, len(gt_set)) / len(gt_set) if gt_set else 0.0
            precision_at_k[k] = hits / k if k > 0 else 0.0
            hit_at_k[k] = 1.0 if hits > 0 else 0.0

        mrr = 0.0
        for rank_idx, aid in enumerate(ret_ids, start=1):
            if aid in gt_set:
                mrr = 1.0 / rank_idx
                break

        per_question.append(
            PerQuestionRecall(
                question_id=q.question_id,
                product=q.product,
                question_type=q.question_type,
                num_ground_truth=len(gt_set),
                retrieval_ms=ret_ms,
                recall_at_k=recall_at_k,
                oracle_ceiling_at_k=oracle_at_k,
                precision_at_k=precision_at_k,
                hit_at_k=hit_at_k,
                mrr=mrr,
                hits_at_k=hits_at_k,
            )
        )

    def _aggregate(rows: Sequence[PerQuestionRecall]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"count": 0}
        total_gt = sum(r.num_ground_truth for r in rows)
        agg: dict[str, Any] = {
            "count": n,
            "avg_gt_citations": round(total_gt / n, 2),
            "total_gt_citations": total_gt,
            "avg_retrieval_ms": round(sum(r.retrieval_ms for r in rows) / n, 3),
            "mrr": round(sum(r.mrr for r in rows) / n, 4),
        }
        for k in sorted_ks:
            macro_rec = sum(r.recall_at_k[k] for r in rows) / n
            micro_rec = (
                sum(r.hits_at_k[k] for r in rows) / total_gt if total_gt > 0 else 0.0
            )
            oracle_ceil = sum(r.oracle_ceiling_at_k[k] for r in rows) / n
            prec = sum(r.precision_at_k[k] for r in rows) / n
            hit = sum(r.hit_at_k[k] for r in rows) / n
            agg[f"recall@{k}"] = round(macro_rec, 4)
            agg[f"micro_recall@{k}"] = round(micro_rec, 4)
            agg[f"oracle_ceiling@{k}"] = round(oracle_ceil, 4)
            agg[f"precision@{k}"] = round(prec, 4)
            agg[f"hit@{k}"] = round(hit, 4)
        return agg

    by_type_rows: dict[str, list[PerQuestionRecall]] = defaultdict(list)
    for row in per_question:
        by_type_rows[row.question_type].append(row)

    return {
        "arm": retriever.arm_name,
        "ks": list(sorted_ks),
        "overall": _aggregate(per_question),
        "by_type": {
            qtype: _aggregate(rows) for qtype, rows in sorted(by_type_rows.items())
        },
        "per_question": [asdict(r) for r in per_question],
    }


def run_herb_retrieval_benchmark(
    data_dir: str | Path = "data/herb",
    products: Sequence[str] = ("ActionGenie", "AnomalyForce"),
    *,
    embedder: EmbeddingBackend | None = None,
    ks: Sequence[int] = (5, 10, 20),
    enrich_metadata: bool = True,
    max_chunk_tokens: int = 450,
    overlap_tokens: int = 64,
    rrf_k: int = 60,
) -> dict[str, Any]:
    """Run full per-product AND combined retrieval recall benchmark for Arm A and Arm B."""
    data_path = Path(data_dir)
    emp_path = (
        data_path / "metadata" / "employee.json"
        if (data_path / "metadata" / "employee.json").exists()
        else data_path / "employee.json"
    )
    cust_path = (
        data_path / "metadata" / "customers_data.json"
        if (data_path / "metadata" / "customers_data.json").exists()
        else data_path / "customers_data.json"
    )
    directory = HERBDirectory.from_files(emp_path, cust_path)
    flattener = HERBFlattener(
        directory=directory,
        enrich_metadata=enrich_metadata,
        max_chunk_tokens=max_chunk_tokens,
        overlap_tokens=overlap_tokens,
    )
    emb = embedder if embedder is not None else FastEmbedBackend()

    per_product_results: dict[str, Any] = {}
    all_chunks: list[ArtifactChunk] = []
    all_embeddings: list[np.ndarray] = []
    all_questions: list[HERBQuestion] = []

    for prod in products:
        nested = data_path / "products" / f"{prod}.json"
        prod_file = nested if nested.exists() else (data_path / f"{prod}.json")
        t_idx = time.perf_counter()
        chunks = flattener.flatten_product_file(prod_file)
        questions = load_herb_questions(prod_file)
        index = HERBCorpusIndex(chunks, emb)
        index_ms = (time.perf_counter() - t_idx) * 1000.0

        arm_a = DenseVectorRetriever(index)
        arm_b = HybridRRFRetriever(index, rrf_k=rrf_k)

        per_product_results[prod] = {
            "num_chunks": len(chunks),
            "num_unique_artifacts": len({c.artifact_id for c in chunks}),
            "num_questions": len(questions),
            "index_build_ms": round(index_ms, 2),
            "dense_vector": evaluate_retrieval_recall(arm_a, questions, ks=ks),
            "hybrid_rrf": evaluate_retrieval_recall(arm_b, questions, ks=ks),
        }
        all_chunks.extend(chunks)
        all_embeddings.append(index.embeddings)
        all_questions.extend(questions)

    # Aggregate macro across per-product evaluations (matching HERB single-product protocol)
    def _merge_per_product(arm_key: str) -> dict[str, Any]:
        merged_pq: list[dict[str, Any]] = []
        for prod in products:
            merged_pq.extend(per_product_results[prod][arm_key]["per_question"])
        by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in merged_pq:
            by_type[r["question_type"]].append(r)

        def _agg_dicts(rows: list[dict[str, Any]]) -> dict[str, Any]:
            n = len(rows)
            total_gt = sum(r["num_ground_truth"] for r in rows)
            out: dict[str, Any] = {
                "count": n,
                "avg_gt_citations": round(total_gt / n, 2),
                "total_gt_citations": total_gt,
                "avg_retrieval_ms": round(
                    sum(r["retrieval_ms"] for r in rows) / n, 3
                ),
                "mrr": round(sum(r["mrr"] for r in rows) / n, 4),
            }
            for k in ks:
                out[f"recall@{k}"] = round(
                    sum(r["recall_at_k"][k] for r in rows) / n, 4
                )
                out[f"micro_recall@{k}"] = round(
                    sum(r["hits_at_k"][k] for r in rows) / total_gt, 4
                )
                out[f"oracle_ceiling@{k}"] = round(
                    sum(r["oracle_ceiling_at_k"][k] for r in rows) / n, 4
                )
                out[f"precision@{k}"] = round(
                    sum(r["precision_at_k"][k] for r in rows) / n, 4
                )
                out[f"hit@{k}"] = round(sum(r["hit_at_k"][k] for r in rows) / n, 4)
            return out

        return {
            "overall": _agg_dicts(merged_pq),
            "by_type": {t: _agg_dicts(rows) for t, rows in sorted(by_type.items())},
        }

    # Also evaluate a combined multi-product corpus index (harder cross-product enterprise setting)
    # Reuse already-computed per-product embeddings (exact bit-for-bit identical vectors).
    t_comb = time.perf_counter()
    stacked_embs = np.vstack(all_embeddings) if all_embeddings else None
    combined_index = HERBCorpusIndex(
        all_chunks, emb, precomputed_embeddings=stacked_embs
    )
    comb_ms = (time.perf_counter() - t_comb) * 1000.0
    combined_results = {
        "num_chunks": len(all_chunks),
        "num_unique_artifacts": len({c.artifact_id for c in all_chunks}),
        "num_questions": len(all_questions),
        "index_build_ms": round(comb_ms, 2),
        "dense_vector": evaluate_retrieval_recall(
            DenseVectorRetriever(combined_index), all_questions, ks=ks
        ),
        "hybrid_rrf": evaluate_retrieval_recall(
            HybridRRFRetriever(combined_index, rrf_k=rrf_k), all_questions, ks=ks
        ),
    }

    return {
        "embedder": emb.name,
        "config": {
            "enrich_metadata": enrich_metadata,
            "max_chunk_tokens": max_chunk_tokens,
            "overlap_tokens": overlap_tokens,
            "rrf_k": rrf_k,
            "ks": list(ks),
        },
        "per_product": per_product_results,
        "aggregate_per_product": {
            "dense_vector": _merge_per_product("dense_vector"),
            "hybrid_rrf": _merge_per_product("hybrid_rrf"),
        },
        "combined_multi_product": combined_results,
    }


def format_benchmark_report(report: dict[str, Any]) -> str:
    """Format a compact human-readable benchmark report table."""
    lines: list[str] = []
    lines.append(f"Embedder: {report['embedder']}")
    lines.append(f"Config:   {report['config']}")

    def _fmt_arm_section(title: str, dense_blk: dict[str, Any], hyb_blk: dict[str, Any]) -> None:
        lines.append(f"\n=== {title} ===")
        hdr = (
            f"{'Split':<12} {'N':>3} {'AvgGT':>6} | "
            f"{'D@5':>6} {'D@10':>6} {'D@20':>6} {'D-P@10':>7} {'D-MRR':>6} | "
            f"{'H@5':>6} {'H@10':>6} {'H@20':>6} {'H-P@10':>7} {'H-MRR':>6} | "
            f"{'Ceil@20':>7}"
        )
        lines.append(hdr)
        lines.append("-" * len(hdr))
        all_splits = [("OVERALL", dense_blk["overall"], hyb_blk["overall"])]
        for qtype in sorted(dense_blk["by_type"].keys()):
            all_splits.append(
                (qtype, dense_blk["by_type"][qtype], hyb_blk["by_type"][qtype])
            )
        for label, d, h in all_splits:
            lines.append(
                f"{label:<12} {d['count']:>3} {d['avg_gt_citations']:>6.1f} | "
                f"{d['recall@5']:>6.3f} {d['recall@10']:>6.3f} {d['recall@20']:>6.3f} "
                f"{d['precision@10']:>7.3f} {d['mrr']:>6.3f} | "
                f"{h['recall@5']:>6.3f} {h['recall@10']:>6.3f} {h['recall@20']:>6.3f} "
                f"{h['precision@10']:>7.3f} {h['mrr']:>6.3f} | "
                f"{d['oracle_ceiling@20']:>7.3f}"
            )

    for prod, pdata in report["per_product"].items():
        _fmt_arm_section(
            f"Product: {prod} (artifacts={pdata['num_unique_artifacts']}, chunks={pdata['num_chunks']}, idx={pdata['index_build_ms']:.0f}ms)",
            pdata["dense_vector"],
            pdata["hybrid_rrf"],
        )

    _fmt_arm_section(
        "AGGREGATE (All 61 Answerable Questions, Per-Product Index)",
        report["aggregate_per_product"]["dense_vector"],
        report["aggregate_per_product"]["hybrid_rrf"],
    )
    comb = report["combined_multi_product"]
    _fmt_arm_section(
        f"COMBINED MULTI-PRODUCT INDEX (artifacts={comb['num_unique_artifacts']}, chunks={comb['num_chunks']})",
        comb["dense_vector"],
        comb["hybrid_rrf"],
    )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run HERB Vector RAG & Hybrid RAG Retrieval Benchmark"
    )
    parser.add_argument(
        "--data-dir", default="/tmp/herb_baseline_data", help="Directory with HERB JSON files"
    )
    parser.add_argument(
        "--output-json",
        default="/tmp/herb_baseline_retrieval_report.json",
        help="Path to write full JSON benchmark report",
    )
    parser.add_argument(
        "--no-enrich",
        action="store_true",
        help="Disable employee/customer metadata directory enrichment",
    )
    args = parser.parse_args()

    result = run_herb_retrieval_benchmark(
        data_dir=args.data_dir,
        enrich_metadata=not args.no_enrich,
    )
    print(format_benchmark_report(result))
    out_path = Path(args.output_json)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON report to {out_path}")
