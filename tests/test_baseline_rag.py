"""Pytest suite validating /tmp/baseline_rag.py:
- HERB artifact chunking fidelity & losslessness (zero oracle leakage)
- Embedding & numpy cosine determinism (fastembed BAAI/bge-small-en-v1.5 + hash)
- BM25 + Dense Reciprocal Rank Fusion (k=60) exact math & MaxP artifact deduplication
- Provider-agnostic AsyncLLMAdapter (OpenAI, Gemini, Anthropic, OpenRouter, mock)
- Token, cost, and latency telemetry accounting
- Real retrieval recall benchmark over ActionGenie.json + AnomalyForce.json
"""

from __future__ import annotations

import asyncio
import json

import httpx
import numpy as np
import pytest

from hydrabrain.baseline import rag as br
from hydrabrain.config import DATA_DIR

ACTION_GENIE_PATH = DATA_DIR / "products" / "ActionGenie.json"
ANOMALY_FORCE_PATH = DATA_DIR / "products" / "AnomalyForce.json"
EMPLOYEE_PATH = DATA_DIR / "metadata" / "employee.json"
CUSTOMERS_PATH = DATA_DIR / "metadata" / "customers_data.json"


@pytest.fixture(scope="module")
def herb_directory() -> br.HERBDirectory:
    return br.HERBDirectory.from_files(EMPLOYEE_PATH, CUSTOMERS_PATH)


@pytest.fixture(scope="module")
def fastembed_backend() -> br.FastEmbedBackend:
    return br.FastEmbedBackend("BAAI/bge-small-en-v1.5")


# ---------------------------------------------------------------------------
# 1. Chunking fidelity & losslessness
# ---------------------------------------------------------------------------


def test_chunking_fidelity_all_artifacts_and_citations_covered(
    herb_directory: br.HERBDirectory,
) -> None:
    flattener = br.HERBFlattener(
        directory=herb_directory,
        enrich_metadata=True,
        max_chunk_tokens=450,
        overlap_tokens=64,
    )

    for prod_path in (ACTION_GENIE_PATH, ANOMALY_FORCE_PATH):
        raw = json.loads(prod_path.read_text(encoding="utf-8"))
        chunks = flattener.flatten_product_file(prod_path)
        questions = br.load_herb_questions(prod_path)

        # Every chunk_id must be globally unique (even for duplicate artifact_ids)
        chunk_ids = [c.chunk_id for c in chunks]
        assert len(chunk_ids) == len(set(chunk_ids))

        # Every raw artifact across all 6 collections must be represented
        expected_artifact_ids = set()
        raw_artifact_count = 0
        for coll in br.ARTIFACT_COLLECTIONS:
            for item in raw.get(coll, []):
                expected_artifact_ids.add(str(item["id"]))
                raw_artifact_count += 1

        chunk_artifact_ids = {c.artifact_id for c in chunks}
        assert expected_artifact_ids == chunk_artifact_ids
        assert len(chunks) >= raw_artifact_count

        # Every single ground-truth citation across all answerable questions exists in index
        all_gt_cites = {cid for q in questions for cid in q.citations}
        assert len(all_gt_cites) > 0
        assert all_gt_cites.issubset(chunk_artifact_ids)

        # Every chunk preserves its exact artifact_id in its header and stays inside BGE 512-tok window
        for c in chunks:
            assert f"Artifact ID: {c.artifact_id}" in c.header
            assert c.token_count <= 512, f"{c.chunk_id} exceeded 512 tokens: {c.token_count}"


def test_duplicate_artifact_id_preserved_losslessly(
    herb_directory: br.HERBDirectory,
) -> None:
    flattener = br.HERBFlattener(directory=herb_directory, enrich_metadata=True)
    chunks = flattener.flatten_product_file(ANOMALY_FORCE_PATH)
    dup_id = "scikit-learn_org_stable_modules_outlier_detection_html"
    matches = [c for c in chunks if c.artifact_id == dup_id]
    assert len(matches) == 2
    assert matches[0].chunk_id != matches[1].chunk_id
    combined = " ".join(c.text for c in matches)
    assert "methods" in combined
    assert "algorithms" in combined


def test_long_document_chunking_preserves_content_and_feedback_without_oracle_leakage(
    herb_directory: br.HERBDirectory,
) -> None:
    flattener = br.HERBFlattener(
        directory=herb_directory,
        enrich_metadata=True,
        max_chunk_tokens=450,
        overlap_tokens=64,
    )
    raw = json.loads(ACTION_GENIE_PATH.read_text(encoding="utf-8"))
    chunks = flattener.flatten_product_dict(raw, product_name="ActionGenie")

    # Document with feedback (first doc in ActionGenie is onforcex_market_research_report)
    doc_item = next(d for d in raw["documents"] if d.get("feedback"))
    doc_chunks = [c for c in chunks if c.artifact_id == doc_item["id"]]
    assert len(doc_chunks) >= 2

    # Header repeated on every chunk, and product filename "ActionGenie" is NOT leaked into onForceX doc
    for i, c in enumerate(doc_chunks):
        assert f"Artifact ID: {doc_item['id']}" in c.header
        assert f"Chunk: {i + 1}/{len(doc_chunks)}" in c.header
        assert "ActionGenie" not in c.text

    # Start of content, end of content, and feedback are all preserved across chunks
    joined_bodies = "\n".join(c.body for c in doc_chunks)
    assert doc_item["content"][:120] in joined_bodies
    assert doc_item["content"][-120:] in joined_bodies
    assert doc_item["feedback"][:100] in joined_bodies
    assert doc_item["feedback"][-100:] in joined_bodies


def test_metadata_enrichment_toggle(herb_directory: br.HERBDirectory) -> None:
    raw = json.loads(ACTION_GENIE_PATH.read_text(encoding="utf-8"))
    # Pick a Slack message mentioning a customer CUST-0047
    sample_slack = next(
        s for s in raw["slack"] if "CUST-" in s["Message"]["User"]["text"]
    )
    mini_product = {
        "slack": [sample_slack],
        "documents": [],
        "meeting_transcripts": [],
        "meeting_chats": [],
        "urls": [],
        "prs": [],
    }
    enriched = br.HERBFlattener(
        directory=herb_directory, enrich_metadata=True
    ).flatten_product_dict(mini_product, "ActionGenie")[0]
    plain = br.HERBFlattener(
        directory=herb_directory, enrich_metadata=False
    ).flatten_product_dict(mini_product, "ActionGenie")[0]

    assert "Mentioned Customers:" in enriched.header
    assert "Mentioned Customers:" not in plain.header
    # Both retain exact original message body
    assert enriched.body == plain.body


# ---------------------------------------------------------------------------
# 2. Embedding & cosine determinism
# ---------------------------------------------------------------------------


def test_l2_normalize_unit_vectors_and_zero_guard() -> None:
    mat = np.array([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 2.0, -2.0]], dtype=np.float32)
    normed = br.l2_normalize(mat)
    assert normed.dtype == np.float32
    assert np.allclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.allclose(normed[1], [0.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(np.linalg.norm(normed[2]), 1.0, atol=1e-6)


def test_fastembed_and_dense_cosine_determinism(
    fastembed_backend: br.FastEmbedBackend,
) -> None:
    texts = [
        "[Artifact Type: document | Artifact ID: doc_1]\nMarket Research Report on AI workflow automation.",
        "[Artifact Type: slack | Artifact ID: slk_1]\n@eid_123 fixed a bug in Kafka stream processing for TechCorp.",
        "[Artifact Type: pr | Artifact ID: pr_1]\nPR #45: Resolve NLP language processing bug reported by TechCorp.",
    ]
    e1 = fastembed_backend.embed_passages(texts)
    e2 = fastembed_backend.embed_passages(texts)
    assert e1.shape == (3, 384)
    assert np.allclose(e1, e2, atol=1e-6)
    assert np.allclose(np.linalg.norm(e1, axis=1), 1.0, atol=1e-5)

    chunks = [
        br.ArtifactChunk(
            chunk_id=f"p::t::a{i}::c0",
            artifact_id=f"a{i}",
            artifact_type="slack",
            source_product="p",
            chunk_index=0,
            total_chunks=1,
            header=f"[Artifact ID: a{i}]",
            body=t,
            text=t,
            token_count=br.count_tokens(t),
        )
        for i, t in enumerate(texts)
    ]
    index = br.HERBCorpusIndex(chunks, fastembed_backend, precomputed_embeddings=e1)
    retriever = br.DenseVectorRetriever(index)

    query = "Which PR resolved the NLP language processing bug for TechCorp?"
    res1 = retriever.retrieve(query, top_k=3)
    res2 = retriever.retrieve(query, top_k=3)

    assert [r.chunk.artifact_id for r in res1] == [r.chunk.artifact_id for r in res2]
    assert [r.score for r in res1] == pytest.approx([r.score for r in res2], abs=1e-6)
    assert res1[0].chunk.artifact_id == "a2"

    # Cross-check exact cosine similarity against manual dot product
    q_vec = fastembed_backend.embed_queries([query])[0]
    expected_scores = {f"a{i}": float(np.dot(e1[i], q_vec)) for i in range(3)}
    for item in res1:
        assert item.score == pytest.approx(expected_scores[item.chunk.artifact_id], abs=1e-5)


# ---------------------------------------------------------------------------
# 3. BM25 + RRF Fusion (k=60) exact math & deduplication
# ---------------------------------------------------------------------------


def test_bm25_tokenizer_preserves_exact_ids_and_splits_subtokens() -> None:
    toks = br.tokenize_for_bm25("PR by eid_8c5414f1 for CUST-0047 in onForceX_market_research")
    assert "eid_8c5414f1" in toks
    assert "cust-0047" in toks
    assert "onforcex_market_research" in toks
    assert "onforcex" in toks
    assert "market" in toks
    assert "research" in toks


def test_hybrid_rrf_exact_formula_and_maxp_deduplication() -> None:
    # Construct 4 chunks across 3 unique artifacts (art_A has 2 chunks)
    chunks = [
        br.ArtifactChunk(
            chunk_id="p::doc::art_A::c0",
            artifact_id="art_A",
            artifact_type="documents",
            source_product="p",
            chunk_index=0,
            total_chunks=2,
            header="[Artifact ID: art_A]",
            body="generic overview text about enterprise software",
            text="generic overview text about enterprise software",
            token_count=7,
        ),
        br.ArtifactChunk(
            chunk_id="p::doc::art_A::c1",
            artifact_id="art_A",
            artifact_type="documents",
            source_product="p",
            chunk_index=1,
            total_chunks=2,
            header="[Artifact ID: art_A]",
            body="more generic overview text about cloud tools",
            text="more generic overview text about cloud tools",
            token_count=8,
        ),
        br.ArtifactChunk(
            chunk_id="p::slack::art_B::c0",
            artifact_id="art_B",
            artifact_type="slack",
            source_product="p",
            chunk_index=0,
            total_chunks=1,
            header="[Artifact ID: art_B]",
            body="exact identifier eid_8c5414f1 submitted PR 45 for TechCorp",
            text="exact identifier eid_8c5414f1 submitted PR 45 for TechCorp",
            token_count=12,
        ),
        br.ArtifactChunk(
            chunk_id="p::slack::art_C::c0",
            artifact_id="art_C",
            artifact_type="slack",
            source_product="p",
            chunk_index=0,
            total_chunks=1,
            header="[Artifact ID: art_C]",
            body="completely unrelated lunch plans for friday afternoon",
            text="completely unrelated lunch plans for friday afternoon",
            token_count=7,
        ),
    ]

    # Stub embedder where art_A chunks rank #1 and #2 in dense, art_B ranks #3, art_C #4
    class _FixedEmbedder(br.EmbeddingBackend):
        @property
        def name(self) -> str:
            return "fixed"

        def embed_passages(self, texts):
            return br.l2_normalize(
                np.array(
                    [
                        [1.0, 0.0],  # art_A::c0 (cos=1.0)
                        [0.9, 0.4],  # art_A::c1 (cos~0.914)
                        [0.8, 0.6],  # art_B::c0 (cos=0.8)
                        [0.0, 1.0],  # art_C::c0 (cos=0.0)
                    ],
                    dtype=np.float32,
                )
            )

        def embed_queries(self, queries):
            return np.array([[1.0, 0.0]], dtype=np.float32)

    idx = br.HERBCorpusIndex(chunks, _FixedEmbedder())
    hybrid = br.HybridRRFRetriever(idx, rrf_k=60)
    query = "eid_8c5414f1 PR 45 TechCorp"

    # MaxP artifact-level RRF:
    # Dense artifact ranks: art_A=1, art_B=2, art_C=3
    # BM25 artifact ranks:  art_B=1 (exact lexical match), art_A & art_C tied at 0 -> chunk_id order => art_A=2, art_C=3
    res_maxp = hybrid.retrieve(query, top_k=3, deduplicate_by_artifact=True)
    assert len(res_maxp) == 3
    assert len({r.chunk.artifact_id for r in res_maxp}) == 3

    by_id = {r.chunk.artifact_id: r for r in res_maxp}
    assert by_id["art_A"].dense_rank == 1
    assert by_id["art_B"].dense_rank == 2
    assert by_id["art_B"].bm25_rank == 1
    for item in res_maxp:
        expected_rrf = 1.0 / (60 + item.dense_rank) + 1.0 / (60 + item.bm25_rank)
        assert item.score == pytest.approx(expected_rrf, rel=1e-9)

    # Chunk-level RRF (deduplicate_by_artifact=False) returns all 4 chunks with exact chunk ranks
    res_raw = hybrid.retrieve(query, top_k=4, deduplicate_by_artifact=False)
    assert len(res_raw) == 4
    assert by_id["art_B"].dense_rank == 2  # unaffected by art_A having 2 chunks
    raw_b = next(r for r in res_raw if r.chunk.artifact_id == "art_B")
    assert raw_b.dense_rank == 3  # pushed to rank 3 without MaxP!


# ---------------------------------------------------------------------------
# 4. Token / Cost Telemetry Math & Provider-Agnostic AsyncLLMAdapter
# ---------------------------------------------------------------------------


def test_model_pricing_and_cost_math() -> None:
    # gpt-4o-mini: $0.15 / 1M input, $0.60 / 1M output
    cost = br.compute_cost_usd(2_000, 500, "gpt-4o-mini")
    expected = (2_000 / 1_000_000) * 0.15 + (500 / 1_000_000) * 0.60
    assert cost == pytest.approx(expected, abs=1e-12)

    # Dated prefix resolution
    cost_dated = br.compute_cost_usd(1_000_000, 1_000_000, "gpt-4o-mini-2024-07-18")
    assert cost_dated == pytest.approx(0.15 + 0.60, abs=1e-9)

    # Provider-prefixed OpenRouter resolution
    cost_or = br.compute_cost_usd(1_000_000, 0, "google/gemini-2.5-flash")
    assert cost_or == pytest.approx(0.30, abs=1e-9)

    # Custom pricing override
    custom = {"my-local-model": br.ModelPricing(0.50, 1.50)}
    assert br.compute_cost_usd(500_000, 200_000, "my-local-model", custom) == pytest.approx(
        0.25 + 0.30, abs=1e-9
    )


def test_async_llm_adapter_all_providers_and_pipeline_telemetry() -> None:
    captured_requests: list[tuple[str, dict[str, str], dict]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), dict(request.headers), body))
        if str(request.url).endswith("/messages"):
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "Anthropic answer [a1]"}],
                    "usage": {"input_tokens": 120, "output_tokens": 18},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "OpenAI-compat answer [a1]"}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 25,
                    "total_tokens": 125,
                },
            },
        )

    transport = httpx.MockTransport(_handler)

    async def _run() -> None:
        # 1) OpenAI
        oa = br.AsyncLLMAdapter(
            provider="openai",
            model="gpt-4o-mini",
            api_key="sk-test",
            http_transport=transport,
        )
        r_oa = await oa.generate("sys", "user")
        assert r_oa.prompt_tokens == 100
        assert r_oa.completion_tokens == 25
        assert r_oa.total_tokens == 125

        # 2) Gemini (OpenAI-compatible endpoint)
        gm = br.AsyncLLMAdapter(
            provider="gemini",
            model="gemini-2.5-flash",
            api_key="gm-test",
            http_transport=transport,
        )
        r_gm = await gm.generate("sys", "user")
        assert r_gm.provider == "gemini"
        assert "generativelanguage.googleapis.com/v1beta/openai/chat/completions" in captured_requests[-1][0]

        # 3) Anthropic
        an = br.AsyncLLMAdapter(
            provider="anthropic",
            model="claude-3-5-sonnet-20241022",
            api_key="ant-test",
            http_transport=transport,
        )
        r_an = await an.generate("sys", "user")
        assert r_an.text == "Anthropic answer [a1]"
        assert r_an.prompt_tokens == 120
        assert r_an.completion_tokens == 18
        assert r_an.total_tokens == 138
        assert captured_requests[-1][1].get("x-api-key") == "ant-test"

        # 4) OpenRouter
        or_cli = br.AsyncLLMAdapter(
            provider="openrouter",
            model="openai/gpt-4o-mini",
            api_key="or-test",
            http_transport=transport,
        )
        r_or = await or_cli.generate("sys", "user")
        assert r_or.provider == "openrouter"
        assert "openrouter.ai/api/v1/chat/completions" in captured_requests[-1][0]

        # 5) End-to-end RAGPipeline with offline deterministic mock mode + custom pricing
        chunks = [
            br.ArtifactChunk(
                chunk_id="p::slack::msg_1::c0",
                artifact_id="msg_1",
                artifact_type="slack",
                source_product="p",
                chunk_index=0,
                total_chunks=1,
                header="[Artifact Type: slack | Artifact ID: msg_1]",
                body="TechCorp reported a bug in ActionGenie analytics.",
                text="[Artifact Type: slack | Artifact ID: msg_1]\nTechCorp reported a bug in ActionGenie analytics.",
                token_count=18,
            ),
            br.ArtifactChunk(
                chunk_id="p::pr::pr_45::c0",
                artifact_id="pr_45",
                artifact_type="prs",
                source_product="p",
                chunk_index=0,
                total_chunks=1,
                header="[Artifact Type: pr | Artifact ID: pr_45]",
                body="Fix analytics dashboard bug for TechCorp.",
                text="[Artifact Type: pr | Artifact ID: pr_45]\nFix analytics dashboard bug for TechCorp.",
                token_count=16,
            ),
        ]
        idx = br.HERBCorpusIndex(chunks, br.DeterministicHashEmbeddingBackend(dim=128))
        pipe = br.RAGPipeline(
            br.HybridRRFRetriever(idx, rrf_k=60),
            br.AsyncLLMAdapter(provider="mock", model="mock-offline"),
            top_k=2,
            pricing_table={"mock-offline": br.ModelPricing(1.0, 2.0)},
        )
        tel = await pipe.answer_question("What fixed the TechCorp analytics bug?")
        assert tel.arm == "hybrid_rrf"
        assert tel.provider == "mock"
        assert tel.prompt_tokens > 0
        assert tel.completion_tokens > 0
        assert tel.total_tokens == tel.prompt_tokens + tel.completion_tokens
        expected_cost = (tel.prompt_tokens / 1e6) * 1.0 + (tel.completion_tokens / 1e6) * 2.0
        assert tel.cost_usd == pytest.approx(expected_cost, abs=1e-12)
        assert tel.retrieval_ms >= 0.0
        assert tel.llm_ms >= 0.0
        assert tel.total_ms >= tel.retrieval_ms
        assert len(tel.retrieved_artifact_ids) == 2
        assert set(tel.retrieved_artifact_ids) == {"msg_1", "pr_45"}

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Real Retrieval Recall Benchmark on ActionGenie.json + AnomalyForce.json
# ---------------------------------------------------------------------------


def test_real_herb_retrieval_benchmark_actiongenie_and_anomalyforce(
    fastembed_backend: br.FastEmbedBackend,
) -> None:
    report = br.run_herb_retrieval_benchmark(
        data_dir=DATA_DIR,
        products=("ActionGenie", "AnomalyForce"),
        embedder=fastembed_backend,
        ks=(5, 10, 20),
        enrich_metadata=True,
    )

    assert report["per_product"]["ActionGenie"]["num_questions"] == 26
    assert report["per_product"]["AnomalyForce"]["num_questions"] == 35
    agg_dense = report["aggregate_per_product"]["dense_vector"]
    agg_hybrid = report["aggregate_per_product"]["hybrid_rrf"]
    assert agg_dense["overall"]["count"] == 61
    assert agg_hybrid["overall"]["count"] == 61

    expected_types = {"company", "content", "person", "pr", "url"}
    assert set(agg_dense["by_type"].keys()) == expected_types
    assert set(agg_hybrid["by_type"].keys()) == expected_types

    # Validate monotonicity and bounds for both arms across overall and every question type
    for arm_block in (agg_dense, agg_hybrid):
        for split in (arm_block["overall"], *arm_block["by_type"].values()):
            r5, r10, r20 = split["recall@5"], split["recall@10"], split["recall@20"]
            c20 = split["oracle_ceiling@20"]
            assert 0.0 <= r5 <= r10 <= r20 <= c20 + 1e-4 <= 1.0001
            assert 0.0 <= split["mrr"] <= 1.0
            assert 0.0 <= split["precision@10"] <= 1.0
            assert split["avg_retrieval_ms"] >= 0.0

    # Sanity check: real retrieval clearly beats random baseline (~20/1170 ≈ 0.017)
    assert agg_dense["overall"]["recall@20"] > 0.05
    assert agg_hybrid["overall"]["recall@20"] > 0.05
