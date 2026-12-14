# Why Enterprise RAG Fails Even With Frontier Models — And How a Bitemporal Knowledge Graph Beats It Across Gemini, GPT, and Claude

**RAG finds the passage that looks right. It can't tell you how documents connect, or which fact stopped being true last month.**

Every enterprise AI team hits the same wall six weeks after shipping Vector RAG over Slack, GitHub, PRDs, and meeting notes.

Ask a simple lookup question — *"What is our rate-limit policy?"* — and cosine similarity looks magical.

Now ask a question a VP of Engineering or Staff Engineer actually gets paged for:
- *"Which engineer authored the most PR fixes for bugs that customers later reopened?"*
- *"What was the active Product Requirements Document as of July 5 — not the v1 we retired and not the v3 published two days later?"*
- *"Which enterprise accounts reported bugs that engineering later dismissed as won't-fix?"*

Flat vector search doesn't just lose a few percentage points on these questions. It collapses — **even when you plug in the strongest frontier LLMs available.**

To prove it, we built **HydraBrain** — an open-source, verifiable, bitemporal Company Brain powered by **HydraDB v0.5.0** and **SelfGraph v0.3.0** — and ran a strictly leak-free, head-to-head benchmark against fair **Dense Vector RAG** and **Hybrid RAG (BM25 + Dense + RRF)** on **Salesforce/HERB** (30 real enterprise software products, 38,600 artifacts, 1,514 gold questions).

We ran the exact same unseen test set across **three independent frontier model families** — **Gemini 4 Neon**, **OpenAI GPT-6.3 Astra**, and **Claude Opus 4.5** — plus the complete 30-product deterministic suite.

Here is what happened.

---

## The Numbers: Graph Grounding Beats Flat RAG on Every Frontier Model — At 38–43% Lower Cost

On **240 strictly unseen `held_out` questions** across 24 frozen enterprise products (same corpus, same abstention prompt, strict per-arm isolation, uniform v2 scorer):

| Model (240 Unseen HERB Qs) | Vector RAG | Hybrid RAG | **HydraBrain** | Answerable F1 Lift | Med Input Tokens | Cost / Q Savings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemini 4 Neon** | 47.01% | 49.91% | **67.47%** (+20.5 pts) | **2.59×** (53.4% vs 20.7%) | **-52.5%** (945 vs 1,991) | **-37.6%** (-41.7% vs Hyb) |
| **OpenAI GPT-6.3 Astra** | 45.57% | 48.51% | **66.89%** (+21.3 pts) | **2.84×** (52.5% vs 18.5%) | **-52.5%** (945 vs 1,991) | **-38.8%** (-43.3% vs Hyb) |
| **Claude Opus 4.5** | 23.33% | 22.18% | **53.82%** (+30.5 pts) | **2.76×** (34.7% vs 12.6%) | **-52.5%** (945 vs 1,991) | **-38.0%** (-39.9% vs Hyb) |

And on the **full 30-product / 1,514-question deterministic `make eval` run**:
- **30 / 30 products won (100.0%)** against Vector RAG (**29 / 30** against Hybrid RAG).
- **41.19% vs. 9.82%** (**4.19×**) on all 1,197 unseen `held_out` questions, with **87.94% PR F1** (+68.1 pts) and **-67.5% median input tokens** (597 vs. 1,835).
- On the 3 frontier models, structured categories hit **100.0% URL F1** (Neon & Astra) and **90.0%–93.9% PR F1** across all three models.

---

## The Hidden Discovery: Why Better Prompting Cannot Save Flat RAG

The most surprising finding wasn't just that HydraBrain won — it was **why Vector RAG failed differently depending on the model's calibration:**

- **On cautious models (Gemini 4 Neon & GPT-6.3 Astra):** Both RAG baselines followed our abstention prompt faithfully and hit ~99% on unanswerable questions — **by falsely abstaining on 53.5%–56.6% of genuinely answerable questions!** Because flat top-10 chunks broke the join between Slack bug threads, GitHub PRs, and customer accounts, the model looked at noisy fragments and gave up. HydraBrain **cut false abstentions nearly in half** (28.9% on Neon, 32.7% on Astra) and nearly tripled Answerable F1.
- **On assertive models (Claude Opus 4.5):** When the LLM tried harder to synthesize answers from top-10 chunks, Vector RAG and Hybrid RAG **hallucinated on 55.6%–63.0% of unanswerable questions** (44.4% / 37.0% abstention). HydraBrain's structured 0-path proofs pushed unanswerable abstention to **91.36% (+46.9 pts)** while still delivering **2.76× Answerable F1**.

You cannot prompt your way out of missing relational structure. Without a graph, you're stuck choosing between an assistant that refuses half your real questions or one that invents answers when evidence doesn't exist.

---

## 3 Concrete Failure Modes — Side-by-Side in Evidence-Path Studio

You can test every one of these live in our [Evidence-Path Studio](https://hydrabrain-studio.kartik-labhshetwar.workers.dev). Here is what happens side-by-side on real Salesforce/HERB records:

### 1. Multi-Hop Reopened Bug Attribution (`ContextForce`)
*Visual reference: `docs-site/public/images/multi-hop-reopened-bugs.png`*

**Question:** *"Find the employee IDs of engineers who authored maximum number of PRs in ContextForce for bug fixes that are now reopened by customers."*

- **Vector RAG (1,897 tokens):** Pulls 10 Slack messages mentioning "resolved" and "bug". It **misses true author `eid_2542cff3` (David Taylor, PR #37)** completely, leaks **4 unrelated Slack bystanders** (`eid_14a5889d`, `eid_82e9fcef`, `eid_ecaa9084`, `eid_fa16fefb`), and misses 4 of 6 impacted enterprise customers because company names never appear raw in Slack — only `CUST-XXXX` codes do.
- **HydraBrain (`bug_board`, 1,632 tokens, -14%):** Traverses `Person -[OPENED]-> PR -[FIXES]-> Bug -[HAS_EVENT(RESOLVED → REOPENED)]-> BugEvent` and joins `Bug -[IMPACTS]-> Customer -[BELONGS_TO]-> Company`. Returns all **5/5 tied authors** (`eid_2542cff3`, `eid_5782059f`, `eid_8d6fe78d`, `eid_92c62291`, `eid_b4d260c1`), all **6/6 impacted accounts**, and **26 clickable `src` record IDs**.

### 2. Bitemporal `as_of` Supersession & Time-Travel (`ActionGenie`)
*Visual reference: `docs-site/public/images/bitemporal-as-of-supersession.png`*

**Question:** *"What is the current version of the Product Requirements Document for ActionGenie as of 2026-07-05?"*

- **Vector RAG (2,007 tokens):** Cosine similarity is temporally blind. Its **#1 retrieved chunk (`cos=0.7103`) is `PRD [latest]` published on 2026-07-07 — two days in the future.** Its #2 hit (`cos=0.7091`) is a Slack rename thread from August 11. In total, it **leaks 5 future artifacts** while also mixing in the retired `[base]` spec from June 28.
- **HydraBrain (`timeline_as_of`, 455 tokens, -77.3%):** SelfGraph writes versioned specs with `replace_source=True` and `event_time`, stamping `invalidated_at` on retired `CURRENT_VERSION` edges inside HydraDB. At `as_of=2026-07-05`, HydraBrain returns `PRD [final]` (2026-07-02) as **ACTIVE**, `PRD [base]` (2026-06-28) as **RETIRED**, and strictly excludes `PRD [latest]` (2026-07-07) as **FUTURE (EXCLUDED)**.

### 3. Certified Abstention vs. Silent Hallucination (`ActionGenie`)
*Visual reference: `docs-site/public/images/unanswerable-certified-abstention.png`*

**Question:** *"Find names of companies that reported bugs that were later determined to not require any fixes in ActionGenie?"*

- **Vector RAG (1,290 tokens):** Cosine top-k never returns empty. It retrieves 10 high-similarity chunks (`cos=0.7188`, `0.7125`, `0.7055`) from unrelated resolved-bug Slack threads and hands the LLM unverified company name **`NextGenTech`** plus 6 employee IDs — an open invitation to hallucinate.
- **HydraBrain (`bug_board`, 117 tokens, -90.9%):** Verifies **0 qualifying paths** matching dismissed/no-fix bug constraints inside `herb_actiongenie` and emits a **`CERTIFIED ABSTENTION`** with zero fabricated entities.

*(Bonus: in HERB, **98.87% of employees share colliding full names** — e.g., three distinct `Ian Miller`s in ActionGenie across QA in Seattle, Engineering Lead in Berlin, and UX Research in Austin. Keying every `Person` node by immutable `eid_*` cleanly disambiguates all three with 21 verified source records where Vector RAG conflates them.)*

---

## How It Works Under the Hood (And Where We're Honest About Limits)

HydraBrain rests on three deliberate engineering choices:

1. **HydraDB v0.5.0 + SelfGraph v0.3.0 as the single source of truth:** Each product lives in an isolated namespace (`herb_<product>`) with 11 typed entities and 18 provenance-carrying relations. Because HydraDB persists directly to object storage rather than always-on RAM-bound graph clusters, spinning up thousands of isolated per-product or per-customer graphs is finally commercially viable.
2. **Zero free-form LLM Cypher:** The agent never invents database queries. It calls **10 fixed, typed, audited read-only tools** (exposed both to Studio and via a zero-trust **Read-Only MCP Server** via `make mcp`). Every answer returns exact IDs, its directed traversal path, and `src` record IDs.
3. **Honest boundary on open-ended prose:** On pure narrative `content` summarization questions, Hybrid RAG still edges out compact graph summaries (e.g., 17.9% vs. 10.4% on Neon) because our graph payloads optimize for tight structured provenance (median 945 tokens vs. 2,405). The winning production architecture isn't "replace text with graphs" — it's **ground joins, identities, time, and answerability in the graph, then hydrate verified `src` IDs for prose synthesis.**

---

## Try It Live & Reproduce Every Number Yourself

We didn't hide the harness behind private scripts or cherry-picked demos.

- **Try the Live Side-by-Side Studio:** [https://hydrabrain-studio.kartik-labhshetwar.workers.dev](https://hydrabrain-studio.kartik-labhshetwar.workers.dev) *(includes live SelfGraph note ingest, bitemporal `as_of` replay, and full Benchmark Results tab)*
- **Read the Full Docs, Architecture Diagrams & 3-Model Charts:** [https://hydrabrain-docs.kartik-labhshetwar.workers.dev](https://hydrabrain-docs.kartik-labhshetwar.workers.dev)
- **Rerun the Entire Benchmark from Scratch:**

```bash
git clone https://github.com/KartikLabhshetwar/hydra-brain.git
cd hydra-brain
make up && make data && make ingest SPLIT=all
make eval SPLIT=held_out LIMIT=0
```

Works zero-key in deterministic mode, with BYO API keys, or against local Ollama/vLLM via `LLM_BASE_URL`.

Stop hoping cosine similarity will guess how your company's records connect. **Give your agents a verifiable, bitemporal Company Brain.**
