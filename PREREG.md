# HydraBrain × Salesforce/HERB Benchmark Pre-Registration (DRAFT v1.0)

- **Project:** HydraBrain (HydraDB + SelfGraph vs. Vector RAG — *Prove It: HydraDB Hackathon*)
- **Benchmark:** Salesforce/HERB (`https://huggingface.co/datasets/Salesforce/HERB`)
- **Official Evaluation Code:** `SalesforceAIResearch/HERB/code/evaluate.py` (SHA-256: `f876ddca2ee7d45ac099018487d5f53c33cf763af1ba747459b4135c1a6b9e83`)
- **Ground-Truth Audit Artifact:** `/tmp/herb_audit.json` (SHA-256: `57a36784c3974c8d901ab93f9ebb4229a241620a7b5384c2dc199867517a5aa7`)
- **Pre-Registration Date (UTC):** `2026-12-13T12:27:42Z`
- **Status:** Frozen draft prior to any held-out evaluation runs.

---

## 1. Verified Benchmark Ground Truth

Across all **30 products** (timestamp span `2025-01-18T01:09:00` to `2027-07-16T15:44:00`) and **3 global metadata files** (`employee.json`: 530 employees across 6 orgs / 10 roles; `customers_data.json`: 120 customers across 10 companies; `salesforce_team.json`: 18 VP trees covering all 530 employees):

- **Core Content Artifacts (6 types):** **38,600** total (`slack`: 33,632, `prs`: 3,562 [1,267 internal Salesforce + 2,295 external reference PRs; 4,609 nested reviews], `urls`: 635, `documents`: 400, `meeting_transcripts`: 321, `meeting_chats`: 50). Product JSONs also contain 1,370 `team` memberships and 720 `customers` memberships (forbidden for direct RAG use per HERB README).
- **Questions:** **1,514** total = **815 answerable** (`person`: 260, `content`: 238 [208 `str` + 30 `list[str]`], `pr`: 167, `company`: 130, `url`: 20) + **699 unanswerable**.
- **Gold Citations:** **57,911** citations across 815 answerable questions (0 missing IDs; min 11, max 683, mean 71.06/question).
- **Critical Structural Bottlenecks Verified by Audit:**
  1. **Severe Employee Name Collisions:** Only **98** unique full names for **530** `eid_*` records (92 colliding names covering 524/530 = **98.87%** of employees; max 11 employees per name). **252** within-same-product full-name collision instances across all 30 products. **260/260 (100.0%)** of `person` questions involve globally colliding names and **162/260 (62.3%)** involve same-product collisions.
  2. **Zero Direct Company Names in Artifacts:** Company names appear **0 times** across all 38,600 artifacts. Customers appear solely as `CUST-\d{4}` IDs in 1,141 Slack messages, forcing a multi-hop join to `metadata/customers_data.json` for 100% of `company` queries.
  3. **Three 10-Product Workflow Subtypes:** S1 (`meeting_chats=5, docs=15`, 3 doc versions + planning chats), S2 (`meeting_chats=0, docs=15`, 2025 previous release + 2026 new release), and S3 (`meeting_chats=0, docs=10`, competitor analysis + competitor demos), crossing 6 Salesforce orgs (5 products/org).

---

## 2. Deterministic 6-Dev / 24-Held-Out Product Split (Zero-Leakage)

Under our strict dev/held-out discipline, all prompt engineering, schema extraction rules, SelfGraph edge design, and hyperparameter tuning are restricted exclusively to the **6 Dev products**. The **24 Held-Out products** are touched **once** for final pre-registered evaluation after code freeze.

### Deterministic Selection Rule
- **Seed:** `hydrabrain-herb-split-v1`
- **Structural Stratification Constraints:** (1) Exactly 1 product per Salesforce org (all 6 orgs), (2) exactly 2 products per workflow subtype (`S1`, `S2`, `S3`), (3) ≥1 reverted-PR question and ≥1 reopened-bug question in Dev.
- **Selection Criterion:** Among all 1,828 valid stratified subsets, pick the lexicographically smallest `SHA-256("hydrabrain-herb-split-v1:" + ",".join(sorted(products)))`.
- **Selected Split Hash:** `002b983cf768ea4e965bca244f8b27af294f6f8b5a74ec97030c284d594cf8dd`

### Split Summary Table

| Split | Products | Orgs (each) | Subtypes (S1/S2/S3) | Core Artifacts | Answerable | `person` | `content` | `company` | `pr` | `url` | Unanswerable | Reverted-PR Qs | Reopened-Bug Qs | Prev-Release Qs |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dev (20%)** | 6 | 1×6 | 2 / 2 / 2 | 7,736 | 185 | 59 | 46 | 31 | 45 | 4 | 132 | 11 | 3 | 24 |
| **Held-Out (80%)** | 24 | 4×6 | 8 / 8 / 8 | 30,864 | 630 | 201 | 192 | 99 | 122 | 16 | 567 | 23 | 27 | 96 |
| **Total** | 30 | 5×6 | 10 / 10 / 10 | 38,600 | 815 | 260 | 238 | 130 | 167 | 20 | 699 | 34 | 30 | 120 |

- **Dev Products (6):** `ActionGenie, ContextForce, LeadForce, MonitorForce, PersonalizeForce, VizForce`
- **Held-Out Products (24):** `AnomalyForce, AutoTuneForce, CoachForce, CollaborateForce, CollaborationForce, ConnectForce, ContentForce, EdgeForce, ExplainabilityForce, FeedbackForce, FlowForce, ForecastForce, InsightForce, KnowledgeForce, PitchForce, ProposalForce, SearchFlow, SearchForce, SecurityForce, SentimentForce, SummarizeForce, SupportForce, TrendForce, WorkFlowGenie`

---

## 3. Experimental Arms (Controlled Comparison)

All RAG arms share the **identical generator LLM**, **identical embedding model**, **identical judge model** (`gpt-4o`, `temperature=0.00001`), and strictly obey the HERB RAG Evaluation Note (**no direct access to `product["team"]` or `product["customers"]`** — team and customer memberships must be inferred from artifacts + `metadata/*`).

| Arm | Name | Retrieval & Memory Architecture | Purpose |
|---|---|---|---|
| **A0** | `vector-only-rag` | Pure dense vector retrieval (`text-embedding-3-large`, `chunk_size=256`, `chunk_overlap=32`, `top_k=20`) + metadata tools | Classic Vector RAG lower baseline |
| **A** | `hybrid-react-rag` *(Primary Baseline)* | Faithful HERB `react.py` architecture: Hybrid Vector (`top_k=20`) + BM25 (`top_k=20`) EnsembleRetriever + ReActAgent (`max_iterations=10`) + **bug-fixed** structured metadata tools (fixing `role_to_id_search` KeyError at line 80 and `id_to_role_search` key/value bug at line 236 of `metadata_search_functions.py` so the baseline is genuinely competitive) | Official HERB strong baseline |
| **B** | `hydrabrain` *(Primary Treatment)* | **HydraDB + SelfGraph**: (1) Canonical entity registry grounding `eid_*`, `CUST-*`, product codenames/repos/doc-slugs, and Slack channel roles; (2) Typed temporal event graph (`AUTHORED`, `REVIEWED`, `REVERTS`, `REOPENS`, `DISMISSED_NO_FIX`, `IMPACTS_CUSTOMER`, `SUPERSEDES_DOC`, `MENTIONS_PR`, `SHARED_DEMO`); (3) Multi-hop graph + HydraDB hybrid retrieval + structured aggregation + evidence-sufficiency abstention gate | Primary treatment |
| **C1** | `ablation-no-graph` | HydraDB hybrid retrieval + canonical IDs, **without** SelfGraph multi-hop traversal or temporal state-machine edges | Isolates SelfGraph & temporal state contribution |
| **C2** | `ablation-no-eid-canon` | HydraBrain using name-string matching instead of canonical `eid_*` / `CUST-*` entity resolution | Isolates entity disambiguation value under 98.9% name collision |
| **C3** | `ablation-no-abstention-gate` | HydraBrain without the evidence-sufficiency abstention gate | Isolates abstention calibration on unanswerable queries |
| **R** | `oracle-ceiling` *(Reference)* | Official `oracle_eval.py` feeding exact gold `citations` + `team` + `customers` to the same generator LLM | Upper-bound headroom reference |

> **Scope Mode:** Primary evaluation runs in **Product-Specific RAG mode** (matching `product_rag.py`, 1 isolated HydraDB/Vector index per product, zero cross-product metadata leakage — fixing the global-leakage quirk in official `metadata_search_functions.py`). Secondary stress test (reported separately) runs in **All-30-Products Global RAG mode** (matching `rag.py`) to test cross-product collision resilience.

---

## 4. Exact Official Evaluation Protocol & Metrics

All scoring uses the exact prompts and normalization logic from `SalesforceAIResearch/HERB/code/evaluate.py` (`gpt-4o`, `temperature=0.00001`, JSON mode):

1. **Per-Type Answerable Metrics:**
   - `person`: `answer_to_employee_ids(q, a)` → set F1 against gold `eid_*` list (`normalize`: lowercase, strip punctuation, strip `a/an/the`, collapse whitespace). Reported on **0–100 scale** (`F1 × 100`).
   - `company`: `answer_to_companies(q, a)` → set F1 × 100 against gold company list.
   - `pr`: `answer_to_prs(q, a)` (extracting *original* reverted PRs, not revert PRs) → set F1 × 100 against gold GitHub PR URL list.
   - `url`: `answer_to_urls(q, a)` → set F1 × 100 against gold demo URL list.
   - `content`: `answer_likert_score(q, ref, a)` → integer **0–100**. (For the 30 S2 `list[str]` references, join items with `\n- ` cleanly while also logging raw `str(ref)` compatibility.)
2. **Primary Composite Answerable Metric (`Unified_Score_0_100`):**
   - **Micro-average across all 630 held-out answerable questions** with all 5 types on the **same 0–100 scale** (fixing the scale-mixing bug in official `evaluate.py:194-215` where `content` is 0–100 and set-F1 types are 0.0–1.0).
   - We ALSO report: (a) **Macro-average across the 5 types** (`person`, `company`, `pr`, `url`, `content`), (b) **`pr+url` combined** (matching `evaluate.py:209-210`), and (c) **Raw `evaluate.py` `gpt4-correctness-avg`** for exact reproducibility.
3. **Unanswerable Metric (`Abstention_Rate`):**
   - Exact `evaluate_unanswerable`: fraction of the 567 held-out unanswerable questions where `answer is None` or `unanswerability_eval(q, answer) == False` (model does not hallucinate a partial/full answer), reported as **0–100%**.
   - Paired with **False-Abstention Rate (`FAR`)** on the 630 held-out answerable questions (`unanswerability_eval == False` on an answerable query) to rule out trivial refusal gaming.
4. **Diagnostic & Efficiency Metrics:**
   - **Citation Recall** (fraction of gold citation IDs retrieved in context), **Exact-Set Match (EM)** for set-valued types, **Median & p95 End-to-End Latency (s)**, and **Total LLM Tokens / Query**.

---

## 5. Pre-Registered Hypotheses (H1–H4)

Statistical inference on the **24 held-out products** (`n = 630` answerable, `n = 567` unanswerable) uses **paired product-cluster bootstrap** (10,000 resamples over the 24 products, two-sided 95% CI) and **two-sided Wilcoxon signed-rank test** across the 24 per-product deltas (`α = 0.05`, Holm-Bonferroni corrected across H1–H4).

### H1 — Overall Deep-Search Superiority (Primary Endpoint)
- **Claim:** On the 24 held-out products (`n = 630` answerable queries), **Arm B (`hydrabrain`)** outperforms **Arm A (`hybrid-react-rag`)** on `Unified_Score_0_100` by **≥ +15.0 points**, with 95% product-cluster bootstrap CI strictly `> 0` and Wilcoxon `p < 0.01`.
- **Secondary Guardrail:** Arm B achieves positive gains (`Δ > 0`) on all 4 structured types (`person`, `company`, `pr`, `url`) and is non-inferior on `content` (`Δ ≥ -2.0` pts).
- **Falsification:** H1 is falsified if `Δ(B - A) < +15.0` pts or if the 95% CI crosses 0.

### H2 — Entity Disambiguation & Cross-Table Multi-Hop Join Advantage
- **Claim:** Because 100% of `person` queries involve globally colliding employee full names (62.3% same-product) and 100% of `company` queries require joining Slack `CUST-\d{4}` IDs to `customers_data.json` + aggregating bug/issue counts, **Arm B (`hydrabrain`)** outperforms **Arm A (`hybrid-react-rag`)** by **≥ +20.0 F1 points** on held-out `person` (`n = 201`) AND **≥ +20.0 F1 points** on held-out `company` (`n = 99`).
- **Mechanism Check (Ablation):** Arm B outperforms **Arm C2 (`ablation-no-eid-canon`)** by **≥ +10.0 F1 points** on held-out `person` (`n = 201`), proving canonical `eid_*` grounding drives the gain.
- **Falsification:** H2 is falsified if either `Δ_person(B - A) < +20.0`, `Δ_company(B - A) < +20.0`, or `Δ_person(B - C2) < +10.0`.

### H3 — Temporal State-Machine Reasoning (Reverted PRs, Reopened Bugs, Previous Release)
- **Claim:** On the held-out temporal subset — `reverted_prs` (`n = 23`), `reopened_bugs_or_prs` (`n = 27`), and `previous_release` (`n = 96`), totaling `n = 146` queries — **Arm B (`hydrabrain`)** outperforms **Arm A (`hybrid-react-rag`)** AND **Arm C1 (`ablation-no-graph`)** by **≥ +15.0 unified points** (95% CI strictly `> 0`).
- **Mechanism:** Explicit SelfGraph edges for `REVERTS` (`^Revert PR#\s*(\d+):` → original PR), `REOPENS` / `DISMISSED_NO_FIX` bug lifecycles in `bug-*` channels, and dated document version chains (`2025` vs `2026`, `base` → `final_*` → `latest_*`).
- **Falsification:** H3 is falsified if `Δ_temporal(B - A) < +15.0` or `Δ_temporal(B - C1) < +15.0`.

### H4 — Evidence-Grounded Abstention on Unanswerable Queries
- **Claim:** On the 24 held-out products (`n = 567` unanswerable queries), **Arm B (`hydrabrain`)** achieves **Abstention_Rate ≥ 85.0%**, beats **Arm A (`hybrid-react-rag`)** by **≥ +15.0 percentage points**, and beats **Arm C3 (`ablation-no-abstention-gate`)** by **≥ +10.0 percentage points** — while maintaining **False-Abstention Rate (FAR) ≤ 8.0%** on the 630 held-out answerable queries.
- **Falsification:** H4 is falsified if `Abstention_Rate(B) < 85.0%`, `Δ(B - A) < +15.0` pp, `Δ(B - C3) < +10.0` pp, or `FAR(B) > 8.0%`.

---

## 6. Anti-Leakage & Reproducibility Governance

1. **No Held-Out Peeking:** Zero error analysis, prompt edits, regex additions, or graph-schema changes after any run touches the 24 held-out products. Any post-freeze change must be logged as an exploratory post-hoc addendum, never overwriting pre-registered results.
2. **RAG Compliance Audit:** Automated pre-flight assertion verifies that `product["team"]` and `product["customers"]` are stripped from product JSONs before ingestion by Arms A0, A, B, C1, C2, and C3.
3. **Deterministic Judge Logs:** Every query's raw context, generated answer, judge prompt/response, and parsed score are persisted as JSONL for full independent verification.

---

## 7. Cryptographic Pre-Registration Seal

- **Canonical Body SHA-256 (Sections 1–6 above, UTF-8):** `e475a14f0818689f557673bfaea6c0f708f922a59588250f5036e08c090a6249`
- **Split Hash (`hydrabrain-herb-split-v1`):** `002b983cf768ea4e965bca244f8b27af294f6f8b5a74ec97030c284d594cf8dd`
- **Audit JSON SHA-256 (`/tmp/herb_audit.json`):** `57a36784c3974c8d901ab93f9ebb4229a241620a7b5384c2dc199867517a5aa7`
