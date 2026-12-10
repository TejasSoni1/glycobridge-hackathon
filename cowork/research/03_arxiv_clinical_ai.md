---
title: "arXiv Deep-Dive: Hackathon-Ready AI/ML Techniques (2024–2026)"
tags:
  - research
  - arxiv
  - clinical-ai
  - calibration
  - cohere
created: 2026-12-10
related: "[[cowork]]", "[[challenge-comparison]]"
---

# 03 · arXiv Clinical AI — Top Hackathon-Ready Techniques

> [!info] Purpose
> Verified arXiv search (run 2026-12-10 via the official wrapper `search_arxiv.py`, 7 queries, raw JSON in `/tmp/nc_res_arxiv/`). Every citation below was pulled **directly from the arXiv API JSON** — no fabricated IDs. All papers are 2025–2026 vintage. Techniques ranked by **(rubric impact ÷ implementation hours)** for a 2-day hackathon.

## Where each technique lands in our architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1 · HDN (GCP Jupyter)"]
        T2["⚡ T2: TabPFN v2 zero-training ensemble"] --> C["Calibrated Model"]
        T1["🛡️ T1: Split conformal sets + abstention"] --> C
    end
    subgraph S2["Stage 2 · Cohere ClientV2 (Laptop)"]
        N["Synthetic Note (Mrs. Gupta / Mr. Shah)"] --> T4["🔍 T4: IE-RAG two-stage input determination"]
        T3["❓ T3: LLM-elicited active feature acquisition"] -->|order_lab / ask_patient tools| T4
        T4 -->|"Pydantic SI-unit features"| C
        T5["🎚️ T5: Counterfactual recourse (what-if slider)"] --> C
        G["Guideline ChromaDB"] --> T6["📖 T6: Guideline graph + Marginal-Utility RAG gating"]
    end
    C -->|"P(event), conformal interval, drivers"| T5
    T6 -->|Native citations| UI["Clinician & Patient UI"]
```

---

## Top 6 Hackathon-Ready Techniques

### 🛡️ T1 — Split Conformal Prediction Sets + Selective Abstention on Stage 1

**Method.** Wrap the calibrated Stage 1 probability in a distribution-free **prediction interval** via split conformal prediction on a held-out calibration fold. If the interval spans the clinical decision threshold, the model **abstains and defers to the clinician** (selective prediction) instead of giving a false-confident number.

**Why 5/5 on Rubric 2.** The rubric rewards "strong discrimination **+ calibration**." Conformal intervals give a *guaranteed* coverage statement ("true risk is in [a, b] with 90% probability") that no Brier score alone can communicate — exactly the reliability story judges remember. `Beyond Accuracy` benchmarks 6 UQ strategies and finds conformal is a complementary, low-cost reliability layer, and simple confidence scores beat heavyweight methods — great news for a lightweight model (2611.23344).

**Why 5/5 on Rubrics 3 & 4.** Stage 2 can *consume* the interval: the Cohere agent narrates "risk is between 12% and 34% — too uncertain to call; recommend recheck in 2h" — turning abstention into an agentic **safety behaviour**, a distinctive UX touch (2612.14857 shows clinicians value explicit input/uncertainty loops).

**Complexity: ~2 h** (calibration fold exists already; pure numpy).

**Python recipe** (inside HDN, stays with the model artifact):

```python
import numpy as np
# --- split conformal on a calibration fold never used for training ---
p_cal = model.predict_proba(X_cal)[:, 1]
scores = np.abs(p_cal - y_cal)                      # nonconformity
alpha = 0.10                                         # 90% coverage
qhat = np.quantile(scores, min(1.0, (1-alpha)*(1+1/len(scores))))
# --- at inference (Mrs. Gupta) ---
lo, hi = max(0.0, p - qhat), min(1.0, p + qhat)
abstain = (lo < THRESH < hi)   # interval spans threshold -> defer to clinician
```

**Grounded citations:** CASCADE conformal two-stage clinical DSS with Venn-Abers uncertainty propagation — [2605.20468](https://arxiv.org/abs/2605.20468v3) (2026-05-19); conformal calibration for clinical risk — [2506.17844](https://arxiv.org/abs/2506.17844v2) (2025-06-21); UQ benchmark incl. conformal + selective prediction — [2611.23344](https://arxiv.org/abs/2611.23344v1) (2026-11-17).

---

### ⚡ T2 — TabPFN v2 as a Zero-Training Ensemble Member (Stage 1)

**Method.** Add **TabPFN v2** (tabular foundation model, in-context prediction, *no training loop*) as a third model beside LogReg + XGBoost; rank-average its probability with the XGBoost probability. Also export an ONNX-style lightweight variant for the laptop (nanoMaternalPFN shows TabPFN-class models at 357K params lose almost no AUROC vs full TabPFN v2, and run in ~0.34 s / 121 MiB under ONNX Runtime — [2612.13471](https://arxiv.org/abs/2612.13471v2)).

**Why 5/5 on Rubric 2.** "Substantially exceeds benchmark" — ensembling a foundation-model prior with a tuned GBDT is the cheapest possible AUROC/Brier boost, and the FL-vs-TabPFN study shows TabPFN is *strong on small/rare-outcome clinical data* (though not a full replacement where features are heterogeneous — hence *ensemble member*, not replacement) — [2612.08752](https://arxiv.org/abs/2612.08752v1).

**Why 5/5 on Rubric 4.** "Non-obvious feature combinations" — a zero-training foundation model + tuned GBDT + conformal wrapper is a 2026-current stack that judges won't expect from a 2-day team.

**Complexity: ~1 h** (`uv add tabpfn`, fit + average; check ≤10k rows / ≤500 features).

**Python recipe:**

```python
from tabpfn import TabPFNClassifier
pfn = TabPFNClassifier().fit(X_train, y_train)      # in-context, seconds
p_pfn = pfn.predict_proba(X_test)[:, 1]
p_ens = 0.5 * p_xgb_cal + 0.5 * p_pfn               # or rank-average
# calibrate p_ens on the validation fold (isotonic), then wrap in T1
```

**Grounded citations:** lightweight TabPFN-family for maternal/perinatal prediction, ONNX-deployable — [2612.13471](https://arxiv.org/abs/2612.13471v2) (2026-12-08); TabPFN vs federated XGBoost on rare clinical outcomes — [2612.08752](https://arxiv.org/abs/2612.08752v1) (2026-12-05).

---

### ❓ T3 — LLM-Elicited Active Feature Acquisition (missing-lab querying)

**Method.** When the admission note is missing labs the Stage 1 model wants, don't just impute silently: the Cohere agent **actively decides what to ask next**. Zero-shot active feature acquisition: elicit only what the LLM can be trusted for (discriminative feature statistics), score each unobserved lab by expected value-of-information, and either fire an `order_lab(name)` tool or an `ask_patient(question)` tool. Keep looping until the T1 conformal interval no longer spans the threshold (T1+T3 compose beautifully).

**Why 5/5 on Rubric 3.** "Useful agentic processes" is literally the rubric wording. An agent that *chooses its next question* by information value — instead of a static form — is a textbook tool-use loop: Cohere decides → tool call → probability updates → decide again. Supporting evidence shows LLMs can guide acquisition zero-shot on real patient cohorts (IBD) — [2606.18933](https://arxiv.org/abs/2606.18933v2); EHR-time-series work confirms explicit `[Not measured]` handling beats naive imputation for sporadic labs — [2509.22121](https://arxiv.org/abs/2509.22121v1).

**Why 5/5 on Rubric 4.** "Active querying" is a memorable demo moment: the agent asks the mock-clinician for a specific lab ("May I have a repeat glucose?") and the risk interval visibly tightens — ambitious, non-obvious UX. Missing-value recovery with LLM+clinical roadmaps is validated in real EHR — [2510.03844](https://arxiv.org/abs/2510.03844v1).

**Complexity: ~2 h** (one extra tool + a structured-output prompt).

**Cohere recipe** (`cohere.ClientV2`, per our cheatsheet conventions):

```python
tools = [{
  "name": "request_missing_lab",
  "description": "Order one lab/vital OR ask the patient. Pick the single most "
                 "decision-changing missing field.",
  "parameters": {"fields": {"lab_name": "str (SI units)",
                            "reason": "str", "mode": "'order' | 'ask_patient'"}},
  "response": {"fields": {"updated_value": "float + unit"}},
}]
# agent loop: run Stage 1 with current features -> if conformal interval spans
# threshold AND imputed_fields non-empty -> ask command-a-plus-05-2026 to pick
# the next field via the tool -> update features -> re-score -> repeat (max 3x)
```

**Grounded citations:** Zero-Shot Active Feature Acquisition via LLM-Elicitation (IBD cohort) — [2606.18933](https://arxiv.org/abs/2606.18933v2) (2026-06-17); VITAL variable-aware LLM for irregular EHR labs — [2509.22121](https://arxiv.org/abs/2509.22121v1) (2025-09-26); LLM-enhanced missing-data recovery in EHR — [2510.03844](https://arxiv.org/abs/2510.03844v1) (2025-10-04).

---

### 🔍 T4 — Information-Extraction-Enhanced RAG for Stage-1 Tool Input Determination

**Method.** Split our note→features extraction into **two disciplined stages**: (1) *scope* — NER/extract all candidate evidence snippets relevant to each Pydantic field; (2) *decide* — for each tool input field, retrieve similar evidence mappings from ChromaDB (embed-v5.0-pro) + rerank (rerank-v5.0-pro), then make the final field value determination grounded in the retrieved snippets. This is exactly the pipeline validated on real hospital data for surgical risk-calculator inputs — [2612.14857](https://arxiv.org/abs/2612.14857v1).

**Why 5/5 on Rubric 3.** This *is* our Embed + Rerank + tool-calling glue, upgraded from a one-shot extraction prompt to a defensible two-stage RAG design — judges see every Cohere primitive used cohesively (structured outputs, RAG, citations, tool use).

**Why 5/5 on Rubric 2.** Zero leakage and *correct* SI-unit feature values flowing into Stage 1 is a direct prediction-quality safeguard: garbage features = garbage probability, so input determination is a Rubric-2 issue too.

**Complexity: ~1.5 h** (we already have extraction; add the scope→decide split + per-field retrieval).

**Cohere recipe:**

```python
# Stage A (scope): command-a-plus-05-2026 extracts candidate evidence spans
#   per field: {"field": "hx_hypertension", "evidence": ["...note span..."]}
# Stage B (decide): per field ->
q_emb = co.embed(texts=[field_desc + evidence], model="embed-v5.0-pro",
                 input_type="search_query")
hits = collection.query(query_embeddings=q_emb.embeddings.float[0], n_results=8)
top3 = co.rerank(model="rerank-v5.0-pro", query=field_desc,
                 documents=[d["text"] for d in hits["documents"][0]], top_n=3)
# structured output: {"field": "hx_hypertension", "value": true,
#                    "confidence": "high", "cited_span": "..."}
```

**Grounded citation:** IE-enhanced RAG for input-query determination of surgical risk calculators — [2612.14857](https://arxiv.org/abs/2612.14857v1) (2026-12-09).

---

### 🎚️ T5 — Counterfactual Actionable Recourse ("what-if" titration advice)

**Method.** After Stage 1 returns a risk, compute a **minimal actionable counterfactual** over the *modifiable* feature subset (insulin dose, diuretic, repeat-vitals — never age/diagnosis): the smallest SI-unit change that moves the patient's predicted risk below threshold. Render it in the UI as a live **what-if slider** — the clinician drags "insulin dose", the exported `stage1_model.json` re-scores locally in milliseconds, and the risk bar + conformal interval update instantly. For medication choice specifically, counterfactual reasoning over symptom/lab drivers is clinically validated — [2508.17207](https://arxiv.org/abs/2508.17207v1).

**Why 5/5 on Rubric 4.** "Counterfactuals" is the single most demo-able XAI concept: *here is the closest safe version of this patient*. It converts a black-box score into an **action plan**, which is precisely "clear clinical UX + ambition." Recourse for tabular models is formally tractable even for in-context/LLM tabular predictors (ASR-ICL) — [2605.31272](https://arxiv.org/abs/2605.31272v2); POROS extends the idea to *peer-grounded incremental steps* for chronic disease (T1D cohorts!) — [2609.30838](https://arxiv.org/abs/2609.30838v2).

**Why 5/5 on Rubrics 2 & 3.** Recourse quality depends on a well-calibrated model (Rubric 2), and the Cohere agent can phrase each counterfactual as a guideline-cited recommendation with native citations (Rubric 3).

**Complexity: ~2.5 h** (DiCE or a hand-rolled search over ≤5 actionable features).

**Python recipe** (zero-PHI safe — runs on the laptop against exported weights):

```python
import numpy as np
ACTIONABLE = ["insulin_units_per_hr", "po_intake_flag", "repeat_glucose_mmol_L"]
base = predict(features); best = None
for feat in ACTIONABLE:
    for delta in deltas[feat]:                      # clinically plausible steps
        f2 = features.copy(); f2[feat] += delta
        p2 = predict(f2)
        if p2 < THRESH and (best is None or cost(feat, delta) < best.cost):
            best = (feat, delta, p2)                # minimal-cost recourse
# UI: slider per actionable feature -> live predict() -> risk bar + T1 interval
# Cohere: narrate best recourse + pull the matching guideline snippet + citations
```

**Grounded citations:** counterfactual reasoning for medication selection (SSRI vs SNRI) — [2508.17207](https://arxiv.org/abs/2508.17207v1) (2025-08-24); ASR-ICL algorithmic recourse for tabular ICL — [2605.31272](https://arxiv.org/abs/2605.31272v2) (2026-05-29); POROS peer-grounded counterfactual path planning for chronic disease — [2609.30838](https://arxiv.org/abs/2609.30838v2) (2026-09-25).

---

### 📖 T6 — Executable Guideline Graph + Marginal-Utility RAG Gating (grounded citations)

**Method.** Two cheap upgrades to our guideline RAG:
1. **Guideline-graph grounding (MedNav-style):** compile the Canadian guideline into a small JSON decision graph (nodes = decision points, edges = rules). The agent can only advance by calling a `navigate_node` tool and quoting note evidence; a **deterministic executor** enforces rules and emits the exact guideline node for native citations. MedNav beats retrieval-augmentation by 3.9–25.0 micro-F1 with zero rule violations on real notes — [2612.11687](https://arxiv.org/abs/2612.11687v2).
2. **Marginal-Utility Gating (MUG):** admit a reranked chunk into the context **only if it changes the answer**, then filter + re-answer; matching the best fixed policy while keeping 1.5–8.4% of final-answer context — [2612.09200](https://arxiv.org/abs/2612.09200v1). KG-enhanced RAG (PharmkGPT, +7.2 pts over HippoRAG2) is the heavier-weight version if time allows — [2612.05509](https://arxiv.org/abs/2612.05509v1).

**Why 5/5 on Rubric 3.** "Cohesive multi-feature design + native citations": graph navigation gives *reviewable reasoning traces* where every cited guideline node is exactly where the answer came from — the strongest possible citations story with Cohere.

**Why 5/5 on Rubric 4.** A deterministic rule executor means the LLM **cannot** hallucinate a guideline step — a genuinely original trust architecture for a hackathon demo.

**Complexity: ~3 h** (graph JSON for our narrow guideline + `navigate_node` tool + MUG gate ≈ 30 lines).

**Cohere recipe:**

```python
# 1) MUG gate around our existing rerank->top3 step
ans_no_ctx  = chat(messages=[q])                       # answer first
ans_with    = chat(messages=[q, top3_reranked_ctx])    # answer with context
keep_ctx = judge_changed(ans_no_ctx, ans_with)         # answer-movement test
final = keep_ctx and ans_with or ans_no_ctx            # + re-answer kept ctx
# 2) navigate_node tool: {"node_id": "...", "evidence_quote": "..."}
#    deterministic executor validates transitions; citations = visited nodes
```

**Grounded citations:** MedNav executable guideline graphs — [2612.11687](https://arxiv.org/abs/2612.11687v2) (2026-12-07); Marginal-Utility Gating — [2612.09200](https://arxiv.org/abs/2612.09200v1) (2026-12-05); PharmkGPT KG-enhanced RAG — [2612.05509](https://arxiv.org/abs/2612.05509v1) (2026-12-03).

---

## Bonus finds (implementation accelerants)

- **PyHealth 2.0** — open-source clinical ML toolkit with built-in uncertainty quantification incl. conformal prediction, 20+ clinical tasks, runs on 16 GB laptops — [2601.16414](https://arxiv.org/abs/2601.16414v2) (2026-01-23). Borrow its eval/calibration utilities rather than rewriting.
- **MedCertAIn** — data-driven priors for uncertainty-aware deterioration prediction with selective-prediction gains (MIMIC-IV) — [2603.08459](https://arxiv.org/abs/2603.08459v2) (2026-03-09).
- **ClinVerse** — multi-agent diagnostic environment (150k EHR-derived cases) that *scores active information acquisition and exam ordering* — a ready-made rubric for demoing T3's question-asking quality — [2610.34878](https://arxiv.org/abs/2610.34878v1) (2026-10-26).

## Suggested 2-day build order (swarm-delegable)

| Order | Technique | Hours | Swarm model | Rubric lift |
| :-- | :-- | :-- | :-- | :-- |
| 1 | T2 TabPFN ensemble + recalibrate | 1 | `deepseek` | 2 |
| 2 | T1 conformal sets + abstention | 2 | `deepseek` | 2 |
| 3 | T4 IE-RAG input determination | 1.5 | `glm-fast` | 2, 3 |
| 4 | T6 MUG gate (30 lines) | 0.5 | `glm-fast` | 3 |
| 5 | T3 active lab querying | 2 | `glm-fast` | 3, 4 |
| 6 | T5 counterfactual slider | 2.5 | `glm-fast` | 4 |
| 7 | T6 guideline graph (stretch) | 2.5 | `kimi` | 3, 4 |

> [!warning] Zero-PHI reminder
> T1/T2 run inside HDN on real data; only weights + schema export. T3–T6 run locally against `models/stage1_model.json` and **only** the synthetic Mrs. Gupta / Mr. Shah notes.

---

## Full Verified Reference List

> [!success] Provenance
> All entries below were returned by the official `search_arxiv.py` wrapper (arXiv Atom API) on 2026-12-10; raw JSON in `/tmp/nc_res_arxiv/q*.json`. IDs, titles and dates are verbatim from the API response. No ID was hand-written.

| # | arXiv ID | Title | Date | URL |
| :-- | :-- | :-- | :-- | :-- |
| 1 | 2612.14857v1 | Information-Extraction Enhanced Retrieval-Augmented Generation for Input-Query Determination of Surgical Risk Calculation Tools | 2026-12-09 | https://arxiv.org/abs/2612.14857v1 |
| 2 | 2612.13471v2 | nanoMaternalPFN: A Family of Efficient Lightweight Tabular Foundation Models for Maternal and Perinatal Health Prediction | 2026-12-08 | https://arxiv.org/abs/2612.13471v2 |
| 3 | 2612.11687v2 | MedNav: Grounding LLM Agents in Executable Guideline Graphs for Surgical Procedure Coding | 2026-12-07 | https://arxiv.org/abs/2612.11687v2 |
| 4 | 2612.09200v1 | Marginal-Utility Gating: Context Engineering by Answer-Movement, Not Intrinsic Relevance | 2026-12-05 | https://arxiv.org/abs/2612.09200v1 |
| 5 | 2612.08752v1 | Federated Learning vs TabPFN: Does Data Federation Still Add Value for Rare Clinical Outcomes? | 2026-12-05 | https://arxiv.org/abs/2612.08752v1 |
| 6 | 2612.05509v1 | PharmkGPT A KG Enhanced RAG Framework for Reliable Biomedical Question Answering in Alzheimer's and Delirium | 2026-12-03 | https://arxiv.org/abs/2612.05509v1 |
| 7 | 2611.23344v1 | Beyond Accuracy: Benchmarking Uncertainty Quantification in Retinal Disease Screening | 2026-11-17 | https://arxiv.org/abs/2611.23344v1 |
| 8 | 2610.34878v1 | ClinVerse: A Realistic Multi-Agent Diagnostic Environment for Training and Evaluating Medical Agents | 2026-10-26 | https://arxiv.org/abs/2610.34878v1 |
| 9 | 2609.30838v2 | Peer-Grounded Counterfactual Path Planning for Chronic Health Management | 2026-09-25 | https://arxiv.org/abs/2609.30838v2 |
| 10 | 2606.18933v2 | Zero-Shot Active Feature Acquisition via LLM-Elicitation | 2026-06-17 | https://arxiv.org/abs/2606.18933v2 |
| 11 | 2605.31272v2 | Algorithmic Recourse of In-Context Learning for Tabular Data | 2026-05-29 | https://arxiv.org/abs/2605.31272v2 |
| 12 | 2605.20468v3 | CASCADE Conformal Prediction: Uncertainty-Adaptive Prediction Intervals for Two-Stage Clinical Decision Support | 2026-05-19 | https://arxiv.org/abs/2605.20468v3 |
| 13 | 2603.08459v2 | Data-Driven Priors for Uncertainty-Aware Risk Prediction of Clinical Deterioration using Multimodal Data | 2026-03-09 | https://arxiv.org/abs/2603.08459v2 |
| 14 | 2601.16414v2 | PyHealth 2.0: A Comprehensive Open-Source Toolkit for Accessible and Reproducible Clinical Deep Learning | 2026-01-23 | https://arxiv.org/abs/2601.16414v2 |
| 15 | 2510.03844v1 | On Using Large Language Models to Enhance Clinically-Driven Missing Data Recovery Algorithms in Electronic Health Records | 2025-10-04 | https://arxiv.org/abs/2510.03844v1 |
| 16 | 2509.22121v1 | Mind the Missing: Variable-Aware Representation Learning for Irregular EHR Time Series using Large Language Models | 2025-09-26 | https://arxiv.org/abs/2509.22121v1 |
| 17 | 2508.17207v1 | Explainable Counterfactual Reasoning in Depression Medication Selection at Multi-Levels (Personalized and Population) | 2025-08-24 | https://arxiv.org/abs/2508.17207v1 |
| 18 | 2506.17844v2 | THCM-CAL: Temporal-Hierarchical Causal Modelling with Conformal Calibration for Clinical Risk Prediction | 2025-06-21 | https://arxiv.org/abs/2506.17844v2 |
