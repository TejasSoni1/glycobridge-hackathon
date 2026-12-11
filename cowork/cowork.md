---
title: Canada-India AI Hackathon — Cowork Hub
tags:
  - hackathon
  - cohere
  - clinical-ai
  - cowork
updated: 2026-12-10
status: track1-diabetes-active
---

# Canada-India AI Hackathon — Cowork Hub

> [!info] Living Project Handbook (Obsidian + VS Code)
> This document is maintained after every feature, script, model, or architectural update we add to `/Users/tejas/dev/Hackathon/c-i-ai`. Open this folder in **Obsidian** for rich viewing (Mermaid diagrams, LaTeX, callouts, embedded PDFs) and open the repo root in **VS Code** (`code .`) for editing.

---

## 1. Local Environment Setup & Activation (VS Code + Terminal)

Your local Python environment is pre-built with **`uv`** on **Python 3.12.14** (chosen over system Python 3.15 for full wheel compatibility with `xgboost`, `onnxruntime`, `chromadb`, and `scikit-learn`).

### Quick Activation (Terminal / VS Code Integrated Terminal)

```bash
cd /Users/tejas/dev/Hackathon/c-i-ai
source .venv/bin/activate
```

### Verify Environment & Cohere API Access

```bash
# Run the 4-model Cohere Platform API smoke test (chat, thinking chat, embed, rerank)
.venv/bin/python scripts/verify_cohere.py
```

Expected output (verified):
- `command-a-plus-05-2026` $\rightarrow$ `OK`
- `north-internal-experimental` $\rightarrow$ `OK` (with native `thinking` blocks)
- `embed-v5.0-pro` $\rightarrow$ `OK` (`dim = 2048`)
- `rerank-v5.0-pro` $\rightarrow$ `OK`

### VS Code Auto-Configuration
- [`.vscode/settings.json`](../.vscode/settings.json) automatically selects `.venv/bin/python`, enables terminal auto-activation, and loads `.env`.
- If VS Code ever picks the wrong interpreter: `Cmd+Shift+P` $\rightarrow$ **Python: Select Interpreter** $\rightarrow$ choose `.venv/bin/python` (`Python 3.12.14`).

### Environment Variables (`.env` — Gitignored)
Secrets live in [`.env`](../.env) (never committed; template in [`.env.example`](../.env.example)):

| Variable | Value / Purpose |
| :--- | :--- |
| `CO_API_KEY` | Your Cohere Hackathon Platform API key (temporary event key) |
| `COHERE_CHAT_MODEL` | `command-a-plus-05-2026` (flagship tool use, structured JSON, citations) |
| `COHERE_FAST_CHAT_MODEL` | `north-internal-experimental` (fast thinking model for agent loops) |
| `COHERE_EMBED_MODEL` | `embed-v5.0-pro` (2048-d embeddings for Canadian clinical guidelines) |
| `COHERE_RERANK_MODEL` | `rerank-v5.0-pro` (precision reranking of retrieved chunks) |
| `COHERE_PARSE_MODEL` | `parse-v5.0` (optional PDF page image text/table extraction) |
| `COHERE_TRANSLATE_MODEL` | `north-small-translate-1.0` (optional multilingual patient summaries!) |
| `COHERE_TRANSCRIBE_MODEL` | `cohere-transcribe-03-2026` (optional voice clinical note intake!) |
| `EXPORTED_MODEL_PATH` | `./models/stage1_model.json` (zero-PHI exported Stage 1 artifact) |

### Installed Stack ([`pyproject.toml`](../pyproject.toml))
- **Cohere & Agents:** `cohere` (7.3.2), `pydantic`, `langgraph`, `chromadb`, `exa-py`, `pypdf`, `httpx`, `python-dotenv`
- **ML & Evaluation:** `scikit-learn`, `xgboost`, `onnxruntime`, `joblib`, `numpy`, `pandas`, `matplotlib`
- **App / UI:** `fastapi`, `uvicorn`, `streamlit`

Add any new package cleanly with:
```bash
uv add <package-name>
```

---

## 2. Strict Privacy Guardrails (Health Data Nexus)

> [!danger] ZERO-TOLERANCE PRIVACY RULES
> 1. **NEVER** export, copy, download, or screenshot patient rows, tables, or clinical data out of Health Data Nexus (HDN).
> 2. **NEVER** paste real patient data into Cohere APIs, North Code, Antigravity, ChatGPT, Claude, or any external tool.
> 3. **NEVER** call external LLM APIs from inside the HDN Jupyter notebook environment.
> 4. **ONLY** export your trained lightweight Stage 1 model weights + feature schema (prefer portable JSON / XGBoost JSON / ONNX so zero-PHI verification is human-auditable).
> 5. **ONLY** test and demo Stage 2 on the standardized synthetic admission notes (Mrs. Gupta or Mr. Shah).

---

## 3. Two-Stage Hackathon System Architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1: Health Data Nexus (GCP Jupyter)"]
        A["Protected Clinical Tables (/gcs/)"] --> B["Cohort Filter + SI-Unit Features"]
        B --> C["Calibrated Binary ML Model\n(LogReg / XGBoost / Ensemble)"]
        C --> D["Fri 8:45 AM Held-Out Eval\n(encounter_num, predicted_probability -> PNG)"]
    end

    C -- "Export ONLY weights + schema\n(ZERO patient data)" --> M["models/stage1_model.json"]

    subgraph S2["Stage 2: Local Laptop + Cohere Platform API"]
        N["Synthetic Admission Note\n(Mrs. Gupta / Mr. Shah)"] --> E["Cohere ClientV2\n(command-a-plus-05-2026)"]
        E -->|"Tool Call (Pydantic SI units)"| M
        M -->|"P(event), imputed_fields, top_drivers"| E
        G["Canadian Clinical Guidelines\n(ChromaDB + embed-v5.0-pro)"] -->|"top-8 -> rerank-v5.0-pro -> top-3"| E
        E -->|"Native Grounded Citations"| UI["Clinician & Patient UI\n(+ optional Voice / Translate)"]
    end
```

### Critical Stage 1 Modeling Math & Tips
- **Evaluation focuses on both Discrimination (AUROC / AUPRC) AND Calibration.**
- Do **NOT** use `class_weight="balanced"` if outputting raw probabilities—it distorts the prior odds! Instead, train unweighted or apply post-hoc calibration (Platt scaling / isotonic regression on a validation fold) to minimize Brier score and log-loss:
  $$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2, \qquad \mathcal{L}_{\text{log}} = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \log(\hat{p}_i) + (1 - y_i)\log(1 - \hat{p}_i) \Big]$$
- **Train on real Canadian SI units** (`mmol/L`, `µmol/L`, `mmHg`, `%`) rather than pre-normalized `[0, 1]` tables so Stage 2 extraction passes real clinical lab values cleanly.
- **Avoid data leakage:**
  - Challenge 1 (Diabetes): ONLY use medications administered in the **first 8-hour window**; label is `1` if raw serum glucose $< 4.0\text{ mmol/L}$ within hours $0\text{–}72$.
  - Challenge 2 (Heart Attack): Predict AMI within first 6 hours of presentation using initial ED labs, vitals, demographics, and chronic comorbidities.

---

## 4. Agent Swarm Delegation Architecture (North Code)

To conserve your **Google AI Pro** 5-hour / weekly token quota, **Antigravity acts as the High-Level Maintainer & Coordinator**, while heavy coding, research, testing, and debugging are delegated to **North Code** workers running on your unlimited-budget hackathon models.

- **Workspace Skill:** [`.agents/skills/north-code-swarm/SKILL.md`](../.agents/skills/north-code-swarm/SKILL.md)
- **Swarm Orchestrator CLI:** [`.agents/skills/north-code-swarm/scripts/nc_swarm.py`](../.agents/skills/north-code-swarm/scripts/nc_swarm.py)
- **Workspace Rules:** [`AGENTS.md`](../AGENTS.md)
- **Cohere API Cheatsheet:** [`.agents/skills/north-code-swarm/references/cohere-platform-cheatsheet.md`](../.agents/skills/north-code-swarm/references/cohere-platform-cheatsheet.md)

### Verified Unlimited-Budget North Code Models (`--provider opencode`)

| Alias | Exact North Code Model Slug | Role in Swarm |
| :--- | :--- | :--- |
| `kimi` | `control-plane/modelvault/kimi-k3-b200-pd-1p1d` | Deep reasoning, ML/calibration design, RAG architecture, code review |
| `glm-fast` | `control-plane/modelvault/glm-5-3-fast` *(default)* | Full-stack feature implementation, UI, Cohere ClientV2 integration |
| `deepseek` | `control-plane/modelvault/deepseek-v4-1-flash-1017` | Python/ML scripts, Pydantic schemas, feature pipelines, unit tests |
| `glm-flash` | `control-plane/modelvault/glm-5-3-flash` | Ultra-fast parallel exploration, scaffolding, quick checks |

### Useful Commands You Can Run Anytime

```bash
# Open this hackathon project in the North Code Desktop App to watch live worker threads
north-code app /Users/tejas/dev/Hackathon/c-i-ai

# List recent North Code worker threads
python3 .agents/skills/north-code-swarm/scripts/nc_swarm.py status

# Inspect exact unified diff from a worker thread
python3 .agents/skills/north-code-swarm/scripts/nc_swarm.py diff <threadId>

# Launch a single worker manually
python3 .agents/skills/north-code-swarm/scripts/nc_swarm.py run \
  --model deepseek \
  --title "Write unit tests" \
  --prompt "Add pytest tests for ..."
```

---

## 5. Challenge Tracks & Judging Rubric Summary

See full side-by-side breakdown, clinical cases (Mrs. Gupta vs. Mr. Shah), and winning feature ideas in [[challenge-comparison]].

| Criterion (1–5 each, Total /20) | What Scores a **5 / 5** |
| :--- | :--- |
| **1. Clinical Impact** | Clear value to a pressing problem (improves outcomes, prevents complications, saves clinician time) |
| **2. Prediction Task** | Substantially exceeds benchmark; sound technical approach (zero leakage, strong discrimination + calibration) |
| **3. Use of Cohere** | Cohesive multi-feature design; useful agentic processes (tool use + Embed/Rerank RAG + native citations + structured outputs + optional Translate/Transcribe) |
| **4. Creativity, Originality & Ambition** | Distinctive, ambitious approach; non-obvious feature combinations; clear clinical UX |

### Quick Links to Reference PDFs
- [Student Technical Handbook](../docs/%5BPUBLIC%5D%20Canada-India-AI-Hackathon-Student-Handbook.pdf)
- [Challenge 1: Diabetes Treatment in Hospital](../docs/Diabetes%20Challenge.pdf)
- [Challenge 2: Predicting Heart Attacks (AMI)](../docs/heart-attack-challenge.pdf)
- [Revised Judging Rubric](../docs/canada-india_hackathon_revised_judging_rubric.pdf)
- [HDN Access Instructions](../docs/hdn-access-instructions.pdf)
- [Cohere Onboarding Handbook](../docs/cohere-handbook.pdf)

---

## 6. Project Structure & Implementation Log

```text
c-i-ai/
├── AGENTS.md                           # Auto-loaded rules (swarm delegation, zero-PHI, cowork updates)
├── pyproject.toml                      # Python 3.12 dependencies (managed by uv)
├── .env / .env.example                 # Local Cohere API secrets (.env is gitignored)
├── .vscode/settings.json               # Auto-selects .venv interpreter & .env in VS Code
├── .agents/skills/north-code-swarm/    # Unlimited-budget North Code swarm delegation skill
│   ├── SKILL.md
│   ├── scripts/nc_swarm.py
│   └── references/cohere-platform-cheatsheet.md
├── cowork/
│   ├── cowork.md                       # ← You are here (Obsidian hub)
│   ├── TEAM_HANDOFF.md                 # ★ Zero-PHI Team & Coding-Agent Handoff Pack (share directly with teammates!)
│   ├── challenge-comparison.md         # Deep dive on Challenge 1 vs Challenge 2
│   └── research/
│       ├── 00_executive_opportunities.md # ★ START HERE: ranked low-hanging-fruit playbook (Track 1 + Track 2 + AI upgrades)
│       ├── 01_pubmed_diabetes.md       # PubMed 2023-26 scan: inpatient hypoglycemia ML, SHR, renal + sick-day features
│       ├── 02_pubmed_ami.md            # PubMed 2023-26 scan: early AMI biomarkers, ratios, ML patterns
│       ├── 03_arxiv_clinical_ai.md     # arXiv 2025-26 survey: 6 hackathon-ready AI/ML techniques
│       └── 04_medrxiv_recent.md        # medRxiv 21-day scan (2026-11-19→12-10): 114 verified preprints
├── docs/                               # Official hackathon PDFs
├── models/                             # Exported zero-PHI Stage 1 artifacts go here
└── scripts/
    ├── verify_cohere.py                # 4-model Cohere Platform API smoke test
    ├── hdn_schema_inspector.py         # Zero-PHI schema/quantile inspector for HDN ~/gcs/
    ├── hdn_diabetes_analysis.py        # Turnkey HDN EDA, outlier filter, PCA, 4-method ranking & M0–M3 ablation
    ├── hdn_stage1_arena.py             # ★ Single-file uploadable HDN runner benchmarking S1–S5 + S2b & exporting Stage 2 JSON
    ├── run_stage1_benchmark.py         # Modular Stage 1 Arena CLI entry point
    ├── bundle_stage1_for_hdn.py        # Rebuilds hdn_stage1_arena.py from scripts/stage1/*
    └── stage1/
        ├── features_and_targets.py     # Rich 0–8h temporal coupling, SI scaler recovery & training-only 0–72h aux targets
        ├── models_tabular_survival.py  # S1 (Hurdle Multi-Task), S2 (Pruned GBDT/LR), S2b (Compact SI LR), S3 (3-Bin Survival)
        └── models_neural_and_ensemble.py # S4 (Multi-Task Neural + PCA/Spline + TabPFN), S5 (Calibrated Super-Ensemble + Conformal 90%)
└── tests/
    ├── test_hdn_diabetes_analysis.py   # End-to-end synthetic GIM-schema EDA test
    └── test_stage1_benchmark.py        # End-to-end synthetic S1–S5 Arena + single-file bundle test (2/2 passing)
```

### Change Log
- **2026-12-10 (Stage 1 Multi-Architecture Arena Shipped — S1–S5):** Built & end-to-end tested (`2/2` passing in `tests/test_stage1_benchmark.py`) a 6-model Stage 1 benchmark suite in [`scripts/stage1/`](../scripts/stage1/) bundled into a single uploadable HDN script [`scripts/hdn_stage1_arena.py`](../scripts/hdn_stage1_arena.py). Benchmarks **S1** (Factorized Hurdle + 17× continuous `log(min_glur_72h)` + auxiliary POCT supervision), **S2** (Inside-fold Top-K pruned GBDT/LogReg + insulin–glucose coupling + NPO/CIWA orders), **S2b** (Compact ~19-feature portable SI-unit LogReg), **S3** (Lightweight 3-bin Discrete-Time Survival Hazard `0–8h / 8–24h / 24–72h`), **S4** (Multi-task Neural + `PC6/PC8` Spline-LogReg + optional TabPFN), and **S5** (Nested-CV Calibrated Super-Ensemble + Platt/Isotonic + Split Conformal 90% interval `qhat`), exporting `best_stage1_model.json`, `si_scalers.json`, and `conformal_calibration.json` to `~/outputs/stage1_arena/`.
- **2026-12-10 (Team Handoff Pack Created):** Wrote zero-PHI, coding-agent-ready [`cowork/TEAM_HANDOFF.md`](TEAM_HANDOFF.md) consolidating all HDN paths, cohort/imbalance stats (`4,528` stays / `112` positives / `35.3%` repeat patients), the 5 data breakthroughs (`lab_glpoc`, drift traps, `[0,1]` baseline recovery, `diet_npo`/`opcociwacare`), M0–M3 ablations, Top-40 consensus features, `PC6`/`PC8` latent axes, DeepHit evaluation, S1–S5 roadmap, and exact Stage 1 → Stage 2 JSON contract for all 3 teammates.
- **2026-12-10 (Stage 1 HDN Analysis Suite Shipped):** Built & verified [`scripts/hdn_diabetes_analysis.py`](../scripts/hdn_diabetes_analysis.py) (+ [`tests/test_hdn_diabetes_analysis.py`](../tests/test_hdn_diabetes_analysis.py), passing end-to-end) via `deepseek` North Code worker. Discovered 4 major GIM schema breakthroughs from zero-PHI audit: ① **`lab_glpoc`** (point-of-care glucose in real `mmol/L`) is present in 55.5% train & 58.1% valid but missing from `cohort.py`/`baseline.csv`; ② `baseline.csv` is `[0,1]` pre-imputed (`miss=0%`), whereas `raw-data` has real Canadian SI units + true missingness; ③ caught severe train→valid drift traps (`diabetic_spocglucresult` 797→0, `lab_hba1` 305→2, `lab_igab` 165→134) + 161/232 sparse med columns (`<20` stays); ④ raw `0–8h` `medication_admin.csv` & `clinical_orders.csv` unlock insulin timing + NPO/fasting signals. Upload `scripts/hdn_diabetes_analysis.py` into HDN `~/` and run `python ~/hdn_diabetes_analysis.py` to output cleaned SI matrices, outlier/drift audits, PCA scree/loadings, 4-method feature tiers, and M0→M3 `StratifiedGroupKFold` ablations into `~/outputs/eda/`.
- **2026-12-10 (Track 1 Selected — Dataset Analysis Kickoff):** Team selected **Challenge 1: Diabetes Treatment in Hospital (`GIM`)** and split into 3 Stage 1 workstreams (Baseline ~65% AUC, Dataset/PCA/Feature Analysis — Tejas, Time-Series Improvements) + 1 Stage 2 UI lead. Added zero-PHI [`scripts/hdn_schema_inspector.py`](../scripts/hdn_schema_inspector.py) to inspect `~/gcs/raw-data/train/` and `~/gcs/pre-processed/` schemas, SI units (`p01`/`p50`/`p99`), and dictionary names without ever printing patient rows or IDs.
- **2026-12-10 (Executive Synthesis):** Merged all 4 research dossiers into [`cowork/research/00_executive_opportunities.md`](research/00_executive_opportunities.md) (49 unique URLs programmatically cross-verified against raw dossiers, 0 missing). Ranks Top 5 Track 1 plays, Top 5 Track 2 plays, and 5 Universal Stage 1/2 AI upgrades mapped to Rubric Criteria 1–4.
- **2026-12-10 (Research, Track 1):** PubMed 2023–2026 scan for inpatient hypoglycemia prediction → [`cowork/research/01_pubmed_diabetes.md`](research/01_pubmed_diabetes.md). 5 targeted queries via official `pubmed_api.py`, 33 verified abstracts (zero fabrication, every PMID/URL from `fetch_article_abstracts` output). **Top 7 low-hanging fruits** all computable from GIM admission labs/vitals/meds: ① early glycemic-variability block (`gluc_min_8h`, BG CV > 31 %, BG gap > 10 mmol/L — lowest 24 h glucose is the dominant predictor, JDST 2024 + BMC Endocr Disord 2025, n = 16 593), ② **Stress Hyperglycemia Ratio** `gluc_adm/(1.59·HbA1c−2.59)` — Mrs. Gupta SHR ≈ 0.53 (relative hypoglycemia), ③ renal insulin-clearance interactions (`insulin_units/eGFR`, BUN, K+, eGFR bands), ④ albumin/fasting/poor-intake nutrition features, ⑤ SGLT2i sick-day hold + euDKA anion-gap guard + metformin eGFR < 30 gate, ⑥ lab-based 72 h outcome labels (never ICD codes), ⑦ LR ≈ XGBoost + SHAP simple-model-first methodology.
- **2026-12-10 (Onboarding):** Read all 6 hackathon PDFs; registered repo as North Code project (`82ffd99e-ce8f-4714-9c5b-3145c946167c`); verified all 4 North Code `modelvault` models; set up Python 3.12 `.venv` (`uv`, 132 packages); verified Cohere Platform API (`command-a-plus-05-2026`, `north-internal-experimental`, `embed-v5.0-pro`, `rerank-v5.0-pro`); created `north-code-swarm` skill + `AGENTS.md` + `cowork/` Obsidian docs.
- **2026-12-10 (Research):** PubMed 2023–2026 scan for early-AMI breakthroughs → [`cowork/research/02_pubmed_ami.md`](research/02_pubmed_ami.md). 14 targeted queries, 23 verified abstracts. Top findings: **eGFR-stratified hs-cTnT cut-offs** (14/18/48 ng/L for eGFR >60 / 60–30 / <30, Clin Kidney J 2024), **CoDE-ACS** personalised troponin ML (Nat Med 2023, AUC 0.953), and **HRV-defined cardiac autonomic neuropathy** as the mechanism of silent MI in T2D (JAHA 2023, HR 1.91). Adds 8 new Stage 1 engineered features: `troponin_renal_z`, `SHR`, `ASI`, `SIC`, `GPR`, `NPAR`, `SII`, `CAN_flag`. **Action items:** confirm HbA1c, HR/SBP, and raw ECG R-R intervals exist in the GEMINI-Vital schema.
- **2026-12-10 (Research):** arXiv 2025–2026 scan for easy-to-implement AI/ML upgrades → [`cowork/research/03_arxiv_clinical_ai.md`](research/03_arxiv_clinical_ai.md). 7 official `search_arxiv.py` queries, 18 verified papers (zero fabrication, IDs cross-checked against API JSON). **Top 6 techniques:** ① split conformal prediction + abstention (~2 h), ② TabPFN v2 zero-training ensemble (~1 h), ③ LLM-elicited active feature acquisition for missing labs (~2 h), ④ IE-enhanced RAG for Stage-1 tool input determination (~1.5 h), ⑤ counterfactual recourse / what-if titration slider (~2.5 h), ⑥ MedNav-style guideline graph + Marginal-Utility RAG gating (~3 h). Suggested build order + swarm-model assignments in the report.
- **2026-12-10 (Research):** medRxiv bleeding-edge scan (single 21-day window 2026-11-19→2026-12-10 via the official `search_by_dates.py`, 4 category calls, rates respected) → [`cowork/research/04_medrxiv_recent.md`](research/04_medrxiv_recent.md). 1,344 papers in window; 114 unique verified preprints (22 endo, 11 cardio, 5 ED, 76 health-informatics), every DOI/URL machine-checked against the raw JSON (zero fabrication). **Top finds:** ① CGM **foundation models ≠ 3 interpretable features** (autocorrelation = new Stage 1 feature), ② AI-ECG **HEART-EB/GRACE-EB band-swap** chest-pain pathway (10,745-patient counterfactual, ~88.6–90.2% STEMI catch vs 58%/29.1%), ③ ECG-FM OMI benchmark's **NSTEMI blind spot (AUROC 0.670, 292 FP/1,000)** = our Track 2 positioning, ④ **VEX-EHR** continually-pretrained LLM beats GBT/CEHR-BERT, ⑤ tabular-FM healthcare benchmark valuing **calibration + fairness**, ⑥ MGH **hypo-threshold-constrained insulin LP scheduler**, ⑦ SAPA 8-lab risk axis, ⑧ MiROS non-invasive glucose (11.9 mg/dL, beats CGM). 8 concrete low-hanging-fruit actions with hour estimates + pitch-line bank in the report.
