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
├── app/backend/                        # ★ GlycoBridge Stage 2 backend (FastAPI + 7-model Cohere)
│   ├── main.py                         # FastAPI app: 11 clinical endpoints (+ frontend hooks rerank-drivers/voice-command)
│   ├── schemas.py                      # 27 Pydantic v2 models, SI-unit descriptions — frozen API contract
│   ├── synthetic_cases.py              # 3 zero-PHI cases: mrs-gupta (verbatim), mr-patel (mg/dL→SI), mrs-chen
│   ├── stage1_engine.py                # Calibrated logistic + 3-bin hazard + conformal 90% CI + counterfactual + exported-JSON loader
│   ├── cohere_service.py               # 7-model orchestrator: chat+citations, thinking chat, embed, rerank, parse, transcribe, translate
│   ├── guidelines_rag.py               # 14 passages (Diabetes Canada ×4 chapters + RSSDI India) + ChromaDB + rerank telemetry
│   ├── generate_demo_assets.py         # PIL lab-slip PNG + macOS say rounding WAV
│   ├── assets/                         # sample_indian_lab_slip.png (1200×822) + sample_bedside_rounding.wav (39 s)
│   └── cache/                          # sha256-keyed disk cache (quota-safe repeat demos, force_refresh bypass)
├── models/                             # Exported zero-PHI Stage 1 artifacts go here
└── scripts/
    ├── verify_cohere.py                # 4-model Cohere Platform API smoke test
    ├── hdn_schema_inspector.py         # Zero-PHI schema/quantile inspector for HDN ~/gcs/
    ├── hdn_diabetes_analysis.py        # Turnkey HDN EDA, outlier filter, PCA, 4-method ranking & M0–M3 ablation
    ├── hdn_stage1_arena.py             # Single-file HDN runner (v1: S1–S5 + S2b)
    ├── hdn_stage1_arena_v2.py          # Single-file HDN runner (v2)
    ├── hdn_stage1_champion.py          # ★ FINAL Single-file HDN Champion v3 (quantile-SI 100% cov, 9-head Super-Hurdle w/ sepsis/outcome aux, Friday --score-test CSV & live GlycoBridge stage1_model.json export)
    ├── bundle_stage1_champion.py       # Rebuilds hdn_stage1_champion.py from scripts/stage1_v3/champion.py
    ├── run_stage1_benchmark.py         # Modular Stage 1 Arena v1 CLI
    ├── run_stage1_v2.py                # Modular Stage 1 Arena v2 CLI
    ├── bundle_stage1_for_hdn.py        # Rebuilds hdn_stage1_arena.py
    ├── bundle_stage1_v2.py             # Rebuilds hdn_stage1_arena_v2.py
    ├── stage1/                         # Arena v1 modules
    ├── stage1_v2/                      # Arena v2 modules
    └── stage1_v3/
        └── champion.py                 # Stage 1 Champion v3 core (C1–C3 + C_champion, combined train+valid 5-fold Grouped CV, --score-test & GlycoBridge JSON export)
└── tests/
    ├── test_hdn_diabetes_analysis.py   # End-to-end synthetic GIM-schema EDA test
    ├── test_stage1_benchmark.py        # End-to-end synthetic S1–S5 Arena v1 test (2/2 passing)
    ├── test_stage1_v2.py               # End-to-end synthetic V1–V5 Arena v2 test (2/2 passing)
    └── test_stage1_champion.py         # End-to-end Champion v3 + live GlycoBridge stage1_model.json + --score-test bundle test (2/2 passing)
```

### 7. GlycoBridge Stage 2 Backend — Runbook

**Start the API** (from repo root, `.venv` active):
```bash
uvicorn app.backend.main:app --reload --port 8000   # docs at http://localhost:8000/docs
```

| Endpoint | Purpose |
| :--- | :--- |
| `GET /api/health` | Status: Stage 1 model source, 3 cases, asset + 7-model Cohere health |
| `GET /api/cases` | The 3 zero-PHI synthetic cases with summaries |
| `POST /api/analyze-note` | case_id / features / free-text note → Stage 1 + RAG + grounded physician narrative + patient card |
| `POST /api/counterfactual` | What-if: hold metformin/SGLT2i/SU, retitrate glargine, q4h POC monitoring → monotone risk reduction |
| `POST /api/reasoning-audit` | 4-question audit trail: prediction, drivers, retrieved passages, peak-window rationale |
| `POST /api/parse-document` / `POST /api/parse-sample-slip` | `parse-v5.0` on PNG lab slips + India→Canada unit bridge (77 mg/dL → 4.28 mmol/L etc.) |
| `POST /api/transcribe-audio` / `POST /api/transcribe-sample` | `cohere-transcribe-03-2026` bedside rounding voice input |
| `POST /api/translate-discharge` | Plain-language discharge card → Hindi / Punjabi / Gujarati / French |
| `POST /api/ask-clinical` | Guideline-grounded Q&A with native citations + rerank telemetry |

**Verify everything:**
```bash
.venv/bin/python app/backend/generate_demo_assets.py   # regenerate PNG + WAV assets
.venv/bin/pytest tests/test_glycobridge_backend.py     # 42 tests (9 live Cohere; skips cleanly without CO_API_KEY)
```

**Calibration anchors (fallback model, HDN GIM-aligned):** Mrs. Gupta **42.0%** [29.3–55.7] peak 8–24 h, SHR 0.53 (relative hypoglycemia); Mr. Patel **51.0%** [35.5–66.4]; Mrs. Chen **3.4%** [1.9–6.1]. Counterfactual (hold metformin + empagliflozin, glargine 8 U, q4h POC): 42% → 19%. Place a linear/ensemble JSON at `models/stage1_model.json` (see `EXPORTED_MODEL_PATH`) to swap in real HDN-trained weights.

### Change Log
- **2026-12-10 (Stage 1 Champion v3 + Friday 8:45 AM `--score-test` + Live GlycoBridge Export Shipped):** Built & verified (`2/2` passing in [`tests/test_stage1_champion.py`](../tests/test_stage1_champion.py), 50s) [`scripts/stage1_v3/champion.py`](../scripts/stage1_v3/champion.py) bundled into single 58 KB uploadable [`scripts/hdn_stage1_champion.py`](../scripts/hdn_stage1_champion.py). Fixes v2's SI-recovery bug via **empirical quantile/CDF mapping** (restoring 100% SI coverage for `egfr_ckd_epi`, `renal_insulin_load`, `sepsis_sirs_score`, and `gluc_drop_vs_base`); deduplicates collinear meds (`~130–180` clean features + window-0 `clinical_orders_on_off_timeseries_8hr` + `marital_single`/`language_unknown`/`FROM_LOCATION_SERVICE`); upgrades `C1_super_hurdle_v3` with **9 training-only auxiliary heads** (adding `sepsis_72` & `outcome_all_72` strictly inside training folds — zero leakage); evaluates both Train→Valid AND Combined `train + valid` 5-Fold Grouped CV (`5,192` stays / `130` positives); exports **native GlycoBridge `stage1_model.json`** verified directly through `app.backend.stage1_engine.load_exported_model()` on Mrs. Gupta with zero warnings; and includes strictly opt-in `--score-test` mode for Friday 8:45 AM to output exact `encounter_num,predicted_probability` CSV (`~/outputs/stage1_champion/test_predictions.csv`).
- **2026-12-10 (GlycoBridge Stage 2 Backend Shipped — 42/42 tests green):** Built the complete backend via a 6-worker North Code swarm (deepseek×2, kimi, glm-fast×2, glm-flash) with strict per-worker file ownership: [app/backend](../app/backend/) = 27-model Pydantic v2 schema layer, 3 zero-PHI synthetic cases (verbatim Mrs. Gupta from the Diabetes Challenge PDF, Mr. Patel mg/dL→SI transfer bridge, Mrs. Chen control), calibrated Stage 1 fallback engine (logistic + 3-bin discrete-time hazard 0-8/8-24/24-72 h + split-conformal 90% CI + `glucose_min_8h < 4.0 → p ≥ 0.99` floor + monotone counterfactual simulation + exported linear/ensemble JSON loader), 7-model Cohere orchestrator (ClientV2 only, 429 backoff 2^attempt ×3, text/thinking content filtering, native citations without `citation_options`, sha256 disk cache ~4,000× repeat speedup), 14-passage Diabetes Canada + RSSDI RAG (persistent ChromaDB `./.chroma_db`, embed-v5.0-pro 2048-d, rerank-v5.0-pro with full before/after telemetry, offline lexical fallback), and demo assets (PIL "Sunrise Diagnostics Mumbai" mg/dL lab slip + macOS `say` 39 s bedside rounding WAV). FastAPI wires 11 clinical endpoints + 2 frontend hooks. Verified: [tests/test_glycobridge_backend.py](../tests/test_glycobridge_backend.py) 42/42 (9 live Cohere, clean skips without `CO_API_KEY`). Fixed 2 review nits myself (eAG 3-dp precision, imputed lab-order flag matching). See runbook §7.
- **2026-12-11 (Live Browser-QA Visual Polish Round 2 — Frontend Only):** Fixed the 5 exact visual defects caught by live browser QA, all inside [`app/frontend/src/`](../app/frontend/src/); `npm run build` passes with **zero TS/Vite errors** (46 modules, 706 ms). ① **Crisp counterfactual delta** — [`lib/counterfactual.ts`](../app/frontend/src/lib/counterfactual.ts) rounds `delta_pts` cleanly with `Math.round` (crisp integer at the source) and [`VerdictCard.tsx`](../app/frontend/src/components/VerdictCard.tsx) renders `Math.round(delta_pts)` — `(-17.39999999999999 pts)` can never appear, always `(-17 pts)`. ② **Cited Plan markdown** — [`ClinicalPlanCard.tsx`](../app/frontend/src/components/ClinicalPlanCard.tsx) now parses live Command A synthesis into clean blocks (`**Bold:**` → `<strong>`/headings, `- / 1.` → styled bullet lists, paragraphs — never a raw-`**` wall) and **always** shows clickable `[1]–[4]` pills: injected at sentence ends when the backend text lacks markers, plus an always-on "Guideline sources" pill row below; tapping opens the verbatim Diabetes Canada / RSSDI passage + rerank score. ③ **Hazard chart** — [`HazardTrajectoryChart.tsx`](../app/frontend/src/components/HazardTrajectoryChart.tsx) y-axis is now data-driven (`maxVal > 0.62 ? 1.0 : max(0.55, ceil((maxVal+0.08)*10)/10)`, clean 25%/10% ticks), splines replaced Catmull-Rom with **Fritsch–Carlson monotone cubic Hermite** (validated: counterfactual never overshoots the baseline), "Peak danger zone 8–24h" sits in its own tinted header strip clear of all data lines, and the hover tooltip is clamped inside the viewport (flips left at the right edge, flush at the left, flips below near the top — never overlaps the card heading). ④ **Case selector + voice presets** — new `normalizeCaseId`/`findCase` helpers in [`lib/api.ts`](../app/frontend/src/lib/api.ts) strip `mrs-`/`mr-` honorifics when matching, so the header dropdown always shows `Mrs. Gupta · 72F · ADHF/AKI` (live `mrs-gupta` ↔ local `gupta`); [`VoiceCommandBar.tsx`](../app/frontend/src/components/VoiceCommandBar.tsx) presets now carry `preset_id` + `case_id` to `POST /api/voice-command` — ids match the backend `VoiceCommandBody` literal **exactly** (`titrate_gupta`, `rerank_renal`, `hindi_discharge`, `ask_linagliptin`), and [`lib/api.ts`](../app/frontend/src/lib/api.ts) translates the live backend's `{type, payload}` action plan (`set_interventions` → lever toggles + glargine, `set_driver_lens` → lens switch, `switch_view` → discharge card, `ask_clinical` → Q&A) plus reads `models_used`, so connected presets apply real Cohere-routed actions and show **live model badges** instead of silently degrading to local demo (wrong ids 422'd before). ⑤ **VoiceToast** moved top-right → **bottom-right** (`fixed bottom-5 right-5 z-50`) so it never covers the 72h Hazard Chart.
- **2026-12-10 (Stage 1 Arena v2 Shipped — Syndromes, Full AHFS & 7-Aux Super-Hurdle):** Built & end-to-end tested (`2/2` passing in [`tests/test_stage1_v2.py`](../tests/test_stage1_v2.py)) **Arena v2**, bundled into a single uploadable HDN script [`scripts/hdn_stage1_arena_v2.py`](../scripts/hdn_stage1_arena_v2.py) (73 KB). Adds: ① safe admission-time `encounters` (`FROM_LOCATION_SERVICE`, `FROM_UNIT`, `pre_gim_icu`; zero discharge/ICD10 leakage); ② **full 232-medication AHFS pharmacology rollups** (IV Dextrose `40:20`, Fluoroquinolones `08:12.18`, Broad-Spectrum Abx `08:12*`, Thiamine `88:08`, Beta-Blockers `24:24`, ACEi/ARBs, Steroids, Loop Diuretics, Opioids/Sedatives, K-Binders `40:10`); ③ **compounding hospital-medicine syndromes** (`sepsis_sirs_score`, `qsofa_score`, `sepsis_composite`, `hyperk_insulin_ckd_trap`, `glycogen_depletion_score`, `starvation_npo_score` including `consult_dietitian`/`consult_speech`/`diet_npo`/`opcociwacare`, `acuity_bleed_score`, `gluc_drop_vs_base`); ④ **7-target soft-threshold & dual-nadir auxiliary supervision** (`V1`) + soft-label distilled GBDT (`V3`) + XGB/LGBM/CatBoost syndrome ensemble (`V2`) + **fixed Platt-calibrated super-ensemble** (`V5`, removing Isotonic ties and `S2b` drag).
- **2026-12-10 (Live-Cohere Dynamic Clinical Controls — Driver Lenses + Voice Intent Router):** Shipped two high-impact live-Cohere endpoints in [`app/backend/main.py`](../app/backend/main.py): ① **`POST /api/rerank-drivers`** — re-ranks Stage-1 SHAP drivers through **`rerank-v5.0-pro`** under 5 clinical lenses (`shap` / `modifiable` / `renal` / `overnight` / `custom` free-text query); drivers resolve from the alias-resolved case's Stage-1 prediction when omitted; disk cache keyed by `case_id + lens + query + driver features`; deterministic lexical-overlap fallback offline. Response carries `rerank_score` (0-1, 3dp), `rerank_rank`, `shap_rank`, `rank_delta` and a per-driver `clinical_rationale`. Live check: renal lens promotes creatinine (SHAP #8 → lens #2), modifiable lens promotes glargine (SHAP #4 → #1), overnight promotes poor PO intake — exactly the bedside-relevant reorderings the demo wants. ② **`POST /api/voice-command`** — accepts multipart audio (`cohere-transcribe-03-2026`) OR JSON (`transcript` / 5 `preset_id` utterances: `titrate_gupta`, `rerank_renal`, `hindi_discharge`, `open_thinking`, `ask_linagliptin`), then routes the transcript through **`command-a-plus-05-2026`** structured outputs (`response_format` JSON schema of the frozen `VoiceIntentPlan`) into the exact 6-action UI union (`set_interventions`, `set_driver_lens`, `switch_view`, `open_drawer`, `ask_clinical`, `switch_case`); preset disk caching + clean regex fallback offline. **Cohere json_schema quirks solved** in `compact_json_schema()` ([`cohere_service.py`](../app/backend/cohere_service.py)): inline `$defs`/`$ref`, drop `discriminator`/`minItems`/`minimum`, `oneOf`→`anyOf`, auto-fill `required`. **Verified live:** real transcription→routing of the rounding clip emits `switch_case(gupta)` + `ask_clinical` regimen question; all lenses + presets warmed to `mode=cached` on replay. **Tests:** [`tests/test_glycobridge_backend.py`](../tests/test_glycobridge_backend.py) now **94/94 passing** (28 new: rank-permutation invariants, all-preset matrices live+offline, multipart mock, cache-keyed miss test, schema-compaction guards, offline fallback determinism). New frozen contracts in [`schemas.py`](../app/backend/schemas.py): `RerankDriversRequest/Response`, `RerankedDriver`, `VoiceIntentPlan` + 6 action payload models. Run: `.venv/bin/uvicorn app.backend.main:app --port 8000` then POST `/api/rerank-drivers` / `/api/voice-command`.
- **2026-12-10 (GlycoBridge Deployed to Firebase Hosting + Figma Design System Live):** Provisioned Firebase project `glycobridge-cds-2026` (`.firebaserc` + `firebase.json`) and deployed the polished production frontend live to **https://glycobridge-cds-2026.web.app** (Console: https://console.firebase.google.com/project/glycobridge-cds-2026/overview). Built the complete clinical design system & 3 high-fidelity screens in Figma (**https://www.figma.com/design/0vONhopGvOhIc0xVMotFtd** — 17 bound semantic tokens, `IBM Plex Sans`/`Mono`, Physician Workstation + Cohere 7-Model Audit Drawer + Multilingual Patient Discharge Card). Verified **8/8 live Cohere FastAPI endpoints HTTP 200** (`health`, `cases`, `analyze-note`, `reasoning-audit`, `parse-sample-slip`, `transcribe-sample`, `translate-discharge`, `counterfactual`) and **67/67 pytest passing**. **Demo runbook:** start backend with `.venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000` and open `https://glycobridge-cds-2026.web.app` (click the header `Live / Demo` pill to point at `http://localhost:8000` or any Cloudflare/ngrok tunnel URL). **iOS / React Native port readiness:** all domain contracts (`app/frontend/src/types.ts`), API client (`app/frontend/src/lib/api.ts`), local counterfactual re-scorer (`app/frontend/src/lib/counterfactual.ts`), and fallback snapshots (`app/frontend/src/data/fallbackData.ts`) are pure framework-agnostic TypeScript ready to drop directly into an Expo / React Native iOS shell (`app/mobile/`) with `react-native-svg` charts.
- **2026-12-10 (Browser-QA Fix Round — Live Contract + Visual Polish):** Fixed every live-mode contract mismatch caught in browser QA, verified by **67 passing** backend tests (`tests/test_glycobridge_backend.py`) + clean `npm run build`. **Backend ([`app/backend/main.py`](../app/backend/main.py)):** ① case-ID alias resolution `gupta→mrs-gupta`, `patel→mr-patel`, `chen→mrs-chen` across analyze-note/counterfactual/reasoning-audit/translate-discharge/ask-clinical (fixes the live 404s — the frontend sends short pill ids); ② tolerant feature coercion: the flattened demo-snapshot `Analysis` (no nested `features`) now falls back to the alias-resolved synthetic case base instead of 422ing (`_coerce_features`/`_request_features`); ③ clean SI formatting — vitals strip & parse rows use 2-decimal mmol/L, integer µmol/L, unicode `µmol/L` + `mL/min/1.73m²`, `×` in conversion strings (so the drawer's "Unit bridge" filter matches); ④ discharge card now carries translated section headers (`paused_meds_heading`, warning, rescue) for हिन्दी/ਪੰਜਾਬੀ/ગુજરાતી/Français; ⑤ crisp case labels (`ADHF/AKI`, `mg/dL Transfer`, `Low-Risk`). **Frontend ([`app/frontend/src/`](../app/frontend/src/)):** Live/Demo status pill is now clickable → edit/persist the backend API URL (localStorage, default `VITE_API_URL || http://localhost:8000`) — point Firebase Hosting at a live tunnel without rebuilding; case pills render `Mrs. Gupta · 72F · ADHF/AKI`; 0h counterfactual delta label no longer collides with the 0% axis; Rerank v5.0 tab reserves a right score column (no more `0.94` clipping); discharge sheet renders translated paused-meds header. New §11–12 test sections replay the EXACT `api.ts` payloads (snapshot features, short ids, full sweep of every endpoint → 200).
- **2026-12-11 (Stage 2 Clinical Frontend Shipped — GlycoBridge React App):** Built the physician-grade Stage 2 frontend in [`app/frontend/`](../app/frontend/) (React 18 + TypeScript + Vite 5 + Tailwind CSS 3, IBM Plex Sans/Mono, tabular-nums everywhere, warm porcelain clinical design system) — `npm run build` passes with **zero TS/Vite errors**. **Run:** `cd app/frontend && npm install && npm run dev` (dev at `localhost:5173`), deploy via root [`firebase.json`](../firebase.json) (hosting → `app/frontend/dist`, SPA rewrite). **Layout:** sticky `ClinicalHeader` (case switcher Mrs. Gupta / Mr. Patel / Mrs. Chen, Workstation↔Discharge Card segmented switch, Quick Intake, "Cohere Engine · 7 Models" judge CTA, Live Cohere API vs Demo Snapshot pill, SI vitals strip, SYNTHETIC·ZERO-PHI badge); hero row = `VerdictCard` (56px 72h probability with live counterfactual 42%→18%, 90% conformal whisker w/ GIM-median + 15% action-threshold ticks, SHR 0.53 relative-hypoglycemia meter) + `HazardTrajectoryChart` (hand-crafted SVG, 8–24h peak danger zone, conformal ribbon, animated teal counterfactual overlay); action row = `DriversAndCounterfactualCard` (SHAP diverging tornado + Counterfactual Titration Lab: hold metformin/empagliflozin/sulfonylurea, q4h POCT, glargine 0–16U slider, `Δ −24 pts`, Command A cited-rationale button) + `ClinicalPlanCard` (deterministic guardrail strip, imputed-lab order checklist, Diabetes Canada + RSSDI synthesis with clickable [1]–[4] evidence inspector, MediaRecorder Q&A bar); 540px `CohereAuditDrawer` slide-over (thinking trace + tool timeline, embed→rerank bar chart, Parse v5.0 Indian mg/dL slip w/ Unit Bridge, Voice transcribe en/hi, editable synthetic note + Stage 1 calibration); printable multilingual `PatientDischargeView` (EN/हिन्दी/ਪੰਜਾਬੀ/ગુજરાતી/Français, 15g fast-carb rescue). **API contract:** all 11 endpoints in [`src/types.ts`](../app/frontend/src/types.ts) + [`src/lib/api.ts`](../app/frontend/src/lib/api.ts) (`VITE_API_URL`, default `http://localhost:8000`) with seamless cached fallback in [`src/data/fallbackData.ts`](../app/frontend/src/data/fallbackData.ts) — the deployed demo stays fully interactive with the backend paused. Built via 5-worker North Code swarm (`glm-fast` ×4, `glm-flash` ×1) with disjoint file ownership; foundation/contracts/wiring by the maintainer agent.
- **2026-12-10 (Stage 1 Multi-Architecture Arena Shipped — S1–S5):** Built & end-to-end tested (`2/2` passing in `tests/test_stage1_benchmark.py`) a 6-model Stage 1 benchmark suite in [`scripts/stage1/`](../scripts/stage1/) bundled into a single uploadable HDN script [`scripts/hdn_stage1_arena.py`](../scripts/hdn_stage1_arena.py). Benchmarks **S1** (Factorized Hurdle + 17× continuous `log(min_glur_72h)` + auxiliary POCT supervision), **S2** (Inside-fold Top-K pruned GBDT/LogReg + insulin–glucose coupling + NPO/CIWA orders), **S2b** (Compact ~19-feature portable SI-unit LogReg), **S3** (Lightweight 3-bin Discrete-Time Survival Hazard `0–8h / 8–24h / 24–72h`), **S4** (Multi-task Neural + `PC6/PC8` Spline-LogReg + optional TabPFN), and **S5** (Nested-CV Calibrated Super-Ensemble + Platt/Isotonic + Split Conformal 90% interval `qhat`), exporting `best_stage1_model.json`, `si_scalers.json`, and `conformal_calibration.json` to `~/outputs/stage1_arena/`.
- **2026-12-10 (Team Handoff Pack Created):** Wrote zero-PHI, coding-agent-ready [`cowork/TEAM_HANDOFF.md`](TEAM_HANDOFF.md) consolidating all HDN paths, cohort/imbalance stats (`4,528` stays / `112` positives / `35.3%` repeat patients), the 5 data breakthroughs (`lab_glpoc`, drift traps, `[0,1]` baseline recovery, `diet_npo`/`opcociwacare`), M0–M3 ablations, Top-40 consensus features, `PC6`/`PC8` latent axes, DeepHit evaluation, S1–S5 roadmap, and exact Stage 1 → Stage 2 JSON contract for all 3 teammates.
- **2026-12-10 (Stage 1 HDN Analysis Suite Shipped):** Built & verified [`scripts/hdn_diabetes_analysis.py`](../scripts/hdn_diabetes_analysis.py) (+ [`tests/test_hdn_diabetes_analysis.py`](../tests/test_hdn_diabetes_analysis.py), passing end-to-end) via `deepseek` North Code worker. Discovered 4 major GIM schema breakthroughs from zero-PHI audit: ① **`lab_glpoc`** (point-of-care glucose in real `mmol/L`) is present in 55.5% train & 58.1% valid but missing from `cohort.py`/`baseline.csv`; ② `baseline.csv` is `[0,1]` pre-imputed (`miss=0%`), whereas `raw-data` has real Canadian SI units + true missingness; ③ caught severe train→valid drift traps (`diabetic_spocglucresult` 797→0, `lab_hba1` 305→2, `lab_igab` 165→134) + 161/232 sparse med columns (`<20` stays); ④ raw `0–8h` `medication_admin.csv` & `clinical_orders.csv` unlock insulin timing + NPO/fasting signals. Upload `scripts/hdn_diabetes_analysis.py` into HDN `~/` and run `python ~/hdn_diabetes_analysis.py` to output cleaned SI matrices, outlier/drift audits, PCA scree/loadings, 4-method feature tiers, and M0→M3 `StratifiedGroupKFold` ablations into `~/outputs/eda/`.
- **2026-12-10 (Track 1 Selected — Dataset Analysis Kickoff):** Team selected **Challenge 1: Diabetes Treatment in Hospital (`GIM`)** and split into 3 Stage 1 workstreams (Baseline ~65% AUC, Dataset/PCA/Feature Analysis — Tejas, Time-Series Improvements) + 1 Stage 2 UI lead. Added zero-PHI [`scripts/hdn_schema_inspector.py`](../scripts/hdn_schema_inspector.py) to inspect `~/gcs/raw-data/train/` and `~/gcs/pre-processed/` schemas, SI units (`p01`/`p50`/`p99`), and dictionary names without ever printing patient rows or IDs.
- **2026-12-10 (Executive Synthesis):** Merged all 4 research dossiers into [`cowork/research/00_executive_opportunities.md`](research/00_executive_opportunities.md) (49 unique URLs programmatically cross-verified against raw dossiers, 0 missing). Ranks Top 5 Track 1 plays, Top 5 Track 2 plays, and 5 Universal Stage 1/2 AI upgrades mapped to Rubric Criteria 1–4.
- **2026-12-10 (Backend — GlycoBridge API live):** Wrote the full FastAPI backend + test suite. **[`app/backend/main.py`](../app/backend/main.py)** (1,281 lines): all 12 endpoints (`GET /api/health`, `GET /api/cases`, `POST /api/analyze-note`, `/api/counterfactual`, `/api/reasoning-audit`, `/api/parse-document`, `/api/parse-sample-slip`, `/api/transcribe-audio`, `/api/transcribe-sample`, `/api/translate-discharge`, `/api/ask-clinical`, `GET /api/assets/{filename}`) with CORS `allow_origins=['*']`; every response carries BOTH the frozen `schemas.py` objects (`stage1_prediction`, `physician_synthesis`, `unit_conversions`, …) AND the flattened presentation fields the Vite frontend codes against (`app/frontend/src/types.ts`); engine adapter accepts either Stage-1 API (`predict`/`counterfactual` or `predict_hypoglycemia`/`run_counterfactual_simulation`); LLM note→features extraction (JSON prompt, mg/dL→SI); deterministic patient/discharge cards + graceful offline fallbacks everywhere. **[`tests/test_glycobridge_backend.py`](../tests/test_glycobridge_backend.py)**: 46 fully-offline engine-agnostic tests (`pythonpath=["."]` added to `pyproject.toml`), incl. 429 backoff, CO_API_KEY-hygiene, traversal guards, counterfactual monotonicity, parse-v5.0→SI regex extraction. Swarm siblings delivered `stage1_engine.py` (kimi) and `cohere_service.py` + `guidelines_rag.py` (glm-fast: 7-model orchestrator, 14-passage corpus, ChromaDB `./.chroma_db` skip-re-embed, disk cache `app/backend/cache/`). **Verified live:** native citations on `command-a-plus-05-2026` (16 spans→passage ids after removing the `[1][2]`-marker instruction from the system prompt), embed→rerank→chat RAG chain, `north-small-translate-1.0` Hindi discharge card, repeat calls served from disk cache in 2.7 ms. Run: `.venv/bin/uvicorn app.backend.main:app --port 8000` and `.venv/bin/pytest tests/test_glycobridge_backend.py -v` (46 passed).
- **2026-12-10 (Research, Track 1):** PubMed 2023–2026 scan for inpatient hypoglycemia prediction → [`cowork/research/01_pubmed_diabetes.md`](research/01_pubmed_diabetes.md). 5 targeted queries via official `pubmed_api.py`, 33 verified abstracts (zero fabrication, every PMID/URL from `fetch_article_abstracts` output). **Top 7 low-hanging fruits** all computable from GIM admission labs/vitals/meds: ① early glycemic-variability block (`gluc_min_8h`, BG CV > 31 %, BG gap > 10 mmol/L — lowest 24 h glucose is the dominant predictor, JDST 2024 + BMC Endocr Disord 2025, n = 16 593), ② **Stress Hyperglycemia Ratio** `gluc_adm/(1.59·HbA1c−2.59)` — Mrs. Gupta SHR ≈ 0.53 (relative hypoglycemia), ③ renal insulin-clearance interactions (`insulin_units/eGFR`, BUN, K+, eGFR bands), ④ albumin/fasting/poor-intake nutrition features, ⑤ SGLT2i sick-day hold + euDKA anion-gap guard + metformin eGFR < 30 gate, ⑥ lab-based 72 h outcome labels (never ICD codes), ⑦ LR ≈ XGBoost + SHAP simple-model-first methodology.
- **2026-12-10 (Onboarding):** Read all 6 hackathon PDFs; registered repo as North Code project (`82ffd99e-ce8f-4714-9c5b-3145c946167c`); verified all 4 North Code `modelvault` models; set up Python 3.12 `.venv` (`uv`, 132 packages); verified Cohere Platform API (`command-a-plus-05-2026`, `north-internal-experimental`, `embed-v5.0-pro`, `rerank-v5.0-pro`); created `north-code-swarm` skill + `AGENTS.md` + `cowork/` Obsidian docs.
- **2026-12-10 (Research):** PubMed 2023–2026 scan for early-AMI breakthroughs → [`cowork/research/02_pubmed_ami.md`](research/02_pubmed_ami.md). 14 targeted queries, 23 verified abstracts. Top findings: **eGFR-stratified hs-cTnT cut-offs** (14/18/48 ng/L for eGFR >60 / 60–30 / <30, Clin Kidney J 2024), **CoDE-ACS** personalised troponin ML (Nat Med 2023, AUC 0.953), and **HRV-defined cardiac autonomic neuropathy** as the mechanism of silent MI in T2D (JAHA 2023, HR 1.91). Adds 8 new Stage 1 engineered features: `troponin_renal_z`, `SHR`, `ASI`, `SIC`, `GPR`, `NPAR`, `SII`, `CAN_flag`. **Action items:** confirm HbA1c, HR/SBP, and raw ECG R-R intervals exist in the GEMINI-Vital schema.
- **2026-12-10 (Research):** arXiv 2025–2026 scan for easy-to-implement AI/ML upgrades → [`cowork/research/03_arxiv_clinical_ai.md`](research/03_arxiv_clinical_ai.md). 7 official `search_arxiv.py` queries, 18 verified papers (zero fabrication, IDs cross-checked against API JSON). **Top 6 techniques:** ① split conformal prediction + abstention (~2 h), ② TabPFN v2 zero-training ensemble (~1 h), ③ LLM-elicited active feature acquisition for missing labs (~2 h), ④ IE-enhanced RAG for Stage-1 tool input determination (~1.5 h), ⑤ counterfactual recourse / what-if titration slider (~2.5 h), ⑥ MedNav-style guideline graph + Marginal-Utility RAG gating (~3 h). Suggested build order + swarm-model assignments in the report.
- **2026-12-10 (Research):** medRxiv bleeding-edge scan (single 21-day window 2026-11-19→2026-12-10 via the official `search_by_dates.py`, 4 category calls, rates respected) → [`cowork/research/04_medrxiv_recent.md`](research/04_medrxiv_recent.md). 1,344 papers in window; 114 unique verified preprints (22 endo, 11 cardio, 5 ED, 76 health-informatics), every DOI/URL machine-checked against the raw JSON (zero fabrication). **Top finds:** ① CGM **foundation models ≠ 3 interpretable features** (autocorrelation = new Stage 1 feature), ② AI-ECG **HEART-EB/GRACE-EB band-swap** chest-pain pathway (10,745-patient counterfactual, ~88.6–90.2% STEMI catch vs 58%/29.1%), ③ ECG-FM OMI benchmark's **NSTEMI blind spot (AUROC 0.670, 292 FP/1,000)** = our Track 2 positioning, ④ **VEX-EHR** continually-pretrained LLM beats GBT/CEHR-BERT, ⑤ tabular-FM healthcare benchmark valuing **calibration + fairness**, ⑥ MGH **hypo-threshold-constrained insulin LP scheduler**, ⑦ SAPA 8-lab risk axis, ⑧ MiROS non-invasive glucose (11.9 mg/dL, beats CGM). 8 concrete low-hanging-fruit actions with hour estimates + pitch-line bank in the report.
