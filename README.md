# Suraksha — Inpatient Hypoglycemia Clinical Decision Support

> **1st Place Winner — Canada–India AI Hackathon (Dec 10–11, 2026 · Cohere Toronto)**  
> Track 1: *Diabetes Treatment in Hospital (0–72h Inpatient Hypoglycemia)*

**Suraksha** (*"protection"* / *"safety"*) is a two-stage, **zero-PHI** clinical decision support platform that predicts 72-hour inpatient hypoglycemia risk on General Internal Medicine (GIM) wards, translates calibrated ML risk into bedside safety actions grounded in **Diabetes Canada (2024)** and **RSSDI (India)** clinical guidelines, and bridges hospital-to-home discharge care across five languages.

---

## Highlights

- **Stage 1 ML (`GlucoGuard` XGBoost + Platt-Calibrated LR Ensemble):**
  - Trained exclusively inside the **Health Data Nexus (HDN)** secure enclave on Canadian GIM diabetic stays (`n = 5,192` train+valid; zero patient rows ever leave the enclave — only weights-only JSON exported).
  - Official hidden test-set evaluation (`n = 272`): **`C (AUROC) = 0.827`** · **`Nagelkerke R² = 0.150`** · **`Emax = 0.099`** · **`Eavg = 0.014`** · **`Slope = 1.326`**.
  - Pure Python stdlib tree walker (`app/backend/glucoguard_scorer.py`) + **0–100 Suraksha Risk Index** anchored at the `8%` clinical action threshold (`= 50/100`), displaying both the intuitive 0–100 acuity score and the exact calibrated 72-hour probability underneath.
- **Interactive Hospital Ward Command Center:**
  - Architectural courtyard floor plan (`35` synthetic beds across Wards `4A`–`4D`) with smooth animated camera pan/zoom into any assigned ward, 4-tier color coding (`Low <25` · `Moderate 25–49` · `Severe 50–74` · `Critical ≥75`), pulsing Critical beacons, and an animated slide-out bed brief panel.
- **Risk-Stratified Monitoring & Lab Cadence:**
  - Deterministic 4-tier monitoring engine (`q1–2h POC` / `q4–6h BMP` for Critical down to `q6–8h routine` for Low) that **live-steps down** as bedside safety orders reduce counterfactual risk (e.g., Mrs. Gupta `76/100 → 39/100`, `q1–2h → q4–6h`).
- **7-Model Cohere Platform Orchestration (SDK v2 `cohere.ClientV2()`):**
  - `embed-v5.0-pro` + `rerank-v5.0-pro` — dual-guideline RAG (10 Diabetes Canada + 4 RSSDI passages in ChromaDB) and live Clinical Lens driver reranking (`SHAP` / `Modifiable` / `Renal` / `Overnight` / custom query).
  - `command-a-plus-05-2026` — citation-locked clinical synthesis (`[1]–[4]` verbatim guideline spans), interactive Bedside Action Flowchart rationale, and `⌘K` voice-to-UI intent routing.
  - `north-internal-experimental` — verbatim glass-box reasoning trace & note feature extraction.
  - `parse-v5.0` — Indian lab slip OCR + automated `mg/dL → mmol/L` SI unit bridge.
  - `cohere-transcribe-03-2026` — live bedside rounding dictation (with WebM auto-transcoding).
  - `north-small-translate-1.0` — 100% localized patient discharge safety cards in **English, हिन्दी, ਪੰਜਾਬੀ, ગુજરાતી, and Français**.
- **Live Physician SMS Escalation (`POST /api/alerts/sms`):**
  - Zero-PHI clinical pager supporting **Twilio REST API**, **Textbelt**, **ntfy.sh**, and a simulated carrier fallback.

---

## Quick Start (Local)

### Prerequisites
- Python `3.12+` with [`uv`](https://docs.astral.sh/uv/)
- Node.js `20+` / `npm`
- A Cohere Platform API key (`CO_API_KEY`)

### 1. Install & Configure
```bash
uv sync
cd app/frontend && npm install && npm run build && cd ../..

cp .env.example .env
# Edit .env and set CO_API_KEY=... (optional: TWILIO_* or NTFY_TOPIC for live SMS)
```

### 2. Run the Full App (Single-Origin Server)
```bash
.venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** (serves both the built React SPA and all `/api/*` endpoints).  
For live frontend hot-reload during development, run `cd app/frontend && npm run dev` on `:5173`.

### 3. Run Tests & Judge Deck
```bash
# Backend + Stage 1 + Cohere + Ward + SMS test suite (131 tests)
.venv/bin/pytest tests/test_glycobridge_backend.py -q

# Frontend typecheck & production build
cd app/frontend && npm run build

# Open the 11-slide self-contained judge deck (←/→ nav, F fullscreen, S speaker notes)
open deck/index.html
```

---

## Repository Map

```text
├── app/
│   ├── backend/
│   │   ├── main.py                # FastAPI server (16 endpoints + SPA static serving)
│   │   ├── glucoguard_scorer.py   # Pure-Python Stage 1 XGB + Platt-LR ensemble scorer
│   │   ├── glucoguard_model.json  # Zero-PHI exported HDN Stage 1 model (Test C = 0.827)
│   │   ├── stage1_engine.py       # Risk Index (0–100), risk-tiered cadence, guardrails, counterfactuals
│   │   ├── cohere_service.py      # 7-model Cohere ClientV2 orchestrator + disk cache + 429 backoff
│   │   ├── guidelines_rag.py      # 14 Diabetes Canada + RSSDI passages + persistent ChromaDB
│   │   ├── ward_fleet.py          # 4-ward / 35-bed synthetic hospital surveillance fleet
│   │   ├── sms_service.py         # Twilio / Textbelt / ntfy.sh / simulated physician pager
│   │   └── synthetic_cases.py     # Zero-PHI synthetic teaching cases (Mrs. Gupta, Mr. Patel, Mrs. Chen)
│   └── frontend/                  # React 18 + TypeScript + Vite 5 + Tailwind CSS 3
├── deck/index.html                # Self-contained 11-slide judge presentation deck
├── scripts/                       # HDN Stage 1 analysis/training runners & cache pre-warmer
├── tests/                         # 131 backend/engine/API/SMS tests + HDN pipeline tests
├── cowork/                        # Architecture docs, design spec, research dossiers & build log
└── final model/                   # Original GlucoGuard export bundle & HOOKUP.md
```

---

## Privacy & Safety Notice

- **Zero PHI:** No real patient rows, identifiers, or clinical notes from Health Data Nexus exist anywhere in this repository. All UI cases (`Mrs. Gupta`, `Mr. Patel`, `Mrs. Chen`, and the 35-bed ward fleet) are synthetic teaching cases.
- **Research Prototype:** Suraksha is a hackathon research prototype and is not cleared for clinical use. Every recommendation is designed as physician-confirmed decision support with deterministic safety guardrails and verbatim guideline citations.
