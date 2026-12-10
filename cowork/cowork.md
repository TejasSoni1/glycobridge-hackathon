---
title: Canada-India AI Hackathon — Cowork Hub
tags:
  - hackathon
  - cohere
  - clinical-ai
  - cowork
updated: 2026-12-10
status: onboarding-complete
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
│   └── challenge-comparison.md         # Deep dive on Challenge 1 vs Challenge 2
├── docs/                               # Official hackathon PDFs
├── models/                             # Exported zero-PHI Stage 1 artifacts go here
└── scripts/
    └── verify_cohere.py                # 4-model Cohere Platform API smoke test
```

### Change Log
- **2026-12-10 (Onboarding):** Read all 6 hackathon PDFs; registered repo as North Code project (`82ffd99e-ce8f-4714-9c5b-3145c946167c`); verified all 4 North Code `modelvault` models; set up Python 3.12 `.venv` (`uv`, 132 packages); verified Cohere Platform API (`command-a-plus-05-2026`, `north-internal-experimental`, `embed-v5.0-pro`, `rerank-v5.0-pro`); created `north-code-swarm` skill + `AGENTS.md` + `cowork/` Obsidian docs.
