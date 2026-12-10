---
name: north-code-swarm
description: >-
  Use this skill whenever researching, designing, implementing, refactoring, debugging,
  or testing code in the Canada-India AI Hackathon workspace. Offloads heavy work to
  unlimited-budget North Code agent swarms (GLM 5.3 Fast, GLM-5.3-Flash, DeepSeek V4.1
  Flash, Kimi K3) via the `north-code` CLI so the primary Antigravity agent stays a
  token-efficient high-level maintainer and preserves Google AI Pro quota.
---

# North Code Swarm Orchestration Skill

You are the **High-Level Maintainer & Swarm Coordinator**. Your job is to conserve primary-agent token quota by delegating nearly all research, file scanning, implementation, test writing, and debugging to **North Code** workers running on our unlimited-token hackathon models (`--provider opencode`).

## 1. Strict Role Boundary

| Responsibility | Owner |
| :--- | :--- |
| Architecture, user alignment, task decomposition, prompt specs | **Primary Agent (Maintainer)** |
| Heavy codebase reading, web/doc synthesis, feature implementation, UI building, unit tests, debugging | **North Code Swarm Workers** |
| Reviewing worker diffs (`north-code thread diff`), resolving merge conflicts, updating `cowork/cowork.md`, final verification | **Primary Agent (Maintainer)** |

**Rule of thumb:** Before writing >30 lines of code or reading >3 large files yourself, spawn a North Code worker (or parallel swarm) instead.

## 2. Unlimited-Budget Model Roster (`--provider opencode`)

All four models are verified under `--provider opencode` for project `/Users/tejas/dev/Hackathon/c-i-ai`:

| Alias (in `nc_swarm.py`) | Exact `--model` Slug | Best Used For |
| :--- | :--- | :--- |
| `kimi` | `control-plane/modelvault/kimi-k3-b200-pd-1p1d` | Deep reasoning, complex ML/calibration design, clinical guideline RAG architecture, hard debugging, code review |
| `glm-fast` *(default)* | `control-plane/modelvault/glm-5-3-fast` | General full-stack implementation, FastAPI/Streamlit/Next.js UI, Cohere ClientV2 agents, multi-file refactors |
| `deepseek` | `control-plane/modelvault/deepseek-v4-1-flash-1017` | Python/ML pipelines, feature engineering, Pydantic schemas, evaluation scripts, algorithmic/math code, unit tests |
| `glm-flash` | `control-plane/modelvault/glm-5-3-flash` | Fast parallel exploration, boilerplate scaffolding, markdown/docs drafts, quick verification & linting passes |

> **Do not confuse North Code models with Cohere Platform API models:**
> - **North Code (`north-code` CLI)** = our *development workforce* (builds our code).
> - **Cohere Platform API (`CO_API_KEY` + `cohere.ClientV2`)** = our *application runtime* (`command-a-plus-05-2026`, `north-internal-experimental`, `embed-v5.0-pro`, `rerank-v5.0-pro`, etc.). See [cohere-platform-cheatsheet.md](./references/cohere-platform-cheatsheet.md).

## 3. Zero-PHI Privacy Guardrail (NON-NEGOTIABLE)

- **NEVER** pass real patient rows, tables, IDs, or screenshots from Health Data Nexus (HDN) into any North Code thread or prompt.
- During **Stage 1 (HDN)**, workers write generic Python/ML training, preprocessing, calibration, and export scripts using only public schema descriptions and synthetic fixtures.
- During **Stage 2 (Local App)**, workers only test against the standardized synthetic cases (Mrs. Gupta / Mr. Shah).

## 4. How to Run Workers & Swarms

> **Sandbox note:** `/Users/tejas/.local/bin/north-code` accesses `~/.north-code` and the local North Code server, so invoke it (and `nc_swarm.py`) with `BypassSandbox: true`.

### A. Single Worker (via Helper Script)

```bash
python3 .agents/skills/north-code-swarm/scripts/nc_swarm.py run \
  --model glm-fast \
  --title "Build Cohere RAG module" \
  --mode auto-accept-edits \
  --prompt "Implement src/rag.py using cohere.ClientV2 with persistent ChromaDB and rerank-v5.0-pro..."
```

### B. Direct `north-code` CLI Invocation

```bash
/Users/tejas/.local/bin/north-code thread start \
  --title "Task title" \
  --provider opencode \
  --model control-plane/modelvault/deepseek-v4-1-flash-1017 \
  --mode auto-accept-edits \
  --wait --json \
  /Users/tejas/dev/Hackathon/c-i-ai \
  "Your self-contained task brief..."
```

### C. Parallel Fan-Out Swarm (Multiple Independent Tasks)

Write a JSON task manifest (e.g., to scratch or `/tmp/swarm_tasks.json`):

```json
[
  {
    "name": "rag-pipeline",
    "model": "kimi",
    "mode": "auto-accept-edits",
    "worktree": "HEAD",
    "branch": "swarm/rag-pipeline",
    "prompt": "Build src/rag.py + tests/test_rag.py using cohere.ClientV2 embed-v5.0-pro + rerank-v5.0-pro..."
  },
  {
    "name": "ml-tool-wrapper",
    "model": "deepseek",
    "mode": "auto-accept-edits",
    "worktree": "HEAD",
    "branch": "swarm/ml-tool-wrapper",
    "prompt": "Build src/ml_tool.py with Pydantic SI-unit validation and JSON weights loader..."
  },
  {
    "name": "ui-prototype",
    "model": "glm-fast",
    "mode": "auto-accept-edits",
    "worktree": "HEAD",
    "branch": "swarm/ui-prototype",
    "prompt": "Build src/app.py Streamlit clinical dashboard with patient/physician views..."
  }
]
```

Run the swarm in parallel:

```bash
python3 .agents/skills/north-code-swarm/scripts/nc_swarm.py fanout \
  --manifest /tmp/swarm_tasks.json \
  --out /tmp/swarm_results.json \
  --max-workers 4
```

**Worktree rules for parallel edits:**
- Ensure the repo has at least one commit (`git rev-parse HEAD`) before using `"worktree": "HEAD"`.
- For **read-only research** tasks without shell commands, omit `worktree` and use `"mode": "approval-required"`.
- For **autonomous research or verification** tasks that run shell commands (`uv run`, `pytest`, scripts), use `"mode": "full-access"` so workers do not stall waiting on interactive command approvals (exit code 2).
- For **concurrent code-editing** tasks, ALWAYS isolate each writer in its own `worktree` + `branch` (or assign strictly disjoint file paths).

### D. Inspect, Steer, and Integrate

1. **Inspect a worker's diff:**
   ```bash
   /Users/tejas/.local/bin/north-code thread diff <threadId>
   ```
2. **Send follow-up corrections to the same worker (keeps its context!):**
   ```bash
   /Users/tejas/.local/bin/north-code thread send --wait --json <threadId> "Fix failing test in test_rag.py..."
   ```
3. **Inspect thread status / recent items:**
   ```bash
   /Users/tejas/.local/bin/north-code thread show <threadId>
   ```
4. **Merge worktree branches:** Review diffs, merge cleanly into `main`, run `.venv/bin/pytest`, and update `cowork/cowork.md`.

## 5. Writing High-Signal Worker Briefs

Every prompt sent to a North Code worker MUST include:
1. **Exact scope & owned files** (what to create/edit, and what NOT to touch).
2. **Hard constraints** (e.g., use `.venv/bin/python`, use `cohere.ClientV2` directly—never `langchain-cohere`, Canadian SI units `mmol/L`, `µmol/L`, `mmHg`, `%`, zero PHI).
3. **Verification command** the worker should run before finishing (e.g., `.venv/bin/pytest tests/test_x.py`).
4. **Concise return format**: Ask the worker to end with a <=10-line summary of files changed, commands run, and any blockers so the Maintainer consumes minimal tokens reading the result.
