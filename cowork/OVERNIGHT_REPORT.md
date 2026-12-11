---
title: GlycoBridge — Overnight Build Report (Supervisor Handoff)
tags:
  - hackathon
  - cohere
  - clinical-ai
  - handoff
  - cowork
updated: 2026-12-11
status: demo-ready
---

# GlycoBridge — Overnight Report (Executive Supervisor)

> [!success] Friday-morning state: **demo-ready**
> New 5-act guided frontend redesign is built and verified; backend serves the real HDN Stage 1 artifact plus a new 5-act demo-manifest endpoint; every live Cohere call in the judging demo is disk-cache-warmed (instant, no 429s); an 11-slide bespoke HTML deck and a minute-exact 8:00 run-of-show script are written. **42/42 backend tests green · `npm run build` exits 0.**

---

## 1. Morning start commands (in order)

```bash
cd /Users/tejas/dev/Hackathon/c-i-ai

# 1) Backend (a fresh instance is already running; to restart):
pkill -f "uvicorn app.backend.main" ; sleep 1
nohup .venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000 &

# 2) Verify the artifact + demo manifest are live:
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool | grep -A7 stage1_metrics
curl -s http://127.0.0.1:8000/api/demo-manifest | python3 -m json.tool | head -20

# 3) (Optional but recommended) re-warm the Cohere disk cache (idempotent, skips cache hits):
.venv/bin/python scripts/prewarm_demo_cache.py

# 4) Frontend dev server for the live app:
cd app/frontend && npm run dev    # → http://localhost:5173

# 5) The judge deck (self-contained, works from file://):
open deck/index.html              # ←/→ navigate · F fullscreen · S speaker notes
```

Pre-demo checklist + ⌘K/voice cheat-sheet are in [`DEMO_8MIN_SCRIPT.md`](DEMO_8MIN_SCRIPT.md) § "Pre-show". Offline disaster plan: the app runs fully on the Demo Snapshot (`· DEMO SNAPSHOT` whispers) — presenter line included in the script.

## 2. What shipped overnight

| Artifact | Path | Worker / model |
| :--- | :--- | :--- |
| Design bible (770 lines: 12 design laws, tokens, 5-act wireframes, contracts) | `cowork/DESIGN_SPEC_V2.md` | `kimi` Phase-1 researcher |
| Frontend shell + design system + Acts 1–3 (17 files) | `app/frontend/src/` | `glm-fast` Worker A |
| Acts 4–5 + DemoRail + glass-box drawer + ⌘K voice bar (7 files) | `app/frontend/src/` | `glm-fast` Worker B |
| `GET /api/demo-manifest` + `stage1_metrics` in `/api/health` + cache pre-warmer | `app/backend/`, `scripts/prewarm_demo_cache.py` | `deepseek` |
| Judge deck (11 slides, self-contained HTML/SVG, speaker notes, print-clean) | `deck/index.html` | `glm-fast` |
| 8:00 timed run-of-show + 10 hard judge Q&As | `cowork/DEMO_8MIN_SCRIPT.md` | `kimi` |
| Supervisor truth-sync corrections (see §4) | `fallbackData.ts`, spec, script, deck | `kimi` supervisor (this thread) |

## 3. The redesigned experience (what judges see)

**Guided Demo is the default** — five acts, one viewport each, DemoRail navigator, `←/→` + `1–5` keyboard, per-act Cohere-model whispers. Full Workstation remains one click away for depth probes.

1. **Risk Reveal** — editorial `4.3 vs 8.1 mmol/L` contrast pair with the dotted 4.0 threshold rule printed through the typography; 72px vermilion **44.8%** hero; 90% conformal whisker with GIM-median/action-threshold anchors; serene spark hazard (8–24h shaded); Live Intake (parse-v5.0 slip drop / transcribe-03-2026 voice note) on cue. Mrs. Chen renders the same act in calm ink (2.5%).
2. **Clinical Lenses** — segmented control (`SHAP Baseline · Modifiable Now · Renal Clearance · Overnight Safety`), live `rerank-v5.0-pro` reorder with FLIP glides and honest rank chips.
3. **Bedside Orders** — four full-width order rows; hero morphs **44.8% → 25.6%** (computed, narrated *"nearly halved"* — and still above the 15% action line, which is the trust line); hazard sinks in 3-step stagger with the untreated baseline as a hairline ghost; Diabetes Canada + RSSDI citations as quiet footnotes.
4. **Patient Bridge** — one click to a warm kitchen-table card, `north-small-translate-1.0` into EN/हिन्दी/ਪੰਜਾਬੀ/ગુજરાતી/FR; Pause / Keep / 15 g rescue blocks; print-clean.
5. **Glass Box** — verbatim `north-internal-experimental` thinking trace, tool-call ledger, embed→rerank score waterfall, calibration strip (n = 5,192 · AUROC 0.726 · ECE 0.001 · q̂ 1.304), the 7-model roster, and the ⌘K voice Action Bar coda.

## 4. Supervisor QA — what I verified and fixed myself

**Verified green:** `npm run build` exit 0 (tsc+vite) · `pytest tests/test_glycobridge_backend.py` **42/42** · deck HTML structurally valid (balanced tags, 11 slides + 11 speaker-notes, keyboard handlers ←/→/Space/Home/End/F/S/Esc, `@media print` 16:9) · legacy amber/blue/green hexes fully retired from clinician chrome · Cohere cache 104 entries (38 demo calls replay from cache in 0.5 s, zero API). Backend restarted clean on `127.0.0.1:8000` (the previous uvicorn predated the demo-manifest endpoint).

**Truth-sync corrections (the "byte-identical live vs snapshot" problem, §7.6 of the spec):** live artifact values verified via curl and written into the snapshot + docs so the Wi-Fi-death fallback can never contradict the live demo:
- Conformal intervals were stale in snapshot/docs: Gupta `29–55%` → **18–75%**, Patel `39–74%` → **25–84%**, Chen `0.9–4.8%` → **0.6–9.1%** (artifact-wide honest intervals — strengthens the calibration/Q&A story; script Q1 answer updated).
- Gupta cohort percentile `96th` → **95th** everywhere (spec wireframe, script, pinned-numbers list).
- Act-2 demo moment re-pinned to the verified live reordering: **Renal Clearance → Metformin `#6→#1`, eGFR `#5→#3`, admission glucose `#1→#6`** (artifact coefficient set differs from the earlier engine's "Creatinine `#8→#2`" cast — spec §5.2, script row `3:40`, and deck notes all updated).
- Patel's snapshot case was a stale story (metformin, FBS 202 mg/dL, eGFR 41): re-authored to the authoritative case (glimepiride 2 mg + glargine 22 U, glucose 76 mg/dL → 4.22 mmol/L, Cr 2.4 → 212 µmol/L, eGFR 26, HbA1c 7.9, poor PO ×3d) across drivers, guardrails, vitals, unit badges, admission note, discharge card, and assessment summary. Chen synced (metformin 500 BID, fatigue workup, eGFR 68, SHR 0.90, peak window 8–24h). The sample parse slip now matches the served asset (77 mg/dL → 4.28, Cr 2.65 → 234, eGFR 19).
- Spec sparkcurve points updated to live hazard ys `0 · 9 · 36 · 41 · 45`.

## 5. Known residual risks (honest list)

1. **Snapshot rerank cast:** offline lens switches reorder the snapshot's legacy display-named drivers (local heuristics), not the artifact's coefficient names — the drama and direction are the same; only visible only if Wi-Fi dies. Live mode is verified exact.
2. **Patel/Chen offline translations:** the snapshot ships EN-only discharge cards for Patel/Chen (Gupta has all five languages). Act 4 on stage uses Gupta — fine by design.
3. **API counterfactual number vs local morph:** screen numbers come exclusively from the local deterministic `computeCounterfactual` (44.8 → 25.6); the live `/api/counterfactual` supplies rationale + citations only (its own re-score differs slightly — never rendered). No on-screen contradiction.
4. **Stale cowork.md anchor paragraph** (§fallback engine, Dec 10) still quotes the old 42% fallback calibration — historical section; the Change Log top entry carries today's live values.
5. Google Fonts required for full Newsreader effect in the deck; graceful serif fallback offline.

## 6. Numbers a judge can check (all live-verified tonight)

`n = 5,192` GIM stays · 5-fold grouped CV · AUROC `0.728` CV / `0.719` VAL · AUPRC `0.229` (~7–9× base rate) · Brier `0.021` · ECE `0.001` · split-conformal 90% (`q̂ = 1.304` logit) · artifact `2 KB` weights-only JSON, zero PHI. Mrs. Gupta `44.8%` (95th pct, CI 18–75%, peak 8–24h, SHR 0.53 = 4.3/8.1) → all four levers `25.6%` (−19.2 pts). Mr. Patel `57.0%`. Mrs. Chen `2.5%`.

---

*Overnight swarm: 6 North Code workers across 3 waves + supervisor QA. Every worker's diff reviewed; every number traced to the live pipeline.*
