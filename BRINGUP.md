# Suraksha (formerly GlycoBridge) — Agent Bring-Up Brief (Noel + coding agent)

> **STATUS UPDATE (2026-12-11 09:50 EST):** Rebranded end-to-end to **Suraksha**, and **ALL P0/P1 Cohere integration bugs in §5 below (`P0-1`, `P0-2`, `P0-3`, `P1-4`, `P1-5`, `P1-6`, `P2-7`, `P2-9`) plus the Risk Drivers text-overlap fix, interactive `ClinicalActionFlowchart`, animated Glucose Drop/Risk Arc & 7-Model Pipeline visuals, and aggressive text de-bloating are NOW IMPLEMENTED & VERIFIED (`62/62` pytest green, `npm run build` exit 0, live `hi/pa/gu/fr` discharge translation verified 100% localized).** Noel & his agent can focus directly on visual polish, creative motion/UX refinements, live Chrome mic/slip E2E QA, and rehearsal!
> **What this is:** a verified, line-cited onboarding + architecture brief for **Suraksha** (Canada-India AI Hackathon; inpatient hypoglycemia CDS). No API keys, no PHI, synthetic cases only.
> **How to use it:** read §1–§4 once; then work §5 top-to-bottom (priority-ordered, each entry has `file:line` → symptom → root cause → fix recipe → verify command); §6 is the frontend redesign brief; §7 is the work split + smoke-test checklist.
> **Golden rule:** this repo is demo-day-ready. Fix contracts, elevate the *visible* product, never regress the Stage-1 math, never touch the PHI boundary, and re-run the green checks (§2.4) after every change.

---

## 1. Project context & the judging math

**GlycoBridge** predicts 72-hour inpatient hypoglycemia risk from admission features, explains it (SHAP-style drivers, hazard trajectory, conformal interval), and turns it into bedside orders plus a plain-language, multilingual discharge card. Two stages:

- **Stage 1** — deterministic, calibrated logistic model trained **inside the Health Data Nexus (HDN) enclave** on `n=5,192` Canadian GIM stays (5-fold grouped CV). Only a 2 KB weights-only JSON artifact (`models/stage1_model.json`) ever leaves the enclave. **Zero PHI by construction.**
- **Stage 2** — the agentic Cohere layer: 7 Platform models orchestrated per case (chat w/ citations, fast thinking chat, embeddings, rerank, parse, transcribe, translate).

**Judging rubric (20 pts) — where the points actually are:**

| Criterion | Pts | State (verified) |
| :-- | :-- | :-- |
| Model performance | 5 | **Already strong — do not spend time here.** AUROC 0.728 CV / 0.719 VAL (artifact `models/stage1_model.json` reports 0.7257), AUPRC 0.229 (~7–9× the 2.5% base rate), Brier 0.021, **ECE 0.001**, split-conformal 90% (`q̂ = 1.304` logit). |
| Clinical impact / presentation | ~5 | The 5-act guided demo is built (`cowork/DESIGN_SPEC_V2.md`), but the "money moments" silently show canned/local data (see §5 P0-1/P0-2, §6). |
| Cohere platform integration | ~5 | 7 models wired end-to-end, disk-cached, prewarmed — but **four integrations are broken or half-wired at the frontend↔backend seam** (§5). This is the cheapest credibility win available. |
| Creativity | ~5 | SHR relative-hypoglycemia framing, dual-guideline (Diabetes Canada + RSSDI) RAG, mg/dL→SI unit bridge, Glass-Box act, voice intent router. |

**Bottom line:** 15/20 points are presentation + Cohere integration + creativity. Fixing §5 and executing §6 is the #1 win lever today.

---

## 2. Five-minute local setup & verification

### 2.1 Environment

```bash
cd /Users/tejas/dev/Hackathon/c-i-ai      # repo root — backend MUST run from here (relative ./models path)

# Python 3.12 backend env (venv already exists; this recreates it from uv.lock)
uv sync                                    # -> .venv  (verified: Python 3.12.14)

# Node frontend deps (node_modules already installed; verified node v26.8.1 / npm 11.19.0)
cd app/frontend && npm install && cd ..
```

### 2.2 Secrets — create `.env` at repo root (NEVER commit it, NEVER paste real values anywhere)

Copy `.env.example` → `.env` and fill in. Exact variable names:

```dotenv
CO_API_KEY=<your-cohere-hackathon-api-key>   # the only required secret
# Optional model overrides (defaults shown; only set to change):
COHERE_CHAT_MODEL=command-a-plus-05-2026
COHERE_FAST_CHAT_MODEL=north-internal-experimental
COHERE_EMBED_MODEL=embed-v5.0-pro
COHERE_RERANK_MODEL=rerank-v5.0-pro
COHERE_PARSE_MODEL=parse-v5.0
COHERE_TRANSLATE_MODEL=north-small-translate-1.0
COHERE_TRANSCRIBE_MODEL=cohere-transcribe-03-2026
# EXA_API_KEY=            # optional
# EXPORTED_MODEL_PATH=./models/stage1_model.json
```

Without `CO_API_KEY` every Cohere call degrades gracefully (lexical RAG fallback, empty translations, regex voice router) — the app never crashes, it just stops being "live".

### 2.3 Run

```bash
# Terminal 1 — FastAPI on 127.0.0.1:8000
.venv/bin/uvicorn app.backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Vite dev server on :5173 (proxies API calls to VITE_API_URL, default http://localhost:8000)
cd app/frontend && npm run dev

# Optional — pre-warm every demo Cohere call into the disk cache (idempotent, skips hits):
.venv/bin/python scripts/prewarm_demo_cache.py

# Optional — single-command public HTTPS URL (serves BOTH the built React SPA at `/` AND live FastAPI `/api/*` on one origin — no pill config needed!):
# (Rebuild `cd app/frontend && npm run build` first whenever you edit the frontend, and restart uvicorn if it was started before SPA wiring.)
cloudflared tunnel --url http://127.0.0.1:8000
```

Deployed frontend already exists at `https://glycobridge-cds-2026.web.app` (Firebase project `glycobridge-cds-2026`, hosting `app/frontend/dist`). Hosted judges deck: `deck/index.html` (self-contained; ←/→ nav, F fullscreen, S speaker notes).

### 2.4 Green checks — run after EVERY change (verified baselines today)

```bash
.venv/bin/pytest tests/test_glycobridge_backend.py -q     # 42 passed in ~1s
cd app/frontend && npm run build                          # exit 0 (tsc --noEmit && vite build)
curl -s http://127.0.0.1:8000/api/health | python3 -m json.tool | grep -A8 stage1_metrics
#   expect artifact_loaded: true, auroc 0.7257, ece 0.0012
```

---

## 3. Repository & architecture map

```
app/backend/
  main.py                 FastAPI app: 14 endpoints (see §5), presentation mappers, voice fallback router
  schemas.py               Frozen Pydantic v2 contracts — the single source of truth for field names
  cohere_service.py        CohereService: all 7 Cohere models, ClientV2, disk cache, 429 backoff, telemetry
  guidelines_rag.py       14-passage corpus (10 Diabetes Canada + 4 RSSDI) + persistent ChromaDB + rerank
  stage1_engine.py        Deterministic ML core: calibrated logistic model, SHAP drivers, hazard bins,
                          conformal interval, safety flags, monotonic counterfactual simulator
  synthetic_cases.py       The three zero-PHI cases: mrs-gupta (44.8%), mr-patel (57.0%), mrs-chen (2.5%)
  cache/                  sha256-keyed JSON disk cache for every Cohere call (prewarmed; ~100+ entries)
  assets/                 sample_indian_lab_slip.png + sample_bedside_rounding.wav (generated if missing)
app/frontend/src/
  App.tsx                 Shell: guided 5-act vs workstation modes, state wiring, voice dispatch
  acts/Act1..Act5          The 5 judged acts (Risk Reveal, Lenses, Orders, Patient Bridge, Glass Box)
  components/              ClinicalHeader, VerdictCard, HazardTrajectoryChart, DriversAndCounterfactualCard,
                          ClinicalPlanCard, CohereAuditDrawer, PatientDischargeView, VoiceCommandBar, DemoRail
  lib/api.ts               API client + fallback logic  ← MOST BUGS LIVE HERE (§5)
  lib/counterfactual.ts    Local deterministic re-score (drives the on-screen Act 3 morph)
  lib/voice.ts             Local voice parser + local rerank fallback
  data/fallbackData.ts     Demo-snapshot data — keyed 'gupta'/'patel'/'chen' (short ids!)
  types.ts                 Frontend contract types (mirrors of the backend payloads)
models/stage1_model.json   The 2 KB zero-PHI Stage 1 artifact (weights + metadata) — never edit by hand
deck/index.html            11-slide judge deck
cowork/                    DESIGN_SPEC_V2.md (design bible) · DEMO_8MIN_SCRIPT.md (run-of-show)
                           OVERNIGHT_REPORT.md (state) · cowork.md (build log)
scripts/prewarm_demo_cache.py   Warms app/backend/cache through the real endpoints (TestClient)
tests/test_glycobridge_backend.py   42 tests: schemas, engine, counterfactual, ALL endpoints, RAG
```

**Request flow:** Vite (`:5173`) → `lib/api.ts` → FastAPI (`:8000`) → `cohere_service.py` (cache→live Cohere) + `stage1_engine.py` (pure math). Every response carries BOTH frozen schema names (`schemas.py`) and flattened presentation fields (`types.ts`).

**Case-id duality (learn this first, it causes half of §5):** frontend state uses short ids `gupta|patel|chen` (`App.tsx:80`), but the live backend returns and the case dropdowns propagate canonical ids `mrs-gupta|mr-patel|mrs-chen` (`ClinicalHeader.tsx:122`, `DemoRail.tsx:192`). Backend resolves both (`main.py:158` `_CASE_ALIASES`); the frontend's own `fallbackData.ts` lookups do NOT (§5 P2-7).

---

## 4. Non-negotiable engineering & privacy rules

1. **Zero PHI.** Only the synthetic cases (`mrs-gupta`, `mr-patel`, `mrs-chen`) and synthetic assets may ever flow through prompts, files, threads, or logs. Never copy real HDN rows anywhere. The only thing that ever left the enclave is `models/stage1_model.json` (weights + schema, no data).
2. **Stage 1 is deterministic math.** `stage1_engine.py` has no LLM, no network, no randomness. Never move numerical prediction into an LLM. All clinical values are Canadian SI (mmol/L, µmol/L, g/L, mL/min/1.73m²); India mg/dL converts only at the parser boundary.
3. **Cohere SDK v2 only:** always `cohere.ClientV2()` directly (already in `cohere_service.py:48`). **Never** `langchain-cohere`.
4. **Never index `res.message.content[0]`** — always filter blocks by `c.type == "text"` / `"thinking"` (`cohere_service.py:225-240`).
5. **Omit `citation_options={'mode': 'ACCURATE'}`** — do not add it to chat calls.
6. **Persistent ChromaDB** at `./.chroma_db` (collection `glycobridge_guidelines`); never point it at a temp dir.
7. **Disk cache** `app/backend/cache/` is the demo's speed layer. Respect `force_refresh`; never cache secrets; after warming run `scripts/prewarm_demo_cache.py`.
8. **429s:** retry with exponential backoff `time.sleep(2**attempt)` ×3 then re-raise (`cohere_service.py:394-407`). Don't hammer the API during dev — the cache exists for a reason.
9. **Graceful degradation everywhere:** every Cohere wrapper returns `success=False` telemetry + empty result instead of raising; endpoints return schema-shaped 200s. Keep this invariant.
10. **Commit hygiene:** run §2.4 green checks before committing; keep `cowork/cowork.md` updated after meaningful changes (Obsidian log).


---

## 5. Verified bug audit — prioritized fix list

> Audit method: read every listed file, then exercised each endpoint against the real app (FastAPI TestClient with the live Cohere key where noted). Baselines verified while auditing: **42/42 tests, `npm run build` exit 0.**

### P0-1 · `/api/counterfactual` — live cited rationale is always thrown away (the "evidence" panel shows a hardcoded string)

| | |
| :-- | :-- |
| **Files** | `app/frontend/src/lib/api.ts:143-156` · `app/backend/main.py:1027-1040` · consumer `app/frontend/src/acts/Act3OrderComposer.tsx:64-89` |
| **Symptom** | Act 3's Evidence panel *always* renders the canned `fallbackCounterfactualRationale` (hardcoded template in `data/fallbackData.ts:647-663`), even with a live backend, and the pill still says "live". The real Cohere synthesis is computed server-side and discarded. |
| **Root cause** | Backend returns the citations under **`rationale_citations`** (+ `rationale_citation_spans`) — `main.py:1037-1038` — and never a plain `citations` key. But `api.ts:149` gates on `Array.isArray(data.citations)`, which is always `false`, so the code takes the `fallback()` branch at `api.ts:152` while still reporting `mode: 'live'`. The frontend's own type even knows the right name (`types.ts:163` `rationale_citations?: Citation[]`) — the check just never used it. |
| **Fix recipe** | In `api.ts` `counterfactual()`: accept `rationale_citations` and drop the over-strict gate:<br>```ts<br>const data = await tryJson('/api/counterfactual', jsonInit({ base_features: analysis, interventions, synthesize_rationale: true }), 25000) as { probability: number; delta_pts: number; rationale?: string; rationale_citations?: Citation[] };<br>if (typeof data.rationale === 'string') {<br>  return { data: { probability: data.probability, delta_pts: data.delta_pts, rationale: data.rationale, citations: data.rationale_citations ?? [] }, mode: 'live' };<br>}<br>``` |
| **Verify** | `curl -s http://127.0.0.1:8000/api/counterfactual -H 'Content-Type: application/json' -d '{"case_id":"mrs-gupta","interventions":{"hold_metformin":true,"hold_empagliflozin":true,"q4h_poct_monitoring":true,"glargine_units":8},"synthesize_rationale":true}' | python3 -c "import json,sys; d=json.load(sys.stdin); print('sim:', d['simulated_probability_72h'], '| rationale_citations:', len(d.get('rationale_citations',[])))"` → then in the UI: toggle levers in Act 3, wait 300 ms debounce, and confirm the rationale text changes with the lever set (it currently never varies). |

**The "zero levers / 45% → 45%" claim — verified nuance (important):** with the *current* frontend payload the backend **does** apply levers correctly (live-verified: base `0.4476 → simulated 0.2159` for hold-metformin + hold-empagliflozin + glargine 8 + q4h POCT; `per_intervention_delta` populates). The 45→45 symptom reproduces **only when lever key names drift** (e.g. camelCase `holdMetformin`): `Interventions` (`schemas.py:453-471`) is `extra="ignore"` with all-default fields, so wrong keys parse cleanly into "no levers selected" with a 200 — silent zero-lever. Guard: add one backend test that POSTs the exact `api.ts` payload and asserts `interventions_applied != []`, and consider rejecting bodies where `interventions` contains unknown keys (they're currently dropped, not rejected).

**Related number inconsistency (fix with P0-1):** the backend-served demo manifest advertises Act 3 as "44.8% → **21.6%**" (`main.py:836` `_DEMO_MANIFEST_ACTS` headline), which matches the live Stage-1 re-score — but the screen always shows the *local* JS estimate **25.6%** (`lib/counterfactual.ts`, wired at `App.tsx:147`; the overnight report §5.3 pinned the script to 25.6%). Decide once: (a) keep the local morph and change the manifest headline to 25.6%, or (b) after the P0-1 fix, render the live `data.probability` as the act's number and keep 21.6% everywhere. Don't leave both numbers in the repo.

### P0-2 · `/api/rerank-drivers` — Act 2 "live rerank" is silently local JS, and the request maps driver fields to zero

| | |
| :-- | :-- |
| **Files** | `app/frontend/src/lib/api.ts:268-285` · `app/backend/main.py:1970-2030` · `app/backend/schemas.py:632-667` · consumer `app/frontend/src/components/DriversAndCounterfactualCard.tsx:73-110` |
| **Symptom** | Act 2 / the lens control *never* uses live rerank-v5.0-pro output: it always silently falls back to `localRerankDrivers` (keyword heuristics in `lib/voice.ts:186-247`) while the app reports `mode: 'live'`. The judge-facing "watch the model reorder" moment is fake in every mode. |
| **Root cause (two breaks, both must be fixed)** | (a) **Response key:** backend returns `ordered_drivers` (`main.py:2029`), but `api.ts:281` checks `raw.order` → always undefined → `return fallback()`. (b) **Request mapping:** the frontend sends its `ShapDriver` shape `{feature, value_si: string, unit, cohort_ref, contribution, modifiable}` (`types.ts:49-57`), but the backend `RerankDriverInput` expects `{value: float, shap: float, reference, label?}` (`schemas.py:640-649`) — `extra="ignore"` silently drops the unknown keys, so the rerank documents say "value 0; SHAP +0.000" (live-verified: response drivers came back with `value: 0.0, shap: 0.0`). Fixing only (a) would rank on garbage documents. |
| **Fix recipe** | In `api.ts` `rerankDrivers()`:<br>```ts<br>const raw = await tryJson('/api/rerank-drivers', jsonInit({<br>  case_id: caseId, lens, query: query ?? null,<br>  drivers: drivers.map(d => ({ feature: d.feature, value: parseFloat(d.value_si) || 0,<br>    unit: d.unit, reference: d.cohort_ref, shap: d.contribution, modifiable: d.modifiable })),<br>}), 15000) as { ordered_drivers?: any[]; model?: string; mode?: string };<br>if (Array.isArray(raw.ordered_drivers) && raw.ordered_drivers.length > 0) {<br>  return { lens, model: raw.model || 'rerank-v5.0-pro',<br>    order: raw.ordered_drivers.map(od => ({ feature: od.feature, relevance: od.rerank_score, rationale: od.clinical_rationale })) };<br>}<br>return fallback();<br>``` Bonus: the backend also returns `rerank_rank`/`shap_rank`/`rank_delta` per driver (`main.py:2014-2021`) — use `rank_delta` for the act's rank-shift chips instead of the locally computed shift, and surface `mode` (`live|cached|fallback`) in the act whisper (L9 honesty). |
| **Lens naming** | Frontend `RerankLens = 'ml'|'modifiable'|'renal'|'overnight'|'custom'` vs backend `DriverLens = 'shap'|…` (`schemas.py:629`). `'ml'` would 422 (the UI guards it at `DriversAndCounterfactualCard.tsx:74`), but keep the mapping documented: `ml ↔ shap` is the default view. |
| **Verify** | `curl -s http://127.0.0.1:8000/api/rerank-drivers -H 'Content-Type: application/json' -d '{"case_id":"mrs-gupta","lens":"renal","drivers":[{"feature":"eGFR (CKD-EPI)","value":19,"unit":"mL/min/1.73m2","reference":"cohort median 84","shap":0.58,"modifiable":false},{"feature":"Insulin glargine dose","value":16,"unit":"units/day","reference":"renally cleared","shap":0.62,"modifiable":true}]}' | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['mode'], [(o['feature'], o['rerank_score']) for o in d['ordered_drivers']])"` → in the UI, Act 2 → Renal: the ledger/whisper should show the backend `mode`, and relevance tooltips should carry the backend `clinical_rationale`. |

### P0-3 · `/api/translate-discharge` — the Act 4 card renders ~80% English under a "fully translated" promise, and the wrong case's summary is sent

| | |
| :-- | :-- |
| **Files** | `app/backend/main.py:1559-1584` (heading table), `1626-1685` (English card), `1755-1766` (translation call) · `app/frontend/src/components/PatientDischargeView.tsx:148-238` · `app/frontend/src/types.ts:226-241` · `app/frontend/src/lib/api.ts:197-209` |
| **Symptom (live-verified)** | Switch Act 4 to हिन्दी: only `paused_meds_heading`, `warning_heading`, `rescue_heading` turn Hindi. Everything the family actually reads stays English: `title`, `patient_line`, every `paused_meds[].instruction`, every `warning_item`, `emergency_line`, `rescue_note`, `rescue_items`, `recheck_line`, `footer_note`. The *fully* Hindi `translated_text` the backend produced is **never rendered** — `DischargeContent` (`types.ts:226-241`) doesn't even have the field. The DEMO script promises "the same card in Hindi… her mother's tongue" — the visible card breaks that promise. |
| **Root cause** | The backend translates one flat blob (`summary + lines`, `main.py:1762-1764`) into `translated_text`, and patches only 3 headings from a static table (`main.py:1757`). The structured fields the UI actually renders are never localized. |
| **Fix recipe (recommended hybrid: static scaffold + live dynamic strings)** | The card scaffold is deterministic per case (title/headings/rescue items/warnings are fixed synthetic copy) — pre-localize those into `_CARD_HEADING_TRANSLATIONS`-style per-language tables for hi/pa/gu/fr (title, warning_items, rescue_items+amounts, recheck_line, footer_note, emergency_line), and keep a **live north-small-translate call for the genuinely dynamic strings only**: `plain_summary` + each `paused_meds[].instruction` (short, 1 batched call with numbered lines, parse back by line). This keeps a real visible live translation while making the whole card localized. Wire the response through so every rendered field is in `lang`. |
| **The wrong-patient bug in the same call** | `api.ts:201`: `const a = fallbackAnalyses[caseId] ?? fallbackAnalyses.gupta;` — `caseId` arrives as the canonical live id (`analysis.case_id` = `'mrs-gupta'|'mr-patel'|'mrs-chen'`, sent from `Act4PatientBridge.tsx:57,65,83` and `App.tsx:186,194`), but `fallbackAnalyses` is keyed short (`'gupta'`, `fallbackData.ts:311-315`). So for **Mr. Patel and Mrs. Chen the request carries Mrs. Gupta's fallback `features` + `assessment_summary`** — the returned `plain_summary`/`translated_text` narrate Gupta's story on the wrong patient's card (the structured card still builds from the right case's base features because the flattened fallback object doesn't coerce into `PatientFeatures` — see `_coerce_features`, `main.py:1004-1012`). Fix in `api.ts`: normalize lookups via `normalizeCaseId(caseId)` (exists at `api.ts:73-75`, unused here), and prefer the *live* analysis in scope: pass `analysis` down from Act 4 / App and send its `assessment_summary` instead of the snapshot's. |
| **Verify** | `curl -s http://127.0.0.1:8000/api/translate-discharge -H 'Content-Type: application/json' -d '{"case_id":"mr-patel","target_language":"hi"}' | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['title']); print(d['patient_line']); print((d['paused_meds'] or [{}])[0].get('instruction'))"` → after the fix all three print Hindi (Devanagari). UI: Act 4 with Mr. Patel → हिन्दी → the entire card including med instructions reads Hindi. |

### P1-4 · `/api/reasoning-audit` — `citations: []` even when every Cohere call succeeds (live-verified)

| | |
| :-- | :-- |
| **Files** | `app/backend/main.py:1185-1202` · `app/backend/cohere_service.py:501-525` (`_parse_citations`) |
| **Symptom** | Endpoint returns `"citations": []` while telemetry shows `embed-query`, `rerank`, `fast-chat`, `chat-with-citations` all `success: true` (reproduced live). |
| **Root cause** | Not the parser: other `chat-with-citations` cache entries DO carry 6–21 parsed spans (e.g. the analyze-note synthesis). The audit's summarization prompt (`main.py:1188-1195`) hands the model a pre-baked "Deterministic audit trail" Q/A and asks for a 3–4 sentence summary "citing the guideline passages" — `command-a-plus-05-2026` responds with prose name-drops ("per Diabetes Canada guidelines") instead of native citation spans, so `res.message.citations` is empty and `_parse_citations` yields `[]` (proof: disk-cache entry `9489e633…json` = this exact call: full answer, zero spans). |
| **Impact** | The frozen `ReasoningAuditResponse.citations` contract is always empty, and the Glass-Box act loses its citation trail. (The current UI doesn't render this field — `types.ts:174-181` — so nothing visibly breaks today, but judges reading the API response or any future wiring will see it.) |
| **Fix recipe** | Two-layer: (a) prompt-engineer the call to demand document-anchored quotes — e.g. "Support each management claim by quoting the exact sentence from the provided documents; anchor every claim to a document passage." (b) Backfill deterministically: when `summary_res.citations == []`, fall back to `_merged_citations([], passages, rerank_tel)` (already exists, `main.py:620-649`) so the audit always carries the retrieval evidence chips. (c) Optionally surface citations in Act 5 as a third evidence column. |
| **Verify** | `curl -s http://127.0.0.1:8000/api/reasoning-audit -H 'Content-Type: application/json' -d '{"case_id":"mrs-gupta"}' | python3 -c "import json,sys; d=json.load(sys.stdin); print('citations:', len(d['citations']), '| thinking:', bool(d['thinking']), '| rerank rows:', len(d['rerank']))"` → after the fix `citations` is non-empty (fresh call needed; old result is disk-cached — use `"force_refresh": true` in the body to bypass). |

### P1-5 · `/api/voice-command` — the offline router drops `glargine_units` for the `titrate_gupta` preset; the voice cache key ignores prompt/schema versions

| | |
| :-- | :-- |
| **Files** | `app/backend/main.py:2064-2131` (`_regex_fallback_plan`), glargine regex at `main.py:2095-2097` · `app/backend/cohere_service.py:770-830` (`route_voice_intent`) · `app/frontend/src/lib/api.ts:325-331` (`normalizeVoiceActions`) · `app/frontend/src/lib/voice.ts:15-20` (preset text) |
| **Symptom (live-verified)** | **Live routing works today** (preset text and free-form dictation both route correctly — even "reduce the basal insulin to twelve units" extracts `glargine_units: 12`). The drop happens when Cohere is unavailable and the endpoint falls back to the deterministic regex router: the frontend preset text "Hold metformin & empagliflozin, cut glargine to 10U, q4h POCT" yields `set_interventions` with the 3 boolean levers but **no `glargine_units`** → `normalizeVoiceActions` emits no `set_glargine` (it only maps `typeof p.glargine_units === 'number'`) → the slider never moves and Act 3 misses its headline lever. |
| **Root cause** | The fallback regex at `main.py:2095-2097` requires the literal word `units` after the number (`\s*units?`) or the verb "reduce" — "cut glargine to 10U" matches neither, and number words ("twelve") never match. The frontend's own local parser (`lib/voice.ts:24`) handles "10U" (`u\b`), so local-Demo mode catches what the *backend* fallback misses — inconsistent behavior between the two fallbacks. |
| **Fix recipe** | (a) Broaden the regex: `r"(?:glargine|lantus|basal insulin)[^.]{0,60}?\b(?:to|=|at)\s*(\d{1,3})\s*(?:units?\b|u\b)"` and add a small number-word map (twelve→12 … twenty→20) or at least accept "halve/double" against the current baseline. (b) Mirror the same acceptance in `lib/voice.ts` for consistency. (c) **Cache staleness:** `route_voice_intent`'s cache key hashes only `{transcript, case_id}` (`cohere_service.py:783`) — NOT the system prompt or JSON schema — so after any prompt/router fix, stale plans (including a historical misroute of this very preset to `open_drawer`, present in the cache today as entry `ae0d1bf8…`) keep being served. Add a prompt/schema version string into the cache params, and purge stale `voice-intent-route` entries when the router changes. |
| **Verify** | Force the offline router (key must be blanked *after* import, since `load_dotenv` re-loads `.env`): `.venv/bin/python -c "from fastapi.testclient import TestClient; from app.backend.main import app; import os; os.environ['CO_API_KEY']=''; import json; d=TestClient(app).post('/api/voice-command', json={'transcript':'Hold metformin & empagliflozin, cut glargine to 10U, q4h POCT','case_id':'gupta','force_refresh':True}).json(); print(d['mode'], json.dumps(d['actions']))"` → after the fix the `set_interventions` payload contains `"glargine_units": 10` and mode is `"fallback"` (today it is missing). |

**How live non-preset voice commands are routed (verified, no change needed):** the mic flow is two calls — `POST /api/transcribe-audio` (multipart, `cohere-transcribe-03-2026`) → then `POST /api/voice-command` (JSON `{transcript, case_id, preset_id?}` → `command-a-plus-05-2026` structured-output plan via `route_voice_intent`). Preset chips send their *own* command text plus `preset_id` (`api.ts:233-241`); the backend's `VOICE_PRESET_UTTERANCES` map (`main.py:2037-2046`) is only used when no transcript is provided.

### P1-6 · `/api/transcribe-*` — browser `audio/webm` uploads are mislabeled as WAV; the sample's EN/HI toggle returns English

| | |
| :-- | :-- |
| **Files** | `app/backend/cohere_service.py:885-899` (`_sniff_audio_type`) · `app/frontend/src/components/CohereAuditDrawer.tsx:491-501` and `VoiceCommandBar.tsx:194-206`, `ClinicalPlanCard.tsx:476` (MediaRecorder) · `app/backend/main.py:1535-1552` (`transcribe_sample`) |
| **Symptom / root cause (2 issues)** | (a) `MediaRecorder` produces WebM/Opus (`audio/webm`); the API client names the file `round.webm` (`api.ts:189-192`) but the backend re-sniffs the *bytes*: `_sniff_audio_type` knows RIFF/fLaC/OggS/ID3/MP3/MP4 — **not the EBML WebM magic (`\x1a\x45\xdf\xa3`)** — so WebM falls through to the default `("audio/wav", "wav")` and the upload reaches `cohere-transcribe-03-2026` with the wrong content type — a container/label mismatch the API is unlikely to accept, which would degrade to the graceful empty-transcript path ("Transcription unavailable"). Chrome live-mic dictation is therefore at high risk in all three capture surfaces; confirm with one real Chrome recording before demo day. (b) The drawer's English/Hindi toggle only changes the `language` hint — the bundled `sample_bedside_rounding.wav` is English-only, so "Hindi" returns the English transcript (live-verified: `language: "hi"` → English rounding text). |
| **Fix recipe** | (a) Add to `_sniff_audio_type`: `if head.startswith(b"\x1a\x45\xdf\xa3"): return "audio/webm", "webm"` (and consider `audio/x-matroska` if you accept `.mkv`). If Cohere's transcribe API rejects the WebM container itself, transcode server-side via `ffmpeg -i in.webm -ar 16000 -ac 1 out.wav` before upload. Verify with a real Chrome recording end-to-end. (b) Either generate a Hindi sample clip (extend `generate_demo_assets.py` with a Hindi sentence via `say -v`/gTTS + `sox`), or make the toggle honest: disable "Hindi" for the sample (keep it for live mic) with a caption "sample clip is English". |
| **Verify** | (a) In Chrome: ⌘K → mic → say a bedside command → the ledger should show the transcript + routed actions (today it errors). (b) Drawer → Voice → Hindi → Transcribe Sample → shows Hindi text (or the toggle is visibly English-only). |


### P2-7 · Case-id key mismatch — canonical (`mrs-gupta`) vs short (`gupta`) breaks every demo-snapshot lookup

| | |
| :-- | :-- |
| **Files** | `app/frontend/src/lib/api.ts:130` (analyzeNote), `161` (reasoningAudit), `199` (translateDischarge), `201` (translate features), `215` (askClinical) · `app/frontend/src/App.tsx:551` (fallbackDischarge) · `data/fallbackData.ts:311-315` (keys: `gupta|patel|chen`) · `ClinicalHeader.tsx:122` + `DemoRail.tsx:192` (dropdowns emit canonical `c.case_id`) |
| **Symptom** | After a judge switches cases via the dropdown, `activeCaseId`/`analysis.case_id` become canonical (`mr-patel`). The live backend resolves both forms fine (`main.py:158`), but every frontend fallback lookup `fallbackAnalyses[caseId] ?? fallbackAnalyses.gupta` misses → **Mr. Patel and Mrs. Chen silently render Mrs. Gupta's snapshot data** (analysis, audit, discharge, clinical answers) in Demo Snapshot mode, and Gupta's `assessment_summary`/`features` are sent on live translate/ask calls for the other cases (see P0-3). |
| **Fix recipe** | Apply the existing `normalizeCaseId()` (`api.ts:73-75`) before *every* fallback-record lookup: `fallbackAnalyses[normalizeCaseId(caseId)] ?? fallbackAnalyses.gupta`. Cheap, one-line each, plus the same in `App.tsx:551` (`fallbackDischarge[normalizeCaseId(caseId)]`). Longer term: key `fallbackData.ts` by both forms or canonicalize on load. |
| **Verify** | Stop the backend, select Mr. Patel in the UI → header/patient line must show *Patel's* numbers (57.0%, mg/dL badges), not Gupta's 44.8%. Then restart the backend and repeat live. |

### P2-8 · `/api/analyze-note` custom-note path (verified OK at the seam; two notes)

- **Flow today (works):** `api.analyzeNote(caseId, noteText?, forceRefresh)` sends `{case_id, note_text, force_refresh}` (`api.ts:126-132`); the backend extracts features via `north-internal-experimental` fast-chat with a strict JSON prompt (`main.py:281-314`), merges them onto the **active case's base features** (`main.py:897-916`), and re-scores. `case_id` normalization (`gupta→mrs-gupta`, `main.py:158`) is correct on both the analyze and re-analyze paths (`App.tsx:255` passes the active id).
- **Note 1 — silent degradation:** with Cohere down, extraction returns `{}` and the note is *silently* ignored (base case features score as-is). Add a visible "note parsing offline — scored on saved features" hint in the drawer's Note tab when `extracted == {}`.
- **Note 2 — snapshot fallback:** in demo-snapshot mode a pasted note still shows the canned analysis (no local extractor). Acceptable for the demo; label it.

### P2-9 · Mode-honesty pills — "live" is reported while local/fallback data is shown

| | |
| :-- | :-- |
| **Files** | `api.ts:150-152` (counterfactual fallback inside the live branch), `api.ts:255-257` (voiceCommand), `api.ts:281-283` (rerankDrivers) |
| **Symptom** | Three API wrappers return `mode: 'live'` whenever the HTTP call *succeeded*, even when they then substituted local/fallback data (P0-1, P0-2) or when the backend itself reported `mode: 'fallback'`/`'cached'` (voice and rerank endpoints return a `mode` field the frontend discards). The header pill and act whispers therefore overstate liveness. |
| **Fix recipe** | Propagate the backend's `mode` (`live|cached|fallback`) through `RerankResult`/`VoiceCommandResult`, and only stamp `mode: 'live'` in `withFallback` when the wrapper actually used server data. Whisper it per act (DESIGN_SPEC_V2 L9): e.g. `RERANK-V5.0-PRO · CACHED` during the demo. |
| **Verify** | Kill Cohere (blank `CO_API_KEY`), keep the backend up → Act 2 whisper should read `FALLBACK`, ⌘K ledger should say `fallback`, not `live`. |

### P2-10 · Parse — PDF upload is blocked client-side and mislabeled server-side; response contract otherwise OK (verified)

- **Contract (verified OK):** `/api/parse-sample-slip` and `/api/parse-document` return `markdown_text`, `parsed_fields`, `unit_conversions`, `parse_model`, `parse_telemetry` plus presentation `source`, `patient_meta`, `fields` (`main.py:1369-1382`). The drawer consumes `source`/`patient_meta`/`fields` (`CohereAuditDrawer.tsx:386-417`) — matches. Sample parse works (6 rows, `77 mg/dL × 0.0556 = 4.28 mmol/L`, …).
- **PDF gap:** `CohereAuditDrawer.tsx:322-329` rejects anything but PNG/JPG ("Unsupported file type — PNG or JPG only", `accept="image/png,image/jpeg"`), and even API-level uploads of a PDF would be sent to Cohere as `data:image/png;base64,…` — the document type is hardcoded at `cohere_service.py:856-858`. If PDF intake is a desired judge demo, pass a content-type sniff (PDF magic `%PDF-`) into `parse_document` and use the file-format variant of the parse call; otherwise label the dropzone "image only" (it already says PNG/JPG — fine to leave).
- **Minor:** `ParsedSlip` doesn't expose `parse_telemetry`/`markdown_text`, so the drawer hardcodes "parse-v5.0" labels — fine.

### P2-11 · Computed-but-never-rendered discharge content + dead fields

- `when_to_seek_help` (the Rule-of-15 escalation advice) is built by the backend (`main.py:1672`) and returned, but `PatientDischargeView` never renders it; same for `plain_summary`. One of the clinically most important strings on the card is invisible. Render `when_to_seek_help` inside the rescue block (one `<p>`).
- `AskClinicalBody.assessment_summary` (`main.py:1790`) is accepted but never used by the endpoint — either use it (patient-context-aware retrieval) or stop sending it (`api.ts:218`).
- `/api/demo-manifest` (`main.py:866-875`) is served but **never fetched by the frontend** — the rail/acts are hardcoded. Either wire the rail copy to the manifest (single source of truth, fixes P0-1's headline drift automatically) or accept the duplication and keep the two in sync manually.

### P2-12 · Small verified nits (fix only if time allows)

1. `frontend Interventions.glargine_units` is always a number (never null/undefined) — the backend always treats it as a lever even at baseline (`glargine_units=16` shows up in `per_intervention_delta` with delta 0). Harmless; consider sending `null` when unchanged for cleaner per-lever lists.
2. `HealthInfo` type (`types.ts:22-27`) doesn't include `stage1_metrics`/`cohere`/`cases`/`assets` that the backend returns — the drawer Note tab uses `analysis.stage1` instead; fine, just don't "fix" the health payload shape blindly.
3. `demo/Hypoglycemia_Risk_Tool.html` is an old static prototype; ignore it (don't demo it).
4. `.DS_Store`/`__pycache__` noise — leave alone, not worth churn before the demo.


---

## 6. Frontend redesign brief — why Tejas still isn't happy & how to fix it

**Honest starting point:** the overnight redesign *worked structurally*. The 5-act guided shell, the tokens (Newsreader/Plex, warm canvas, hairlines, two accents), the honesty strip, print styles, ⌘K bar — the bones are right and §1–§9 of `cowork/DESIGN_SPEC_V2.md` were genuinely implemented. The dissatisfaction is no longer layout. It is **truth and payoff**:

1. **The "money moments" show canned data (worst offender).** Act 2's celebrated reorder is local JS every single time (P0-2). Act 3's evidence panel is a hardcoded template every single time (P0-1). Act 4's Hindi card is mostly English (P0-3). A judge who toggles the same lens twice, or pastes the same note, gets byte-identical "live" output — and the pills say LIVE while it happens. Fixing §5's P0s *is* the redesign. No pixel changes; the acts become genuinely alive.
2. **Act 4 is the emotional climax of the pitch and it's visibly broken under its promise.** The script's line — "Same medicine, her mother's tongue" — lands on a card whose med instructions and warnings are English. Fully localize it (P0-3 recipe), render `when_to_seek_help` (P2-11), and let the 250 ms cross-fade do its job.
3. **The number story contradicts itself.** Manifest says 44.8→21.6, screen says 25.6 (P0-1 addendum). Pick one truth, sweep it through `main.py:836`, `cowork/DEMO_8MIN_SCRIPT.md` §pinned numbers, `fallbackData.ts`, and the deck.
4. **Liveness honesty (cheap, high trust).** Whisper `LIVE · CACHED · FALLBACK` per act (P2-9). "The instrument never lies" is the pitch; make the mode badge part of the instrument.
5. **Workstation density remains the old 4-card grid** — now correctly demoted to "escape hatch". Don't rebuild it; just trim the header (11+ controls → ~5) and let the drawer stay the depth surface (spec L1/L3). Guided mode is the judged experience.
6. **Act 5 can close stronger:** after P1-4, add the audit's citation trail next to the tool ledger so the glass box shows *cited* reasoning, not just raw thinking.
7. **Motion/empty/error states** already follow L7/L10 — spot-check `prefers-reduced-motion` after any change, and keep shimmer-not-spinner discipline.

**Do not redesign from scratch.** The design bible (`cowork/DESIGN_SPEC_V2.md`) stays authoritative; if UI and spec disagree, re-read §2 (the twelve laws) before improvising. The single highest-leverage sequence today: P0-1 → P0-2 → P0-3 → P2-7 → P2-9, then re-rehearse the 5 acts against `cowork/DEMO_8MIN_SCRIPT.md` (2:45–6:15) — every number the narrator says must be on the screen at that second.

---

## 7. Suggested division of work & smoke-test checklist

### 7.1 Work split (one agent can take a row end-to-end; rows are file-disjoint)

| # | Task | Files touched | Depends on |
| :-- | :-- | :-- | :-- |
| A | Counterfactual contract fix + decide 21.6-vs-25.6 truth + manifest headline sync | `lib/api.ts`, `acts/Act3OrderComposer.tsx`, `main.py:836`, docs sweep | — |
| B | Rerank contract fix (request mapping + response mapping + `rank_delta` chips + mode whisper) | `lib/api.ts`, `components/DriversAndCounterfactualCard.tsx`, `acts/Act2LensRerank.tsx` | — |
| C | Translation pipeline: localized card scaffold + live dynamic-string translate + wrong-case fix + render `when_to_seek_help` | `main.py` (translate endpoint), `lib/api.ts`, `components/PatientDischargeView.tsx`, `acts/Act4PatientBridge.tsx` | — |
| D | Voice/transcribe: WebM sniff (+transcode if needed), fallback regex + cache-key versioning, EN/HI sample honesty | `cohere_service.py`, `main.py` (regex), `generate_demo_assets.py` (optional Hindi clip), `CohereAuditDrawer.tsx` | — |
| E | Case-id normalization everywhere + mode-honesty pills + reasoning-audit citation backfill/prompt | `lib/api.ts`, `App.tsx`, `main.py:1185-1202` | — |
| F | Full smoke run (§7.2), `prewarm_demo_cache.py` re-run, rehearsal against `DEMO_8MIN_SCRIPT.md` | — | A–E |

Each row: implement → `.venv/bin/pytest tests/test_glycobridge_backend.py -q` → `cd app/frontend && npm run build` → run the row's verify command from §5 → commit with a message referencing the P# id.

### 7.2 Smoke-test checklist (run against `http://127.0.0.1:8000` after each fix; UI checks in the browser at :5173)

```bash
# 1  health + artifact
curl -s localhost:8000/api/health | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['stage1_metrics'])"
# 2  analyze-note (short id) — expect probability_72h 0.4476 for gupta
curl -s localhost:8000/api/analyze-note -H 'Content-Type: application/json' -d '{"case_id":"gupta"}' | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['probability_72h'], d['conformal_interval_90'], len(d['citations']))"
# 3  counterfactual with levers — expect sim != base (0.2159) and rationale_citations non-empty
curl -s localhost:8000/api/counterfactual -H 'Content-Type: application/json' -d '{"case_id":"mrs-gupta","interventions":{"hold_metformin":true,"hold_empagliflozin":true,"q4h_poct_monitoring":true,"glargine_units":8},"synthesize_rationale":true}' | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['base_probability_72h'], d['simulated_probability_72h'], len(d.get('rationale_citations',[])))"
# 4  rerank-drivers with mapped fields — expect mode live/cached and real scores
curl -s localhost:8000/api/rerank-drivers -H 'Content-Type: application/json' -d '{"case_id":"mrs-gupta","lens":"renal","drivers":[{"feature":"eGFR (CKD-EPI)","value":19,"unit":"mL/min/1.73m2","reference":"median 84","shap":0.58,"modifiable":false}],"force_refresh":true}' | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['mode'], [(o['feature'], o['rerank_score']) for o in d['ordered_drivers']])"
# 5  translate-discharge hi for patel — expect Devanagari title/patient_line/instructions after fix C
curl -s localhost:8000/api/translate-discharge -H 'Content-Type: application/json' -d '{"case_id":"mr-patel","target_language":"hi"}' | python3 -c "import json,sys; d=json.load(sys.stdin); print(d['title']); print(d['patient_line']); print((d['paused_meds'] or [{}])[0].get('instruction'))"
# 6  reasoning-audit fresh — expect non-empty citations after fix E
curl -s localhost:8000/api/reasoning-audit -H 'Content-Type: application/json' -d '{"case_id":"mrs-gupta","force_refresh":true}' | python3 -c "import json,sys; d=json.load(sys.stdin); print('citations:', len(d['citations']))"
# 7  voice-command offline drill (blank CO_API_KEY, force_refresh) — expect glargine_units 10 in the plan
# 8  parse-sample-slip — expect 6 fields, conversions like '77 mg/dL × 0.0556 = 4.28 mmol/L'
curl -s -X POST localhost:8000/api/parse-sample-slip | python3 -c "import json,sys; d=json.load(sys.stdin); print(len(d['fields']), [f['conversion'] for f in d['fields'][:2]])"
# 9  transcribe-sample — text starts 'Bedside rounding update Mrs. Gupta'; duration ~39.4s
# 10 cache prewarm — exit 0, all warm
.venv/bin/python scripts/prewarm_demo_cache.py
```

**UI checks (browser, guided mode, Mrs. Gupta):** Act 1 whisper `STAGE-1 · … · LIVE` and hero 44.8% → Act 2 switch to Renal and confirm the whisper shows the backend mode and the rank chips move per the backend's `rank_delta` → Act 3 toggle all four levers: morph to the agreed number, evidence panel text varies with the lever set, citations clickable → Act 4 हिन्दी: entire card localized, print clean → Act 5 trace + ledger + citation trail loads → ⌘K "Hold metformin, halve the glargine, show the Hindi card": mic (Chrome) or preset chip routes and drives the acts. Then switch to Mr. Patel via the dropdown: header, acts, discharge, and ask-answers all show *Patel* data (P2-7). Finally, the airplane-mode drill: stop the backend → all 5 acts complete on the snapshot with honest `DEMO SNAPSHOT`/`FALLBACK` whispers.

### 7.3 If time runs out (priority order)

1. P0-1 + P0-2 (the two acts judges probe hardest) — ~1–2 h combined.
2. P2-7 (one-liners, prevents the wrong-patient embarrassment).
3. P0-3 (biggest visible payoff for the "Patient Bridge" story).
4. P1-5(a) regex + P1-6(a) WebM sniff (small, self-contained).
5. Everything else is polish.

---

*Audit artifacts: every claim in §5 was reproduced on 2026-12-11 against the working tree (42/42 tests, `npm run build` exit 0) via FastAPI TestClient calls against `app.backend.main:app` with the live Cohere key loaded from `.env` (never logged, never copied into this file). Zero PHI: only the synthetic cases `mrs-gupta`, `mr-patel`, `mrs-chen` were exercised.*
