---
title: GlycoBridge — 8-Minute Demo Run-of-Show + Judge Q&A
tags:
  - hackathon
  - demo
  - pitch
  - cowork
updated: 2026-12-11
status: rehearsal-ready
---

# GlycoBridge — 8:00 Demo Run-of-Show + Judge Q&A

> [!important] How to use this script
> This is the **choreography bible** for demo day. Every click is written so a non-author can run the show (`→ Click "Renal Clearance"`). Every spoken line is quotable as written. Numbers are pinned to the live pipeline (`models/stage1_model.json` + `app/backend/synthetic_cases.py`) — **never round, never improvise a number**. If this script and the screen disagree, the screen is a bug: stop and re-sync before showtime.

**Team roles (names TBD):**

| Role | Job | Owns |
| :--- | :--- | :--- |
| **Speaker 1** | Opener + closer | Slides 1–3, slide 11 |
| **Speaker 2** | ML + impact | Slides 4–5, slides 8–10 |
| **Speaker 3** | Demo driver | Keyboard/trackpad only — zero talking unless fallback |
| **Speaker 4** | Demo narrator | 2:45–6:15 voiceover (fallback: Speaker 3 narrates) |

**Master clock:**

| Clock | Segment | Speaker | On screen |
| :--- | :--- | :--- | :--- |
| `0:00–1:30` | Problem & Mrs. Gupta | S1 | Slides 1–3 |
| `1:30–2:45` | Stage 1 HDN ML & Zero-PHI | S2 | Slides 4–5 |
| `2:45–6:15` | **LIVE 5-act demo** | S3 drives · S4 narrates | localhost app, guided mode |
| `6:15–7:30` | Canada–India impact & architecture | S2 | Slides 8–10 |
| `7:30–8:00` | Close + invite questions | S1 | Slide 11 |

---

## Part 1 — Exact run-of-show

### Segment 1 · `0:00–1:30` — Problem & Mrs. Gupta — **Speaker 1, slides 1–3**

**On screen:** Slide 1 title (*"GlycoBridge — the glucose number that looks normal, and isn't"*), slide 2 the hidden-trap figure (`4.3` vs `8.1` with the `4.0 mmol/L` line), slide 3 the 03:00 ward.

| Clock | Speaker 1 — exact words | Clicks / screen |
| :--- | :--- | :--- |
| `0:00–0:20` | *"Mrs. Gupta is seventy-two. She comes in with heart failure, stage-four kidney disease, and diabetes. Her admission glucose is 4.3 millimoles per litre. Any standard triage board reads that as normal. Tonight, that reading is a trap."* | Slide 1 up. Stand still. Let the room settle. |
| `0:20–0:50` | *"Her HbA1c tells us her body lives at 8.1 millimoles — that's her personal set-point. Four-point-three divided by eight-point-one is a Stress Hyperglycemia Ratio of 0.53 — she is sitting **forty-seven percent below her own baseline**. Fixed thresholds can't see that. 4.3 is only 'normal' if you don't know who she is."* | `→ Advance to slide 2`. Point at the `4.0 mmol/L` hypoglycemia line drawn between the two numbers. |
| `0:50–1:15` | *"She's eaten poorly for three days, but she kept taking metformin, empagliflozin, and sixteen units of bedtime glargine — on kidneys clearing at an eGFR of nineteen. That combination is a delayed hypoglycemia engine, and it fires between 8 and 24 hours after admission."* | Same slide. Touch each med name as you say it. |
| `1:15–1:30` | *"So the real event lands at three in the morning, on a sleeping ward, as a rapid response. Our question was: can we see it at 6 p.m. — and hand the night shift the orders that prevent it?"* | `→ Advance to slide 3` (03:00 rapid-response frame). Hand off with eye contact to Speaker 2. |

**Cut line (if running late):** drop the third row (`0:50–1:15`) — the meds reappear in Act 3.

---

### Segment 2 · `1:30–2:45` — Stage 1 HDN ML & Zero-PHI — **Speaker 2, slides 4–5**

**On screen:** Slide 4 (Stage 1 metrics card), slide 5 (the literal `stage1_model.json` artifact — intercept, 20 named coefficients, conformal halfwidth).

| Clock | Speaker 2 — exact words | Clicks / screen |
| :--- | :--- | :--- |
| `1:30–1:50` | *"Stage 1 was trained where the data lives — inside the Health Data Nexus enclave — on five-thousand-one-hundred-ninety-two real Canadian general internal medicine stays, with five-fold grouped cross-validation so no patient ever leaks across folds."* | `→ Slide 4`. |
| `1:50–2:20` | *"The numbers, and we hold ourselves to all of them: cross-validated AUROC **0.726**, held-out validation **0.719**. Average precision **0.229** on a two-and-a-half percent event rate — roughly a seven-to-nine-fold lift over prevalence. But discrimination isn't the product — **calibration** is: Brier score **0.021**, expected calibration error **0.001**, and a split-conformal layer that guarantees 90% coverage and widens — or abstains — when the patient doesn't look like the training data."* | Numbers on slide 4 in Plex Mono. Tap each metric as named. |
| `2:20–2:45` | *"And here is the privacy architecture in one sentence: **only this leaves the enclave —** a two-kilobyte JSON of weights and a conformal halfwidth of 1.304. No patient row, no MRN, no date — ever. Everything you're about to see runs on synthetic teaching cases: Mrs. Gupta, Mr. Patel, Mrs. Chen. Zero PHI by construction, not by promise."* | `→ Slide 5` — show the actual JSON. Two beats of silence on the artifact. Then walk to the demo laptop. |

**Quotable (use if time allows, else cut):** *"A regulator can read our entire model in one screen. Try that with a neural net."*

---

### Segment 3 · `2:45–6:15` — LIVE 5-act demo (~3.5 min) — **Speaker 3 drives · Speaker 4 narrates**

**Starting state (verify at `2:44`):** guided mode, Act 1, case = **Mrs. Gupta**, whisper reads `STAGE-1 · HDN LINEAR · N=5,192 · LIVE`. Cache prewarmed (see checklist). Demo Snapshot ready as fallback.

#### Act 1 · Risk Reveal — `2:45–3:30`

| Clock | Speaker 3 — exact clicks | Speaker 4 — exact words | Contingency |
| :--- | :--- | :--- | :--- |
| `2:45–3:00` | Nothing — let the threshold line draw itself across `4.3 ↔ 8.1`. | *"Her glucose is 4.3. Looks fine — until you see her body lives at 8."* (pause two beats) | If the app didn't load: `→ Refresh` once; snapshot mode boots instantly. Say: *"You're seeing the cached clinical snapshot — every number you saw live, byte-identical."* |
| `3:00–3:15` | Gesture (no click) to hero `44.8%`, whisker `18–75%`, anchors `2.5% median` / `15% action`. | *"The calibrated model says forty-four-point-eight percent — an honest 90% conformal interval from 18 to 75. That's **eighteen times** the GIM median, triple the action threshold, 95th percentile of 5,192 Canadian stays. And the danger window is **tonight — 8 to 24 hours out**."* | If numbers differ from script (e.g. stale snapshot): do not narrate around it — refresh. If still wrong, keep talking only about the interval + ratio, land Act 2 on time. |
| `3:15–3:30` | `→ Click "Drop Indian lab slip — parse-v5.0"` → drop `app/backend/assets/sample_indian_lab_slip.png` → `→ Click "Run risk assessment"` (Patel loads: `76 mg/dL → 4.22 mmol/L`, `2.4 mg/dL → 212 µmol/L`) → `→ Click rail case switcher → "Mrs. Gupta"`. | *"A lab slip arrives from Mumbai — in mg/dL. Parse-v5.0 reads it, and GlycoBridge converts and shows its work: 76 over 18 — 4.22 millimoles. Same instrument, both countries' units. Now — back to her."* | If parse hangs >4 s: skip ahead, say *"the unit bridge runs the same way offline"* and move on. **Do not wait.** |

#### Act 2 · Clinical Lenses — `3:30–4:15`

| Clock | Speaker 3 — exact clicks | Speaker 4 — exact words | Contingency |
| :--- | :--- | :--- | :--- |
| `3:30–3:40` | `→ Click rail "2 · Lenses"` (or press `2`). Let SHAP Baseline list settle. | *"The model already ranks its own drivers — glucose nadir, eGFR, the SHR. But a clinician at 3 a.m. asks a different question."* | Fallback rerank is local & instant — same choreography works in snapshot mode. |
| `3:40–4:05` | `→ Click "Renal Clearance"`. Let rows glide (300 ms). Point at `Metformin (renal-cleared) — #6 → #1 ▲5`, `eGFR — #5 → #3 ▲2`, admission glucose sinking `#1 → #6 ▼5`. | *"Watch Cohere Rerank-v5.0-pro re-order the same evidence through a renal lens. Metformin — the kidney-cleared contraindication at eGFR 19 — climbs six-to-one. The renal insulin-clearance interaction holds number two. Same patient. Different question. Different order."* | If lens stalls: `→ Click "Renal Clearance"` once more (disk-cached, ~ms). Narrate through it: *"cached or live, the reordering is deterministic."* |
| `4:05–4:15` | Hover one row to flash a `rel 0.94` score. | *"Every rank carries its relevance score — progressive disclosure, not confetti."* | Skip hover if cursor misbehaves — the line stands alone. |

#### Act 3 · Bedside Orders — `4:15–5:15`  ⚠ the money act

| Clock | Speaker 3 — exact clicks | Speaker 4 — exact words | Contingency |
| :--- | :--- | :--- | :--- |
| `4:15–4:25` | `→ Click rail "3 · Orders"`. Hero strip reads `44.8%`. | *"Prediction without agency is decoration. Here are tonight's orders."* | Local re-score is deterministic TS (`lib/counterfactual.ts`) — **this act cannot fail live**; only the citations need the API. |
| `4:25–4:40` | `→ Toggle "Hold Metformin"`. Watch hero tick down. | *"Hold metformin — eGFR nineteen, contraindicated below thirty, lactate two-point-eight."* (`−3 pts`) | — |
| `4:40–4:55` | `→ Toggle "Hold Empagliflozin"`. | *"Hold the SGLT2 — sick day, poor intake, euglycemic DKA risk."* (`−5 pts`) | — |
| `4:55–5:10` | `→ Drag "Titrate Glargine" slider 16 U → 8 U`, then `→ Toggle "q4h POCT overnight monitoring"`. Watch the morph settle at **`25.6%`**, hazard curve sink, and the honesty strip: still above the `15%` line. | *"Halve the glargine — the single largest safe lever. Monitor every four hours. Watch the math: **44.8 falls to 25.6 — risk nearly halved.** And notice what we *don't* do: we don't round to zero. Even fully mitigated she stays above the line — the goal is a quieter night, not a fake zero. **The instrument never lies to look impressive.**"* | If slider sticks: type `8` into the dose field / press the `8 U` preset. The morph is client-side; it will render. |
| `5:10–5:15` | `→ Click evidence footnote "[1]"` (Diabetes Canada), flash `[3]` (RSSDI). | *"And every order is footnoted — Diabetes Canada and RSSDI, line by line, with relevance scores. Dual-guideline grounding, one screen."* | If rationale panel is thin (API down): point at the deterministic point costs instead — *"the arithmetic is on-device; the evidence is cached."* |

#### Act 4 · Patient Bridge — `5:15–5:45`

| Clock | Speaker 3 — exact clicks | Speaker 4 — exact words | Contingency |
| :--- | :--- | :--- | :--- |
| `5:15–5:30` | `→ Click rail "4 · Patient"` → card generates. Read one line aloud with the room. | *"Then the machine turns toward the family. 'Pause today: metformin — her kidneys are healing; it rests.' Fifteen grams of fast sugar, in the biggest type on the card. Plain words a family can use at the kitchen table."* | Cached translations exist for all 5 languages — this act is prewarmed. |
| `5:30–5:45` | `→ Click "हिन्दी"` (250 ms cross-fade) → `→ Click "ਪੰਜਾਬੀ"`. Hover the ink **Print** button. | *"One click — north-small-translate renders the same card in Hindi… in Punjabi… five languages. Same medicine, her mother's tongue. `44.8 to 25.6` was the machine's sentence. This card is its translation."* | If translate is slow: go straight English → ਪੰਜਾਬੀ (most likely warm); or skip to Act 5 on time — name it: *"five languages, same card."* |

#### Act 5 · Glass Box — `5:45–6:15`

| Clock | Speaker 3 — exact clicks | Speaker 4 — exact words | Contingency |
| :--- | :--- | :--- | :--- |
| `5:45–6:00` | `→ Click rail "5 · Glass Box"`. Let the trace, ledger (`stage1_predict 12 ms · guideline_retrieve 380 ms · synthesize_plan 1,240 ms · translate_card 960 ms`), and roster settle. | *"No mystery anywhere. The thinking trace, verbatim. The tool-call ledger with real latencies. Seven Cohere models — each with exactly one job: **north-internal-experimental thinks, Command-A synthesizes, embed retrieves, rerank orders, Parse reads slips, Transcribe hears, Translate speaks** — and our 2 KB Stage 1 weights do the score. Calibration strip at the bottom: 5,192 stays, AUROC 0.726, ECE 0.001."* | Ledger numbers vary run-to-run — narrate the roster line regardless; never read a latency aloud if it's >2 s, just skip it. |
| `6:00–6:15` | `→ Press ⌘K` → `→ Click the mic` → speak: **"Hold metformin, halve the glargine, show the Hindi card."** → let transcribe-03-2026 → command-a-plus-05-2026 route and drive the acts. → `→ Click rail, back toward Act 1` as Speaker 2 resumes. | *"And it listens. One bedside sentence — transcribe hears it, Command-A routes it — holds, titration, translation — executed."* | Room mics fail: use the ⌘K preset chip `titrate_gupta` (prewarmed cache). Say: *"every voice route is also one tap."* |

**On the dot at `6:15`:** S3 closes laptop angle; S2 is already advancing to slide 8. **Optional beat (only if ahead of time, ≤10 s, Act 1):** switch rail case → Mrs. Chen, same layout renders `2.5%` in calm ink: *"Same instrument, quiet night."* Then back to Gupta.

---

### Segment 4 · `6:15–7:30` — Canada–India impact & architecture — **Speaker 2, slides 8–10**

**On screen:** Slide 8 (two-country bridge), slide 9 (ward math), slide 10 (governance architecture).

| Clock | Speaker 2 — exact words | Clicks / screen |
| :--- | :--- | :--- |
| `6:15–6:35` | *"Canada and India share this problem at different scales — roughly 4 million Canadians with diagnosed diabetes; over 100 million in India. GlycoBridge is built for both on day one: Canadian SI units and Indian conventional units with explicit, displayed conversion; Diabetes Canada **and** RSSDI guideline corpora in the same retrieval stack; discharge cards in five languages."* | `→ Slide 8`. |
| `6:35–7:00` | *"The ward math, with our assumptions printed on the slide: in our cohort, 130 of 5,192 GIM stays — 2.5% — had a 72-hour event. Take a 36-bed GIM ward, ~150 admissions a month, ~40% with diabetes: that's about one to two expected events a month at the base rate. Flag the top decile risk, titrate and monitor per protocol — at even a conservative one-third prevention rate, that is **four to eight avoidable hypoglycemic events per ward per year**, each one a rapid response, a longer stay, a frightened family. Directional arithmetic — not a clinical trial — and we say so on the slide."* | `→ Slide 9`. Assumptions visible, labeled *assumptions*. Do not oversell. |
| `7:00–7:30` | *"Governance is the architecture, not an afterthought. Deterministic clinical guardrails sit **above** the model and can veto it — a contraindicated order cannot be composed, period. The conformal layer abstains rather than guess. Every output is citation-grounded or it doesn't render. Zero PHI by construction — the only artifact that crosses a border is 2 kilobytes of math. And the glass box you just saw means a clinician never has to trust us — they can audit us."* | `→ Slide 10`. Trace the data flow with one finger: HDN enclave → 2 KB JSON → synthetic Stage 2 → 7 Cohere models. |

---

### Segment 5 · `7:30–8:00` — Closing — **Speaker 1, slide 11**

| Clock | Speaker 1 — exact words | Clicks / screen |
| :--- | :--- | :--- |
| `7:30–7:45` | *"Tonight, somewhere, a 4.3 will scroll past a tired resident as 'normal.' GlycoBridge sees the woman behind the number — predicts the crash before the ward sleeps, hands the team the orders that nearly halve it, and hands the family the words, in their own language, to keep her safe at home."* | `→ Slide 11` (single line + the four hero figures: `44.8% → 25.6%` · `n = 5,192` · `ECE 0.001` · `zero PHI`). |
| `7:45–8:00` | *"Calibrated medicine, from admission lab to kitchen table — in both countries' units, and both countries' guidelines. We're GlycoBridge. We'd love your questions."* | Step forward. All four speakers at the front. Hands visible. Smile. |

---

## Part 2 — Top 10 hard judge Q&A

> Format per question: **the gotcha** (what the judge is really testing) → **the winning answer** (say it in 2–3 sentences, then *stop talking*).

**Q1 — "44.8% — is that a real, usable probability, or a model score?"**
*Gotcha:* most hackathon models are uncalibrated; judges know AUROC ≠ usable probability.
**Answer:** *"Fair challenge — that's why we optimized for calibration, not just discrimination: expected calibration error 0.001, Brier 0.021, validated with 5-fold grouped CV on 5,192 real GIM stays. On top of that sits a split-conformal layer with a proven 90% coverage guarantee, which widens the interval — or abstains — when a patient is out of distribution. So 44.8% comes with an honest 18–75% interval, and the system would rather say 'I don't know' than pretend."*

**Q2 — "Isn't SHR 0.53 just a rule? Where's the AI?"**
*Gotcha:* probing whether this is a dressed-up calculator.
**Answer:** *"SHR is a literature-validated *feature*, not the model — the model is a logistic hurdle trained inside Health Data Nexus on 5,192 stays, where SHR carries learned weight alongside 19 other clinical terms and interactions like insulin-times-renal-clearance. The Cohere layer is agentic on top of that: north-internal-experimental reasons over the case, rerank-v5.0-pro re-prioritizes drivers per clinical lens, and Command-A synthesizes cited plans. The rule is the input; the learning and the reasoning are the AI."*

**Q3 — "Privacy: did patient data ever touch Cohere APIs?"**
*Gotcha:* HIPAA/PHIPA red flag hunting.
**Answer:** *"Never. Stage 1 training happened entirely inside the Health Data Nexus enclave; the only export was a 2 KB weights JSON — coefficients and a conformal halfwidth, zero patient rows, which is mathematically incapable of identifying anyone at that dimensionality. Everything Cohere ever sees in Stage 2 is hand-written synthetic cases — Mrs. Gupta, Mr. Patel, Mrs. Chen — a hard project rule we call zero-PHI-by-construction."*

**Q4 — "Why not XGBoost or a deep model?"**
*Gotcha:* testing methodological maturity.
**Answer:** *"We did benchmark them — gradient boosting and survival-style architectures in our Stage 1 arena. On 130 positive events out of 5,192 stays, a factorized linear hurdle matched discrimination while remaining exactly calibratable and fully auditable: the entire model is one screen of coefficients a regulator can read. In clinical deployment, the 2 KB inspectable artifact with conformal coverage beats a marginally hotter AUROC nobody can audit."*

**Q5 — "LLMs hallucinate. What stops a hallucinated order?"**
*Gotcha:* the single most dangerous failure mode.
**Answer:** *"Three independent layers. First, the numerical prediction never passes through an LLM at all — it lives inside the Stage 1 tool, called structurally. Second, deterministic clinical guardrails sit above generation and can veto any output — metformin at eGFR 19 is physically non-composable. Third, the language layer may only speak with native grounded citations to our guideline corpus; if it can't cite it, it can't say it. The LLM is eloquent, but it is not sovereign."*

**Q6 — "One hospital's data — how does this generalize?"**
*Gotcha:* external validity, especially cross-border.
**Answer:** *"Three answers. All units are Canadian SI with an explicit, displayed conversion layer — that's why the Mumbai lab slip works. The reasoning layer grounds in both Diabetes Canada and RSSDI guidelines, so dosing logic follows the guideline, not the ZIP code. And the conformal layer is our honesty mechanism: at a new site, intervals widen until a recalibration pass on local data tightens them — the system knows when it doesn't know."*

**Q7 — "Aren't mg/dL ↔ mmol/L conversions a classic source of fatal errors?"**
*Gotcha:* 18× conversion factor errors are a real clinical killer.
**Answer:** *"Exactly why we made conversion a first-class, visible object instead of a silent cast. parse-v5.0 extracts values structurally from the slip, the pipeline applies the pinned factor — glucose mg/dL divided by 18, creatinine times 88.4 — and the UI displays both original and converted values side by side, e.g. 76 mg/dL → 4.22 mmol/L, so a human can always audit the arithmetic. Nothing converts invisibly."*

**Q8 — "Seven models — isn't that glue for a rubric checkbox?"**
*Gotcha:* "Use of Cohere" padding suspicion.
**Answer:** *"Each model has exactly one job it is best at: north-internal-experimental reasons, Command-A synthesizes with citations and routes voice intent, embed-v5.0-pro retrieves 2048-d guideline passages, rerank-v5.0-pro re-orders drivers, parse reads documents, transcribe hears, translate speaks. Latency is engineered: every demo call is prewarmed into a disk cache, so repeats land in milliseconds — you saw the tool ledger: 12, 380, 1,240, 960 milliseconds. Remove any one and a named act of the demo dies. That's orchestration, not glue."*

**Q9 — "What's the actual clinical validation path?"**
*Gotcha:* separating a demo from a deployable device.
**Answer:** *"Silent-mode first: run GlycoBridge in shadow on live wards, scoring without showing anyone, and compare predicted versus observed events against our calibration targets — ECE under 0.01, conformal coverage at 90%. Then a prospective pilot with clinician-in-the-loop, aligned to Diabetes Canada hypoglycemia protocols. We're honest that a hackathon proves the pipeline and the calibration discipline, not clinical efficacy — that is precisely the next study we're designed for."*

**Q10 — "What breaks in production? Honest limitations."**
*Gotcha:* calibrated honesty test — judges reward the team that knows its own weaknesses.
**Answer:** *"Three, and we'll own all of them. Our average precision is 0.23 — on a 2.5% event rate that's strong lift, but it means false alarms exist and we manage them with the action threshold and conformal abstention rather than pretending otherwise. Training was single-health-system HDN data — recalibration is required before any new site, full stop. And the counterfactual point-costs are deterministic clinical heuristics, not learned treatment effects — they assume independence between levers, which is why we render the conformal interval beside every titration."*

**Wildcard drills (if asked):**
- *"Why should a tired nurse trust this?"* → *"Because it never asks for trust — every number shows its reference, its interval, and its citation, and guardrails can veto it. Audit, don't trust."*
- *"Cost of a false positive?"* → *"A held medication and a q4h check — low-cost, guideline-endorsed actions. We anchored thresholding on asymmetric harm: missing a 3 a.m. crash is the catastrophic error."*

---

## Pre-Demo Checklist (run at T-60 min, re-verify at T-10)

```bash
# 1. Backend (terminal tab 1)
.venv/bin/uvicorn app.backend.main:app --port 8000

# 2. Frontend (terminal tab 2)
cd app/frontend && npm run dev        # → http://localhost:5173

# 3. Pre-warm the live Cohere disk cache (exit 0 = all warm)
.venv/bin/python scripts/prewarm_demo_cache.py

# 4. Verify health payload shows the real artifact
curl -s http://localhost:8000/api/health | jq '.stage1_metrics'
#    expect artifact_loaded: true, auroc 0.7257, ece 0.0012
```

**Machine & room:**

- [ ] Deck open at slide 1; presenter display configured; HDMI + backup adapter
- [ ] Browser fullscreen at `http://localhost:5173` — guided mode, Act 1, **Mrs. Gupta**, whisper `· LIVE`
- [ ] Bookmarks bar hidden; zoom at 100%; Do Not Disturb ON; notifications OFF; energy saver off; laptop plugged in
- [ ] Demo asset open in Finder for the drag: `app/backend/assets/sample_indian_lab_slip.png`
- [ ] **Airplane-mode drill done once today:** all 5 acts complete on snapshot (`· DEMO SNAPSHOT` whispers) — quality bar #11
- [ ] Backup laptop: backend + frontend + snapshot preloaded, charged, sitting under the podium
- [ ] Printed ⌘K cheat-sheet taped to the podium (below)

**⌘K / keyboard cheat-sheet (print me):**

```
← / →        step acts          1–5   jump to act        Esc   close overlay
⌘K           Action Bar (voice + presets)
Presets:  titrate_gupta · rerank_renal · hindi_discharge · open_thinking · ask_linagliptin
Voice line to speak:  "Hold metformin, halve the glargine, show the Hindi card."
Cases:    Mrs. Gupta (44.8% · SHR 0.53) · Mr. Patel (mg/dL bridge) · Mrs. Chen (2.5% calm control)
If Wi-Fi dies:  "You're seeing the cached clinical snapshot — every number you
                 saw live, byte-identical."  → keep the choreography, never apologize twice.
```

**Pinned numbers (say them exactly):** `44.8%` → `25.6%` (`−19.2` pts; *nearly halved* — never "~20%") · conformal `18–75%` · GIM median `2.5%` · threshold `15%` · `18×` · `95th` percentile · peak `8–24h` · SHR `0.53` (`4.3 / 8.1`) · eGFR `19` · Cr `234 µmol/L` · HbA1c `6.7%` · glargine `16 U → 8 U` · `n = 5,192` · AUROC `0.726 CV / 0.719 VAL` · AUPRC `0.229` · Brier `0.021` · ECE `0.001` · conformal `q̂ = 1.304` logit · artifact `2 KB`.

---

*Run-of-show written 2026-12-11 against DESIGN_SPEC_V2 §7 choreography + live Stage 1 artifact + synthetic case files. Speaker names TBD by team. Rehearse twice with a stopwatch; Act 3's honesty beat (`25.6%, still above the line`) is the line that wins judges — protect it.*
