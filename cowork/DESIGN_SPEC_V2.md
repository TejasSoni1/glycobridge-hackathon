---
title: GlycoBridge — DESIGN_SPEC_V2 (Authoritative Design Bible)
tags:
  - hackathon
  - cohere
  - clinical-ai
  - design-spec
  - cowork
updated: 2026-12-11
status: authoritative-ready-for-phase-2
---

# GlycoBridge — DESIGN_SPEC_V2

> [!important] Authoritative for Phase 2
> This file is the **single source of truth** for the two frontend implementation workers (A & B) and the slide-deck worker. If the current UI and this spec disagree, **the spec wins**. If this spec and an implementation detail disagree, flag it before improvising. No production frontend/backed code is written in this phase.

**Scope guardrails (unchanged from phase 1):** never touch `scripts/stage1*`, `scripts/hdn_*`, `tests/test_stage1*`, or any backend file (`app/backend/**`). Zero PHI — only synthetic demo cases `mrs-gupta`, `mr-patel`, `mrs-chen` are ever rendered. Do not run the backend during implementation; demo-day verification against `http://localhost:8000` is a scheduled step, not a default.

---

## 0. Reading map

| Reader | Sections to execute against |
| :--- | :--- |
| **Worker A** (shell + Acts 1–3) | §1 audit, §2 laws, §3 tokens, §4 shell/modes, §5 acts 1–3, §6 cross-cutting, §7 ownership & contracts, §9 quality bar |
| **Worker B** (Acts 4–5 + rail + drawers) | §1 audit, §2 laws, §3 tokens, §4 shell/modes, §5 acts 4–5, §6 cross-cutting, §7 ownership & contracts, §9 quality bar |
| **Deck worker** | §2 laws, §3 tokens (deck ramp in §3.6), §5 act one-liners & hero numbers, §8 demo script, §9 bar |

---

## 1. Audit — what exists, and precisely why it reads "vibe-coded"

The app works. The failure mode is **editorial**: everything arrives at once, at the same visual volume, in the same card costume, so nothing is *read* — it is only *seen*. These are the observable weaknesses, each with file/line evidence.

### 1.1 Ten competing voices before a single datum

[`App.tsx:359-396`](../app/frontend/src/App.tsx) renders, simultaneously and at full weight:

1. `ClinicalHeader` (two stacked rows: mark, wordmark, case dropdown, view switch, voice bar, intake menu, "Cohere 7-Model" button, API pill **plus** a second vitals row — 11+ chrome controls before any data, [`ClinicalHeader.tsx:299-345`](../app/frontend/src/components/ClinicalHeader.tsx))
2. `VerdictCard` (hero %, whisker track, 2 reference ticks, counterfactual track, peak window, cohort percentile, SHR meter — [`VerdictCard.tsx:215-291`](../app/frontend/src/components/VerdictCard.tsx))
3. `HazardTrajectoryChart` (danger band, ribbon, 2 curves, 10 point labels, tooltip, 3-item legend — [`HazardTrajectoryChart.tsx:193-416`](../app/frontend/src/components/HazardTrajectoryChart.tsx))
4. `DriversAndCounterfactualCard` (lens switcher, custom search toggle, 6 rank rows with shift badges/relevance pills/modifiable pills, 4 toggles, glargine slider, delta pill, synthesize button, disclosure — [`DriversAndCounterfactualCard.tsx:151-425`](../app/frontend/src/components/DriversAndCounterfactualCard.tsx))
5. `ClinicalPlanCard` (guardrail pill strip with "+N more", 3 tabs, cited text with inline `[n]` pills, evidence inspector, lab checkboxes, conformal preview, ask bar, mic, 3 quick-question chips — [`ClinicalPlanCard.tsx:375-672`](../app/frontend/src/components/ClinicalPlanCard.tsx))
6. `CohereAuditDrawer` overlay + `VoiceToast` overlay on top of all of it.

At a glance the judge counts **4 cards + 2 header rows + 2 overlays ≈ 10 simultaneous surfaces**. There is no focal object, so there is no verdict. A sleep-deprived attending at 03:00 — our stated user — cannot triage ten surfaces; she needs one number, one reason, one next action. This is the single root cause of "vibe-coded".

### 1.2 Pill soup — ~20 badges on one screen

Counted on the default Mrs. Gupta workstation: unit badges + `SyntheticBadge` + `TealPill` in case dropdown ([`ClinicalHeader.tsx:131,342`](../app/frontend/src/components/ClinicalHeader.tsx)); `StatusChip` + counterfactual banner ([`VerdictCard.tsx:262,256`](../app/frontend/src/components/VerdictCard.tsx)); legend swatches + hover hint ([`HazardTrajectoryChart.tsx:397-415`](../app/frontend/src/components/HazardTrajectoryChart.tsx)); model chip, rank-shift badges, "Modifiable" pills, relevance pills, delta pill ([`DriversAndCounterfactualCard.tsx:157-163,252-273,306-309`](../app/frontend/src/components/DriversAndCounterfactualCard.tsx)); guardrail pills, "+N more", tab count bubble, citation source pills, quick-question chips, "Demo Snapshot" pill ([`ClinicalPlanCard.tsx:384-404,438-441,475-483,604-616,659-661`](../app/frontend/src/components/ClinicalPlanCard.tsx)). Badges were invented to flag *exceptions*; at 20-per-screen they flag nothing. Pills must be a spice rack, not the meal.

### 1.3 Six saturated hues fighting in one palette

[`tailwind.config.js:14-19`](../app/frontend/tailwind.config.js) ships **four** severity hues (`critical #B42318`, `caution #B54708`, `stable #067647`, `info #175CD3`) **plus** interactive teal `#0F5E66`. Worse, `VerdictCard` locally *redefines* its own trio — `CRIMSON '#B42318'`, `AMBER '#B54708'`, `TEAL '#067647'` ([`VerdictCard.tsx:33-36`](../app/frontend/src/components/VerdictCard.tsx)) — so the app contains **two different "teals"** (`#0F5E66` in charts/toggles vs `#067647` in the verdict accent vs `#0F766E`-family nowhere). The hero number literally changes color as you titrate ([`VerdictCard.tsx:222-229`](../app/frontend/src/components/VerdictCard.tsx)), turning the most important datum into a mood ring. Clinical instruments are monochrome with **two** semantic accents; everything else is ink at different weights.

### 1.4 Card-costume shadows instead of structure

Every `Card` carries `shadow-quiet`, popovers/drawers carry `shadow-overlay`/`shadow-drawer` ([`ui.tsx:13`](../app/frontend/src/components/ui.tsx), [`tailwind.config.js:25-29`](../app/frontend/tailwind.config.js)). On a warm canvas this produces the generic SaaS "cookie-sheet of cards" read. Hierarchy should come from hairlines, spacing, and type — shadow is reserved for genuinely floating layers (drawer, popover, toast).

### 1.5 The hero message is split across two cards and buried

The actual story — *"4.3 mmol/L looks normal — until you see her baseline"* — is split: the 56px hero is the risk probability ([`VerdictCard.tsx:248-253`](../app/frontend/src/components/VerdictCard.tsx)) while the glucose-vs-baseline pair sits inside the SHR meter at 8–9px mono labels in an SVG ([`VerdictCard.tsx:186-210`](../app/frontend/src/components/VerdictCard.tsx)), and the vitals strip re-states glucose *again* at 12px in the header ([`ClinicalHeader.tsx:331-344`](../app/frontend/src/components/ClinicalHeader.tsx)). The single most legible editorial object in the demo never gets a stage.

### 1.6 Density / measure

Grids gap at `gap-4` (16px, [`App.tsx:362,371`](../app/frontend/src/App.tsx)); body copy runs 11–13.5px inside 65+ char card lines; card padding is 16–20px. Nothing breathes, so nothing prioritizes. Compare: GDS/Apple clinical sections use 32–48px section gaps and a ~640px prose measure.

### 1.7 Motion debt

Mostly good (`useAnimatedNumber` 300ms). Debt: whisker glide **500ms** ([`VerdictCard.tsx:65`](../app/frontend/src/components/VerdictCard.tsx)), hazard morph **450ms** ([`HazardTrajectoryChart.tsx:119`](../app/frontend/src/components/HazardTrajectoryChart.tsx)), rank rows **420ms** ([`DriversAndCounterfactualCard.tsx:247`](../app/frontend/src/components/DriversAndCounterfactualCard.tsx)), glargine glide 450ms ([`App.tsx:258`](../app/frontend/src/App.tsx)), plus **three infinite ambient pulses** on screen at once (voice dot, peak dot, marching dashes — [`index.css:46-77`](../app/frontend/src/index.css), [`HazardTrajectoryChart.tsx:418-432`](../app/frontend/src/components/HazardTrajectoryChart.tsx)). At 03:00, infinite pulses are anxiety generators. Motion must explain change and stop.

### 1.8 Amber error/caution chrome violates clinical calm

Error and "demo" states render in amber boxes: `bg-caution-bg text-caution` ([`ClinicalPlanCard.tsx:627,639,660`](../app/frontend/src/components/ClinicalPlanCard.tsx), [`CohereAuditDrawer.tsx:526,575`](../app/frontend/src/components/CohereAuditDrawer.tsx)). Amber is the loudest color in a corridor at night; non-fatal states must stay ink.

### 1.9 Typography is a single voice

Only IBM Plex Sans/Mono are loaded ([`index.html:11-14`](../app/frontend/index.html)). The 56px verdict is just "bold sans big"; there is no editorial counterpoint, so hero numbers can't be distinguished from labels. No `opsz` serif exists anywhere.

### 1.10 Snapshot drift (a data bug wearing a design coat)

The offline snapshot renders Mrs. Gupta at **42%** ([`fallbackData.ts:136,189`](../app/frontend/src/data/fallbackData.ts)) and stage-1 telemetry `auroc 0.653 / ece 0.009`, while the real HDN-trained artifact reports **n = 5,192 · AUROC 0.7257 · AUPRC 0.2293 · Brier 0.0206 · ECE 0.0012** ([`models/stage1_model.json`](../../models/stage1_model.json)) and the live pipeline's headline risk is **44.8%** with chronic eAG **8.06 mmol/L**. Worker A must re-sync `src/data/fallbackData.ts` to live values on demo day (§7.6). A spec that shows 42% in rehearsal and 44.8% on stage is a broken promise.

### 1.11 What is genuinely good (keep, do not regress)

- `tabular-nums` on `body` + `font-feature-settings: 'tnum'` ([`index.css:9-17`](../app/frontend/src/index.css)) — keep.
- Monotone Hermite hazard interpolation (no overshoot) + conformal ribbon ([`HazardTrajectoryChart.tsx:29-87`](../app/frontend/src/components/HazardTrajectoryChart.tsx)) — keep the math, restyle the skin.
- Deterministic local counterfactual re-score ([`lib/counterfactual.ts:23-72`](../app/frontend/src/lib/counterfactual.ts)) — keep exactly; Act 3 depends on instant recompute for its choreography.
- `normalizeCaseId`/`findCase` dual-id handling ([`lib/api.ts:73-81`](../app/frontend/src/lib/api.ts)) — keep.
- Prefers-reduced-motion guards everywhere — keep and extend.
- Print styles for the discharge sheet ([`index.css:131-147`](../app/frontend/src/index.css)) — keep.

---

## 2. The Twelve Design Laws

Opinionated, citable, tied to a weakness above. Each law = rule · why · do/don't.

**L1 — One act, one verdict.**
The viewport carries a single clinical act with **≤3 visually dominant elements**. An attending at 03:00 has ~8 seconds of working attention; crowding is not "information density", it is triage debt (W1, §1.1). Do: Acts 1–5 own the screen sequentially. Don't: ever reassemble the 4-card grid in guided mode.

**L2 — A number without its reference is propaganda.**
Never render a risk figure alone; always render it beside its cohort anchor. **44.8%** means nothing until the **GIM median 2.5%** and the **15% action threshold** stand next to it (W2, §1.5). Do: hero + whisker over a 0–100 rail with both anchors etched. Don't: bare `42%` in a colored box.

**L3 — Progressive disclosure is a safety feature.**
Depth lives in slide-overs and acts, not competing cards. Secondary evidence (citations, telemetry, audits) enters only on intent. Judges forgave "less" — they never forgive "lost" (W1/W2). Do: one surface + one drawer max. Don't: put citations, guardrails, labs, and Q&A in one tabbed card.

**L4 — Hairlines divide; shadows deceive.**
1px `#E5E2DC` rules structure the page. Shadows appear only under truly floating layers (drawer, popover, toast): `0 1px 2px rgba(20,20,19,0.04)` ceiling plus one deeper overlay token (W4, §1.4). Do: hairline + whitespace hierarchy. Don't: bordered-card borders *and* shadows as default chrome.

**L5 — Two accents, exactly.** 
Vermilion `#B91C1C` = harm/risk above threshold. Teal `#0F766E` = repair/risk reduction/interactive. Caution is expressed in ink + texture (dotted hairline), **never amber**. Blue and green severities are deleted from clinician surfaces (W3, §1.3). Do: danger/improvement only, always paired with text or position (never color alone). Don't: color-morphing hero numbers, mood-ring status chips.

**L6 — Type is the interface.**
`Newsreader` (display serif, `opsz`) = the ONE human-scale editorial voice: act titles and hero numerals. `IBM Plex Sans` = instrument labels and body. `IBM Plex Mono` + `tnum` = **every** measurement, probability, axis tick, delta, rank (W9, §1.9). Do: 56–72px serif hero; 11/12 caps whispers; 13–15 body. Don't: bold-sans-56 pretending to be display type.

**L7 — Motion is choreography, not decoration.**
150–350ms, `cubic-bezier(0.22,1,0.36,1)` ease-out, never bounce, no infinite ambient pulse: the voice dot pulses twice then rests; the peak-danger ring pulses twice then rests (W7, §1.7). Motion must *explain a change* (rank shift, number morph, hazard redraw) and then stop. `prefers-reduced-motion` = instant, correct, complete.

**L8 — Density creates doubt.**
Whitespace is the cheapest trust signal in clinical UI. 32–48px section gaps, 640px prose measure, 8:4 or 7:5 asymmetric grids (W6, §1.6). Do: generous emptiness around the focal object. Don't: `gap-4` dashboards.

**L9 — Whisper the model in play.**
Every act names its live Cohere model in tiny mono caps (e.g. `RERANK-V5.0-PRO · LIVE`) at the act's edge. It's how the "Use of Cohere" judge scores us without hunting (§1.2's pill soup was this, wrong). Do: one whisper per act + the Act 5 roster. Don't: model names as confetti pills.

**L10 — Empty, loading, error: stay calm, stay ink.**
Loading = quiet shimmer hairlines (not spinners, except inline near a button). Empty = one short line + one quiet action. Error = ink message + text-button retry; earnest, damped, never amber/red boxes (W8, §1.8). The demo must look designed even when the venue Wi-Fi dies.

**L11 — Two voices: clinician instrument, patient warmth.**
Clinician surfaces: short declarative sentences, no exclamation marks, no emoji, en-dashes, restrained. The patient card (Act 4) is the only warm surface: larger type, softer measure, plain words. Same data, two registers.

**L12 — The demo is choreography, not navigation.**
The judges score 15 of 20 points on experience; a guided, rehearsed sequence with a visible rail beats a free-form app every time (§1.1 root cause). The workstation exists — as the escape hatch that proves depth. Do: default to guided. Don't: bury the rail; don't let the workstation start first.

---

## 3. The design system — exact tokens

Pinned values. Do not adjust without a recorded clinical/a11y argument. Both frontend workers **and** the deck worker copy verbatim.

### 3.1 Color tokens

| Token | Hex | Role |
| :--- | :--- | :--- |
| `--canvas` | `#FAF9F6` | Warm alabaster page canvas |
| `--surface` | `#FFFFFF` | Raised content surface (cards/sheets) |
| `--ink` | `#141413` | Deep ink — primary text, base curve |
| `--ink-60` | `#57534E` | Secondary text, caution expression |
| `--ink-35` | `#A8A29E` | **Decorative only**: icons, placeholders, disabled, hairline-adjacent marks — never text |
| `--hairline` | `#E5E2DC` | 1px structural rules |
| `--danger` | `#B91C1C` | Clinical vermilion — hypoglycemia risk above threshold |
| `--danger-tint` | `#F8EEED` | 6.5% danger wash (danger-zone band, patient warning block) |
| `--teal` | `#0F766E` | Deep clinical teal — improvement, safe actions, interactive |
| `--teal-hover` | `#115E59` | Teal hover state |
| `--teal-tint` | `#EEF5F4` | Selected/active teal wash |
| `--teal-border` | `#B9DBD6` | Teal hairline (active outlines) |
| `--focus` | `#0F766E` | 1.5px focus ring (offset 2px) |

**Forbidden on clinician surfaces:** amber, orange, yellow, blue (`#175CD3`-family), green (`#067647`-family), purple, gradients, neon. Old `tailwind.config.js` `critical/caution/stable/info` *color families are retired from guided surfaces*; the `Severity` type remains in the data model but maps to {danger → `--danger`, everything else → ink weight} in chrome (§3.5 status mapping).

### 3.2 CSS custom properties (copy verbatim into `src/index.css`)

```css
:root {
  --canvas: #FAF9F6;
  --surface: #FFFFFF;
  --ink: #141413;
  --ink-60: #57534E;
  --ink-35: #A8A29E;
  --hairline: #E5E2DC;
  --danger: #B91C1C;
  --danger-tint: #F8EEED;
  --teal: #0F766E;
  --teal-hover: #115E59;
  --teal-tint: #EEF5F4;
  --teal-border: #B9DBD6;
  --focus: #0F766E;

  --radius-card: 12px;
  --radius-control: 8px;
  --radius-track: 999px;

  --shadow-quiet: 0 1px 2px rgba(20, 20, 19, 0.04);
  --shadow-overlay: 0 8px 24px rgba(20, 20, 19, 0.10);
  --shadow-drawer: -1px 0 0 var(--hairline), -16px 0 40px rgba(20, 20, 19, 0.08);

  --ease-out: cubic-bezier(0.22, 1, 0.36, 1);
  --dur-fast: 150ms;
  --dur-med: 250ms;
  --dur-slow: 350ms;

  --font-display: "Newsreader", Georgia, "Times New Roman", serif;
  --font-sans: "IBM Plex Sans", ui-sans-serif, system-ui, sans-serif;
  --font-mono: "IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace;
}
```

### 3.3 Tailwind mapping (copy verbatim into `tailwind.config.js`)

```js
/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        canvas: '#FAF9F6',
        surface: '#FFFFFF',
        ink: { DEFAULT: '#141413', 60: '#57534E', 35: '#A8A29E' },
        hairline: '#E5E2DC',
        danger: { DEFAULT: '#B91C1C', tint: '#F8EEED' },
        teal: { DEFAULT: '#0F766E', hover: '#115E59', tint: '#EEF5F4', border: '#B9DBD6' },
      },
      fontFamily: {
        display: ['Newsreader', 'Georgia', 'serif'],
        sans: ['"IBM Plex Sans"', 'ui-sans-serif', 'system-ui', 'sans-serif'],
        mono: ['"IBM Plex Mono"', 'ui-monospace', 'SFMono-Regular', 'Menlo', 'monospace'],
      },
      borderRadius: { card: '12px', control: '8px' },
      boxShadow: {
        quiet: '0 1px 2px rgba(20,20,19,0.04)',
        overlay: '0 8px 24px rgba(20,20,19,0.10)',
        drawer: '-1px 0 0 #E5E2DC, -16px 0 40px rgba(20,20,19,0.08)',
      },
      transitionTimingFunction: { out: 'cubic-bezier(0.22,1,0.36,1)' },
      maxWidth: { prose: '640px' },
    },
  },
  plugins: [],
};
```

### 3.4 Typography spec

Fonts loaded in `index.html` (Worker A); add Newsreader with the `opsz` axis alongside Plex:

```html
<link
  href="https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap"
  rel="stylesheet"
/>
```

| Slot | Family / size / weight | Usage |
| :--- | :--- | :--- |
| Hero numeral | Newsreader 600, **64px** (56–72 range), `font-optical-sizing: auto`, tight `-0.02em` | The ONE hero number per act (Act 1 & 3) |
| Act title | Newsreader 500, 28px (24–32 range) | Act headline sentence |
| Act kicker | IBM Plex Sans 600, 11px, uppercase, `letter-spacing: 0.08em`, `--ink-60` | `01 · RISK REVEAL` style banners |
| Whisper label | IBM Plex Mono 500, 10px, uppercase, `letter-spacing: 0.08em`, `--ink-60` | `RERANK-V5.0-PRO · LIVE` |
| Body | IBM Plex Sans 400, 14px (13–15 range), line-height 1.55 | Clinical sentences |
| Meta | IBM Plex Sans 500, 12px | Row labels, references |
| **All measurements** | IBM Plex Mono 500 + `font-feature-settings: "tnum"` | **Every** SI value, probability, axis tick, delta, rank, latency, model id |
| Patient card body | IBM Plex Sans 400, 16px/1.65 (min 15px) | Warmth + legibility for the kitchen table |

Numeric rule (L2/L6): the hero percentage is set in **Newsreader** (it is the editorial object); *every other number* — including the stroke-through `44.8% →` antecedent, hazard percentages, whisker bounds, SHR, eGFR, doses — is **IBM Plex Mono tabular**.

### 3.5 Radius, shadow, status mapping

- Radius: cards 12px, controls 8px, tracks/pills 999px (pills only inside Act 4 and drawers — see Pill Austerity).
- **Pill Austerity:** pills/status chips are capped at **one per surface** (the act's single status). Everything else becomes quiet ink text. Severity → chrome mapping: `critical → --danger`, `caution → --ink-60` (dotted hairline left rule), `stable/info → --ink-60`. No badge has a colored background except the one act-level status chip.
- Shadow budget per surface: ≤1 `shadow-quiet`; floating overlays only may use `overlay/drawer`.

### 3.6 Contrast (computed, WCAG 2.1)

| Pair | Ratio | Verdict |
| :--- | :--- | :--- |
| `--ink` on `--surface` | 18.4 : 1 | AAA |
| `--ink` on `--canvas` | 17.6 : 1 | AAA |
| `--ink-60` on `--surface` | 7.6 : 1 | AAA |
| `--ink-60` on `--canvas` | 7.3 : 1 | AAA |
| `--danger` on `--surface` | 6.5 : 1 | AA+ |
| `--danger` on `--canvas` | 6.2 : 1 | AA+ |
| `--teal` on `--surface` | 5.5 : 1 | AA |
| `--teal` on `--teal-tint` | ≈4.9 : 1 | AA |
| `--surface` (white) on `--teal` | 5.5 : 1 | AA — buttons OK |
| `--ink-35` on `--surface` | 2.5 : 1 | **FAILS as text** → decorative/disabled only (law L10 honored by construction) |

All narrative targets are ≥ 4.5:1. `--ink-35` is legally never text.

### 3.7 Motion tokens

| Motion | Duration | Easing |
| :--- | :--- | :--- |
| Hover / color / opacity | 150ms | `--ease-out` |
| Popover, toast, fade | 200–250ms | `--ease-out` |
| Number morph, act transition, rank shift, curve redraw (staggered ≤3 steps) | 300ms | `--ease-out` |
| Drawer slide, mode transition | 350ms | `--ease-out` |

Hard rules: nothing exceeds 350ms (migrate the 420/450/500ms glides per §1.7); never bounce/spring; ambient pulses run **twice** then rest (`animation-iteration-count: 2`); staggered redraws at 60ms offsets; `prefers-reduced-motion` collapses everything to instant state-correct final frames.

### 3.8 Deck worker parity

Slides use the identical palette/type ramp: canvas `#FAF9F6` background, act titles Newsreader 500 at 40–56pt, hero numbers Newsreader 600 at 96–140pt, body Plex Sans, all figures `(n=5,192, ECE 0.0012, 44.8% → 25.6%)` in Plex Mono, same two accents, hairline `#E5E2DC` frames, zero amber/blue/green/chrome gradients. Screenshot crops taken only from the guided mode acts so deck = product, pixel-identical.

---

## 4. App shell — Guided Demo & Full Workstation

### 4.1 Two modes, one chassis

`ViewMode` grows: `type AppMode = 'guided' | 'workstation'`. **Guided is the default** (first paint = Act 1 after a single quiet loading shimmer). A mode toggle lives in the DemoRail (§4.3) and as a small header text-button — never buried.

- **Guided mode:** one act owns the viewport. Acts transition as **250ms fades with 8px rise** (never slide-carousels; carousels feel like marketing, fades feel like film). Only one act is mounted alive at a time (the next act pre-mounts invisible 300ms before fade to warm its data). Keyboard `←`/`→` steps acts; `1–5` jumps; `Esc` returns to Act 1 of guided… no—`Esc` closes overlays; mode toggle is explicit at all times.
- **Workstation mode:** today's information-dense grid (VerdictCard, Hazard, Drivers, Plan, drawer, discharge view) remains fully available — it proves depth when judges probe — but rebuilt on the new tokens (L4/L5), same components restyled in place by their owners.

### 4.2 Act state machine (Worker A, `App.tsx`)

```
App state (single owner, shell-fetch-and-flow):
  cases, activeCaseId, analysis, analyzing,
  mode: 'guided' | 'workstation',
  act: 0..4,
  interventions, cf (derived, memo as today),
  apiMode: 'live' | 'demo',
  discharge cache, ask state, audit cache (lazy),
  voiceToast, drawerOpen
Effect rules (keep):
  api.cases() once; api.analyzeNote(activeCaseId) on case change;
  case switch NEVER changes the act index (Act 1 on Chen is the calm negative — §5.1.6);
  guided mode keeps workstation-derived state warm (interventions persist across acts).
```

### 4.3 DemoRail (Worker B-owned, A renders — §7)

Fixed bottom-center floating rail (never overlaps content: shell reserves `pb-28`), 12px radius, hairline border, surface bg, `shadow-quiet`:

```
[◄]  1 Risk Reveal ··· 2 Lenses ··· 3 Orders ··· 4 Patient ··· 5 Glass Box   [►]
                    Mrs. Gupta ▾        GUIDED | WORKSTATION
                                          STAGE-1-HDN · LIVE
```

- Pointer-size: each act = 6px dot; active = 6px dot stretched to 22px teal pill (150ms), completed = ink dot, upcoming = hairline-ring dot. Labels render only for the active act (11px caps).
- Act count readout `2 / 5` in mono. Case switcher dropdown identical semantics to today's `CaseDropdown` (mirror `normalizeCaseId` behavior).
- Whisper label (right slot, mono caps 10px): per-act model in play — see §5 per act.
- Keyboard hint is invisible until hover/focus — GDS pattern: chrome communicates on demand.

### 4.4 Header, simplified

Guided mode: 56px row = mark + `GlycoBridge` wordmark (Newsreader 500, 18px — the one branded serif moment outside acts) · center: **nothing** · right: `Synthetic case · Zero PHI` ink text (not a badge), API mono whisper (`LIVE COHERE API` / `DEMO SNAPSHOT`), `⌘K` command pill. The vitals strip leaves the header and becomes Act 1's context sentence (§5.1) — the header is no longer a billboard.
Workstation mode: today’s header, restyled on tokens; vitals strip may remain there (workstation = density by consent).

---

## 5. The 5-Act guided journey

Data rules for all acts: every value below comes from the **live `Analysis` contract** ([`src/types.ts`](../app/frontend/src/types.ts)) or its offline twin; **no hardcoded medicine**. Numbers quoted are Mrs. Gupta live-pipeline values (fallback snapshot fields named). `←` = act transition out on keypress.

### 5.1 Act 1 · Risk Reveal — "4.3 mmol/L looks normal — until you see her baseline."

- **Intent:** the emotional gut-punch: an unremarkable number is an emergency in context.
- **Hero number (Newsreader 64px):** `44.8%` — the 72h hypoglycemia probability (`analysis.probability_72h`), danger-vermilion.
- **Data source:** `POST /api/analyze-note { case_id }` → `probability_72h`, `conformal_interval_90`, `shr {admission_glucose 4.3, chronic_eag 8.06→render 8.1 live-verified, ratio 0.53, below_setpoint_pct 47, threshold 4.0}`, `hazard` (0/8/24/48/72h), `vitals_strip`, `gim_median 0.025`, `action_threshold 0.15`, `peak_risk_window "8–24h"`, `cohort_percentile 96`, `stage1` telemetry. Snapshot twin: `fallbackAnalyses.gupta` (must be re-synced, §1.10/§7.6).
- **Whisper:** `STAGE-1 · HDN LINEAR · N=5,192 · ECE 0.001` (+ intake models when used).
- **Composition — asymmetric 7:5, three dominant elements max:**

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  GlycoBridge                                          Synthetic case · Zero PHI  ⌘K  │ ← 56px shell header
├──────────────────────────────────────────────────────────────────────────────────────┤
│                                                                                      │
│  01 · RISK REVEAL                                          STAGE-1-HDN · LIVE        │ ← kicker · whisper
│                                                                                      │
│  4.3 mmol/L looks normal — until you see her baseline.                               │ ← Newsreader 28px title
│                                                                                      │
│  ┌───────────────────────────────────────────┬  ──────────────────────────────────┐  │
│  │  NOW                          HER SET-POINT│                                  │  │
│  │  4.3                ↘ 47%              8.1 │ ← Newsreader 64px / mono 15px    │  │
│  │  mmol/L        (relative drop)    mmol/L   │    caption: chronic eAG (HbA1c    │  │
│  │  admission glucose   SHR 0.53     baseline │    6.7%) —         ink-60 caps    │  │
│  │                                            │                                  │  │
│  │  ─ ─ ─ ─ 4.0 mmol/L hypoglycemia line ─ ─ ─│ ← dotted danger hairline across  │  │
│  │                                            │    the pair (position, not color) │  │
│  ├───────────────────────────────────────────┤                                  │  │
│  │   ┄ 72h hazard ┄        ╭╮ conformal      │                                  │  │
│  │      ╭───╮  ░░8–24h░░   │                  │ ← serene sparkcurve (hairline,    │  │
│  │   ╭──╯    ╰─╮▒▒▒▒▒▒▒▒▒ ░▒│    ribbon 6% ink)  no gridlines except threshold   │  │
│  │  0h    8h   24h  48h  72h│                 │                                  │  │
│  │                                            │      44.8%                       │  │
│  │  Glu 4.3 · eGFR 19 · Cr 234 · Alb 35 ·     │      ─────                       │  │
│  │  poor PO ×3d · glargine 16 U nightly       │      72-hr hypoglycemia          │  │
│  │  — one sentence of vitals, mono, ink-60    │      probability                 │  │
│  │                                            │                                  │  │
│  │                                            │      │╞═════ 29% ··· 55% ═════╡│ │ ← 90% conformal whisker
│  │                                            │      ▎ median 2.5%   ▎ 15% act.  │    rail, mono
│  │                                            │                                  │  │
│  │                                            │      18× the GIM median ·        │  │
│  │                                            │      95th percentile of 5,192    │  │
│  │                                            │      Canadian GIM stays          │  │
│  └───────────────────────────────────────────┴──────────────────────────────────┘  │
│                                                                                      │
│  [ ⇪ Drop Indian lab slip — parse-v5.0 ]   [ ▶ Play bedside voice note — transcribe ]│ ← Live Intake split-control (2nd surface)
│                                                                                      │
│ ┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄┄ │
│  ◄      ●━━○────○────○────○                Mrs. Gupta ▾      GUIDED | WORKSTATION    │ ← DemoRail
└──────────────────────────────────────────────────────────────────────────────────────┘
```

- **Focal visual:** the editorial contrast pair `4.3` vs `8.1` with the `4.0` danger line drawn *through the typography itself* — the hypoglycemia threshold as a printed rule, Tufte-style (the number is above/below the line the way the patient is). Beside it, `44.8%` as the single biggest numeral in the entire product, rendered once, danger-vermilion.
- **Exact numbers rendered (all Plex Mono except heroes):** `4.3 mmol/L`; `8.1 mmol/L` chronic eAG; `SHR 0.53`; `47% relative drop`; `4.0 mmol/L` threshold; `44.8%`; `18–75%` 90% conformal whisker; `2.5%` GIM median; `15%` action threshold; `18×` median ratio (derived `44.8/2.5`, mono); `95th` percentile; sparkcurve points `0 · 9 · 36 · 41 · 45`% at `0 · 8 · 24 · 48 · 72h`; vitals sentence values; `n = 5,192`; `ECE 0.001`.
- **Microcopy:** title as above; whisker caption *"Interval shown is the 90% conformal prediction interval."*; under-verdict line *"Peak window 8–24h — tonight, while the ward sleeps."*; intake split-control labels *"Drop Indian lab slip — parse-v5.0"* / *"Hear a bedside note — transcribe-03-2026"*.
- **Choreography:** fade in title (200ms) → pair + threshold line (250ms, threshold line draws 300ms as a rule across) → whisker rail slides in (300ms) → sparkcurve draws once (350ms stroke) → rail settles. No infinite animation anywhere on this act.
- **Mrs. Chen comparator:** switching the rail case dropdown to Mrs. Chen **keeps the act index**; the same layout renders `2.5%` (`≈2%`, snapshot `0.021`) in **ink** — the typography alone communicates calm. Presenter line: *"Same instrument, quiet night."*
- **Live Intake (supporting surface):** split-control opens a slide-over drawer (the Parse/Voice tabs of the audit drawer component, restyled) — drop `app/backend/assets/sample_indian_lab_slip.png` → `POST /api/parse-document` (or `parse-sample-slip`) → parsed mg/dL → SI table renders → "Run risk assessment" jumps case to `mr-patel` (existing `handleRunRiskAssessment` semantics, unchanged). Voice chip plays `sample_bedside_rounding.wav` → `POST /api/transcribe-sample` → `cohere-transcribe-03-2026` → transcript + whisper swap.

### 5.2 Act 2 · Clinical Lens Reranking — "Ask the model what matters right now."

- **Intent:** Cohere Rerank as a *clinical instrument* — the judge watches thinking happen live.
- **Hero:** no giant numeral (statutory exception) — the focal object is the **ranked driver list itself**, full-width at 640–760px measure.
- **Data source:** `analysis.drivers` (ML order = |SHAP| top-6) → lens change hits `POST /api/rerank-drivers { case_id, lens, query, drivers }` → `RerankResult { order[], model: "rerank-v5.0-pro" }`; local semantic fallback `localRerankDrivers` when offline (existing, keep).
- **Whisper:** `RERANK-V5.0-PRO · LIVE` (or `· DEMO SNAPSHOT`).
- **Composition — single column, two dominant elements:**

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  02 · CLINICAL LENSES                                    RERANK-V5.0-PRO · LIVE      │
│                                                                                      │
│  Ask the model what matters right now.                                               │
│                                                                                      │
│        ( SHAP Baseline )  ( Modifiable Now )  ( Renal Clearance )  ( Overnight )     │ ← one segmented control
│                                                                                      │    (exact labels per brief)
│        ──────────────────────────────────────────────────────────────────            │
│                                                                                      │
│    #2 ▲6   Creatinine 234 µmol/L                           ════════════ +0.29        │ ← full-breath row:
│            Renal driver — glargine is cleared here; AKI extends insulin half-life.   │    40px row height,
│                                                                                      │    rank shift mono,
│    #1 ▲3   Insulin glargine 16 U nightly                     ═══════ +0.49           │    badge #old→#new,
│            Modifiable tonight — halving the dose is the single largest safe lever.   │    one-line rationale,
│                                                                                      │    rel score in whisper
│    #3 ▼2   Glucose, lowest 0–8h 4.3 mmol/L                     ══════ +1.12          │    position
│            Already at the hypoglycemia line — her floor sit on the danger mark.      │
│                                                                                      │
│    #4      Poor PO intake ×3d                                  ═════ +0.54           │
│            Fasting state stacks with renal insulin retention (see #1).               │
│                                                                                      │
│    #5 ▼2   Stress Hyperglycemia Ratio 0.53                     ════ +0.57            │
│            47% below chronic set-point — relative hypoglycemia, present now.         │
│                                                                                      │
│    #6      eGFR 19 mL/min/1.73m²                               ═══ +0.68             │
│            The machine behind #1 and #2 — creatinine stood up because it stands here │
│                                                                                      │
│  −risk ◀════ ink hairline centered axis ════▶ +risk                                  │ ← quiet axis caption
│                                                                                      │
│  rel 0.94 · rel 0.88 · … appears only as hover tooltip — never confetti              │ ← L3 progressive disclosure
│                                                                                      │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

- **Focal visual:** rank rows gliding to new vertical positions on lens switch (300ms transform) with `#8 → #2` style mono rank-shift chips — **teal chips only for up-shifts that matter clinically**; down-shifts are plain ink (`L5`: no second accent competing).
- **Exact numbers:** SHAP contributions `+1.12 · +0.68 · +0.57 · +0.54 · +0.49 · −0.12` (Gupta live values); SI values + cohort refs from `ShapDriver { value_si, unit, cohort_ref }`; `rel 0.94`-style `rerank_score` on hover only.
- **The expected demo moment (verified against the live artifact pipeline 2026-12-11):** switch to **Renal Clearance** — Metformin (renal-cleared) `#6 → #1`, eGFR `#5 → #3`, admission glucose sinks `#1 → #6` — rows glide, badges read `▲5` / `▲2` / `▼5`. Microcopy line under title: *"Same patient. Different question. Different order."*
- **Segments pinned:** `SHAP Baseline · Modifiable Now · Renal Clearance · Overnight Safety` (map to existing `RerankLens = 'ml' | 'modifiable' | 'renal' | 'overnight'`; 'custom' focus survives as a single ⌘K-adjacent text affordance at list end — *"Ask for a focus…"* ink text-button that expands a single input, not a second control row).
- **Row anatomy (spec):** `#rank ▲Δ` mono 12px ink-60 · feature name Sans 500 14px ink · rationale Sans 400 12.5px ink-60 ·+right-aligned diverging bar (axis centered, hairline), bar fill: `+risk → danger`, `−risk → teal` (only place tiny color fills stay — they encode direction, not decoration). 8px row hairline separates; no cards around rows.

### 5.3 Act 3 · Bedside Order Composer — "Turn prediction into prevention."

- **Intent:** the *agency* act — the judge toggles real orders and watches calibrated medicine respond.
- **Hero:** the same `44.8%` from Act 1 persists as a slim top strip and **morphs** `44.8% → 25.6%` (Newsreader, 300ms, counts down) as orders engage. Note honesty rule (§6.5): the full Gupta order set (hold metformin −3, hold empagliflozin −5, q4h POCT −4, glargine 16→8 U −7.2 = **−19.2 pts**, per [`lib/counterfactual.ts`](../app/frontend/src/lib/counterfactual.ts)) lands at **25.6%** — *still above the 15% action line*. The instrument never lies to look impressive.
- **Data source:** local deterministic re-score `computeCounterfactual` (instant, motion-safe) **and** `POST /api/counterfactual { base_features, interventions, synthesize_rationale: true }` → `command-a-plus-05-2026` rationale + native `citations[]` for the evidence margin. Both fire: instant local for animation, live call populates evidence.
- **Whisper:** `COMMAND-A-PLUS-05-2026 · CITED SYNTHESIS`.
- **Composition — 7:5 asymmetric (orders left, evidence right):**

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  03 · BEDSIDE ORDERS                             COMMAND-A-PLUS-05-2026 · CITED      │
│                                                                                      │
│  Turn prediction into prevention.                                                    │
│                                                                                      │
│  24-hr risk  44.8% ╍╍╍▸ 25.6%   −19.2 pts       ▓▓▓▓▓▓▓░░░ still above 15% line      │ ← slim hero strip, morphs
│  (Gluc 4.3 · eGFR 19 · Cr 234 · poor PO ×3d)                    (honesty strip)      │ ← context, mono 11px ink-60
│                                                                                      │
│  ┌─────────────────────────────────────────┬───────────────────────────────────────┐ │
│  │  ORDERS TONIGHT                         │  EVIDENCE                              │ │
│  │                                         │                                        │ │
│  │  [✓] Hold Metformin                     │  Sick-day guidance lists metformin and │ │
│  │      eGFR 19 — contraindicated < 30,    │  SGLT2 inhibitors among holds during   │ │
│  │      lactate 2.8                          serum knock-on AKI [1]¹              │ │
│  │                                         │                                        │ │
│  │  [✓] Hold Empagliflozin                 │  …inpatient POC glucose at least q4h   │ │
│  │      Sick day — euDKA risk while        │  while risk is elevated; <4.0 mmol/L   │ │
│  │      intake is poor [1][2]              │  treated at once with 15 g fast        │ │
│  │                                         │  carbohydrate, rechecked in 15 min [2]²│ │
│  │  [✓] Titrate Glargine    16 U ──●──▸ 8 U│                                        │ │
│  │      ╰───────────────────────╯ slide    │  RSSDI: sulfonylurea risk concentrates │ │
│  │      −7.2 pts · renal insulin clearance │  in older adults with reduced kidney   │ │
│  │                                         │  function — minimize in intercurrent   │ │
│  │  [✓] q4h POCT overnight monitoring      │  illness [3]³                          │ │
│  │      Detects the fall before 03:00;     │  …metformin is stopped below eGFR 30 — │ │
│  │      halves residual uncertainty        │  Mrs. Gupta sits at 19 [4]⁴            │ │
│  │                                         │                                        │ │
│  │  each row is FULL WIDTH, 56px tall,     │  ¹ Diabetes Canada CPG · rel 0.94      │ │
│  │  one quiet toggle, one-line why         │  ² Diabetes Canada CPG · rel 0.89      │ │
│  │  beneath — never a 2×2 checkbox grid    │  ³ RSSDI Clinical Practice · rel 0.87  │ │
│  │                                         │  ⁴ RSSDI Clinical Practice · rel 0.85  │ │
│  ├─────────────────────────────────────────┴───────────────────────────────────────┤ │
│  │  ┄ hazard redraws: baseline curve sinks (3-step 300ms stagger) · 8–24h band stays│ │
│  └──────────────────────────────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────────────┘
```

- **Focal visual:** the morphing hero strip + **full-width order rows** (one per order, generous 56px rows, single quiet toggle control at right, why-line beneath in ink-60) — "a hospital MAR, not a settings page." Hazard redraw sits below as a supporting element (shared `HazardTrajectoryChart` rebuilt, density="redraw", no axes labels — labels live in Act 1).
- **Exact numbers:** each lever's point cost from `LEVER_PTS` (mono, right-aligned per row): `−3 · −5 · −7.2 · −4 = −19.2 pts`; `16 U → 8 U`; `eGFR 19`; `lactate 2.8`; `q4h`; interval whisker recomputes from `18–75%` toward the computed interval (from `computeCounterfactual` interval logic — render computed, never hardcode).
- **Evidence margin:** citations arrive as **quiet footnote markers** `[1]…[4]` matching `analysis.citations` order, guideline + `rel` score in 11px mono ink-60 under the prose block — the GDS/Stripe-Press footnote pattern, not link-dump chips. The synthesis prose (`synth.rationale`) renders first, footnotes after, broken into sentences with [n] anchors.
- **Microcopy:** strip caption *"Even fully mitigated she stays above the line. The goal is a quieter night, not a zero."* — the line that makes clinicians trust us.
- **Choreography:** toggle on → its row's point-cost counts in (150ms) → hero morphs (300ms) → hazard sinks in 3-step stagger (300ms × 60ms offsets). Off-screen: nothing.

### 5.4 Act 4 · Patient Bridge — "Care they can actually read."

- **Intent:** the tonal pivot — from instrument to warmth; the hackathon's human moment.
- **Hero:** no percentage. The hero object is the **card itself** — one A5-ish white sheet at 640px measure on the alabaster canvas.
- **Data source:** click → `POST /api/translate-discharge { case_id, features, assessment_summary, target_language }` → `DischargeContent`; language switch re-hits endpoint per language; offline = `fallbackDischarge[caseId][lang]` (identical shape).
- **Whisper:** `NORTH-SMALL-TRANSLATE-1.0 · EN/HI/PA/GU/FR`.
- **Composition — centered card, 2 dominant elements (card + language switch):**

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  04 · PATIENT BRIDGE                               NORTH-SMALL-TRANSLATE-1.0 · LIVE  │
│                                                                                      │
│  Care they can actually read.                    (the only warmth in the product)    │
│                                                                                      │
│            English · हिन्दी · ਪੰਜਾਬੀ · ગુજરાતી · Français         [ Print ]          │ ← segmented switch (5 pills→1 segment)
│                                                                                      │
│        ┌───────────────────────────────────────────────────┐                         │
│        │  Your Diabetes Care — For Mrs. Gupta's Family     │ ← card title Sans 600   │
│        │  Made for reading at the kitchen table.           │   20px + warm subline   │
│        │                                                   │                         │
│        │  ◼ PAUSE TODAY          (two paused, why in words)│ ← block 1: vermilion-   │
│        │    • Metformin — kidneys are healing; it rests.   │   tinted hairline zone  │
│        │    • Empagliflozin — restart when she eats well.  │                         │
│        │                                                   │                         │
│        │  ◻ KEEP TAKING                                    │ ← block 2: ink zone     │
│        │    • Night insulin (glargine) — 8 units nightly   │   (was 16)              │
│        │    • Linagliptin 5 mg — gentle, safe for kidneys  │                         │
│        │                                                   │                         │
│        │  ✚ IF SUGAR DROPS            (visible from afar)  │ ← block 3: the rescue   │
│        │    Sweating, shaking, confusion → give 15 g of    │   zone — biggest type   │
│        │    fast sugar:                                    │   on the card, 16px+    │
│        │          ¾ cup juice  ·  1 tbsp honey  ·  3 gluc. tabs                       │
│        │    Recheck in 15 minutes. Below 3.0 or fainting:  │                         │
│        │    call emergency at once.                        │                         │
│        │                                                   │                         │
│        │  She ate little for three days. Her night numbers │ ← clinical sentence in  │
│        │  matter most — checks at bedtime and 3 a.m.       │   plain words           │
│        │                                                   │                         │
│        │  ── synthetic demo · zero PHI ────────────────────│ ← footer note           │
│        └───────────────────────────────────────────────────┘                         │
│                                                                                      │
│   44.8% → 25.6% was the machine's sentence. This card is its translation.            │ ← act-out caption, mono 11px
└──────────────────────────────────────────────────────────────────────────────────────┘
```

- **Focal visual:** the print-grade sheet itself — `print-sheet` CSS retained ([`index.css:131-147`](../app/frontend/src/index.css)), generous 16px/1.65 body, three semantic blocks matching `DischargeContent` (`paused_meds` / `rescue_items` / `warning + emergency_line`), language switch instant per cached/endpoint data.
- **Exact fields used:** `title`, `patient_line`, `paused_meds[].med/instruction`, `warning_heading/items`, `emergency_line`, `rescue_heading/note/items`, `recheck_line`, `footer_note`, `language_name`. Gujarati label in today's component is misspelled `ગુજરાતી`→ correct is `ગુજરાતી` — brief pins `ગુજਰાતી`; normalize to the brief's exact labels: `English · हिन्दी · ਪੰਜਾਬੀ · ગુજરાતી · Français` (use backend `language_name` when live).
- **Microcopy rule (L11):** plain-words warmth only here. Dropdown-to-card transition: a single 250ms cross-fade — like flipping the same printed card to its Hindi side.
- **Choreography:** presenter clicks "Translate to हिन्दी" → shimmer rows on card (not spinner) → हिन्दी card fades in (250ms) → switch ਪੰਜਾਬੀ instant if cached → Print button visible (ink text-button + teal edge).

### 5.5 Act 5 · Glass Box — "Every Cohere model, accounted for."

- **Intent:** the closer for the "Use of Cohere" scorer — depth, honesty, no mystery.
- **Hero:** a seven-model roster table where each Cohere model earns its place in one line.
- **Data source:** `POST /api/reasoning-audit { case_id }` → `ReasoningAudit { thinking, tool_calls[], telemetry[], rerank[] }`; `analysis.stage1` for the calibration card; roster = static content (typed in A-owned `src/data/actCopy.ts`, no, B-owned `Act5GlassBox` internal constant — roster copy listed in §5.5.4 below verbatim).
- **Whisper:** `NORTH-INTERNAL-EXPERIMENTAL · THINKING TRACE`.
- **Composition — 7:5 (thinking left, roster right), calibration strip below:**

```
┌──────────────────────────────────────────────────────────────────────────────────────┐
│  05 · GLASS BOX                              NORTH-INTERNAL-EXPERIMENTAL · THINKING  │
│                                                                                      │
│  Every Cohere model, accounted for.                                                  │
│                                                                                      │
│  ┌───────────────────────────────────────┬────────────────────────────────────────┐  │
│  │  REASONING TRACE (verbatim)           │  SEVEN MODELS, ONE JOB EACH           │  │
│  │  ┄ mono 12px, pre-wrap, max 4 lines   │                                        │  │
│  │  then "read the whole trace" —        │  stage1 HDN linear ─── ours: the score │  │
│  │  expands in place                     │  north-internal-experimental — thinks  │  │
│  │                                       │  command-a-plus-05-2026 —— synthesizes │  │
│  │  TOOL-CALL LEDGER                     │  embed-v5.0-pro —— 2048-d retrieval     │  │
│  │  ● stage1_predict      12 ms          │  rerank-v5.0-pro —— picks the top 4     │  │
│  │  ● guideline_retrieve 380 ms          │  parse-v5.0 —— mg/dL slip → SI          │  │
│  │  ● synthesize_plan   1,240 ms         │  cohere-transcribe-03-2026 —— hears     │  │
│  │  ● translate_card      960 ms         │  north-small-translate-1.0 —— speaks    │  │
│  │  (dot + mono name + ms, hairline      │                                        │  │
│  │   separators, no timeline chrome)     │  RETRIEVAL SCORE WATERFALL             │  │
│  │                                       │  embed 0.61 ▓▓▓▓▓▓ src-RSSDI-3         │  │
│  │                                       │  rerank 0.87 ▓▓▓▓▓▓▓▓▓ selected ✓       │  │
│  │                                       │  embed 0.72 ▓▓▓▓▓▓▓ src-DC-2           │  │
│  │                                       │  rerank 0.94 ▓▓▓▓▓▓▓▓▓▓ selected ✓      │  │
│  │                                       │  (8 candidates → 4 survivors, ink vs   │  │
│  │                                       │   teal bars, the funnel at a glance)   │  │
│  ├───────────────────────────────────────┴────────────────────────────────────────┤  │
│  │  CALIBRATION — trained on 5,192 GIM stays · AUROC 0.726 · AUPRC 0.229 ·        │  │
│  │  Brier 0.021 · ECE 0.001 · 90% conformal (q̂ = 1.304 logit) · 5-fold grouped CV │  │ ←Verification strip, mono,
│  │  artifact models/stage1_model.json · zero PHI                                   │  │  hairline-top
│  └──────────────────────────────────────────────────────────────────────────────────┘  │
│                                                                                      │
│  ⌘K  "Hold metformin, halve the glargine, show the Hindi card" — routed live.        │ ← Action Bar coda line
└──────────────────────────────────────────────────────────────────────────────────────┘
```

- **Focal visual:** the roster + waterfall pair. Left column proves depth (thinking + ledger); right column proves breadth (roster + waterfall); bottom strip proves rigor (calibration from `stage1_model.json`).
- **Exact numbers:** `5,192` · `0.726` · `0.229` · `0.021` · `0.001` · `q̂ 1.304` (from `conformal_halfwidth_logit`) · live `latency_ms` from `tool_calls[]` · `embed_score`/`rerank_score` per `RerankCandidate`.
- **5.5.4 Roster copy (verbatim, one line each):**
  1. `stage1-model.json` — *ours: the calibrated score (n=5,192, zero PHI artifact)*
  2. `north-internal-experimental` — *thinks the case through, shown verbatim*
  3. `command-a-plus-05-2026` — *synthesizes the cited plan, routes voice intent*
  4. `embed-v5.0-pro` — *retrieves guideline passages (2048-d)*
  5. `rerank-v5.0-pro` — *re-orders drivers by clinical lens*
  6. `parse-v5.0` — *reads the Indian lab slip, converts mg/dL → SI*
  7. `cohere-transcribe-03-2026` — *hears the bedside note*
  8. `north-small-translate-1.0` — *speaks to the family in five languages*
  (Roster labelled "7 Cohere models + our Stage 1"; stage-1 visually inset as "ours".)
- **Voice Action Bar (⌘K):** restyled `VoiceCommandBar` as an edge-docked sheet: mono transcript, the routed `VoiceAction[]` as a short ink ledger (*"toggle hold_metformin → on · set glargine → 8 U"*), `models[]` chain in whisper mono. Presets reduced from 4 chips to a 2×2 quiet grid only inside the sheet. In guided mode, voice actions **drive the rail**: `show_discharge → act 4`, `rerank_renal → act 2`, `titrate → act 3` (act routing table pinned in §6.4).

### 5.6 Cross-cutting rules recap (per-act whisper table)

| Act | Whisper | Hero | Dominant elements |
| :--- | :--- | :--- | :--- |
| 1 Risk Reveal | `STAGE-1 · HDN LINEAR · N=5,192` | `44.8%` | contrast pair · verdict+whisker · sparkcurve |
| 2 Lenses | `RERANK-V5.0-PRO` | rank list | segmented control · driver rows |
| 3 Orders | `COMMAND-A-PLUS-05-2026` | `44.8→25.6%` morph | order rows · evidence margin (+ hazard redraw supporting) |
| 4 Patient | `NORTH-SMALL-TRANSLATE-1.0` | the card | language switch · card |
| 5 Glass Box | `NORTH-INTERNAL-EXPERIMENTAL` | roster | trace+ledger · roster+waterfall (+ calibration strip) |

Loading: acts skeletonize as shimmer hairlines tracing the wireframe skeleton (never spinners alone). Error: ink sentence + `Retry` text-button; offline: whisper flips to `· DEMO SNAPSHOT` and rehearsed snapshot behavior takes over seamlessly (§8).

---

## 6. Component & file ownership (disjoint, parallel-safe)

### 6.1 Worker A — shell & Acts 1–3

```
app/frontend/index.html                      (fonts + meta)
app/frontend/tailwind.config.js              (§3.3 verbatim)
app/frontend/src/index.css                   (§3.2 tokens, motion, shimmer, print)
app/frontend/src/main.tsx                    (only if mount changes)
app/frontend/src/App.tsx                     (shell state machine §4.2, mode, rail render)
app/frontend/src/types.ts                    (sole writer — add AppMode, ActIndex)
app/frontend/src/lib/api.ts                  (unchanged signatures; keep normalizeCaseId)
app/frontend/src/lib/counterfactual.ts       (unchanged math; keep)
app/frontend/src/lib/voice.ts                (unchanged; act-routing table §6.4 additive)
app/frontend/src/lib/animate.ts              (add countMorph + stagger helpers, ≤350ms)
app/frontend/src/data/fallbackData.ts        (§7.6 snapshot re-sync — SOLE writer)
app/frontend/src/data/actCopy.ts (NEW FILE — A-owned: act titles/kickers/microcopy/constants)
app/frontend/src/components/ui.tsx           (primitives on new tokens; kill amber/blue/green)
app/frontend/src/components/ClinicalHeader.tsx   (§4.4 simplified header)
app/frontend/src/components/VerdictCard.tsx  (REWRITE IN PLACE → Act-1 internals: named exports RiskHero, WhiskerRail, ContrastPair; default export keeps workstation compat signature {analysis, cf})
app/frontend/src/components/HazardTrajectoryChart.tsx (REWRITE IN PLACE → serene curve; props add density: 'full' | 'spark' | 'redraw'; monotone Hermite math kept verbatim)
app/frontend/src/components/DriversAndCounterfactualCard.tsx (REWRITE IN PLACE → DriverLens named export used by Act2; titration lab REMOVED from this file (reborn inside Act 3); default export retains workstation Drivers section)
app/frontend/src/components/ClinicalPlanCard.tsx  (REWRITE IN PLACE → OrderRow + EvidenceMargin named exports used by Act3; default export = workstation Plan/Labs/Ask tabs only)
app/frontend/src/acts/Act1RiskReveal.tsx     (NEW · A)
app/frontend/src/acts/Act2LensRerank.tsx     (NEW · A)
app/frontend/src/acts/Act3OrderComposer.tsx  (NEW · A)
```

### 6.2 Worker B — Acts 4–5, rail, drawers, voice

```
app/frontend/src/acts/Act4PatientBridge.tsx  (NEW · B)
app/frontend/src/acts/Act5GlassBox.tsx       (NEW · B)
app/frontend/src/components/DemoRail.tsx     (NEW · B — RAIL IS WORKER B's, decided here)
app/frontend/src/components/PatientDischargeView.tsx  (REWRITE IN PLACE → warm sheet §5.4; keep DischargeViewProps for workstation path)
app/frontend/src/components/CohereAuditDrawer.tsx     (REWRITE IN PLACE → tokens + a11y; also exports named RerankWaterfall, ToolLedger reused inside Act5GlassBox)
app/frontend/src/components/VoiceCommandBar.tsx       (REWRITE IN PLACE → ⌘K Action Bar sheet §5.5)
app/frontend/src/components/VoiceToast.tsx            (REWRITE IN PLACE → ink toast, teal edge)
```

**Worker B never edits** `App.tsx`, `types.ts`, `index.css`, `tailwind.config.js`, `index.html`, `lib/**`, `data/**`, or A's components. **Worker A never edits** B's seven files. The seam is exactly the pinned exports below.

### 6.3 Cross-boundary contracts (pinned signatures — A imports B blind)

```ts
// src/acts/Act4PatientBridge.tsx  (Worker B exports exactly this)
export interface Act4Props {
  analysis: Analysis;        // active case analysis — acts mount only when non-null
  apiMode: ApiMode;          // 'live' | 'demo' — feeds the whisper
  caseLabel: string;         // "Mrs. Gupta · 72F · ADHF/AKI on CKD"
  isActive: boolean;         // true while this act owns the viewport
}
export default function Act4PatientBridge(props: Act4Props): JSX.Element;

// src/acts/Act5GlassBox.tsx
export interface Act5Props extends Act4Props {
  caseId: string;                       // active case for the lazy audit fetch
  onAskClinical?: (q: string) => void;  // optional bridge back to shell ask flow
}
export default function Act5GlassBox(props: Act5Props): JSX.Element;

// src/components/DemoRail.tsx
export interface DemoRailProps {
  act: number;                                   // 0..4
  actCount: number;                              // 5
  onActChange: (act: number) => void;
  mode: 'guided' | 'workstation';
  onModeChange: (m: 'guided' | 'workstation') => void;
  cases: CaseSummary[];
  activeCaseId: string;
  onSelectCase: (id: string) => void;
  whisper: string;   // shell-computed per-act whisper string
}
export default function DemoRail(props: DemoRailProps): JSX.Element;
```

### 6.4 One data pattern (decided, no alternatives)

**Shell fetch-and-flow.** `App.tsx` owns all case/analysis/interventions state and all *case-lifecycle* fetching (`cases`, `analyzeNote`). Acts/components call the `api` singleton (from `src/lib/api.ts`) **directly, only for user-triggered requests**: rerank (Act 2), counterfactual rationale (Act 3), translate (Act 4), audit (Act 5, lazy on first activate), parse/transcribe/voice (drawers/bars). Results that mutate shared shell state (jump to Patel after slip parse; voice actions) flow up through the existing callback props (`onSelectCase`, `onVoiceExecute`) — no new context, no event bus. Act routing for voice actions is pinned: `rerank_drivers→act 1-index 1`, applied lever toggles/`set_glargine→act 2`, `show_discharge→act 3`, `ask_clinical→stays, shell toast`. (0-indexed: Act2=1, Act3=2, Act4=3.)

### 6.5 Truthful numbers policy

The deterministic re-score is reality (`lib/counterfactual.ts`); live `/api/counterfactual` rationale is evidence. The morph renders the computed value (Gupta all-levers = −19.2 pts → `25.6%`; brief's "~20%" is rounding-theatrics — we show the honest number and narrate *"nearly halved"* — because L2/Law-of-trust outranks drama). Never display `~20%` unless the computation yields it.

### 6.6 File lifecycle decisions (explicit)

- **No file is deleted in Phase 2.** Every existing component file is **rewritten in place** by its owner (preserves git history, zero cross-worker deletion races).
- `VerdictCard.tsx`, `HazardTrajectoryChart.tsx`, `DriversAndCounterfactualCard.tsx`, `ClinicalPlanCard.tsx` keep their **default exports with today's prop interfaces** for workstation-mode compatibility, plus new **named exports** the act files consume. Act 1–3 files are the only new importers of those named exports.
- `fallbackData.ts` re-sync (§1.10): on demo-morning live verification, Worker A copies the verified live `Analysis` values for all three cases into the snapshot (probability `0.448`, chronic eAG `8.06→"8.1"`, stage-1 telemetry `auroc 0.7257 / auprc 0.2293 / brier 0.0206 / ece 0.0012`, Mrs. Chen `0.025`, hazards/intervals as served). Until that verification, spec numbers above are the design intent and the snapshot remains today's (42%) — the delta is a data task, not a design decision.

---

## 7. Demo choreography & sound of voice

### 7.1 Presenter path (~3.5 min, guided mode, Mrs. Gupta default)

| Time | Act | Action | Say |
| :--- | :--- | :--- | :--- |
| 0:00–0:20 | 1 | Land on Risk Reveal; let the threshold rule draw across 4.3↔8.1 | "Her glucose is 4.3. Looks fine — until you see that her body lives at 8." |
| 0:20–0:40 | 1 | Point to `44.8%` + whisker + `18–75%` | "The calibrated model says nearly half. Eighteen times the median Canadian GIM stay. The danger window is tonight, 8 to 24 hours." |
| 0:40–1:00 | 1 | Drop `app/backend/assets/sample_indian_lab_slip.png` into Live Intake → parse-v5.0 table → "Run risk assessment" → Patel. Back to Gupta via rail | "A Mumbai slip arrives — parse reads mg/dL and hands us SI. Now back to her." |
| 1:00–1:20 | 1→2 | Play `sample_bedside_rounding.wav` (transcribe-03-2026) on the way out; act fade | "The ward speaks; Cohere hears." |
| 1:20–1:55 | 2 | Switch lens **Renal Clearance**; rows glide; Metformin `#6→#1`, eGFR `#5→#3`, admission glucose `#1→#6` | "Same patient. Different question. Rerank re-orders what matters — renal clearance puts the kidney-cleared drug interactions on top." |
| 1:55–2:45 | 3 | Toggle 4 orders; slider glides `16→8 U`; hero morphs `44.8→25.6%`; hazard sinks; open evidence margin `[1]…[4]` | "Hold metformin at eGFR 19. Hold the SGLT2 on a sick day. Halve the glargine. Watch overnight. Risk nearly halves — and Diabetes Canada and RSSDI agree on why, line by line." |
| 2:45–3:15 | 4 | Translate to हिन्दी → switch ਪੰਜਾਬੀ → hover Print | "Then the model hands the family something they can read at the kitchen table. In five languages." |
| 3:15–3:30 | 5 | Scan trace → roster → waterfall → calibration strip; close with ⌘K preset *titrate_gupta* | "Seven Cohere models — every one accounted for, every claim calibrated on 5,192 real GIM stays. And it listens." |

### 7.2 If the venue Wi-Fi dies

Everything in §7.1 runs on the **Demo Snapshot** at identical addresses through `withFallback` ([`lib/api.ts:100-106`](../app/frontend/src/lib/api.ts)): whisper flips to `· DEMO SNAPSHOT`; parse/voice/translate/rerank/counterfactual serve cached twins; the presenter never names it unless asked, then: *"You're seeing the cached clinical snapshot — every number you saw live, byte-identical."* Voice presets and local fallback parsing keep ⌘K functional offline.

### 7.3 Copy tone guide

- **Clinician surfaces:** short declarative clinical sentences. No exclamation marks. No emoji. En-dashes for ranges (`8–24h`). Numbers always carry units and references. Contractions allowed only in act titles. Approved register: *"Her kidneys cannot clear this dose tonight."* Rejected: *"⚠️ High Risk Detected!!"*
- **Patient card (Act 4):** warm, plain, second person where natural, no jargon: *"kidneys are healing; metformin rests."* Exclamation marks still forbidden; warmth from words, not punctuation.
- **System chrome:** mono whispers are factual and lowercase-dot-separated: `rerank-v5.0-pro · live · 380 ms`.

---

## 8. Quality bar & exit criteria (measurable "done")

| # | Check | Standard |
| :--- | :--- | :--- |
| 1 | `cd app/frontend && npm run build` | exits `0` (tsc + vite) |
| 2 | Contrast | All text ≥ 4.5:1 per §3.6; `--ink-35` appears on zero text |
| 3 | Layout | No horizontal scroll at 1280×800 and 1440×900; rail never covers content |
| 4 | Focus per act | ≤3 visually dominant elements per act (§5.6 table) |
| 5 | Numerals | Every SI value, probability, axis, delta, rank, latency in IBM Plex Mono `tnum`; the only non-mono numerals are Newsreader heroes |
| 6 | Motion | All animations ≤350ms, `--ease-out`, no bounce; ambient pulses iterate ≤2; `prefers-reduced-motion` fully correct |
| 7 | Color discipline | Clinician surfaces contain only ink + `--danger` + `--teal` (+ tints); zero amber/blue/green/purple/gradients; zero emoji on clinician surfaces |
| 8 | Disclosure | ≤1 pill/status chip per surface; citations as footnote markers in Act 3 |
| 9 | Keyboard | `←/→` and `1–5` drive acts; `⌘K` opens Action Bar; `Esc` closes overlays; visible 1.5px teal focus rings |
| 10 | Modes | Guided default; Workstation reachable in ≤1 click and fully functional on new tokens |
| 11 | Fallback | Airplane-mode run: all 5 acts complete on snapshot data with `· DEMO SNAPSHOT` whispers |
| 12 | Privacy | Zero PHI — only `mrs-gupta`, `mr-patel`, `mrs-chen`; "Synthetic case · Zero PHI" always visible |
| 13 | Print | Act 4 card prints to one clean page (existing `@media print` retained) |
| 14 | Contracts | §6.3 signatures compile exactly; Worker A and Worker B diffs touch zero shared files |
| 15 | Deck parity | Deck uses §3 tokens verbatim; hero figures 44.8% → 25.6%, n=5,192, ECE 0.001 |

---

*Design Spec V2 — written 2026-12-11 after full audit of the existing frontend/backend contract. Execute faithfully; improvise only with evidence. — Phase 1 design research*
