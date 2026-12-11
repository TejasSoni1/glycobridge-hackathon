import type { Analysis, CounterfactualResult, HazardPoint, Interventions, MonitoringCadence, RiskTier } from '../types';

// ---------------------------------------------------------------------------
// Stage 1 local re-score — deterministic, monotone, calibrated logit shift.
// GlucoGuard Stage 1 Ensemble (hidden-test AUROC 0.827 · R² 0.150 · Emax 0.099
// · Eavg 0.014 · slope 1.326) ships a calibrated probability against a 2.5%
// ward base rate, so the counterfactual re-score runs in LOG-ODDS space: every
// engaged lever subtracts a fixed logit shift from logit(P(hypo ≤72h)) and the
// headline is the sigmoid of the shifted log-odds. Monotone by construction —
// a lever can only lower the estimate, and stacked levers add in logit space
// instead of double-counting percentage points. The clinician retains the
// decision; the "Synthesize Cited Rationale" button separately asks Command A
// for the cited rationale.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Risk-stratified monitoring cadence — the 4 clinical tiers every risk value
// maps onto. Pure function of probability so the ward map, Act 3 sliders, and
// the plan card all derive the identical cadence from the same number.
// Calibrated gates: 15% critical · 8% action threshold (severe) · 4% moderate.
// ---------------------------------------------------------------------------

/** Map a 72h hypoglycemia probability onto its clinical risk tier. */
export function riskTierFor(probability: number): RiskTier {
  if (probability >= 0.15) return 'critical';
  if (probability >= 0.08) return 'severe';
  if (probability >= 0.04) return 'moderate';
  return 'low';
}

const CADENCE_BY_TIER: Record<RiskTier, Omit<MonitoringCadence, 'tier'>> = {
  critical: {
    label: 'Critical — intensive surveillance',
    poc_interval: 'q1–2h POC glucose',
    lab_interval: 'q4–6h BMP / Cr / K+',
    labs_recommended: [
      'BMP q4–6h (creatinine + potassium)',
      'Creatinine + K+ with each BMP until AKI plateaus',
      'Stat serum ketones (BHB) if SGLT2i on board',
    ],
    escalation: 'Attending + endocrine notify now; 1:1 overnight watch for the 8–24h insulin peak.',
  },
  severe: {
    label: 'Severe — close surveillance',
    poc_interval: 'q2–4h POC glucose',
    lab_interval: 'q8–12h Cr / electrolytes',
    labs_recommended: [
      'Creatinine + electrolytes q8–12h',
      'Morning BMP daily while intake reduced',
      'Confirm potassium with next BMP',
    ],
    escalation: 'Flag at rounds; endocrine consult within 24h; escalate any POC < 4.0 mmol/L.',
  },
  moderate: {
    label: 'Moderate — structured checks',
    poc_interval: 'q4–6h (AC + HS)',
    lab_interval: 'q24h morning BMP',
    labs_recommended: [
      'Morning BMP q24h',
      'Pre-meal (AC) + bedtime (HS) POC series',
      'Recheck creatinine with morning BMP',
    ],
    escalation: 'Reassess at morning rounds; escalate if intake falls or any POC < 4.0 mmol/L.',
  },
  low: {
    label: 'Low — routine surveillance',
    poc_interval: 'q6–8h routine',
    lab_interval: 'Routine / PRN',
    labs_recommended: ['Routine daily BMP as clinically indicated', 'PRN POC glucose if symptomatic'],
    escalation: 'Routine care; escalate only on symptoms, a new NPO order, or medication change.',
  },
};

/** The risk-stratified monitoring cadence for one 72h hypoglycemia probability. */
export function computeMonitoringCadence(probability: number): MonitoringCadence {
  const tier = riskTierFor(probability);
  return { tier, ...CADENCE_BY_TIER[tier] };
}

// ---------------------------------------------------------------------------
// Suraksha Risk Index — the primary 0–100 clinical acuity score. A sigmoid
// squash of the calibrated logit anchored so the 8% action threshold maps to
// exactly 50/100 (slope 1.6). MUST match the backend implementation 1:1.
// Verified anchors: 15.3% → 76 · 22.2% → 87 · 2.7% → 14 · 8% → 50 · 6.2% → 39.
// ---------------------------------------------------------------------------

export function computeRiskScore100(probability: number): number {
  const p = Math.min(Math.max(probability, 1e-4), 1 - 1e-4);
  if (p >= 0.99) return 99;
  const logitP = Math.log(p / (1 - p));
  const logitRef = Math.log(0.08 / 0.92); // exact 8% action threshold = 50 / 100
  const score = 100 / (1 + Math.exp(-1.6 * (logitP - logitRef)));
  return Math.max(1, Math.min(99, Math.round(score)));
}


/** Log-odds shift per lever, fitted against the calibrated GlucoGuard Stage 1
 *  Ensemble (2.5% ward base rate, 8% action threshold). Each value is the
 *  reduction in logit(P(hypo ≤72h)) when that lever engages; levers only count
 *  when the case's own med list permits them, exactly as the guardrail red
 *  logic gates them.
 *
 *  Live calibrated deltas at the demo bases:
 *  Mrs. Gupta (base 15.3%): metformin + empagliflozin + q4h POCT + glargine
 *  16→8 = 1.006 logits → 6.2% (−9.1 pts), stepping critical q1–2h across the
 *  8% action threshold down to moderate q4–6h. Mr. Patel (base 22.2%): SU hold
 *  + q4h POCT + glargine 22→11 = 1.752 logits → 4.7% (−17.5 pts). Additive in
 *  logit space stays monotone: every engaged lever only lowers the estimate. */
export const LEVER_LOGIT = {
  metformin: 0.2,
  empagliflozin: 0.25,
  sulfonylurea: 1.1,
  poct: 0.3,
  perUnitGlargine: 0.032,
};

/** Marginal cost of each lever in 0–100 Suraksha Risk Index points, computed
 *  per case by Act 3 through computeCounterfactual (see leverScoreDelta in
 *  Act3OrderComposer): the per-row point costs are the TRUE score-space
 *  marginals of engaging exactly one lever at the case's own calibrated base,
 *  so the order rows read in the same units as the hero morph (Gupta
 *  76 → 39 = −37 pts). Score deltas are non-linear in probability (levers
 *  add in logit space), so the joint hero delta can be steeper than the sum
 *  of the per-row marginals — that non-linearity is honest and expected.
 *  The authoritative re-score remains computeCounterfactual's logit shift. */

/** Time shape of the reduction: insulin/SU effects crest in the 8–24h window.
 *  Re-normalized so the 72h endpoint carries the FULL shift (w = 1.0) and the
 *  hazard's last point equals the headline probability exactly. */
const TIME_WEIGHT: Record<number, number> = { 0: 0.55, 8: 1.0, 24: 1.2, 48: 0.85, 72: 1.0 };

/** Upper conformal bound follows the point estimate at 55% of the shift, so the
 *  band does not collapse onto the point estimate. */
const UPPER_SHIFT_FACTOR = 0.55;
/** q4h POCT narrows the 90% band: 0.55 in logit space on the headline interval,
 *  0.6 on each hazard point. */
const POCT_INTERVAL_SHRINK = 0.55;
const POCT_HAZARD_SHRINK = 0.6;
/** Residual hazard width when POCT is not engaged. */
const HAZARD_WIDTH_SHRINK = 0.85;
/** Renderable probability band. */
const PROB_FLOOR = 0.001;
const PROB_CEIL = 0.99;
/** The lower conformal bound never reads as "impossible". */
const INTERVAL_FLOOR = 0.003;

/** logit(p) = ln(p / (1 − p)) — the calibrated model's native scale. */
function logit(p: number): number {
  return Math.log(p / (1 - p));
}

/** sigmoid(z) = 1 / (1 + e^−z) — inverse of logit. */
function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-z));
}

/** Keep a probability inside the renderable (0.001, 0.99) band. */
function clampProb(p: number): number {
  return Math.min(PROB_CEIL, Math.max(PROB_FLOOR, p));
}

/** Carry the 90% conformal band into the counterfactual: both bounds take the
 *  same logit shift as the headline (upper bound at 55% strength), after the
 *  logit half-width is tightened by 0.55 when dense q4h POCT is ordered. */
function shiftInterval(interval: [number, number], totalShift: number, poct: boolean): [number, number] {
  // Clamp before logit so a 0/1 bound can never poison the band with ±∞.
  let loZ = logit(Math.min(PROB_CEIL, Math.max(PROB_FLOOR, interval[0])));
  let hiZ = logit(Math.min(PROB_CEIL, Math.max(PROB_FLOOR, interval[1])));
  if (poct) {
    const mid = (loZ + hiZ) / 2;
    const half = ((hiZ - loZ) / 2) * POCT_INTERVAL_SHRINK;
    loZ = mid - half;
    hiZ = mid + half;
  }
  return [sigmoid(loZ - totalShift), sigmoid(hiZ - totalShift * UPPER_SHIFT_FACTOR)];
}

export function computeCounterfactual(a: Analysis, iv: Interventions): CounterfactualResult {
  const meds = a.meds;
  const poct = iv.q4h_poct_monitoring;
  let totalShift = 0;

  if (iv.hold_metformin && meds.metformin) totalShift += LEVER_LOGIT.metformin;
  if (iv.hold_empagliflozin && meds.empagliflozin) totalShift += LEVER_LOGIT.empagliflozin;
  if (iv.hold_sulfonylurea && meds.sulfonylurea) totalShift += LEVER_LOGIT.sulfonylurea;
  if (poct) totalShift += LEVER_LOGIT.poct;

  const glargineHeld = Math.max(0, meds.glargine_baseline_units - iv.glargine_units);
  totalShift += glargineHeld * LEVER_LOGIT.perUnitGlargine;

  const basePct = a.probability_72h * 100;
  const prob = clampProb(sigmoid(logit(a.probability_72h) - totalShift));
  const probPct = prob * 100;
  const deltaPts = Math.round((probPct - basePct) * 10) / 10;

  // The band keeps the model's calibration shape, then is nudged so it always
  // brackets the point estimate.
  const [rawLo, rawHi] = shiftInterval(a.conformal_interval_90, totalShift, poct);
  const lo = Math.min(prob, Math.max(INTERVAL_FLOOR, rawLo));
  const hi = Math.max(prob, Math.min(PROB_CEIL, rawHi));

  // Counterfactual hazard trajectory: the same logit shift, scaled per point by
  // its time weight so the 8–24h peak window visibly flattens first. t = 72
  // carries weight 1.0, so its p is the headline probability by construction.
  const hazard: HazardPoint[] = a.hazard.map((pt) => {
    if (pt.p <= 0.002) return { t: pt.t, p: 0, lo: 0, hi: 0 };
    const cfP = sigmoid(logit(pt.p) - totalShift * (TIME_WEIGHT[pt.t] ?? 0.8));
    const width = ((logit(pt.hi) - logit(pt.lo)) / 2) * (poct ? POCT_HAZARD_SHRINK : HAZARD_WIDTH_SHRINK);
    const z = logit(cfP);
    return {
      t: pt.t,
      p: cfP,
      lo: Math.min(cfP, Math.max(PROB_FLOOR, sigmoid(z - width))),
      hi: Math.max(cfP, Math.min(PROB_CEIL, sigmoid(z + width))),
    };
  });

  return {
    probability: prob,
    // One decimal — the calibrated deltas are fractional (−9.1, not −9), and
    // Math.round at the source keeps float noise from leaking into the render.
    delta_pts: deltaPts === 0 ? 0 : deltaPts,
    interval: [lo, hi],
    hazard,
    // Act 3 live-updates the monitoring cadence as sliders move (P0 re-strat).
    monitoring_cadence: computeMonitoringCadence(prob),
  };
}

export function defaultInterventions(a: Analysis): Interventions {
  return {
    hold_metformin: false,
    hold_empagliflozin: false,
    hold_sulfonylurea: false,
    q4h_poct_monitoring: false,
    glargine_units: a.meds.glargine_baseline_units,
  };
}

export function hasActiveLever(iv: Interventions, a: Analysis): boolean {
  const def = defaultInterventions(a);
  return (
    iv.hold_metformin !== def.hold_metformin ||
    iv.hold_empagliflozin !== def.hold_empagliflozin ||
    iv.hold_sulfonylurea !== def.hold_sulfonylurea ||
    iv.q4h_poct_monitoring !== def.q4h_poct_monitoring ||
    iv.glargine_units !== def.glargine_units
  );
}
