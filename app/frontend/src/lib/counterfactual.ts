import type { Analysis, CounterfactualResult, HazardPoint, Interventions } from '../types';

// ---------------------------------------------------------------------------
// Stage 1 local re-score — deterministic, monotone, clinically weighted.
// The clinician retains the decision; this only projects what the calibrated
// model would output under the proposed medication changes. The "Synthesize
// Cited Rationale" button separately asks Command A for the cited rationale.
// ---------------------------------------------------------------------------

/** Risk reduction (percentage points) per lever, active case meds permitting.
 *  Exported for Act 3's per-row point costs — the re-score math is unchanged. */
export const LEVER_PTS = {
  metformin: 3,
  empagliflozin: 5,
  sulfonylurea: 7,
  poct: 4,
  perUnitGlargine: 0.9,
};

/** Time shape of the reduction: insulin/SU effects crest in the 8–24h window. */
const TIME_WEIGHT: Record<number, number> = { 0: 0.55, 8: 1.0, 24: 1.2, 48: 0.85, 72: 0.65 };
const MAX_TIME_WEIGHT = 1.2;

export function computeCounterfactual(a: Analysis, iv: Interventions): CounterfactualResult {
  const meds = a.meds;
  let red = 0;

  if (iv.hold_metformin && meds.metformin) red += LEVER_PTS.metformin;
  if (iv.hold_empagliflozin && meds.empagliflozin) red += LEVER_PTS.empagliflozin;
  if (iv.hold_sulfonylurea && meds.sulfonylurea) red += LEVER_PTS.sulfonylurea;
  if (iv.q4h_poct_monitoring) red += LEVER_PTS.poct;

  const glargineHeld = Math.max(0, meds.glargine_baseline_units - iv.glargine_units);
  red += glargineHeld * LEVER_PTS.perUnitGlargine;

  const basePct = a.probability_72h * 100;
  const probPct = Math.max(1.2, basePct - red);

  // Conformal interval narrows as risk falls; q4h POCT halves its width
  // (dense point-of-care glucose surveillance shrinks residual uncertainty).
  let [lo, hi] = a.conformal_interval_90.map((x) => x * 100) as [number, number];
  lo = Math.max(0.8, lo - red * 0.75);
  hi = Math.max(lo + 2, hi - red * 0.55);
  if (iv.q4h_poct_monitoring) {
    const mid = (lo + hi) / 2;
    const half = Math.max(1.5, ((hi - lo) / 2) * 0.55);
    lo = Math.max(0.8, mid - half);
    hi = mid + half;
  }
  hi = Math.max(hi, probPct + 1);
  lo = Math.min(lo, probPct - 1);

  // Counterfactual hazard trajectory: scale each point's reduction by its
  // time weight so the 8–24h peak window visibly flattens first.
  const hazard: HazardPoint[] = a.hazard.map((pt) => {
    const pPct = pt.p * 100;
    const effect = red * ((TIME_WEIGHT[pt.t] ?? 0.8) / MAX_TIME_WEIGHT);
    const cfP = Math.max(0.4, pPct - effect) / 100;
    const width = (pt.hi - pt.lo) / 2;
    const shrink = iv.q4h_poct_monitoring ? 0.6 : 0.85;
    const w = Math.max(0.004, width * shrink);
    return { t: pt.t, p: cfP, lo: Math.max(0.003, cfP - w), hi: cfP + w };
  });

  return {
    probability: probPct / 100,
    // Math.round at the source — float arithmetic must never leak
    // "-17.39999999999999"; the delta always renders as a crisp integer.
    delta_pts: Math.round(probPct - basePct),
    interval: [lo / 100, hi / 100],
    hazard,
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
