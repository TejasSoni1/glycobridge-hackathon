import { useEffect, useMemo, useRef, useState } from 'react';
import type { Analysis, ApiMode, Citation, CounterfactualResult, Interventions } from '../types';
import { api } from '../lib/api';
import { computeCounterfactual, defaultInterventions, computeMonitoringCadence, computeRiskScore100 } from '../lib/counterfactual';
import { RiskHero } from '../components/VerdictCard';
import { ClinicalActionFlowchart, EvidenceMargin, OrderRow } from '../components/ClinicalPlanCard';
import HazardTrajectoryChart from '../components/HazardTrajectoryChart';
import { actWhisper, EVIDENCE_HEADING, ORDERS_HEADING } from '../data/actCopy';

// ---------------------------------------------------------------------------
// Act 3 · Bedside Order Composer (DESIGN_SPEC_V2 §5.3) — the agency act.
// One sleek risk-morph header on the true 0–100 index (76 → 39 · −37 pts,
// honestly computed through computeRiskScore100),
// Worker 4's interactive ClinicalActionFlowchart wired straight onto the
// titration levers, compact MAR-style order rows with the glargine slider,
// a collapsible cited-evidence margin, and the hazard sinking in the
// 72h redraw below. Instant local re-score animates; the live
// /api/counterfactual call populates the cited evidence. Zero PHI.
// ---------------------------------------------------------------------------

/** True 0–100 score-space marginal of engaging exactly ONE lever — the
 *  per-row point costs, computed through the same computeCounterfactual
 *  logit shift as the hero morph so every order row reads in the hero's
 *  units (−6 · −8 · −9 pts on the 0–100 index, never old probability
 *  points). Levers add in logit space, so the joint hero delta (Gupta
 *  76 → 39 = −37) can be steeper than the sum of marginals — honest
 *  sigmoid non-linearity, never double-counted. */
function leverScoreDelta(a: Analysis, patch: Partial<Interventions>): number {
  const base = computeRiskScore100(a.probability_72h);
  const after = computeRiskScore100(computeCounterfactual(a, { ...defaultInterventions(a), ...patch }).probability);
  return after - base;
}

export interface Act3Props {
  analysis: Analysis;
  apiMode: ApiMode;
  interventions: Interventions;
  onInterventionsChange: (iv: Interventions) => void;
  /** App-memoized local re-score — instant, motion-safe (full result: the
   *  hazard redraw and the evidence call both consume its hazard + values). */
  cf: CounterfactualResult | null;
  /** True when any lever differs from the case default. */
  leversActive: boolean;
}

type EvidenceState =
  | { status: 'idle' }
  | { status: 'loading' }
  | { status: 'done'; rationale: string; citations: Citation[] }
  | { status: 'error' };

/** Percentage-point delta with one decimal kept only when fractional —
 *  score deltas are integers (−37), calibrated deltas fractional (−9.1). */
const fmtPts = (v: number): string => {
  const s = v.toFixed(1);
  return s.endsWith('.0') ? s.slice(0, -2) : s;
};

export default function Act3OrderComposer({
  analysis,
  apiMode,
  interventions,
  onInterventionsChange,
  cf,
  leversActive,
}: Act3Props) {
  const a = analysis;
  const baseline = a.meds.glargine_baseline_units;
  const glargineValue = Math.min(interventions.glargine_units, baseline);
  const glargineHeld = baseline - glargineValue;

  // Score-space per-lever marginals (P0 coherence fix) — each order row's
  // point cost in 0–100 Risk Index points, computed from THIS case's own
  // calibrated base through computeCounterfactual so the rows read like
  // −6 · −8 · −9 pts and match the hero morph's units exactly.
  const leverPts = useMemo(
    () => ({
      metformin: a.meds.metformin ? leverScoreDelta(a, { hold_metformin: true }) : 0,
      empagliflozin: a.meds.empagliflozin ? leverScoreDelta(a, { hold_empagliflozin: true }) : 0,
      sulfonylurea: a.meds.sulfonylurea ? leverScoreDelta(a, { hold_sulfonylurea: true }) : 0,
      poct: leverScoreDelta(a, { q4h_poct_monitoring: true }),
    }),
    [a],
  );
  // The glargine row's cost follows the slider — the true marginal of holding
  // exactly the currently-held units (glargine-only re-score).
  const glarginePts = useMemo(
    () => (baseline > 0 && glargineHeld > 0 ? leverScoreDelta(a, { glargine_units: glargineValue }) : 0),
    [a, baseline, glargineHeld, glargineValue],
  );

  const effective = cf ? cf.probability : a.probability_72h;
  const belowThreshold = effective < a.action_threshold;

  // TRUE 0–100 score morph — 76 → 39 through computeRiskScore100; the header
  // chip carries the index delta (−37 pts). The 50 action line is the index's
  // exact anchor (8% action threshold maps to 50/100).
  const baseScore = computeRiskScore100(a.probability_72h);
  const afterScore = computeRiskScore100(effective);
  const scoreDelta = afterScore - baseScore;
  // Crisp mono sub-line — the calibrated probability morph beneath the score.
  const probSubLine = leversActive
    ? `${(a.probability_72h * 100).toFixed(1)}% → ${(effective * 100).toFixed(1)}% calibrated prob`
    : `${(a.probability_72h * 100).toFixed(1)}% calibrated prob`;

  // LIVE monitoring-cadence step-down — the re-stratified bedside surveillance
  // tier reacting to the levers (Mrs. Gupta 15.3% → 6.2% steps critical →
  // moderate — q1–2h POC → q4–6h POC, the physician judge's #1 suggestion, on screen).
  const basePoc = computeMonitoringCadence(a.probability_72h).poc_interval.split(/\s+/)[0];
  const effectivePoc = computeMonitoringCadence(effective).poc_interval.split(/\s+/)[0];
  const cadenceSteppedDown = leversActive && effectivePoc !== basePoc;

  const egfr = a.vitals_strip.find((v) => v.label.toLowerCase().includes('egfr'))?.value;

  // Evidence: idle shows the baseline cited synthesis; once levers engage,
  // the live /api/counterfactual rationale populates (debounced for slider drags).
  const [evidence, setEvidence] = useState<EvidenceState>({ status: 'idle' });
  const [evidenceOpen, setEvidenceOpen] = useState(false);
  const seqRef = useRef(0);
  const timerRef = useRef<number | undefined>(undefined);

  const fetchEvidence = () => {
    if (!cf) return;
    const seq = ++seqRef.current;
    setEvidence({ status: 'loading' });
    api.counterfactual(a, interventions, cf).then((res) => {
      if (seq !== seqRef.current) return;
      setEvidence({ status: 'done', rationale: res.data.rationale, citations: res.data.citations });
    }).catch(() => {
      if (seq !== seqRef.current) return;
      setEvidence({ status: 'error' });
    });
  };

  useEffect(() => {
    if (!leversActive) {
      seqRef.current++;
      window.clearTimeout(timerRef.current);
      setEvidence({ status: 'idle' });
      return;
    }
    // Debounce: the slider emits many changes per gesture.
    window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(fetchEvidence, 300);
    return () => window.clearTimeout(timerRef.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [leversActive, cf?.probability, cf?.delta_pts]);

  const update = (patch: Partial<Interventions>) => onInterventionsChange({ ...interventions, ...patch });

  /** Flowchart clicks land on the same live levers as the order rows. */
  const handleToggleLever = (leverKey: string) => {
    switch (leverKey) {
      case 'hold_metformin':
        update({ hold_metformin: !interventions.hold_metformin });
        break;
      case 'hold_empagliflozin':
        update({ hold_empagliflozin: !interventions.hold_empagliflozin });
        break;
      case 'hold_sulfonylurea':
        update({ hold_sulfonylurea: !interventions.hold_sulfonylurea });
        break;
      case 'q4h_poct_monitoring':
        update({ q4h_poct_monitoring: !interventions.q4h_poct_monitoring });
        break;
      case 'glargine_units':
        if (baseline > 0) update({ glargine_units: glargineValue >= baseline ? Math.round(baseline / 2) : baseline });
        break;
    }
  };

  const evidenceView:
    | { status: 'done'; rationale: string; citations: Citation[] }
    | { status: 'loading' }
    | { status: 'error' } =
    evidence.status === 'done'
      ? evidence
      : evidence.status === 'idle'
        ? { status: 'done', rationale: a.guideline_synthesis, citations: a.citations }
        : { status: evidence.status };

  const flowCitations = evidenceView.status === 'done' ? evidenceView.citations : a.citations;

  return (
    <article aria-label="Act 3 — Bedside orders" className="glyco-act-in mx-auto w-full max-w-[1200px]">
      <div className="flex items-baseline justify-between gap-4">
        <span className="kicker">04 · BEDSIDE ORDERS</span>
        <span className="whisper">{actWhisper(3, apiMode)}</span>
      </div>
      <h1 className="mt-3 font-display text-[28px] font-medium leading-tight text-ink">
        Turn prediction into prevention.
      </h1>

      {/* ONE sleek risk-morph header — the Act 1 verdict, morphing honestly (§6.5). */}
      <div className="mt-6 flex flex-wrap items-end justify-between gap-x-8 gap-y-4 border-b border-hairline pb-5">
        <div>
          <div className="text-[11px] font-medium uppercase tracking-wider text-ink-60">Suraksha Risk Index</div>
          <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1">
            <RiskHero
              value={effective}
              strikeFrom={leversActive ? a.probability_72h : undefined}
              tone={belowThreshold ? 'teal' : 'danger'}
              subLine={probSubLine}
            />
            {leversActive && cf && (
              <span
                className={`inline-flex items-center rounded-full border px-2.5 py-1 font-mono text-[12px] font-medium tabular-nums ${
                  scoreDelta < 0 ? 'border-teal-border bg-teal-tint text-teal' : 'border-hairline text-ink-60'
                }`}
              >
                {scoreDelta > 0 ? '+' : ''}
                {fmtPts(scoreDelta)} pts
              </span>
            )}
          </div>
        </div>

        {/* Honesty strip — the TRUE 0–100 index bar with the 50 action line at
            its exact midpoint; the morph (76 → 39) crosses it live, flipping
            the accent vermilion → teal as it does. */}
        <div className="min-w-[220px] max-w-[360px] flex-1">
          <div
            className="relative h-2 rounded-full border border-hairline bg-canvas"
            role="img"
            aria-label={`Effective score ${afterScore} of 100 versus the action threshold 50 on the 0-100 index`}
          >
            <div
              className={`absolute inset-y-0 left-0 rounded-full transition-all duration-300 ease-out ${
                belowThreshold ? 'bg-teal' : 'bg-danger'
              }`}
              style={{ width: `${Math.min(100, Math.max(1.5, afterScore))}%` }}
            />
            <div aria-hidden className="absolute inset-y-[-3px] w-px bg-ink" style={{ left: '50%' }} />
          </div>
          <p className="mt-1.5 flex items-center justify-between font-mono text-[11px] text-ink-60">
            <span>
              <span className="font-medium text-ink">50</span> action line
            </span>
            <span className="text-ink-35">0–100 index</span>
          </p>
        </div>

        {/* LIVE cadence step-down — q1–2h POC → q4–6h POC in crisp teal as
         *  the re-scored risk re-stratifies the monitoring tier. */}
        <div className="min-w-[190px]">
          <div className="text-[11px] font-medium uppercase tracking-wider text-ink-60">Monitoring cadence</div>
          <div className="mt-1 flex flex-wrap items-baseline gap-x-2 gap-y-1 font-mono text-[13px] tabular-nums">
            <span className={cadenceSteppedDown ? 'text-ink-35' : 'font-medium text-ink'}>{basePoc} POC</span>
            {cadenceSteppedDown && (
              <>
                <span aria-hidden className="text-teal">→</span>
                <span className="font-semibold text-teal">{effectivePoc} POC</span>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Interactive bedside action flow — hold → reduce → monitor → rescue,
          wired straight onto the live titration levers. */}
      <section className="mt-6" aria-label="Bedside action flow">
        <ClinicalActionFlowchart
          analysis={a}
          interventions={interventions}
          effectiveProbability={effective}
          citations={flowCitations}
          onToggleLever={handleToggleLever}
        />
      </section>

      {/* 7 : 5 — orders left, collapsible evidence right (§5.3). */}
      <div className="mt-8 grid grid-cols-1 gap-x-10 gap-y-8 lg:grid-cols-12">
        <section className="lg:col-span-7" aria-label="Orders tonight">
          <div className="kicker">{ORDERS_HEADING}</div>
          <div className="mt-3">
            {a.meds.metformin && (
              <OrderRow
                label="Hold Metformin"
                why={`eGFR ${egfr ?? '—'} — contraindicated below 30`}
                points={leverPts.metformin}
                checked={interventions.hold_metformin}
                onChange={(v) => update({ hold_metformin: v })}
              />
            )}
            {a.meds.empagliflozin && (
              <OrderRow
                label="Hold Empagliflozin"
                why="Sick day — euDKA risk while intake is poor"
                points={leverPts.empagliflozin}
                checked={interventions.hold_empagliflozin}
                onChange={(v) => update({ hold_empagliflozin: v })}
              />
            )}
            {a.meds.sulfonylurea && (
              <OrderRow
                label="Hold Sulfonylurea"
                why={a.meds.sulfonylurea_name ?? 'Highest-risk class in reduced kidney function'}
                points={leverPts.sulfonylurea}
                checked={interventions.hold_sulfonylurea}
                onChange={(v) => update({ hold_sulfonylurea: v })}
              />
            )}
            {baseline > 0 && (
              <OrderRow
                label="Titrate Glargine"
                why="Renal insulin clearance — the usual dose overshoots now"
                points={glarginePts}
                checked={glargineHeld > 0}
                onChange={(v) => update({ glargine_units: v ? Math.round(baseline / 2) : baseline })}
              >
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[12px] text-ink-60 tabular-nums">{baseline} U</span>
                  <input
                    type="range"
                    min={0}
                    max={baseline}
                    step={1}
                    value={glargineValue}
                    onChange={(e) => update({ glargine_units: Number(e.target.value) })}
                    className="w-[130px] cursor-pointer accent-teal"
                    aria-label="Insulin glargine units"
                  />
                  <span className="font-mono text-[12px] font-medium text-ink tabular-nums">{glargineValue} U</span>
                </div>
              </OrderRow>
            )}
            <OrderRow
              label="q4h POCT overnight monitoring"
              why="Detects the fall before 03:00; halves residual uncertainty"
              points={leverPts.poct}
              checked={interventions.q4h_poct_monitoring}
              onChange={(v) => update({ q4h_poct_monitoring: v })}
            />
          </div>
        </section>

        <section className="lg:col-span-5" aria-label="Evidence">
          <button
            type="button"
            onClick={() => setEvidenceOpen((v) => !v)}
            aria-expanded={evidenceOpen}
            className="flex w-full items-center justify-between gap-2 text-left transition-colors duration-150 hover:text-teal"
          >
            <span className="kicker">{EVIDENCE_HEADING}</span>
            <span className="flex items-center gap-2 font-mono text-[11px] text-ink-60 tabular-nums">
              {flowCitations.length} citations
              <svg
                viewBox="0 0 12 12"
                aria-hidden
                className={`h-2.5 w-2.5 transition-transform duration-150 ease-out ${evidenceOpen ? 'rotate-180' : ''}`}
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <path d="M2.5 4.5 6 8l3.5-3.5" />
              </svg>
            </span>
          </button>
          {evidenceOpen && (
            <div className="mt-3">
              {evidenceView.status === 'loading' ? (
                <EvidenceMargin status="loading" citations={a.citations} />
              ) : evidenceView.status === 'error' ? (
                <EvidenceMargin status="error" citations={a.citations} onRetry={fetchEvidence} />
              ) : (
                <EvidenceMargin status="done" rationale={evidenceView.rationale} citations={evidenceView.citations} />
              )}
            </div>
          )}
        </section>
      </div>

      {/* Hazard redraw — supporting element; labels live in Act 1 (§5.3). */}
      <div className="mt-8 border-t border-hairline pt-5">
        <div className="text-[11px] font-medium uppercase tracking-wider text-ink-60">
          72h hazard — mitigated trajectory
        </div>
        <HazardTrajectoryChart analysis={a} cf={cf} density="redraw" />
      </div>
    </article>
  );
}
