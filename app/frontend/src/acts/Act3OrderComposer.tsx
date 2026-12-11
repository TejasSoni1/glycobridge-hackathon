import { useEffect, useRef, useState } from 'react';
import type { Analysis, ApiMode, Citation, CounterfactualResult, Interventions } from '../types';
import { api } from '../lib/api';
import { LEVER_PTS } from '../lib/counterfactual';
import { RiskHero } from '../components/VerdictCard';
import { OrderRow, EvidenceMargin } from '../components/ClinicalPlanCard';
import HazardTrajectoryChart from '../components/HazardTrajectoryChart';
import { actWhisper, CF_INTERVAL_CAPTION, EVIDENCE_HEADING, HONESTY_CAPTION, ORDERS_HEADING } from '../data/actCopy';

// ---------------------------------------------------------------------------
// Act 3 · Bedside Order Composer (DESIGN_SPEC_V2 §5.3) — the agency act.
// The same 44.8% from Act 1 persists as a slim hero strip and morphs to the
// HONEST computed value (Gupta all-levers = 25.6%, never "~20%" — §6.5) as
// orders engage. Full-width order rows ("a hospital MAR, not a settings
// page"), evidence margin as quiet footnotes, and the hazard sinking in a
// 3-step stagger below. Instant local re-score animates; the live
// /api/counterfactual call populates the cited evidence. Zero PHI.
// ---------------------------------------------------------------------------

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

const fmtPct = (v: number): string => `${Math.round(v * 100)}%`;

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

  const effective = cf ? cf.probability : a.probability_72h;
  const belowThreshold = effective < a.action_threshold;

  const egfr = a.vitals_strip.find((v) => v.label.toLowerCase().includes('egfr'))?.value;

  // Evidence: idle shows the baseline cited synthesis; once levers engage,
  // the live /api/counterfactual rationale populates (debounced for slider drags).
  const [evidence, setEvidence] = useState<EvidenceState>({ status: 'idle' });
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

  // Vitals context line — mono 11px ink-60.
  const contextLine = a.vitals_strip.map((v) => `${v.label} ${v.value}`).join(' · ');

  const evidenceView:
    | { status: 'done'; rationale: string; citations: Citation[] }
    | { status: 'loading' }
    | { status: 'error' } =
    evidence.status === 'done'
      ? evidence
      : evidence.status === 'idle'
        ? { status: 'done', rationale: a.guideline_synthesis, citations: a.citations }
        : { status: evidence.status };

  return (
    <article aria-label="Act 3 — Bedside orders" className="glyco-act-in mx-auto w-full max-w-[1200px]">
      <div className="flex items-baseline justify-between gap-4">
        <span className="kicker">03 · BEDSIDE ORDERS</span>
        <span className="whisper">{actWhisper(2, apiMode)}</span>
      </div>
      <h1 className="mt-3 font-display text-[28px] font-medium leading-tight text-ink">
        Turn prediction into prevention.
      </h1>

      {/* Slim hero strip — the Act 1 verdict, morphing honestly (§6.5). */}
      <div className="mt-6 flex flex-wrap items-end justify-between gap-x-8 gap-y-3 border-b border-hairline pb-5">
        <div>
          <div className="text-[11px] font-medium uppercase tracking-wider text-ink-60">72-hr risk</div>
          <div className="mt-1">
            <RiskHero
              value={effective}
              strikeFrom={leversActive ? a.probability_72h : undefined}
              tone={belowThreshold ? 'teal' : 'danger'}
            />
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-x-3 font-mono text-[12px] text-ink-60">
            {leversActive && cf && (
              <span className="font-medium text-teal">{cf.delta_pts > 0 ? '+' : ''}{Math.round(cf.delta_pts)} pts</span>
            )}
            <span>
              90% interval {fmtPct(a.conformal_interval_90[0])}–{fmtPct(a.conformal_interval_90[1])}
              {cf && leversActive && (
                <span className="text-teal"> → ~{fmtPct(cf.interval[0])}–{fmtPct(cf.interval[1])}</span>
              )}
            </span>
          </div>
          <p className="mt-1 text-[11px] text-ink-60">{CF_INTERVAL_CAPTION}</p>
        </div>

        {/* Honesty strip — the 15% line, always in frame. */}
        <div className="min-w-[260px] max-w-[420px] flex-1">
          <div className="relative h-2 rounded-full border border-hairline bg-canvas" role="img" aria-label={`Effective risk ${fmtPct(effective)} versus action threshold ${fmtPct(a.action_threshold)}`}>
            <div
              className={`absolute inset-y-0 left-0 rounded-full transition-all duration-300 ease-out ${
                belowThreshold ? 'bg-teal' : 'bg-danger'
              }`}
              style={{ width: `${Math.min(100, Math.max(1.5, effective * 100))}%` }}
            />
            <div aria-hidden className="absolute inset-y-[-3px] w-px bg-ink" style={{ left: `${a.action_threshold * 100}%` }} />
          </div>
          <p className="mt-1.5 font-mono text-[11px] text-ink-60">
            {belowThreshold ? 'below the ' : 'still above the '}
            <span className="font-medium text-ink">{fmtPct(a.action_threshold)}</span> action line —{' '}
            {leversActive && cf ? `${(Math.round(cf.delta_pts * -10) / 10).toFixed(1)} pts of projected reduction` : 'no orders engaged yet'}
          </p>
          <p className="mt-1 text-[12px] text-ink-60">{HONESTY_CAPTION}</p>
        </div>
      </div>
      <p className="mt-2 font-mono text-[11px] text-ink-60">({contextLine})</p>

      {/* 7 : 5 — orders left, evidence right (§5.3). */}
      <div className="mt-6 grid grid-cols-1 gap-x-10 gap-y-8 lg:grid-cols-12">
        <section className="lg:col-span-7" aria-label="Orders tonight">
          <div className="kicker">{ORDERS_HEADING}</div>
          <div className="mt-3">
            {a.meds.metformin && (
              <OrderRow
                label="Hold Metformin"
                why={`eGFR ${egfr ?? '—'} — contraindicated below 30`}
                points={-LEVER_PTS.metformin}
                checked={interventions.hold_metformin}
                onChange={(v) => update({ hold_metformin: v })}
              />
            )}
            {a.meds.empagliflozin && (
              <OrderRow
                label="Hold Empagliflozin"
                why="Sick day — euDKA risk while intake is poor"
                points={-LEVER_PTS.empagliflozin}
                checked={interventions.hold_empagliflozin}
                onChange={(v) => update({ hold_empagliflozin: v })}
              />
            )}
            {a.meds.sulfonylurea && (
              <OrderRow
                label="Hold Sulfonylurea"
                why={a.meds.sulfonylurea_name ?? 'Highest-risk class in reduced kidney function'}
                points={-LEVER_PTS.sulfonylurea}
                checked={interventions.hold_sulfonylurea}
                onChange={(v) => update({ hold_sulfonylurea: v })}
              />
            )}
            {baseline > 0 && (
              <OrderRow
                label="Titrate Glargine"
                why="Renal insulin clearance — the usual dose overshoots now"
                points={-glargineHeld * LEVER_PTS.perUnitGlargine}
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
              points={-LEVER_PTS.poct}
              checked={interventions.q4h_poct_monitoring}
              onChange={(v) => update({ q4h_poct_monitoring: v })}
            />
          </div>
        </section>

        <section className="lg:col-span-5" aria-label="Evidence">
          <div className="kicker">{EVIDENCE_HEADING}</div>
          <div className="mt-3">
            {evidenceView.status === 'loading' ? (
              <EvidenceMargin status="loading" citations={a.citations} />
            ) : evidenceView.status === 'error' ? (
              <EvidenceMargin status="error" citations={a.citations} onRetry={fetchEvidence} />
            ) : (
              <EvidenceMargin status="done" rationale={evidenceView.rationale} citations={evidenceView.citations} />
            )}
          </div>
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
