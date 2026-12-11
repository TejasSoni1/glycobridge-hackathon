import type { Analysis, ApiMode } from '../types';
import { ContrastPair, RiskHero, WhiskerRail } from '../components/VerdictCard';
import HazardTrajectoryChart from '../components/HazardTrajectoryChart';
import { cadenceShort } from '../components/ClinicalPlanCard';
import { computeMonitoringCadence } from '../lib/counterfactual';
import { actWhisper } from '../data/actCopy';
import {
  CHEN_PRESENTER_LINE,
  INTAKE_SLIP_LABEL,
  INTAKE_VOICE_LABEL,
} from '../data/actCopy';

// ---------------------------------------------------------------------------
// Act 1 · Risk Reveal (DESIGN_SPEC_V2 §5.1) — the emotional gut-punch: an
// unremarkable number is an emergency in context. Three dominant elements:
// the 4.3 vs 8.1 contrast pair with the printed 4.0 line, the hero verdict +
// whisker over its cohort anchors, and the serene sparkcurve. Live Intake
// sits below as the second surface. Mrs. Chen's calm negative renders in ink
// — the typography alone communicates "quiet night". Zero PHI.
// ---------------------------------------------------------------------------

export interface Act1Props {
  analysis: Analysis;
  apiMode: ApiMode;
  onQuickIntake: (kind: 'note' | 'slip' | 'voice') => void;
}

export default function Act1RiskReveal({ analysis, apiMode, onQuickIntake }: Act1Props) {
  const a = analysis;
  const calm = a.probability_72h < a.action_threshold; // Mrs. Chen comparator
  const medianRatio = a.gim_median > 0 ? Math.round(a.probability_72h / a.gim_median) : 0;
  const hba1c = a.vitals_strip.find((v) => v.label.toLowerCase().includes('hba1c'))?.value;
  // Risk-stratified monitoring cadence — live from the analysis when the
  // backend stamps it, otherwise derived from the same probability (15.3% →
  // POC q1–2h; mitigated 6.2% → q4–6h; Mrs. Chen 2.7% → Routine q6–8h).
  const cadence = a.monitoring_cadence ?? computeMonitoringCadence(a.probability_72h);
  // Title is data-driven (§5.1): Gupta's editorial line for a real relative
  // drop, a high-admission line when the danger is the medication stack, and
  // the calm negative for below-threshold cases.
  const title = calm
    ? CHEN_PRESENTER_LINE
    : a.shr.ratio <= 0.75
      ? `${a.shr.admission_glucose} mmol/L looks normal — until you see her baseline.`
      : `The sugar reads ${a.shr.admission_glucose} — the danger is the dose underneath.`;

  // One mono sentence of vitals — the strip that left the header (§4.4).
  const vitalsSentence = [
    ...a.vitals_strip.map((v) => `${v.label} ${v.value}${v.unit ? ` ${v.unit}` : ''}${v.note ? ` (${v.note})` : ''}`),
    ...(a.meds.glargine_baseline_units > 0 ? [`glargine ${a.meds.glargine_baseline_units} U nightly`] : []),
  ].join(' · ');

  return (
    <article aria-label="Act 1 — Risk Reveal" className="glyco-act-in mx-auto w-full max-w-[1200px]">
      {/* Kicker · whisper */}
      <div className="flex items-baseline justify-between gap-4">
        <span className="kicker">02 · RISK REVEAL</span>
        <span className="whisper">{actWhisper(1, apiMode)}</span>
      </div>
      <h1 className="mt-3 font-display text-[28px] font-medium leading-tight text-ink">
        {title}
      </h1>

      {/* 7 : 5 asymmetric composition (§5.1) */}
      <div className="mt-8 grid grid-cols-1 gap-x-10 gap-y-6 lg:grid-cols-12">
        {/* Left 7 — contrast pair, sparkcurve, vitals sentence */}
        <div className="lg:col-span-7">
          <ContrastPair shr={a.shr} hba1c={hba1c} />
          <div className="mt-6 border-t border-hairline pt-5">
            <div className="text-[11px] font-medium uppercase tracking-wider text-ink-60">72h hazard</div>
            <HazardTrajectoryChart analysis={a} cf={null} density="spark" />
          </div>
          <p className="mt-4 border-t border-hairline pt-3 font-mono text-[12px] leading-relaxed text-ink-60">{vitalsSentence}</p>
        </div>

        {/* Right 5 — verdict + whisker + cohort anchors */}
        <div className="lg:col-span-5">
          {/* The BOLD 0–100 Suraksha Risk Index hero (76 / 100) with the true
           * 0–100 radial arc (median tick + 50 action tick) and the crisp
           * mono sub-line carrying the calibrated probability underneath.
           * Mrs. Chen's calm negative stays in ink (L5 — no alarm styling). */}
          <RiskHero
            value={a.probability_72h}
            caption="Suraksha Risk Index"
            tone={calm ? 'ink' : 'danger'}
            size={72}
            showArc
            gimMedian={a.gim_median}
            ticks={[
              { at: a.gim_median, color: '#A8A29E' },
              { at: a.action_threshold, color: '#B91C1C' },
            ]}
          />
          <div className="mt-6">
            <WhiskerRail analysis={a} cf={null} />
          </div>
          {/* Monitoring Cadence pill — the risk-stratified bedside surveillance
           *  tier this score maps onto (danger tint above the action line,
   *  calm ink for a quiet night). */}
          <div className="mt-5">
            <span
              title={`${cadence.label} — ${cadence.poc_interval} · ${cadence.lab_interval}`}
              className={`inline-flex items-baseline gap-1.5 rounded-full border px-3 py-1 font-mono text-[12px] tabular-nums ${
                calm ? 'border-hairline text-ink' : 'border-danger/25 bg-danger-tint text-danger'
              }`}
            >
              <span className="text-[10px] font-medium uppercase tracking-wider opacity-70">monitoring</span>
              <span className="font-medium">{cadenceShort(cadence)}</span>
            </span>
          </div>
          {/* Crisp horizontal metric strip — median ratio · cohort pct · peak window */}
          <div className="mt-5 flex flex-wrap gap-2 border-t border-hairline pt-4">
            <span className="inline-flex items-baseline gap-1.5 rounded-full border border-hairline px-3 py-1 font-mono text-[12px] tabular-nums">
              <span className="font-medium text-ink">{medianRatio}×</span>
              <span className="text-ink-60">median</span>
            </span>
            <span className="inline-flex items-baseline gap-1.5 rounded-full border border-hairline px-3 py-1 font-mono text-[12px] tabular-nums">
              <span className="font-medium text-ink">{a.cohort_percentile}th</span>
              <span className="text-ink-60">pct</span>
            </span>
            <span className="inline-flex items-baseline gap-1.5 rounded-full border border-hairline px-3 py-1 font-mono text-[12px] tabular-nums">
              <span className="text-ink-60">Peak</span>
              <span className="font-medium text-ink">{a.peak_risk_window}</span>
            </span>
          </div>
        </div>
      </div>

      {/* Live Intake — the second surface (§5.1), unobtrusive on cue. */}
      <div className="mt-10 flex flex-wrap items-center gap-3 border-t border-hairline pt-5">
        <button
          type="button"
          onClick={() => onQuickIntake('slip')}
          className="inline-flex items-center gap-2 rounded-control border border-hairline bg-surface px-4 py-2.5 text-[13px] font-medium text-ink transition-colors duration-150 hover:border-teal-border hover:text-teal"
        >
          <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <path d="M8 11V3" />
            <path d="m5 6 3-3 3 3" />
            <path d="M2.5 11.5v2h11v-2" />
          </svg>
          {INTAKE_SLIP_LABEL}
        </button>
        <button
          type="button"
          onClick={() => onQuickIntake('voice')}
          className="inline-flex items-center gap-2 rounded-control border border-hairline bg-surface px-4 py-2.5 text-[13px] font-medium text-ink transition-colors duration-150 hover:border-teal-border hover:text-teal"
        >
          <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <rect x="5" y="2.5" width="6" height="8" rx="3" />
            <path d="M3 8a5 5 0 0 0 10 0" />
            <path d="M8 13v1.5" />
          </svg>
          {INTAKE_VOICE_LABEL}
        </button>
      </div>
    </article>
  );
}
