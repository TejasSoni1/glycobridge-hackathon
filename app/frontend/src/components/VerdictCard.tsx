import type { Analysis, CounterfactualResult, Severity, ShrMetrics } from '../types';
import { useAnimatedNumber } from '../lib/animate';
import { Card, SectionLabel, StatusChip } from './ui';

// ---------------------------------------------------------------------------
// VerdictCard — the physician's "verdict at a glance" (DESIGN_SPEC_V2 §5.1).
// Named exports are Act 1's internals:
//   · ContrastPair — the editorial 4.3 vs 8.1 focal object with the 4.0
//     hypoglycemia line printed through the typography (Tufte-style).
//   · RiskHero — the one Newsreader hero numeral per act.
//   · WhiskerRail — 0–100 rail with the 90% conformal whisker and both cohort
//     anchors etched (L2: a number without its reference is propaganda).
// The default export keeps the workstation signature { analysis, cf }.
// Two accents exactly (L5) — the hero never color-morphs through amber.
// ---------------------------------------------------------------------------

const severityLabels: Record<Severity, string> = {
  critical: 'Critical',
  caution: 'Caution',
  stable: 'Stable',
  info: 'Info',
};

/** 44.8% — one decimal kept only when needed ("25.6%", "15%"). */
const pctFine = (v: number): string => {
  const s = (v * 100).toFixed(1);
  return `${s.endsWith('.0') ? s.slice(0, -2) : s}%`;
};

/** Round percent — whisker bounds, ticks. */
const pct = (v: number): string => `${Math.round(v * 100)}%`;

/** Clamp a 0..1 value to a label-safe 2..98% track position. */
const pos = (v: number): number => Math.min(98, Math.max(2, v * 100));

// ---------------------------------------------------------------------------
// ContrastPair — Act 1 focal visual. Two Newsreader numerals pinned to a
// shared mmol/L scale; the dotted vermilion hypoglycemia line prints across
// the typography at 4.0 — the number sits above the line the way the patient
// does. Position carries the meaning, not color volume.
// ---------------------------------------------------------------------------

const PAIR_SCALE_MIN = 3.4; // mmol/L at the scale floor
const PAIR_SCALE_MAX = 8.9; // mmol/L at the scale ceiling
const PAIR_BAND_H = 118; // px — scale band height
const PAIR_ROOM_TOP = 74; // px — headroom for the 64px numerals

/** mmol/L → px up from the scale floor. */
const pairY = (v: number): number =>
  Math.max(0, Math.min(PAIR_BAND_H, ((v - PAIR_SCALE_MIN) / (PAIR_SCALE_MAX - PAIR_SCALE_MIN)) * PAIR_BAND_H));

export function ContrastPair({ shr, hba1c }: { shr: ShrMetrics; hba1c?: string }) {
  const yNow = pairY(shr.admission_glucose);
  const ySet = pairY(shr.chronic_eag);
  const yLine = pairY(shr.threshold);
  const setPointLabel = shr.chronic_eag.toFixed(1); // 8.06 → "8.1" (spec §1.10)

  return (
    <figure
      aria-label={`Admission glucose ${shr.admission_glucose} millimoles per litre versus chronic estimated average glucose ${setPointLabel}`}
      className="relative select-none"
      style={{ height: PAIR_BAND_H + PAIR_ROOM_TOP }}
    >
      {/* NOW — admission glucose */}
      <div className="absolute left-0" style={{ bottom: yNow }}>
        <div className="whisper">Now</div>
        <div className="font-display text-[64px] font-semibold leading-[0.95] tracking-[-0.02em] text-ink tabular-nums">
          {shr.admission_glucose.toFixed(1)}
        </div>
        <div className="mt-1 text-[12px] font-medium text-ink-60">
          mmol/L · admission glucose
        </div>
      </div>

      {/* relative-drop annotation between the pair */}
      <div
        className="absolute left-1/2 hidden -translate-x-1/2 flex-col items-center text-center sm:flex"
        style={{ bottom: yNow + 84 }}
        aria-hidden
      >
        <span className="font-mono text-[15px] font-medium text-ink-60">↘ {Math.round(shr.below_setpoint_pct)}%</span>
        <span className="mt-0.5 text-[11px] text-ink-60">relative drop</span>
        <span className="mt-1.5 font-mono text-[12px] font-medium text-ink-60">SHR {shr.ratio.toFixed(2)}</span>
      </div>

      {/* HER SET-POINT — chronic eAG */}
      <div className="absolute right-0 text-right" style={{ bottom: ySet }}>
        <div className="whisper">Her set-point</div>
        <div className="font-display text-[64px] font-semibold leading-[0.95] tracking-[-0.02em] text-ink-60 tabular-nums">
          {setPointLabel}
        </div>
        <div className="mt-1 text-[12px] font-medium text-ink-60">
          mmol/L · chronic eAG{hba1c ? ` (HbA1c ${hba1c})` : ''}
        </div>
      </div>

      {/* the printed hypoglycemia threshold — a rule across the typography */}
      <div
        className="absolute inset-x-0 border-t border-dotted border-danger/70"
        style={{ bottom: yLine }}
        aria-hidden
      />
      <div
        className="absolute right-0 font-mono text-[11px] font-medium text-danger"
        style={{ bottom: yLine + 4 }}
      >
        {shr.threshold.toFixed(1)} mmol/L hypoglycemia line
      </div>
    </figure>
  );
}

// ---------------------------------------------------------------------------
// RiskHero — the single biggest numeral in the product, rendered once per
// act. Newsreader 64px; tone is the caller's clinical statement (L5): danger
// for risk above the action threshold, ink for the calm negative, teal for
// risk reduced below it.
// ---------------------------------------------------------------------------

export function RiskHero({
  value,
  caption,
  tone = 'danger',
  strikeFrom,
  size = 64,
}: {
  /** 0..1 probability. */
  value: number;
  caption?: string;
  tone?: 'danger' | 'ink' | 'teal';
  /** Optional stroke-through antecedent ("44.8% → 25.6%"). */
  strikeFrom?: number;
  /** Hero height in px — 56–72 range (§3.4). */
  size?: 56 | 64 | 72;
}) {
  const animated = useAnimatedNumber(value * 100, 300);
  const toneCls = tone === 'danger' ? 'text-danger' : tone === 'teal' ? 'text-teal' : 'text-ink';
  return (
    <div>
      <div className="flex flex-wrap items-baseline gap-x-3">
        {strikeFrom != null && (
          <span className="font-mono text-[20px] font-medium text-ink-60 line-through decoration-ink-35 tabular-nums">
            {strikeFrom * 100 > 99 ? Math.round(strikeFrom * 100) : (strikeFrom * 100).toFixed(1)}%
          </span>
        )}
        {strikeFrom != null && (
          <span aria-hidden className="text-[20px] text-ink-35">→</span>
        )}
        <span
          className={`font-display font-semibold leading-[0.95] tracking-[-0.02em] tabular-nums transition-colors duration-300 ${toneCls}`}
          style={{ fontSize: `${size}px` }}
        >
          {animated.toFixed(1)}%
        </span>
      </div>
      {caption && <div className="mt-2 text-[14px] text-ink-60">{caption}</div>}
    </div>
  );
}

// ---------------------------------------------------------------------------
// WhiskerRail — the 90% conformal whisker over a 0–100 rail with the GIM
// median and the action threshold etched beside the point (L2).
// ---------------------------------------------------------------------------

export function WhiskerRail({ analysis, cf }: { analysis: Analysis; cf: CounterfactualResult | null }) {
  const [lo, hi] = cf && hasCfInterval(cf) ? cf.interval : analysis.conformal_interval_90;
  const gimAt = analysis.gim_median;
  const atAt = analysis.action_threshold;
  const pointAt = cf ? cf.probability : analysis.probability_72h;

  const glide = 'transition-all duration-300 ease-out';

  const ticks = (
    <>
      <div
        aria-hidden
        className="absolute -top-1 -bottom-1 w-px bg-ink-35"
        style={{ left: `${Math.min(99.5, Math.max(0.5, gimAt * 100))}%` }}
      />
      <div
        aria-hidden
        className="absolute -top-1 -bottom-1 w-px bg-danger"
        style={{ left: `${Math.min(99.5, Math.max(0.5, atAt * 100))}%` }}
      />
    </>
  );

  return (
    <div>
      {/* Reference tick labels above the track (two rows — the ticks sit close together at 0–100 scale). */}
      <div className="relative mb-1 h-9">
        <div
          className="absolute top-0 whitespace-nowrap text-[10px] font-medium text-ink-60"
          style={{ left: `${pos(gimAt)}%` }}
        >
          median {pctFine(gimAt)}
        </div>
        <div
          className="absolute bottom-0 whitespace-nowrap text-[10px] font-semibold text-danger"
          style={{ left: `${pos(atAt)}%` }}
        >
          action threshold {pct(atAt)}
        </div>
      </div>

      {/* Base track: 6px rail + 90% conformal whisker + point marker. */}
      <div className="relative h-1.5 rounded-full border border-hairline bg-canvas">
        {ticks}
        <div
          className={`absolute inset-y-0 rounded-full border border-teal-border bg-teal-tint ${glide}`}
          style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` }}
        />
        <div
          className={`absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-surface bg-ink shadow-quiet ${glide}`}
          style={{ left: `${pos(pointAt)}%` }}
        />
      </div>
      <div className="relative mt-1 h-4 font-mono text-[10px] text-ink-60">
        <span className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: `${pos(lo)}%` }}>{pct(lo)}</span>
        <span className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: `${pos(hi)}%` }}>{pct(hi)}</span>
        <span className="absolute left-0">0%</span>
        <span className="absolute right-0">100%</span>
      </div>
    </div>
  );
}

/** cf.interval is well-formed (defensive — the re-score always emits a pair). */
function hasCfInterval(cf: CounterfactualResult): cf is CounterfactualResult & { interval: [number, number] } {
  return Array.isArray(cf.interval) && cf.interval.length === 2;
}

// ---------------------------------------------------------------------------
// Workstation default export — same { analysis, cf } signature, restyled on
// the §3 tokens.
// ---------------------------------------------------------------------------

/** SHR meter — 0–10 mmol/L scale, threshold hairline, admission vs set-point markers. */
function ShrMeter({ analysis }: { analysis: Analysis }) {
  const shr = analysis.shr;
  const W = 400;
  const H = 64;
  const PAD = 20; // side padding inside the viewBox
  const usable = W - PAD * 2;
  const x = (v: number): number => PAD + (Math.min(10, Math.max(0, v)) / 10) * usable;
  const axisY = 50;
  const bandY = 28;
  const bandH = 8;
  const xThr = x(shr.threshold);
  const xAdm = x(shr.admission_glucose);
  const xEag = x(shr.chronic_eag);
  const bandLeft = Math.min(xAdm, xEag);
  const bandW = Math.abs(xEag - xAdm);

  const ticks = [0, 2, 4, 6, 8, 10];
  const MONO = '"IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace';

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="mt-2 w-full h-auto"
      role="img"
      aria-label={`SHR meter: admission glucose ${shr.admission_glucose} mmol/L versus chronic set-point ${shr.chronic_eag.toFixed(1)} mmol/L`}
    >
      {/* Scale axis + ticks */}
      <line x1={PAD - 4} y1={axisY} x2={W - PAD + 4} y2={axisY} stroke="#E5E2DC" strokeWidth="1" />
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} y1={axisY - 3} x2={x(t)} y2={axisY} stroke="#E5E2DC" strokeWidth="1" />
          <text
            x={x(t)}
            y={axisY + 10}
            textAnchor="middle"
            fontSize="8"
            fill="#57534E"
            style={{ fontFamily: MONO }}
          >
            {t}
          </text>
        </g>
      ))}

      {/* Threshold cliff */}
      <line x1={xThr} y1={12} x2={xThr} y2={axisY} stroke="#B91C1C" strokeWidth="1" strokeDasharray="3 3" />
      <text
        x={xThr - 5}
        y={10}
        textAnchor="end"
        fontSize="8"
        fill="#B91C1C"
        style={{ fontFamily: MONO }}
      >
        {shr.threshold.toFixed(1)} mmol/L threshold cliff
      </text>

      {/* Connecting band admission → set-point */}
      <rect x={bandLeft} y={bandY} width={bandW} height={bandH} rx={4} fill="#EEF5F4" stroke="#E5E2DC" strokeWidth="1" />

      {/* Markers + mono value labels */}
      <circle cx={xAdm} cy={bandY + bandH / 2} r="4.5" fill="#B91C1C" stroke="#FFFFFF" strokeWidth="1.5" />
      <circle cx={xEag} cy={bandY + bandH / 2} r="4.5" fill="#141413" stroke="#FFFFFF" strokeWidth="1.5" />
      <text
        x={xAdm}
        y={bandY - 9}
        textAnchor="middle"
        fontSize="9"
        fontWeight="600"
        fill="#B91C1C"
        style={{ fontFamily: MONO }}
      >
        {shr.admission_glucose.toFixed(1)}
      </text>
      <text
        x={xEag}
        y={bandY - 9}
        textAnchor="middle"
        fontSize="9"
        fontWeight="600"
        fill="#141413"
        style={{ fontFamily: MONO }}
      >
        {shr.chronic_eag.toFixed(1)}
      </text>
    </svg>
  );
}

export default function VerdictCard({ analysis, cf }: { analysis: Analysis; cf: CounterfactualResult | null }) {
  const base = analysis.probability_72h;
  const effective = cf ? cf.probability : base;

  // Two accents exactly (L5): vermilion above the action threshold, teal once
  // titration brings the effective risk below it. No amber mood-ring.
  const belowThreshold = cf != null && effective < analysis.action_threshold;
  const tone: 'danger' | 'teal' = belowThreshold ? 'teal' : 'danger';

  const chipSeverity: Severity = cf == null ? analysis.severity : belowThreshold ? 'stable' : 'caution';
  const sevLabel = severityLabels[chipSeverity];

  return (
    <Card className="p-5">
      {/* Hero readout */}
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <SectionLabel>72h hypoglycemia probability</SectionLabel>
          <div className="mt-1.5">
            <RiskHero value={effective} caption={cf ? `Proposed levers applied (${Math.round(cf.delta_pts)} pts)` : undefined} tone={tone} strikeFrom={cf != null ? base : undefined} />
          </div>
        </div>
        <StatusChip severity={chipSeverity} label={sevLabel} className="mt-0.5 shrink-0" />
      </div>

      {/* Conformal whisker track */}
      <div className="mt-5">
        <WhiskerRail analysis={analysis} cf={cf} />
      </div>

      {/* Peak risk window + cohort percentile */}
      <div className="mt-4 grid grid-cols-2 gap-3">
        <div>
          <SectionLabel>Peak Risk Window</SectionLabel>
          <div className="mt-0.5 text-[15px] font-semibold text-ink">{analysis.peak_risk_window}</div>
        </div>
        <div>
          <SectionLabel>Cohort Percentile</SectionLabel>
          <div className="mt-0.5 font-mono text-[15px] font-semibold text-ink">{analysis.cohort_percentile}th pct</div>
        </div>
      </div>

      {/* SHR — Relative Hypoglycemia Meter */}
      <div className="mt-4 border-t border-hairline pt-3.5">
        <SectionLabel>SHR — Relative Hypoglycemia Meter</SectionLabel>
        <ShrMeter analysis={analysis} />
        <div className="mt-1.5 rounded-control border border-hairline bg-canvas px-3 py-2 text-[12px] text-ink-60">
          <span className="font-mono font-medium text-ink">SHR {analysis.shr.ratio.toFixed(2)}</span>
          {' — '}
          <span className="font-mono font-medium text-ink">{analysis.shr.below_setpoint_pct}%</span> below set-point
        </div>
      </div>
    </Card>
  );
}
