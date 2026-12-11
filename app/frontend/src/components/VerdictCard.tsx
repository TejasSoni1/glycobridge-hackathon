import type { CSSProperties } from 'react';
import type { Analysis, CounterfactualResult, Severity, ShrMetrics } from '../types';
import { useAnimatedNumber, usePrefersReducedMotion } from '../lib/animate';
import { Card, SectionLabel, StatusChip } from './ui';

// ---------------------------------------------------------------------------
// VerdictCard — the physician's "verdict at a glance" (DESIGN_SPEC_V2 §5.1).
// Named exports are Act 1's internals:
//   · ContrastPair — the editorial 4.3 vs 8.1 focal object with the animated
//     SVG Glucose Drop Track (8.1 ──↘ −47%──▶ 4.3) gliding toward the
//     pulsing 4.0 danger line, printed through the typography (Tufte-style).
//   · RiskHero — the one Newsreader hero numeral per act, with an optional
//     animated radial risk arc (suraksha-arc-draw) + etched median / action /
//     critical ticks on a smart 0–40 gauge.
//   · WhiskerRail — smart clinical rail (0–40% when the calibrated story
//     fits, else 0–100%) with the 90% conformal whisker and three etched
//     anchors (L2: a number without its reference is propaganda).
// The default export keeps the workstation signature { analysis, cf }.
// Two accents exactly (L5) — the hero never color-morphs through amber.
// ---------------------------------------------------------------------------

const MONO = '"IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace';

/** The 15% critical-risk escalation line etched beside the 8% action threshold. */
const CRITICAL_LINE = 0.15;

const severityLabels: Record<Severity, string> = {
  critical: 'Critical',
  caution: 'Caution',
  stable: 'Stable',
  info: 'Info',
};

/** 15.3% — one decimal kept only when needed ("6.2%", "15%"). */
const pctFine = (v: number): string => {
  const s = (v * 100).toFixed(1);
  return `${s.endsWith('.0') ? s.slice(0, -2) : s}%`;
};

/** Round percent — whisker bounds, ticks. */
const pct = (v: number): string => `${Math.round(v * 100)}%`;

/** Percentage-point delta — one decimal kept only when fractional ("−9.1",
 *  "−23"): the calibrated re-score emits fractional deltas (15.3% → 6.2%). */
const fmtPts = (v: number): string => {
  const s = v.toFixed(1);
  return s.endsWith('.0') ? s.slice(0, -2) : s;
};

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
  const reduced = usePrefersReducedMotion();
  const dropPath = 'M236 14 C 190 20, 120 26, 26 58';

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

      {/* Glucose Drop Track — the animated 8.1 ──↘ −47%──▶ 4.3 descent,
          gliding once toward the pulsing 4.0 danger line (then it rests). */}
      <svg
        viewBox="0 0 260 84"
        className="absolute bottom-4 left-1/2 hidden h-auto w-[240px] -translate-x-1/2 sm:block"
        aria-hidden
      >
        {/* the 4.0 danger line the drop is approaching */}
        <line x1="10" y1="42" x2="10" y2="78" stroke="#B91C1C" strokeWidth="1.5" strokeDasharray="3 3" />
        <text x="13" y="38" textAnchor="start" fontSize="8.5" fontWeight="600" fill="#B91C1C" style={{ fontFamily: MONO }}>
          {shr.threshold.toFixed(1)}
        </text>

        {/* the dashed descent track — dashes glide along the path */}
        <path d={dropPath} fill="none" stroke="#A8A29E" strokeWidth="1.5" strokeLinecap="round" className="suraksha-dash-flow" />
        <circle cx="236" cy="14" r="2.5" fill="#57534E" />
        <text x="232" y="9" textAnchor="end" fontSize="9" fontWeight="600" fill="#57534E" style={{ fontFamily: MONO }}>
          {setPointLabel}
        </text>

        {/* arrival pulse — runs twice, then rests (L7) */}
        <circle cx="26" cy="58" r="5.5" fill="none" stroke="#B91C1C" strokeWidth="1.5" className="glyco-peak-pulse" />
        <circle cx="26" cy="58" r="2.75" fill="#B91C1C" stroke="#FFFFFF" strokeWidth="1" />
        <text x="34" y="74" textAnchor="start" fontSize="9" fontWeight="600" fill="#57534E" style={{ fontFamily: MONO }}>
          {shr.admission_glucose.toFixed(1)}
        </text>

        {/* the gliding glucose drop — one entrance glide, then it stays */}
        {reduced ? (
          <circle cx="26" cy="58" r="3.5" fill="#B91C1C" stroke="#FFFFFF" strokeWidth="1" />
        ) : (
          <circle r="3.5" fill="#B91C1C" stroke="#FFFFFF" strokeWidth="1">
            <animateMotion dur="1.5s" begin="0.25s" fill="freeze" path={dropPath} />
          </circle>
        )}

        {/* the editorial numbers riding the track */}
        <text x="140" y="44" textAnchor="middle" fontSize="13" fontWeight="600" fill="#141413" style={{ fontFamily: MONO }}>
          −{Math.round(shr.below_setpoint_pct)}%
        </text>
        <text x="140" y="56" textAnchor="middle" fontSize="8.5" fill="#57534E">
          relative drop
        </text>
        <text x="140" y="69" textAnchor="middle" fontSize="9" fill="#57534E" style={{ fontFamily: MONO }}>
          SHR {shr.ratio.toFixed(2)}
        </text>
      </svg>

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
// risk reduced below it. Optional showArc renders a subtle animated radial
// risk arc beside the numeral (suraksha-arc-draw) with the threshold tick.
// ---------------------------------------------------------------------------

const ARC_R = 19;
const ARC_LEN = 2 * Math.PI * ARC_R * 0.75; // ¾-sweep gauge path length

/** Point on the ¾ gauge circle at fraction f (0 = 135°, 1 = 45°). */
const arcPoint = (r: number, f: number): { x: number; y: number } => {
  const theta = (135 + 270 * Math.min(1, Math.max(0, f))) * (Math.PI / 180);
  return { x: 24 + r * Math.cos(theta), y: 24 + r * Math.sin(theta) };
};

function RiskArc({
  fraction,
  threshold,
  color,
  scaleMax = 1,
  ticks,
}: {
  /** Arc fill as a fraction of the gauge — clamp(value / scaleMax, 0, 1). */
  fraction: number;
  /** Legacy single tick as a 0..1 value, used only when `ticks` is absent. */
  threshold: number;
  color: string;
  /** Gauge denominator — fractions map value / scaleMax (default 1 = 0–100%). */
  scaleMax?: number;
  /** Etched reference ticks (0..1 values); replaces the single threshold tick. */
  ticks?: { at: number; color?: string }[];
}) {
  const start = arcPoint(ARC_R, 0);
  const end = arcPoint(ARC_R, 1);
  const etchTicks: { at: number; color?: string }[] = ticks && ticks.length > 0 ? ticks : [{ at: threshold }];
  return (
    <svg viewBox="0 0 48 48" className="h-11 w-11" aria-hidden>
      {/* track */}
      <path
        d={`M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${ARC_R} ${ARC_R} 0 1 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`}
        fill="none"
        stroke="#E5E2DC"
        strokeWidth="3.5"
        strokeLinecap="round"
      />
      {/* animated value arc — draws in from empty on mount / morphs live */}
      <path
        d={`M ${start.x.toFixed(2)} ${start.y.toFixed(2)} A ${ARC_R} ${ARC_R} 0 1 1 ${end.x.toFixed(2)} ${end.y.toFixed(2)}`}
        fill="none"
        stroke={color}
        strokeWidth="3.5"
        strokeLinecap="round"
        className="suraksha-arc-draw"
        style={{ ['--suraksha-arc-len' as string]: ARC_LEN, ['--suraksha-arc-end' as string]: ARC_LEN * (1 - fraction) } as CSSProperties}
      />
      {/* etched reference ticks — median / 8% action / 15% critical on the
          smart scale, or the single threshold tick when ticks is absent
          (tick fractions clamp to the gauge ends via arcPoint) */}
      {etchTicks.map((t, i) => {
        const a = arcPoint(15.5, t.at / scaleMax);
        const b = arcPoint(22.5, t.at / scaleMax);
        return (
          <line
            key={i}
            x1={a.x.toFixed(2)}
            y1={a.y.toFixed(2)}
            x2={b.x.toFixed(2)}
            y2={b.y.toFixed(2)}
            stroke={t.color ?? '#141413'}
            strokeWidth="1.5"
            strokeLinecap="round"
          />
        );
      })}
    </svg>
  );
}

export function RiskHero({
  value,
  caption,
  tone = 'danger',
  strikeFrom,
  size = 64,
  showArc = false,
  arcThreshold = 0.08,
  scaleMax = 1,
  ticks,
}: {
  /** 0..1 probability. */
  value: number;
  caption?: string;
  tone?: 'danger' | 'ink' | 'teal';
  /** Optional stroke-through antecedent ("15.3% → 6.2%"). */
  strikeFrom?: number;
  /** Hero height in px — 56–72 range (§3.4). */
  size?: 56 | 64 | 72;
  /** Render the subtle animated radial risk arc beside the numeral. */
  showArc?: boolean;
  /** Threshold fraction the arc's tick marks when `ticks` is absent (default the 8% action line). */
  arcThreshold?: number;
  /** Smart-scale denominator for the arc — fraction = clamp(value / scaleMax, 0, 1)
   *  (default 1 keeps the legacy 0–100% gauge). The numeral always prints the
   *  true percent; only the arc is scaled. */
  scaleMax?: number;
  /** Etched arc ticks (0..1 values + optional stroke); overrides the single threshold tick. */
  ticks?: { at: number; color?: string }[];
}) {
  const animated = useAnimatedNumber(value * 100, 300);
  const toneCls = tone === 'danger' ? 'text-danger' : tone === 'teal' ? 'text-teal' : 'text-ink';
  const arcColor = tone === 'danger' ? '#B91C1C' : tone === 'teal' ? '#0F766E' : '#141413';
  return (
    <div>
      <div className="flex flex-wrap items-center gap-x-3">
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
        {showArc && (
          <span className="ml-1 inline-flex shrink-0 items-center">
            <RiskArc
              fraction={Math.min(1, Math.max(0, animated / 100 / scaleMax))}
              threshold={arcThreshold}
              color={arcColor}
              scaleMax={scaleMax}
              ticks={ticks}
            />
          </span>
        )}
      </div>
      {caption && <div className="mt-2 text-[14px] text-ink-60">{caption}</div>}
    </div>
  );
}

// ---------------------------------------------------------------------------
// WhiskerRail — the 90% conformal whisker over a smart clinical rail (0–40%
// when the calibrated story fits, else 0–100%) with the three etched anchors
// beside the point: GIM median · 8% action threshold · 15% critical (L2).
// ---------------------------------------------------------------------------

export function WhiskerRail({ analysis, cf }: { analysis: Analysis; cf: CounterfactualResult | null }) {
  const [lo, hi] = cf && hasCfInterval(cf) ? cf.interval : analysis.conformal_interval_90;
  const gimAt = analysis.gim_median;
  const atAt = analysis.action_threshold;
  const pointAt = cf ? cf.probability : analysis.probability_72h;

  // Smart clinical scale: calibrated 2.5% base-rate inpatient probabilities
  // (e.g. 15.3% Gupta, 22.2% Patel) breathe cleanly on a 0–40% rail instead
  // of crowding onto the left edge of a 0–100% track. The rail opens to the
  // legacy 0–100% only when the whisker or the point estimate outgrows 38%.
  const scaleMax = Math.max(hi, pointAt) <= 0.38 ? 0.4 : 1.0;
  const toPct = (v: number): number => Math.min(98, Math.max(2, (v / scaleMax) * 100));
  const rawPct = (v: number): number => Math.min(99.5, Math.max(0.5, (v / scaleMax) * 100));

  const glide = 'transition-all duration-300 ease-out';

  const ticks = (
    <>
      <div
        aria-hidden
        className="absolute -top-1 -bottom-1 w-px bg-ink-35"
        style={{ left: `${rawPct(gimAt)}%` }}
      />
      <div
        aria-hidden
        className="absolute -top-1 -bottom-1 w-px bg-danger"
        style={{ left: `${rawPct(atAt)}%` }}
      />
      {/* the 15% critical line — same vermilion, slightly heavier weight than the action tick */}
      <div
        aria-hidden
        className="absolute -top-1 -bottom-1 w-[2px] bg-danger"
        style={{ left: `${rawPct(CRITICAL_LINE)}%` }}
      />
    </>
  );

  return (
    <div>
      {/* Reference tick labels above the track, staggered across two rows so
          they never collide: median + critical on the top row (6.25% and
          37.5% on the 0–40 scale), the action line on the bottom row (20%). */}
      <div className="relative mb-1 h-9">
        <div
          className="absolute top-0 whitespace-nowrap text-[10px] font-medium text-ink-60"
          style={{ left: `${toPct(gimAt)}%` }}
        >
          median {pctFine(gimAt)}
        </div>
        <div
          className="absolute top-0 whitespace-nowrap text-[10px] font-semibold text-danger"
          style={{ left: `${toPct(CRITICAL_LINE)}%` }}
        >
          critical {pct(CRITICAL_LINE)}
        </div>
        <div
          className="absolute bottom-0 whitespace-nowrap text-[10px] font-semibold text-danger"
          style={{ left: `${toPct(atAt)}%` }}
        >
          action {pct(atAt)}
        </div>
      </div>

      {/* Base track: 6px rail + 90% conformal whisker + point marker. */}
      <div className="relative h-1.5 rounded-full border border-hairline bg-canvas">
        {ticks}
        <div
          className={`absolute inset-y-0 rounded-full border border-teal-border bg-teal-tint ${glide}`}
          style={{ left: `${rawPct(lo)}%`, width: `${Math.max(2, rawPct(hi) - rawPct(lo))}%` }}
        />
        <div
          className={`absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-surface bg-ink shadow-quiet ${glide}`}
          style={{ left: `${toPct(pointAt)}%` }}
        />
      </div>
      <div className="relative mt-1 h-4 font-mono text-[10px] text-ink-60">
        <span className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: `${toPct(lo)}%` }}>{pct(lo)}</span>
        <span className="absolute -translate-x-1/2 whitespace-nowrap" style={{ left: `${toPct(hi)}%` }}>{pct(hi)}</span>
        <span className="absolute left-0">0%</span>
        <span className="absolute right-0">{Math.round(scaleMax * 100)}%</span>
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
        {shr.threshold.toFixed(1)}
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

  // One smart clinical scale for the hero arc: 0–40% when the whole
  // calibrated story fits, else the legacy 0–100% gauge. The numeral always
  // prints the true percent (15.3%) — only the arc stretch is scaled.
  const intervalUpper = cf?.interval?.[1] ?? analysis.conformal_interval_90[1];
  const scaleMax = Math.max(intervalUpper, analysis.probability_72h, cf?.probability ?? 0) <= 0.38 ? 0.4 : 1.0;
  const arcTicks = [
    { at: analysis.gim_median, color: '#A8A29E' },
    { at: analysis.action_threshold, color: '#B91C1C' },
    { at: CRITICAL_LINE, color: '#B91C1C' },
  ];

  const chipSeverity: Severity = cf == null ? analysis.severity : belowThreshold ? 'stable' : 'caution';
  const sevLabel = severityLabels[chipSeverity];

  return (
    <Card className="p-5">
      {/* Hero readout — numeral + animated radial risk arc (median / action / critical ticks). */}
      <div className="flex items-start justify-between gap-4">
        <div className="min-w-0">
          <SectionLabel>72h hypoglycemia probability</SectionLabel>
          <div className="mt-1.5">
            <RiskHero
              value={effective}
              caption={cf ? `Proposed levers applied (${cf.delta_pts > 0 ? '+' : ''}${fmtPts(cf.delta_pts)} pts)` : undefined}
              tone={tone}
              strikeFrom={cf != null ? base : undefined}
              showArc
              arcThreshold={analysis.action_threshold}
              scaleMax={scaleMax}
              ticks={arcTicks}
            />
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
        <SectionLabel>SHR · set-point gap</SectionLabel>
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
