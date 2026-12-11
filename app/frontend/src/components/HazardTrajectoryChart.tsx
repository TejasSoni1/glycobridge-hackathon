import { useEffect, useState } from 'react';
import type { Analysis, CounterfactualResult, HazardPoint } from '../types';
import { staggerDelay, useAnimatedHazard } from '../lib/animate';
import { computeRiskScore100 } from '../lib/counterfactual';
import { Card, CardHeader } from './ui';

// ---------------------------------------------------------------------------
// HazardTrajectoryChart (DESIGN_SPEC_V2 §5.1/§5.3) — hand-crafted SVG of the
// Stage 1 discrete-time cumulative hazard, monotone Hermite interpolation
// kept verbatim (no overshoot). The Y-axis IS the 0–100 Suraksha Risk Index:
// every HazardPoint (p, lo, hi) maps through computeRiskScore100 so the 72h
// curve rises 0 → 76 (Mrs. Gupta) / 0 → 87 (Mr. Patel) on a crisp 0–100 axis
// (0·25·50·75·100) with the 50 action line across the exact center, and the
// Act 3 counterfactual visibly sinks 76 → 39 across the midline. The hover
// tooltip prints BOTH the Risk Score and the calibrated 72h probability.
// One component, three densities:
//   · 'full'    — workstation figure: 0–100 index axis, conformal ribbon,
//                 dashed teal counterfactual overlay, hover crosshair +
//                 clinical tooltip, legend. Motion 300ms.
//   · 'spark'   — Act 1's serene sparkcurve: hairline curve + 6% ink ribbon +
//                 8–24h shading + the 50 action line — no gridlines, no
//                 tooltip; five mono point labels only (index scores).
//   · 'redraw'  — Act 3's supporting redraw: the effective curve sinks toward
//                 the mitigated trajectory in a 3-step stagger (60ms offsets),
//                 the untreated baseline stays behind as a hairline ghost.
// Zero infinite ambient animation (L7): the counterfactual dash is static,
// the peak pulse runs twice then rests.
// ---------------------------------------------------------------------------

/** Map a cumulative probability onto the 0–100 Suraksha Risk Index for
 *  plotting — the 8% action threshold anchors at exactly 50. t=0 (p ≤ 0.005)
 *  starts cleanly at 0 so the trajectory rises from the floor. */
const scoreOf = (p: number): number => (p <= 0.005 ? 0 : computeRiskScore100(p));

/** One-decimal calibrated probability ("15.3%") — the tooltip's statistical
 *  backing line under the Risk Score. */
const pct1 = (v: number): string => `${(v * 100).toFixed(1)}%`;

interface Pt {
  x: number;
  y: number;
}

/**
 * Monotone cubic Hermite (Fritsch–Carlson) tangents. Each segment keeps the
 * data's direction and never bulges past its endpoints, so the dashed
 * counterfactual curve can never overshoot above the solid baseline curve.
 */
function monotoneTangents(pts: Pt[]): number[] {
  const count = pts.length;
  if (count === 0) return [];
  if (count === 1) return [0];
  const dx: number[] = [];
  const slope: number[] = [];
  for (let i = 0; i < count - 1; i++) {
    const d = pts[i + 1].x - pts[i].x;
    dx.push(d);
    slope.push(d === 0 ? 0 : (pts[i + 1].y - pts[i].y) / d);
  }
  const m: number[] = new Array(count);
  m[0] = slope[0];
  m[count - 1] = slope[count - 2];
  for (let i = 1; i < count - 1; i++) {
    if (slope[i - 1] * slope[i] <= 0) {
      m[i] = 0; // local extremum — flat tangent, zero wobble
    } else {
      const w1 = 2 * dx[i] + dx[i - 1];
      const w2 = dx[i] + 2 * dx[i - 1];
      m[i] = (w1 + w2) / (w1 / slope[i - 1] + w2 / slope[i]);
    }
  }
  return m;
}

const n = (v: number): string => v.toFixed(2);

/** Monotone cubic Hermite path — smooth, overshoot-free cubic bezier. */
function smoothPath(pts: Pt[]): string {
  if (pts.length === 0) return '';
  let d = `M ${n(pts[0].x)} ${n(pts[0].y)}`;
  if (pts.length === 1) return d;
  const m = monotoneTangents(pts);
  for (let i = 0; i < pts.length - 1; i++) {
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const dx = p2.x - p1.x;
    d += ` C ${n(p1.x + dx / 3)} ${n(p1.y + m[i] * dx / 3)}, ${n(p2.x - dx / 3)} ${n(p2.y - m[i + 1] * dx / 3)}, ${n(p2.x)} ${n(p2.y)}`;
  }
  return d;
}

/** Closed ribbon: forward along lo, back along hi (same monotone geometry). */
function ribbonPath(lo: Pt[], hi: Pt[]): string {
  if (lo.length === 0 || hi.length === 0) return '';
  let d = smoothPath(lo);
  d += ` L ${n(hi[hi.length - 1].x)} ${n(hi[hi.length - 1].y)}`;
  if (hi.length > 1) {
    const m = monotoneTangents(hi);
    for (let i = hi.length - 2; i >= 0; i--) {
      const p1 = hi[i];
      const p2 = hi[i + 1];
      const dx = p2.x - p1.x;
      d += ` C ${n(p2.x - dx / 3)} ${n(p2.y - m[i + 1] * dx / 3)}, ${n(p1.x + dx / 3)} ${n(p1.y + m[i] * dx / 3)}, ${n(p1.x)} ${n(p1.y)}`;
    }
  }
  return `${d} Z`;
}

const MONO = '"IBM Plex Mono", ui-monospace, SFMono-Regular, Menlo, monospace';

// §3 tokens inside the SVG.
const INK = '#141413';
const INK_60 = '#57534E';
const INK_35 = '#A8A29E';
const HAIRLINE = '#E5E2DC';
const DANGER = '#B91C1C';
const DANGER_TINT = '#F8EEED';
const TEAL = '#0F766E';

export default function HazardTrajectoryChart({ analysis, cf, density = 'full' }: { analysis: Analysis; cf: CounterfactualResult | null; density?: 'full' | 'spark' | 'redraw' }) {
  const isFull = density === 'full';

  // viewBox geometry — spark/redrun breathe more (fewer labels, taller band).
  const W = 760;
  const H = isFull ? 280 : 210;
  const L = isFull ? 44 : 12;
  const R = isFull ? 24 : 12;
  const T = isFull ? 30 : 20;
  const B = isFull ? 34 : 26;
  const px0 = L;
  const px1 = W - R;
  const py0 = H - B; // y of 0%
  const py1 = T; //     y of Y_MAX

  // TRUE 0–100 Y-axis — the curve IS the Suraksha Risk Index trajectory
  // (computeRiskScore100 maps every point), so the quarters 0·25·50·75·100
  // are etched with the 50 action line at the exact center (8% = 50/100).
  const Y_MAX = 100;
  const yTicks = [0, 25, 50, 75, 100];

  const x = (t: number): number => px0 + (Math.min(72, Math.max(0, t)) / 72) * (px1 - px0);
  const y = (score: number): number => py0 - (Math.min(Y_MAX, Math.max(0, score)) / Y_MAX) * (py0 - py1);

  // 300ms glide (§3.7 ceiling) — the whole figure morphs together.
  const { base: dispBase, cf: dispCf, cfActive } = useAnimatedHazard(analysis.hazard, cf?.hazard ?? null, 300);

  // Each animated hazard point maps onto the 0–100 index (p, lo, hi alike),
  // so the ribbon, the curve and the counterfactual all live in score space.
  const basePts = dispBase.map((h) => ({ x: x(h.t), y: y(scoreOf(h.p)) }));
  const loPts = dispBase.map((h) => ({ x: x(h.t), y: y(scoreOf(h.lo)) }));
  const hiPts = dispBase.map((h) => ({ x: x(h.t), y: y(scoreOf(h.hi)) }));
  const cfPts = dispCf.map((h) => ({ x: x(h.t), y: y(scoreOf(h.p)) }));
  // Act 3 'redraw': the effective curve sinks toward the mitigated trajectory —
  // the displayed primary rides the cf track; the untreated base stays as a ghost.
  const effTrack: HazardPoint[] = density === 'redraw' ? dispCf : dispBase;
  const effPts = effTrack.map((h) => ({ x: x(h.t), y: y(scoreOf(h.p)) }));
  const effLo = effTrack.map((h) => ({ x: x(h.t), y: y(scoreOf(h.lo)) }));
  const effHi = effTrack.map((h) => ({ x: x(h.t), y: y(scoreOf(h.hi)) }));

  const xTicks = [0, 8, 24, 48, 72];

  // Danger zone 8–24h
  const dzX0 = x(8);
  const dzX1 = x(24);
  const dzMid = (dzX0 + dzX1) / 2;

  // Action threshold line — the 8% action threshold anchors at exactly
  // score 50/100, so the dashed vermilion rule runs across the exact center.
  const actionScore = computeRiskScore100(analysis.action_threshold); // = 50
  const atY = y(actionScore);

  // Peak danger-window dot (t ∈ {8, 24} — the worst point inside the band).
  // The pulse ring runs twice, then rests (L7); it stays only while the
  // effective trajectory is unmitigated above the action threshold (now 8%).
  const peakWindowIdxs = [8, 24]
    .map((t) => dispBase.findIndex((h) => h.t === t))
    .filter((i) => i >= 0);
  const peakWindowIdx =
    peakWindowIdxs.length > 0
      ? peakWindowIdxs.reduce((best, i) => (dispBase[i].p > dispBase[best].p ? i : best), peakWindowIdxs[0])
      : -1;
  const effAt = (i: number): number => (cfActive ? dispCf[i]?.p ?? dispBase[i].p : dispBase[i].p);
  const peakMitigated = peakWindowIdx < 0 || effAt(peakWindowIdx) < analysis.action_threshold;
  const peakPt =
    peakWindowIdx < 0
      ? null
      : cfActive
        ? { x: cfPts[peakWindowIdx]?.x ?? basePts[peakWindowIdx].x, y: cfPts[peakWindowIdx]?.y ?? basePts[peakWindowIdx].y }
        : basePts[peakWindowIdx];

  // 3-step stagger for the Act 3 redraw (§5.3): re-keyed on every cf change so
  // the layers re-enter at 60ms offsets; 300ms morph runs underneath.
  const [redrawKey, setRedrawKey] = useState(0);
  useEffect(() => {
    setRedrawKey((k) => k + 1);
  }, [cf?.probability, cf == null]);

  // Hover crosshair + clinical tooltip — 'full' density only.
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const onMove = (e: React.MouseEvent<SVGSVGElement>): void => {
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width === 0) return;
    const fx = ((e.clientX - rect.left) / rect.width) * W;
    let best = 0;
    let bestD = Infinity;
    dispBase.forEach((h, i) => {
      const d = Math.abs(x(h.t) - fx);
      if (d < bestD) {
        bestD = d;
        best = i;
      }
    });
    setHoverIdx(best);
  };

  const hovered: HazardPoint | null = hoverIdx == null ? null : dispBase[hoverIdx] ?? null;
  const hoveredCf: HazardPoint | null = hoverIdx == null || !cfActive ? null : dispCf[hoverIdx] ?? null;

  // Tooltip clamped strictly inside the chart viewport.
  const TOOLTIP_W = 196;
  const TOOLTIP_H = 92;
  const hoveredX = hovered ? x(hovered.t) : 0;
  const hoveredY = hovered ? y(scoreOf(hovered.p)) : 0;
  const tooltipFlipLeft = hoveredX + TOOLTIP_W / 2 > W - R;
  const tooltipClampLeft = !tooltipFlipLeft && hoveredX < TOOLTIP_W / 2;
  const tooltipPinX = tooltipFlipLeft || tooltipClampLeft;
  const tooltipFlipDown = hoveredY < TOOLTIP_H + 16;
  const tooltipLeft = hovered ? (hoveredX / W) * 100 : 0;
  const tooltipTop = hovered
    ? tooltipFlipDown
      ? `${hoveredY + 14}px`
      : `calc(${(hoveredY / H) * 100}% - 14px)`
    : '0';

  // ------------------------------ spark / redraw ------------------------------
  if (!isFull) {
    const staggered = density === 'redraw';
    return (
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto"
        role="img"
        aria-label={`Suraksha Risk Index trajectory over 72 hours${staggered && cfActive ? ', mitigated trajectory' : ''}`}
      >
        {/* Peak danger zone shading — the 8–24h band stays (§5.3). */}
        <rect x={dzX0} y={py1} width={dzX1 - dzX0} height={py0 - py1} fill={DANGER_TINT} />
        <text x={dzMid} y={py1 + 11} textAnchor="middle" fontSize="9" fontWeight="600" fill={DANGER} style={{ fontFamily: MONO }}>
          8–24h
        </text>

        {/* Action threshold — the one printed rule: the 50 action line at the
            exact center of the 0–100 index (8% = 50/100). */}
        <line x1={px0} y1={atY} x2={px1} y2={atY} stroke={DANGER} strokeWidth="1" strokeDasharray="4 4" opacity="0.75" />
        <text x={px1 - 2} y={atY - 5} textAnchor="end" fontSize="9" fill={DANGER} style={{ fontFamily: MONO }}>
          {actionScore}
        </text>

        {staggered ? (
          /* Act 3 — ghost of the untreated baseline + the sinking effective curve. */
          <>
            <g key={`ghost-${redrawKey}`} className="glyco-act-in" style={{ animationDelay: staggerDelay(0) }}>
              <path d={smoothPath(basePts)} fill="none" stroke={INK_35} strokeWidth="1" strokeDasharray="2 3" strokeLinecap="round" />
            </g>
            <g key={`ribbon-${redrawKey}`} className="glyco-act-in" style={{ animationDelay: staggerDelay(1) }}>
              <path d={ribbonPath(effLo, effHi)} fill={INK} opacity="0.06" />
            </g>
            <g key={`curve-${redrawKey}`} className="glyco-act-in" style={{ animationDelay: staggerDelay(2) }}>
              <path d={smoothPath(effPts)} fill="none" stroke={cfActive ? TEAL : INK} strokeWidth="1.75" strokeLinejoin="round" strokeLinecap="round" />
              {effPts.map((pt, i) => (
                <circle key={`ep-${i}`} cx={pt.x} cy={pt.y} r="2.25" fill={cfActive ? TEAL : INK} stroke="#FFFFFF" strokeWidth="1" />
              ))}
            </g>
          </>
        ) : (
          /* Act 1 spark — hairline curve + 6% ink ribbon + five mono point labels. */
          <>
            <path d={ribbonPath(loPts, hiPts)} fill={INK} opacity="0.06" />
            <path d={smoothPath(basePts)} fill="none" stroke={INK} strokeWidth="1.5" strokeLinejoin="round" strokeLinecap="round" />
            {!peakMitigated && peakPt && (
              <circle cx={peakPt.x} cy={peakPt.y} r="5.5" fill="none" stroke={DANGER} strokeWidth="1.5" className="glyco-peak-pulse" />
            )}
            {dispBase.map((h, i) => (
              <text
                key={`sl-${i}`}
                x={h.t === 0 ? basePts[i].x + 8 : basePts[i].x}
                y={basePts[i].y - 8}
                textAnchor={h.t === 0 ? 'start' : 'middle'}
                fontSize="10"
                fontWeight="500"
                fill={INK_60}
                style={{ fontFamily: MONO }}
              >
                {scoreOf(h.p)}
              </text>
            ))}
          </>
        )}

        {/* X axis ticks + mono labels — the only axis chrome. */}
        {xTicks.map((t) => (
          <g key={t}>
            <line x1={x(t)} y1={py0} x2={x(t)} y2={py0 + 3} stroke={INK_35} strokeWidth="1" />
            <text x={x(t)} y={py0 + 15} textAnchor="middle" fontSize="10" fill={INK_60} style={{ fontFamily: MONO }}>
              {t}h
            </text>
          </g>
        ))}
      </svg>
    );
  }

  // ------------------------------ full (workstation) ------------------------------
  return (
    <Card className="h-full">
      <CardHeader eyebrow="Stage 1 — Discrete-Time Hazard" title="72h Suraksha Risk Index" />
      <div className="px-5 py-4">
        <div className="relative">
          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full h-auto"
            role="img"
            aria-label="Suraksha Risk Index trajectory over 72 hours"
            onMouseMove={onMove}
            onMouseLeave={() => setHoverIdx(null)}
          >
            {/* Peak danger zone band + header strip (label never crosses data lines) */}
            <rect x={dzX0} y={py1} width={dzX1 - dzX0} height={py0 - py1} fill={DANGER_TINT} />
            <rect x={dzX0} y={py1} width={dzX1 - dzX0} height={8} fill={DANGER} opacity="0.07" />
            <line x1={dzX0} y1={py1 + 8} x2={dzX1} y2={py1 + 8} stroke="#E3C8C5" strokeWidth="1" />
            <text
              x={dzMid}
              y={py1 + 5.5}
              textAnchor="middle"
              fontSize="9"
              fontWeight="600"
              fill={DANGER}
              style={{ fontFamily: MONO }}
            >
              8–24h
            </text>

            {/* Hairline gridlines + mono y labels — the crisp 0–100 index scale. */}
            {yTicks.map((v) => (
              <g key={v}>
                <line x1={px0} y1={y(v)} x2={px1} y2={y(v)} stroke={HAIRLINE} strokeWidth="1" />
                <text x={px0 - 6} y={y(v) + 3.5} textAnchor="end" fontSize="10" fill={INK_60} style={{ fontFamily: MONO }}>
                  {v}
                </text>
              </g>
            ))}

            {/* X axis ticks + labels */}
            {xTicks.map((t) => (
              <g key={t}>
                <line x1={x(t)} y1={py0} x2={x(t)} y2={py0 + 4} stroke={INK_60} strokeWidth="1" />
                <text x={x(t)} y={py0 + 16} textAnchor="middle" fontSize="10" fill={INK_60} style={{ fontFamily: MONO }}>
                  {t}h
                </text>
              </g>
            ))}

            {/* 90% conformal ribbon (base) */}
            <path d={ribbonPath(loPts, hiPts)} fill={INK} opacity="0.07" />

            {/* Action threshold dashed line — the 50 action line at the exact
                center of the 0–100 index (8% = 50/100). */}
            <line x1={px0} y1={atY} x2={px1} y2={atY} stroke={DANGER} strokeWidth="1" strokeDasharray="5 4" />
            <text x={px1 - 2} y={atY - 5} textAnchor="end" fontSize="10" fontWeight="600" fill={DANGER} style={{ fontFamily: MONO }}>
              Action line {actionScore}
            </text>

            {/* Peak danger-window pulse ring — twice, then rests (L7) */}
            {peakPt && !peakMitigated && (
              <circle
                cx={peakPt.x}
                cy={peakPt.y}
                r="5.5"
                fill="none"
                stroke={cfActive ? TEAL : DANGER}
                strokeWidth="1.5"
                className="glyco-peak-pulse"
              />
            )}

            {/* Base curve */}
            <path d={smoothPath(basePts)} fill="none" stroke={INK} strokeWidth="1.75" strokeLinejoin="round" strokeLinecap="round" />
            {basePts.map((pt, i) => (
              <circle key={`bp-${i}`} cx={pt.x} cy={pt.y} r="2.25" fill={INK} stroke="#FFFFFF" strokeWidth="1" />
            ))}

            {/* Direct tabular on-point labels (base) — 0–100 index scores,
                0h shifts right to avoid axis overlap */}
            {dispBase.map((h, i) => (
              <text
                key={`bl-${i}`}
                x={h.t === 0 ? basePts[i].x + 8 : basePts[i].x}
                y={basePts[i].y - 9}
                textAnchor={h.t === 0 ? 'start' : 'middle'}
                fontSize="10"
                fontWeight="600"
                fill={INK}
                style={{ fontFamily: MONO }}
              >
                {scoreOf(h.p)}
              </text>
            ))}

            {/* Counterfactual overlay — dashed teal, static dash (L7: no marching) */}
            {cfActive && cfPts.length > 0 && (
              <>
                <path
                  d={smoothPath(cfPts)}
                  fill="none"
                  stroke={TEAL}
                  strokeWidth="1.75"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  strokeDasharray="6 5"
                />
                {cfPts.map((pt, i) => (
                  <circle key={`cp-${i}`} cx={pt.x} cy={pt.y} r="2.25" fill={TEAL} stroke="#FFFFFF" strokeWidth="1" />
                ))}
                {dispCf.map((h, i) => {
                  const baseH = dispBase[i];
                  if (!baseH || h.t === 0) return null; // 0h label collides with the 0% axis
                  // Score-space delta — 76 → 39 reads as −37 pts on the index.
                  const delta = scoreOf(h.p) - scoreOf(baseH.p);
                  const above = y(scoreOf(baseH.p)) - y(scoreOf(h.p)) >= 28;
                  const ly = above ? cfPts[i].y - 9 : Math.min(cfPts[i].y + 16, py0 - 4);
                  return (
                    <text
                      key={`cl-${i}`}
                      x={cfPts[i].x}
                      y={ly}
                      textAnchor="middle"
                      fontSize="10"
                      fontWeight="600"
                      fill={TEAL}
                      style={{ fontFamily: MONO }}
                    >
                      {delta > 0 ? '+' : ''}
                      {delta} pts
                    </text>
                  );
                })}
              </>
            )}

            {/* Hover crosshair */}
            {hovered && (
              <g pointerEvents="none">
                <line
                  x1={x(hovered.t)}
                  y1={py1}
                  x2={x(hovered.t)}
                  y2={py0}
                  stroke={INK_60}
                  strokeWidth="1"
                  strokeDasharray="3 4"
                  opacity="0.7"
                />
                <circle cx={x(hovered.t)} cy={y(scoreOf(hovered.p))} r="4.25" fill="none" stroke={INK} strokeWidth="1.5" />
                {hoveredCf && <circle cx={x(hoveredCf.t)} cy={y(scoreOf(hoveredCf.p))} r="4.25" fill="none" stroke={TEAL} strokeWidth="1.5" />}
              </g>
            )}
          </svg>

          {/* Floating clinical tooltip */}
          {hovered && (
            <div
              className="pointer-events-none absolute z-10 w-[196px] rounded-control border border-hairline bg-surface p-2.5 shadow-overlay"
              style={{
                left: tooltipFlipLeft ? 'auto' : tooltipClampLeft ? '0' : `${tooltipLeft}%`,
                right: tooltipFlipLeft ? '8px' : undefined,
                top: tooltipTop,
                transform: tooltipFlipDown
                  ? tooltipPinX
                    ? 'none'
                    : 'translateX(-50%)'
                  : tooltipPinX
                    ? 'translateY(-100%)'
                    : 'translate(-50%, -100%)',
              }}
              role="status"
            >
              <div className="font-mono text-[11px] font-semibold text-ink">{hovered.t}h</div>
              <div className="mt-1.5 flex flex-col gap-0.5 text-[11px] leading-snug">
                {/* BOTH scales (P0): the Risk Score leads, the calibrated 72h
                    probability backs it — clinicians and statisticians each
                    get the exact number they want. */}
                <div className="flex items-center justify-between gap-2">
                  <span className="text-ink-60">Risk Score</span>
                  <span className="font-mono font-semibold text-ink">{scoreOf(hovered.p)} / 100</span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-ink-60">Calibrated</span>
                  <span className="font-mono text-ink-60">{pct1(hovered.p)} 72h prob</span>
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-ink-60">90% CI (index)</span>
                  <span className="font-mono text-ink-60">
                    {scoreOf(hovered.lo)}–{scoreOf(hovered.hi)}
                  </span>
                </div>
                {hoveredCf && (
                  <>
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-ink-60">Counterfactual</span>
                      <span className="font-mono font-semibold text-teal">{scoreOf(hoveredCf.p)} / 100</span>
                    </div>
                    <div className="flex items-center justify-between gap-2 border-t border-hairline pt-0.5">
                      <span className="text-ink-60">Δ</span>
                      <span className="font-mono font-semibold text-teal">
                        {scoreOf(hoveredCf.p) - scoreOf(hovered.p) > 0 ? '+' : ''}
                        {scoreOf(hoveredCf.p) - scoreOf(hovered.p)} pts
                      </span>
                    </div>
                  </>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Legend — quiet ink text, swatches only where they encode meaning. */}
        <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-1.5 text-[11px] font-medium text-ink-60">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-[2px] bg-ink" aria-hidden />
            Base risk index
          </span>
          {cf && (
            <span className="inline-flex items-center gap-1.5">
              <span className="w-4 border-t-2 border-dashed border-teal" aria-hidden />
              Counterfactual (proposed levers)
            </span>
          )}
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-[2px] border border-hairline bg-danger-tint" aria-hidden />
            Peak danger zone
          </span>
          <span className="ml-auto hidden text-[10.5px] text-ink-60 sm:block">
            0–100 index · 50 action line · hover any point for detail
          </span>
        </div>
      </div>
    </Card>
  );
}
