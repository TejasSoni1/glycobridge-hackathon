import { useEffect, useMemo, useState } from 'react';
import type { DriversCardProps, RerankEntry, RerankLens, RerankResult, ShapDriver } from '../types';
import { api } from '../lib/api';
import { Card, SectionLabel, Spinner } from './ui';
import { LENS_CUSTOM_PROMPT, LENS_ML_LABEL, LENS_SEGMENTS } from '../data/actCopy';

// ---------------------------------------------------------------------------
// Drivers & the Clinical Lens (DESIGN_SPEC_V2 §5.2).
// Named export DriverLens is Act 2's focal object: the ranked driver list
// itself, full-width, reranked live by rerank-v5.0-pro with a local semantic
// fallback. Rows glide to their new vertical positions (300ms transform) with
// mono rank-shift chips — teal for up-shifts that matter clinically, plain
// ink for down-shifts (L5: no second accent competing). Rel scores appear only
// as hover tooltips (L3 progressive disclosure).
// The titration lab is REBORN INSIDE ACT 3 (spec §6.1) — this file keeps the
// workstation Drivers section only. Zero PHI.
// ---------------------------------------------------------------------------

const BAR_AREA_W = 220; // px — diverging bar column (centered axis at 110)
const BAR_H = 9; // px — crisp bar height
const MIN_BAR = 4; // px — minimum visible bar
const ROW_H = 56; // px — full-breath animated rank row

/** One diverging SHAP bar: hairline center axis, +risk right (vermilion),
 *  −risk left (teal) — direction encoding, not decoration (§5.2). */
function ShapBar({ contribution, maxAbs }: { contribution: number; maxAbs: number }) {
  const half = BAR_AREA_W / 2;
  const len = Math.max(MIN_BAR, Math.round((Math.abs(contribution) / maxAbs) * half));
  const raises = contribution > 0;
  return (
    <svg
      width={BAR_AREA_W}
      height={16}
      viewBox={`0 0 ${BAR_AREA_W} 16`}
      className="shrink-0"
      aria-hidden
    >
      <line x1={half} y1={0} x2={half} y2={16} stroke="#E5E2DC" strokeWidth={1} />
      {raises ? (
        <rect x={half} y={3.5} width={len} height={BAR_H} rx={2} fill="#B91C1C" />
      ) : (
        <rect x={half - len} y={3.5} width={len} height={BAR_H} rx={2} fill="#0F766E" />
      )}
    </svg>
  );
}

export interface DriverLensProps {
  analysis: DriversCardProps['analysis'];
  lens: RerankLens;
  onLensChange: (lens: RerankLens, query?: string) => void;
}

/** Act 2 focal object — the reranked driver list. */
export function DriverLens({ analysis, lens, onLensChange }: DriverLensProps) {
  // The fixed driver pool: top 6 by |SHAP| — every lens re-orders this pool.
  const pool = useMemo(
    () =>
      [...analysis.drivers]
        .sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution))
        .slice(0, 6),
    [analysis.drivers],
  );
  const mlRank = useMemo(() => new Map(pool.map((d, i) => [d.feature, i])), [pool]);
  const maxAbs = useMemo(() => Math.max(...pool.map((d) => Math.abs(d.contribution)), 1), [pool]);

  // Rerank v5.0 fetch — live endpoint with instant local semantic fallback.
  const [rerank, setRerank] = useState<(RerankResult & { mode: 'live' | 'demo' }) | null>(null);
  const [rerankLoading, setRerankLoading] = useState(false);
  const [customText, setCustomText] = useState('');
  const [customOpen, setCustomOpen] = useState(false);

  useEffect(() => {
    if (lens === 'ml') {
      setRerank(null);
      return;
    }
    let cancelled = false;
    setRerankLoading(true);
    api
      .rerankDrivers(analysis.case_id, lens, analysis.drivers, lens === 'custom' ? customText || undefined : undefined)
      .then((res) => {
        if (!cancelled) setRerank({ ...res.data, mode: res.mode });
      })
      .catch(() => undefined)
      .finally(() => {
        if (!cancelled) setRerankLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [analysis.case_id, analysis.drivers, lens, customText]);

  // Displayed order: rerank order filtered to the pool (robust to any backend
  // response) — falls back to the ML SHAP order.
  const displayed: ShapDriver[] = useMemo(() => {
    if (lens === 'ml' || !rerank) return pool;
    const byFeature = new Map(pool.map((d) => [d.feature, d]));
    const ordered: ShapDriver[] = [];
    for (const entry of rerank.order) {
      const d = byFeature.get(entry.feature);
      if (d) {
        ordered.push(d);
        byFeature.delete(entry.feature);
      }
    }
    return [...ordered, ...byFeature.values()];
  }, [lens, pool, rerank]);

  const entryFor = (feature: string): RerankEntry | undefined => rerank?.order.find((e) => e.feature === feature);
  const rankShift = (feature: string, idx: number): number => (mlRank.get(feature) ?? idx) - idx;

  const segments: { id: RerankLens; label: string }[] = [
    { id: 'ml', label: LENS_ML_LABEL },
    ...LENS_SEGMENTS.map((s) => ({ id: s.id as RerankLens, label: s.label })),
  ];

  return (
    <div>
      {/* Segmented Clinical Lens control (one control — §5.2). */}
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
        <div role="group" aria-label="Clinical lens" className="flex flex-wrap rounded-control border border-hairline bg-canvas p-0.5">
          {segments.map((l) => {
            const active = lens === l.id;
            return (
              <button
                key={l.id}
                type="button"
                aria-pressed={active}
                onClick={() => onLensChange(l.id)}
                className={`whitespace-nowrap rounded-[6px] px-3 py-1.5 text-[12.5px] transition-colors duration-150 ${
                  active ? 'bg-surface font-semibold text-ink shadow-quiet' : 'text-ink-60 hover:text-ink'
                }`}
              >
                {l.label}
              </button>
            );
          })}
        </div>
        {lens !== 'ml' && (
          <span className="inline-flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-ink-60">
            {rerankLoading ? <Spinner className="text-teal" /> : null}
            {rerankLoading ? 'reranking…' : rerank?.model ?? 'rerank-v5.0-pro'}
            {rerank && rerank.mode === 'demo' && ' · demo snapshot'}
            {rerank && rerank.mode === 'live' && ` · ${rerank.source ?? 'local'}`}
          </span>
        )}
      </div>

      {/* Quiet axis caption above the bars (§5.2). */}
      <div className="mt-4 flex items-center gap-3">
        <div className="min-w-0 flex-1" />
        <div className="flex w-[220px] shrink-0 items-center justify-between text-[10px] font-medium text-ink-60">
          <span>−risk</span>
          <span aria-hidden className="mx-1 h-px flex-1 bg-hairline" />
          <span>+risk</span>
        </div>
      </div>

      {/* Animated rank rows — FLIP glide (300ms transform, §3.7 ceiling). */}
      <div className="relative mt-1" style={{ height: pool.length * ROW_H }}>
        {displayed.map((d, idx) => {
          const entry = entryFor(d.feature);
          const shift = rankShift(d.feature, idx);
          return (
            <div
              key={d.feature}
              className="absolute inset-x-0 top-0 flex items-center gap-3 border-b border-hairline py-1.5 transition-transform duration-300 ease-out"
              style={{ transform: `translateY(${idx * ROW_H}px)` }}
            >
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-baseline gap-x-2 gap-y-1">
                  <span className="font-mono text-[12px] font-medium text-ink-60 tabular-nums">#{idx + 1}</span>
                  {lens !== 'ml' && shift !== 0 && (
                    <span
                      className={`inline-flex items-center rounded px-1 py-px font-mono text-[10px] font-semibold ${
                        shift > 0 ? 'bg-teal-tint text-teal' : 'text-ink-60'
                      }`}
                      title={`Moved ${shift > 0 ? 'up' : 'down'} ${Math.abs(shift)} rank${Math.abs(shift) === 1 ? '' : 's'} under this lens`}
                    >
                      {shift > 0 ? `▲${shift}` : `▼${Math.abs(shift)}`}
                    </span>
                  )}
                  <span className="text-[14px] font-medium text-ink">{d.feature}</span>
                  <span className="font-mono text-[12px] text-ink-60 tabular-nums">
                    {d.value_si}
                    {d.unit ? ` ${d.unit}` : ''}
                  </span>
                  {/* rationale + rel score — hover tooltip only (L3, §5.2). */}
                  {lens !== 'ml' && entry && (
                    <span className="group relative inline-flex cursor-help" tabIndex={0}>
                      <span aria-hidden className="mt-1 h-1 w-1 rounded-full bg-ink-35 group-hover:bg-teal" />
                      <span className="pointer-events-none absolute bottom-full left-0 z-20 mb-1.5 hidden w-[260px] rounded-control border border-hairline bg-surface p-2.5 text-[11.5px] font-normal leading-snug text-ink-60 shadow-overlay group-hover:block group-focus:block">
                        <span className="font-mono text-[10.5px] text-ink">rel {entry.relevance.toFixed(2)}</span>
                        {' — '}
                        {entry.rationale}
                      </span>
                    </span>
                  )}
                </div>
                <div className="mt-0.5 text-[12.5px] leading-snug text-ink-60">
                  {lens === 'ml' ? (
                    <span>{d.cohort_ref}</span>
                  ) : (
                    <span>{entry?.rationale ?? d.cohort_ref}</span>
                  )}
                </div>
              </div>
              <div className="flex shrink-0 items-center gap-3">
                <span className="hidden font-mono text-[12px] font-medium text-ink-60 tabular-nums lg:inline">
                  {d.contribution > 0 ? '+' : ''}
                  {d.contribution.toFixed(2)}
                </span>
                <ShapBar contribution={d.contribution} maxAbs={maxAbs} />
              </div>
            </div>
          );
        })}
      </div>

      {/* Custom focus — one quiet text affordance at the list end (§5.2). */}
      <div className="mt-3 flex items-center gap-2">
        {!customOpen ? (
          <button
            type="button"
            onClick={() => setCustomOpen(true)}
            className={`text-[12.5px] font-medium text-ink-60 underline-offset-2 transition-colors duration-150 hover:text-teal focus-visible:underline ${
              lens === 'custom' ? 'text-teal' : ''
            }`}
          >
            {lens === 'custom' ? `Custom focus: “${customText}”` : LENS_CUSTOM_PROMPT}
          </button>
        ) : (
          <form
            className="flex items-center gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              if (customText.trim()) onLensChange('custom', customText.trim());
              setCustomOpen(false);
            }}
          >
            <input
              type="text"
              value={customText}
              onChange={(e) => setCustomText(e.target.value)}
              placeholder="Custom focus, e.g. insulin clearance"
              aria-label="Custom clinical focus"
              className="w-[240px] rounded-control border border-hairline bg-surface px-2.5 py-1.5 text-[12.5px] text-ink placeholder:text-ink-35 focus:border-teal focus:outline-none"
            />
            <button
              type="submit"
              className="rounded-[6px] bg-teal px-2.5 py-1.5 text-[12px] font-semibold text-white transition-colors duration-150 hover:bg-teal-hover"
            >
              Rerank
            </button>
            <button
              type="button"
              onClick={() => {
                setCustomOpen(false);
                if (lens === 'custom') onLensChange('ml');
              }}
              className="text-[12px] font-medium text-ink-60 transition-colors duration-150 hover:text-ink"
            >
              Cancel
            </button>
          </form>
        )}
      </div>

      <p className="mt-3 text-[11px] text-ink-60">
        {lens === 'ml'
          ? 'Stage 1 SHAP — magnitude of contribution to the 72h probability (SI units)'
          : `Cohere Rerank v5.0 — drivers re-ranked for the ${lens} lens (SI units)`}
      </p>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Workstation default export — the Drivers card only (the titration lab is
// reborn inside Act 3, spec §6.1). Signature unchanged for App compatibility;
// intervention/synth props are accepted and intentionally unused here.
// ---------------------------------------------------------------------------

export default function DriversAndCounterfactualCard({
  analysis,
  lens,
  onLensChange,
}: DriversCardProps) {
  return (
    <Card className="h-full">
      <div className="px-5 pb-5 pt-4">
        <SectionLabel>Risk Drivers · Clinical Lens</SectionLabel>
        <div className="mt-3">
          <DriverLens analysis={analysis} lens={lens} onLensChange={onLensChange} />
        </div>
      </div>
    </Card>
  );
}
