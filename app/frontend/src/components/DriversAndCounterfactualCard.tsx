import { useEffect, useMemo, useState } from 'react';
import type { DriversCardProps, RerankEntry, RerankLens, RerankResult, ShapDriver } from '../types';
import { api } from '../lib/api';
import { Card, SectionLabel, Spinner } from './ui';
import { LENS_CUSTOM_PROMPT, LENS_ML_LABEL, LENS_SEGMENTS } from '../data/actCopy';

// ---------------------------------------------------------------------------
// Drivers & the Clinical Lens (DESIGN_SPEC_V2 §5.2).
// Named export DriverLens is Act 2's focal object: the ranked driver list,
// full-width, reranked live by rerank-v5.0-pro with a local semantic fallback.
// Rows are STRICTLY SINGLE-LINE (h-[46px], ROW_H = 50) so the 300ms
// translateY glide can never collide under any lens. The Cohere rationale +
// rel score live in a hover popover per row (L3 progressive disclosure);
// backend liveness (live · cached · fallback) prints next to the lens tabs.
// Zero PHI.
// ---------------------------------------------------------------------------

const ROW_H = 50; // px — vertical stride of the animated rank rows
const ROW_H_CLS = 'h-[46px]'; // fixed row height — never grows, never overlaps

/** Bar column width at each breakpoint — mirrored by the axis caption row. */
const BAR_W = 'w-[120px] sm:w-[180px] lg:w-[220px]';
const IMPACT_W = 'w-[56px]';

/** Strip a trailing "· 1 flag" / "(1 flag)" suffix from a driver name. */
function cleanFeature(feature: string): string {
  return feature
    .replace(/\s*[·•]\s*\d+\s*flags?\s*$/i, '')
    .replace(/\s*\(\s*\d+\s*flags?\s*\)\s*$/i, '')
    .trim();
}

/** Compact mono unit for the single-line row — "mL/min/1.73m²" → "mL/min",
 *  and the non-unit "flag" marker never prints. */
function compactUnit(d: ShapDriver): string {
  if (!d.unit || d.unit.toLowerCase() === 'flag') return '';
  return d.unit.replace('mL/min/1.73m²', 'mL/min');
}

/** One diverging SHAP bar: hairline center axis, +risk right (vermilion),
 *  −risk left (teal) — direction encoding, not decoration (§5.2). */
function ShapBar({ contribution, maxAbs }: { contribution: number; maxAbs: number }) {
  const lenPct = Math.max(3, (Math.abs(contribution) / maxAbs) * 50); // % of the column
  const raises = contribution > 0;
  return (
    <div className={`relative h-4 shrink-0 ${BAR_W}`} aria-hidden>
      <span className="absolute inset-y-0 left-1/2 w-px bg-hairline" />
      <span
        className={`absolute top-1/2 h-[9px] -translate-y-1/2 rounded-[2px] transition-all duration-300 ease-out ${
          raises ? 'left-1/2 bg-danger' : 'bg-teal'
        }`}
        style={raises ? { width: `${lenPct}%` } : { width: `${lenPct}%`, right: '50%' }}
      />
    </div>
  );
}

export interface DriverLensProps {
  analysis: DriversCardProps['analysis'];
  lens: RerankLens;
  onLensChange: (lens: RerankLens, query?: string) => void;
}

/** Act 2 focal object — the reranked driver list. */
export function DriverLens({ analysis, lens, onLensChange }: DriverLensProps) {
  // The fixed driver pool: top 6, +risk (red) ALWAYS above -risk (green).
  // For a high-risk patient (≥ action threshold) protective sglt2/dpp4/
  // metformin/empagliflozin rows are dropped entirely so the pool reads as
  // genuine +risk clinical drivers; positives then sort by |SHAP| magnitude
  // above the negatives, never below them (P0 ranking fix).
  const pool = useMemo(
    () =>
      [...analysis.drivers]
        .filter(
          (d) =>
            !(
              analysis.probability_72h >= analysis.action_threshold &&
              d.contribution < 0 &&
              /sglt2|dpp[-\s]?4|metformin|empagliflozin/i.test(d.feature)
            ),
        )
        .sort((a, b) => {
          const aPos = a.contribution > 0 ? 1 : 0;
          const bPos = b.contribution > 0 ? 1 : 0;
          if (aPos !== bPos) return bPos - aPos; // +risk ALWAYS above -risk
          return Math.abs(b.contribution) - Math.abs(a.contribution);
        })
        .slice(0, 6),
    [analysis.drivers, analysis.probability_72h, analysis.action_threshold],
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
  // response) — falls back to the ML SHAP order. For a high-risk patient the
  // reranked view still keeps +risk drivers above -risk drivers, unless the
  // lens is an explicit protective-factor query (custom focus) (P0 ranking fix).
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
    let shown = [...ordered, ...byFeature.values()];
    const highRisk = analysis.probability_72h >= analysis.action_threshold;
    if (highRisk && lens !== 'custom') {
      shown = [
        ...shown.filter((d) => d.contribution > 0),
        ...shown.filter((d) => d.contribution <= 0),
      ];
    }
    return shown;
  }, [lens, pool, rerank, analysis.probability_72h, analysis.action_threshold]);

  const entryFor = (feature: string): RerankEntry | undefined => rerank?.order.find((e) => e.feature === feature);

  // Honest backend liveness for the whisper next to the tabs (P2-9).
  const liveness = rerank?.backend_mode ?? (rerank?.mode === 'demo' ? 'demo snapshot' : rerank ? 'live' : null);

  const segments: { id: RerankLens; label: string }[] = [
    { id: 'ml', label: LENS_ML_LABEL },
    ...LENS_SEGMENTS.map((s) => ({ id: s.id as RerankLens, label: s.label })),
  ];

  return (
    <div>
      {/* Segmented Clinical Lens control (one control — §5.2) + liveness whisper. */}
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
            {rerankLoading ? (
              <>
                <Spinner className="text-teal" />
                reranking…
              </>
            ) : (
              <>
                {rerank?.model ?? 'rerank-v5.0-pro'}
                {liveness && <span className="text-ink-35">·</span>}
                {liveness && <span className={liveness === 'fallback' ? 'text-ink-60' : 'text-teal'}>{liveness}</span>}
              </>
            )}
          </span>
        )}
      </div>

      {/* Quiet axis caption above the bar column (§5.2) — mirrors the row anatomy. */}
      <div className="mt-4 flex items-center gap-3">
        <div className="min-w-0 flex-1" />
        <div className={`flex shrink-0 items-center justify-between text-[10px] font-medium text-ink-60 ${BAR_W}`}>
          <span>−risk</span>
          <span aria-hidden className="mx-1 h-px flex-1 bg-hairline" />
          <span>+risk</span>
        </div>
        <span className={`shrink-0 ${IMPACT_W}`} aria-hidden />
      </div>

      {/* Animated rank rows — FLIP glide (300ms transform, §3.7 ceiling).
          Every row is strictly single-line and a fixed 46px tall, so the
          translateY(idx * ROW_H) stride can never overlap. */}
      <div className="relative mt-1 overflow-visible" style={{ height: pool.length * ROW_H }}>
        {displayed.map((d, idx) => {
          const entry = entryFor(d.feature);
          // Prefer the backend-computed rank delta; fall back to local diff.
          const delta = entry?.rank_delta ?? 0;
          const shift = delta !== 0 ? delta : (mlRank.get(d.feature) ?? idx) - idx;
          const unit = compactUnit(d);
          return (
            <div
              key={d.feature}
              className={`absolute inset-x-0 top-0 flex items-center gap-3 border-b border-hairline px-0.5 ${ROW_H_CLS} transition-transform duration-300 ease-out`}
              style={{ transform: `translateY(${idx * ROW_H}px)` }}
            >
              <span className="shrink-0 font-mono text-[12px] font-medium text-ink-60 tabular-nums">
                #{idx + 1}
              </span>
              {lens !== 'ml' && shift !== 0 && (
                <span
                  className={`shrink-0 rounded px-1 py-px font-mono text-[10px] font-semibold ${
                    shift > 0 ? 'bg-teal-tint text-teal' : 'text-ink-60'
                  }`}
                  title={`Moved ${shift > 0 ? 'up' : 'down'} ${Math.abs(shift)} rank${Math.abs(shift) === 1 ? '' : 's'} under this lens`}
                >
                  {shift > 0 ? `▲${shift}` : `▼${Math.abs(shift)}`}
                </span>
              )}
              <span className="min-w-0 flex-1 truncate text-[14px] font-medium text-ink">{cleanFeature(d.feature)}</span>
              <span className="hidden shrink-0 font-mono text-[12px] text-ink-60 tabular-nums md:inline">
                {d.value_si}
                {unit ? ` ${unit}` : ''}
              </span>

              {/* Rationale + rel score — hover/focus popover only (L3, §5.2). */}
              {lens !== 'ml' && entry && (
                <span
                  className="group relative inline-flex shrink-0 cursor-help"
                  tabIndex={0}
                  aria-label={`Rationale for ${cleanFeature(d.feature)}: ${entry.rationale}`}
                >
                  <span aria-hidden className="mt-px h-1 w-1 rounded-full bg-ink-35 group-hover:bg-teal group-focus-visible:bg-teal" />
                  <span className="pointer-events-none absolute bottom-full left-0 z-20 mb-1.5 hidden w-[248px] rounded-control border border-hairline bg-surface p-2.5 shadow-overlay group-hover:block group-focus-visible:block">
                    <span className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-ink-35">
                      <span className="text-teal">rel {entry.relevance.toFixed(2)}</span>
                      <span>rerank-v5.0</span>
                    </span>
                    <span className="mt-1 block text-[11.5px] font-normal leading-snug text-ink-60">
                      {entry.rationale}
                    </span>
                  </span>
                </span>
              )}

              <ShapBar contribution={d.contribution} maxAbs={maxAbs} />
              <span
                className={`shrink-0 text-right font-mono text-[12px] font-medium tabular-nums ${IMPACT_W} ${
                  d.contribution > 0 ? 'text-ink' : 'text-ink-60'
                }`}
              >
                {d.contribution > 0 ? '+' : ''}
                {d.contribution.toFixed(2)}
              </span>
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
          ? 'Stage 1 SHAP · contributions to the 72h probability · SI units'
          : 'Cohere Rerank v5.0 · re-ranked for the lens · hover a row dot for the rationale'}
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
