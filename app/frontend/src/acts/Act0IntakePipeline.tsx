import { Fragment, useCallback, useEffect, useRef, useState } from 'react';
import type { ApiMode, IntakePipelineResult, IntakePipelineStage } from '../types';
import { api } from '../lib/api';
import { actWhisper } from '../data/actCopy';
import { fallbackIntakePipeline } from '../data/fallbackData';
import { RiskHero } from '../components/VerdictCard';
import { ShimmerLine, Spinner } from '../components/ui';

// ---------------------------------------------------------------------------
// Act 0 · Live Intake (DESIGN_SPEC_V2 — 6-act guided opener) — "Three pages in.
// One calibrated risk out." Mrs. Gupta's 3-page challenge admission note
// (Diabetes Challenge.pdf pp. 5–7) flows through the animated 4-node pipeline:
// Admission PDF → Cohere parse-v5.0 → SI Feature Vector → Stage 1 ML Engine,
// with a crisp zero-PHI divider between the Stage 2 Cohere intake and the
// Stage 1 local weights. Left: the real document deck (scan beam while
// parsing, page provenance jumps). Right: hairline clinical signal groups →
// Stage 1 handoff strip morphing to the 15.3% verdict preview. Zero PHI.
// ---------------------------------------------------------------------------

const STAGE_COUNT = 4;
/** Choreography beats (ms): when each stage illuminates. */
const STAGE_BEATS_MS = [700, 2200, 3200];
/** Minimum run time before the result settles — the movie always completes. */
const RUN_FLOOR_MS = 4100;
/** Page auto-cycle while parsing. */
const PAGE_CYCLE_MS = 1400;

type StageState = 'pending' | 'active' | 'done';

// ------------------------------ Workflow nodes --------------------------------

function StageNode({
  index,
  stage,
  state,
}: {
  index: number;
  stage: IntakePipelineStage;
  state: StageState;
}) {
  return (
    <div
      className={`flex-1 rounded-card border px-3.5 py-3 transition-all duration-300 ease-out motion-reduce:transition-none ${
        state === 'active'
          ? 'border-teal-border bg-teal-tint'
          : 'border-hairline bg-surface'
      } ${state === 'pending' ? 'opacity-60' : ''}`}
    >
      <div className="flex items-baseline justify-between gap-2">
        <span className="font-mono text-[10px] font-medium tabular-nums text-ink-60">0{index + 1}</span>
        <span className="font-mono text-[10px] tabular-nums text-ink-60">
          {state === 'done' ? `${stage.latency_ms} ms` : state === 'active' ? '···' : ''}
        </span>
      </div>
      <div
        className={`mt-0.5 text-[13px] font-semibold leading-snug ${
          state === 'active' ? 'text-teal' : 'text-ink'
        }`}
      >
        {stage.label}
      </div>
      <div className="mt-0.5 font-mono text-[11px] tabular-nums text-ink-60">{stage.metric}</div>
      <div className="mt-1.5 font-mono text-[9.5px] uppercase tracking-[0.06em] text-ink-60">{stage.model}</div>
    </div>
  );
}

/** Horizontal (desktop) / vertical (mobile) arrow connector between nodes. */
function Connector({ active, showDot }: { active: boolean; showDot: boolean }) {
  const stroke = active ? '#0F766E' : '#E5E2DC';
  return (
    <>
      {/* Desktop — horizontal arrow */}
      <div className="relative hidden shrink-0 items-center md:flex md:w-14" aria-hidden>
        <svg viewBox="0 0 56 12" className="h-3 w-full" fill="none">
          <path
            d="M2 6h44"
            stroke={stroke}
            strokeWidth="1.5"
            strokeLinecap="round"
            className={active ? 'suraksha-dash-flow' : undefined}
          />
          <path d="M46 2.5 52.5 6 46 9.5" stroke={stroke} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
        {showDot && (
          <span
            className="intake-flow-dot absolute top-1/2 h-1.5 w-1.5 rounded-full bg-[#0F766E]"
            style={{ transform: 'translate(-50%, -50%)' }}
          />
        )}
      </div>
      {/* Mobile — vertical arrow */}
      <div className="flex h-8 items-center justify-center md:hidden" aria-hidden>
        <svg viewBox="0 0 12 32" className="h-8 w-3" fill="none">
          <path
            d="M6 2v22"
            stroke={stroke}
            strokeWidth="1.5"
            strokeLinecap="round"
            className={active ? 'suraksha-dash-flow' : undefined}
          />
          <path d="M2.5 24 6 30 9.5 24" stroke={stroke} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
    </>
  );
}

/**
 * The zero-PHI boundary connector — a dashed vertical divider the arrow
 * crosses: Stage 2 Cohere intake on one side, Stage 1 local weights on the
 * other. Only the 20-feature SI vector crosses; no patient data does.
 */
function BoundaryConnector({ active, showDot }: { active: boolean; showDot: boolean }) {
  const stroke = active ? '#0F766E' : '#E5E2DC';
  return (
    <>
      {/* Desktop — dashed vertical wall the arrow passes through */}
      <div className="relative hidden shrink-0 flex-col items-center md:flex md:w-16">
        <span className="whisper text-[9px]">Zero-PHI</span>
        <div className="relative flex w-full flex-1 items-center justify-center py-1">
          <span aria-hidden className="absolute inset-y-0 left-1/2 border-l border-dashed border-ink-35" />
          <svg viewBox="0 0 56 12" className="relative h-3 w-full bg-canvas" fill="none">
            <path
              d="M2 6h44"
              stroke={stroke}
              strokeWidth="1.5"
              strokeLinecap="round"
              className={active ? 'suraksha-dash-flow' : undefined}
            />
            <path d="M46 2.5 52.5 6 46 9.5" stroke={stroke} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          {showDot && (
            <span
              className="intake-flow-dot absolute top-1/2 h-1.5 w-1.5 rounded-full bg-[#0F766E]"
              style={{ transform: 'translate(-50%, -50%)' }}
            />
          )}
        </div>
        <span className="whisper text-[9px]">features only</span>
      </div>
      {/* Mobile — dashed horizontal wall */}
      <div className="relative flex h-10 items-center justify-center gap-2 md:hidden" aria-hidden>
        <span className="whisper text-[9px]">Zero-PHI · features only</span>
        <span aria-hidden className="h-0 flex-1 border-t border-dashed border-ink-35" />
        <svg viewBox="0 0 12 32" className="h-8 w-3" fill="none">
          <path
            d="M6 2v22"
            stroke={stroke}
            strokeWidth="1.5"
            strokeLinecap="round"
            className={active ? 'suraksha-dash-flow' : undefined}
          />
          <path d="M2.5 24 6 30 9.5 24" stroke={stroke} strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </div>
    </>
  );
}

/** Danger/teal/neutral indicator dot — always paired with its label (L5). */
function FlagDot({ flag }: { flag: 'danger' | 'teal' | 'neutral' }) {
  return (
    <span
      aria-hidden
      className={`h-1.5 w-1.5 shrink-0 rounded-full ${
        flag === 'danger' ? 'bg-danger' : flag === 'teal' ? 'bg-teal' : 'bg-ink-35'
      }`}
    />
  );
}

// --------------------------------- The act ------------------------------------

export interface Act0Props {
  apiMode: ApiMode;
  isActive: boolean; // true while this act owns the viewport
  /** Step into Act 1 (02 · RISK REVEAL). */
  onContinue: () => void;
}

export default function Act0IntakePipeline({ apiMode, isActive, onContinue }: Act0Props) {
  const [result, setResult] = useState<IntakePipelineResult | null>(null);
  const [running, setRunning] = useState(false);
  /** Illumination cursor: -1 idle · 0..3 the running stage · 4 all done. */
  const [stageIdx, setStageIdx] = useState(-1);
  const [pageIdx, setPageIdx] = useState(0);
  const [elapsed, setElapsed] = useState(0);
  const [markdownOpen, setMarkdownOpen] = useState(false);
  const [lightbox, setLightbox] = useState(false);

  const runSeqRef = useRef(0);
  const timeoutsRef = useRef<number[]>([]);
  const intervalsRef = useRef<number[]>([]);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const clearTimers = useCallback(() => {
    timeoutsRef.current.forEach(clearTimeout);
    intervalsRef.current.forEach(clearInterval);
    timeoutsRef.current = [];
    intervalsRef.current = [];
  }, []);

  /** Run the live intake pipeline (replays the animated movie). */
  const run = useCallback(
    async (file?: File) => {
      const seq = ++runSeqRef.current;
      clearTimers();
      setRunning(true);
      setStageIdx(0);
      setPageIdx(0);
      setMarkdownOpen(false);
      setElapsed(0);
      const started = performance.now();
      intervalsRef.current.push(
        window.setInterval(() => {
          if (runSeqRef.current === seq) setElapsed(performance.now() - started);
        }, 100),
      );
      STAGE_BEATS_MS.forEach((beat, i) => {
        timeoutsRef.current.push(
          window.setTimeout(() => {
            if (runSeqRef.current === seq) setStageIdx(i + 1);
          }, beat),
        );
      });
      // The movie always completes before the result settles.
      const floor = new Promise<void>((resolve) => {
        timeoutsRef.current.push(window.setTimeout(resolve, RUN_FLOOR_MS));
      });
      const call = api.intakeAdmissionPdf(file ? { file, forceLive: true } : {});
      const [res] = await Promise.all([call, floor]);
      if (seq !== runSeqRef.current) return; // superseded by a newer run
      clearTimers();
      setResult(res.data);
      setElapsed(res.data.total_latency_ms);
      setRunning(false);
      setStageIdx(STAGE_COUNT); // every node done
      setPageIdx(1); // settle on p.6 — the page that carries Gluc 4.3
    },
    [clearTimers],
  );

  // Auto-run when the act takes the stage — the demo opens with the movie.
  useEffect(() => {
    if (!isActive) return;
    void run();
  }, [isActive, run]);

  // Drop all pending timers on unmount.
  useEffect(() => clearTimers, [clearTimers]);

  // Auto-cycle the document deck while the parser runs.
  useEffect(() => {
    if (!running) return;
    const t = window.setInterval(() => setPageIdx((p) => (p + 1) % 3), PAGE_CYCLE_MS);
    intervalsRef.current.push(t);
    return () => clearInterval(t);
  }, [running]);

  // Close the lightbox with Escape — same overlay rule as the drawers.
  useEffect(() => {
    if (!lightbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setLightbox(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [lightbox]);

  const stages = result?.stages ?? fallbackIntakePipeline.stages;
  const pages = result?.pages ?? fallbackIntakePipeline.pages;
  const model = result?.stage1_model ?? fallbackIntakePipeline.stage1_model;
  const activePage = pages[Math.min(pageIdx, pages.length - 1)] ?? pages[0];
  const parsed = result != null;

  const stageState = (i: number): StageState =>
    stageIdx < 0 ? 'pending' : i < stageIdx ? 'done' : i === stageIdx ? 'active' : 'pending';

  /** Connector i (after node i) is hot while node i runs. */
  const connectorActive = (i: number) => running && stageIdx === i;
  const showFlowDot = (i: number) => running && stageIdx === i && stageIdx < STAGE_COUNT - 1;

  const modeChip = running
    ? 'PARSING…'
    : result
      ? result.mode === 'fallback'
        ? 'DEMO SNAPSHOT'
        : result.mode.toUpperCase()
      : '';
  const latencyChip = parsed
    ? `${result!.total_latency_ms.toLocaleString('en-CA')} ms`
    : running
      ? `${Math.round(elapsed)} ms`
      : '';

  const jumpToPage = (pageNumber: number) => {
    const idx = pages.findIndex((p) => p.page_number === pageNumber);
    if (idx >= 0) setPageIdx(idx);
  };

  const handleFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const f = e.target.files?.[0];
    if (!f) return;
    void run(f);
    e.target.value = ''; // allow re-uploading the same file
  };

  const s1 = result?.stage1_result ?? null;

  return (
    <article aria-label="Act 0 — Live intake" className="glyco-act-in mx-auto w-full max-w-[1200px]">
      {/* Kicker · whisper */}
      <div className="flex items-baseline justify-between gap-4">
        <span className="kicker">01 · LIVE INTAKE</span>
        <span className="whisper">{actWhisper(0, apiMode)}</span>
      </div>
      <h1 className="mt-3 font-display text-[28px] font-medium leading-tight text-ink">
        Three pages in. One calibrated risk out.
      </h1>

      {/* ---------------- Animated 4-node workflow diagram ---------------- */}
      <div className="mt-6" role="list" aria-label="Intake pipeline stages">
        <div className="flex items-baseline justify-end gap-3">
          <span className="whisper" aria-hidden={!modeChip}>
            {modeChip}
          </span>
          <span className="font-mono text-[11px] tabular-nums text-ink-60" aria-hidden={!latencyChip}>
            {latencyChip}
          </span>
        </div>
        <div className="mt-1.5 flex flex-col md:flex-row md:items-stretch">
          {stages.map((s, i) => (
            <Fragment key={s.id}>
              {i > 0 &&
                (i === 3 ? (
                  <BoundaryConnector active={connectorActive(2)} showDot={showFlowDot(2)} />
                ) : (
                  <Connector active={connectorActive(i - 1)} showDot={showFlowDot(i - 1)} />
                ))}
              <div role="listitem">
                <StageNode index={i} stage={s} state={stageState(i)} />
              </div>
            </Fragment>
          ))}
        </div>
      </div>

      {/* ---------------- 12-col editorial grid: deck | extraction ---------------- */}
      <div className="mt-8 grid grid-cols-1 gap-x-10 gap-y-8 lg:grid-cols-12">
        {/* Left 5 — the real 3-page challenge document deck */}
        <div className="lg:col-span-5">
          {/* Segmented page tabs */}
          <div className="flex overflow-hidden rounded-control border border-hairline bg-surface" role="tablist" aria-label="Admission note pages">
            {pages.map((p, i) => (
              <button
                key={p.page_number}
                type="button"
                role="tab"
                aria-selected={i === pageIdx}
                onClick={() => setPageIdx(i)}
                className={`flex-1 px-2 py-2 text-[11.5px] font-semibold transition-colors duration-150 ease-out motion-reduce:transition-none ${
                  i === pageIdx ? 'bg-teal-tint text-teal' : 'text-ink-60 hover:bg-canvas hover:text-ink'
                } ${i > 0 ? 'border-l border-hairline' : ''}`}
              >
                p.{p.page_number} {p.label}
              </button>
            ))}
          </div>

          {/* Paper frame with the real page + scan beam while parsing */}
          <div className="relative mt-3 overflow-hidden rounded-card border border-hairline bg-white">
            {running && (
              <span
                aria-hidden
                className="intake-scan-beam pointer-events-none absolute left-0 right-0 z-10 h-[2px] bg-teal [box-shadow:0_0_8px_rgba(15,118,110,0.45)]"
              />
            )}
            <button
              type="button"
              onClick={() => setLightbox(true)}
              aria-label={`Expand page ${activePage?.page_number} of the admission note`}
              className="block w-full cursor-zoom-in"
            >
              <img
                src={activePage?.image_url}
                alt={`Admission note page ${activePage?.page_number} — ${activePage?.label}`}
                className="max-h-[430px] w-full object-contain"
                loading="eager"
              />
            </button>
          </div>

          {/* Deck actions */}
          <div className="mt-3 flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => void run()}
              disabled={running}
              className="inline-flex items-center gap-2 rounded-control bg-teal px-4 py-2.5 text-[13px] font-semibold text-white transition-colors duration-150 ease-out hover:bg-teal-hover disabled:cursor-not-allowed disabled:opacity-60"
            >
              {running ? <Spinner /> : (
                <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                  <path d="M3 8h7" />
                  <path d="M7.5 4.5 11 8l-3.5 3.5" />
                  <path d="M2.5 3v10" />
                </svg>
              )}
              Run Live Parse &amp; Score
            </button>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-2 rounded-control border border-hairline bg-surface px-4 py-2.5 text-[13px] font-medium text-ink-60 transition-colors duration-150 ease-out hover:border-teal-border hover:text-teal"
            >
              <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                <path d="M8 11V3" />
                <path d="m5 6 3-3 3 3" />
                <path d="M2.5 11.5v2h11v-2" />
              </svg>
              Upload PDF / Slip
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="application/pdf,image/png,image/jpeg"
              className="hidden"
              onChange={handleFile}
              aria-label="Upload a PDF or image to parse live"
            />
          </div>
        </div>

        {/* Right 7 — structured extraction → Stage 1 risk handoff */}
        <div className="lg:col-span-7">
 {/* 3 hairline clinical signal groups */}
          {parsed ? (
            <div className="space-y-4">
              {result!.extracted_groups.map((g, gi) => (
                <section key={g.group} className="border-t border-hairline pt-3.5">
                  <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-ink-60">{g.group}</h3>
                  <ul className="mt-2 space-y-1.5">
                    {g.items.map((item, ii) => (
                      <li
                        key={item.label}
                        className="glyco-pop-in flex items-center gap-2.5"
                        style={{ animationDelay: `${gi * 90 + ii * 60}ms` }}
                      >
                        <FlagDot flag={item.flag} />
                        <span className="min-w-0 flex-1 truncate text-[13px] font-medium text-ink" title={item.label}>
                          {item.label}
                        </span>
                        <span className="font-mono text-[12.5px] tabular-nums text-ink">{item.value}</span>
                        <button
                          type="button"
                          onClick={() => jumpToPage(item.page)}
                          title={`Show p.${item.page} in the document viewer`}
                          className={`rounded-full border px-2 py-0.5 font-mono text-[10.5px] tabular-nums transition-colors duration-150 ease-out motion-reduce:transition-none ${
                            activePage?.page_number === item.page
                              ? 'border-teal-border bg-teal-tint text-teal'
                              : 'border-hairline text-ink-60 hover:border-teal-border hover:text-teal'
                          }`}
                        >
                          p.{item.page}
                        </button>
                      </li>
                    ))}
                  </ul>
                </section>
              ))}
            </div>
          ) : (
            <div className="space-y-4" aria-live="polite" aria-label="Parsing admission note">
              {[0, 1, 2].map((i) => (
                <div key={i} className="border-t border-hairline pt-3.5">
                  <ShimmerLine className="w-32" />
                  <div className="mt-3 space-y-2.5">
                    <ShimmerLine className="w-full" />
                    <ShimmerLine className="w-5/6" />
                    <ShimmerLine className="w-2/3" />
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Collapsible parse-v5.0 raw markdown inspector */}
          {parsed && (
            <div className="mt-4 border-t border-hairline pt-3">
              <button
                type="button"
                onClick={() => setMarkdownOpen((v) => !v)}
                aria-expanded={markdownOpen}
                className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-ink-60 transition-colors duration-150 ease-out hover:text-teal"
              >
                <svg
                  viewBox="0 0 12 12"
                  className={`h-2.5 w-2.5 transition-transform duration-150 ease-out motion-reduce:transition-none ${markdownOpen ? 'rotate-90' : ''}`}
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.5"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden
                >
                  <path d="M4 2.5 8 6l-4 3.5" />
                </svg>
                parse-v5.0 raw markdown
              </button>
              {markdownOpen && (
                <pre className="glyco-pop-in mt-2 max-h-56 overflow-auto whitespace-pre-wrap rounded-control border border-hairline bg-white p-3 font-mono text-[11.5px] leading-relaxed text-ink-60">
                  {result!.combined_markdown}
                </pre>
              )}
            </div>
          )}

          {/* ---------------- Stage 1 handoff strip ---------------- */}
          <div className="mt-5 rounded-card border border-hairline bg-surface px-5 py-4">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span className="kicker">Stage 1 handoff</span>
              <span className="font-mono text-[11px] tabular-nums text-ink-60">
                {model.active_name} · Test C={model.test_auroc} · R²={model.test_r2} · Eavg={model.test_eavg}
              </span>
              <span className="inline-flex items-center rounded-full border border-teal-border bg-teal-tint px-2 py-0.5 font-mono text-[10px] font-medium tabular-nums text-teal">
                {model.swap_ready}
              </span>
            </div>

            {s1 ? (
              <div className="glyco-pop-in mt-3 flex flex-wrap items-center justify-between gap-x-8 gap-y-4">
                <div className="flex items-baseline gap-x-6">
                  <RiskHero value={s1.probability_72h} tone="danger" size={56} />
                  <div className="font-mono text-[12px] tabular-nums leading-relaxed text-ink-60">
                    <div>
                      90% interval [{Math.round(s1.conformal_interval_90[0] * 100)}–
                      {Math.round(s1.conformal_interval_90[1] * 100)}%]
                    </div>
                    <div>Peak {s1.peak_risk_window}</div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={onContinue}
                  className="inline-flex items-center gap-2 rounded-control bg-teal px-4 py-2.5 text-[13px] font-semibold text-white transition-colors duration-150 ease-out hover:bg-teal-hover"
                >
                  Reveal Risk Verdict
                  <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                    <path d="M3 8h9" />
                    <path d="m9 4.5 3.5 3.5L9 11.5" />
                  </svg>
                </button>
              </div>
            ) : (
              <p className="mt-3 text-[13px] text-ink-60">
                {running ? 'Stage 1 local weights scoring the SI feature vector…' : 'Run the pipeline — the calibrated verdict lands here.'}
              </p>
            )}
          </div>
        </div>
      </div>

      {/* Click-to-expand lightbox — the floating layer (shadow allowed, L4) */}
      {lightbox && activePage && (
        <div
          role="dialog"
          aria-modal="true"
          aria-label={`Admission note page ${activePage.page_number}`}
          className="fixed inset-0 z-50 flex items-center justify-center bg-canvas/95 p-6"
          onClick={() => setLightbox(false)}
        >
          <div className="relative max-h-full" onClick={(e) => e.stopPropagation()}>
            <img
              src={activePage.image_url}
              alt={`Admission note page ${activePage.page_number} — ${activePage.label}`}
              className="max-h-[88vh] w-auto rounded-card border border-hairline bg-white object-contain [box-shadow:0_8px_24px_rgba(20,20,19,0.10)]"
            />
            <div className="mt-2 flex items-center justify-between">
              <span className="font-mono text-[11px] tabular-nums text-ink-60">
                p.{activePage.page_number} · {activePage.label}
              </span>
              <button
                type="button"
                onClick={() => setLightbox(false)}
                className="rounded-control border border-hairline bg-surface px-3 py-1 text-[12px] font-medium text-ink-60 transition-colors duration-150 ease-out hover:text-ink"
              >
                Close (Esc)
              </button>
            </div>
          </div>
        </div>
      )}
    </article>
  );
}
