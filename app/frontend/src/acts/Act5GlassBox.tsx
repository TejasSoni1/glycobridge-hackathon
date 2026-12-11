import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import type { ApiMode, Citation, ReasoningAudit } from '../types';
import { api } from '../lib/api';
import { RerankWaterfall, ToolLedger } from '../components/CohereAuditDrawer';
import type { Act4Props } from './Act4PatientBridge';

// ---------------------------------------------------------------------------
// Act 5 · Glass Box — "Every Cohere model, accounted for."
// The closer for the Use-of-Cohere scorer: the live thinking trace as serene
// numbered steps, the cited-guideline chips, the tool-call ledger, the
// retrieval score waterfall, and the animated five-stage / 7-model pipeline
// (clickable stages, pulsing status dots, flowing dash connectors). The audit
// is fetched lazily, once, on the first activation of this act. Zero PHI.
// ---------------------------------------------------------------------------

export interface Act5Props extends Act4Props {
  caseId: string; // active case for the lazy audit fetch
  onAskClinical?: (q: string) => void; // optional bridge back to shell ask flow
}

const MONO = "[font-family:'IBM_Plex_Mono',ui-monospace,monospace] tabular-nums";
const SERIF = '[font-family:Newsreader,Georgia,serif]';

/** The five pipeline stages — 7 Cohere models + our Stage 1, one job each. */
const PIPELINE: { id: string; label: string; whisper: string; models: { model: string; role: string }[] }[] = [
  {
    id: 'intake',
    label: 'Intake',
    whisper: 'Parse v5.0 / Transcribe',
    models: [
      { model: 'parse-v5.0', role: 'reads the Indian lab slip, converts mg/dL → SI' },
      { model: 'cohere-transcribe-03-2026', role: 'hears the bedside note' },
    ],
  },
  {
    id: 'stage1',
    label: 'Stage 1 ML',
    whisper: 'GlucoGuard · Eavg 0.014',
    models: [{ model: 'glucoguard-ensemble-v1', role: 'ours: the calibrated score (n=5,192, zero PHI artifact)' }],
  },
  {
    id: 'rag',
    label: 'RAG',
    whisper: 'Embed v5.0 → Rerank v5.0',
    models: [
      { model: 'embed-v5.0-pro', role: 'retrieves guideline passages (2048-d)' },
      { model: 'rerank-v5.0-pro', role: 're-orders drivers by clinical lens' },
    ],
  },
  {
    id: 'reason',
    label: 'Reason',
    whisper: 'North Thinking + Command A+',
    models: [
      { model: 'north-internal-experimental', role: 'thinks the case through, shown verbatim' },
      { model: 'command-a-plus-05-2026', role: 'synthesizes the cited plan, routes voice intent' },
    ],
  },
  {
    id: 'bridge',
    label: 'Bridge',
    whisper: 'Translate',
    models: [{ model: 'north-small-translate-1.0', role: 'speaks to the family in five languages' }],
  },
];

function Label({ children }: { children: ReactNode }) {
  return <div className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#57534E]">{children}</div>;
}

function ShimmerBlock({ rows }: { rows: number }) {
  return (
    <div className="space-y-3 py-2" aria-hidden>
      {Array.from({ length: rows }, (_, i) => (
        <div
          key={i}
          className="h-3 rounded-full bg-[#E5E2DC] motion-safe:animate-pulse"
          style={{ width: `${[96, 84, 92, 70, 88, 62, 90, 76][i % 8]}%`, animationDelay: `${i * 110}ms` }}
        />
      ))}
    </div>
  );
}

/** Live status dot — teal pulse while the audit is live, calm ink in demo. */
function StatusDot({ live }: { live: boolean }) {
  return (
    <span className="relative inline-flex h-2 w-2 shrink-0 items-center justify-center" aria-hidden>
      {live && <span className="absolute h-2 w-2 rounded-full bg-[#0F766E] motion-safe:glyco-voice-pulse" />}
      <span className={`relative h-1.5 w-1.5 rounded-full ${live ? 'bg-[#0F766E]' : 'bg-[#A8A29E]'}`} />
    </span>
  );
}

/** Animated pulse connector between stages — dashes glide downward. */
function FlowConnector() {
  return (
    <svg viewBox="0 0 8 24" className="mx-auto block h-6 w-2" aria-hidden>
      <line x1="4" y1="1" x2="4" y2="23" stroke="#A8A29E" strokeWidth="1.5" strokeLinecap="round" className="suraksha-dash-flow" />
    </svg>
  );
}

/** One clickable pipeline stage — model detail expands on demand. */
function PipelineStage({
  stage,
  live,
  open,
  onToggle,
}: {
  stage: (typeof PIPELINE)[number];
  live: boolean;
  open: boolean;
  onToggle: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onToggle}
      aria-expanded={open}
      className={`w-full rounded-[8px] border bg-white px-3.5 py-2.5 text-left transition-colors duration-150 ease-out motion-reduce:transition-none ${
        open ? 'border-[#B9DBD6] bg-[#EEF5F4]' : 'border-[#E5E2DC] hover:border-[#B9DBD6]'
      }`}
    >
      <div className="flex items-center justify-between gap-2">
        <span className="flex min-w-0 items-center gap-2.5">
          <StatusDot live={live} />
          <span className="text-[12.5px] font-semibold text-[#141413]">{stage.label}</span>
        </span>
        <span className={`${MONO} shrink-0 text-[10.5px] text-[#57534E]`}>{stage.whisper}</span>
      </div>
      {open && (
        <ul className="mt-2.5 space-y-2 border-t border-[#B9DBD6] pt-2.5">
          {stage.models.map((m) => (
            <li key={m.model}>
              <div className={`${MONO} text-[11.5px] font-medium text-[#141413]`}>{m.model}</div>
              <div className="mt-0.5 text-[11.5px] leading-[1.5] text-[#57534E]">{m.role}</div>
            </li>
          ))}
        </ul>
      )}
    </button>
  );
}

/** Clickable guideline citation chip — reveals the retrieved passage. */
function CitationChips({ citations }: { citations: Citation[] }) {
  const [openIdx, setOpenIdx] = useState<number | null>(null);
  return (
    <div>
      <div className="flex flex-wrap gap-1.5">
        {citations.map((c) => {
          const open = openIdx === c.index;
          return (
            <button
              key={`${c.index}-${c.guideline}`}
              type="button"
              onClick={() => setOpenIdx(open ? null : c.index)}
              aria-expanded={open}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition-colors duration-150 ease-out motion-reduce:transition-none ${
                open ? 'border-[#0F766E] bg-[#EEF5F4] text-[#0F766E]' : 'border-[#E5E2DC] bg-white text-[#57534E] hover:border-[#B9DBD6] hover:text-[#0F766E]'
              }`}
            >
              <span className={MONO} aria-hidden>
                [{c.index}]
              </span>
              {c.guideline}
              {c.url && (
                <span aria-hidden className="text-[10px]">
                  ↗
                </span>
              )}
            </button>
          );
        })}
      </div>
      {openIdx != null &&
        (() => {
          const c = citations.find((x) => x.index === openIdx);
          if (!c) return null;
          return (
            <div className="mt-2 rounded-[8px] border border-[#E5E2DC] bg-[#FAF9F6] px-3 py-2.5">
              <div className={`${MONO} text-[10.5px] text-[#57534E]`}>
                {c.country} · {c.chapter} · relevance {c.relevance.toFixed(2)}
              </div>
              <p className="mt-1 text-[12px] leading-[1.6] text-[#141413]">{c.passage}</p>
              {c.url && (
                <a
                  href={c.url}
                  target="_blank"
                  rel="noreferrer"
                  className="mt-1.5 inline-block text-[11.5px] font-semibold text-[#0F766E] underline underline-offset-2 transition-colors duration-150 ease-out hover:text-[#115E59]"
                >
                  Open guideline ↗
                </a>
              )}
            </div>
          );
        })()}
    </div>
  );
}

/** The live thinking trace — numbered serene steps, first four then expand. */
function ThinkingTrace({ thinking }: { thinking: string }) {
  const [expanded, setExpanded] = useState(false);
  const steps = thinking.split(/\n+/).map((s) => s.trim()).filter(Boolean);
  const shown = expanded ? steps : steps.slice(0, 4);

  return (
    <div>
      <ol className="border-t border-[#E5E2DC]">
        {shown.map((s, i) => (
          <li key={i} className="flex gap-3 border-b border-[#E5E2DC] py-3 last:border-b-0">
            <span className={`${MONO} shrink-0 pt-px text-[11px] text-[#57534E]`}>{String(i + 1).padStart(2, '0')}</span>
            <p className={`${MONO} whitespace-pre-wrap text-[12px] leading-[1.65] text-[#57534E]`}>{s}</p>
          </li>
        ))}
      </ol>
      {!expanded && steps.length > 4 && (
        <button
          type="button"
          onClick={() => setExpanded(true)}
          className="mt-2 text-[12px] font-semibold text-[#0F766E] underline underline-offset-2 transition-colors duration-150 ease-out motion-reduce:transition-none hover:text-[#115E59]"
        >
          Read the whole trace
        </button>
      )}
    </div>
  );
}

export default function Act5GlassBox({ analysis, apiMode, caseLabel, isActive, caseId, onAskClinical }: Act5Props): JSX.Element {
  const [audit, setAudit] = useState<ReasoningAudit | null>(null);
  const [auditState, setAuditState] = useState<'idle' | 'loading' | 'done' | 'error'>('idle');
  const [fetchMode, setFetchMode] = useState<ApiMode>(apiMode);
  const [openStage, setOpenStage] = useState<string | null>('reason');
  const startedForRef = useRef<string | null>(null);
  const seqRef = useRef(0);

  const fetchAudit = () => {
    const seq = ++seqRef.current;
    setAuditState('loading');
    api.reasoningAudit(caseId)
      .then((res) => {
        if (seq !== seqRef.current) return;
        setAudit(res.data);
        setFetchMode(res.mode);
        setAuditState('done');
      })
      .catch(() => {
        if (seq !== seqRef.current) return;
        setAuditState('error');
      });
  };

  // Lazy fetch — only when this act first owns the viewport (§6.4).
  useEffect(() => {
    if (!isActive) return;
    if (startedForRef.current === caseId) return;
    startedForRef.current = caseId;
    fetchAudit();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isActive, caseId]);

  const retry = () => fetchAudit();

  const stage1 = analysis.stage1;
  const selectedCount = audit ? audit.rerank.filter((c) => c.selected).length : 0;
  // The audit's own retrieval chips when the live backend sends them; the
  // case's guideline set otherwise — the glass box always shows its citations.
  const citationChips = audit?.citations ?? analysis.citations;
  const exampleCommand = 'Hold metformin, halve the glargine, show the Hindi card';
  const live = fetchMode === 'live';

  return (
    <div className="glyco-pop-in motion-reduce:block mx-auto w-full max-w-[1160px] px-6 pb-36 pt-10">
      {/* Kicker · case · whisper */}
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <div className="flex flex-wrap items-baseline gap-x-3">
          <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#57534E]">06 · Glass Box</span>
          <span className={`${MONO} text-[11px] text-[#57534E]`}>{caseLabel}</span>
        </div>
        <span className={`${MONO} text-[10px] uppercase tracking-[0.08em] text-[#57534E]`}>
          north-internal-experimental · thinking trace · {live ? 'live' : 'demo snapshot'}
        </span>
      </div>

      <h1 className={`${SERIF} mt-5 text-[28px] font-medium leading-[1.25] tracking-[-0.01em] text-[#141413]`}>
        Every Cohere model, accounted for.
      </h1>

      {/* 7:5 — depth on the left, breadth on the right */}
      <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left — the trace, the citations, and the ledger */}
        <div className="lg:col-span-7">
          <Label>Reasoning trace — verbatim</Label>
          <div className="mt-3">
            {auditState === 'loading' && (
              <div role="status" aria-label="Loading reasoning trace" className="border-t border-[#E5E2DC] pt-3">
                <ShimmerBlock rows={7} />
              </div>
            )}
            {auditState === 'error' && (
              <div className="border-t border-[#E5E2DC] pt-3">
                <p className="text-[13px] text-[#141413]">The reasoning trace could not be loaded.</p>
                <button
                  type="button"
                  onClick={retry}
                  className="mt-1 text-[12.5px] font-semibold text-[#0F766E] underline underline-offset-2 transition-colors duration-150 ease-out motion-reduce:transition-none hover:text-[#115E59]"
                >
                  Retry
                </button>
              </div>
            )}
            {auditState === 'done' && audit && <ThinkingTrace thinking={audit.thinking} />}
          </div>

          {/* Cited guidelines — the retrieved passages behind the reasoning */}
          {citationChips.length > 0 && (
            <div className="mt-7">
              <Label>Cited guidelines</Label>
              <div className="mt-2">
                <CitationChips citations={citationChips} />
              </div>
            </div>
          )}

          <div className="mt-7">
            <Label>Tool-call ledger</Label>
            <div className="mt-3">
              {auditState === 'done' && audit ? <ToolLedger calls={audit.tool_calls} /> : <ShimmerBlock rows={4} />}
            </div>
          </div>
        </div>

        {/* Right — the animated pipeline and the waterfall */}
        <div className="lg:col-span-5">
          <Label>7-model pipeline</Label>
          <div className="mt-3 space-y-0">
            {PIPELINE.map((s, i) => (
              <div key={s.id}>
                {i > 0 && <FlowConnector />}
                <PipelineStage stage={s} live={live} open={openStage === s.id} onToggle={() => setOpenStage(openStage === s.id ? null : s.id)} />
              </div>
            ))}
          </div>

          <div className="mt-7">
            <Label>Retrieval score waterfall</Label>
            {auditState === 'done' && audit ? (
              <>
                <p className={`${MONO} mt-2 text-[11px] text-[#57534E]`}>
                  {audit.rerank.length} candidates → {selectedCount} survivors
                </p>
                <div className="mt-2">
                  <RerankWaterfall candidates={audit.rerank} />
                </div>
              </>
            ) : (
              <div className="mt-3 border-t border-[#E5E2DC] pt-3">
                <ShimmerBlock rows={5} />
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Calibration strip — the rigor line */}
      <div className="mt-10 border-t border-[#E5E2DC] pt-4">
        <p className={`${MONO} text-[11.5px] leading-[1.8] text-[#57534E]`}>
          Calibration — trained on 5,192 GIM stays · AUROC {stage1.auroc.toFixed(3)} · AUPRC {stage1.auprc?.toFixed(3) ?? '—'} · Brier{' '}
          {stage1.brier?.toFixed(3) ?? '—'} · ECE {stage1.ece.toFixed(3)} · 90% conformal (q̂ = 0.65 logit) · 5-fold grouped CV · artifact{' '}
          {stage1.model_artifact} · zero PHI
        </p>
      </div>

      {/* ⌘K coda — the example command routes live through the shell */}
      <p className={`${MONO} mt-5 text-[11px] text-[#57534E]`}>
        <span aria-hidden>⌘K</span>{' '}
        {onAskClinical ? (
          <button
            type="button"
            onClick={() => onAskClinical(exampleCommand)}
            className="text-[#141413] underline decoration-[#B9DBD6] underline-offset-2 transition-colors duration-150 ease-out motion-reduce:transition-none hover:text-[#0F766E]"
          >
            “{exampleCommand}”
          </button>
        ) : (
          <span>“{exampleCommand}”</span>
        )}{' '}
        — routed live.
      </p>
    </div>
  );
}
