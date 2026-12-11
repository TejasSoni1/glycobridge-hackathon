import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import type { ApiMode, ReasoningAudit } from '../types';
import { api } from '../lib/api';
import { RerankWaterfall, ToolLedger } from '../components/CohereAuditDrawer';
import type { Act4Props } from './Act4PatientBridge';

// ---------------------------------------------------------------------------
// Act 5 · Glass Box — "Every Cohere model, accounted for."
// The closer for the Use-of-Cohere scorer: the live thinking trace as serene
// numbered steps (never a JSON wall), the tool-call ledger, the retrieval
// score waterfall, the seven-model roster, and the Stage 1 calibration strip.
// The audit is fetched lazily, once, on the first activation of this act.
// ---------------------------------------------------------------------------

export interface Act5Props extends Act4Props {
  caseId: string; // active case for the lazy audit fetch
  onAskClinical?: (q: string) => void; // optional bridge back to shell ask flow
}

const MONO = "[font-family:'IBM_Plex_Mono',ui-monospace,monospace] tabular-nums";
const SERIF = '[font-family:Newsreader,Georgia,serif]';

/** §5.5.4 roster copy — verbatim, one line each. Stage 1 is inset as "ours". */
const ROSTER: { model: string; role: string; ours?: boolean }[] = [
  { model: 'stage1-model.json', role: 'ours: the calibrated score (n=5,192, zero PHI artifact)', ours: true },
  { model: 'north-internal-experimental', role: 'thinks the case through, shown verbatim' },
  { model: 'command-a-plus-05-2026', role: 'synthesizes the cited plan, routes voice intent' },
  { model: 'embed-v5.0-pro', role: 'retrieves guideline passages (2048-d)' },
  { model: 'rerank-v5.0-pro', role: 're-orders drivers by clinical lens' },
  { model: 'parse-v5.0', role: 'reads the Indian lab slip, converts mg/dL → SI' },
  { model: 'cohere-transcribe-03-2026', role: 'hears the bedside note' },
  { model: 'north-small-translate-1.0', role: 'speaks to the family in five languages' },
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
  const exampleCommand = 'Hold metformin, halve the glargine, show the Hindi card';

  return (
    <div className="glyco-pop-in motion-reduce:block mx-auto w-full max-w-[1160px] px-6 pb-32 pt-10">
      {/* Kicker · case · whisper */}
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <div className="flex flex-wrap items-baseline gap-x-3">
          <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#57534E]">05 · Glass Box</span>
          <span className={`${MONO} text-[11px] text-[#57534E]`}>{caseLabel}</span>
        </div>
        <span className={`${MONO} text-[10px] uppercase tracking-[0.08em] text-[#57534E]`}>
          north-internal-experimental · thinking trace · {fetchMode === 'live' ? 'live' : 'demo snapshot'}
        </span>
      </div>

      <h1 className={`${SERIF} mt-5 text-[28px] font-medium leading-[1.25] tracking-[-0.01em] text-[#141413]`}>
        Every Cohere model, accounted for.
      </h1>

      {/* 7:5 — depth on the left, breadth on the right */}
      <div className="mt-8 grid grid-cols-1 gap-8 lg:grid-cols-12">
        {/* Left — the trace and the ledger */}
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

          <div className="mt-7">
            <Label>Tool-call ledger</Label>
            <div className="mt-3">
              {auditState === 'done' && audit ? <ToolLedger calls={audit.tool_calls} /> : <ShimmerBlock rows={4} />}
            </div>
          </div>
        </div>

        {/* Right — roster and waterfall */}
        <div className="lg:col-span-5">
          <Label>Seven models, one job each</Label>
          <p className="mt-1 text-[11px] text-[#57534E]">7 Cohere models + our Stage 1</p>
          <ul className="mt-3 border-t border-[#E5E2DC]">
            {ROSTER.map((r) => (
              <li
                key={r.model}
                className={`border-b border-[#E5E2DC] py-2.5 last:border-b-0 ${r.ours ? 'ml-3 border-l-2 border-[#B9DBD6] pl-3' : ''}`}
              >
                <div className={`${MONO} text-[12px] font-medium text-[#141413]`}>{r.model}</div>
                <div className="mt-0.5 text-[12px] leading-[1.5] text-[#57534E]">{r.role}</div>
              </li>
            ))}
          </ul>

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
          Calibration — trained on 5,192 GIM stays · AUROC {stage1.auroc.toFixed(3)} · AUPRC {stage1.auprc.toFixed(3)} · Brier{' '}
          {stage1.brier.toFixed(3)} · ECE {stage1.ece.toFixed(3)} · 90% conformal (q̂ = 1.304 logit) · 5-fold grouped CV · artifact{' '}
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
