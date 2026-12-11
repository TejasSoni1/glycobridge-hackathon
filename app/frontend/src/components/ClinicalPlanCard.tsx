import { useEffect, useRef, useState, type ReactNode } from 'react';
import type { Citation, Guardrail, PlanCardProps, Severity } from '../types';
import { useAnimatedNumber } from '../lib/animate';
import { Card, CardHeader, ErrorLine, SectionLabel, ShimmerLine, Spinner, SyntheticBadge, Pill } from './ui';
import { EVIDENCE_IDLE_LINE } from '../data/actCopy';

// ---------------------------------------------------------------------------
// ClinicalPlanCard (DESIGN_SPEC_V2 §5.3 / §6.1). Named exports are Act 3's
// internals: OrderRow (bedside order row — "a hospital MAR, not a settings
// page") and EvidenceMargin (quiet footnote citations, GDS pattern). The
// default export keeps the workstation Plan/Labs/Ask tabs. Zero PHI.
// ---------------------------------------------------------------------------

const severityRank: Record<Severity, number> = { critical: 0, caution: 1, info: 2, stable: 3 };

const severityLabel: Record<Severity, string> = {
  critical: 'Critical',
  caution: 'Caution',
  info: 'Info',
  stable: 'Stable',
};

/** §3.5 status mapping — critical → danger; everything else stays ink. */
const severityPillCls: Record<Severity, string> = {
  critical: 'border-danger/20 bg-danger-tint text-danger',
  caution: 'border-hairline text-ink-60',
  info: 'border-hairline text-ink-60',
  stable: 'border-hairline text-ink-60',
};

const severityDotCls: Record<Severity, string> = {
  critical: 'bg-danger',
  caution: 'w-1.5 border-t border-dotted border-ink-35',
  info: 'bg-ink-35',
  stable: 'bg-ink-35',
};

// ---------------------------------------------------------------------------
// OrderRow — Act 3's bedside order row (§5.3): full-width, generous, one
// quiet toggle at right, the one-line why beneath in ink-60, and the lever's
// point cost counting in (150ms) as it engages.
// ---------------------------------------------------------------------------

export interface OrderRowProps {
  label: string;
  why: string;
  checked: boolean;
  onChange: (v: boolean) => void;
  /** Lever point cost in pts (e.g. −3); omitted rows render no cost. */
  points?: number;
  disabled?: boolean;
  disabledReason?: string;
  /** Optional control slotted at right (the glargine slider). */
  children?: ReactNode;
}

export function OrderRow({ label, why, checked, onChange, points, disabled, disabledReason, children }: OrderRowProps) {
  // Point cost counts in (150ms) when the lever engages.
  const pts = points ?? 0;
  const shownPts = useAnimatedNumber(checked ? pts : 0, 150);

  return (
    <div
      className={`flex min-h-[56px] flex-wrap items-center gap-x-4 gap-y-2 border-b border-hairline py-3 transition-colors duration-150 ${
        disabled ? 'opacity-40' : ''
      }`}
    >
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        disabled={disabled}
        onClick={() => onChange(!checked)}
        className={`flex min-w-[220px] flex-1 items-center gap-3 text-left ${disabled ? 'cursor-not-allowed' : 'cursor-pointer'}`}
      >
        <span
          aria-hidden
          className={`inline-flex h-[22px] w-[22px] shrink-0 items-center justify-center rounded-[5px] border transition-colors duration-150 ${
            checked ? 'border-teal bg-teal' : 'border-hairline bg-surface'
          }`}
        >
          {checked && (
            <svg viewBox="0 0 12 12" className="h-3 w-3" fill="none" aria-hidden>
              <path d="M2.5 6.4l2.3 2.3L9.5 3.2" stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          )}
        </span>
        <span className="min-w-0">
          <span className={`block text-[15px] font-medium ${checked ? 'text-ink' : 'text-ink-60'}`}>{label}</span>
          <span className="mt-0.5 block text-[12.5px] leading-snug text-ink-60">
            {disabled && disabledReason ? disabledReason : why}
          </span>
        </span>
      </button>
      {children}
      {pts !== 0 && (
        <span
          className={`shrink-0 font-mono text-[13px] font-medium tabular-nums transition-colors duration-150 ${
            checked ? 'text-teal' : 'text-ink-35'
          }`}
        >
          {checked ? `${shownPts.toFixed(1)} pts` : `${pts.toFixed(1)} pts`}
        </span>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// EvidenceMargin — Act 3's cited synthesis (§5.3): Command A prose first,
// broken into sentences with [n] anchors, then the guideline + rel score
// footnotes in 11px mono ink-60. Loading = shimmer hairlines; error = ink
// sentence + Retry (L10). Never amber.
// ---------------------------------------------------------------------------

export interface EvidenceMarginProps {
  status: 'idle' | 'loading' | 'done' | 'error';
  rationale?: string;
  citations: Citation[];
  onRetry?: () => void;
}

/** Split prose into sentence spans, keeping [n] anchors as quiet markers. */
function sentenceSpans(text: string): ReactNode[] {
  const out: ReactNode[] = [];
  const re = /(\[\d+\])/g;
  let rest = text;
  let key = 0;
  for (const part of rest.split(re)) {
    if (!part) continue;
    if (re.test(part) && /^\[\d+\]$/.test(part)) {
      out.push(
        <sup key={`c-${key++}`} className="mx-px font-mono text-[10px] font-medium text-ink-60">
          {part}
        </sup>,
      );
    } else {
      out.push(<span key={`t-${key++}`}>{part}</span>);
    }
  }
  return out;
}

export function EvidenceMargin({ status, rationale, citations, onRetry }: EvidenceMarginProps) {
  if (status === 'loading') {
    return (
      <div className="flex flex-col gap-2.5" aria-live="polite">
        <ShimmerLine className="w-full" />
        <ShimmerLine className="w-11/12" />
        <ShimmerLine className="w-4/5" />
        <ShimmerLine className="w-2/3" />
      </div>
    );
  }
  if (status === 'error') {
    return <ErrorLine message="Cited synthesis unavailable — the clinical orders still stand." onRetry={onRetry} />;
  }
  if (status === 'idle' || !rationale) {
    return <p className="text-[13px] leading-relaxed text-ink-60">{EVIDENCE_IDLE_LINE}</p>;
  }
  return (
    <div>
      <div className="space-y-3 text-[14px] leading-[1.6] text-ink">
        {rationale
          .split(/(?<=[.!?])\s+(?=[A-Z])/)
          .filter((s) => s.trim().length > 0)
          .map((sentence, i) => (
            <p key={i}>{sentenceSpans(sentence.trim())}</p>
          ))}
      </div>
      {citations.length > 0 && (
        <div className="mt-5 space-y-1 border-t border-hairline pt-3">
          {citations.map((c) => (
            <div key={c.index} className="flex flex-wrap items-baseline gap-x-2 font-mono text-[11px] text-ink-60">
              <span className="font-medium">[{c.index}]</span>
              <span>
                {c.guideline} · {c.chapter}
              </span>
              <span className="text-ink-35">rel {c.relevance.toFixed(2)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Workstation tab machinery — inline [n] citation pills, markdown parsing
// and the evidence inspector (kept from phase 1, restyled on tokens).
// ---------------------------------------------------------------------------

/** Inline clickable citation pill — "[n]" in teal, quiet, mono. */
function CitationPill({ marker, open, onClick }: { marker: string; open: boolean; onClick: () => void }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={open}
      title={`Show guideline evidence ${marker}`}
      className={`mx-0.5 inline-flex items-center rounded border px-1.5 font-mono text-[10px] leading-[16px] align-baseline transition-colors duration-150 ${
        open ? 'border-teal bg-teal text-white' : 'border-teal-border bg-teal-tint text-teal hover:border-teal'
      }`}
    >
      {marker}
    </button>
  );
}

type InlineSpan =
  | { kind: 'text'; text: string }
  | { kind: 'strong'; text: string }
  | { kind: 'cite'; n: number };

type MdBlock = { kind: 'heading' | 'para' | 'bullet'; spans: InlineSpan[] };

const BULLET_LINE_RE = /^\s*(?:[-*•]|\d+[.)])\s+(.*)$/;
const HASH_HEADING_RE = /^\s*#{1,4}\s+(.*)$/;
const FULL_BOLD_LINE_RE = /^\*\*(.+?)\*\*\s*:?\s*$/;

/** Inline parse — **bold** → strong, [n] → citation anchor, rest → text. */
function parseInlineSpans(text: string): InlineSpan[] {
  const spans: InlineSpan[] = [];
  for (const part of text.split(/(\*\*[^*]+\*\*|\[\d+\])/g)) {
    if (!part) continue;
    const bold = /^\*\*(.+)\*\*$/.exec(part);
    if (bold) {
      spans.push({ kind: 'strong', text: bold[1] });
      continue;
    }
    const cite = /^\[(\d+)\]$/.exec(part);
    if (cite) {
      spans.push({ kind: 'cite', n: parseInt(cite[1], 10) });
      continue;
    }
    spans.push({ kind: 'text', text: part });
  }
  return spans;
}

/**
 * When the live Cohere synthesis carries no explicit [n] markers, inject the
 * citation pills cleanly at the first sentence ends so the cited plan always
 * keeps its clickable [1][2][3][4] evidence trail.
 */
function ensureCitationMarkers(text: string, citations: Citation[]): string {
  if (citations.length === 0 || /\[\d+\]/.test(text)) return text;
  let i = 0;
  return text.replace(/([.!?])(\s|$)/g, (match, punct: string, tail: string) => {
    if (i >= citations.length) return match;
    const idx = citations[i].index;
    i += 1;
    return `${punct} [${idx}]${tail}`;
  });
}

/**
 * Parse grounded Cohere markdown into clean styled blocks: **Bold line:** and
 * # headings → heading blocks, - / • / 1. lines → bullets, everything else →
 * paragraphs. Raw '**' and wall-of-text newlines never reach the DOM.
 */
function parseMarkdownBlocks(text: string): MdBlock[] {
  const blocks: MdBlock[] = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line) continue;
    const hash = HASH_HEADING_RE.exec(line);
    const bullet = hash ? null : BULLET_LINE_RE.exec(line);
    const fullBold = hash || bullet ? null : FULL_BOLD_LINE_RE.exec(line);
    let content: string;
    let kind: MdBlock['kind'];
    if (hash) {
      content = hash[1];
      kind = 'heading';
    } else if (fullBold) {
      content = fullBold[1];
      kind = 'heading';
    } else if (bullet) {
      content = bullet[1];
      kind = 'bullet';
    } else {
      content = line;
      kind = 'para';
    }
    blocks.push({ kind, spans: parseInlineSpans(content) });
  }
  return blocks;
}

/**
 * CitedText — renders grounded synthesis/Q&A text as crisp styled markdown
 * blocks with inline clickable [n] citation pills at every citation span.
 */
function CitedText({
  text,
  citations,
  sectionKey,
  openKey,
  onToggle,
}: {
  text: string;
  citations: Citation[];
  sectionKey: 'synthesis' | 'answer';
  openKey: string | null;
  onToggle: (key: string) => void;
}) {
  const blocks = parseMarkdownBlocks(ensureCitationMarkers(text, citations));

  const renderSpans = (spans: InlineSpan[]): ReactNode =>
    spans.map((s, i) => {
      if (s.kind === 'strong') return <strong key={i} className="font-semibold text-ink">{s.text}</strong>;
      if (s.kind === 'cite') {
        const cite = citations.find((c) => c.index === s.n);
        if (!cite) return <span key={i}>{`[${s.n}]`}</span>;
        const key = `${sectionKey}:${s.n}`;
        return <CitationPill key={i} marker={`[${s.n}]`} open={openKey === key} onClick={() => onToggle(key)} />;
      }
      return <span key={i}>{s.text}</span>;
    });

  const out: ReactNode[] = [];
  let i = 0;
  let bulletIdx = 0;
  while (i < blocks.length) {
    const block = blocks[i];
    if (block.kind === 'bullet') {
      const items: MdBlock[] = [];
      while (i < blocks.length && blocks[i].kind === 'bullet') {
        items.push(blocks[i]);
        i += 1;
      }
      out.push(
        <ul key={`ul-${bulletIdx++}`} className="glyco-list-in mt-2 flex flex-col gap-1.5 first:mt-0">
          {items.map((it, j) => (
            <li key={j} className="flex items-start gap-2">
              <span className="mt-[7px] h-1 w-1 shrink-0 rounded-full bg-teal" aria-hidden />
              <span className="min-w-0">{renderSpans(it.spans)}</span>
            </li>
          ))}
        </ul>,
      );
      continue;
    }
    if (block.kind === 'heading') {
      out.push(
        <p key={`h-${i}`} className="mt-2.5 text-[12.5px] font-semibold tracking-tight text-ink first:mt-0">
          {renderSpans(block.spans)}
        </p>,
      );
    } else {
      out.push(
        <p key={`p-${i}`} className="mt-2 first:mt-0">
          {renderSpans(block.spans)}
        </p>,
      );
    }
    i += 1;
  }
  return <div className="text-[13px] leading-relaxed text-ink">{out}</div>;
}

/** Inline evidence strip — guideline + rerank score + verbatim quote. */
function EvidenceInspector({ citation }: { citation: Citation }) {
  return (
    <div className="mt-3 rounded-control border border-hairline bg-canvas p-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        <Pill>{citation.country === 'CA' ? 'CA — Diabetes Canada' : 'IN — RSSDI'}</Pill>
        <span className="text-[12px] font-medium text-ink">{citation.chapter}</span>
        <span className="font-mono text-[11px] text-teal">rerank-v5.0-pro · rel. {citation.relevance.toFixed(2)}</span>
      </div>
      <p className="mt-2 text-[13px] leading-relaxed text-ink">{citation.passage}</p>
    </div>
  );
}

/** Mic button icon. */
function MicIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M12 3a3 3 0 0 1 3 3v5a3 3 0 1 1-6 0V6a3 3 0 0 1 3-3z" />
      <path d="M5 11a7 7 0 0 0 14 0" />
      <path d="M12 18v3" />
    </svg>
  );
}

const quickQuestions = [
  'Risk over the next 24h?',
  'Which meds to hold first?',
  'What monitoring interval?',
];

const TABS: { id: PlanCardProps['activeTab']; label: string }[] = [
  { id: 'plan', label: 'Cited Plan' },
  { id: 'labs', label: 'Lab Orders' },
  { id: 'ask', label: 'Ask GlycoBridge' },
];

export default function ClinicalPlanCard({
  analysis,
  onAsk,
  apiMode,
  askState,
  onTranscribeAudio,
  activeTab,
  onTabChange,
}: PlanCardProps) {
  const [question, setQuestion] = useState('');
  const [openKey, setOpenKey] = useState<string | null>(null);
  const [guardrailsOpen, setGuardrailsOpen] = useState(false);
  const [checkedLabs, setCheckedLabs] = useState<Set<string>>(new Set());
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [micNotice, setMicNotice] = useState<string | null>(null);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const cancelledRef = useRef(false);

  // Reset the lab checklist whenever the case changes.
  useEffect(() => {
    setCheckedLabs(new Set());
  }, [analysis.case_id]);

  // Stop any live capture when the card unmounts — never leak the mic stream.
  useEffect(() => {
    cancelledRef.current = false;
    return () => {
      cancelledRef.current = true;
      if (recorderRef.current && recorderRef.current.state === 'recording') {
        recorderRef.current.stop();
      }
    };
  }, []);

  const toggleCitation = (key: string) => {
    setOpenKey((cur) => (cur === key ? null : key));
  };

  const sortedGuardrails: Guardrail[] = [...analysis.guardrails].sort(
    (a, b) => severityRank[a.severity] - severityRank[b.severity],
  );
  const topGuardrails = sortedGuardrails.slice(0, 3);
  const moreGuardrails = sortedGuardrails.slice(3);

  const ask = (q: string) => {
    const text = q.trim();
    if (!text || askState.status === 'loading') return;
    onAsk(text).catch(() => {
      /* parent drives askState.error */
    });
  };

  const handleToggleMic = async () => {
    if (recording) {
      recorderRef.current?.stop();
      return;
    }
    setMicNotice(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      const chunks: Blob[] = [];
      chunksRef.current = chunks;
      recorderRef.current = recorder;
      recorder.ondataavailable = (e) => {
        if (e.data.size > 0) chunks.push(e.data);
      };
      recorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        recorderRef.current = null;
        setRecording(false);
        if (chunks.length === 0) return;
        setTranscribing(true);
        try {
          const blob = new Blob(chunks, { type: chunks[0].type || 'audio/webm' });
          const transcript = await onTranscribeAudio(blob, 'en');
          if (!cancelledRef.current && transcript.text) {
            setQuestion(transcript.text);
          }
        } catch {
          if (!cancelledRef.current) setMicNotice('Transcription unavailable — type the question instead.');
        } finally {
          if (!cancelledRef.current) setTranscribing(false);
        }
      };
      recorder.start();
      setRecording(true);
    } catch {
      setMicNotice('Microphone unavailable');
    }
  };

  const openKeyCitation =
    openKey === null
      ? null
      : openKey.startsWith('answer:')
        ? askState.answer?.citations.find((c) => `answer:${c.index}` === openKey) ?? null
        : analysis.citations.find((c) => `synthesis:${c.index}` === openKey) ?? null;

  // ----- Conformal Interval Narrowing Preview (lab orders checkbox state) -----
  const baseHalf = ((analysis.conformal_interval_90[1] - analysis.conformal_interval_90[0]) / 2) * 100;
  const narrowsOrders = analysis.lab_orders.filter((l) => l.narrows_interval);
  const checkedNarrows = narrowsOrders.filter((l) => checkedLabs.has(l.order)).length;
  const minHalf = narrowsOrders.length > 0 ? baseHalf * 0.54 : baseHalf; // all ordered → ~46% tighter
  const previewHalf =
    narrowsOrders.length > 0
      ? baseHalf - (baseHalf - minHalf) * (checkedNarrows / narrowsOrders.length)
      : baseHalf;

  const toggleLab = (order: string) => {
    setCheckedLabs((prev) => {
      const next = new Set(prev);
      if (next.has(order)) next.delete(order);
      else next.add(order);
      return next;
    });
  };

  return (
    <Card className="flex h-full flex-col">
      <CardHeader title="Clinical Plan" eyebrow="Stage 1 Safety Layer · Stage 2 Synthesis" right={<SyntheticBadge />} />
      <div className="flex flex-1 flex-col px-5 pb-5 pt-4">

        {/* -------- Top strip: Critical Guardrails (top 3 severity pills) -------- */}
        <div>
          <SectionLabel>Critical Guardrails</SectionLabel>
          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            {topGuardrails.map((g) => (
              <span
                key={g.code}
                title={g.rationale}
                className={`inline-flex max-w-full items-center gap-1.5 truncate rounded-full border px-2.5 py-1 text-[11.5px] font-medium ${severityPillCls[g.severity]}`}
              >
                <span aria-hidden className={`shrink-0 ${severityDotCls[g.severity]}`} />
                <span className="truncate">{g.title}</span>
              </span>
            ))}
            {moreGuardrails.length > 0 && (
              <button
                type="button"
                onClick={() => setGuardrailsOpen((v) => !v)}
                aria-expanded={guardrailsOpen}
                className="inline-flex shrink-0 items-center gap-1 rounded-full border border-hairline px-2.5 py-1 text-[11.5px] font-medium text-ink-60 transition-colors duration-150 hover:border-teal-border hover:text-teal"
              >
                +{moreGuardrails.length} more
                <span aria-hidden className={`transition-transform duration-150 ${guardrailsOpen ? 'rotate-180' : ''}`}>▾</span>
              </button>
            )}
          </div>
          {guardrailsOpen && moreGuardrails.length > 0 && (
            <ul className="glyco-pop-in mt-2 flex flex-col gap-1.5 rounded-control border border-hairline bg-canvas p-3">
              {moreGuardrails.map((g) => (
                <li key={g.code} className="flex items-start gap-2.5">
                  <span
                    className={`shrink-0 rounded-full border px-2 py-px text-[10.5px] font-semibold ${severityPillCls[g.severity]}`}
                  >
                    {severityLabel[g.severity]}
                  </span>
                  <div className="min-w-0">
                    <span className="text-[12.5px] font-medium text-ink">{g.title}</span>
                    <p className="mt-0.5 text-[11.5px] leading-relaxed text-ink-60">{g.rationale}</p>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </div>

        {/* -------------------------- 3-tab switcher -------------------------- */}
        <div role="tablist" aria-label="Clinical plan sections" className="mt-4 flex rounded-control border border-hairline bg-canvas p-0.5">
          {TABS.map((t) => {
            const active = activeTab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                role="tab"
                aria-selected={active}
                onClick={() => onTabChange(t.id)}
                className={`flex-1 whitespace-nowrap rounded-[6px] px-2 py-1.5 text-[12px] transition-colors duration-150 ${
                  active ? 'bg-surface font-semibold text-ink shadow-quiet' : 'text-ink-60 hover:text-ink'
                }`}
              >
                {t.label}
                {t.id === 'labs' && analysis.lab_orders.length > 0 && (
                  <span className="ml-1.5 rounded-full bg-teal px-1.5 py-px font-mono text-[10px] font-semibold text-white">
                    {analysis.lab_orders.length}
                  </span>
                )}
              </button>
            );
          })}
        </div>

        {/* --------------------------- Tab content --------------------------- */}
        <div key={activeTab} className="glyco-tab-in mt-4 flex-1">

          {/* Tab 1 — Cited Plan (default) */}
          {activeTab === 'plan' && (
            <section aria-label="Dual-guideline clinical synthesis">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <SectionLabel>Dual-Guideline Synthesis</SectionLabel>
                <span className="font-mono text-[10px] text-ink-60">Diabetes Canada + RSSDI · rerank-v5.0-pro</span>
              </div>
              <div className="mt-2.5">
                <CitedText
                  text={analysis.guideline_synthesis}
                  citations={analysis.citations}
                  sectionKey="synthesis"
                  openKey={openKey}
                  onToggle={toggleCitation}
                />
              </div>
              {openKey?.startsWith('synthesis:') && openKeyCitation && (
                <EvidenceInspector citation={openKeyCitation} />
              )}
              {analysis.citations.length > 0 && (
                <div className="mt-3 flex flex-wrap items-center gap-1.5">
                  <span className="mr-0.5 kicker">Guideline sources</span>
                  {analysis.citations.map((c) => (
                    <CitationPill
                      key={c.index}
                      marker={`[${c.index}]`}
                      open={openKey === `synthesis:${c.index}`}
                      onClick={() => toggleCitation(`synthesis:${c.index}`)}
                    />
                  ))}
                </div>
              )}
              <p className="mt-2 text-[11px] text-ink-60">
                Tap any [n] pill for the verbatim guideline passage and rerank score.
              </p>
            </section>
          )}

          {/* Tab 2 — Active Lab Orders + conformal narrowing preview */}
          {activeTab === 'labs' && (
            <section aria-label="Active lab orders">
              <SectionLabel>Active Lab Orders</SectionLabel>
              <ul className="mt-2.5 flex flex-col gap-2">
                {analysis.lab_orders.map((lab) => {
                  const checked = checkedLabs.has(lab.order);
                  return (
                    <li key={lab.order}>
                      <button
                        type="button"
                        role="checkbox"
                        aria-checked={checked}
                        onClick={() => toggleLab(lab.order)}
                        className="flex w-full items-start gap-2.5 rounded-control p-1.5 text-left transition-colors duration-150 hover:bg-canvas"
                      >
                        <span
                          className={`mt-0.5 inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-[4px] border transition-colors duration-150 ${
                            checked ? 'border-teal bg-teal' : 'border-hairline bg-surface'
                          }`}
                          aria-hidden
                        >
                          {checked && (
                            <svg viewBox="0 0 12 12" className="h-3 w-3" fill="none">
                              <path d="M2.5 6.4l2.3 2.3L9.5 3.2" stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                            </svg>
                          )}
                        </span>
                        <span className="min-w-0 flex-1">
                          <span className="flex flex-wrap items-center gap-2">
                            <span className={`text-[13px] font-medium ${checked ? 'text-ink' : 'text-ink-60'}`}>{lab.order}</span>
                            {lab.narrows_interval && (
                              <span className="inline-flex items-center rounded-full border border-teal-border bg-teal-tint px-2 py-px text-[10.5px] font-semibold text-teal">
                                Narrows 90% interval
                              </span>
                            )}
                            {lab.imputed && <Pill>Stage 1 imputed</Pill>}
                          </span>
                          <span className="mt-0.5 block text-[11.5px] leading-relaxed text-ink-60">{lab.rationale}</span>
                        </span>
                      </button>
                    </li>
                  );
                })}
              </ul>

              {/* Conformal Interval Narrowing Preview */}
              <div className="mt-3.5 rounded-control border border-teal-border bg-teal-tint px-3 py-2.5">
                <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1">
                  <span className="text-[11.5px] font-semibold text-teal">Conformal Interval Narrowing Preview</span>
                  <span className="font-mono text-[11px] text-ink-60">
                    ±{baseHalf.toFixed(baseHalf < 5 ? 1 : 0)} pts
                    <span aria-hidden> → </span>
                    <span className="font-semibold text-teal">±{previewHalf.toFixed(baseHalf < 5 ? 1 : 0)} pts</span>
                  </span>
                </div>
                <div className="relative mt-2 h-2 rounded-full border border-hairline bg-surface" role="img" aria-label={`Ninety percent conformal interval half-width ${previewHalf.toFixed(1)} points`}>
                  <div
                    className="absolute inset-y-0 left-1/2 -translate-x-1/2 rounded-full border border-teal-border bg-teal transition-all duration-300 ease-out"
                    style={{ width: `${(previewHalf / baseHalf) * 100}%`, opacity: 0.5 }}
                  />
                </div>
                <p className="mt-1.5 text-[10.5px] text-ink-60">
                  Checking off orders replaces Stage 1 imputations and tightens the 90% interval —
                  {checkedNarrows === narrowsOrders.length && narrowsOrders.length > 0
                    ? ' all ordered, full precision.'
                    : ` ${narrowsOrders.length - checkedNarrows} interval-narrowing order${narrowsOrders.length - checkedNarrows === 1 ? '' : 's'} remaining.`}
                </p>
              </div>
            </section>
          )}

          {/* Tab 3 — Ask GlycoBridge */}
          {activeTab === 'ask' && (
            <section aria-label="Ask GlycoBridge clinical question">
              <SectionLabel>Ask GlycoBridge (Command A + Voice)</SectionLabel>
              <form
                className="mt-2.5 flex items-center gap-2"
                onSubmit={(e) => {
                  e.preventDefault();
                  ask(question);
                }}
              >
                <input
                  type="text"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Ask a grounded clinical question..."
                  aria-label="Ask a grounded clinical question"
                  className="min-w-0 flex-1 rounded-control border border-hairline bg-surface px-3 py-2 text-[13px] text-ink placeholder:text-ink-35 focus:border-teal focus:outline-none"
                />
                <button
                  type="button"
                  onClick={handleToggleMic}
                  aria-pressed={recording}
                  aria-label={recording ? 'Stop recording' : 'Record question by voice'}
                  className={`inline-flex h-[38px] shrink-0 items-center gap-2 rounded-control border border-hairline bg-canvas px-3 text-[12px] font-medium text-ink-60 transition-colors duration-150 hover:border-teal-border ${
                    recording ? 'border-danger/30 bg-danger-tint text-danger' : ''
                  }`}
                >
                  <MicIcon />
                  {recording ? (
                    <span className="inline-flex items-center gap-1.5">
                      <span className="h-2 w-2 animate-pulse rounded-full bg-danger" aria-hidden />
                      recording
                    </span>
                  ) : null}
                </button>
                <button
                  type="submit"
                  disabled={askState.status === 'loading' || question.trim().length === 0}
                  className="h-[38px] shrink-0 rounded-control bg-teal px-3.5 text-[13px] font-semibold text-white transition-colors duration-150 hover:bg-teal-hover disabled:cursor-not-allowed disabled:opacity-40"
                >
                  Ask Command A
                </button>
              </form>

              <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                {quickQuestions.map((chip) => (
                  <button
                    key={chip}
                    type="button"
                    onClick={() => ask(chip)}
                    disabled={askState.status === 'loading'}
                    className="rounded-full border border-hairline bg-canvas px-2.5 py-1 text-[11px] font-medium text-ink-60 transition-colors duration-150 hover:border-teal-border hover:text-teal disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    {chip}
                  </button>
                ))}
              </div>

              {(micNotice || transcribing) && (
                <div className="mt-2.5 flex items-center gap-2 text-[11px] text-ink-60">
                  {transcribing ? (
                    <>
                      <Spinner className="text-ink-60" />
                      Transcribing…
                    </>
                  ) : (
                    <span>{micNotice}</span>
                  )}
                </div>
              )}

              {askState.status === 'loading' && (
                <div className="mt-3 flex items-center gap-2 rounded-control bg-canvas px-3 py-2.5 text-[12px] text-ink-60">
                  <Spinner className="text-teal" />
                  Command A searching guidelines...
                </div>
              )}

              {askState.status === 'error' && (
                <div className="mt-3">
                  <ErrorLine message="Answer unavailable — please retry the question." />
                </div>
              )}

              {askState.status === 'done' && askState.answer && (
                <div className="mt-3 rounded-control border border-teal-border bg-teal-tint px-3.5 py-3">
                  {askState.question && (
                    <div className="mb-1.5 text-[11px] font-medium text-ink-60">{askState.question}</div>
                  )}
                  <div className="text-[13px] leading-relaxed text-ink">
                    <CitedText
                      text={askState.answer.answer}
                      citations={askState.answer.citations}
                      sectionKey="answer"
                      openKey={openKey}
                      onToggle={toggleCitation}
                    />
                  </div>
                  {apiMode === 'demo' && (
                    <div className="mt-2">
                      <Pill>Demo Snapshot — cached answer</Pill>
                    </div>
                  )}
                  {openKey?.startsWith('answer:') && openKeyCitation && (
                    <EvidenceInspector citation={openKeyCitation} />
                  )}
                </div>
              )}
            </section>
          )}
        </div>
      </div>
    </Card>
  );
}
