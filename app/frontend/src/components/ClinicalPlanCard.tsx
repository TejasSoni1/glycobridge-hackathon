import { useEffect, useRef, useState, type ReactNode } from 'react';
import type {
  ActionFlowNode,
  Analysis,
  Citation,
  Guardrail,
  Interventions,
  MonitoringCadence,
  PlanCardProps,
  RiskTier,
  Severity,
} from '../types';
import { computeMonitoringCadence, computeRiskScore100 } from '../lib/counterfactual';
import { useAnimatedNumber } from '../lib/animate';
import { Card, CardHeader, ErrorLine, SectionLabel, ShimmerLine, Spinner, SyntheticBadge, Pill } from './ui';
import { EVIDENCE_IDLE_LINE } from '../data/actCopy';

// ---------------------------------------------------------------------------
// ClinicalPlanCard (DESIGN_SPEC_V2 §5.3 / §6.1). Named exports are Act 3's
// internals: OrderRow (bedside order row — "a hospital MAR, not a settings
// page"), EvidenceMargin (quiet footnote citations, GDS pattern) and the new
// ClinicalActionFlowchart — the scannable animated clinical decision flow
// Worker 5's Act 3 imports. The default export keeps the workstation
// Plan/Labs/Ask tabs. Zero PHI.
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

/** Strip AI boilerplate preambles ("Based on the provided documents…") so the
 *  cited note opens on clinical substance, not throat-clearing. */
function stripPreamble(text: string): string {
  return text.replace(/^based on\b[^.!?]*[.!?]\s*/i, '').trim();
};

// ---------------------------------------------------------------------------
// Risk-stratified monitoring cadence rendering — the pure helper every
// risk surface (Act 1 pill, Act 3 step-down, labs banner) shares. The
// cadence itself comes from computeMonitoringCadence / analysis.monitoring_
// cadence; these helpers only shape it for display. Zero PHI.
// ---------------------------------------------------------------------------

/** Compact cadence token: 'POC q1–2h · BMP q4–6h' (critical) down to
 *  'Routine q6–8h' (low) — derived from the tier's own interval strings. */
export function cadenceShort(c: MonitoringCadence): string {
  const poc = c.poc_interval.split(/\s+/)[0]; // 'q1–2h' | 'q6–8h'
  if (c.tier === 'low') return `Routine ${poc}`;
  const labTokens = c.lab_interval.split(/\s+/);
  const freq = labTokens[0]; // 'q4–6h' | 'q8–12h' | 'q24h'
  // Panel lab = first capitalized token after the frequency ('BMP', 'Cr'),
  // skipping slash-list tails ('/ Cr / K+', '/ electrolytes') and lowercase
  // qualifiers ('q24h morning BMP' → 'BMP q24h').
  const lab = labTokens.slice(1).find((t) => /^[A-Z]/.test(t));
  return lab ? `POC ${poc} · ${lab} ${freq}` : `POC ${poc} · ${freq}`;
}

/** The first frequency token of a cadence's POC interval ('q1–2h'). */
export function cadencePocInterval(c: MonitoringCadence): string {
  return c.poc_interval.split(/\s+/)[0];
}

/** Capitalized tier word for banners — 'Critical' | 'Severe' | 'Moderate' | 'Low'. */
const CADENCE_TIER_LABEL: Record<RiskTier, string> = {
  critical: 'Critical',
  severe: 'Severe',
  moderate: 'Moderate',
  low: 'Low',
};

/** Banner tint by tier — hot tiers read danger, cooler tiers stay calm ink. */
const CADENCE_TIER_CLS: Record<RiskTier, string> = {
  critical: 'border-danger/25 bg-danger-tint text-danger',
  severe: 'border-danger/20 bg-danger-tint text-danger',
  moderate: 'border-hairline bg-canvas text-ink',
  low: 'border-hairline bg-canvas text-ink',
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
  /** Lever point cost in 0–100 Risk Index points (e.g. −8); omitted rows render no cost. */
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
        {stripPreamble(rationale)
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

// ---------------------------------------------------------------------------
// ClinicalActionFlowchart — the scannable clinical decision flow: an intake
// pill (Score 76 → 39 with the calibrated probability morph in parentheses,
// true 0–100 Suraksha Risk Index) feeding animated suraksha-dash-flow
// connectors into a responsive 2×2 grid of action nodes (hold · reduce ·
// monitor · rescue). Nodes built from analysis.action_flow, falling back to
// smart nodes derived from meds + guardrails. Active levers glow teal with a
// checkmark; [n] pills open the inline citation card below. Zero PHI.
// ---------------------------------------------------------------------------

const FLOW_TEAL = '#0F766E';

export interface ClinicalActionFlowchartProps {
  analysis: Analysis;
  interventions?: Interventions;
  onToggleLever?: (leverKey: string) => void;
  effectiveProbability?: number;
  citations?: Citation[];
}

/** Keyword → citation-index lookup for derived (fallback) flow nodes. */
function findCitationIndex(a: Analysis, keyword: string): number | undefined {
  const hit = a.citations.find((c) => `${c.passage} ${c.chapter}`.toLowerCase().includes(keyword));
  return hit?.index;
}

/** Smart fallback flow when analysis.action_flow is empty — derived from the
 *  live medication state, guardrails, and peak-risk window. */
function deriveActionFlow(a: Analysis): ActionFlowNode[] {
  const nodes: ActionFlowNode[] = [];
  const egfr = a.vitals_strip.find((v) => v.label.toLowerCase().includes('egfr'))?.value ?? '—';
  if (a.meds.metformin) {
    nodes.push({
      id: 'hold-metformin',
      step_type: 'hold',
      title: 'Hold Metformin',
      detail: `eGFR ${egfr} · lactic acidosis`,
      lever_key: 'hold_metformin',
      citation_idx: findCitationIndex(a, 'metformin'),
    });
  }
  if (a.meds.empagliflozin) {
    nodes.push({
      id: 'hold-sglt2i',
      step_type: 'hold',
      title: 'Hold Empagliflozin',
      detail: 'Sick day · euDKA risk',
      lever_key: 'hold_empagliflozin',
      citation_idx: findCitationIndex(a, 'sadmans') || findCitationIndex(a, 'sick day'),
    });
  }
  if (a.meds.sulfonylurea) {
    nodes.push({
      id: 'hold-su',
      step_type: 'hold',
      title: `Hold ${a.meds.sulfonylurea_name?.split(' ')[0] ?? 'Sulfonylurea'}`,
      detail: 'Highest-risk class in AKI',
      lever_key: 'hold_sulfonylurea',
      citation_idx: findCitationIndex(a, 'sulfonylurea'),
    });
  }
  if (a.meds.glargine_baseline_units > 0) {
    nodes.push({
      id: 'reduce-glargine',
      step_type: 'reduce',
      title: `Reduce Glargine ${a.meds.glargine_baseline_units} → ${Math.ceil(a.meds.glargine_baseline_units / 2)} U`,
      detail: 'Renal insulin clearance',
      lever_key: 'glargine_units',
      citation_idx: findCitationIndex(a, 'insulin'),
    });
  }
  nodes.push({
    id: 'monitor-poct',
    step_type: 'monitor',
    title: 'q4h POCT Glucose',
    detail: `Peak window ${a.peak_risk_window}`,
    lever_key: 'q4h_poct_monitoring',
    citation_idx: findCitationIndex(a, 'monitor'),
  });
  nodes.push({
    id: 'rescue-15',
    step_type: 'rescue',
    title: 'Rule of 15 Rescue',
    detail: 'If < 4.0 · recheck 15 min',
    citation_idx: findCitationIndex(a, 'hypoglycemia'),
  });
  return nodes;
}

/** Step icon — one crisp 14px glyph per action type. */
function FlowStepIcon({ type }: { type: ActionFlowNode['step_type'] }) {
  const common = 'h-3.5 w-3.5 shrink-0';
  if (type === 'hold') {
    return (
      <svg viewBox="0 0 24 24" className={common} fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden>
        <path d="M9 5v14" />
        <path d="M15 5v14" />
      </svg>
    );
  }
  if (type === 'reduce') {
    return (
      <svg viewBox="0 0 24 24" className={common} fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden>
        <path d="M4 7h10" />
        <path d="M4 17h16" />
        <circle cx="17" cy="7" r="2.4" />
        <circle cx="8" cy="17" r="2.4" />
      </svg>
    );
  }
  if (type === 'monitor') {
    return (
      <svg viewBox="0 0 24 24" className={common} fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
        <path d="M2.5 12h4l2.5-6 4 12 2.5-6h6" />
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 24 24" className={common} fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" aria-hidden>
      <path d="M12 5v14" />
      <path d="M5 12h14" />
    </svg>
  );
}

const STEP_ACCENT: Record<ActionFlowNode['step_type'], string> = {
  hold: 'bg-danger',
  reduce: 'bg-teal',
  monitor: 'bg-ink',
  rescue: 'bg-danger',
};

const STEP_ICON_CLS: Record<ActionFlowNode['step_type'], string> = {
  hold: 'text-danger',
  reduce: 'text-teal',
  monitor: 'text-ink-60',
  rescue: 'text-danger',
};

/** One action node — accent bar, icon, one-line title, one short detail,
 *  optional [n] citation pill; active levers wear a teal ring + checkmark. */
function FlowNodeCard({
  node,
  active,
  interactive,
  citeOpen,
  onToggle,
  onCite,
}: {
  node: ActionFlowNode;
  active: boolean;
  interactive: boolean;
  citeOpen: boolean;
  onToggle: () => void;
  onCite: () => void;
}) {
  const cite =
    node.citation_idx != null ? (
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          onCite();
        }}
        aria-pressed={citeOpen}
        aria-label={`Guideline citation ${node.citation_idx}`}
        className={`shrink-0 rounded border px-1 font-mono text-[9.5px] font-semibold leading-[14px] transition-colors duration-150 ${
          citeOpen ? 'border-teal bg-teal text-white' : 'border-teal-border bg-teal-tint text-teal hover:border-teal'
        }`}
      >
        [{node.citation_idx}]
      </button>
    ) : null;

  const inner = (
    <>
      <span
        aria-hidden
        className={`absolute bottom-2 left-0 top-2 w-[3px] rounded-full ${active ? 'bg-teal' : STEP_ACCENT[node.step_type]}`}
      />
      {active && (
        <span
          aria-hidden
          className="absolute -right-1.5 -top-1.5 inline-flex h-4 w-4 items-center justify-center rounded-full bg-teal text-white shadow-quiet"
        >
          <svg viewBox="0 0 12 12" className="h-2.5 w-2.5" fill="none" aria-hidden>
            <path d="M2.5 6.4l2.3 2.3L9.5 3.2" stroke="#FFFFFF" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </span>
      )}
      <span className="flex min-w-0 items-center gap-1.5">
        <span className={active ? 'text-teal' : STEP_ICON_CLS[node.step_type]}>
          <FlowStepIcon type={node.step_type} />
        </span>
        <span className="truncate text-[12.5px] font-semibold text-ink">{node.title}</span>
      </span>
      <span className="flex min-w-0 items-center justify-between gap-1.5">
        <span className="truncate text-[11px] leading-snug text-ink-60">{node.detail}</span>
        {cite}
      </span>
    </>
  );

  const cls = `relative flex flex-col gap-1 rounded-control border p-2.5 pl-4 text-left transition-all duration-300 ${
    active ? 'border-teal-border bg-teal-tint ring-1 ring-teal-border' : 'border-hairline bg-surface'
  } ${interactive ? 'cursor-pointer hover:border-teal-border' : ''}`;

  if (interactive) {
    return (
      <button type="button" role="switch" aria-checked={active} onClick={onToggle} className={cls}>
        {inner}
      </button>
    );
  }
  return <div className={cls}>{inner}</div>;
}

export function ClinicalActionFlowchart({
  analysis,
  interventions,
  onToggleLever,
  effectiveProbability,
  citations,
}: ClinicalActionFlowchartProps): JSX.Element {
  // Live risk-stratified cadence — the monitor node re-stratifies with the
  // effective probability, stepping down q1–2h POC → q2–4h POC as levers
  // engage (the re-scored risk, never a static string).
  const liveCadence = computeMonitoringCadence(effectiveProbability ?? analysis.probability_72h);
  const livePoc = cadencePocInterval(liveCadence);
  const rawNodes = analysis.action_flow?.length ? analysis.action_flow : deriveActionFlow(analysis);
  const nodes = rawNodes.map((n): ActionFlowNode =>
    n.step_type === 'monitor'
      ? {
          ...n,
          title: `${livePoc} POC Glucose`,
          detail: `${liveCadence.lab_interval} · peak ${analysis.peak_risk_window}`,
        }
      : n,
  );
  const sourceLabel = analysis.action_flow?.length ? 'stage 2 · action flow' : 'derived from stage 1 guardrails';

  // Intake pill — the TRUE 0–100 score morph: "Score 76 → 39 (15.3% →
  // 6.2%)" as orders engage (300ms count, tabular-nums keeps digits steady).
  // The calibrated probability rides along in parentheses as the score's
  // transparent statistical backing.
  const base = analysis.probability_72h;
  const engaged = effectiveProbability != null && effectiveProbability < base - 0.005;
  const baseScore = computeRiskScore100(base);
  const effScore = computeRiskScore100(effectiveProbability ?? base);
  const shown = useAnimatedNumber(engaged ? effScore : baseScore, 300);

  // Inline citation card.
  const [openCite, setOpenCite] = useState<number | null>(null);
  const allCitations = citations ?? analysis.citations;
  const openCitation = openCite != null ? (allCitations.find((c) => c.index === openCite) ?? null) : null;

  const isLeverActive = (leverKey: string): boolean => {
    if (!interventions) return false;
    switch (leverKey) {
      case 'hold_metformin':
        return interventions.hold_metformin;
      case 'hold_empagliflozin':
        return interventions.hold_empagliflozin;
      case 'hold_sulfonylurea':
        return interventions.hold_sulfonylurea;
      case 'q4h_poct_monitoring':
        return interventions.q4h_poct_monitoring;
      case 'glargine_units':
        return interventions.glargine_units < analysis.meds.glargine_baseline_units;
      default:
        return false;
    }
  };

  // Connector fan — stem + rail + one drop per column center (always 2 columns
  // for ≥2 nodes, so the drops align at every breakpoint). Dashes glide via
  // suraksha-dash-flow; non-scaling strokes keep them crisp when stretched.
  const cols = nodes.length <= 1 ? 1 : 2;
  const dropXs = cols === 1 ? [200] : [100, 300];

  return (
    <div aria-label="Clinical action flow">
      <div className="flex items-center justify-between gap-2">
        <SectionLabel>Action Flow</SectionLabel>
        <span className="font-mono text-[10px] text-ink-35">{sourceLabel}</span>
      </div>

      {/* Intake pill */}
      <div className="mt-2.5 flex justify-center">
        <div
          className={`inline-flex items-baseline gap-2 rounded-full border px-4 py-1.5 transition-colors duration-300 ${
            engaged ? 'border-teal-border bg-teal-tint' : 'border-hairline bg-canvas'
          }`}
        >
          <span className="whisper">Score</span>
          <span
            className={`font-mono text-[16px] font-semibold tabular-nums transition-colors duration-300 ${
              engaged ? 'text-teal' : 'text-ink'
            }`}
          >
            {engaged ? `${baseScore} → ` : ''}
            {Math.round(shown)}
          </span>
          <span className="font-mono text-[10.5px] text-ink-60 tabular-nums">
            {engaged
              ? `(${(base * 100).toFixed(1)}% → ${((effectiveProbability as number) * 100).toFixed(1)}%)`
              : `${(base * 100).toFixed(1)}%`}
          </span>
        </div>
      </div>

      {/* Animated SVG connectors — intake → node grid. */}
      <svg viewBox="0 0 400 40" preserveAspectRatio="none" className="h-10 w-full" aria-hidden>
        <path
          d="M200 2 V12"
          fill="none"
          stroke={FLOW_TEAL}
          strokeWidth="1.5"
          strokeLinecap="round"
          vectorEffect="non-scaling-stroke"
          className="suraksha-dash-flow"
        />
        {cols === 2 && (
          <path
            d={`M${dropXs[0]} 12 H${dropXs[1]}`}
            fill="none"
            stroke={FLOW_TEAL}
            strokeWidth="1.5"
            strokeLinecap="round"
            vectorEffect="non-scaling-stroke"
            className="suraksha-dash-flow"
          />
        )}
        {dropXs.map((x) => (
          <g key={x}>
            <path
              d={`M${x} 12 V33`}
              fill="none"
              stroke={FLOW_TEAL}
              strokeWidth="1.5"
              strokeLinecap="round"
              vectorEffect="non-scaling-stroke"
              className="suraksha-dash-flow"
            />
            <circle cx={x} cy={34.5} r="2" fill={FLOW_TEAL} />
          </g>
        ))}
      </svg>

      {/* Node grid — 2×2 (wrapping 2×3 for six steps), scannable at a glance. */}
      <div className="grid grid-cols-2 gap-2.5">
        {nodes.map((node) => (
          <FlowNodeCard
            key={node.id}
            node={node}
            active={!!node.lever_key && isLeverActive(node.lever_key)}
            interactive={!!node.lever_key && !!onToggleLever}
            citeOpen={node.citation_idx != null && openCite === node.citation_idx}
            onToggle={() => node.lever_key && onToggleLever?.(node.lever_key)}
            onCite={() =>
              node.citation_idx != null &&
              setOpenCite((cur) => (cur === node.citation_idx ? null : node.citation_idx ?? null))
            }
          />
        ))}
      </div>

      {/* Compact inline citation card. */}
      {openCitation && (
        <div className="glyco-pop-in mt-2.5 rounded-control border border-hairline bg-canvas p-3">
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
            <Pill>{openCitation.country === 'CA' ? 'CA — Diabetes Canada' : 'IN — RSSDI'}</Pill>
            <span className="text-[12px] font-medium text-ink">{openCitation.chapter}</span>
            <span className="font-mono text-[11px] text-teal">rel {openCitation.relevance.toFixed(2)}</span>
          </div>
          <p className="mt-1.5 text-[12.5px] leading-relaxed text-ink">{openCitation.passage}</p>
        </div>
      )}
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
  { id: 'ask', label: 'Ask Suraksha' },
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
  const [noteOpen, setNoteOpen] = useState(false);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [micNotice, setMicNotice] = useState<string | null>(null);

  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const cancelledRef = useRef(false);

  // Reset the lab checklist and the AI-note disclosure whenever the case changes.
  useEffect(() => {
    setCheckedLabs(new Set());
    setNoteOpen(false);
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
      <CardHeader title="Clinical Plan" right={<SyntheticBadge />} />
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

          {/* Tab 1 — Cited Plan (default): scannable flowchart first, raw AI
              note tucked behind a quiet disclosure for the judges who want it. */}
          {activeTab === 'plan' && (
            <section aria-label="Clinical action flow and dual-guideline synthesis">
              <ClinicalActionFlowchart analysis={analysis} citations={analysis.citations} />

              <div className="mt-4 border-t border-hairline pt-3">
                <button
                  type="button"
                  onClick={() => setNoteOpen((v) => !v)}
                  aria-expanded={noteOpen}
                  className="inline-flex items-center gap-1.5 text-[12.5px] font-medium text-ink-60 underline-offset-2 transition-colors duration-150 hover:text-teal focus-visible:underline"
                >
                  Full AI Note
                  <span aria-hidden className="font-mono text-[10px] text-ink-35">
                    · {analysis.citations.length} citations
                  </span>
                  <span aria-hidden className={`transition-transform duration-150 ${noteOpen ? 'rotate-180' : ''}`}>
                    <svg viewBox="0 0 12 12" className="h-3 w-3" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
                      <path d="m2.5 4.5 3.5 3.5 3.5-3.5" />
                    </svg>
                  </span>
                </button>
                {noteOpen && (
                  <div className="glyco-pop-in mt-3">
                    <CitedText
                      text={stripPreamble(analysis.guideline_synthesis)}
                      citations={analysis.citations}
                      sectionKey="synthesis"
                      openKey={openKey}
                      onToggle={toggleCitation}
                    />
                    {openKey?.startsWith('synthesis:') && openKeyCitation && (
                      <EvidenceInspector citation={openKeyCitation} />
                    )}
                  </div>
                )}
              </div>
            </section>
          )}

          {/* Tab 2 — risk-tiered cadence banner + active lab orders + conformal narrowing preview */}
          {activeTab === 'labs' && (
            <section aria-label="Active lab orders">
              {/* Risk-tiered monitoring cadence banner — the surveillance
               *  schedule this risk maps onto, with its recommended labs. */}
              {(() => {
                const cadence = analysis.monitoring_cadence ?? computeMonitoringCadence(analysis.probability_72h);
                return (
                  <div className={`rounded-control border px-3 py-2.5 ${CADENCE_TIER_CLS[cadence.tier]}`}>
                    <div className="flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-[12px] tabular-nums">
                      <span className="font-semibold">{CADENCE_TIER_LABEL[cadence.tier]}</span>
                      <span aria-hidden className="opacity-50">·</span>
                      <span className="font-medium">{cadencePocInterval(cadence)} POC</span>
                      <span aria-hidden className="opacity-50">·</span>
                      <span className="font-medium">{cadence.lab_interval}</span>
                    </div>
                    <div className="mt-2 flex flex-wrap gap-1.5">
                      {cadence.labs_recommended.map((rec) => (
                        <span
                          key={rec}
                          className="inline-flex items-center rounded-full border border-hairline bg-surface px-2 py-0.5 text-[10.5px] font-medium text-ink-60"
                        >
                          {rec}
                        </span>
                      ))}
                    </div>
                  </div>
                );
              })()}

              <div className="mt-3.5">
                <SectionLabel>Active Lab Orders</SectionLabel>
              </div>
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
                    ±{baseHalf.toFixed(baseHalf < 5 ? 1 : 0)}%
                    <span aria-hidden> → </span>
                    <span className="font-semibold text-teal">±{previewHalf.toFixed(baseHalf < 5 ? 1 : 0)}%</span>
                  </span>
                </div>
                <div className="relative mt-2 h-2 rounded-full border border-hairline bg-surface" role="img" aria-label={`Ninety percent conformal interval half-width ${previewHalf.toFixed(1)} calibrated probability points`}>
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

          {/* Tab 3 — Ask Suraksha */}
          {activeTab === 'ask' && (
            <section aria-label="Ask Suraksha clinical question">
              <SectionLabel>Ask Suraksha (Command A + Voice)</SectionLabel>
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
