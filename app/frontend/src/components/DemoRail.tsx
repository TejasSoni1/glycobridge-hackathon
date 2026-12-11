import { useEffect, useRef, useState } from 'react';
import type { CaseSummary } from '../types';
import { findCase, normalizeCaseId } from '../lib/api';

// ---------------------------------------------------------------------------
// DemoRail — §4.3 the quiet bottom step navigator. Six pointer-sized acts,
// one stretched teal marker for the act you are on, hairline chrome only.
// Case switcher + Guided/Workstation toggle + per-act model whisper live on
// the second row. Keyboard hint appears only on hover/focus (GDS on-demand
// chrome). No cards, no shadows beyond the single quiet one under the rail.
// ---------------------------------------------------------------------------

export interface DemoRailProps {
  act: number; // 0..5
  actCount: number; // 6
  onActChange: (act: number) => void;
  mode: 'guided' | 'workstation';
  onModeChange: (m: 'guided' | 'workstation') => void;
  cases: CaseSummary[];
  activeCaseId: string;
  onSelectCase: (id: string) => void;
  whisper: string; // shell-computed per-act whisper (e.g. "RERANK-V5.0-PRO · LIVE")
}

const ACT_NAMES = ['Live Intake', 'Risk Reveal', 'Clinical Lenses', 'Bedside Orders', 'Patient Bridge', 'Glass Box'];

const MONO = "[font-family:'IBM_Plex_Mono',ui-monospace,monospace] tabular-nums";
const FOCUS_RING =
  'focus-visible:outline-none focus-visible:ring-[1.5px] focus-visible:ring-[#0F766E] focus-visible:ring-offset-2 focus-visible:ring-offset-[#FAF9F6]';

function StepIcon({ direction }: { direction: 'prev' | 'next' }) {
  return (
    <svg
      viewBox="0 0 24 24"
      className="h-3.5 w-3.5"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden
    >
      <path d={direction === 'prev' ? 'M15 6l-6 6 6 6' : 'M9 6l6 6-6 6'} />
    </svg>
  );
}

export default function DemoRail({
  act,
  actCount,
  onActChange,
  mode,
  onModeChange,
  cases,
  activeCaseId,
  onSelectCase,
  whisper,
}: DemoRailProps) {
  const [caseMenuOpen, setCaseMenuOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  // Close the case menu on outside click / Escape — chrome withdraws on intent.
  useEffect(() => {
    if (!caseMenuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) setCaseMenuOpen(false);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setCaseMenuOpen(false);
    };
    window.addEventListener('mousedown', onDown);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('mousedown', onDown);
      window.removeEventListener('keydown', onKey);
    };
  }, [caseMenuOpen]);

  const activeCase = findCase(cases, activeCaseId);
  const acts = Array.from({ length: actCount }, (_, i) => i);

  return (
    <nav
      aria-label="Demo navigation"
      ref={rootRef}
      className="group fixed bottom-6 left-1/2 z-40 -translate-x-1/2"
    >
      <div className="relative w-[min(92vw,760px)] rounded-[12px] border border-[#E5E2DC] bg-white px-4 py-2.5 [box-shadow:0_1px_2px_rgba(20,20,19,0.04)]">
        {/* Keyboard hint — invisible until hover/focus (on-demand chrome) */}
        <div
          aria-hidden
          className={`pointer-events-none absolute -top-7 left-1/2 -translate-x-1/2 whitespace-nowrap rounded-[8px] border border-[#E5E2DC] bg-white px-2 py-0.5 ${MONO} text-[9.5px] uppercase tracking-[0.08em] text-[#57534E] opacity-0 transition-opacity duration-150 ease-out motion-reduce:transition-none group-hover:opacity-100 group-focus-within:opacity-100`}
        >
          ← → · 1–6
        </div>

        {/* Row 1 — the act track */}
        <div className="flex items-center justify-center gap-3">
          <button
            type="button"
            onClick={() => act > 0 && onActChange(act - 1)}
            disabled={act <= 0}
            aria-label="Previous act"
            title="Previous act"
            className={`flex h-7 w-7 items-center justify-center rounded-[8px] text-[#57534E] transition-colors duration-150 ease-out motion-reduce:transition-none hover:bg-[#FAF9F6] hover:text-[#141413] disabled:text-[#A8A29E] disabled:hover:bg-transparent ${FOCUS_RING}`}
          >
            <StepIcon direction="prev" />
          </button>

          <ol className="flex items-center" aria-label={`Act ${act + 1} of ${actCount}`}>
            {acts.map((i) => {
              const isActive = i === act;
              const isPast = i < act;
              return (
                <li key={i} className="first:ml-0">
                  <button
                    type="button"
                    onClick={() => onActChange(i)}
                    aria-label={`Act ${i + 1} · ${ACT_NAMES[i] ?? `Act ${i + 1}`}`}
                    aria-current={isActive ? 'step' : undefined}
                    title={`Act ${i + 1} · ${ACT_NAMES[i] ?? ''}`}
                    className={`flex h-7 w-7 items-center justify-center rounded-[8px] ${FOCUS_RING}`}
                  >
                    <span
                      aria-hidden
                      className={`block rounded-full transition-all duration-150 ease-out motion-reduce:transition-none ${
                        isActive
                          ? 'h-1.5 w-[22px] bg-[#0F766E]'
                          : isPast
                            ? 'h-1.5 w-1.5 bg-[#141413]'
                            : 'h-1.5 w-1.5 border border-[#E5E2DC] bg-white'
                      }`}
                    />
                  </button>
                </li>
              );
            })}
          </ol>

          <button
            type="button"
            onClick={() => act < actCount - 1 && onActChange(act + 1)}
            disabled={act >= actCount - 1}
            aria-label="Next act"
            title="Next act"
            className={`flex h-7 w-7 items-center justify-center rounded-[8px] text-[#57534E] transition-colors duration-150 ease-out motion-reduce:transition-none hover:bg-[#FAF9F6] hover:text-[#141413] disabled:text-[#A8A29E] disabled:hover:bg-transparent ${FOCUS_RING}`}
          >
            <StepIcon direction="next" />
          </button>

          <div className="hidden items-baseline gap-2 border-l border-[#E5E2DC] pl-3 sm:flex">
            <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#57534E]">
              {ACT_NAMES[act] ?? `Act ${act + 1}`}
            </span>
            <span className={`${MONO} text-[11px] text-[#57534E]`} aria-label={`Act ${act + 1} of ${actCount}`}>
              {act + 1} / {actCount}
            </span>
          </div>
        </div>

        {/* Row 2 — case · mode · whisper */}
        <div className="mt-2 flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 border-t border-[#E5E2DC] pt-2">
          {/* Case switcher — compact dropdown, CaseDropdown semantics */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setCaseMenuOpen((v) => !v)}
              aria-haspopup="menu"
              aria-expanded={caseMenuOpen}
              className={`inline-flex items-center gap-1.5 rounded-[8px] px-2 py-1 text-[12px] font-medium text-[#141413] transition-colors duration-150 ease-out motion-reduce:transition-none hover:bg-[#FAF9F6] ${FOCUS_RING}`}
            >
              {activeCase ? `${activeCase.name} · ${activeCase.age_sex}` : 'Case'}
              <svg viewBox="0 0 12 12" className="h-2.5 w-2.5 text-[#57534E]" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                <path d="M2.5 4.5 6 8l3.5-3.5" />
              </svg>
            </button>
            {caseMenuOpen && (
              <div
                role="menu"
                aria-label="Switch case"
                className="glyco-pop-in absolute bottom-10 left-0 z-50 w-64 rounded-[8px] border border-[#E5E2DC] bg-white p-1 [box-shadow:0_8px_24px_rgba(20,20,19,0.10)]"
              >
                {cases.map((c) => {
                  const active = normalizeCaseId(c.case_id) === normalizeCaseId(activeCaseId);
                  return (
                    <button
                      key={c.case_id}
                      type="button"
                      role="menuitemradio"
                      aria-checked={active}
                      onClick={() => {
                        onSelectCase(c.case_id);
                        setCaseMenuOpen(false);
                      }}
                      className={`flex w-full flex-col items-start rounded-[6px] px-2.5 py-1.5 text-left transition-colors duration-150 ease-out motion-reduce:transition-none ${
                        active ? 'bg-[#EEF5F4] text-[#0F766E]' : 'text-[#141413] hover:bg-[#FAF9F6]'
                      }`}
                    >
                      <span className="text-[12.5px] font-semibold">
                        {c.name} · {c.age_sex}
                      </span>
                      <span className="text-[11px] text-[#57534E]">{c.label}</span>
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {/* Guided | Workstation */}
          <div
            role="group"
            aria-label="Demo mode"
            className="inline-flex items-center rounded-[8px] border border-[#E5E2DC] p-0.5"
          >
            {(['guided', 'workstation'] as const).map((m) => {
              const active = mode === m;
              return (
                <button
                  key={m}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onModeChange(m)}
                  className={`rounded-[6px] px-2.5 py-1 text-[10.5px] font-semibold uppercase tracking-[0.08em] transition-colors duration-150 ease-out motion-reduce:transition-none ${
                    active ? 'bg-[#EEF5F4] text-[#0F766E]' : 'text-[#57534E] hover:text-[#141413]'
                  } ${FOCUS_RING}`}
                >
                  {m}
                </button>
              );
            })}
          </div>

          {/* Per-act model whisper */}
          <span className={`${MONO} text-[10px] uppercase tracking-[0.08em] text-[#57534E]`}>{whisper}</span>
        </div>
      </div>
    </nav>
  );
}
