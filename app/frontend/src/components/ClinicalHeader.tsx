import { useEffect, useRef, useState } from 'react';
import type { ClinicalHeaderProps, Severity, UnitConversion, VitalsItem } from '../types';
import { getApiBaseUrl, setApiBaseUrl, findCase, normalizeCaseId } from '../lib/api';
import { SyntheticBadge, TealPill } from './ui';
import { API_WHISPER, MODE_LABELS } from '../data/actCopy';
import VoiceCommandBar from './VoiceCommandBar';

// ---------------------------------------------------------------------------
// ClinicalHeader (DESIGN_SPEC_V2 §4.4).
// Guided mode: one serene 56px row — mark + GlycoBridge wordmark (the one
// branded serif moment) · center: nothing · right: "Synthetic case · Zero
// PHI" ink text, API mono whisper, ⌘K command pill, and the small
// GUIDED | WORKSTATION mode text-button. The vitals strip lives in Act 1 —
// the header is no longer a billboard.
// Workstation mode: today's full header restyled on the new tokens, with the
// vitals strip kept (workstation = density by consent).
// ---------------------------------------------------------------------------

const flagTextCls: Record<Severity, string> = {
  critical: 'text-danger font-semibold',
  caution: 'text-ink-60 font-medium',
  stable: 'text-ink-60',
  info: 'text-ink-60',
};

const CASE_VIEWS: { mode: ClinicalHeaderProps['view']; label: string }[] = [
  { mode: 'workstation', label: 'Workstation' },
  { mode: 'discharge', label: 'Patient Card' },
];

const INTAKE_ITEMS: { kind: 'note' | 'slip' | 'voice'; label: string }[] = [
  { kind: 'slip', label: 'Scan Lab Slip · Parse v5.0' },
  { kind: 'note', label: 'Edit Admission Note' },
  { kind: 'voice', label: 'Bedside Audio · Transcribe' },
];

/** Outside-click + Escape dismissal for header dropdown menus. */
function useDismissableMenu(open: boolean, onClose: () => void) {
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) onClose();
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('mousedown', onDown);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('mousedown', onDown);
    };
  }, [open, onClose]);
  return ref;
}

function ChevronIcon() {
  return (
    <svg viewBox="0 0 12 12" className="h-3 w-3" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="m2.5 4.5 3.5 3.5 3.5-3.5" />
    </svg>
  );
}

function LogoMark() {
  return (
    <svg viewBox="0 0 32 32" className="h-8 w-8 shrink-0" role="img" aria-label="GlycoBridge">
      <rect width="32" height="32" rx="8" fill="#0F766E" />
      <path
        d="M4 18 L9 18 L11.5 11 L15 24 L17.5 15 L19.5 18 L28 18"
        fill="none"
        stroke="#FFFFFF"
        strokeWidth="2.4"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <circle cx="28" cy="18" r="1.9" fill="#B9DBD6" />
    </svg>
  );
}

/** Compact case dropdown select. */
function CaseDropdown({ cases, activeCaseId, onSelectCase }: Pick<ClinicalHeaderProps, 'cases' | 'activeCaseId' | 'onSelectCase'>) {
  const [open, setOpen] = useState(false);
  const ref = useDismissableMenu(open, () => setOpen(false));
  // Live backends serve 'mrs-gupta'-style ids while local state may hold
  // 'gupta' — normalize both sides so the label always resolves.
  const active = findCase(cases, activeCaseId);
  const isActiveId = (id: string): boolean => normalizeCaseId(id) === normalizeCaseId(activeCaseId);

  return (
    <div className="relative" ref={ref}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="listbox"
        aria-expanded={open}
        title="Switch clinical case"
        className={`inline-flex max-w-[280px] items-center gap-1.5 whitespace-nowrap rounded-control border px-2.5 py-1.5 text-[12.5px] transition-colors duration-150 ${
          open ? 'border-teal-border bg-teal-tint text-ink' : 'border-hairline bg-surface text-ink hover:border-teal-border'
        }`}
      >
        <span className="truncate">
          {active ? `${active.name} · ${active.age_sex} · ${active.label}` : 'Select case'}
        </span>
        <span className={`shrink-0 text-ink-60 transition-transform duration-150 ${open ? 'rotate-180' : ''}`}>
          <ChevronIcon />
        </span>
      </button>
      {open && (
        <div role="listbox" aria-label="Clinical case" className="glyco-pop-in absolute left-0 top-9 z-40 w-[290px] rounded-card border border-hairline bg-surface p-1.5 shadow-overlay">
          {cases.map((c) => {
            const isActive = isActiveId(c.case_id);
            return (
              <button
                key={c.case_id}
                type="button"
                role="option"
                aria-selected={isActive}
                onClick={() => {
                  onSelectCase(c.case_id);
                  setOpen(false);
                }}
                className={`flex w-full items-center justify-between gap-2 rounded-control px-2.5 py-2 text-left transition-colors duration-150 ${
                  isActive ? 'bg-teal-tint' : 'hover:bg-canvas'
                }`}
              >
                <span className="min-w-0">
                  <span className="block truncate text-[12.5px] font-medium text-ink">
                    {c.name} · {c.age_sex} · {c.label}
                  </span>
                  <span className="mt-0.5 block text-[10.5px] text-ink-60">
                    {c.country === 'CA' ? 'Canadian case — SI units' : 'Indian case — mg/dL transfer'}
                  </span>
                </span>
                <TealPill className="shrink-0">{c.country === 'CA' ? 'CA · SI' : 'IN · mg/dL'}</TealPill>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}

/** Compact intake dropdown — slip parse / note edit / bedside audio. */
function IntakeMenu({ onQuickIntake }: Pick<ClinicalHeaderProps, 'onQuickIntake'>) {
  const [open, setOpen] = useState(false);
  const ref = useDismissableMenu(open, () => setOpen(false));
  return (
    <div className="relative" ref={ref}>
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="menu"
        aria-expanded={open}
        title="Quick intake"
        className="inline-flex items-center gap-1 whitespace-nowrap rounded-control border border-hairline bg-surface px-2.5 py-1.5 text-[12px] text-ink-60 transition-colors duration-150 hover:border-teal-border"
      >
        Intake
        <span className={`text-ink-60 transition-transform duration-150 ${open ? 'rotate-180' : ''}`}>
          <ChevronIcon />
        </span>
      </button>
      {open && (
        <div role="menu" className="glyco-pop-in absolute right-0 top-9 z-40 w-[230px] rounded-card border border-hairline bg-surface p-1.5 shadow-overlay">
          {INTAKE_ITEMS.map((item) => (
            <button
              key={item.kind}
              type="button"
              role="menuitem"
              onClick={() => {
                onQuickIntake(item.kind);
                setOpen(false);
              }}
              className="block w-full rounded-control px-2.5 py-1.5 text-left text-[12px] font-medium text-ink-60 transition-colors duration-150 hover:bg-canvas hover:text-teal"
            >
              {item.label}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}

function ViewSwitch({ view, onViewChange }: Pick<ClinicalHeaderProps, 'view' | 'onViewChange'>) {
  return (
    <div role="group" aria-label="Workspace view" className="flex rounded-control border border-hairline bg-canvas p-0.5">
      {CASE_VIEWS.map((v) => {
        const active = view === v.mode;
        return (
          <button
            key={v.mode}
            type="button"
            aria-pressed={active}
            onClick={() => onViewChange(v.mode)}
            className={`whitespace-nowrap rounded-[6px] px-3 py-1 text-[12px] transition-colors duration-150 ${
              active ? 'bg-surface font-semibold text-ink shadow-quiet' : 'text-ink-60 hover:text-ink'
            }`}
          >
            {v.label}
          </button>
        );
      })}
    </div>
  );
}

/** Small mode text-button — GUIDED | WORKSTATION, never buried (§4.1). */
function ModeTextButton({ mode, onModeChange }: Pick<ClinicalHeaderProps, 'mode' | 'onModeChange'>) {
  return (
    <div role="group" aria-label="Demo mode" className="flex items-center gap-1.5">
      {(['guided', 'workstation'] as const).map((m) => (
        <button
          key={m}
          type="button"
          aria-pressed={mode === m}
          onClick={() => onModeChange(m)}
          title={m === 'guided' ? 'Guided 5-act demo' : 'Full workstation'}
          className={`whitespace-nowrap text-[12px] font-semibold tracking-wide uppercase transition-colors duration-150 ${
            mode === m ? 'text-ink' : 'text-ink-60 hover:text-ink'
          }`}
        >
          {MODE_LABELS[m]}
        </button>
      ))}
    </div>
  );
}

// Live/Demo whisper — click to inspect and override the backend API URL
// (persisted in localStorage; defaults to VITE_API_URL || http://localhost:8000).
function ApiStatusWhisper({ live }: { live: boolean }) {
  const [open, setOpen] = useState(false);
  const [url, setUrl] = useState(getApiBaseUrl());
  const ref = useDismissableMenu(open, () => setOpen(false));

  const save = (next: string | null) => {
    setApiBaseUrl(next);
    window.location.reload();
  };

  return (
    <div className="relative inline-flex" ref={ref}>
      <button
        type="button"
        onClick={() => {
          setUrl(getApiBaseUrl());
          setOpen((v) => !v);
        }}
        title={live ? 'Live backend — click to change the API URL' : 'Backend unreachable — click to set the live API URL'}
        aria-haspopup="dialog"
        aria-expanded={open}
        className="whisper rounded transition-opacity duration-150 hover:opacity-70"
      >
        <span aria-hidden className={`mr-1.5 inline-block h-1.5 w-1.5 rounded-full align-middle ${live ? 'bg-teal' : 'bg-ink-35'}`} />
        {live ? API_WHISPER.live : API_WHISPER.demo}
      </button>
      {open && (
        <div
          role="dialog"
          aria-label="Edit backend API URL"
          className="glyco-pop-in absolute right-0 top-9 z-40 w-[340px] rounded-control border border-hairline bg-surface p-3 shadow-overlay"
        >
          <div className="kicker">Backend API URL</div>
          <input
            type="text"
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter') save(url);
            }}
            placeholder="http://localhost:8000 or tunnel URL"
            spellCheck={false}
            className="mt-1.5 w-full rounded-[6px] border border-hairline bg-canvas px-2.5 py-1.5 font-mono text-[12px] text-ink focus:border-teal focus:outline-none"
          />
          <div className="mt-2 flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={() => save(null)}
              className="rounded-[6px] border border-hairline bg-canvas px-2.5 py-1 text-[11.5px] font-medium text-ink-60 transition-colors duration-150 hover:border-teal-border hover:text-teal"
            >
              Reset default
            </button>
            <button
              type="button"
              onClick={() => save(url)}
              className="rounded-[6px] bg-teal px-3 py-1 text-[11.5px] font-semibold text-white transition-colors duration-150 hover:bg-teal-hover"
            >
              Save &amp; reload
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

function VitalsP({ label, value, unit, flag, note }: VitalsItem) {
  return (
    <span className="inline-flex items-baseline gap-1.5 whitespace-nowrap">
      <span className="text-[10px] uppercase tracking-wider text-ink-60">{label}</span>
      <span className={`font-mono text-[12px] font-medium ${flag ? flagTextCls[flag] : 'text-ink'}`}>{value}</span>
      {unit && <span className="text-[11px] text-ink-60">{unit}</span>}
      {note && <span className="text-[11px] italic text-ink-60">({note})</span>}
    </span>
  );
}

export default function ClinicalHeader({
  cases,
  activeCaseId,
  onSelectCase,
  view,
  onViewChange,
  apiMode,
  vitals,
  unitBadges,
  onQuickIntake,
  onOpenAudit,
  onVoiceExecute,
  busy = false,
  mode,
  onModeChange,
}: ClinicalHeaderProps) {
  const live = apiMode === 'live';
  const guided = mode === 'guided';

  return (
    <header className="relative sticky top-0 z-30 border-b border-hairline bg-canvas/95">
      {guided ? (
        /* ---- Guided: one serene 56px row — mark + wordmark · nothing · right actions ---- */
        <div className="mx-auto flex h-14 w-full max-w-[1440px] items-center justify-between gap-3 px-6">
          <div className="flex min-w-0 items-center gap-2.5">
            <LogoMark />
            <span className="font-display text-[18px] font-medium leading-none text-ink">GlycoBridge</span>
          </div>

          <div className="flex items-center gap-3">
            <SyntheticBadge className="hidden sm:inline" />
            <ApiStatusWhisper live={live} />
            <VoiceCommandBar caseId={activeCaseId} onExecute={onVoiceExecute} />
            <span className="hidden h-4 w-px bg-hairline sm:block" aria-hidden />
            <ModeTextButton mode={mode} onModeChange={onModeChange} />
          </div>
        </div>
      ) : (
        /* ---- Workstation: today's header, restyled on tokens ---- */
        <>
          <div className="mx-auto flex h-14 w-full max-w-[1440px] items-center justify-between gap-3 px-6">
            <div className="flex min-w-0 items-center gap-2.5">
              <LogoMark />
              <span className="font-display text-[18px] font-medium leading-none text-ink">GlycoBridge</span>
              <span className="mx-1 hidden h-5 w-px bg-hairline sm:block" aria-hidden />
              <CaseDropdown cases={cases} activeCaseId={activeCaseId} onSelectCase={onSelectCase} />
            </div>

            <ViewSwitch view={view} onViewChange={onViewChange} />

            <div className="flex items-center gap-2">
              <VoiceCommandBar caseId={activeCaseId} onExecute={onVoiceExecute} />
              <IntakeMenu onQuickIntake={onQuickIntake} />
              <button
                type="button"
                onClick={onOpenAudit}
                title="Open the Cohere 7-model agentic engine drawer"
                className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-control bg-teal px-2.5 py-1.5 text-[12px] font-semibold text-white shadow-quiet transition-colors duration-150 hover:bg-teal-hover"
              >
                <span className="relative flex h-1.5 w-1.5" aria-hidden>
                  <span className="glyco-voice-pulse absolute inline-flex h-full w-full rounded-full bg-white" />
                  <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-white" />
                </span>
                Cohere 7-Model
              </button>
              <ModeTextButton mode={mode} onModeChange={onModeChange} />
            </div>
          </div>

          {/* Quiet 1-line SI vitals strip (workstation keeps it — density by consent) */}
          <div className="border-t border-hairline/60">
            <div className="mx-auto flex w-full max-w-[1440px] items-center gap-x-4 overflow-x-auto whitespace-nowrap px-6 py-1.5 text-[12px]">
              {vitals.map((v, i) => (
                <VitalsP key={`${v.label}-${i}`} {...v} />
              ))}
              <div className="ml-auto flex shrink-0 items-center gap-1.5 pl-4">
                {unitBadges.map((b: UnitConversion) => (
                  <TealPill key={b.label} className="whitespace-nowrap">
                    {b.label} {b.detail}
                  </TealPill>
                ))}
                <SyntheticBadge />
              </div>
            </div>
          </div>
        </>
      )}

      {busy && (
        <div aria-hidden className="pointer-events-none absolute inset-x-0 bottom-0 h-0.5 overflow-hidden">
          <div className="glyco-header-progress h-full w-1/4 rounded-full bg-teal" />
        </div>
      )}

      <style>{`
        @keyframes glyco-header-progress {
          0% { transform: translateX(-100%); }
          100% { transform: translateX(500%); }
        }
        .glyco-header-progress { animation: glyco-header-progress 1.3s ease-in-out 2; }
        @media (prefers-reduced-motion: reduce) {
          .glyco-header-progress { animation: none; transform: translateX(150%); }
        }
      `}</style>
    </header>
  );
}
