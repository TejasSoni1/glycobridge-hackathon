import { useEffect, useRef, useState } from 'react';
import type { ClinicalHeaderProps, Severity, UnitConversion, VitalsItem } from '../types';
import { getApiBaseUrl, setApiBaseUrl, findCase, normalizeCaseId } from '../lib/api';
import { SyntheticBadge, TealPill } from './ui';
import { API_WHISPER } from '../data/actCopy';
import VoiceCommandBar from './VoiceCommandBar';

// ---------------------------------------------------------------------------
// Shell modes — 'ward' (the Ward Command Center floor map) joins the original
// guided/workstation pair as the app's default landing view. The header stays
// source-compatible with the pinned ClinicalHeaderProps: the two mode props
// are widened via Omit (both optional), everything else passes through.
// ---------------------------------------------------------------------------

/** The 3-mode shell: Ward Command Center · Guided acts · Workstation. */
export type HeaderShellMode = 'ward' | 'guided' | 'workstation';

/** Widened header contract — every new prop is optional so nothing breaks. */
export interface WardClinicalHeaderProps extends Omit<ClinicalHeaderProps, 'mode' | 'onModeChange'> {
  /** Current shell mode; defaults to 'guided' when omitted. */
  mode?: HeaderShellMode;
  onModeChange?: (m: HeaderShellMode) => void;
  /** Critical-beds SMS quick button — opens the caregiver SMS modal. */
  onOpenSmsModal?: () => void;
  /** Number of critical beds on the ward floor (drives the SMS button). */
  criticalCount?: number;
}

// ---------------------------------------------------------------------------
// ClinicalHeader (DESIGN_SPEC_V2 §4.4).
// Guided mode: one serene 54px row — Suraksha shield+EKG mark + wordmark (the
// one branded serif moment) · center: nothing · right: API mono whisper,
// ⌘K command pill, and the small GUIDED | WORKSTATION mode text-button. The
// vitals strip lives in Act 1 — the header is no billboard.
// Workstation mode: the dense header restyled on the new tokens, with the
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

/** Suraksha mark — a shield carrying the EKG line: protection + vigilance. */
function LogoMark() {
  return (
    <svg viewBox="0 0 32 32" className="h-8 w-8 shrink-0" role="img" aria-label="Suraksha">
      <rect width="32" height="32" rx="8" fill="#0F766E" />
      {/* the shield */}
      <path
        d="M16 6.5 L24 9.2 V15.4 C24 20.7 20.7 24.6 16 26 C11.3 24.6 8 20.7 8 15.4 V9.2 Z"
        fill="none"
        stroke="#FFFFFF"
        strokeWidth="1.6"
        strokeLinejoin="round"
      />
      {/* the EKG line inside the shield */}
      <path
        d="M10.6 16.2 H13.1 L14.5 12.6 L16.5 19.6 L17.9 16.2 H21.4"
        fill="none"
        stroke="#B9DBD6"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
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

/** Compact 3-way mode pill — Ward Map · Guided · Workstation (§4.1). */
const MODE_PILLS: { m: HeaderShellMode; label: string; title: string }[] = [
  { m: 'ward', label: 'Ward Map', title: 'Ward Command Center — live 35-bed floor' },
  { m: 'guided', label: 'Guided', title: 'Guided 5-act demo' },
  { m: 'workstation', label: 'Workstation', title: 'Full workstation' },
];

function ModePill({ mode, onModeChange }: { mode: HeaderShellMode; onModeChange?: (m: HeaderShellMode) => void }) {
  if (!onModeChange) return null;
  return (
    <div role="group" aria-label="Demo mode" className="flex rounded-control border border-hairline bg-canvas p-0.5">
      {MODE_PILLS.map((p) => {
        const active = mode === p.m;
        return (
          <button
            key={p.m}
            type="button"
            aria-pressed={active}
            title={p.title}
            onClick={() => onModeChange(p.m)}
            className={`whitespace-nowrap rounded-[6px] px-2.5 py-1 text-[12px] transition-colors duration-150 ${
              active ? 'bg-surface font-semibold text-ink shadow-quiet' : 'text-ink-60 hover:text-ink'
            }`}
          >
            {p.label}
          </button>
        );
      })}
    </div>
  );
}

/** Subtle red-dot SMS quick button — one nudge to the critical-bed pager. */
function SmsQuickButton({ count, onOpen }: { count: number; onOpen: () => void }) {
  return (
    <button
      type="button"
      onClick={onOpen}
      title={`${count} critical bed${count === 1 ? '' : 's'} — open the caregiver SMS alert modal`}
      className="inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full border border-danger/25 bg-danger-tint px-2.5 py-1 text-[12px] font-semibold text-danger transition-colors duration-150 hover:border-danger/40"
    >
      <span className="relative flex h-1.5 w-1.5" aria-hidden>
        <span className="glyco-voice-pulse absolute inline-flex h-full w-full rounded-full bg-danger" />
        <span className="relative inline-flex h-1.5 w-1.5 rounded-full bg-danger" />
      </span>
      SMS
    </button>
  );
}

/** The SMS quick button, only when critical beds exist and a modal is wired. */
function HeaderSmsButton({
  criticalCount,
  onOpenSmsModal,
}: {
  criticalCount?: number;
  onOpenSmsModal?: () => void;
}) {
  if (criticalCount == null || criticalCount <= 0 || !onOpenSmsModal) return null;
  return <SmsQuickButton count={criticalCount} onOpen={onOpenSmsModal} />;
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
  onOpenSmsModal,
  criticalCount,
}: WardClinicalHeaderProps) {
  const live = apiMode === 'live';
  const shellMode: HeaderShellMode = mode ?? 'guided';
  const dense = shellMode === 'workstation'; // ward + guided share the serene row

  /** Shield mark (+ wordmark) — one click returns to the Ward Command Center. */
  const BrandMark = () =>
    onModeChange ? (
      <button
        type="button"
        onClick={() => onModeChange('ward')}
        title="Suraksha — back to the Ward Command Center"
        className="flex min-w-0 items-center gap-2.5 text-left transition-opacity duration-150 hover:opacity-75"
      >
        <LogoMark />
        <span className="font-display text-[18px] font-medium leading-none text-ink">Suraksha</span>
      </button>
    ) : (
      <div className="flex min-w-0 items-center gap-2.5">
        <LogoMark />
        <span className="font-display text-[18px] font-medium leading-none text-ink">Suraksha</span>
      </div>
    );

  return (
    <header className="relative sticky top-0 z-30 border-b border-hairline bg-canvas/95">
      {!dense ? (
        /* ---- Guided & Ward: one serene 54px row — mark + wordmark · nothing · right actions ---- */
        <div className="mx-auto flex h-[54px] w-full max-w-[1440px] items-center justify-between gap-3 px-6">
          <BrandMark />

          <div className="flex items-center gap-3">
            <SyntheticBadge className="hidden sm:inline" />
            <ApiStatusWhisper live={live} />
            <VoiceCommandBar caseId={activeCaseId} onExecute={onVoiceExecute} />
            <span className="hidden h-4 w-px bg-hairline sm:block" aria-hidden />
            <HeaderSmsButton criticalCount={criticalCount} onOpenSmsModal={onOpenSmsModal} />
            <ModePill mode={shellMode} onModeChange={onModeChange} />
          </div>
        </div>
      ) : (
        /* ---- Workstation: dense header, restyled on tokens ---- */
        <>
          <div className="mx-auto flex h-14 w-full max-w-[1440px] items-center justify-between gap-3 px-6">
            <div className="flex min-w-0 items-center gap-2.5">
              <BrandMark />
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
              <HeaderSmsButton criticalCount={criticalCount} onOpenSmsModal={onOpenSmsModal} />
              <ModePill mode={shellMode} onModeChange={onModeChange} />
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
