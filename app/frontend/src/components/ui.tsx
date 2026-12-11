import React from 'react';
import type { Severity } from '../types';

// ---------------------------------------------------------------------------
// Shared UI primitives — DESIGN_SPEC_V2 tokens. Hairlines divide, shadows
// deceive (L4): cards are hairline-bordered surfaces, shadows are reserved for
// truly floating layers. Two accents exactly (L5): vermilion danger + deep
// clinical teal — amber/blue/green are retired from clinician chrome. Severity
// maps per §3.5: critical → danger, everything else → ink weight. Numbers
// inherit tabular-nums from <body>; every measurement still renders mono.
// ---------------------------------------------------------------------------

export function Card({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return (
    <section
      className={`bg-surface border border-hairline rounded-card shadow-quiet ${className}`}
    >
      {children}
    </section>
  );
}

export function CardHeader({
  title,
  eyebrow,
  right,
}: {
  title: string;
  eyebrow?: string;
  right?: React.ReactNode;
}) {
  return (
    <div className="flex items-start justify-between gap-3 px-5 pt-4 pb-3 border-b border-hairline">
      <div>
        {eyebrow && (
          <div className="kicker">{eyebrow}</div>
        )}
        <h2 className="text-[15px] font-semibold text-ink leading-tight mt-0.5">{title}</h2>
      </div>
      {right}
    </div>
  );
}

export function SectionLabel({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={`kicker ${className}`}>{children}</div>
  );
}

/**
 * §3.5 status mapping — critical → danger accent; caution/stable/info stay ink
 * (caution gains a dotted hairline left rule, never amber). One chip max per
 * surface; always paired with a text label.
 */
export function StatusChip({
  severity,
  label,
  className = '',
}: {
  severity: Severity;
  label: string;
  className?: string;
}) {
  const critical = severity === 'critical';
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${
        critical ? 'border-danger/20 bg-danger-tint text-danger' : 'border-hairline text-ink-60'
      } ${className}`}
    >
      <span
        aria-hidden
        className={
          severity === 'caution'
            ? 'w-1.5 border-t border-dotted border-ink-35' // dotted texture, not amber (L5)
            : `h-1.5 w-1.5 rounded-full ${critical ? 'bg-danger' : 'bg-ink-35'}`
        }
      />
      {label}
    </span>
  );
}

/** Quiet pill — ink text on surface, hairline ring. Pills are a spice rack,
 *  not the meal (L3); use sparingly and never for status. */
export function Pill({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border border-hairline bg-surface px-2.5 py-0.5 text-[11px] font-medium text-ink-60 ${className}`}
    >
      {children}
    </span>
  );
}

export function TealPill({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border border-teal-border bg-teal-tint px-2.5 py-0.5 text-[11px] font-semibold text-teal ${className}`}
    >
      {children}
    </span>
  );
}

/** Clinical toggle switch — deep teal when on, hairline track when off. */
export function Toggle({
  checked,
  onChange,
  label,
  disabled = false,
  disabledReason,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  label: string;
  disabled?: boolean;
  disabledReason?: string;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      disabled={disabled}
      onClick={() => onChange(!checked)}
      className={`flex w-full items-center justify-between gap-3 rounded-control border px-3 py-2.5 text-left transition-colors duration-150 ease-out ${
        checked ? 'border-teal-border bg-teal-tint' : 'border-hairline bg-surface'
      } ${disabled ? 'opacity-40 cursor-not-allowed' : 'hover:border-teal-border cursor-pointer'}`}
    >
      <span className="flex flex-col">
        <span className={`text-[13px] font-medium ${checked ? 'text-teal' : 'text-ink'}`}>{label}</span>
        {disabled && disabledReason && (
          <span className="text-[11px] text-ink-60 mt-0.5">{disabledReason}</span>
        )}
      </span>
      <span
        aria-hidden
        className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full transition-colors duration-150 ease-out ${
          checked ? 'bg-teal' : 'bg-hairline'
        }`}
      >
        <span
          className={`absolute h-4 w-4 rounded-full bg-white shadow-quiet transition-transform duration-150 ease-out ${
            checked ? 'translate-x-4' : 'translate-x-0.5'
          }`}
        />
      </span>
    </button>
  );
}

/** Inline spinner — the one spinner exception (L10: near a button only). */
export function Spinner({ className = '' }: { className?: string }) {
  return (
    <svg className={`animate-spin h-3.5 w-3.5 ${className}`} viewBox="0 0 24 24" fill="none" aria-hidden>
      <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3" opacity="0.2" />
      <path d="M22 12a10 10 0 0 0-10-10" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

/** "Synthetic case · Zero PHI" — quiet ink text, never a badge (§4.4). */
export function SyntheticBadge({ className = '' }: { className?: string }) {
  return (
    <span className={`text-[11px] font-medium text-ink-60 ${className}`}>Synthetic case · Zero PHI</span>
  );
}

/** Whisper label — mono caps 10px (L9). */
export function Whisper({ children, className = '' }: { children: React.ReactNode; className?: string }) {
  return <span className={`whisper ${className}`}>{children}</span>;
}

/** Act kicker banner — "01 · RISK REVEAL" (§3.4). */
export function ActKicker({ children }: { children: React.ReactNode }) {
  return <div className="kicker">{children}</div>;
}

/** Loading state — quiet shimmer hairlines tracing a skeleton (L10). */
export function ShimmerLine({ className = '' }: { className?: string }) {
  return <div aria-hidden className={`glyco-shimmer h-3 w-full ${className}`} />;
}

/** Error state — ink sentence + text-button retry, never amber/red (L10). */
export function ErrorLine({
  message,
  onRetry,
  retryLabel = 'Retry',
}: {
  message: string;
  onRetry?: () => void;
  retryLabel?: string;
}) {
  return (
    <div role="alert" className="flex flex-wrap items-baseline gap-x-3 gap-y-1 text-[13px] text-ink-60">
      <span>{message}</span>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="text-[13px] font-semibold text-teal underline-offset-2 transition-colors duration-150 hover:text-teal-hover focus-visible:underline"
        >
          {retryLabel}
        </button>
      )}
    </div>
  );
}
