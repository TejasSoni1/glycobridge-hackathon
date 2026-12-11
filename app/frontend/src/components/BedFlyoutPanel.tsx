import { useEffect, useRef, useState } from 'react';
import type { CSSProperties } from 'react';
import type { SmsAlertResult, WardBed } from '../types';
import { bedView, RISK_TIER_STYLE } from './WardFloorPlan';
import type { BedView } from './WardFloorPlan';
import { computeRiskScore100 } from '../lib/counterfactual';
import {
  DEFAULT_DOCTOR_PHONE,
  loadDoctorPhone,
  ProviderBadge,
  saveDoctorPhone,
  sendSmsAlertGuarded,
  SmsPreviewBubble,
} from './SmsAlertModal';
import type { NormalizedSmsResult } from './SmsAlertModal';

// ---------------------------------------------------------------------------
// BedFlyoutPanel — right-side slide-over for one ward bed. Ultra-clean clinical
// summary: identity header, animated risk gauge, the risk-stratified monitoring
// cadence card (Judge Feedback #1), top-3 risk drivers, an inline zero-PHI SMS
// escalation box (Twilio / ntfy / simulated), and the two primary CTAs that
// drop the physician into the Guided 5-act analysis or the raw workstation.
//
// Motion: 300ms cubic-bezier(0.22,1,0.36,1) translate slide; Esc and backdrop
// both close; honours prefers-reduced-motion via the global motion-reduce
// utilities and the shared suraksha-arc-draw gauge animation.
// ---------------------------------------------------------------------------

export interface BedFlyoutPanelProps {
  bed: WardBed | null;
  onClose: () => void;
  onOpenWorkspace: (bed: WardBed, targetMode: 'guided' | 'workstation') => void;
  onSmsSent?: (bedId: string, result: SmsAlertResult) => void;
}

const GAUGE_LEN = Math.PI * 44; // r=44 semicircle ≈ 138.23
/** GIM ward 72h hypoglycemia base rate (2.5%) — the Stage 1 calibration
 *  anchor; the hero multiple reads "6.1× GIM median" for Mrs. Gupta (15.3%). */
const GIM_MEDIAN_72H = 0.025;

export default function BedFlyoutPanel({ bed, onClose, onOpenWorkspace, onSmsSent }: BedFlyoutPanelProps) {
  // Wave 2 mounts this drawer only while a bed is selected, so the slide-in
  // is staged: start off-screen, then glide in on the next animation frame.
  const [entered, setEntered] = useState(false);
  useEffect(() => {
    if (!bed) {
      setEntered(false);
      return;
    }
    const reduce =
      typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    if (reduce) {
      setEntered(true);
      return;
    }
    const raf = requestAnimationFrame(() => requestAnimationFrame(() => setEntered(true)));
    return () => cancelAnimationFrame(raf);
  }, [bed]);
  const open = bed !== null && entered;
  const view: BedView | null = bed ? bedView(bed) : null;
  // Smart clinical gauge scale — a raw 0–100 arc makes the calibrated 15.3%
  // read as a sliver at the left edge. Calibrated ward probabilities (base
  // rate 2.5%) breathe on a 0–40% gauge; anything above 38% opens to 0–100.
  const gaugeScale = (view?.p01 ?? 0) <= 0.38 ? 0.4 : 1.0;

  // Esc-to-close + initial focus.
  const closeRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    const t = setTimeout(() => closeRef.current?.focus(), 320);
    return () => {
      window.removeEventListener('keydown', onKey);
      clearTimeout(t);
    };
  }, [open, onClose]);

  // Fresh SMS state whenever a different bed flies in.
  const [phone, setPhone] = useState<string>(loadDoctorPhone);
  const [smsBusy, setSmsBusy] = useState(false);
  const [smsSent, setSmsSent] = useState<{ result: NormalizedSmsResult; at: Date } | null>(null);
  useEffect(() => {
    setSmsSent(null);
  }, [view?.id]);

  if (!view || !bed) return null;
  const style = RISK_TIER_STYLE[view.tier];
  const elevated = view.smsRecommended;
  // 0–100 Suraksha Risk Index — the panel's serif hero (Mrs. Gupta's calibrated
  // 15.3% maps to 76), derived from the same p01 the gauge arc draws.
  const riskIndex = computeRiskScore100(view.p01);

  const sendSms = async () => {
    if (smsBusy) return;
    saveDoctorPhone(phone);
    setSmsBusy(true);
    const result = await sendSmsAlertGuarded(view, phone);
    setSmsBusy(false);
    setSmsSent({ result, at: new Date() });
    onSmsSent?.(view.id, result.raw);
  };

  return (
    // z-50: the drawer + backdrop must paint above the sticky ClinicalHeader
    // (z-30) and its z-40 dropdowns — the header never crosses the flyout.
    <div className={`fixed inset-0 z-50 ${open ? '' : 'pointer-events-none'}`} aria-hidden={!open}>
      {/* backdrop */}
      <div
        onClick={onClose}
        className={`absolute inset-0 bg-ink/25 backdrop-blur-[2px] transition-opacity duration-300 ease-out motion-reduce:transition-none ${
          open ? 'opacity-100' : 'opacity-0'
        }`}
      />
      {/* drawer */}
      <aside
        role="dialog"
        aria-modal="true"
        aria-label={`Bed ${view.code} — ${view.name}`}
        className={`absolute right-0 top-0 flex h-full w-[380px] max-w-[92vw] flex-col bg-surface shadow-drawer transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)] motion-reduce:transition-none ${
          open ? 'translate-x-0' : 'translate-x-full'
        }`}
      >
        {/* header — pinned; the middle column is the only scrollable part */}
        <div className="flex shrink-0 items-start justify-between gap-3 border-b border-hairline px-5 pb-3 pt-4">
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-[6px] bg-ink px-2 py-1 font-mono text-[10px] font-semibold uppercase tracking-[0.08em] text-white">
              RM {view.code} · Ward {view.ward}
            </span>
            <span
              className="inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10.5px] font-bold uppercase tracking-[0.06em]"
              style={{ background: style.fill, borderColor: style.stroke, color: style.stroke }}
            >
              <span className="h-1.5 w-1.5 rounded-full" style={{ background: style.dot }} aria-hidden />
              {style.label}
            </span>
          </div>
          <button
            ref={closeRef}
            type="button"
            onClick={onClose}
            aria-label="Close bed panel"
            className="rounded-full p-1.5 text-ink-60 transition-colors duration-150 hover:bg-canvas hover:text-ink"
          >
            <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" aria-hidden>
              <path d="M18 6 6 18M6 6l12 12" />
            </svg>
          </button>
        </div>

        {/* body — the only scrollable region: flex-1 + min-h-0 lets it shrink
            inside the h-full column at laptop heights (768–900px) so the
            footer CTAs below stay pinned and always visible. No page-level
            scroll lock exists in this codebase, so none is invented here. */}
        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
          {/* patient line */}
          <div className="flex flex-wrap items-baseline gap-x-2">
            <h3 className="font-display text-[21px] font-semibold leading-tight text-ink">{view.name}</h3>
            {view.ageSex && <span className="font-mono text-[11.5px] tabular-nums text-ink-60">{view.ageSex}</span>}
          </div>
          {view.dx && <div className="mt-0.5 text-[12px] text-ink-60">{view.dx}</div>}
          <div className="mt-1 font-mono text-[9.5px] uppercase tracking-[0.08em] text-ink-35">
            {view.room} · Synthetic case · Zero PHI
          </div>

          {/* animated risk gauge */}
          <div className="mt-4 flex items-center gap-4 rounded-[10px] border border-hairline bg-canvas/70 px-4 py-3">
            <svg viewBox="0 0 120 66" className="h-[52px] w-[96px]" role="img" aria-label={`Suraksha Risk Index ${riskIndex} of 100 — ${(view.p01 * 100).toFixed(1)}% calibrated 72h probability on a 0-${Math.round(gaugeScale * 100)}% gauge`}>
              <path d="M 16 58 A 44 44 0 0 1 104 58" fill="none" stroke="#E5E2DC" strokeWidth={7} strokeLinecap="round" />
              {/* 8% action-line tick — the one printed rule on the gauge. */}
              {(() => {
                const theta = Math.PI * (1 - Math.min(1, 0.08 / gaugeScale));
                return <line x1={60 + 39 * Math.cos(theta)} y1={58 - 39 * Math.sin(theta)} x2={60 + 49 * Math.cos(theta)} y2={58 - 49 * Math.sin(theta)} stroke="#141413" strokeWidth={1.5} strokeLinecap="round" />;
              })()}
              <path
                key={`${view.id}-${view.pct}`}
                d="M 16 58 A 44 44 0 0 1 104 58"
                fill="none"
                stroke={style.dot}
                strokeWidth={7}
                strokeLinecap="round"
                className="suraksha-arc-draw"
                style={
                  {
                    '--suraksha-arc-len': `${GAUGE_LEN}`,
                    '--suraksha-arc-end': `${GAUGE_LEN * (1 - Math.min(1, view.p01 / gaugeScale))}`,
                  } as CSSProperties
                }
              />
            </svg>
            <div>
              <div className="flex items-baseline gap-1.5">
                <span className="font-display text-[28px] font-semibold leading-none tabular-nums" style={{ color: style.stroke }}>
                  {riskIndex}
                </span>
                <span className="text-[13px] font-semibold" style={{ color: style.stroke }}>
                  / 100
                </span>
              </div>
              <div className="whisper mt-1">Suraksha Risk Index</div>
              <div className="mt-1 font-mono text-[10px] tabular-nums text-ink-60">
                {(view.p01 * 100).toFixed(1)}% calibrated 72h prob · {(view.p01 / GIM_MEDIAN_72H).toFixed(1)}× GIM median
              </div>
              <div className="mt-1 inline-flex items-center gap-1 rounded-full border border-hairline bg-surface px-2 py-0.5 font-mono text-[9.5px] uppercase tracking-wide text-ink-60">
                <svg viewBox="0 0 24 24" className="h-2.5 w-2.5" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" aria-hidden>
                  <circle cx="12" cy="12" r="9" />
                  <path d="M12 7v5l3 2" />
                </svg>
                Peak {view.peak}
              </div>
            </div>
          </div>

          {/* vitals chips */}
          {(view.glucose || view.egfr) && (
            <div className="mt-2.5 flex flex-wrap gap-1.5">
              {view.glucose && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-2.5 py-1 font-mono text-[10.5px] tabular-nums text-ink-60">
                  <span className="font-semibold text-ink">Glu</span> {view.glucose}
                </span>
              )}
              {view.egfr && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-2.5 py-1 font-mono text-[10.5px] tabular-nums text-ink-60">
                  <span className="font-semibold text-ink">eGFR</span> {view.egfr}
                </span>
              )}
            </div>
          )}

          {/* risk-stratified monitoring cadence (Judge Feedback #1) */}
          <div className="mt-4 rounded-[10px] border border-teal-border bg-teal-tint px-4 py-3">
            <div className="whisper !text-teal">
              {view.cadenceLabel || 'Risk-stratified monitoring cadence'}
            </div>
            <div className="mt-2 space-y-1.5">
              <div className="flex items-baseline justify-between gap-2 text-[12.5px]">
                <span className="text-ink-60">POC Glucose</span>
                <span className="font-mono text-[12px] font-semibold tabular-nums text-teal">{view.poc}</span>
              </div>
              <div className="flex items-baseline justify-between gap-2 text-[12.5px]">
                <span className="text-ink-60">Labs</span>
                <span className="font-mono text-[12px] font-semibold tabular-nums text-teal">{view.labs}</span>
              </div>
            </div>
            {view.labChips.length > 0 && (
              <div className="mt-2 space-y-1 border-t border-teal-border/60 pt-2">
                {view.labChips.map((chip) => (
                  <div key={chip} className="flex items-start gap-1.5 text-[10.5px] leading-snug text-ink-60">
                    <span className="mt-1 h-1 w-1 shrink-0 rounded-full bg-teal" aria-hidden />
                    <span className="font-mono tabular-nums">{chip}</span>
                  </div>
                ))}
              </div>
            )}
            {view.escalation && (
              <div className="mt-2 rounded-[6px] bg-white/70 px-2 py-1.5 text-[10.5px] font-medium leading-snug text-ink-60">
                <span className="font-semibold text-teal">Escalate: </span>
                {view.escalation}
              </div>
            )}
          </div>

          {/* top-3 risk drivers */}
          {view.drivers.length > 0 && (
            <div className="mt-4">
              <div className="whisper mb-1.5">Top risk drivers</div>
              <div className="flex flex-wrap gap-1.5">
                {view.drivers.map((d) => (
                  <span key={d} className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface px-2.5 py-1 text-[11px] font-medium text-ink-60">
                    <span className="h-1 w-1 rounded-full" style={{ background: style.dot }} aria-hidden />
                    {d}
                  </span>
                ))}
              </div>
            </div>
          )}

          {/* inline SMS escalation box */}
          <div
            className={`mt-4 rounded-[10px] border px-4 py-3 ${
              elevated ? 'border-danger/25 bg-danger-tint' : 'border-hairline bg-canvas/70'
            }`}
          >
            <div className="flex items-center justify-between gap-2">
              <div className="whisper">Physician SMS escalation</div>
              {elevated && (
                <span className="whisper !text-[8.5px]" style={{ color: style.stroke }}>
                  Recommended · {style.label}
                </span>
              )}
            </div>
            {view.lastSmsAt && !smsSent && (
              <div className="mt-1 font-mono text-[9.5px] tabular-nums text-ink-60">
                Last paged{' '}
                {!Number.isNaN(Date.parse(view.lastSmsAt))
                  ? new Date(view.lastSmsAt).toLocaleTimeString('en-CA', { hour: '2-digit', minute: '2-digit' })
                  : view.lastSmsAt}
              </div>
            )}
            <label className="mt-2 block">
              <span className="sr-only">On-call physician phone number</span>
              <input
                type="tel"
                value={phone}
                onChange={(e) => setPhone(e.target.value)}
                placeholder={DEFAULT_DOCTOR_PHONE}
                className="w-full rounded-[8px] border border-hairline bg-surface px-2.5 py-1.5 font-mono text-[12px] tabular-nums text-ink outline-none transition-colors duration-150 placeholder:text-ink-35 focus:border-teal"
              />
            </label>
            <button
              type="button"
              onClick={sendSms}
              disabled={smsBusy || !phone.trim()}
              className="mt-2 inline-flex w-full items-center justify-center gap-2 rounded-[8px] bg-[#0F766E] px-3 py-2 text-[12px] font-semibold text-white transition-colors duration-150 ease-out hover:bg-[#115E59] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {smsBusy ? (
                <svg className="h-3.5 w-3.5 animate-spin motion-reduce:animate-none" viewBox="0 0 24 24" fill="none" aria-hidden>
                  <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3" opacity="0.2" />
                  <path d="M22 12a10 10 0 0 0-10-10" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
                </svg>
              ) : (
                <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                  <path d="M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9" />
                  <path d="M13.7 21a2 2 0 0 1-3.4 0" />
                </svg>
              )}
              {smsBusy ? 'Sending…' : 'Send SMS Alert'}
            </button>
            {smsSent && (
              <div className="glyco-pop-in mt-2.5 space-y-1.5">
                <div className="flex items-center gap-2">
                  <ProviderBadge provider={smsSent.result.provider} status={smsSent.result.raw.status} />
                  <span role="status" className="font-mono text-[9.5px] tabular-nums text-ink-60">
                    {smsSent.result.raw.status === 'failed'
                      ? 'Failed'
                      : smsSent.result.live
                        ? 'Delivered'
                        : 'Simulated'}{' '}
                    ·{' '}
                    {smsSent.result.raw.sent_at && !Number.isNaN(Date.parse(smsSent.result.raw.sent_at))
                      ? new Date(smsSent.result.raw.sent_at).toLocaleTimeString('en-CA', { hour: '2-digit', minute: '2-digit' })
                      : smsSent.at.toLocaleTimeString('en-CA', { hour: '2-digit', minute: '2-digit' })}
                  </span>
                </div>
                {smsSent.result.raw.status === 'failed' && smsSent.result.raw.detail && (
                  <p className="text-[10.5px] leading-snug text-danger">{smsSent.result.raw.detail}</p>
                )}
                <SmsPreviewBubble text={smsSent.result.message} />
              </div>
            )}
          </div>
        </div>

        {/* primary footer CTAs — shrink-0 keeps them pinned at the bottom of
            the h-full column while the body above scrolls internally */}
        <div className="flex shrink-0 items-center gap-2.5 border-t border-hairline px-5 py-3.5">
          <button
            type="button"
            onClick={() => onOpenWorkspace(bed, 'guided')}
            className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-[8px] bg-[#0F766E] px-3.5 py-2.5 text-[12.5px] font-semibold text-white transition-colors duration-150 ease-out hover:bg-[#115E59]"
          >
            Open Guided Analysis
            <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <path d="M5 12h14" />
              <path d="m12 5 7 7-7 7" />
            </svg>
          </button>
          <button
            type="button"
            onClick={() => onOpenWorkspace(bed, 'workstation')}
            className="rounded-[8px] border border-hairline bg-white px-3.5 py-2.5 text-[12.5px] font-medium text-ink-60 transition-colors duration-150 ease-out hover:border-teal-border hover:text-teal"
          >
            Workstation
          </button>
        </div>
      </aside>
    </div>
  );
}
