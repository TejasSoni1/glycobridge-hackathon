import { useEffect, useMemo, useRef, useState } from 'react';
import type { SmsAlertRequest, SmsAlertResult, WardBed } from '../types';
import { api, normalizePhoneE164 } from '../lib/api';
import { bedView, RISK_TIER_STYLE } from './WardFloorPlan';
import type { BedView } from './WardFloorPlan';

// ---------------------------------------------------------------------------
// SmsAlertModal — the physician pager. Pages the on-call physician for any
// Critical/Severe bed (or whatever bed opened it), shows the live delivery
// provider (TWILIO LIVE / NTFY PUSH / TEXTBELT LIVE / DEMO SIMULATED — or the
// honest vermilion FAILED pill with the carrier error when a live send fails),
// an iOS-style preview of the message body, and the recent-alert history from
// api.smsHistory(). Patients are synthetic — zero PHI.
//
// This module also owns the SMS primitives reused by BedFlyoutPanel's inline
// escalation box (same wave, single source of truth):
//   loadDoctorPhone / saveDoctorPhone — localStorage 'suraksha.doctor-phone'
//   buildSmsPreview         — pre-send preview, byte-identical to the local
//                             demo composer so Demo mode is exactly honest
//   sendSmsAlertGuarded     — api.sendSmsAlert wrapper, honestly stamped
//   ProviderBadge           — delivery provider chip
//   SmsPreviewBubble        — iOS-style bubble of the exact sent text
// ---------------------------------------------------------------------------

export const DOCTOR_PHONE_KEY = 'suraksha.doctor-phone';
/** Clean demo-day default — a real-looking Toronto number (not a 555 stub),
 *  pre-formatted E.164 (no dashes/spaces) so Twilio never has to guess. */
export const DEFAULT_DOCTOR_PHONE = '+16472850749';

export function loadDoctorPhone(): string {
  try {
    return localStorage.getItem(DOCTOR_PHONE_KEY) || DEFAULT_DOCTOR_PHONE;
  } catch {
    return DEFAULT_DOCTOR_PHONE;
  }
}

export function saveDoctorPhone(phone: string): void {
  try {
    localStorage.setItem(DOCTOR_PHONE_KEY, phone);
  } catch {
    // storage unavailable — session-only phone
  }
}

export type SmsProvider = SmsAlertResult['provider']; // 'twilio' | 'ntfy' | 'textbelt' | 'simulated'

/**
 * The pre-send preview — mirrors the backend's zero-PHI demo composer (the
 * `simulateSmsAlert` template in lib/api.ts) byte-for-byte, so in Demo
 * Snapshot mode what you preview is exactly what "sends". Live, the backend
 * composes the final body; after a send the exact `result.body` is shown.
 * The 0–100 Suraksha Risk Index is the headline; the calibrated 72h
 * probability rides along as its statistical backing (never a bare `15%`).
 */
export function buildSmsPreview(view: BedView): string {
  const who = view.name !== 'Unassigned' ? `${view.name}${view.ageSex ? ` · ${view.ageSex}` : ''}` : view.code;
  return `[SURAKSHA ${view.tier.toUpperCase()}] Ward ${view.ward} Rm ${view.code} (${who}): Risk Score ${view.score}/100 (${(view.p01 * 100).toFixed(1)}% 72h prob) | Cadence: ${view.poc}. Review basal insulin & hold sick-day agents in Suraksha.`;
}

// --------------------------- API seam --------------------------------------

export interface NormalizedSmsResult {
  provider: SmsProvider;
  message: string; // exact body sent (result.body)
  raw: SmsAlertResult;
  live: boolean; // actually delivered by a live provider
}

/**
 * Send through api.sendSmsAlert (Twilio / ntfy / Textbelt live, simulated
 * offline) and normalize to a badge-friendly shape. The phone is normalized
 * to E.164 before the request so a live provider never receives dashes or
 * spaces. `live` is true only when the backend actually delivered
 * (status 'sent'); a backend 'failed' result (HTTP 502 carrier error) keeps
 * live:false and flows through raw so the UI can show the honest FAILED
 * badge with the carrier's detail string. The catch-path local simulation
 * stays as the last resort only.
 */
export async function sendSmsAlertGuarded(view: BedView, phone: string): Promise<NormalizedSmsResult> {
  const request: SmsAlertRequest = {
    to_phone: normalizePhoneE164(phone),
    bed_id: view.code,
    room: view.room,
    ward: view.ward,
    case_id: view.caseId,
    patient_label: view.name !== 'Unassigned' ? `${view.name}${view.ageSex ? ` · ${view.ageSex}` : ''}` : view.code,
    probability_72h: view.p01,
    poc_interval: view.poc,
  };
  try {
    const { data, mode } = await api.sendSmsAlert(request);
    return {
      provider: data.provider ?? 'simulated',
      message: data.body ?? buildSmsPreview(view),
      raw: data,
      live: mode === 'live' && data.status === 'sent',
    };
  } catch {
    // Hard failure path (route missing entirely) — honest local simulation.
    const body = buildSmsPreview(view);
    return {
      provider: 'simulated',
      message: body,
      raw: {
        status: 'simulated',
        provider: 'simulated',
        message_id: `sim-local-${Date.now().toString(36)}`,
        to_phone: normalizePhoneE164(phone),
        body,
        sent_at: new Date().toISOString(),
        detail: 'SMS route unavailable — simulated locally; nothing was sent.',
      },
      live: false,
    };
  }
}

interface SmsHistoryItem {
  message: string;
  when: string;
  provider: SmsProvider;
  to: string;
  status: string;
  detail: string;
}

async function fetchSmsHistory(): Promise<SmsHistoryItem[]> {
  try {
    const { data } = await api.smsHistory();
    return (Array.isArray(data) ? data : []).slice(0, 12).map((it) => ({
      message: it.body ?? '',
      when: it.sent_at ?? '',
      provider: it.provider ?? 'simulated',
      to: it.to_phone ?? '',
      status: it.status ?? '',
      detail: it.detail ?? '',
    }));
  } catch {
    return [];
  }
}

// ------------------------------ shared bits --------------------------------

const PROVIDER_META: Record<SmsProvider, { label: string; live: boolean }> = {
  twilio: { label: 'TWILIO LIVE', live: true },
  textbelt: { label: 'TEXTBELT LIVE', live: true },
  ntfy: { label: 'NTFY PUSH', live: true },
  simulated: { label: 'DEMO SIMULATED', live: false },
};

export function ProviderBadge({ provider, status }: { provider: SmsProvider; status?: string }) {
  // A failed delivery is never the provider's "LIVE" label — the honest
  // vermilion FAILED pill replaces it in the status area and history rows.
  if (status === 'failed') {
    return (
      <span className="whisper inline-flex items-center gap-1.5 rounded-full border border-danger/50 bg-danger-tint px-2 py-0.5 text-danger">
        <span className="h-1.5 w-1.5 rounded-full bg-danger" aria-hidden />
        FAILED
      </span>
    );
  }
  const meta = PROVIDER_META[provider] ?? PROVIDER_META.simulated;
  return (
    <span
      className={`whisper inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 ${
        meta.live ? 'border-teal-border bg-teal-tint text-teal' : 'border-hairline bg-canvas text-ink-60'
      }`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${meta.live ? 'bg-teal' : 'bg-ink-35'}`} aria-hidden />
      {meta.label}
    </span>
  );
}

/** iOS-style notification bubble showing the exact SMS text. */
export function SmsPreviewBubble({ text, quiet = false }: { text: string; quiet?: boolean }) {
  return (
    <div className="rounded-[14px] border border-hairline bg-canvas p-2.5">
      <div className="mx-auto max-w-[300px] rounded-[16px] bg-[#E9E9EB] px-3 py-2 shadow-quiet">
        <div className="whisper mb-0.5 !text-[8.5px] text-ink-60">Suraksha · now</div>
        <p className="text-[12px] leading-snug text-ink">{text}</p>
      </div>
      {quiet && <div className="whisper mt-1.5 text-center !text-[8.5px]">Zero-PHI preview</div>}
    </div>
  );
}

// ============================================================================
// Modal
// ============================================================================

export interface SmsAlertModalProps {
  open: boolean;
  onClose: () => void;
  initialBed?: WardBed | null;
  criticalBeds: WardBed[];
  onSmsSent?: (bedId: string, result: SmsAlertResult) => void;
}

export default function SmsAlertModal({ open, onClose, initialBed, criticalBeds, onSmsSent }: SmsAlertModalProps) {
  const candidates = useMemo(
    () =>
      (Array.isArray(criticalBeds) ? criticalBeds : [])
        .map((bed) => ({ bed, view: bedView(bed) }))
        .sort((a, b) => b.view.score - a.view.score),
    [criticalBeds],
  );

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [phone, setPhone] = useState<string>(loadDoctorPhone);
  const [busy, setBusy] = useState(false);
  const [lastSent, setLastSent] = useState<{ view: BedView; result: NormalizedSmsResult } | null>(null);
  const [showHistory, setShowHistory] = useState(false);
  const [history, setHistory] = useState<SmsHistoryItem[] | null>(null);
  const panelRef = useRef<HTMLDivElement>(null);

  // Reset selection when the modal opens (honor the bed that opened it).
  useEffect(() => {
    if (!open) return;
    setLastSent(null);
    setShowHistory(false);
    const initial = initialBed ? bedView(initialBed) : null;
    setSelectedId(initial?.id ?? candidates[0]?.view.id ?? null);
    const t = setTimeout(() => panelRef.current?.focus(), 30);
    return () => clearTimeout(t);
    // Candidates arrive async — reselect on open/initialBed transitions only.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, initialBed]);

  // Esc-to-close.
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const selected = candidates.find((c) => c.view.id === selectedId) ?? candidates[0] ?? null;

  const send = async () => {
    if (!selected || busy) return;
    saveDoctorPhone(phone);
    setBusy(true);
    const result = await sendSmsAlertGuarded(selected.view, phone);
    setBusy(false);
    setLastSent({ view: selected.view, result });
    onSmsSent?.(selected.view.id, result.raw);
  };

  const toggleHistory = async () => {
    const next = !showHistory;
    setShowHistory(next);
    if (next && history === null) setHistory(await fetchSmsHistory());
  };

  if (!open) return null;

  const previewText = selected
    ? lastSent && lastSent.view.id === selected.view.id
      ? lastSent.result.message
      : buildSmsPreview(selected.view)
    : '';

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4" role="presentation">
      {/* backdrop */}
      <button
        type="button"
        aria-label="Close SMS pager"
        onClick={onClose}
        className="absolute inset-0 cursor-default bg-ink/30 backdrop-blur-[2px]"
      />
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-label="Page on-call physician"
        tabIndex={-1}
        className="glyco-pop-in relative w-full max-w-md rounded-card border border-hairline bg-surface shadow-overlay outline-none"
      >
        {/* header */}
        <div className="flex items-start justify-between gap-3 border-b border-hairline px-5 pb-3 pt-4">
          <div>
            <div className="kicker">SMS Escalation · Synthetic cohort · Zero PHI</div>
            <h2 className="mt-0.5 font-display text-[18px] font-semibold leading-tight text-ink">Page On-Call Physician</h2>
          </div>
          <div className="flex items-center gap-2">
            {lastSent && (
              <ProviderBadge provider={lastSent.result.provider} status={lastSent.result.raw.status} />
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close"
              className="rounded-full p-1.5 text-ink-60 transition-colors duration-150 hover:bg-canvas hover:text-ink"
            >
              <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" aria-hidden>
                <path d="M18 6 6 18M6 6l12 12" />
              </svg>
            </button>
          </div>
        </div>

        <div className="max-h-[70vh] overflow-y-auto px-5 py-4">
          {/* bed picker — calibrated action line: page at ≥8% (Severe + Critical) */}
          <div className="whisper mb-1.5">Critical &amp; severe beds · action threshold ≥8%</div>
          {candidates.length === 0 ? (
            <p className="rounded-[8px] border border-hairline bg-canvas px-3 py-2.5 text-[12.5px] text-ink-60">
              No critical or severe beds right now — the ward is calm.
            </p>
          ) : (
            <div role="radiogroup" aria-label="Bed to page about" className="space-y-1.5">
              {candidates.map(({ view }) => {
                const style = RISK_TIER_STYLE[view.tier];
                const active = selected?.view.id === view.id;
                return (
                  <button
                    key={view.id}
                    type="button"
                    role="radio"
                    aria-checked={active}
                    onClick={() => setSelectedId(view.id)}
                    className={`flex w-full items-center gap-3 rounded-[10px] border px-3 py-2 text-left transition-colors duration-150 ease-out motion-reduce:transition-none ${
                      active ? 'border-ink bg-canvas' : 'border-hairline bg-surface hover:border-ink-35'
                    }`}
                  >
                    <span className="h-2 w-2 shrink-0 rounded-full" style={{ background: style.dot }} aria-hidden />
                    <span className="font-mono text-[11.5px] font-semibold uppercase tracking-wide text-ink">{view.code}</span>
                    <span className="min-w-0 flex-1 truncate text-[12px] text-ink-60">{view.name}</span>
                    {/* Score-first (P0): the 0–100 index leads, the calibrated
                        probability backs it in the native tooltip. */}
                    <span
                      className="font-mono text-[12px] font-semibold tabular-nums"
                      style={{ color: style.stroke }}
                      title={`Score ${view.score}/100 · ${view.pct.toFixed(1)}% calibrated 72h prob`}
                    >
                      {view.score}
                      <span className="text-[10px] font-medium text-ink-60">/100</span>
                    </span>
                  </button>
                );
              })}
            </div>
          )}

          {/* phone */}
          <div className="mt-4">
            <label className="block">
              <span className="whisper mb-1 block">On-call phone</span>
              <input
                type="tel"
                value={phone}
                onChange={(e) => setPhone(e.target.value)}
                placeholder={DEFAULT_DOCTOR_PHONE}
                className="w-full rounded-[8px] border border-hairline bg-surface px-3 py-2 font-mono text-[12.5px] tabular-nums text-ink outline-none transition-colors duration-150 placeholder:text-ink-35 focus:border-teal"
              />
            </label>
          </div>

          {/* exact message preview */}
          {selected && (
            <div className="mt-3.5">
              <div className="whisper mb-1.5">
                {lastSent && lastSent.view.id === selected.view.id ? 'Sent message — exact body' : 'Message preview'}
              </div>
              <SmsPreviewBubble text={previewText} quiet />
            </div>
          )}

          {/* send result line */}
          {lastSent && (
            <div role="status" className="glyco-pop-in mt-3 space-y-1.5 text-[12px] text-ink-60">
              <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                {lastSent.result.raw.status === 'failed' ? (
                  <svg viewBox="0 0 24 24" className="h-3.5 w-3.5 text-danger" fill="none" stroke="currentColor" strokeWidth={2.4} strokeLinecap="round" aria-hidden>
                    <circle cx="12" cy="12" r="9" />
                    <path d="M12 8v4M12 16h.01" />
                  </svg>
                ) : (
                  <svg viewBox="0 0 24 24" className="h-3.5 w-3.5 text-teal" fill="none" stroke="currentColor" strokeWidth={2.4} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                    <path d="M20 6 9 17l-5-5" />
                  </svg>
                )}
                <span>
                  {lastSent.result.raw.status === 'failed' ? 'Failed' : lastSent.result.live ? 'Delivered' : 'Simulated'} to{' '}
                  <span className="font-mono tabular-nums">{lastSent.result.raw.to_phone || phone}</span> · {lastSent.view.code}
                </span>
                {lastSent.result.raw.sent_at && (
                  <span className="font-mono text-[10px] tabular-nums text-ink-35">
                    {new Date(lastSent.result.raw.sent_at).toLocaleTimeString('en-CA', { hour: '2-digit', minute: '2-digit' })}
                  </span>
                )}
              </div>
              {/* A confirmed live Twilio send shows the badge + the Twilio SID. */}
              {lastSent.result.raw.status === 'sent' && lastSent.result.raw.provider === 'twilio' && (
                <div className="flex flex-wrap items-center gap-2">
                  <ProviderBadge provider="twilio" />
                  {lastSent.result.raw.detail && (
                    <span className="font-mono text-[10px] tabular-nums text-ink-60">{lastSent.result.raw.detail}</span>
                  )}
                </div>
              )}
              {/* A failed send shows the carrier's exact error, never "simulated". */}
              {lastSent.result.raw.status === 'failed' && lastSent.result.raw.detail && (
                <p className="text-[11px] leading-snug text-danger">{lastSent.result.raw.detail}</p>
              )}
            </div>
          )}

          {/* recent history */}
          <div className="mt-4 border-t border-hairline pt-3">
            <button
              type="button"
              onClick={toggleHistory}
              aria-expanded={showHistory}
              className="inline-flex items-center gap-1.5 text-[12px] font-semibold text-ink-60 transition-colors duration-150 hover:text-ink"
            >
              <svg
                viewBox="0 0 24 24"
                className={`h-3 w-3 transition-transform duration-150 ${showHistory ? 'rotate-90' : ''}`}
                fill="none"
                stroke="currentColor"
                strokeWidth={2.2}
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden
              >
                <path d="m9 18 6-6-6-6" />
              </svg>
              Recent alerts
            </button>
            {showHistory && (
              <div className="glyco-pop-in mt-2 space-y-1.5">
                {history === null ? (
                  <div aria-hidden className="glyco-shimmer h-8 w-full" />
                ) : history.length === 0 ? (
                  <p className="text-[11.5px] text-ink-60">No alerts sent this session.</p>
                ) : (
                  history.map((h, i) => (
                    <div key={i} className="rounded-[8px] border border-hairline bg-canvas px-2.5 py-1.5">
                      <div className="flex items-center justify-between gap-2">
                        {h.status === 'failed' ? (
                          // Honest vermilion pill — never the provider's LIVE label.
                          <span className="whisper inline-flex items-center gap-1.5 rounded-full border border-danger/50 bg-danger-tint px-2 py-0.5 !text-[8.5px] text-danger">
                            <span className="h-1 w-1 rounded-full bg-danger" aria-hidden />
                            FAILED
                          </span>
                        ) : (
                          <span className="whisper !text-[8.5px]">{PROVIDER_META[h.provider]?.label ?? h.provider}</span>
                        )}
                        <span className="font-mono text-[9.5px] tabular-nums text-ink-35">
                          {h.to}
                          {h.to && h.when ? ' · ' : ''}
                          {h.when && !Number.isNaN(Date.parse(h.when))
                            ? new Date(h.when).toLocaleTimeString('en-CA', { hour: '2-digit', minute: '2-digit' })
                            : h.when}
                        </span>
                      </div>
                      {h.message && <p className="mt-0.5 line-clamp-2 text-[11px] leading-snug text-ink-60">{h.message}</p>}
                      {h.status === 'failed' && h.detail && (
                        <p className="mt-0.5 line-clamp-2 text-[10.5px] leading-snug text-danger">{h.detail}</p>
                      )}
                    </div>
                  ))
                )}
              </div>
            )}
          </div>
        </div>

        {/* actions */}
        <div className="flex items-center gap-2.5 border-t border-hairline px-5 py-3.5">
          <button
            type="button"
            onClick={onClose}
            className="rounded-[8px] border border-hairline bg-white px-3.5 py-2 text-[12.5px] font-medium text-ink-60 transition-colors duration-150 ease-out hover:border-teal-border hover:text-teal"
          >
            Cancel
          </button>
          <button
            type="button"
            onClick={send}
            disabled={!selected || busy || !phone.trim()}
            className="inline-flex flex-1 items-center justify-center gap-2 rounded-[8px] bg-[#0F766E] px-3.5 py-2 text-[12.5px] font-semibold text-white transition-colors duration-150 ease-out hover:bg-[#115E59] disabled:cursor-not-allowed disabled:opacity-50"
          >
            {busy ? (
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
            {busy ? 'Sending…' : 'Send SMS Alert'}
          </button>
        </div>
      </div>
    </div>
  );
}
