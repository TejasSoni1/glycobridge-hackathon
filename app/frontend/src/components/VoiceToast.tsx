import { useEffect } from 'react';

// ---------------------------------------------------------------------------
// VoiceToast — L7/L10 calm ink toast with a single teal edge, fired after a
// voice or typed command executes: exact transcript, the routed action
// ledger, and the Cohere model chain. Ink surface + teal 3px edge only —
// no colored fields, ≤2.5s life, quiet fade-slide (no bounce).
// ---------------------------------------------------------------------------

export interface VoiceToastData {
  key: number;
  transcript: string;
  models: string[];
  actionSummaries: string[];
  mode: 'live' | 'demo';
}

/** Mono measurement voice — every model id / meta line (L6). */
const MONO = "[font-family:'IBM_Plex_Mono',ui-monospace,monospace] tabular-nums";

export default function VoiceToast({ toast, onDismiss }: { toast: VoiceToastData; onDismiss: () => void }) {
  useEffect(() => {
    const t = window.setTimeout(onDismiss, 2500);
    return () => window.clearTimeout(t);
  }, [toast.key, onDismiss]);

  return (
    <div
      role="status"
      aria-live="polite"
      className="glyco-toast-in fixed bottom-6 right-6 z-50 w-[340px] max-w-[calc(100vw-2rem)] rounded-[12px] border-l-[3px] border-[#0F766E] bg-[#141413] p-3.5 text-white [box-shadow:0_8px_24px_rgba(20,20,19,0.10)]"
    >
      <div className="flex items-start justify-between gap-2">
        <span className="text-[12px] font-semibold tracking-[0.02em]">Command routed</span>
        <button
          type="button"
          onClick={onDismiss}
          aria-label="Dismiss voice command toast"
          className="shrink-0 rounded-md p-0.5 text-white/60 transition-colors duration-150 hover:text-white"
        >
          <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden>
            <path d="M18 6 6 18M6 6l12 12" />
          </svg>
        </button>
      </div>

      <p className="mt-1.5 text-[12.5px] leading-[1.55] text-white/90">
        <span className="text-white/50" aria-hidden>
          “
        </span>
        {toast.transcript}
        <span className="text-white/50" aria-hidden>
          ”
        </span>
      </p>

      {toast.actionSummaries.length > 0 && (
        <ul className="mt-2 flex flex-col gap-1 border-t border-white/15 pt-2">
          {toast.actionSummaries.map((s, i) => (
            <li key={i} className="flex items-start gap-1.5 text-[11.5px] font-medium leading-[1.5] text-[#B9DBD6]">
              <span aria-hidden className="mt-[6px] h-1 w-1 shrink-0 rounded-full bg-[#0F766E]" />
              {s}
            </li>
          ))}
        </ul>
      )}

      <div className={`mt-2 flex flex-wrap items-center gap-x-1 gap-y-0.5 ${MONO} text-[10px] uppercase tracking-[0.08em] text-white/60`}>
        {toast.models.map((m, i) => (
          <span key={m} className="inline-flex items-center gap-1">
            {i > 0 && <span aria-hidden>→</span>}
            <span>{m}</span>
          </span>
        ))}
      </div>

      <div className={`mt-1 ${MONO} text-[9.5px] uppercase tracking-[0.08em] text-white/50`}>
        {toast.mode === 'live' ? 'Live Cohere routing' : 'Demo snapshot · local routing'}
      </div>
    </div>
  );
}
