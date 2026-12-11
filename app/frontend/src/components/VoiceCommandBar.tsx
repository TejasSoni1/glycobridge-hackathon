import { useCallback, useEffect, useRef, useState } from 'react';
import type { VoiceAction, VoiceCommandResult } from '../types';
import { api } from '../lib/api';
import { VOICE_PRESETS } from '../lib/voice';

// ---------------------------------------------------------------------------
// VoiceCommandBar — the ⌘K Action Bar (§5.5). An edge-docked command sheet:
// type, speak, or tap a bedside preset; the routed plan renders as a short
// ink action ledger with the Cohere model chain in whisper mono before the
// sheet folds itself away. Actions flow up through onExecute — the shell
// owns application and act routing (§6.4).
// ---------------------------------------------------------------------------

const NUM_BARS = 7;
const MONO = "[font-family:'IBM_Plex_Mono',ui-monospace,monospace] tabular-nums";
const FOCUS_RING =
  'focus-visible:outline-none focus-visible:ring-[1.5px] focus-visible:ring-[#0F766E] focus-visible:ring-offset-2 focus-visible:ring-offset-[#FAF9F6]';

/** Live analyser-driven bars while recording; calm static marks when idle. */
function AudioBars({ level, recording }: { level: number; recording: boolean }) {
  return (
    <svg viewBox={`0 0 20 12`} className="h-3.5 w-5 overflow-visible" aria-hidden>
      {Array.from({ length: NUM_BARS }).map((_, i) => {
        const phase = i / (NUM_BARS - 1);
        const centerBias = 1 - Math.abs(phase - 0.5) * 0.9;
        const idle = 0.3 + 0.2 * Math.abs(Math.sin((i + 1) * 1.7));
        const h = 1.6 + 10 * (recording ? Math.max(0.06, level) * centerBias * (0.7 + 0.3 * Math.abs(Math.sin(i * 2.3))) : idle * 0.4);
        return (
          <rect
            key={i}
            x={i * 2.7 + 0.6}
            y={6 - h / 2}
            width={1.6}
            height={Math.max(1.6, h)}
            rx={0.8}
            fill="currentColor"
            className={recording ? 'transition-[y,height] duration-100 ease-out motion-reduce:transition-none' : undefined}
          />
        );
      })}
    </svg>
  );
}

/** Routed plan as a short ink ledger — "toggle hold_metformin → on". */
function actionLedgerLine(a: VoiceAction): string {
  switch (a.type) {
    case 'toggle_lever':
      return `toggle ${a.lever} → ${a.value ? 'on' : 'off'}`;
    case 'set_glargine':
      return `set glargine → ${a.units} U`;
    case 'rerank_drivers':
      return `rerank_drivers → ${a.lens}${a.query ? ` · "${a.query}"` : ''}`;
    case 'show_discharge':
      return `show_discharge → ${a.language}`;
    case 'ask_clinical':
      return `ask_clinical → "${a.question.length > 48 ? a.question.slice(0, 45) + '…' : a.question}"`;
  }
}

function MicIcon() {
  return (
    <svg viewBox="0 0 24 24" style={{ height: 16, width: 16 }} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <rect x="9" y="3" width="6" height="11" rx="3" />
      <path d="M5 11a7 7 0 0 0 14 0" />
      <path d="M12 18v3" />
    </svg>
  );
}

export default function VoiceCommandBar({
  caseId,
  onExecute,
}: {
  caseId: string;
  onExecute: (result: VoiceCommandResult) => void;
}) {
  const [open, setOpen] = useState(false);
  const [recording, setRecording] = useState(false);
  const [working, setWorking] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [typed, setTyped] = useState('');
  const [level, setLevel] = useState(0);
  const [result, setResult] = useState<VoiceCommandResult | null>(null);

  const boxRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const rafRef = useRef(0);
  const cancelledRef = useRef(false);
  const closeTimerRef = useRef(0);

  const teardownAudio = useCallback(() => {
    cancelAnimationFrame(rafRef.current);
    recorderRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    void audioCtxRef.current?.close().catch(() => undefined);
    audioCtxRef.current = null;
    setLevel(0);
  }, []);

  // Never leak the mic stream — stop capture on unmount.
  useEffect(() => {
    cancelledRef.current = false;
    return () => {
      cancelledRef.current = true;
      window.clearTimeout(closeTimerRef.current);
      const rec = recorderRef.current;
      if (rec && rec.state === 'recording') rec.stop();
      teardownAudio();
    };
  }, [teardownAudio]);

  // Esc + outside click close the sheet.
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setOpen(false);
    };
    const onDown = (e: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setOpen(false);
    };
    window.addEventListener('keydown', onKey);
    window.addEventListener('mousedown', onDown);
    return () => {
      window.removeEventListener('keydown', onKey);
      window.removeEventListener('mousedown', onDown);
    };
  }, [open]);

  // ⌘K opens the Action Bar from anywhere.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setOpen(true);
        window.setTimeout(() => inputRef.current?.focus(), 30);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  // The routed result holds for a beat, then the sheet folds itself away.
  useEffect(() => {
    if (!result) return;
    closeTimerRef.current = window.setTimeout(() => {
      setOpen(false);
      setResult(null);
    }, 1600);
    return () => window.clearTimeout(closeTimerRef.current);
  }, [result]);

  /** Transcript → intent routing → dispatch onto the live workstation. */
  const runCommand = useCallback(
    async (transcript: string, micUsed: boolean, presetId?: string) => {
      const text = transcript.trim();
      if (!text || working) return;
      setWorking(true);
      setNotice(null);
      setResult(null);
      try {
        const res = await api.voiceCommand(text, caseId, presetId);
        if (cancelledRef.current) return;
        const models = micUsed
          ? ['cohere-transcribe-03-2026', ...res.data.models.filter((m) => !m.includes('transcribe'))]
          : res.data.models;
        const routed = { ...res.data, models };
        onExecute(routed);
        setResult(routed);
        setTyped('');
      } catch {
        if (!cancelledRef.current) setNotice('Command routing failed — try again.');
      } finally {
        if (!cancelledRef.current) setWorking(false);
      }
    },
    [caseId, onExecute, working],
  );

  const startRecording = useCallback(async () => {
    setNotice(null);
    setResult(null);
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setNotice('Microphone unavailable — type a command or use a preset instead.');
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      streamRef.current = stream;
      const mimeType = MediaRecorder.isTypeSupported('audio/webm') ? 'audio/webm' : '';
      const rec = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      const chunks: Blob[] = [];
      rec.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) chunks.push(e.data);
      };
      rec.onstop = async () => {
        teardownAudio();
        setRecording(false);
        if (chunks.length === 0) return;
        setWorking(true);
        try {
          const tr = await api.transcribeAudio(new Blob(chunks, { type: mimeType || 'audio/webm' }), 'en');
          if (cancelledRef.current) return;
          setWorking(false);
          await runCommand(tr.data.text, true);
        } catch {
          if (!cancelledRef.current) {
            setWorking(false);
            setNotice('Transcription unavailable — type the command instead.');
          }
        }
      };
      // Live waveform: AnalyserNode RMS → gentle bar heights.
      const AudioCtx = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (AudioCtx) {
        const ctx = new AudioCtx();
        audioCtxRef.current = ctx;
        const src = ctx.createMediaStreamSource(stream);
        const analyser = ctx.createAnalyser();
        analyser.fftSize = 256;
        src.connect(analyser);
        const data = new Uint8Array(analyser.frequencyBinCount);
        let last = 0;
        const loop = (now: number) => {
          rafRef.current = requestAnimationFrame(loop);
          if (now - last < 90) return; // ~11fps — subtle, cheap
          last = now;
          analyser.getByteFrequencyData(data);
          let sum = 0;
          for (let i = 0; i < data.length; i++) sum += data[i];
          setLevel(Math.min(1, sum / data.length / 96));
        };
        rafRef.current = requestAnimationFrame(loop);
      }
      rec.start();
      recorderRef.current = rec;
      setRecording(true);
    } catch {
      teardownAudio();
      setRecording(false);
      setNotice('Microphone unavailable — type a command or use a preset instead.');
    }
  }, [runCommand, teardownAudio]);

  const stopRecording = useCallback(() => {
    const rec = recorderRef.current;
    if (rec && rec.state === 'recording') rec.stop();
  }, []);

  return (
    <div className="relative" ref={boxRef}>
      {/* ⌘K command pill — the one visible affordance */}
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-haspopup="dialog"
        aria-expanded={open}
        title="Command bar (⌘K)"
        className={`inline-flex items-center gap-2 whitespace-nowrap rounded-[8px] border px-2.5 py-1.5 text-[12.5px] font-semibold transition-colors duration-150 ease-out motion-reduce:transition-none ${
          recording
            ? 'border-[#0F766E] bg-[#0F766E] text-white'
            : 'border-[#E5E2DC] bg-white text-[#141413] hover:border-[#B9DBD6] hover:text-[#0F766E]'
        } ${FOCUS_RING}`}
      >
        {recording ? (
          <span className="text-white">
            <AudioBars level={level} recording />
          </span>
        ) : (
          <span className={`${MONO} text-[11px] text-[#57534E]`} aria-hidden>
            ⌘K
          </span>
        )}
        Command
      </button>

      {open && (
        <div
          role="dialog"
          aria-label="Command action bar"
          className="glyco-pop-in fixed left-1/2 top-6 z-50 w-[min(480px,calc(100vw-2rem))] -translate-x-1/2 rounded-[12px] border border-[#E5E2DC] bg-white p-4 [box-shadow:0_8px_24px_rgba(20,20,19,0.10)] motion-reduce:animate-none"
        >
          <div className="flex items-start justify-between gap-2">
            <div>
              <div className="text-[12.5px] font-semibold text-[#141413]">Action Bar</div>
              <div className="mt-0.5 text-[10.5px] text-[#57534E]">Speak, type, or tap a preset — actions apply live.</div>
            </div>
            <button
              type="button"
              onClick={() => setOpen(false)}
              aria-label="Close command bar"
              className={`rounded-md p-0.5 text-[#57534E] transition-colors duration-150 ease-out hover:text-[#141413] ${FOCUS_RING}`}
            >
              <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden>
                <path d="M18 6 6 18M6 6l12 12" />
              </svg>
            </button>
          </div>

          {result ? (
            /* The routed plan — mono transcript, ink action ledger, model chain */
            <div className="mt-3 border-t border-[#E5E2DC] pt-3">
              <p className={`${MONO} text-[12px] leading-[1.6] text-[#141413]`}>“{result.transcript}”</p>
              {result.actions.length > 0 && (
                <ul className="mt-2 space-y-1">
                  {result.actions.map((a, i) => (
                    <li key={i} className={`${MONO} flex items-start gap-1.5 text-[11.5px] leading-[1.5] text-[#57534E]`}>
                      <span aria-hidden className="mt-[6px] h-1 w-1 shrink-0 rounded-full bg-[#0F766E]" />
                      {actionLedgerLine(a)}
                    </li>
                  ))}
                </ul>
              )}
              <div className={`mt-2 flex flex-wrap items-center gap-x-1 gap-y-0.5 border-t border-[#E5E2DC] pt-2 text-[10px] uppercase tracking-[0.08em] text-[#57534E] ${MONO}`}>
                {result.models.map((m, i) => (
                  <span key={m} className="inline-flex items-center gap-1">
                    {i > 0 && <span aria-hidden>→</span>}
                    <span>{m}</span>
                  </span>
                ))}
                <span className="ml-auto normal-case tracking-normal">{result.mode === 'live' ? result.source ?? 'live' : 'demo snapshot'}</span>
              </div>
            </div>
          ) : (
            <>
              {/* Typed command */}
              <form
                className="mt-3 flex items-center gap-2"
                onSubmit={(e) => {
                  e.preventDefault();
                  void runCommand(typed, false);
                }}
              >
                <input
                  ref={inputRef}
                  type="text"
                  value={typed}
                  onChange={(e) => setTyped(e.target.value)}
                  placeholder="Type a bedside command…"
                  aria-label="Type a bedside command"
                  className={`min-w-0 flex-1 rounded-[8px] border border-[#E5E2DC] bg-white px-2.5 py-1.5 text-[12.5px] text-[#141413] transition-colors duration-150 ease-out placeholder:text-[#A8A29E] focus:border-[#0F766E] focus:outline-none ${MONO}`}
                />
                <button
                  type="submit"
                  disabled={working || typed.trim().length === 0}
                  className={`shrink-0 rounded-[8px] bg-[#0F766E] px-2.5 py-1.5 text-[12px] font-semibold text-white transition-colors duration-150 ease-out motion-reduce:transition-none hover:bg-[#115E59] disabled:cursor-not-allowed disabled:opacity-40 ${FOCUS_RING}`}
                >
                  {working ? 'Routing…' : 'Run'}
                </button>
              </form>

              {/* Live mic */}
              <div className="mt-2.5 flex items-center gap-3 rounded-[8px] border border-[#E5E2DC] bg-[#FAF9F6] px-3 py-2.5">
                <button
                  type="button"
                  onClick={recording ? stopRecording : () => void startRecording()}
                  disabled={working}
                  aria-pressed={recording}
                  aria-label={recording ? 'Stop recording' : 'Start recording'}
                  className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-full transition-colors duration-150 ease-out motion-reduce:transition-none disabled:cursor-not-allowed disabled:opacity-50 ${
                    recording ? 'bg-[#B91C1C] text-white' : 'bg-[#0F766E] text-white hover:bg-[#115E59]'
                  } ${FOCUS_RING}`}
                >
                  {recording ? <span className="h-2.5 w-2.5 rounded-[3px] bg-white" aria-hidden /> : <MicIcon />}
                </button>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2">
                    <span className={`text-[#0F766E] ${recording ? '' : 'opacity-60'}`}>
                      <AudioBars level={level} recording={recording} />
                    </span>
                    <span className="text-[12px] font-medium text-[#57534E]">
                      {recording ? 'Listening — tap to stop' : working ? 'Routing command…' : 'Tap and speak a bedside order'}
                    </span>
                  </div>
                  <div className={`mt-1 text-[10px] uppercase tracking-[0.08em] text-[#57534E] ${MONO}`}>cohere-transcribe-03-2026</div>
                </div>
              </div>

              {/* Bedside presets — a quiet 2×2 grid */}
              <div className="mt-2.5">
                <div className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#57534E]">Bedside presets</div>
                <div className="mt-1.5 grid grid-cols-2 gap-1.5">
                  {VOICE_PRESETS.map((p) => (
                    <button
                      key={p.preset_id}
                      type="button"
                      title={p.command}
                      disabled={working}
                      onClick={() => void runCommand(p.command, false, p.preset_id)}
                      className={`rounded-[8px] border border-[#E5E2DC] bg-white px-2.5 py-1.5 text-left text-[11.5px] font-medium text-[#57534E] transition-colors duration-150 ease-out motion-reduce:transition-none hover:border-[#B9DBD6] hover:text-[#0F766E] disabled:cursor-not-allowed disabled:opacity-40 ${FOCUS_RING}`}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>

              {notice && (
                <div className="mt-2 flex items-center justify-between gap-3 text-[11.5px] text-[#141413]">
                  <span>{notice}</span>
                  <button
                    type="button"
                    onClick={() => setNotice(null)}
                    className="text-[11.5px] font-semibold text-[#0F766E] underline underline-offset-2 transition-colors duration-150 ease-out hover:text-[#115E59]"
                  >
                    Retry
                  </button>
                </div>
              )}
            </>
          )}

          <div className={`mt-2.5 border-t border-[#E5E2DC] pt-2 text-[10px] uppercase tracking-[0.08em] text-[#57534E] ${MONO}`}>
            intent routing: command-a-plus-05-2026 · fallback: local (demo)
          </div>
        </div>
      )}
    </div>
  );
}
