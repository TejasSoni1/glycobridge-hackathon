/// <reference path="../vite-env.d.ts" />
import { useEffect, useRef, useState } from 'react';
import type { KeyboardEvent as ReactKeyboardEvent, ReactNode } from 'react';
import type {
  Analysis,
  AuditDrawerProps,
  AuditTab,
  ParsedSlip,
  ReasoningAudit,
  RerankCandidate,
  Severity,
  ToolCall,
  Transcript,
} from '../types';
import { api } from '../lib/api';

// ---------------------------------------------------------------------------
// CohereAuditDrawer — the 7-model agentic engine inspector, restyled on the
// §3 tokens with keyboard-first a11y (L10: ink errors, zero amber). Also
// exports the two glass-box primitives reused by Act5GlassBox:
//   ToolLedger       — hairline mono rows of the agentic tool calls
//   RerankWaterfall — embed-v5.0-pro → rerank-v5.0-pro score funnel (SVG)
// Zero PHI — synthetic cases only.
// ---------------------------------------------------------------------------

const TABS: { id: AuditTab; label: string }[] = [
  { id: 'thinking', label: 'Thinking & Tools' },
  { id: 'rerank', label: 'Rerank v5.0' },
  { id: 'parse', label: 'Parse v5.0' },
  { id: 'voice', label: 'Voice (Transcribe)' },
  { id: 'note', label: 'Note & Model' },
];

const INK = '#141413';
const INK60 = '#57534E';
const INK35 = '#A8A29E';
const HAIR = '#E5E2DC';
const TEAL = '#0F766E';

const MONO = "[font-family:'IBM_Plex_Mono',ui-monospace,monospace] tabular-nums";
const FOCUS_RING =
  'focus-visible:outline-none focus-visible:ring-[1.5px] focus-visible:ring-[#0F766E] focus-visible:ring-offset-2 focus-visible:ring-offset-white';

const tealBtn = `inline-flex items-center justify-center gap-2 rounded-[8px] bg-[#0F766E] px-3.5 py-2 text-[12.5px] font-semibold text-white transition-colors duration-150 ease-out motion-reduce:transition-none hover:bg-[#115E59] disabled:cursor-not-allowed disabled:opacity-50 ${FOCUS_RING}`;
const quietBtn = `inline-flex items-center justify-center gap-2 rounded-[8px] border border-[#E5E2DC] bg-white px-3.5 py-2 text-[12.5px] font-medium text-[#57534E] transition-colors duration-150 ease-out motion-reduce:transition-none hover:border-[#B9DBD6] hover:text-[#0F766E] disabled:cursor-not-allowed disabled:opacity-50 ${FOCUS_RING}`;

/** Latency in the measurement voice — "12 ms", "1,240 ms" (L6). */
export function formatMs(ms: number): string {
  return `${ms.toLocaleString('en-CA')} ms`;
}

function LocalSpinner({ className = '' }: { className?: string }) {
  return (
    <svg className={`h-3.5 w-3.5 animate-spin motion-reduce:animate-none ${className}`} viewBox="0 0 24 24" fill="none" aria-hidden>
      <circle cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3" opacity="0.2" />
      <path d="M22 12a10 10 0 0 0-10-10" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

function RefreshIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M21 12a9 9 0 1 1-2.64-6.36" />
      <path d="M21 3v6h-6" />
    </svg>
  );
}

function CloseIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" aria-hidden>
      <path d="M18 6 6 18M6 6l12 12" />
    </svg>
  );
}

function MicIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <rect x="9" y="3" width="6" height="11" rx="3" />
      <path d="M5 11a7 7 0 0 0 14 0" />
      <path d="M12 18v3" />
    </svg>
  );
}

function UploadIcon() {
  return (
    <svg viewBox="0 0 24 24" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M12 16V4" />
      <path d="m7 9 5-5 5 5" />
      <path d="M4 20h16" />
    </svg>
  );
}

// ---------------------------------------------------------------------------
// ToolLedger — hairline mono rows, no timeline chrome. Shared with Act 5.
// `expanded` adds the args/result summaries beneath each tool name.
// ---------------------------------------------------------------------------

export function ToolLedger({ calls, expanded = false }: { calls: ToolCall[]; expanded?: boolean }) {
  return (
    <ul className="border-t border-[#E5E2DC]">
      {calls.map((c) => (
        <li key={c.tool + c.latency_ms} className="border-b border-[#E5E2DC] py-2.5 last:border-b-0">
          <div className="flex items-center justify-between gap-3">
            <span className="flex min-w-0 items-center gap-2">
              <span aria-hidden className="h-1.5 w-1.5 shrink-0 rounded-full bg-[#A8A29E]" />
              <span className={`${MONO} truncate text-[12px] font-medium text-[#141413]`}>{c.tool}</span>
            </span>
            <span className={`${MONO} shrink-0 text-[11px] text-[#57534E]`}>{formatMs(c.latency_ms)}</span>
          </div>
          {expanded && (
            <>
              <div className={`${MONO} mt-1 break-words text-[11px] leading-[1.5] text-[#57534E]`}>{c.args_summary}</div>
              <div className="mt-0.5 text-[12px] leading-[1.5] text-[#57534E]">{c.result_summary}</div>
            </>
          )}
        </li>
      ))}
    </ul>
  );
}

// ---------------------------------------------------------------------------
// RerankWaterfall — embed → rerank score funnel, ink vs teal bars, selected
// rows carry the survivor mark. Shared with Act 5.
// ---------------------------------------------------------------------------

export function RerankWaterfall({ candidates }: { candidates: RerankCandidate[] }) {
  const W = 460;
  const LABEL_X = 40; // "embed"/"rerank" mono labels
  const BAR_W = W - LABEL_X - 34;
  const ROW_H = 44;
  const barZone = candidates.length * ROW_H;
  const H = barZone + 18;

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="w-full"
      role="img"
      aria-label="Paired horizontal bars: embed-v5.0-pro similarity vs rerank-v5.0-pro score per guideline passage"
    >
      {candidates.map((c, i) => {
        const y0 = i * ROW_H;
        const embedW = c.embed_score * BAR_W;
        const rerankW = c.rerank_score * BAR_W;
        return (
          <g key={c.id} opacity={c.selected ? 1 : 0.5}>
            <title>{`${c.guideline} — ${c.chapter}: ${c.passage} (embed ${c.embed_score.toFixed(2)}, rerank ${c.rerank_score.toFixed(2)}${c.selected ? ', selected' : ''})`}</title>
            <text x={0} y={y0 + 9} fontSize={10} fontWeight={600} fill={INK}>
              {c.guideline} — {c.chapter}
            </text>
            <text x={W} y={y0 + 9} fontSize={8.5} fill={INK60} fontFamily="IBM Plex Mono, monospace" textAnchor="end">
              {c.country}
            </text>
            <text x={0} y={y0 + 21} fontSize={8.5} fill={INK60} fontFamily="IBM Plex Mono, monospace">
              embed
            </text>
            <rect x={LABEL_X} y={y0 + 15.5} width={embedW} height={5} fill={INK35} />
            <text x={LABEL_X + embedW + 5} y={y0 + 21} fontSize={8.5} fill={INK60} fontFamily="IBM Plex Mono, monospace">
              {c.embed_score.toFixed(2)}
            </text>
            <text x={0} y={y0 + 32} fontSize={8.5} fill={INK60} fontFamily="IBM Plex Mono, monospace">
              rerank
            </text>
            <rect x={LABEL_X} y={y0 + 26.5} width={rerankW} height={5} fill={c.selected ? TEAL : INK35} />
            <text
              x={LABEL_X + rerankW + 5}
              y={y0 + 32}
              fontSize={8.5}
              fill={c.selected ? TEAL : INK60}
              fontWeight={c.selected ? 600 : 400}
              fontFamily="IBM Plex Mono, monospace"
            >
              {c.rerank_score.toFixed(2)}
            </text>
            {c.selected && (
              <text x={W} y={y0 + 32} fontSize={8.5} fill={TEAL} fontWeight={600} fontFamily="IBM Plex Mono, monospace" textAnchor="end">
                selected
              </text>
            )}
            {i < candidates.length - 1 && <line x1={0} x2={W} y1={y0 + 38} y2={y0 + 38} stroke={HAIR} strokeWidth={1} />}
          </g>
        );
      })}
      <line x1={LABEL_X} x2={LABEL_X} y1={barZone} y2={barZone + 6} stroke={INK35} strokeWidth={1} />
      <line x1={W - 34} x2={W - 34} y1={barZone} y2={barZone + 6} stroke={INK35} strokeWidth={1} />
      <text x={LABEL_X} y={barZone + 15} fontSize={8.5} fill={INK60} fontFamily="IBM Plex Mono, monospace">
        0
      </text>
      <text x={W - 34} y={barZone + 15} fontSize={8.5} fill={INK60} fontFamily="IBM Plex Mono, monospace" textAnchor="end">
        1.0
      </text>
    </svg>
  );
}

// ------------------------------ Tab 1: Thinking ------------------------------

function SectionLabel({ children }: { children: ReactNode }) {
  return <div className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#57534E]">{children}</div>;
}

function ThinkingTab({ audit }: { audit: ReasoningAudit }) {
  return (
    <div className="space-y-6">
      <div>
        <SectionLabel>Explicit thinking trace — north-internal-experimental</SectionLabel>
        <div
          className={`${MONO} mt-2 whitespace-pre-wrap rounded-[8px] border border-[#E5E2DC] bg-[#FAF9F6] p-3 text-[12px] leading-[1.65] text-[#57534E]`}
        >
          {audit.thinking}
        </div>
      </div>

      <div>
        <SectionLabel>Tool-call ledger</SectionLabel>
        <div className="mt-2">
          <ToolLedger calls={audit.tool_calls} expanded />
        </div>
      </div>

      <div>
        <SectionLabel>Model telemetry</SectionLabel>
        <dl className="mt-2">
          {audit.telemetry.map((t) => (
            <div
              key={t.label}
              className="flex items-baseline justify-between gap-3 border-b border-[#E5E2DC] py-2 last:border-b-0"
            >
              <dt className="text-[12px] text-[#57534E]">{t.label}</dt>
              <dd className={`${MONO} text-right text-[11px] text-[#141413]`}>{t.value}</dd>
            </div>
          ))}
        </dl>
      </div>
    </div>
  );
}

// ------------------------------ Tab 2: Rerank --------------------------------

function LegendSwatch({ color, label }: { color: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span className="h-1.5 w-4 rounded-[2px]" style={{ background: color }} aria-hidden />
      <span className={`${MONO} text-[10px] text-[#57534E]`}>{label}</span>
    </span>
  );
}

function RerankTab({ audit }: { audit: ReasoningAudit }) {
  const selected = audit.rerank.filter((c) => c.selected).length;
  return (
    <div>
      <SectionLabel>Retrieval funnel — embed → rerank</SectionLabel>
      <div className={`${MONO} mt-1 text-[11px] text-[#57534E]`}>
        {audit.rerank.length} candidates → {selected} survivors · embed-v5.0-pro (2048-d) vs rerank-v5.0-pro
      </div>
      <div className="mt-2 flex items-center gap-4">
        <LegendSwatch color={INK35} label="embed score" />
        <LegendSwatch color={TEAL} label="rerank score · selected" />
      </div>
      <div className="mt-3">
        <RerankWaterfall candidates={audit.rerank} />
      </div>
    </div>
  );
}

// ------------------------------ Tab 3: Parse ---------------------------------

const flagLabel: Record<Severity, string> = {
  critical: 'Critical',
  caution: 'Caution',
  stable: 'Normal',
  info: 'Info',
};

/** §3.5 status mapping — critical in vermilion, every other flag in ink. */
function FlagText({ flag }: { flag: Severity }) {
  return (
    <span
      className={`${MONO} text-[10.5px] uppercase tracking-[0.08em] ${flag === 'critical' ? 'text-[#B91C1C]' : 'text-[#57534E]'}`}
    >
      {flagLabel[flag]}
    </span>
  );
}

function ParseTab({
  onParsedSlip,
  onRunRiskAssessment,
}: {
  onParsedSlip: (slip: ParsedSlip) => void;
  onRunRiskAssessment: (slip: ParsedSlip) => void;
}) {
  const [slip, setSlip] = useState<ParsedSlip | null>(null);
  const [parseLoading, setParseLoading] = useState(false);
  const [parseError, setParseError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const runParse = async (fn: () => ReturnType<typeof api.parseSampleSlip>) => {
    setParseLoading(true);
    setParseError(null);
    try {
      const { data } = await fn();
      setSlip(data);
      onParsedSlip(data);
    } catch {
      setParseError('parse-v5.0 could not read the slip.');
    } finally {
      setParseLoading(false);
    }
  };

  const handleFile = (file: File | null | undefined) => {
    if (!file) return;
    if (file.type !== 'image/png' && file.type !== 'image/jpeg') {
      setParseError('Unsupported file type — PNG or JPG only.');
      return;
    }
    void runParse(() => api.parseDocument(file));
  };

  const converted = slip ? slip.fields.filter((f) => f.conversion.includes('×')) : [];

  return (
    <div>
      <SectionLabel>Indian lab slip — mg/dL → SI unit bridge</SectionLabel>

      <button type="button" onClick={() => void runParse(() => api.parseSampleSlip())} disabled={parseLoading} className={`${tealBtn} mt-2 w-full`}>
        {parseLoading && <LocalSpinner className="text-white" />}
        Parse Sample Indian Lab Slip (mg/dL)
      </button>

      <div
        onClick={() => fileRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          handleFile(e.dataTransfer.files?.[0]);
        }}
        className={`mt-3 flex cursor-pointer flex-col items-center justify-center gap-1.5 rounded-[8px] border border-dashed px-4 py-6 text-center transition-colors duration-150 ease-out motion-reduce:transition-none ${
          dragging ? 'border-[#0F766E] bg-[#EEF5F4]' : 'border-[#E5E2DC] bg-white hover:border-[#B9DBD6]'
        }`}
      >
        <UploadIcon />
        <div className="text-[12.5px] text-[#57534E]">Drop lab slip PNG/JPG or click to upload</div>
        <div className={`${MONO} text-[10.5px] text-[#57534E]`}>parse-v5.0 · image/png · image/jpeg</div>
        <input
          ref={fileRef}
          type="file"
          accept="image/png,image/jpeg"
          className="hidden"
          onChange={(e) => {
            handleFile(e.target.files?.[0]);
            e.target.value = '';
          }}
        />
      </div>

      {parseError && (
        <div className="mt-2 flex items-center justify-between gap-3 text-[12px] text-[#141413]">
          <span>{parseError}</span>
          <button
            type="button"
            onClick={() => fileRef.current?.click()}
            className="text-[12px] font-semibold text-[#0F766E] underline underline-offset-2 transition-colors duration-150 ease-out hover:text-[#115E59]"
          >
            Retry
          </button>
        </div>
      )}

      {slip && (
        <div className="mt-4">
          <div className={`${MONO} text-[11px] text-[#57534E]`}>{slip.source}</div>
          <div className="mt-0.5 text-[13px] font-semibold text-[#141413]">{slip.patient_meta}</div>

          <table className="mt-3 w-full border-collapse text-[12px]">
            <thead>
              <tr className="border-b border-[#E5E2DC]">
                {['Analyte', 'Reported', 'SI', ''].map((h, i) => (
                  <th
                    key={h + i}
                    className={`px-2 py-1.5 text-[10px] font-semibold uppercase tracking-[0.08em] text-[#57534E] ${
                      i === 0 || i === 1 ? 'text-left' : i === 3 ? 'text-right' : 'text-left'
                    }`}
                  >
                    {h}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {slip.fields.map((f) => (
                <tr key={f.analyte} className="border-b border-[#E5E2DC] last:border-0">
                  <td className="px-2 py-1.5 text-[#141413]">{f.analyte}</td>
                  <td className={`whitespace-nowrap px-2 py-1.5 text-[#57534E] ${MONO}`}>
                    {f.value_raw} {f.unit_raw}
                  </td>
                  <td className={`whitespace-nowrap px-2 py-1.5 font-semibold text-[#141413] ${MONO}`}>
                    {f.value_si} {f.unit_si}
                  </td>
                  <td className="px-2 py-1.5 text-right">{f.flag ? <FlagText flag={f.flag} /> : <span className="text-[11px] text-[#A8A29E]">—</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>

          {converted.length > 0 && (
            <div className="mt-4">
              <SectionLabel>Unit bridge — conversions applied</SectionLabel>
              <ul className="mt-2">
                {converted.map((f) => (
                  <li key={f.analyte} className="flex flex-wrap items-baseline justify-between gap-2 border-b border-[#E5E2DC] py-2 last:border-b-0">
                    <span className={`${MONO} text-[11.5px] text-[#0F766E]`}>
                      {f.analyte.toLowerCase().includes('creatinine') ? 'Cr ' : ''}
                      {f.unit_raw} → {f.unit_si}
                    </span>
                    <span className={`${MONO} text-[11px] text-[#57534E]`}>{f.conversion}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}

          <button type="button" onClick={() => onRunRiskAssessment(slip)} disabled={parseLoading} className={`${tealBtn} mt-4 w-full`}>
            Run Risk Assessment
          </button>
        </div>
      )}
    </div>
  );
}

// ------------------------------ Tab 4: Voice ---------------------------------

function VoiceTab({ onSubmitQuestion }: { onSubmitQuestion: (q: string) => void }) {
  const [lang, setLang] = useState<'en' | 'hi'>('en');
  const [sampleLoading, setSampleLoading] = useState(false);
  const [audioLoading, setAudioLoading] = useState(false);
  const [recording, setRecording] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [transcript, setTranscript] = useState<Transcript | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);

  useEffect(() => {
    return () => {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      const rec = recorderRef.current;
      if (rec && rec.state === 'recording') rec.stop();
    };
  }, []);

  const handleSample = async () => {
    setSampleLoading(true);
    setMicError(null);
    try {
      const { data } = await api.transcribeSample('en');
      setTranscript(data);
    } catch {
      setMicError('Transcription unavailable — use the sample note instead.');
    } finally {
      setSampleLoading(false);
    }
  };

  const startRecording = async () => {
    setMicError(null);
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setMicError('Microphone unavailable — use the sample note instead');
      return;
    }
    const langNow = lang;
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
        stream.getTracks().forEach((t) => t.stop());
        setAudioLoading(true);
        try {
          const { data } = await api.transcribeAudio(new Blob(chunks, { type: mimeType || 'audio/webm' }), langNow);
          setTranscript(data);
        } catch {
          setMicError('Transcription unavailable — use the sample note instead');
        } finally {
          setAudioLoading(false);
        }
      };
      rec.start();
      recorderRef.current = rec;
      setRecording(true);
    } catch {
      streamRef.current?.getTracks().forEach((t) => t.stop());
      setMicError('Microphone unavailable — use the sample note instead');
      setRecording(false);
    }
  };

  const stopRecording = () => {
    const rec = recorderRef.current;
    if (rec && rec.state === 'recording') rec.stop();
    setRecording(false);
  };

  return (
    <div className="space-y-4">
      <div>
        <SectionLabel>Bedside rounding note → cohere-transcribe-03-2026</SectionLabel>
        <div className="mt-2 inline-flex rounded-[8px] border border-[#E5E2DC] bg-white p-0.5">
          {(['en', 'hi'] as const).map((code) => (
            <button
              key={code}
              type="button"
              aria-pressed={lang === code}
              onClick={() => setLang(code)}
              className={`rounded-[6px] px-3 py-1 text-[12px] font-semibold transition-colors duration-150 ease-out motion-reduce:transition-none ${
                lang === code ? 'bg-[#EEF5F4] text-[#0F766E]' : 'text-[#57534E] hover:text-[#141413]'
              } ${FOCUS_RING}`}
            >
              {code === 'en' ? 'English' : 'Hindi'}
            </button>
          ))}
        </div>
        <p className="mt-1.5 text-[11.5px] text-[#57534E]">Language applies to the live mic — the sample clip is English.</p>
      </div>

      <button type="button" onClick={() => void handleSample()} disabled={sampleLoading} className={`${tealBtn} w-full`}>
        {sampleLoading && <LocalSpinner className="text-white" />}
        Transcribe Sample Bedside Rounding Note (English)
      </button>

      <button
        type="button"
        onClick={recording ? stopRecording : () => void startRecording()}
        disabled={audioLoading}
        className={`inline-flex w-full items-center justify-center gap-2 rounded-[8px] border px-3.5 py-2 text-[12.5px] font-semibold transition-colors duration-150 ease-out motion-reduce:transition-none disabled:cursor-not-allowed disabled:opacity-50 ${
          recording
            ? 'border-[#B91C1C] bg-[#F8EEED] text-[#B91C1C]'
            : 'border-[#E5E2DC] bg-white text-[#57534E] hover:border-[#B9DBD6] hover:text-[#0F766E]'
        } ${FOCUS_RING}`}
      >
        {recording ? (
          <>
            <span aria-hidden className="h-2 w-2 rounded-full bg-[#B91C1C]" />
            Recording — click to stop
          </>
        ) : audioLoading ? (
          <>
            <LocalSpinner />
            Transcribing…
          </>
        ) : (
          <>
            <MicIcon />
            Record Bedside Note (live mic)
          </>
        )}
      </button>

      {micError && <div className="text-[12px] text-[#57534E]">{micError}</div>}

      {transcript && (
        <div className="rounded-[8px] border border-[#E5E2DC] bg-[#FAF9F6] p-3">
          <p className="whitespace-pre-wrap text-[13px] leading-[1.6] text-[#141413]">{transcript.text}</p>
          <div className={`mt-2 border-t border-[#E5E2DC] pt-1.5 text-[11px] text-[#57534E] ${MONO}`}>
            {transcript.model} · {transcript.language}
            {transcript.duration_sec != null && ` · ${transcript.duration_sec}s`}
          </div>
        </div>
      )}

      <button
        type="button"
        onClick={() => transcript && onSubmitQuestion(transcript.text)}
        disabled={!transcript}
        className={`${tealBtn} w-full`}
      >
        Send to Clinical Query
      </button>
    </div>
  );
}

// ------------------------------ Tab 5: Note & Model ---------------------------

function NoteTab({
  noteText,
  onNoteTextChange,
  onReanalyzeNote,
  reanalyzing,
  analysis,
}: {
  noteText: string;
  onNoteTextChange: (t: string) => void;
  onReanalyzeNote: (note: string) => Promise<void> | void;
  reanalyzing: boolean;
  analysis: Analysis;
}) {
  const stage1 = analysis.stage1;
  const metrics: { label: string; value: string }[] = [
    { label: 'AUROC', value: stage1.auroc.toFixed(3) },
    { label: 'AUPRC', value: stage1.auprc.toFixed(3) },
    { label: 'Brier', value: stage1.brier.toFixed(3) },
    { label: 'ECE', value: stage1.ece.toFixed(3) },
  ];

  return (
    <div className="space-y-4">
      {/* Caution in ink + texture, never amber (L5/L10) */}
      <div className="border-l-2 border-dotted border-[#A8A29E] pl-3 text-[12px] font-medium text-[#57534E]">
        Synthetic case — zero PHI. Safe to edit and re-analyze.
      </div>

      <div>
        <SectionLabel>Admission note (editable)</SectionLabel>
        <textarea
          value={noteText}
          onChange={(e) => onNoteTextChange(e.target.value)}
          spellCheck={false}
          className={`mt-2 h-64 w-full resize-y rounded-[8px] border border-[#E5E2DC] bg-white p-3 text-[12px] leading-[1.65] text-[#141413] transition-colors duration-150 ease-out focus:border-[#0F766E] focus:outline-none ${MONO}`}
        />
        <button
          type="button"
          onClick={() => void onReanalyzeNote(noteText)}
          disabled={reanalyzing || !noteText.trim()}
          className={`${tealBtn} mt-2 w-full`}
        >
          {reanalyzing && <LocalSpinner className="text-white" />}
          {reanalyzing ? 'Re-analyzing…' : 'Re-Analyze Custom Note'}
        </button>
      </div>

      <div>
        <SectionLabel>Stage 1 Calibration Summary</SectionLabel>
        <dl className="mt-2 grid grid-cols-4 gap-2">
          {metrics.map((m) => (
            <div key={m.label} className="rounded-[8px] border border-[#E5E2DC] px-2.5 py-2">
              <dt className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#57534E]">{m.label}</dt>
              <dd className={`mt-0.5 text-[14px] font-semibold text-[#141413] ${MONO}`}>{m.value}</dd>
            </div>
          ))}
        </dl>
        <div className={`mt-2 text-[11px] text-[#57534E] ${MONO}`}>{stage1.model_artifact}</div>
        <div className="mt-3">
          <SectionLabel>Imputed fields (Stage 1)</SectionLabel>
          <div className={`mt-2 text-[11.5px] leading-[1.6] text-[#57534E] ${MONO}`}>
            {stage1.imputed_fields.length > 0 ? stage1.imputed_fields.join(' · ') : 'none — all features observed'}
          </div>
        </div>
      </div>
    </div>
  );
}

// ------------------------------ Empty audit state ----------------------------

function AuditEmpty({ loading, onRefresh }: { loading: boolean; onRefresh: () => void }) {
  if (loading) {
    return (
      <div className="space-y-3 py-4" aria-busy="true" aria-label="Loading reasoning audit">
        {Array.from({ length: 6 }, (_, i) => (
          <div
            key={i}
            className="h-3 rounded-full bg-[#E5E2DC] motion-safe:animate-pulse"
            style={{ width: `${[96, 82, 92, 68, 88, 58][i]}%`, animationDelay: `${i * 110}ms` }}
          />
        ))}
      </div>
    );
  }
  return (
    <div className="flex flex-col items-start gap-2 py-6">
      <p className="text-[12.5px] text-[#57534E]">No reasoning audit loaded for this case.</p>
      <button type="button" onClick={onRefresh} className={quietBtn}>
        Load reasoning audit
      </button>
    </div>
  );
}

// ------------------------------ Main drawer ----------------------------------

export default function CohereAuditDrawer({
  open,
  activeTab,
  onTabChange,
  onClose,
  audit,
  auditLoading,
  onRefreshAudit,
  caseLabel,
  noteText,
  onNoteTextChange,
  onReanalyzeNote,
  onRunRiskAssessment,
  onSubmitQuestion,
  onParsedSlip,
  analysis,
  reanalyzing,
}: AuditDrawerProps) {
  const asideRef = useRef<HTMLElement>(null);
  const closeRef = useRef<HTMLButtonElement>(null);

  // Esc closes; on open, move focus into the dialog (a11y).
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    closeRef.current?.focus();
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  // Light focus trap — Tab cycles within the drawer while it is open.
  const trapTab = (e: ReactKeyboardEvent) => {
    if (e.key !== 'Tab' || !asideRef.current) return;
    const focusables = asideRef.current.querySelectorAll<HTMLElement>(
      'a[href], button:not([disabled]), textarea, input, select, [tabindex]:not([tabindex="-1"])',
    );
    if (focusables.length === 0) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    const active = asideRef.current.contains(document.activeElement) ? (document.activeElement as HTMLElement) : null;
    if (e.shiftKey && (active === first || !active)) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && active === last) {
      e.preventDefault();
      first.focus();
    }
  };

  // Arrow keys walk the tab strip (roving focus).
  const onTablistKey = (e: ReactKeyboardEvent) => {
    const idx = TABS.findIndex((t) => t.id === activeTab);
    let next = -1;
    if (e.key === 'ArrowRight') next = (idx + 1) % TABS.length;
    else if (e.key === 'ArrowLeft') next = (idx - 1 + TABS.length) % TABS.length;
    else if (e.key === 'Home') next = 0;
    else if (e.key === 'End') next = TABS.length - 1;
    if (next >= 0) {
      e.preventDefault();
      onTabChange(TABS[next].id);
      window.setTimeout(() => {
        asideRef.current?.querySelector<HTMLButtonElement>(`[role="tab"][data-tab="${TABS[next].id}"]`)?.focus();
      }, 0);
    }
  };

  return (
    <div className={`fixed inset-0 z-50 ${open ? '' : 'pointer-events-none'}`} aria-hidden={!open}>
      <div
        className={`fixed inset-0 bg-[rgba(20,20,19,0.25)] transition-opacity duration-[250ms] ease-out motion-reduce:transition-none ${
          open ? 'opacity-100' : 'opacity-0'
        }`}
        onClick={open ? onClose : undefined}
      />

      <aside
        ref={asideRef}
        role="dialog"
        aria-modal="true"
        aria-label="Cohere Audit"
        onKeyDown={trapTab}
        className={`fixed right-0 top-0 flex h-full w-[540px] max-w-[92vw] flex-col border-l border-[#E5E2DC] bg-white ${
          open
            ? 'visible translate-x-0 [transition:transform_350ms_cubic-bezier(0.22,1,0.36,1),visibility_0s]'
            : 'invisible translate-x-full [transition:transform_350ms_cubic-bezier(0.22,1,0.36,1),visibility_0s_linear_350ms] motion-reduce:transition-none'
        } [box-shadow:-1px_0_0_#E5E2DC,-16px_0_40px_rgba(20,20,19,0.08)]`}
      >
        <header className="flex items-start justify-between gap-3 border-b border-[#E5E2DC] px-5 pb-3 pt-4">
          <div className="min-w-0">
            <div className="flex items-baseline gap-2">
              <h2 className="text-[15px] font-semibold text-[#141413]">Cohere Audit</h2>
              <span className="truncate text-[12px] text-[#57534E]">{caseLabel}</span>
            </div>
            <div className="mt-0.5 text-[10px] font-semibold uppercase tracking-[0.08em] text-[#57534E]">
              7-model agentic engine
            </div>
          </div>
          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              ref={closeRef}
              onClick={onRefreshAudit}
              title="Refresh reasoning audit"
              aria-label="Refresh reasoning audit"
              className={`flex h-8 w-8 items-center justify-center rounded-[8px] border border-[#E5E2DC] bg-white text-[#57534E] transition-colors duration-150 ease-out motion-reduce:transition-none hover:border-[#B9DBD6] hover:text-[#0F766E] ${FOCUS_RING}`}
            >
              {auditLoading ? <LocalSpinner /> : <RefreshIcon />}
            </button>
            <button
              type="button"
              onClick={onClose}
              title="Close audit drawer"
              aria-label="Close audit drawer"
              className={`flex h-8 w-8 items-center justify-center rounded-[8px] border border-[#E5E2DC] bg-white text-[#57534E] transition-colors duration-150 ease-out motion-reduce:transition-none hover:border-[#B9DBD6] hover:text-[#141413] ${FOCUS_RING}`}
            >
              <CloseIcon />
            </button>
          </div>
        </header>

        <nav
          role="tablist"
          aria-label="Audit sections"
          onKeyDown={onTablistKey}
          className="flex items-stretch gap-0.5 overflow-x-auto border-b border-[#E5E2DC] px-3"
        >
          {TABS.map((t) => {
            const active = t.id === activeTab;
            return (
              <button
                key={t.id}
                type="button"
                role="tab"
                data-tab={t.id}
                aria-selected={active}
                aria-controls={`audit-panel-${t.id}`}
                tabIndex={active ? 0 : -1}
                onClick={() => onTabChange(t.id)}
                className={`-mb-px whitespace-nowrap border-b-2 px-1.5 py-2.5 text-[12px] font-medium transition-colors duration-150 ease-out motion-reduce:transition-none ${
                  active ? 'border-[#0F766E] text-[#0F766E]' : 'border-transparent text-[#57534E] hover:text-[#141413]'
                } ${FOCUS_RING}`}
              >
                {t.label}
              </button>
            );
          })}
        </nav>

        <div className="flex-1 overflow-y-auto px-5 py-4">
          <div id="audit-panel-thinking" role="tabpanel" className={activeTab === 'thinking' ? 'glyco-tab-in' : 'hidden'}>
            {audit ? <ThinkingTab audit={audit} /> : <AuditEmpty loading={auditLoading} onRefresh={onRefreshAudit} />}
          </div>
          <div id="audit-panel-rerank" role="tabpanel" className={activeTab === 'rerank' ? 'glyco-tab-in' : 'hidden'}>
            {audit ? <RerankTab audit={audit} /> : <AuditEmpty loading={auditLoading} onRefresh={onRefreshAudit} />}
          </div>
          <div id="audit-panel-parse" role="tabpanel" className={activeTab === 'parse' ? 'glyco-tab-in' : 'hidden'}>
            <ParseTab onParsedSlip={onParsedSlip} onRunRiskAssessment={onRunRiskAssessment} />
          </div>
          <div id="audit-panel-voice" role="tabpanel" className={activeTab === 'voice' ? 'glyco-tab-in' : 'hidden'}>
            <VoiceTab onSubmitQuestion={onSubmitQuestion} />
          </div>
          <div id="audit-panel-note" role="tabpanel" className={activeTab === 'note' ? 'glyco-tab-in' : 'hidden'}>
            <NoteTab
              noteText={noteText}
              onNoteTextChange={onNoteTextChange}
              onReanalyzeNote={onReanalyzeNote}
              reanalyzing={reanalyzing}
              analysis={analysis}
            />
          </div>
        </div>
      </aside>
    </div>
  );
}
