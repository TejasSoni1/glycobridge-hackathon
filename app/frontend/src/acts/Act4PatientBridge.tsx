import { useEffect, useRef, useState } from 'react';
import type { Analysis, ApiMode, DischargeContent, DischargeLanguage } from '../types';
import { api } from '../lib/api';
import PatientDischargeView from '../components/PatientDischargeView';

// ---------------------------------------------------------------------------
// Act 4 · Patient Bridge — "Care they can actually read."
// The tonal pivot of the demo: the clinician plan becomes one warm, printable
// sheet for Mrs. Gupta's husband at the kitchen table. Language switching
// hits api.translateDischarge (north-small-translate-1.0) per language and
// caches each side of the card; a cached switch is an instant flip, a fresh
// one shimmers quietly. This is the only warm surface in the product (L11).
// ---------------------------------------------------------------------------

export interface Act4Props {
  analysis: Analysis; // active case analysis — acts mount only when non-null
  apiMode: ApiMode; // 'live' | 'demo' — feeds the whisper
  caseLabel: string; // "Mrs. Gupta · 72F · ADHF/AKI on CKD"
  isActive: boolean; // true while this act owns the viewport
}

const MONO = "[font-family:'IBM_Plex_Mono',ui-monospace,monospace] tabular-nums";
const SERIF = '[font-family:Newsreader,Georgia,serif]';

/** Initial-load skeleton — shimmer hairlines tracing the sheet itself (L10). */
function SheetSkeleton() {
  return (
    <section
      aria-busy="true"
      aria-label="Preparing the patient card"
      className="rounded-[12px] border border-[#E5E2DC] bg-white px-8 py-9 sm:px-10"
    >
      <div className="h-5 w-3/4 rounded-full bg-[#E5E2DC] motion-safe:animate-pulse" />
      <div className="mt-3 h-3 w-1/2 rounded-full bg-[#E5E2DC] motion-safe:animate-pulse [animation-delay:120ms]" />
      <div aria-hidden className="mt-6 h-px w-full bg-[#E5E2DC]" />
      <div className="mt-6 space-y-3">
        {Array.from({ length: 7 }, (_, i) => (
          <div
            key={i}
            className="h-3.5 rounded-full bg-[#E5E2DC] motion-safe:animate-pulse"
            style={{ width: `${[94, 78, 90, 62, 86, 70, 52][i]}%`, animationDelay: `${i * 120}ms` }}
          />
        ))}
      </div>
    </section>
  );
}

export default function Act4PatientBridge({ analysis, apiMode, caseLabel }: Act4Props): JSX.Element {
  const [language, setLanguage] = useState<DischargeLanguage>('en');
  const [discharge, setDischarge] = useState<DischargeContent | null>(null);
  const [translating, setTranslating] = useState(false);
  const [fetchMode, setFetchMode] = useState<ApiMode>(apiMode);
  const cacheRef = useRef<Partial<Record<DischargeLanguage, DischargeContent>>>({});
  const seqRef = useRef(0);

  const caseId = analysis.case_id;

  // Warm the card on act entry (or case change) — the shell pre-mounts the
  // next act, so the English side is usually ready before the fade lands.
  useEffect(() => {
    cacheRef.current = {};
    setDischarge(null);
    const seq = ++seqRef.current;
    api.translateDischarge(caseId, 'en').then((res) => {
      if (seq !== seqRef.current) return;
      cacheRef.current.en = res.data;
      setDischarge(res.data);
      setFetchMode(res.mode);
    });
  }, [caseId]);

  /** Language switch: cached side flips instantly; a fresh one shimmers in. */
  const handleLanguageChange = (lang: DischargeLanguage) => {
    setLanguage(lang);
    const cached = cacheRef.current[lang];
    if (cached) {
      setDischarge(cached);
      return;
    }
    const seq = ++seqRef.current;
    setTranslating(true);
    api.translateDischarge(caseId, lang).then((res) => {
      if (seq !== seqRef.current) return;
      cacheRef.current[lang] = res.data;
      setDischarge(res.data);
      setFetchMode(res.mode);
      setTranslating(false);
    });
  };

  const sentencePct = (analysis.probability_72h * 100).toFixed(1);

  return (
    <div className="glyco-pop-in motion-reduce:block mx-auto w-full max-w-[760px] px-6 pb-32 pt-10">
      {/* Kicker · case · whisper */}
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <div className="flex flex-wrap items-baseline gap-x-3">
          <span className="text-[11px] font-semibold uppercase tracking-[0.08em] text-[#57534E]">04 · Patient Bridge</span>
          <span className={`${MONO} text-[11px] text-[#57534E]`}>{caseLabel}</span>
        </div>
        <span className={`${MONO} text-[10px] uppercase tracking-[0.08em] text-[#57534E]`}>
          north-small-translate-1.0 · en/hi/pa/gu/fr · {fetchMode === 'live' ? 'live' : 'demo snapshot'}
        </span>
      </div>

      {/* Act title — the one warm editorial moment */}
      <h1 className={`${SERIF} mt-5 text-[28px] font-medium leading-[1.25] tracking-[-0.01em] text-[#141413]`}>
        Care they can actually read.
      </h1>
      <p className="mt-2 max-w-[560px] text-[14px] leading-[1.55] text-[#57534E]">
        The same plan the clinical team wrote — in plain words, for the kitchen table.
      </p>

      {/* The card */}
      <div className="mt-8">
        {discharge ? (
          <PatientDischargeView
            analysis={analysis}
            discharge={discharge}
            language={language}
            onLanguageChange={handleLanguageChange}
            translating={translating}
            apiMode={fetchMode}
          />
        ) : (
          <div className="mx-auto w-full max-w-[640px]">
            <SheetSkeleton />
          </div>
        )}
      </div>

      {/* Act-out caption */}
      <p className={`${MONO} mt-6 text-center text-[11px] text-[#57534E]`}>
        {sentencePct}% was the machine's sentence. This card is its translation.
      </p>
    </div>
  );
}
