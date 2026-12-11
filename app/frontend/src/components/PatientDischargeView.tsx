import type { DischargeLanguage, DischargeViewProps } from '../types';

// ---------------------------------------------------------------------------
// PatientDischargeView — §5.4 the warm, printable Patient & Caregiver sheet.
// One A5-ish white card at a 640px measure, three calm semantic blocks
// (pause / keep taking / fast-carb rescue), 16px/1.65 body for the kitchen
// table. All copy comes from DischargeContent (live north-small-translate-1.0
// or the cached snapshot); print classes (no-print / print-sheet) stay wired
// to index.css @media print. Zero PHI — synthetic demo cases only.
// ---------------------------------------------------------------------------

const LANGUAGES: { code: DischargeLanguage; label: string }[] = [
  { code: 'en', label: 'English' },
  { code: 'hi', label: 'हिन्दी' },
  { code: 'pa', label: 'ਪੰਜਾਬੀ' },
  { code: 'gu', label: 'ગુજરાતી' },
  { code: 'fr', label: 'Français' },
];

const MONO = "[font-family:'IBM_Plex_Mono',ui-monospace,monospace] tabular-nums";
const FOCUS_RING =
  'focus-visible:outline-none focus-visible:ring-[1.5px] focus-visible:ring-[#0F766E] focus-visible:ring-offset-2 focus-visible:ring-offset-[#FAF9F6]';

/** Legacy English-only demo-snapshot split: a dose-changed med that is still
 * being taken (glargine titration) stays in a KEEP zone instead of the paused
 * zone. Runs ONLY when the backend did not send a localized keep_meds split;
 * live sheets always arrive pre-split and translated. */
const CONTINUING = /\b(reduced|titrat|adjust|new dose|lower(ed)? dose|cut)\b/i;
const HARD_STOP = /\b(stop|paus|rest|do not restart)\b/i;

function PauseGlyph() {
  return (
    <span
      aria-hidden
      className="mt-[5px] inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-[6px] bg-[#B91C1C]/10 text-[#B91C1C]"
    >
      <svg viewBox="0 0 12 12" className="h-2.5 w-2.5" fill="currentColor">
        <rect x="2" y="1.5" width="3" height="9" rx="1.5" />
        <rect x="7" y="1.5" width="3" height="9" rx="1.5" />
      </svg>
    </span>
  );
}

function KeepGlyph() {
  return (
    <span
      aria-hidden
      className="mt-[5px] inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-[6px] bg-[#EEF5F4] text-[#0F766E]"
    >
      <svg viewBox="0 0 12 12" className="h-2.5 w-2.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
        <path d="M2.5 6.5l2.4 2.4 4.6-6" />
      </svg>
    </span>
  );
}

function RescueGlyph() {
  return (
    <span
      aria-hidden
      className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-[6px] bg-[#B91C1C]/10 text-[#B91C1C]"
    >
      <svg viewBox="0 0 12 12" className="h-3 w-3" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round">
        <path d="M6 2v8M2 6h8" />
      </svg>
    </span>
  );
}

function PrinterIcon() {
  return (
    <svg viewBox="0 0 12 12" className="h-3 w-3" fill="none" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      <path d="M3.5 4.5V2a.5.5 0 0 1 .5-.5h4a.5.5 0 0 1 .5.5v2.5" />
      <rect x="1.5" y="4.5" width="9" height="3.5" rx="1" />
      <path d="M3.5 7.5h5v2.5a.5.5 0 0 1-.5.5H4a.5.5 0 0 1-.5-.5V7.5z" />
    </svg>
  );
}

/** Quiet shimmer rows — the card reads as "reprinting itself" (L10), never a spinner. */
function ShimmerRows({ rows }: { rows: number }) {
  return (
    <div aria-hidden className="space-y-3 py-2">
      {Array.from({ length: rows }, (_, i) => (
        <div
          key={i}
          className="h-3.5 rounded-full bg-[#E5E2DC] motion-safe:animate-pulse"
          style={{ width: `${[92, 76, 88, 60, 84][i % 5]}%`, animationDelay: `${i * 120}ms` }}
        />
      ))}
    </div>
  );
}

export default function PatientDischargeView({
  discharge,
  language,
  onLanguageChange,
  translating,
  apiMode,
}: DischargeViewProps) {
  // Backend-localized split wins (P0-3): paused_meds + keep_meds arrive fully
  // translated in-language with their own headings. The English-instruction
  // regex split runs ONLY when keep_meds is undefined (older demo snapshots).
  const hasKeepFromData = discharge.keep_meds !== undefined;
  const keepFromData = discharge.keep_meds ?? [];
  const continuing = hasKeepFromData
    ? keepFromData
    : discharge.paused_meds.filter((m) => CONTINUING.test(m.instruction) && !HARD_STOP.test(m.instruction));
  const paused = hasKeepFromData ? discharge.paused_meds : discharge.paused_meds.filter((m) => !continuing.includes(m));
  const keepHeading = discharge.keep_meds_heading ?? 'Keep taking';

  return (
    <div lang={discharge.language} className="mx-auto w-full max-w-[640px] pb-36 print:pb-0">
      {/* Control bar — hidden on paper */}
      <div className="no-print mb-4 flex flex-wrap items-center justify-between gap-3">
        <div
          role="group"
          aria-label="Sheet language"
          className="inline-flex items-center rounded-[8px] border border-[#E5E2DC] bg-white p-0.5"
        >
          {LANGUAGES.map((l) => {
            const active = l.code === language;
            return (
              <button
                key={l.code}
                type="button"
                aria-pressed={active}
                onClick={() => onLanguageChange(l.code)}
                className={`rounded-[6px] px-3 py-1 text-[13px] transition-colors duration-150 ease-out motion-reduce:transition-none ${
                  active ? 'bg-[#EEF5F4] font-semibold text-[#0F766E]' : 'font-medium text-[#57534E] hover:text-[#141413]'
                } ${FOCUS_RING}`}
              >
                {l.label}
              </button>
            );
          })}
        </div>
        <div className="flex items-center gap-3">
          <span className={`${MONO} text-[10px] uppercase tracking-[0.08em] text-[#57534E]`}>
            north-small-translate-1.0 · {apiMode === 'live' ? 'live' : 'demo snapshot'}
          </span>
          <button
            type="button"
            onClick={() => window.print()}
            className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-[8px] border border-[#E5E2DC] border-l-[3px] border-l-[#0F766E] bg-white px-3 py-1.5 text-[12.5px] font-semibold text-[#141413] transition-colors duration-150 ease-out motion-reduce:transition-none hover:bg-[#EEF5F4] ${FOCUS_RING}`}
          >
            <PrinterIcon />
            Print
          </button>
        </div>
      </div>

      {/* The printable sheet — hairline only; shadows are for floating layers */}
      <section className="print-sheet rounded-[12px] border border-[#E5E2DC] bg-white px-8 py-9 leading-[1.65] sm:px-10">
        <div key={`${discharge.language}-${translating}`} className="glyco-list-in motion-reduce:block">
          <h2 className="text-[20px] font-semibold leading-[1.3] text-[#141413]">{discharge.title}</h2>
          <p className="mt-1.5 text-[13.5px] text-[#57534E]">{discharge.patient_line}</p>
          <div aria-hidden className="mt-4 h-px w-full bg-[#E5E2DC]" />

          {translating ? (
            <div role="status" aria-label="Translating the sheet">
              <span className="sr-only">Translating the care sheet — north-small-translate-1.0</span>
              <ShimmerRows rows={5} />
            </div>
          ) : (
            <>
              {/* Block 1 — paused in hospital (danger-tinted zone) */}
              {paused.length > 0 && (
                <div className="mt-6 rounded-[8px] border border-[#E5E2DC] bg-[#F8EEED] px-4 py-4">
                  <h3 className="flex items-center gap-2 text-[11.5px] font-semibold uppercase tracking-[0.08em] text-[#B91C1C]">
                    <PauseGlyph />
                    {discharge.paused_meds_heading}
                  </h3>
                  <ul className="mt-2.5 space-y-3">
                    {paused.map((m) => (
                      <li key={m.med} className="text-[15px]">
                        <span className="font-semibold text-[#141413]">{m.med}</span>
                        <p className="mt-0.5 leading-[1.6] text-[#57534E]">{m.instruction}</p>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Block 2 — keep taking (ink zone, only when the data says so) */}
              {continuing.length > 0 && (
                <div className="mt-5">
                  <h3 className="flex items-center gap-2 text-[11.5px] font-semibold uppercase tracking-[0.08em] text-[#141413]">
                    <KeepGlyph />
                    {keepHeading}
                  </h3>
                  <ul className="mt-2.5 space-y-3">
                    {continuing.map((m) => (
                      <li key={m.med} className="text-[15px]">
                        <span className="font-semibold text-[#141413]">{m.med}</span>
                        <p className="mt-0.5 leading-[1.6] text-[#57534E]">{m.instruction}</p>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Block 3 — if sugar drops: the rescue zone, biggest type on the card */}
              <div className="mt-6">
                <h3 className="flex items-center gap-2 text-[17px] font-semibold text-[#141413]">
                  <RescueGlyph />
                  {discharge.warning_heading}
                </h3>
                <ul className="mt-3 space-y-2">
                  {discharge.warning_items.map((w) => (
                    <li key={w} className="flex gap-2.5 text-[16px] text-[#141413]">
                      <span aria-hidden className="mt-[9px] h-1.5 w-1.5 shrink-0 rounded-full bg-[#B91C1C]" />
                      {w}
                    </li>
                  ))}
                </ul>
              </div>

              <div className="mt-6 border-t border-[#E5E2DC] pt-5">
                <h4 className="text-[16.5px] font-semibold text-[#141413]">{discharge.rescue_heading}</h4>
                <p className="mt-1 text-[14.5px] text-[#57534E]">{discharge.rescue_note}</p>
                <ul className="mt-3 divide-y divide-[#E5E2DC]">
                  {discharge.rescue_items.map((r) => (
                    <li key={r.item} className="flex items-baseline justify-between gap-4 py-2.5">
                      <span className="text-[16px] text-[#141413]">{r.item}</span>
                      <span className={`shrink-0 text-[14px] font-semibold text-[#0F766E] ${MONO}`}>{r.amount}</span>
                    </li>
                  ))}
                </ul>
                <p className="mt-3 text-[15px] text-[#57534E]">{discharge.recheck_line}</p>
                {discharge.when_to_seek_help && (
                  <p className="mt-3 border-l-2 border-[#B9DBD6] pl-3 text-[15px] leading-[1.6] text-[#141413]">
                    {discharge.when_to_seek_help}
                  </p>
                )}
              </div>

              <p
                role="alert"
                className="mt-5 rounded-[8px] border border-[#E5E2DC] bg-[#F8EEED] px-4 py-3 text-[15.5px] font-medium leading-[1.6] text-[#B91C1C]"
              >
                {discharge.emergency_line}
              </p>

              <p className="mt-6 border-t border-[#E5E2DC] pt-3 text-[11.5px] text-[#57534E]">{discharge.footer_note}</p>
            </>
          )}
        </div>
      </section>
    </div>
  );
}
