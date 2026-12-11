// ---------------------------------------------------------------------------
// actCopy.ts — Guided-mode editorial copy & constants (DESIGN_SPEC_V2 §5).
// Titles, kickers, whisper labels, microcopy and the lens segment table.
// Copy is pinned by the spec; numbers are NOT hardcoded here — every clinical
// value renders from the live Analysis contract. Zero PHI.
// ---------------------------------------------------------------------------

import type { AppMode, RerankLens } from '../types';

export interface ActMeta {
  /** Zero-based act index. */
  index: 0 | 1 | 2 | 3 | 4 | 5;
  /** Kicker banner, e.g. "01 · RISK REVEAL". */
  kicker: string;
  /** Act headline sentence (Newsreader 28px). */
  title: string;
  /** Short rail label. */
  railLabel: string;
  /** Per-act model whisper, e.g. "STAGE-1 · GLUCOGUARD ENSEMBLE · N=5,192". */
  whisper: string;
  /** Whisper under demo snapshot mode (spec §7.2 — "· DEMO SNAPSHOT" swap). */
  whisperDemoSuffix: string;
}

export const ACT_WHISPER_DEMO_SUFFIX = ' · DEMO SNAPSHOT';

const ACTS: ActMeta[] = [
  {
    index: 0,
    kicker: '01 · LIVE INTAKE',
    title: 'Three pages in. One calibrated risk out.',
    railLabel: 'Intake',
    whisper: 'PARSE-V5.0 · COMMAND-A-PLUS · STAGE-1',
    whisperDemoSuffix: ACT_WHISPER_DEMO_SUFFIX,
  },
  {
    index: 1,
    kicker: '02 · RISK REVEAL',
    title: 'Looks normal. It isn’t.',
    railLabel: 'Risk Reveal',
    whisper: 'STAGE-1 · GLUCOGUARD ENSEMBLE · N=5,192 · EAVG 0.014',
    whisperDemoSuffix: ACT_WHISPER_DEMO_SUFFIX,
  },
  {
    index: 2,
    kicker: '03 · CLINICAL LENSES',
    title: 'What matters right now?',
    railLabel: 'Lenses',
    whisper: 'RERANK-V5.0-PRO',
    whisperDemoSuffix: ACT_WHISPER_DEMO_SUFFIX,
  },
  {
    index: 3,
    kicker: '04 · BEDSIDE ORDERS',
    title: 'Prediction into prevention.',
    railLabel: 'Orders',
    whisper: 'COMMAND-A-PLUS-05-2026 · CITED SYNTHESIS',
    whisperDemoSuffix: ACT_WHISPER_DEMO_SUFFIX,
  },
  {
    index: 4,
    kicker: '05 · PATIENT BRIDGE',
    title: 'Care they can read.',
    railLabel: 'Patient',
    whisper: 'NORTH-SMALL-TRANSLATE-1.0 · EN/HI/PA/GU/FR',
    whisperDemoSuffix: ACT_WHISPER_DEMO_SUFFIX,
  },
  {
    index: 5,
    kicker: '06 · GLASS BOX',
    title: 'Every model, accounted for.',
    railLabel: 'Glass Box',
    whisper: 'NORTH-INTERNAL-EXPERIMENTAL · THINKING TRACE',
    whisperDemoSuffix: ACT_WHISPER_DEMO_SUFFIX,
  },
];

export function actMeta(index: number): ActMeta {
  return ACTS[Math.max(0, Math.min(ACTS.length - 1, index))];
}

export function actWhisper(index: number, apiMode: 'live' | 'demo'): string {
  const meta = actMeta(index);
  return apiMode === 'live' ? meta.whisper : `${meta.whisper}${meta.whisperDemoSuffix}`;
}

// ------------------------------ Act 2 lens table ------------------------------

/** RerankLens values → exact spec §5.2 display names (brief-pinned). */
export const LENS_SEGMENTS: { id: Exclude<RerankLens, 'custom' | 'ml'>; label: string }[] = [
  { id: 'modifiable', label: 'Modifiable Now' },
  { id: 'renal', label: 'Renal Clearance' },
  { id: 'overnight', label: 'Overnight Safety' },
];

export const LENS_ML_LABEL = 'SHAP Baseline';
export const LENS_CUSTOM_PROMPT = 'Ask for a focus…';

// ------------------------------ Act 3 microcopy -------------------------------

export const ORDERS_HEADING = 'ORDERS TONIGHT';
export const EVIDENCE_HEADING = 'EVIDENCE';
export const HONESTY_CAPTION = 'Still above the line — a quieter night, not zero.';
export const EVIDENCE_IDLE_LINE = 'Engage an order — cited synthesis follows.';
export const CF_INTERVAL_CAPTION = 'Band: 90% conformal prediction interval.';

// ------------------------------ Act 1 microcopy -------------------------------

export const INTAKE_SLIP_LABEL = 'Drop Indian lab slip — parse-v5.0';
export const INTAKE_VOICE_LABEL = 'Hear bedside note — transcribe-03-2026';
export const PEAK_WINDOW_LINE = 'Peak window: 8–24h — tonight.';
export const CHEN_PRESENTER_LINE = 'Same instrument, quiet night.';

// ------------------------------ Mode copy -------------------------------------

export const MODE_LABELS: Record<AppMode, string> = {
  guided: 'Guided',
  workstation: 'Workstation',
};

export const API_WHISPER: Record<'live' | 'demo', string> = {
  live: 'LIVE COHERE API',
  demo: 'DEMO SNAPSHOT',
};

export const ZERO_PHI_LINE = 'Synthetic case · Zero PHI';
