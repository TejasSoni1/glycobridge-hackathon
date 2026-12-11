// ---------------------------------------------------------------------------
// GlycoBridge API client. Every call tries the live FastAPI backend
// (VITE_API_URL, default http://localhost:8000) and silently falls back to the
// cached demo snapshot, returning the mode so the header pill can show
// "Live Cohere API" vs "Demo Snapshot".
// ---------------------------------------------------------------------------

import {
  fallbackAnalyses,
  fallbackAudit,
  fallbackCases,
  fallbackClinicalAnswer,
  fallbackCounterfactualRationale,
  fallbackDischarge,
  fallbackHealth,
  fallbackSlip,
  fallbackTranscripts,
} from '../data/fallbackData';
import type {
  Analysis,
  ApiMode,
  BackendMode,
  CaseSummary,
  ClinicalAnswer,
  Citation,
  CounterfactualResult,
  DischargeContent,
  DischargeLanguage,
  HealthInfo,
  Interventions,
  ParsedSlip,
  ReasoningAudit,
  RerankLens,
  RerankResult,
  ShapDriver,
  Transcript,
  VoiceAction,
  VoiceCommandResult,
} from '../types';
import { localRerankDrivers, localVoiceResult } from './voice';

const API_URL_STORAGE_KEY = 'glycobridge.api-url';
const LOCAL_API_URL = 'http://localhost:8000';

/** Trim trailing slashes so `${base}${path}` never yields `//api/...`. */
function trimTrailingSlashes(url: string): string {
  return url.replace(/\/+$/, '');
}

/**
 * Compiled default base URL.
 *
 * 1. VITE_API_URL wins when the build sets one.
 * 2. In a browser that is neither Vite dev (:5173) nor Firebase Hosting, the
 *    UI and the FastAPI backend share one origin (e.g. a single
 *    `cloudflared tunnel --url http://127.0.0.1:8000`, which serves
 *    app/frontend/dist from FastAPI). Return '' so fetch('/api/…') is
 *    same-origin — no CORS preflight, no mixed content.
 * 3. Otherwise (Vite dev, Firebase Hosting, SSR/tests) talk to localhost:8000.
 */
const DEFAULT_API_URL = ((): string => {
  const envUrl = (import.meta.env.VITE_API_URL as string | undefined)?.trim();
  if (envUrl) return trimTrailingSlashes(envUrl);
  if (typeof window !== 'undefined') {
    const { hostname, port } = window.location;
    const onViteDev = port === '5173';
    const onFirebaseHosting =
      hostname.endsWith('.web.app') || hostname.endsWith('.firebaseapp.com');
    if (!onViteDev && !onFirebaseHosting) return '';
  }
  return LOCAL_API_URL;
})();

/**
 * Base URL of the FastAPI backend. A localStorage override (set through the
 * Live/Demo status pill) wins, so judges can point the Firebase-hosted app at
 * a live backend tunnel without a rebuild; otherwise the compiled default
 * above applies (same-origin when FastAPI serves the built SPA).
 */
export function getApiBaseUrl(): string {
  try {
    const override = localStorage.getItem(API_URL_STORAGE_KEY)?.trim();
    if (override) return trimTrailingSlashes(override);
  } catch {
    // storage unavailable — fall through to the compiled default
  }
  return DEFAULT_API_URL;
}

export function setApiBaseUrl(url: string | null): void {
  try {
    if (url && url.trim()) localStorage.setItem(API_URL_STORAGE_KEY, url.trim());
    else localStorage.removeItem(API_URL_STORAGE_KEY);
  } catch {
    // storage unavailable — fall back to the compiled default silently
  }
}

/**
 * Case-id normalizer — the live backend serves 'mrs-gupta'/'mr-patel'/
 * 'mrs-chen' while local state may hold 'gupta'/'patel'/'chen' (or vice
 * versa). Honorific prefixes never block an active-case match.
 */
export function normalizeCaseId(id: string): string {
  return id.toLowerCase().replace(/^(mrs|mr|ms|dr)[.-]/, '');
}

/** Find the served case summary matching an id in either naming scheme. */
export function findCase(cases: CaseSummary[], id: string): CaseSummary | undefined {
  const norm = normalizeCaseId(id);
  return cases.find((c) => normalizeCaseId(c.case_id) === norm);
}

/** 44.8% — one decimal kept only when needed, matching VerdictCard. */
function pctFine(v: number): string {
  const s = (v * 100).toFixed(1);
  return `${s.endsWith('.0') ? s.slice(0, -2) : s}%`;
}

/**
 * Browser recordings arrive as WebM/Opus, which cohere-transcribe rejects
 * (flac/mp3/ogg/wav only). Decode and re-encode as 16 kHz mono 16-bit WAV;
 * on any decode failure the original blob is sent and the backend tries.
 */
async function toWav(blob: Blob): Promise<Blob> {
  if (blob.type.includes('wav') || typeof OfflineAudioContext === 'undefined') return blob;
  try {
    const decodeCtx = new OfflineAudioContext(1, 1, 16000);
    const decoded = await decodeCtx.decodeAudioData(await blob.arrayBuffer());
    const rate = 16000;
    const ctx = new OfflineAudioContext(1, Math.max(1, Math.ceil(decoded.duration * rate)), rate);
    const src = ctx.createBufferSource();
    src.buffer = decoded;
    src.connect(ctx.destination);
    src.start();
    const pcm = (await ctx.startRendering()).getChannelData(0);

    const view = new DataView(new ArrayBuffer(44 + pcm.length * 2));
    const ascii = (offset: number, s: string) => [...s].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
    ascii(0, 'RIFF');
    view.setUint32(4, 36 + pcm.length * 2, true);
    ascii(8, 'WAVE');
    ascii(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, rate, true);
    view.setUint32(28, rate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    ascii(36, 'data');
    view.setUint32(40, pcm.length * 2, true);
    pcm.forEach((x, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, x)) * 0x7fff, true));
    return new Blob([view.buffer], { type: 'audio/wav' });
  } catch {
    return blob;
  }
}

export interface ApiResult<T> {
  data: T;
  mode: ApiMode;
}

async function tryJson(path: string, init?: RequestInit, timeoutMs = 15000): Promise<unknown> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${getApiBaseUrl()}${path}`, { ...init, signal: controller.signal });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return await res.json();
  } finally {
    clearTimeout(timer);
  }
}

async function withFallback<T>(live: () => Promise<T>, fallback: () => T): Promise<ApiResult<T>> {
  try {
    return { data: await live(), mode: 'live' };
  } catch {
    return { data: fallback(), mode: 'demo' };
  }
}

const jsonInit = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body ?? {}),
});

export const api = {
  health(): Promise<ApiResult<HealthInfo>> {
    return withFallback(() => tryJson('/api/health') as Promise<HealthInfo>, () => fallbackHealth);
  },

  cases(): Promise<ApiResult<CaseSummary[]>> {
    return withFallback(
      async () => ((await tryJson('/api/cases')) as { cases: CaseSummary[] }).cases,
      () => fallbackCases,
    );
  },

  analyzeNote(caseId: string, noteText?: string, forceRefresh = false): Promise<ApiResult<Analysis>> {
    return withFallback(
      () =>
        tryJson('/api/analyze-note', jsonInit({ case_id: caseId, note_text: noteText, force_refresh: forceRefresh })) as Promise<Analysis>,
      () => fallbackAnalyses[normalizeCaseId(caseId)] ?? fallbackAnalyses.gupta,
    );
  },

  async counterfactual(
    analysis: Analysis,
    interventions: Interventions,
    cf: CounterfactualResult,
  ): Promise<ApiResult<{ probability: number; delta_pts: number; rationale: string; citations: Citation[] }>> {
    const fallback = () => {
      const r = fallbackCounterfactualRationale(analysis.probability_72h * 100, cf.probability * 100, analysis.case_id);
      return { probability: cf.probability, delta_pts: cf.delta_pts, rationale: r.rationale, citations: r.citations };
    };
    try {
      const data = (await tryJson(
        '/api/counterfactual',
        jsonInit({ base_features: analysis, interventions, synthesize_rationale: true }),
        25000,
      )) as { probability: number; delta_pts: number; rationale?: string; rationale_citations?: Citation[] };
      if (typeof data.rationale === 'string' && data.rationale.trim()) {
        // The on-screen number is the local re-score (cf); keep the evidence
        // text quoting the same figures the verdict shows.
        const rationale = data.rationale.replace(
          /from \d+(?:\.\d+)?% to \d+(?:\.\d+)?% \([+-]?\d+ points\)/,
          `from ${pctFine(analysis.probability_72h)} to ${pctFine(cf.probability)} (${cf.delta_pts > 0 ? '+' : ''}${cf.delta_pts} points)`,
        );
        return {
          data: { probability: cf.probability, delta_pts: cf.delta_pts, rationale, citations: data.rationale_citations ?? [] },
          mode: 'live',
        };
      }
      return { data: fallback(), mode: 'demo' };
    } catch {
      return { data: fallback(), mode: 'demo' };
    }
  },

  reasoningAudit(caseId: string): Promise<ApiResult<ReasoningAudit>> {
    return withFallback(
      () => tryJson('/api/reasoning-audit', jsonInit({ case_id: caseId })) as Promise<ReasoningAudit>,
      () => fallbackAudit[normalizeCaseId(caseId)] ?? fallbackAudit.gupta,
    );
  },

  parseSampleSlip(): Promise<ApiResult<ParsedSlip>> {
    return withFallback(() => tryJson('/api/parse-sample-slip', jsonInit({})) as Promise<ParsedSlip>, () => fallbackSlip);
  },

  parseDocument(file: File): Promise<ApiResult<ParsedSlip>> {
    const fallback = () => fallbackSlip;
    const live = async () => {
      const form = new FormData();
      form.append('file', file);
      return (await tryJson('/api/parse-document', { method: 'POST', body: form }, 30000)) as ParsedSlip;
    };
    return withFallback(live, fallback);
  },

  transcribeSample(language: string): Promise<ApiResult<Transcript>> {
    return withFallback(
      () => tryJson('/api/transcribe-sample', jsonInit({ language })) as Promise<Transcript>,
      () => fallbackTranscripts[language] ?? fallbackTranscripts.en,
    );
  },

  transcribeAudio(file: Blob, language: string): Promise<ApiResult<Transcript>> {
    const live = async () => {
      const form = new FormData();
      const upload = await toWav(file);
      form.append('file', upload, upload.type.includes('wav') ? 'round.wav' : 'round.webm');
      form.append('language', language);
      return (await tryJson('/api/transcribe-audio', { method: 'POST', body: form }, 30000)) as Transcript;
    };
    return withFallback(live, () => fallbackTranscripts[language] ?? fallbackTranscripts.en);
  },

  translateDischarge(caseId: string, language: DischargeLanguage): Promise<ApiResult<DischargeContent>> {
    const fallback = () =>
      fallbackDischarge[normalizeCaseId(caseId)]?.[language] ?? fallbackDischarge[normalizeCaseId(caseId)]?.en ?? fallbackDischarge.gupta.en!;
    // The backend builds the card and its plain summary from the case's own
    // features; sending snapshot features here would narrate the wrong patient.
    const live = async () =>
      (await tryJson('/api/translate-discharge', jsonInit({ case_id: caseId, target_language: language }), 20000)) as DischargeContent;
    return withFallback(live, fallback);
  },

  askClinical(question: string, caseId: string): Promise<ApiResult<ClinicalAnswer>> {
    const fallback = () => fallbackClinicalAnswer(question, caseId);
    const live = async () => {
      const a = fallbackAnalyses[normalizeCaseId(caseId)] ?? fallbackAnalyses.gupta;
      return (await tryJson(
        '/api/ask-clinical',
        jsonInit({ question, case_id: caseId, features: a }),
        25000,
      )) as ClinicalAnswer;
    };
    return withFallback(live, fallback);
  },

  /**
   * POST /api/voice-command — cohere-transcribe-03-2026 → command-a-plus-05-2026
   * intent routing. `presetId` names the 1-click bedside preset chip so the
   * live backend can route its exact demo command. When the backend is
   * offline (or does not serve the route yet) the local parser in lib/voice.ts
   * resolves the same action set, so hands-free control always works in Demo
   * Snapshot mode.
   */
  voiceCommand(transcript: string, caseId: string, presetId?: string): Promise<ApiResult<VoiceCommandResult>> {
    const fallback = (): VoiceCommandResult => ({ ...localVoiceResult(transcript), mode: 'demo' });
    const live = async (): Promise<VoiceCommandResult> => {
      const body: Record<string, unknown> = { transcript, case_id: caseId };
      if (presetId) body.preset_id = presetId;
      const raw = (await tryJson(
        '/api/voice-command',
        jsonInit(body),
        20000,
      )) as Omit<VoiceCommandResult, 'mode'> & { actions?: unknown; models_used?: unknown; mode?: BackendMode };
      // Defensive normalize: translate the backend's {type, payload} plan
      // (and any flat legacy shape) into our exact VoiceAction union.
      const actions = normalizeVoiceActions(raw.actions);
      const routedLocally = actions.length === 0;
      const models =
        Array.isArray(raw.models) && raw.models.length > 0
          ? raw.models
          : Array.isArray(raw.models_used) && raw.models_used.length > 0
            ? (raw.models_used as string[])
            : ['command-a-plus-05-2026'];
      return {
        transcript: typeof raw.transcript === 'string' && raw.transcript ? raw.transcript : transcript,
        actions: routedLocally ? fallback().actions : actions,
        models,
        mode: routedLocally ? 'demo' : 'live',
        source: routedLocally ? undefined : raw.mode,
      };
    };
    return withFallback(live, fallback);
  },

  /**
   * POST /api/rerank-drivers — rerank-v5.0-pro dynamic driver ordering for a
   * clinical lens. Instant local semantic fallback keeps Demo Snapshot fully
   * interactive.
   */
  rerankDrivers(
    caseId: string,
    lens: RerankLens,
    drivers: ShapDriver[],
    query?: string,
  ): Promise<ApiResult<RerankResult>> {
    const fallback = () => localRerankDrivers(drivers, lens, query);
    const live = async () => {
      const raw = (await tryJson(
        '/api/rerank-drivers',
        jsonInit({
          case_id: caseId,
          lens: lens === 'ml' ? 'shap' : lens,
          query: query ?? null,
          drivers: drivers.map((d) => ({
            feature: d.feature,
            value: parseFloat(d.value_si) || 0,
            unit: d.unit,
            reference: d.cohort_ref,
            shap: d.contribution,
            modifiable: d.modifiable,
          })),
        }),
        15000,
      )) as {
        ordered_drivers?: { feature: string; rerank_score: number; clinical_rationale: string }[];
        model?: string;
        mode?: BackendMode;
      };
      if (Array.isArray(raw.ordered_drivers) && raw.ordered_drivers.length > 0) {
        return {
          lens,
          model: raw.model || 'rerank-v5.0-pro',
          source: raw.mode,
          order: raw.ordered_drivers.map((od) => ({
            feature: od.feature,
            relevance: od.rerank_score,
            rationale: od.clinical_rationale,
          })),
        };
      }
      return fallback();
    };
    return withFallback(live, fallback);
  },
};

const BOOL_LEVERS = ['hold_metformin', 'hold_empagliflozin', 'hold_sulfonylurea', 'q4h_poct_monitoring'] as const;
const DISCHARGE_LANGS = ['en', 'hi', 'pa', 'gu', 'fr'] as const;

/**
 * Keep only actions that match the VoiceAction union contract. The live
 * backend plan arrives as {type, payload} entries ('set_interventions',
 * 'set_driver_lens', 'switch_view', 'ask_clinical', …) — each is translated
 * into the frontend union so a live route applies real Cohere-routed
 * actions; flat legacy shapes still pass straight through.
 */
function normalizeVoiceActions(actions: unknown): VoiceAction[] {
  if (!Array.isArray(actions)) return [];
  const out: VoiceAction[] = [];
  for (const a of actions) {
    if (typeof a !== 'object' || a === null) continue;
    const act = a as Record<string, unknown>;
    switch (act.type) {
      // Flat legacy shapes — direct union matches.
      case 'toggle_lever':
      case 'set_glargine':
      case 'rerank_drivers':
      case 'show_discharge':
        out.push(act as unknown as VoiceAction);
        break;
      // Flat legacy {type, question} and backend plan {type, payload:{question}}.
      case 'ask_clinical': {
        const p = (act.payload ?? {}) as Record<string, unknown>;
        const question =
          typeof p.question === 'string' && p.question.trim()
            ? p.question
            : typeof act.question === 'string' && act.question.trim()
              ? act.question
              : null;
        if (question) out.push({ type: 'ask_clinical', question });
        break;
      }
      // Live backend {type, payload} plan shapes.
      case 'set_interventions': {
        const p = (act.payload ?? {}) as Record<string, unknown>;
        for (const lever of BOOL_LEVERS) {
          if (typeof p[lever] === 'boolean') out.push({ type: 'toggle_lever', lever, value: p[lever] as boolean });
        }
        if (typeof p.glargine_units === 'number') out.push({ type: 'set_glargine', units: p.glargine_units });
        break;
      }
      case 'set_driver_lens': {
        const p = (act.payload ?? {}) as Record<string, unknown>;
        const lens = p.lens;
        if (lens === 'modifiable' || lens === 'renal' || lens === 'overnight' || lens === 'custom') {
          out.push({ type: 'rerank_drivers', lens, query: typeof p.query === 'string' ? p.query : undefined });
        }
        // 'shap' maps to the default 'ml' lens — nothing to switch.
        break;
      }
      case 'switch_view': {
        const p = (act.payload ?? {}) as Record<string, unknown>;
        if (p.view === 'discharge') {
          const language = DISCHARGE_LANGS.includes(p.language as (typeof DISCHARGE_LANGS)[number])
            ? (p.language as (typeof DISCHARGE_LANGS)[number])
            : 'en';
          out.push({ type: 'show_discharge', language });
        }
        break;
      }
      default:
        break;
    }
  }
  return out;
}


