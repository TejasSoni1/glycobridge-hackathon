// ---------------------------------------------------------------------------
// Suraksha (formerly GlycoBridge) API client. Every call tries the live
// FastAPI backend (VITE_API_URL, default http://localhost:8000) and silently
// falls back to the cached demo snapshot, returning the mode so the header
// pill can show "Live Cohere API" vs "Demo Snapshot".
// ---------------------------------------------------------------------------

import {
  fallbackAnalyses,
  fallbackAudit,
  fallbackCases,
  fallbackClinicalAnswer,
  fallbackCounterfactualRationale,
  fallbackDischarge,
  fallbackHealth,
  fallbackIntakePipeline,
  fallbackSlip,
  fallbackTranscripts,
} from '../data/fallbackData';
import { FALLBACK_WARD_FLOOR } from '../data/wardData';
import type {
  Analysis,
  ApiMode,
  CaseSummary,
  ClinicalAnswer,
  Citation,
  CounterfactualResult,
  DischargeContent,
  DischargeLanguage,
  HealthInfo,
  IntakePipelineResult,
  Interventions,
  ParsedSlip,
  ReasoningAudit,
  RerankLens,
  RerankResult,
  ShapDriver,
  SmsAlertRequest,
  SmsAlertResult,
  Transcript,
  WardFloorResponse,
  WardId,
  VoiceAction,
  VoiceCommandResult,
} from '../types';
import { localRerankDrivers, localVoiceResult } from './voice';
import { computeRiskScore100, riskTierFor } from './counterfactual';

// Rebrand-safe storage: the Suraksha key wins; the legacy GlycoBridge key is
// still honored so existing judge-side overrides keep working (P2 migration).
const API_URL_STORAGE_KEYS = ['suraksha.api-url', 'glycobridge.api-url'] as const;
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
    for (const key of API_URL_STORAGE_KEYS) {
      const override = localStorage.getItem(key)?.trim();
      if (override) return trimTrailingSlashes(override);
    }
  } catch {
    // storage unavailable — fall through to the compiled default
  }
  return DEFAULT_API_URL;
}

export function setApiBaseUrl(url: string | null): void {
  try {
    const [primary, ...legacy] = API_URL_STORAGE_KEYS;
    for (const key of legacy) localStorage.removeItem(key);
    if (url && url.trim()) localStorage.setItem(primary, url.trim());
    else localStorage.removeItem(primary);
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

/**
 * E.164 phone normalizer — strip spaces, dashes, parentheses and dots so a
 * live provider (Twilio/Textbelt) never receives formatted input. A leading
 * '+' is kept; a bare 10-digit NANP number gains '+1'; an 11-digit number
 * starting with '1' gains '+'. Anything else passes through unformatted so
 * international numbers stay intact. '+1-647-285-0749' → '+16472850749'.
 */
export function normalizePhoneE164(raw: string): string {
  const stripped = raw.replace(/[\s\-().]/g, '');
  if (stripped.startsWith('+')) return stripped;
  if (/^\d{10}$/.test(stripped)) return `+1${stripped}`;
  if (/^1\d{10}$/.test(stripped)) return `+${stripped}`;
  return stripped;
}

/**
 * Demo-snapshot lookup by any case-id spelling (P0-3 / P2-7) — canonical
 * 'mrs-gupta' and short 'gupta' both resolve, and never silently fall
 * through to Mrs. Gupta's record for another patient.
 */
function fallbackAnalysisFor(caseId: string): Analysis {
  return fallbackAnalyses[normalizeCaseId(caseId)] ?? fallbackAnalyses.gupta;
}

/** Static zero-PHI page PNGs bundled with the SPA (public/assets). */
const INTAKE_LOCAL_PAGE_IMAGES: Record<number, string> = {
  5: '/assets/mrs_gupta_note_p5.png',
  6: '/assets/mrs_gupta_note_p6.png',
  7: '/assets/mrs_gupta_note_p7.png',
};

/**
 * Resolve one intake page image URL (Act 0). The live backend serves page
 * renders at relative `/api/assets/...` paths — anchor those to the API base
 * so the Vite/Firebase SPA loads them from the backend origin. Anything else
 * already addressable stays as-is; a missing URL falls back to the bundled
 * static PNG for that page (demo mode always renders the bundled PNGs).
 */
function resolveIntakeImageUrl(url: string | undefined, pageNumber: number): string {
  if (typeof url === 'string' && /^(https?:)?\/\//i.test(url)) return url;
  if (typeof url === 'string' && url.startsWith('/api/assets/')) return `${getApiBaseUrl()}${url}`;
  if (typeof url === 'string' && url.startsWith('/')) return url;
  return INTAKE_LOCAL_PAGE_IMAGES[pageNumber] ?? INTAKE_LOCAL_PAGE_IMAGES[5];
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

/** Filter the full 35-bed fallback floor down to one ward (demo-mode parity
 *  with the live `?ward=` query). */
function filterWardFloor(floor: WardFloorResponse, ward: Exclude<WardId, 'all'>): WardFloorResponse {
  const beds = floor.beds.filter((b) => b.ward === ward);
  return {
    wards: floor.wards.filter((w) => w.id === ward),
    beds,
    counts: {
      total: beds.length,
      critical: beds.filter((b) => b.risk_tier === 'critical').length,
      severe: beds.filter((b) => b.risk_tier === 'severe').length,
      moderate: beds.filter((b) => b.risk_tier === 'moderate').length,
      low: beds.filter((b) => b.risk_tier === 'low').length,
    },
  };
}

/** Offline SMS fallback — compose the caregiver nudge locally and stamp it
 *  `simulated` so the UI can honestly show nothing was actually sent.
 *  Byte-identical to the SmsAlertModal preview (buildSmsPreview) for the
 *  same bed: the 0–100 Suraksha Risk Index leads, the calibrated 72h
 *  probability backs it, and the risk-stratified cadence closes (never a
 *  bare `22% chance`). */
function simulateSmsAlert(req: SmsAlertRequest): SmsAlertResult {
  const who = req.patient_label ?? req.bed_id ?? 'patient';
  const score = computeRiskScore100(req.probability_72h);
  const tier = riskTierFor(req.probability_72h).toUpperCase();
  const body =
    `[SURAKSHA ${tier}] Ward ${req.ward} Rm ${req.bed_id} (${who}): ` +
    `Risk Score ${score}/100 (${(req.probability_72h * 100).toFixed(1)}% 72h prob) ` +
    `| Cadence: ${req.poc_interval}.` +
    (req.custom_note ? ` Note: ${req.custom_note}.` : '') +
    ' Review basal insulin & hold sick-day agents in Suraksha.';
  return {
    status: 'simulated',
    provider: 'simulated',
    message_id: `sim-${Date.now().toString(36)}-${Math.floor(Math.random() * 1e6).toString(36)}`,
    to_phone: req.to_phone,
    body,
    sent_at: new Date().toISOString(),
    detail: 'Backend offline — alert simulated locally; nothing was sent.',
  };
}

/** Shape check for the backend's SmsAlertResult JSON. The delivery-failure
 *  answer (HTTP 502) carries the SAME shape with status='failed', provider =
 *  the attempted provider and detail = the carrier error — so it can be
 *  surfaced honestly instead of being masked as a demo send. */
function looksLikeSmsResult(v: unknown): v is SmsAlertResult {
  if (typeof v !== 'object' || v === null) return false;
  const r = v as Record<string, unknown>;
  return (
    (r.status === 'sent' || r.status === 'simulated' || r.status === 'failed') &&
    typeof r.provider === 'string' &&
    r.provider !== ''
  );
}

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
      () => fallbackAnalysisFor(caseId),
    );
  },

  /**
   * POST /api/counterfactual — Stage 1 re-score + Command A cited rationale
   * (P0-1). The backend returns the rationale citations under
   * `rationale_citations` (never a plain `citations` key) — accept both. The
   * local template is used ONLY when the server returns no rationale string
   * or the request itself fails, and `mode: 'live'` is stamped ONLY when the
   * server rationale is actually rendered (P2-9).
   */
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
        jsonInit({
          case_id: analysis.case_id,
          base_features: analysis,
          interventions,
          synthesize_rationale: true,
        }),
        25000,
      )) as {
        probability?: number;
        delta_pts?: number;
        rationale?: string;
        rationale_citations?: Citation[];
        citations?: Citation[];
      };
      if (typeof data.rationale === 'string') {
        const citations = Array.isArray(data.rationale_citations)
          ? data.rationale_citations
          : Array.isArray(data.citations)
            ? data.citations
            : [];
        return {
          data: {
            probability: typeof data.probability === 'number' ? data.probability : cf.probability,
            delta_pts: typeof data.delta_pts === 'number' ? data.delta_pts : cf.delta_pts,
            rationale: data.rationale,
            citations,
          },
          mode: 'live',
        };
      }
      // Server answered without a usable rationale — local template, honestly.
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

  /**
   * POST /api/intake-admission-pdf (Guided Act 0) — the live intake &
   * parsing pipeline over Mrs. Gupta's 3-page challenge admission note:
   * document → parse-v5.0 → SI feature vector → Stage 1.
   *
   * Without a `file` the JSON body `{preset: 'mrs_gupta_pdf', force_live}`
   * replays the pinned challenge PDF server-side; with a `file` the PDF or
   * image uploads as FormData so ANY real document can be parsed live when
   * a judge asks. Offline, the zero-PHI snapshot replays the same pipeline
   * (mode 'fallback') over the bundled page PNGs.
   */
  intakeAdmissionPdf(options: { file?: File; forceLive?: boolean } = {}): Promise<ApiResult<IntakePipelineResult>> {
    const { file, forceLive = false } = options;
    const fallback = (): IntakePipelineResult => ({ ...fallbackIntakePipeline, mode: 'fallback' });
    const live = async (): Promise<IntakePipelineResult> => {
      const init: RequestInit = file
        ? {
            method: 'POST',
            body: (() => {
              const form = new FormData();
              form.append('file', file);
              if (forceLive) form.append('force_live', 'true');
              return form;
            })(),
          }
        : jsonInit({ preset: 'mrs_gupta_pdf', force_live: forceLive });
      const raw = (await tryJson('/api/intake-admission-pdf', init, 45000)) as Partial<IntakePipelineResult> & {
        mode?: unknown;
      };
      if (!Array.isArray(raw.pages) || raw.pages.length === 0) throw new Error('intake: no pages');
      const pages = raw.pages.map((p) => ({ ...p, image_url: resolveIntakeImageUrl(p.image_url, p.page_number) }));
      return {
        ...fallbackIntakePipeline, // optional fields default to the verified snapshot
        ...raw,
        pages,
        // Stamp the backend's own liveness honestly (live | cached).
        mode: raw.mode === 'cached' ? 'cached' : 'live',
      };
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
      const ext = file.type.includes('webm') ? 'webm' : 'wav';
      form.append('file', file, `round.${ext}`);
      form.append('language', language);
      return (await tryJson('/api/transcribe-audio', { method: 'POST', body: form }, 30000)) as Transcript;
    };
    return withFallback(live, () => fallbackTranscripts[language] ?? fallbackTranscripts.en);
  },

  /**
   * POST /api/translate-discharge (P0-3). The live request carries the LIVE
   * analysis (never a stale snapshot of the wrong patient) — pass the active
   * case's `Analysis` via `liveAnalysis`; otherwise the normalized
   * demo-snapshot record of THIS case is sent, never silently Mrs. Gupta's
   * (P2-7).
   */
  translateDischarge(
    caseId: string,
    language: DischargeLanguage,
    liveAnalysis?: Analysis,
  ): Promise<ApiResult<DischargeContent>> {
    const key = normalizeCaseId(caseId);
    const fallback = () =>
      fallbackDischarge[key]?.[language] ?? fallbackDischarge[key]?.en ?? fallbackDischarge.gupta.en!;
    const live = async () => {
      const a = liveAnalysis ?? fallbackAnalysisFor(caseId);
      const data = (await tryJson(
        '/api/translate-discharge',
        jsonInit({ case_id: caseId, features: a, assessment_summary: a.assessment_summary, target_language: language }),
        20000,
      )) as DischargeContent;
      return data;
    };
    return withFallback(live, fallback);
  },

  /** POST /api/ask-clinical — grounded Q&A; live analysis beats the snapshot. */
  askClinical(question: string, caseId: string, liveAnalysis?: Analysis): Promise<ApiResult<ClinicalAnswer>> {
    const key = normalizeCaseId(caseId);
    const fallback = () => fallbackClinicalAnswer(question, key);
    const live = async () => {
      const a = liveAnalysis ?? fallbackAnalysisFor(caseId);
      return (await tryJson(
        '/api/ask-clinical',
        jsonInit({ question, case_id: caseId, features: a, assessment_summary: a.assessment_summary }),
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
      )) as VoiceCommandResult & { actions?: unknown; models_used?: unknown; mode?: unknown };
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
        // P2-9: the backend reports its own liveness ('live'|'cached'|'fallback').
        backend_mode: typeof raw.mode === 'string' ? (raw.mode as string) : undefined,
        mode: routedLocally ? 'demo' : 'live',
      };
    };
    return withFallback(live, fallback);
  },

  /**
   * POST /api/rerank-drivers — rerank-v5.0-pro dynamic driver ordering for a
   * clinical lens (P0-2). ShapDriver is mapped onto the backend's
   * RerankDriverInput schema (extra keys are silently dropped there, so the
   * mapping must be exact), and the response's `ordered_drivers` array — not
   * `order` — carries the result plus backend `mode` ('live'|'cached'|
   * 'fallback') and per-driver `rank_delta` for the act's rank-shift chips.
   * The instant local semantic fallback keeps Demo Snapshot fully
   * interactive; when it is used the result is honestly stamped 'demo' (P2-9).
   */
  async rerankDrivers(
    caseId: string,
    lens: RerankLens,
    drivers: ShapDriver[],
    query?: string,
  ): Promise<ApiResult<RerankResult>> {
    const fallback = () => localRerankDrivers(drivers, lens, query);
    try {
      const raw = (await tryJson(
        '/api/rerank-drivers',
        jsonInit({
          case_id: caseId,
          // Frontend 'ml' (SHAP default view) maps to backend lens 'shap'.
          lens: lens === 'ml' ? 'shap' : lens,
          query: query ?? null,
          // ShapDriver -> RerankDriverInput (schemas.py): unknown keys would
          // be ignored server-side and rank on zero-valued documents.
          drivers: drivers.map((d) => ({
            feature: d.feature,
            value: Number.parseFloat(String(d.value_si)) || 0,
            unit: d.unit,
            reference: d.cohort_ref,
            shap: d.contribution,
            modifiable: d.modifiable,
          })),
        }),
        15000,
      )) as {
        model?: string;
        mode?: string;
        ordered_drivers?: Array<{
          feature?: string;
          rerank_score?: number;
          clinical_rationale?: string;
          rank_delta?: number;
          rerank_rank?: number;
          shap_rank?: number;
        }>;
      };
      if (Array.isArray(raw.ordered_drivers) && raw.ordered_drivers.length > 0) {
        return {
          data: {
            lens,
            order: raw.ordered_drivers.map((od) => ({
              feature: typeof od.feature === 'string' && od.feature ? od.feature : 'driver',
              relevance: typeof od.rerank_score === 'number' ? od.rerank_score : 0,
              rationale: typeof od.clinical_rationale === 'string' ? od.clinical_rationale : '',
              rank_delta: typeof od.rank_delta === 'number' ? od.rank_delta : undefined,
            })),
            model: typeof raw.model === 'string' && raw.model ? raw.model : 'rerank-v5.0-pro',
            backend_mode: typeof raw.mode === 'string' ? raw.mode : undefined,
          },
          mode: 'live',
        };
      }
      // Backend answered without a live ordering — honest local fallback.
      return { data: fallback(), mode: 'demo' };
    } catch {
      return { data: fallback(), mode: 'demo' };
    }
  },

  /**
   * GET /api/ward-floor — the 35-bed architectural ward map (4 wards). Pass a
   * specific ward to request just its slice server-side; offline, the
   * zero-PHI FALLBACK_WARD_FLOOR snapshot is filtered identically so Demo
   * Snapshot mode matches the live shape.
   */
  wardFloor(ward: WardId = 'all'): Promise<ApiResult<WardFloorResponse>> {
    const fallback = () =>
      ward === 'all' ? FALLBACK_WARD_FLOOR : filterWardFloor(FALLBACK_WARD_FLOOR, ward);
    const live = async () => {
      const q = ward === 'all' ? '' : `?ward=${encodeURIComponent(ward)}`;
      return (await tryJson(`/api/ward-floor${q}`)) as WardFloorResponse;
    };
    return withFallback(live, fallback);
  },

  /**
   * POST /api/alerts/sms — caregiver SMS nudge with the risk-stratified POC
   * cadence. Unlike withFallback this does NOT swallow the backend's failure
   * answer: when delivery fails the backend returns HTTP 502 with the SAME
   * SmsAlertResult JSON shape (status='failed', provider=<attempted>,
   * detail=<carrier error>), and that parsed result flows back with mode
   * 'live' so the UI can honestly show FAILED with the carrier's error
   * string. Only a network-level failure (fetch throws / abort) or a body
   * that does not parse as a recognizable SmsAlertResult falls back to the
   * local simulation, honestly stamped `simulated` — nothing is sent.
   */
  async sendSmsAlert(req: SmsAlertRequest): Promise<ApiResult<SmsAlertResult>> {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 15000);
    try {
      const res = await fetch(`${getApiBaseUrl()}/api/alerts/sms`, {
        ...jsonInit(req),
        signal: controller.signal,
      });
      let parsed: unknown = null;
      let parseable = false;
      try {
        parsed = await res.json();
        parseable = true;
      } catch {
        // body is not JSON (e.g. a proxy's HTML error page) — fall through
      }
      if (parseable && looksLikeSmsResult(parsed)) {
        // 200 with the delivered result, or 502 with the honest 'failed'
        // result — both carry the backend's own SmsAlertResult shape.
        return { data: parsed, mode: 'live' };
      }
      return { data: simulateSmsAlert(req), mode: 'demo' };
    } catch {
      // Network/backend unreachable — honest local simulation, last resort.
      return { data: simulateSmsAlert(req), mode: 'demo' };
    } finally {
      clearTimeout(timer);
    }
  },

  /** GET /api/alerts/sms/history — recently sent SMS alerts ([] offline). */
  smsHistory(): Promise<ApiResult<SmsAlertResult[]>> {
    return withFallback(
      () => tryJson('/api/alerts/sms/history') as Promise<SmsAlertResult[]>,
      () => [],
    );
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
