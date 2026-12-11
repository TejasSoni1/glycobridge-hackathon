// ---------------------------------------------------------------------------
// GlycoBridge — exact API contract & component prop interfaces.
// The FastAPI backend (VITE_API_URL) serves these shapes; when it is offline,
// src/data/fallbackData.ts serves identical shapes so the app is fully
// interactive on Firebase Hosting ("Demo Snapshot" mode).
// ---------------------------------------------------------------------------

export type ApiMode = 'live' | 'demo';
/** Provenance the backend reports for a served result. */
export type BackendMode = 'live' | 'cached' | 'fallback';
export type Severity = 'critical' | 'caution' | 'stable' | 'info';
export type ViewMode = 'workstation' | 'discharge';
export type AuditTab = 'thinking' | 'rerank' | 'parse' | 'voice' | 'note';
export type DischargeLanguage = 'en' | 'hi' | 'pa' | 'gu' | 'fr';

// --------------------------- Shell modes & acts -------------------------------
/** Guided 5-act demo (default) vs the dense workstation escape hatch (§4.1). */
export type AppMode = 'guided' | 'workstation';
/** Zero-based act index: 0 Risk Reveal · 1 Lenses · 2 Orders · 3 Patient · 4 Glass Box. */
export type ActIndex = 0 | 1 | 2 | 3 | 4;
export const ACT_COUNT = 5;

// ------------------------------ GET /api/health ------------------------------
export interface HealthInfo {
  status: string;
  cohere_configured: boolean;
  stage1_model: string;
  models: string[];
}

// ------------------------------ GET /api/cases -------------------------------
export interface CaseSummary {
  case_id: string;
  name: string; // "Mrs. Gupta"
  age_sex: string; // "72F"
  label: string; // "ADHF/AKI on CKD"
  country: 'CA' | 'IN';
  unit_system: 'SI' | 'mg/dL';
  default_case?: boolean;
}

// --------------------- POST /api/analyze-note (Stage 1) ----------------------
export interface VitalsItem {
  label: string; // "Glu"
  value: string; // "4.3"
  unit?: string; // "mmol/L"
  flag?: Severity;
  note?: string; // "Poor PO ×3d"
}

export interface ShapDriver {
  feature: string; // "eGFR (CKD-EPI)"
  value_si: string; // "19"
  unit: string; // "mL/min/1.73m²"
  cohort_ref: string; // "cohort median 84"
  contribution: number; // +0.68 raises risk, −0.31 lowers risk
  modifiable: boolean;
  lever?: LeverKey; // which titration lever controls this driver
}

export interface HazardPoint {
  t: number; // hours post-admission: 0, 8, 24, 48, 72
  p: number; // cumulative 72h hypoglycemia probability 0..1
  lo: number; // 90% conformal lower bound 0..1
  hi: number; // 90% conformal upper bound 0..1
}

export interface ShrMetrics {
  admission_glucose: number; // 4.3 mmol/L
  chronic_eag: number; // 8.06 mmol/L (rendered "8.1" — spec §1.10/§7.6)
  ratio: number; // 0.53
  below_setpoint_pct: number; // 47
  threshold: number; // 4.0 mmol/L
}

export interface Guardrail {
  severity: Severity;
  code: string; // "HOLD_METFORMIN"
  title: string; // "Hold metformin — eGFR < 30"
  rationale: string; // exact clinical rationale
}

export interface LabOrder {
  order: string; // "Stat serum ketones (BHB)"
  rationale: string;
  narrows_interval: boolean;
  imputed?: boolean; // derived from Stage 1 imputed_fields
}

export interface Citation {
  index: number; // [1]
  country: 'CA' | 'IN';
  guideline: string; // "Diabetes Canada CPG 2018"
  chapter: string;
  passage: string; // verbatim retrieved passage
  relevance: number; // rerank-v5.0-pro score 0..1
  url?: string;
}

export interface Stage1Telemetry {
  auroc: number;
  auprc: number;
  brier: number;
  ece: number;
  model_artifact: string;
  imputed_fields: string[];
}

export type LeverKey =
  | 'hold_metformin'
  | 'hold_empagliflozin'
  | 'hold_sulfonylurea'
  | 'q4h_poct_monitoring'
  | 'glargine_units';

export interface Interventions {
  hold_metformin: boolean;
  hold_empagliflozin: boolean;
  hold_sulfonylurea: boolean;
  q4h_poct_monitoring: boolean;
  glargine_units: number; // 0 .. baseline
}

export interface MedicationState {
  metformin: boolean;
  empagliflozin: boolean;
  sulfonylurea: boolean;
  sulfonylurea_name?: string; // "Glimepiride 4 mg BID"
  linagliptin: boolean;
  glargine_baseline_units: number; // 16 for Mrs. Gupta
}

export interface Analysis {
  case_id: string;
  patient: string; // "Mrs. Gupta · 72F"
  probability_72h: number; // 0.448 (live-verified Mrs. Gupta — spec §7.6)
  conformal_interval_90: [number, number]; // [0.29, 0.55]
  severity: Severity;
  peak_risk_window: string; // "8–24h"
  cohort_percentile: number; // 96
  gim_median: number; // 0.025
  action_threshold: number; // 0.15
  shr: ShrMetrics;
  hazard: HazardPoint[];
  drivers: ShapDriver[];
  guardrails: Guardrail[];
  lab_orders: LabOrder[];
  citations: Citation[];
  guideline_synthesis: string; // paragraph containing [1][2] markers
  assessment_summary: string; // patient-facing summary (feeds translate + ask)
  admission_note: string;
  vitals_strip: VitalsItem[];
  meds: MedicationState;
  stage1: Stage1Telemetry;
  unit_badges: UnitConversion[];
}

// ------------------ POST /api/counterfactual (Command A) ---------------------
export interface CounterfactualResult {
  probability: number; // re-scored 0.448 -> 0.256
  delta_pts: number; // -24 (percentage points)
  interval: [number, number];
  hazard: HazardPoint[]; // counterfactual trajectory
  rationale?: string; // cited rationale when synthesize_rationale=true
  rationale_citations?: Citation[];
}

// ----------------- POST /api/reasoning-audit (Audit Drawer) ------------------
export interface ToolCall {
  tool: string; // "stage1_predict"
  args_summary: string;
  result_summary: string;
  latency_ms: number;
}

export interface ReasoningAudit {
  thinking_model: string; // "north-internal-experimental"
  synthesis_model: string; // "command-a-plus-05-2026"
  thinking: string; // clinical reasoning trace (c.type == "thinking")
  tool_calls: ToolCall[];
  telemetry: { label: string; value: string }[];
  rerank: RerankCandidate[];
}

export interface RerankCandidate {
  id: string;
  country: 'CA' | 'IN';
  guideline: string;
  chapter: string;
  passage: string;
  embed_score: number; // embed-v5.0-pro (2048-d) similarity 0..1
  rerank_score: number; // rerank-v5.0-pro score 0..1
  selected: boolean; // top-4 survivors
}

// ------------------- POST /api/parse-sample-slip & document -------------------
export interface ParsedSlipField {
  analyte: string; // "Fasting Blood Sugar"
  value_raw: string; // "202"
  unit_raw: string; // "mg/dL"
  value_si: string; // "11.2"
  unit_si: string; // "mmol/L"
  conversion: string; // "202 mg/dL × 0.0555 = 11.2 mmol/L"
  flag?: Severity;
}

export interface ParsedSlip {
  source: string; // "Lifeline Diagnostics Laboratory — Mumbai"
  patient_meta: string; // "Mr. Rajesh Patel · 68/M"
  fields: ParsedSlipField[];
}

// --------------------- POST /api/transcribe-sample & audio --------------------
export interface Transcript {
  text: string;
  language: string; // "en" | "hi" | ...
  model: string; // "cohere-transcribe-03-2026"
  duration_sec?: number;
}

// ---------------------- POST /api/translate-discharge ------------------------
export interface DischargeSection {
  heading: string;
  body?: string;
  bullets?: string[];
}

export interface DischargeContent {
  language: DischargeLanguage;
  language_name: string; // "हिन्दी Hindi"
  title: string;
  patient_line: string;
  paused_meds_heading: string; // "Medications Paused in Hospital" (localized)
  paused_meds: { med: string; instruction: string }[];
  warning_heading: string;
  warning_items: string[];
  emergency_line: string;
  rescue_heading: string;
  rescue_note: string;
  rescue_items: { item: string; amount: string }[];
  recheck_line: string;
  footer_note: string;
  when_to_seek_help?: string; // Rule-of-15 escalation advice
  summary_text?: string; // plain summary in `language`; '' when the live translation failed
  translation_mode?: BackendMode;
}

// -------------------------- POST /api/ask-clinical ---------------------------
export interface ClinicalAnswer {
  answer: string; // grounded text containing [n] markers
  citations: Citation[];
}

// ------------------- POST /api/voice-command (hands-free control) ------------
/** One workstation mutation returned by voice / typed command intent routing. */
export type VoiceAction =
  | { type: 'toggle_lever'; lever: LeverKey; value: boolean }
  | { type: 'set_glargine'; units: number }
  | { type: 'rerank_drivers'; lens: Exclude<RerankLens, 'ml'>; query?: string }
  | { type: 'show_discharge'; language: DischargeLanguage }
  | { type: 'ask_clinical'; question: string };

export interface VoiceCommandResult {
  transcript: string; // exact recognized/typed text
  actions: VoiceAction[]; // dispatched onto the live workstation
  models: string[]; // e.g. ["cohere-transcribe-03-2026", "command-a-plus-05-2026"]
  mode: ApiMode;
  source?: BackendMode;
}

// ------------------- POST /api/rerank-drivers (Rerank v5.0) ------------------
/** Clinical lens over the SHAP tornado — Rerank v5.0 dynamic driver ordering. */
export type RerankLens = 'ml' | 'modifiable' | 'renal' | 'overnight' | 'custom';

export interface RerankEntry {
  feature: string; // must match an Analysis.drivers feature
  relevance: number; // rerank-v5.0-pro score 0..1
  rationale: string; // 1-line clinical rationale (tooltip)
}

export interface RerankResult {
  lens: RerankLens;
  order: RerankEntry[]; // drivers in new rank order
  model: string; // "rerank-v5.0-pro"
  source?: BackendMode;
}

/** Right-column plan card tab — voice commands can auto-switch here. */
export type PlanTab = 'plan' | 'labs' | 'ask';

// ------------------------- Unit conversion badges ---------------------------
export interface UnitConversion {
  label: string; // "mg/dL → mmol/L"
  detail: string; // "202 → 11.2"
}

// ============================================================================
// Component prop interfaces — the wiring contract for App.tsx.
// ============================================================================

export interface ClinicalHeaderProps {
  cases: CaseSummary[];
  activeCaseId: string;
  onSelectCase: (id: string) => void;
  view: ViewMode;
  onViewChange: (v: ViewMode) => void;
  apiMode: ApiMode;
  vitals: VitalsItem[];
  unitBadges: UnitConversion[];
  onQuickIntake: (kind: 'note' | 'slip' | 'voice') => void;
  onOpenAudit: () => void;
  onVoiceExecute: (result: VoiceCommandResult) => void;
  busy?: boolean;
  /** Guided vs workstation shell (§4.4) — drives the header's small mode text-button. */
  mode: AppMode;
  onModeChange: (m: AppMode) => void;
}

export interface VerdictCardProps {
  analysis: Analysis;
  cf: CounterfactualResult | null; // active counterfactual, if levers moved
}

export interface HazardChartProps {
  analysis: Analysis;
  cf: CounterfactualResult | null;
  /** §5: 'full' = workstation axes+tooltip · 'spark' = serene Act-1 curve ·
   *  'redraw' = Act-3 supporting redraw (labels live in Act 1). */
  density?: 'full' | 'spark' | 'redraw';
}

export interface DriversCardProps {
  analysis: Analysis;
  interventions: Interventions;
  onInterventionsChange: (iv: Interventions) => void;
  cf: CounterfactualResult | null;
  synth: {
    status: 'idle' | 'loading' | 'done' | 'error';
    rationale?: string;
    citations?: Citation[];
    source: ApiMode;
  };
  onSynthesizeRationale: () => void;
  lens: RerankLens;
  onLensChange: (lens: RerankLens, query?: string) => void;
}

export interface PlanCardProps {
  analysis: Analysis;
  onAsk: (question: string) => Promise<ClinicalAnswer>;
  apiMode: ApiMode;
  askState: { status: 'idle' | 'loading' | 'done' | 'error'; answer?: ClinicalAnswer; question?: string };
  onTranscribeAudio: (blob: Blob, language: string) => Promise<Transcript>;
  activeTab: PlanTab;
  onTabChange: (tab: PlanTab) => void;
}

export interface AuditDrawerProps {
  open: boolean;
  activeTab: AuditTab;
  onTabChange: (t: AuditTab) => void;
  onClose: () => void;
  audit: ReasoningAudit | null;
  auditLoading: boolean;
  onRefreshAudit: () => void;
  caseId: string;
  caseLabel: string;
  noteText: string;
  onNoteTextChange: (t: string) => void;
  onReanalyzeNote: (note: string) => Promise<void> | void;
  onRunRiskAssessment: (slip: ParsedSlip) => void;
  onSubmitQuestion: (q: string) => void;
  onParsedSlip: (slip: ParsedSlip) => void;
  analysis: Analysis;
  reanalyzing: boolean;
}

export interface DischargeViewProps {
  analysis: Analysis;
  discharge: DischargeContent;
  language: DischargeLanguage;
  onLanguageChange: (l: DischargeLanguage) => void;
  translating: boolean;
  apiMode: ApiMode;
}

// ============================================================================
// Guided-mode act contracts — mirrors of the pinned §6.3 signatures that
// Worker B's components export. App.tsx imports B's files blind (lazy) and
// casts the loaded default export against these structural mirrors; when
// B's modules land they must match these shapes exactly.
// ============================================================================

/** Mirror of Worker B's `src/acts/Act4PatientBridge.tsx` pinned export (§6.3). */
export interface Act4Props {
  analysis: Analysis; // active case analysis — acts mount only when non-null
  apiMode: ApiMode; // 'live' | 'demo' — feeds the whisper
  caseLabel: string; // "Mrs. Gupta · 72F · ADHF/AKI on CKD"
  isActive: boolean; // true while this act owns the viewport
}

/** Mirror of Worker B's `src/acts/Act5GlassBox.tsx` pinned export (§6.3). */
export interface Act5Props extends Act4Props {
  caseId: string; // active case for the lazy audit fetch
  onAskClinical?: (q: string) => void; // optional bridge back to shell ask flow
}

/** Mirror of Worker B's `src/components/DemoRail.tsx` pinned export (§6.3). */
export interface DemoRailProps {
  act: number; // 0..4
  actCount: number; // 5
  onActChange: (act: number) => void;
  mode: 'guided' | 'workstation';
  onModeChange: (m: 'guided' | 'workstation') => void;
  cases: CaseSummary[];
  activeCaseId: string;
  onSelectCase: (id: string) => void;
  whisper: string; // shell-computed per-act whisper string
}
