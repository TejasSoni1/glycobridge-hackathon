// ---------------------------------------------------------------------------
// Suraksha (formerly GlycoBridge) — exact API contract & component prop
// interfaces.
// The FastAPI backend (VITE_API_URL) serves these shapes; when it is offline,
// src/data/fallbackData.ts serves identical shapes so the app is fully
// interactive on Firebase Hosting ("Demo Snapshot" mode).
// ---------------------------------------------------------------------------

export type ApiMode = 'live' | 'demo';
export type Severity = 'critical' | 'caution' | 'stable' | 'info';
export type ViewMode = 'workstation' | 'discharge';
export type AuditTab = 'thinking' | 'rerank' | 'parse' | 'voice' | 'note';
export type DischargeLanguage = 'en' | 'hi' | 'pa' | 'gu' | 'fr';

// --------------------------- Shell modes & acts -------------------------------
/** Guided 5-act demo (default) vs the dense workstation escape hatch (§4.1). */
export type AppMode = 'guided' | 'workstation';
/** Zero-based act index: 0 Live Intake · 1 Risk Reveal · 2 Lenses · 3 Orders · 4 Patient · 5 Glass Box. */
export type ActIndex = 0 | 1 | 2 | 3 | 4 | 5;
export const ACT_COUNT = 6;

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

/**
 * One step of the Act 3 bedside action flow (hold → reduce → monitor →
 * rescue). `lever_key` links the step to the matching titration lever so the
 * flowchart and the sliders stay in sync; `citation_idx` points into
 * `Analysis.citations` (1-based, matching the `[n]` markers).
 */
export interface ActionFlowNode {
  id: string;
  step_type: 'hold' | 'reduce' | 'monitor' | 'rescue';
  title: string;
  detail: string;
  lever_key?: string;
  citation_idx?: number;
}

export interface Analysis {
  case_id: string;
  patient: string; // "Mrs. Gupta · 72F"
  probability_72h: number; // 0.153 (calibrated Mrs. Gupta — GlucoGuard ensemble)
  conformal_interval_90: [number, number]; // [0.086, 0.257] (±0.65 logit)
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
  action_flow?: ActionFlowNode[];
  /** Risk-stratified monitoring cadence (computed locally from probability_72h). */
  monitoring_cadence?: MonitoringCadence;
}

// ------------------ POST /api/counterfactual (Command A) ---------------------
export interface CounterfactualResult {
  probability: number; // re-scored 0.153 -> 0.062 (logit-space shift)
  delta_pts: number; // -9.1 (percentage points, one decimal)
  interval: [number, number];
  hazard: HazardPoint[]; // counterfactual trajectory
  rationale?: string; // cited rationale when synthesize_rationale=true
  rationale_citations?: Citation[];
  /** Re-stratified cadence for the re-scored probability (live-updates with sliders). */
  monitoring_cadence?: MonitoringCadence;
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
  citations?: Citation[]; // retrieval evidence chips backing the audit (P1-4)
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

// ----------------- POST /api/intake-admission-pdf (Guided Act 0) -------------
// Live intake & parsing pipeline: Mrs. Gupta's 3-page challenge admission
// note (Diabetes Challenge.pdf pp. 5–7) → parse-v5.0 → Canadian SI feature
// vector → Stage 1 ML engine. Served live by the backend or replayed from the
// zero-PHI demo snapshot (src/data/fallbackData.ts).

/** One parsed page of the admission PDF. */
export interface IntakePage {
  page_number: number; // 5 | 6 | 7 — within Diabetes Challenge.pdf
  label: string; // "HPI & Meds"
  image_url: string; // backend /api/assets/... or local /assets/mrs_gupta_note_p5.png
  markdown_snippet: string; // verbatim parse-v5.0 markdown excerpt for the page
  highlights: string[]; // key OCR/table lines extracted from this page
}

export type IntakePipelineStageId = 'document' | 'parse' | 'extract' | 'stage1';
export type IntakePipelineStageStatus = 'pending' | 'running' | 'done';

/** One node of the 4-stage intake workflow diagram. */
export interface IntakePipelineStage {
  id: IntakePipelineStageId;
  label: string; // "Cohere parse-v5.0"
  model: string; // "parse-v5.0" · "stage1_engine" · …
  status: IntakePipelineStageStatus;
  latency_ms: number;
  metric: string; // "3 pages" · "OCR + tables" · "20 features · SHR 0.53" · "15.3%"
}

/** One extracted SI feature with clickable page provenance. */
export interface IntakeFeatureItem {
  label: string; // "Admission glucose"
  value: string; // "4.3 mmol/L"
  page: number; // 5 | 6 | 7 — provenance chip jumps the document viewer
  flag: 'danger' | 'teal' | 'neutral';
}

/** A hairline clinical signal group (Glycemic Trap · Renal & Intake Stress · …). */
export interface IntakeFeatureGroup {
  group: string;
  items: IntakeFeatureItem[];
}

/** Stage 1 model provenance — the zero-PHI weights-only artifact. */
export interface IntakeStage1ModelMeta {
  active_name: string; // "GlucoGuard Stage 1 Ensemble"
  artifact_path: string; // "models/stage1_model.json"
  cv_auroc: number; // 0.827
  test_auroc: number; // 0.827 (official hidden test set)
  test_r2: number; // 0.150 (Nagelkerke)
  test_eavg: number; // 0.014 (calibration error)
  test_slope: number; // 1.326 (conservative — no overfitting)
  swap_ready: string; // "GlucoGuard ensemble live · integrated 2026-12-11"
}

/** Stage 1 risk handoff at the end of the intake pipeline. */
export interface IntakeStage1Result {
  probability_72h: number; // 0.153
  conformal_interval_90: [number, number]; // [0.086, 0.257]
  peak_risk_window: string; // "8–24h"
  severity: Severity;
}

/** Full intake pipeline result — the Act 0 contract. */
export interface IntakePipelineResult {
  source_title: string; // "Diabetes Challenge.pdf · pp. 5–7"
  mode: 'live' | 'cached' | 'fallback';
  total_latency_ms: number;
  pages: IntakePage[];
  stages: IntakePipelineStage[];
  extracted_groups: IntakeFeatureGroup[];
  combined_markdown: string; // verbatim parse-v5.0 markdown (all pages)
  stage1_model: IntakeStage1ModelMeta;
  stage1_result: IntakeStage1Result;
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
  /** Rule-of-15 escalation advice the backend computes (rendered Act 4). */
  when_to_seek_help?: string;
  /** Grade-6 plain-language summary (localized by the live backend). */
  plain_summary?: string;
  /** Fully translated flat card text from north-small-translate-1.0. */
  translated_text?: string;
  /** Heading + rows when no medication was stopped during admission. */
  keep_meds_heading?: string;
  /** Localized "keep taking" split; absent on older snapshots (then the card
   *  derives it from English instructions). Optional for source-compat. */
  keep_meds?: Array<{ med: string; instruction: string }>;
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
  /** Backend-reported liveness ("live" | "cached" | "fallback") — P2-9 honesty. */
  backend_mode?: string;
}

// ------------------- POST /api/rerank-drivers (Rerank v5.0) ------------------
/** Clinical lens over the SHAP tornado — Rerank v5.0 dynamic driver ordering. */
export type RerankLens = 'ml' | 'modifiable' | 'renal' | 'overnight' | 'custom';

export interface RerankEntry {
  feature: string; // must match an Analysis.drivers feature
  relevance: number; // rerank-v5.0-pro score 0..1
  rationale: string; // 1-line clinical rationale (tooltip)
  /** shap_rank - rerank_rank from the backend (positive = promoted by lens). */
  rank_delta?: number;
}

export interface RerankResult {
  lens: RerankLens;
  order: RerankEntry[]; // drivers in new rank order
  model: string; // "rerank-v5.0-pro"
  /** Backend-reported liveness ("live" | "cached" | "fallback") — P2-9 honesty. */
  backend_mode?: string;
}

/** Right-column plan card tab — voice commands can auto-switch here. */
export type PlanTab = 'plan' | 'labs' | 'ask';

// ------------------- Ward floor (Pangaea ward-map view) ------------------------
export type WardId = 'all' | '4A' | '4B' | '4C' | '4D';
export type RiskTier = 'low' | 'moderate' | 'severe' | 'critical';

/** Risk-stratified monitoring cadence — one clinical tier of bedside surveillance. */
export interface MonitoringCadence {
  tier: RiskTier;
  label: string;
  poc_interval: string;
  lab_interval: string;
  labs_recommended: string[];
  escalation: string;
}

/** One architectural bed on the ward floor (synthetic, zero PHI). */
export interface WardBed {
  bed_id: string;
  room: string;
  ward: Exclude<WardId, 'all'>;
  patient_name: string;
  age_sex: string;
  diagnosis: string;
  case_id?: string;
  probability_72h: number;
  risk_tier: RiskTier;
  peak_window: string;
  admission_glucose_mmol: number;
  egfr: number;
  top_drivers: string[];
  monitoring_cadence: MonitoringCadence;
  sms_alert_recommended: boolean;
  last_sms_sent_at?: string;
}

/** Ward header card — name, attending, and tier census for one ward. */
export interface WardSummary {
  id: Exclude<WardId, 'all'>;
  name: string;
  subtitle: string;
  attending: string;
  total_beds: number;
  critical_count: number;
  severe_count: number;
  moderate_count: number;
  low_count: number;
}

/** GET /api/ward-floor — full 35-bed floor (4 wards) for the map view. */
export interface WardFloorResponse {
  wards: WardSummary[];
  beds: WardBed[];
  counts: { total: number; critical: number; severe: number; moderate: number; low: number };
}

// ------------------- SMS alerts (caregiver nudge channel) ----------------------
export interface SmsAlertRequest {
  to_phone: string;
  bed_id?: string;
  room?: string;
  ward?: string;
  case_id?: string;
  patient_label?: string;
  probability_72h: number;
  poc_interval?: string;
  custom_note?: string;
}

export interface SmsAlertResult {
  status: 'sent' | 'simulated' | 'failed';
  provider: 'twilio' | 'ntfy' | 'textbelt' | 'simulated';
  message_id: string;
  to_phone: string;
  body: string;
  sent_at: string;
  detail?: string;
}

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
