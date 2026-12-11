// ---------------------------------------------------------------------------
// Suraksha demo snapshot — cached fallback served when the FastAPI backend
// (VITE_API_URL) is unreachable, so Firebase Hosting stays fully interactive.
// ALL CASES ARE SYNTHETIC · ZERO PHI (Mrs. Gupta / Mr. Patel / Mrs. Chen).
// ---------------------------------------------------------------------------

import type {
  Analysis,
  CaseSummary,
  Citation,
  ClinicalAnswer,
  DischargeContent,
  DischargeLanguage,
  HealthInfo,
  IntakePipelineResult,
  ParsedSlip,
  ReasoningAudit,
  Transcript,
} from '../types';
import { computeMonitoringCadence, computeRiskScore100 } from '../lib/counterfactual';

export const fallbackHealth: HealthInfo = {
  status: 'ok',
  cohere_configured: true,
  stage1_model: 'models/stage1_model.json',
  models: [
    'command-a-plus-05-2026',
    'north-internal-experimental',
    'embed-v5.0-pro',
    'rerank-v5.0-pro',
    'parse-v5.0',
    'north-small-translate-1.0',
    'cohere-transcribe-03-2026',
  ],
};

export const fallbackCases: CaseSummary[] = [
  {
    case_id: 'gupta',
    name: 'Mrs. Gupta',
    age_sex: '72F',
    label: 'ADHF/AKI',
    country: 'CA',
    unit_system: 'SI',
    default_case: true,
  },
  {
    case_id: 'patel',
    name: 'Mr. Patel',
    age_sex: '68M',
    label: 'mg/dL Transfer',
    country: 'IN',
    unit_system: 'mg/dL',
  },
  {
    case_id: 'chen',
    name: 'Mrs. Chen',
    age_sex: '59F',
    label: 'Low-Risk',
    country: 'CA',
    unit_system: 'SI',
  },
];

// ------------------------- Synthetic admission notes -------------------------

export const admissionNotes: Record<string, string> = {
  gupta: `SYNTHETIC DEMO NOTE — ZERO PHI
72-year-old woman, admitted via ED with acute decompensated heart failure.
HPI: 3 days of progressive dyspnea on exertion, orthopnea, and markedly reduced oral intake (~25% of usual). Family continued ALL home diabetes medications up to admission.
PMH: Type 2 diabetes (15 years), CKD stage 5, heart failure with reduced EF (35%), hypertension, dyslipidemia.
Home meds: insulin glargine 16 units SC nightly, metformin 500 mg PO BID, empagliflozin 10 mg PO daily, linagliptin 5 mg PO daily, ramipril 5 mg PO daily, HCTZ 25 mg PO daily.
ED vitals: BP 96/58, HR 102, RR 22, SpO2 91% on room air, T 36.4C.
Labs (Canadian SI units): random glucose 4.3 mmol/L, creatinine 234 umol/L (baseline 168), eGFR 19 mL/min/1.73m2, HbA1c 6.7%, albumin 35 g/L, K+ 4.9 mmol/L, lactate 2.8 mmol/L, NT-proBNP 8420 ng/L.
Assessment: ADHF with AKI on CKD. Relative hypoglycemia suspected (glucose 4.3 vs chronic eAG 8.1 mmol/L from HbA1c 6.7%). Usual glargine dose was given this morning. Poor PO intake x3d — high risk of iatrogenic hypoglycemia.
Plan: diuresis, sick-day medication review, endocrine consult for insulin re-titration, frequent POC glucose checks.`,
  patel: `SYNTHETIC DEMO NOTE — ZERO PHI
68-year-old man, transferred from a Mumbai hospital with acute kidney injury on chronic kidney disease and sulfonylurea-associated hypoglycemia risk.
HPI: 3 days of vomiting and poor oral intake. He continued his home diabetes medications throughout. Transfer labs were reported in Indian conventional units, converted to SI below. No hypoglycemia symptoms, but he has not been monitoring glucose while unwell.
Home meds: glimepiride 2 mg PO daily, insulin glargine 22 units SC daily.
Labs (as reported, converted to SI): random glucose 76 mg/dL (4.22 mmol/L), creatinine 2.4 mg/dL (212 umol/L), eGFR 26 mL/min/1.73m2, HbA1c 7.9%, albumin 3.1 g/dL (31 g/L), K+ 4.6 mmol/L.
Assessment: AKI on CKD in an elderly man on a sulfonylurea plus basal insulin with poor intake — admission glucose 4.22 mmol/L is already 58% below his chronic set-point (SHR 0.42) — relative hypoglycemia in progress.
Plan: hold glimepiride during acute illness, reduce glargine 25-50% per renal clearance, q4h POCT glucose, repeat creatinine in 24h.`,
  chen: `SYNTHETIC DEMO NOTE — ZERO PHI
59-year-old woman, admitted electively for workup of longstanding fatigue; afebrile and eating normally.
PMH: type 2 diabetes (well controlled on metformin monotherapy), hypertension. Home meds: metformin 500 mg PO BID only. No insulin, no sulfonylurea, no SGLT2 inhibitor.
Labs (Canadian SI units): random glucose 7.8 mmol/L, HbA1c 7.1%, creatinine 82 umol/L, eGFR 68 mL/min/1.73m2, albumin 41 g/L.
Assessment: stable diagnostic workup; glucose near her usual set-point — low hypoglycemia risk. Continue home metformin.
Plan: routine daily glucose checks, regular diet.`,
};

// ------------------------------ Shared citations -----------------------------

export const fallbackCitations: Citation[] = [
  {
    index: 1,
    country: 'CA',
    guideline: 'Diabetes Canada CPG',
    chapter: 'Sick-Day Medication Management in Diabetes',
    passage:
      'Patients with diabetes should temporarily hold certain medications during acute illness with poor oral intake or dehydration — the SADMANS list: sulfonylureas, ACE inhibitors, direct renin inhibitors, metformin, angiotensin receptor blockers, NSAIDs, and SGLT2 inhibitors — because of rising risk of hypoglycemia, acute kidney injury, and euglycemic diabetic ketoacidosis.',
    relevance: 0.94,
  },
  {
    index: 2,
    country: 'CA',
    guideline: 'Diabetes Canada CPG',
    chapter: 'In-hospital Management of Diabetes',
    passage:
      'For hospitalized patients on insulin or insulin secretagogues with reduced intake, capillary point-of-care glucose should be monitored at least every 4 hours while risk is elevated. Any inpatient hypoglycemia below 4.0 mmol/L should be treated immediately with 15 g of oral fast-acting carbohydrate and rechecked within 15 minutes.',
    relevance: 0.89,
  },
  {
    index: 3,
    country: 'IN',
    guideline: 'RSSDI Clinical Practice Recommendations',
    chapter: 'Hypoglycemia in Type 2 Diabetes',
    passage:
      'Hypoglycemia is the most feared complication of glucose-lowering therapy. Older adults with reduced kidney function are at markedly increased risk, and sulfonylurea use in this population should be minimized, with dose reduction or discontinuation during intercurrent illness, reduced intake, or declining renal function.',
    relevance: 0.87,
  },
  {
    index: 4,
    country: 'IN',
    guideline: 'RSSDI Clinical Practice Recommendations',
    chapter: 'Pharmacologic Management of Type 2 Diabetes',
    passage:
      'Metformin should be dose-reduced when eGFR falls below 45 mL/min/1.73 m² and discontinued below 30 mL/min/1.73 m² because of accumulation and lactic acidosis risk. During acute kidney injury, sick-day rules apply and metformin should be held until renal function stabilizes.',
    relevance: 0.85,
  },
];

// --------------------------- Mrs. Gupta (flagship) ---------------------------

const guptaAnalysis: Analysis = {
  case_id: 'gupta',
  patient: 'Mrs. Gupta · 72F',
  probability_72h: 0.153,
  conformal_interval_90: [0.086, 0.257],
  severity: 'critical',
  peak_risk_window: '8–24h',
  cohort_percentile: 95,
  gim_median: 0.025,
  action_threshold: 0.08,
  shr: { admission_glucose: 4.3, chronic_eag: 8.1, ratio: 0.53, below_setpoint_pct: 47, threshold: 4.0 },
  hazard: [
    { t: 0, p: 0.0, lo: 0.0, hi: 0.0 },
    { t: 8, p: 0.029, lo: 0.016, hi: 0.049 },
    { t: 24, p: 0.124, lo: 0.07, hi: 0.208 },
    { t: 48, p: 0.139, lo: 0.078, hi: 0.234 },
    { t: 72, p: 0.153, lo: 0.086, hi: 0.257 },
  ],
  drivers: [
    { feature: 'Admission glucose < 6.0', value_si: '4.3', unit: 'mmol/L', cohort_ref: 'cohort p10 5.1', contribution: 1.12, modifiable: false },
    { feature: 'eGFR < 30', value_si: '19', unit: 'mL/min/1.73m²', cohort_ref: 'cohort median 84', contribution: 0.68, modifiable: false },
    { feature: 'Relative hypoglycemia (SHR)', value_si: '0.53', unit: '', cohort_ref: 'cohort IQR 0.85–1.12', contribution: 0.57, modifiable: false },
    { feature: 'Poor oral intake', value_si: 'present', unit: 'flag', cohort_ref: 'NPO/poor-PO order', contribution: 0.54, modifiable: false },
    { feature: 'Basal insulin × CKD', value_si: '16', unit: 'U', cohort_ref: 'cohort median 0', contribution: 0.49, modifiable: true, lever: 'glargine_units' },
    // Genuine +risk driver (P0 ranking fix): ADHF severity from her own labs —
    // the top-6 pool must read as real +risk clinical drivers, with the
    // low-risk DPP-4i no longer displacing a red row for a critical patient.
    { feature: 'Acute heart failure (NT-proBNP)', value_si: '8420', unit: 'ng/L', cohort_ref: 'cohort p95 3200', contribution: 0.33, modifiable: false },
  ],
  guardrails: [
    { severity: 'critical', code: 'HOLD_METFORMIN', title: 'Metformin × eGFR < 30', rationale: 'eGFR 19 + AKI — lactic acidosis risk.' },
    { severity: 'critical', code: 'HOLD_SGLT2I', title: 'SGLT2i × poor intake', rationale: 'Sick day — euglycemic DKA risk.' },
    { severity: 'caution', code: 'REDUCE_BASAL_INSULIN', title: 'Reduce glargine 20–50%', rationale: 'eGFR 19, poor intake — 16 U overshoots.' },
    { severity: 'caution', code: 'SADMANS_RAAS_DIURETIC', title: 'Hold ramipril + HCTZ', rationale: 'AKI with hypotension — worsens renal injury.' },
    { severity: 'info', code: 'RELATIVE_HYPOGLYCEMIA', title: 'SHR 0.53 — below set-point', rationale: '4.3 vs eAG 8.1 — 47% below set-point.' },
    { severity: 'info', code: 'EU_DKA_SCREEN', title: 'Check anion gap + ketones', rationale: 'SGLT2i on board — screen BHB + gap.' },
  ],
  lab_orders: [
    { order: 'q1–2h capillary POC glucose', rationale: 'Critical tier — catches lows early; narrows interval ~45%.', narrows_interval: true },
    { order: 'q4–6h BMP (creatinine + potassium)', rationale: 'AKI trend drives glargine re-titration.', narrows_interval: true },
    { order: 'Stat serum ketones (BHB)', rationale: 'Euglycemic DKA screen — SGLT2i on board.', narrows_interval: false },
    { order: 'Creatine kinase (CK)', rationale: 'Replaces Stage 1 imputation — tightens interval.', narrows_interval: true, imputed: true },
    { order: 'POC glucose series (glpoc_min_8h)', rationale: 'Real 0–8h series replaces imputation.', narrows_interval: true, imputed: true },
  ],
  citations: fallbackCitations,
  guideline_synthesis:
    'Hold metformin + empagliflozin on the sick day [1]. q4h POCT while intake is poor [2]. Metformin stops below eGFR 30 — she is 19 [3][4].',
  assessment_summary:
    'Mrs. Gupta came in with heart failure and a kidney injury. Her sugar is already low for her body, her kidneys are not clearing medications as usual, and she has eaten little for three days. In hospital we stopped metformin and empagliflozin and reduced her night insulin. Blood sugar must be checked often until she is eating again.',
  admission_note: admissionNotes.gupta,
  vitals_strip: [
    { label: 'Glu', value: '4.3', unit: 'mmol/L', flag: 'critical' },
    { label: 'HbA1c', value: '6.7', unit: '%' },
    { label: 'eGFR', value: '19', flag: 'critical' },
    { label: 'Cr', value: '234', unit: 'µmol/L', flag: 'caution' },
    { label: 'Alb', value: '35', unit: 'g/L' },
    { label: 'PO intake', value: 'Poor ×3d', flag: 'caution' },
  ],
  meds: { metformin: true, empagliflozin: true, sulfonylurea: false, linagliptin: true, glargine_baseline_units: 16 },
  stage1: { auroc: 0.827, auprc: 0.2293, brier: 0.0206, ece: 0.014, model_artifact: 'glucoguard_model.json (XGB+LR · Test C=0.827 · R²=0.150 · Emax=0.099)', imputed_fields: ['lab_ck', 'glpoc_min_8h'] },
  unit_badges: [],
  action_flow: [
    { id: 'hold-metformin', step_type: 'hold', title: 'Hold metformin', detail: 'eGFR 19 — stop now', lever_key: 'hold_metformin', citation_idx: 4 },
    { id: 'hold-sglt2i', step_type: 'hold', title: 'Hold empagliflozin', detail: 'Sick day — eu-DKA risk', lever_key: 'hold_empagliflozin', citation_idx: 1 },
    { id: 'reduce-glargine', step_type: 'reduce', title: 'Glargine 16 → 8 U', detail: 'Renal clearance impaired', lever_key: 'glargine_units', citation_idx: 3 },
    { id: 'monitor-poct', step_type: 'monitor', title: 'q4h POCT glucose', detail: 'Peak window 8–24h', lever_key: 'q4h_poct_monitoring', citation_idx: 2 },
    { id: 'rescue-15g', step_type: 'rescue', title: '15 g fast-carb rule', detail: 'If < 4.0 — recheck 15 min', citation_idx: 2 },
  ],
  monitoring_cadence: computeMonitoringCadence(0.153),
};

// ---------------------- Mr. Patel (Indian mg/dL transfer) ---------------------

const patelAnalysis: Analysis = {
  case_id: 'patel',
  patient: 'Mr. Patel · 68M',
  probability_72h: 0.222,
  conformal_interval_90: [0.13, 0.352],
  severity: 'critical',
  peak_risk_window: '8–24h',
  cohort_percentile: 98,
  gim_median: 0.025,
  action_threshold: 0.08,
  shr: { admission_glucose: 4.22, chronic_eag: 10.0, ratio: 0.42, below_setpoint_pct: 58, threshold: 4.0 },
  hazard: [
    { t: 0, p: 0.0, lo: 0.0, hi: 0.0 },
    { t: 8, p: 0.046, lo: 0.027, hi: 0.073 },
    { t: 24, p: 0.191, lo: 0.112, hi: 0.303 },
    { t: 48, p: 0.207, lo: 0.121, hi: 0.328 },
    { t: 72, p: 0.222, lo: 0.13, hi: 0.352 },
  ],
  drivers: [
    { feature: 'Glimepiride × AKI', value_si: '2', unit: 'mg/day', cohort_ref: 'highest-risk class', contribution: 0.71, modifiable: true, lever: 'hold_sulfonylurea' },
    { feature: 'eGFR < 30', value_si: '26', unit: 'mL/min/1.73m²', cohort_ref: 'cohort median 84', contribution: 0.44, modifiable: false },
    { feature: 'Poor oral intake', value_si: 'present', unit: 'flag', cohort_ref: 'poor-PO order', contribution: 0.38, modifiable: false },
    { feature: 'Creatinine', value_si: '212', unit: 'µmol/L', cohort_ref: 'cohort median 82', contribution: 0.29, modifiable: false },
    { feature: 'Admission glucose < 6.0', value_si: '4.22', unit: 'mmol/L', cohort_ref: 'converted 76 mg/dL', contribution: 0.22, modifiable: false },
    { feature: 'HbA1c', value_si: '7.9', unit: '%', cohort_ref: 'cohort median 7.8%', contribution: 0.18, modifiable: false },
  ],
  guardrails: [
    { severity: 'critical', code: 'HOLD_SULFONYLUREA', title: 'Hold glimepiride — sick day', rationale: 'SU + AKI-on-CKD — hypoglycemia setup.' },
    { severity: 'caution', code: 'REDUCE_BASAL_INSULIN', title: 'Reduce glargine 22 U — renal clearance', rationale: 'Renally cleared, eGFR 26 — reduce 25–50%.' },
    { severity: 'caution', code: 'Q4H_POCT', title: 'Start q4h POCT glucose', rationale: 'SHR 0.42 — catch the overnight fall.' },
    { severity: 'info', code: 'UNIT_BRIDGE', title: 'mg/dL → SI conversion', rationale: '76 mg/dL → 4.22 mmol/L — SI for Stage 1.' },
  ],
  lab_orders: [
    { order: 'q1–2h capillary POC glucose', rationale: 'Critical tier — SU + AKI watch; narrows interval.', narrows_interval: true },
    { order: 'q4–6h BMP (creatinine + potassium)', rationale: 'AKI trend decides re-titration.', narrows_interval: true },
    { order: 'Blood + urine cultures', rationale: 'Infection drives intake + glucose swings.', narrows_interval: false, imputed: true },
    { order: 'Confirm HbA1c onsite', rationale: 'Local A1c removes imputation.', narrows_interval: true, imputed: true },
  ],
  citations: fallbackCitations,
  guideline_synthesis:
    'Hold glimepiride — CKD elders are highest-risk [3]. Basal insulin is renally cleared [4]. q4h capillaries while intake is variable [2].',
  assessment_summary:
    'Mr. Patel arrived from Mumbai after three days of vomiting, with a kidney function dip. His sugar already reads low-normal, and his diabetes tablet (glimepiride) plus night insulin can push it dangerously low while he is unwell and not eating. We stopped the glimepiride, reduced the night insulin, and are checking his sugar every 4 hours.',
  admission_note: admissionNotes.patel,
  vitals_strip: [
    { label: 'Glu', value: '4.22', unit: 'mmol/L', flag: 'critical', note: 'from 76 mg/dL' },
    { label: 'HbA1c', value: '7.9', unit: '%' },
    { label: 'eGFR', value: '26', flag: 'critical' },
    { label: 'Cr', value: '212', unit: 'µmol/L', flag: 'critical', note: 'from 2.4 mg/dL' },
    { label: 'Alb', value: '31', unit: 'g/L' },
    { label: 'PO intake', value: 'Poor ×3d', flag: 'caution' },
  ],
  meds: { metformin: false, empagliflozin: false, sulfonylurea: true, sulfonylurea_name: 'Glimepiride 2 mg daily', linagliptin: false, glargine_baseline_units: 22 },
  stage1: { auroc: 0.827, auprc: 0.2293, brier: 0.0206, ece: 0.014, model_artifact: 'glucoguard_model.json (XGB+LR · Test C=0.827 · R²=0.150 · Emax=0.099)', imputed_fields: ['lab_hba1', 'lab_cultures'] },
  unit_badges: [
    { label: 'mg/dL → mmol/L', detail: '76 → 4.22' },
    { label: 'Cr mg/dL → µmol/L', detail: '2.4 → 212' },
  ],
  action_flow: [
    { id: 'hold-sulfonylurea', step_type: 'hold', title: 'Hold glimepiride', detail: 'SU × AKI — highest risk', lever_key: 'hold_sulfonylurea', citation_idx: 3 },
    { id: 'reduce-glargine', step_type: 'reduce', title: 'Glargine 22 → 11 U', detail: 'Renally cleared, eGFR 26', lever_key: 'glargine_units', citation_idx: 4 },
    { id: 'monitor-poct', step_type: 'monitor', title: 'q4h POCT glucose', detail: 'Catch the overnight fall', lever_key: 'q4h_poct_monitoring', citation_idx: 2 },
    { id: 'rescue-15g', step_type: 'rescue', title: '15 g fast-carb rule', detail: 'If < 4.0 — recheck 15 min', citation_idx: 2 },
  ],
  monitoring_cadence: computeMonitoringCadence(0.222),
};

// -------------------------- Mrs. Chen (low-risk control) ----------------------

const chenAnalysis: Analysis = {
  case_id: 'chen',
  patient: 'Mrs. Chen · 59F',
  probability_72h: 0.027,
  conformal_interval_90: [0.014, 0.051],
  severity: 'stable',
  peak_risk_window: '8–24h',
  cohort_percentile: 50,
  gim_median: 0.025,
  action_threshold: 0.08,
  shr: { admission_glucose: 7.8, chronic_eag: 8.7, ratio: 0.9, below_setpoint_pct: 10, threshold: 4.0 },
  hazard: [
    { t: 0, p: 0.0, lo: 0.0, hi: 0.0 },
    { t: 8, p: 0.004, lo: 0.002, hi: 0.008 },
    { t: 24, p: 0.019, lo: 0.01, hi: 0.036 },
    { t: 48, p: 0.023, lo: 0.012, hi: 0.043 },
    { t: 72, p: 0.027, lo: 0.014, hi: 0.051 },
  ],
  drivers: [
    { feature: 'HbA1c', value_si: '7.1', unit: '%', cohort_ref: 'cohort median 7.8%', contribution: 0.09, modifiable: false },
    { feature: 'Metformin monotherapy', value_si: '1000', unit: 'mg BID', cohort_ref: 'no insulin/SU', contribution: 0.04, modifiable: false },
    { feature: 'Admission glucose', value_si: '7.8', unit: 'mmol/L', cohort_ref: 'cohort median 8.9', contribution: -0.05, modifiable: false },
    { feature: 'PO intake normal', value_si: 'regular diet', unit: 'flag', cohort_ref: 'no NPO order', contribution: -0.06, modifiable: false },
    { feature: 'Albumin', value_si: '41', unit: 'g/L', cohort_ref: 'cohort median 38', contribution: -0.08, modifiable: false },
    { feature: 'eGFR (CKD-EPI)', value_si: '68', unit: 'mL/min/1.73m²', cohort_ref: 'cohort median 84', contribution: -0.12, modifiable: false },
  ],
  guardrails: [
    { severity: 'stable', code: 'CONTINUE_HOME_METFORMIN', title: 'Continue home metformin', rationale: 'eGFR 68, normal intake — no hold.' },
    { severity: 'stable', code: 'NO_INSULIN_CHANGE', title: 'No basal insulin on board', rationale: 'Oral monotherapy — nothing to adjust.' },
    { severity: 'info', code: 'DAILY_GLUCOSE', title: 'Routine daily glucose', rationale: 'Stable — daily POCT suffices.' },
  ],
  lab_orders: [
    { order: 'q6–8h routine capillary glucose', rationale: 'Low tier — routine surveillance on metformin.', narrows_interval: false },
    { order: 'Wound culture (cellulitis)', rationale: 'Directs antibiotics.', narrows_interval: false },
  ],
  citations: fallbackCitations,
  guideline_synthesis:
    'No sick-day trigger — continue metformin [1]. Routine daily monitoring suffices [2]. Risk concentrates in insulin/SU users [3].',
  assessment_summary:
    'Mrs. Chen is in hospital with a skin infection. Her diabetes is well controlled with one tablet (metformin) which we have continued. Her sugar is being checked once a day and is only mildly up from the infection. No changes to her diabetes plan are needed.',
  admission_note: admissionNotes.chen,
  vitals_strip: [
    { label: 'Glu', value: '7.8', unit: 'mmol/L' },
    { label: 'HbA1c', value: '7.1', unit: '%' },
    { label: 'eGFR', value: '68' },
    { label: 'Cr', value: '82', unit: 'µmol/L' },
    { label: 'Alb', value: '41', unit: 'g/L' },
    { label: 'PO intake', value: 'Regular', flag: 'stable' },
  ],
  meds: { metformin: true, empagliflozin: false, sulfonylurea: false, linagliptin: false, glargine_baseline_units: 0 },
  stage1: { auroc: 0.827, auprc: 0.2293, brier: 0.0206, ece: 0.014, model_artifact: 'glucoguard_model.json (XGB+LR · Test C=0.827 · R²=0.150 · Emax=0.099)', imputed_fields: [] },
  unit_badges: [],
  action_flow: [
    { id: 'monitor-daily', step_type: 'monitor', title: 'Daily POCT glucose', detail: 'Routine — low risk', citation_idx: 2 },
    { id: 'rescue-if-low', step_type: 'rescue', title: '15 g fast-carb rule', detail: 'If < 4.0 — recheck 15 min', citation_idx: 2 },
  ],
  monitoring_cadence: computeMonitoringCadence(0.027),
};

export const fallbackAnalyses: Record<string, Analysis> = {
  gupta: guptaAnalysis,
  patel: patelAnalysis,
  chen: chenAnalysis,
};

// ------------------------- Reasoning audit (Command A) ------------------------

export const fallbackAudit: Record<string, ReasoningAudit> = {
  gupta: {
    thinking_model: 'north-internal-experimental',
    synthesis_model: 'command-a-plus-05-2026',
    thinking: `Admission note parsed. The striking value is the random glucose of 4.3 mmol/L in a patient whose HbA1c of 6.7% implies a chronic eAG of 8.1 — she is presenting 47% below her own set-point. This is relative hypoglycemia, and it reframes the whole note.
Renal axis: creatinine 234 µmol/L with eGFR 19. At this clearance, exogenous insulin clearance is markedly impaired, and metformin is formally contraindicated. The family gave all home medications including the full 16 U of glargine this morning — with three days of ~25% oral intake, that dose now overshoots substantially.
Medication safety: metformin at eGFR 19 (lactic acidosis), empagliflozin with poor intake and AKI (euglycemic DKA — SADMANS), ramipril and HCTZ with hypotension at 96/58 (worsening AKI). All four belong on a sick-day hold list.
Stage 1 scoring returned P(hypo ≤72h) = 0.153 with a 90% split-conformal interval of [0.086, 0.257] — 6.1x the 2.5% GIM inpatient median and above the 8% action threshold. Hazard peaks in the 8–24h window, consistent with the known insulin-peak effect and the late-insulin feature from the model.
Retrieval: I will query the guideline corpus for sick-day medication holds, inpatient hypoglycemia monitoring, sulfonylurea risk in CKD, and metformin eGFR thresholds, then rerank and synthesize with native citations. The counterfactual lab should project holding metformin, empagliflozin, and reducing glargine — expecting a large point reduction concentrated in the 8–24h window.`,
    tool_calls: [
      { tool: 'parse_note', args_summary: '{ case_id: "gupta", extract: labs, meds, intake }', result_summary: 'Glu 4.3 · HbA1c 6.7% · eGFR 19 · poor PO ×3d · glargine 16 U on board', latency_ms: 210 },
      { tool: 'stage1_predict', args_summary: '{ model: "models/stage1_model.json", features: SI units }', result_summary: 'P(72h) = 0.153 · conformal [0.086, 0.257] · peak 8–24h · 95th pct', latency_ms: 41 },
      { tool: 'retrieve_guidelines', args_summary: '{ query: "sick-day hold metformin SGLT2i hypoglycemia monitoring", k: 8 }', result_summary: 'embed-v5.0-pro (2048-d) over ChromaDB → 8 candidates', latency_ms: 380 },
      { tool: 'rerank_v5_0_pro', args_summary: '{ top-8 → top-4, CA/IN guidelines }', result_summary: '4 passages retained, scores 0.85–0.94', latency_ms: 95 },
      { tool: 'command_a_synthesis', args_summary: '{ structured clinical synthesis + citations }', result_summary: 'Dual-guideline plan (Diabetes Canada + RSSDI) with [1]–[4] native citations', latency_ms: 3810 },
    ],
    telemetry: [
      { label: 'Thinking model', value: 'north-internal-experimental (c.type == "thinking")' },
      { label: 'Synthesis model', value: 'command-a-plus-05-2026' },
      { label: 'Tool calls', value: '5' },
      { label: 'End-to-end latency', value: '4.5 s' },
      { label: 'Citations', value: '4 native (CA ×2 · IN ×2)' },
      { label: 'Guidelines retrieved', value: 'embed-v5.0-pro 2048-d · rerank-v5.0-pro top-4' },
      { label: 'Stage 1', value: 'AUROC 0.827 · R2 0.150 · Eavg 0.014' },
    ],
    rerank: [
      { id: 'ca-sickday', country: 'CA', guideline: 'Diabetes Canada CPG', chapter: 'Sick-Day Medication Management', passage: 'SADMANS hold list during acute illness with poor intake.', embed_score: 0.71, rerank_score: 0.94, selected: true },
      { id: 'ca-inpatient', country: 'CA', guideline: 'Diabetes Canada CPG', chapter: 'In-hospital Management of Diabetes', passage: 'q4h POCT for insulin patients with reduced intake; treat <4.0 with 15 g carbs.', embed_score: 0.68, rerank_score: 0.89, selected: true },
      { id: 'in-hypo', country: 'IN', guideline: 'RSSDI CPR', chapter: 'Hypoglycemia in T2DM', passage: 'Older adults with CKD — minimize sulfonylurea during illness.', embed_score: 0.66, rerank_score: 0.87, selected: true },
      { id: 'in-metformin', country: 'IN', guideline: 'RSSDI CPR', chapter: 'Pharmacologic Management', passage: 'Metformin: reduce <45, stop <30 eGFR.', embed_score: 0.63, rerank_score: 0.85, selected: true },
      { id: 'ca-hypo-chapter', country: 'CA', guideline: 'Diabetes Canada CPG', chapter: 'Hypoglycemia', passage: 'Risk factors: renal impairment, advanced age, reduced intake.', embed_score: 0.61, rerank_score: 0.58, selected: false },
      { id: 'in-inpatient', country: 'IN', guideline: 'RSSDI CPR', chapter: 'Inpatient Glycemic Control', passage: 'Unit conventions and monitoring during hospitalization.', embed_score: 0.58, rerank_score: 0.44, selected: false },
      { id: 'ca-ckd-dm', country: 'CA', guideline: 'Diabetes Canada CPG', chapter: 'CKD in Diabetes', passage: 'Insulin dose adjustment at low eGFR.', embed_score: 0.55, rerank_score: 0.31, selected: false },
      { id: 'in-elderly', country: 'IN', guideline: 'RSSDI CPR', chapter: 'Diabetes in Older Adults', passage: 'Glycemic targets relaxed in frail older adults.', embed_score: 0.52, rerank_score: 0.27, selected: false },
    ],
    // P1-4: deterministic evidence chips the audit carries even when the
    // summarization call returns no native spans.
    citations: fallbackCitations,
  },
};

// --------------------- Parse v5.0 — sample Indian lab slip --------------------

export const fallbackSlip: ParsedSlip = {
  source: 'Lifeline Diagnostics Laboratory — Mumbai (parse-v5.0)',
  patient_meta: 'Mr. Rajesh Patel · 68/M · Ref: LD-2026-1211',
  fields: [
    { analyte: 'Random (Blood) Glucose', value_raw: '77', unit_raw: 'mg/dL', value_si: '4.28', unit_si: 'mmol/L', conversion: '77 mg/dL × 0.0556 = 4.28 mmol/L', flag: 'caution' },
    { analyte: 'Creatinine', value_raw: '2.65', unit_raw: 'mg/dL', value_si: '234', unit_si: 'µmol/L', conversion: '2.65 mg/dL × 88.4 = 234 µmol/L', flag: 'critical' },
    { analyte: 'eGFR', value_raw: '19', unit_raw: 'mL/min/1.73m2', value_si: '19', unit_si: 'mL/min/1.73m²', conversion: 'already SI (CKD-EPI 2021)', flag: 'critical' },
    { analyte: 'HbA1c', value_raw: '6.7', unit_raw: '%', value_si: '6.7', unit_si: '%', conversion: 'no conversion (IFCC-aligned %)' },
    { analyte: 'Albumin', value_raw: '3.5', unit_raw: 'g/dL', value_si: '35', unit_si: 'g/L', conversion: '3.5 g/dL × 10 = 35 g/L', flag: 'stable' },
    { analyte: 'Potassium', value_raw: '4.9', unit_raw: 'mEq/L', value_si: '4.90', unit_si: 'mmol/L', conversion: 'identical SI value' },
  ],
};

// ----------------- Intake pipeline — Act 0 demo snapshot (zero PHI) ------------
// Mrs. Gupta's 3-page challenge admission note (Diabetes Challenge.pdf
// pp. 5–7) → parse-v5.0 → SI features → GlucoGuard Stage 1 Ensemble. Every
// number below is the calibrated ensemble value
// (15.3% [8.6–25.7%], Test C=0.827, R2=0.150, Emax=0.099, Eavg=0.014, slope=1.326).
// Page PNGs ship in public/assets/.

export const fallbackIntakePipeline: IntakePipelineResult = {
  source_title: 'Diabetes Challenge.pdf · pp. 5–7',
  mode: 'fallback',
  total_latency_ms: 1903,
  pages: [
    {
      page_number: 5,
      label: 'HPI & Meds',
      image_url: '/assets/mrs_gupta_note_p5.png',
      markdown_snippet:
        '**HPI:** 3 days of progressive dyspnea on exertion, orthopnea, and markedly reduced oral intake (~25% of usual).\n\n**Home meds (all continued by family up to admission):** insulin glargine 16 U SC nightly · metformin 500 mg PO BID · empagliflozin 10 mg PO daily · linagliptin 5 mg PO daily.',
      highlights: ['Poor PO intake ×3d (~25% of usual)', 'Glargine 16 U nightly — given this morning', 'Metformin 500 BID · Empagliflozin 10 mg · Linagliptin 5 mg'],
    },
    {
      page_number: 6,
      label: 'Vitals & Labs',
      image_url: '/assets/mrs_gupta_note_p6.png',
      markdown_snippet:
        '**ED vitals:** BP 96/58 · HR 102 · RR 22 · SpO2 91% RA · T 36.4 °C\n\n**Labs (Canadian SI):** random glucose 4.3 mmol/L · creatinine 234 µmol/L (baseline 168) · eGFR 19 mL/min/1.73m² · NT-proBNP 8,420 ng/L.',
      highlights: ['Gluc 4.3 mmol/L — at the hypo line already', 'Cr 234 µmol/L · eGFR 19', 'IV Furosemide 40 mg · BNP 4,850'],
    },
    {
      page_number: 7,
      label: 'HbA1c & Plan',
      image_url: '/assets/mrs_gupta_note_p7.png',
      markdown_snippet:
        '**HbA1c 6.7% → eAG 8.1 mmol/L** — admission glucose 4.3 sits 47% below her chronic set-point (SHR 0.53).\n\n**Plan:** diuresis, sick-day medication review, endocrine consult for insulin re-titration, frequent POC glucose checks.',
      highlights: ['HbA1c 6.7% → eAG 8.1 mmol/L', 'SHR 0.53 — relative hypoglycemia present now', 'Plan: sick-day review · insulin re-titration'],
    },
  ],
  stages: [
    { id: 'document', label: 'Admission PDF', model: 'document-ingest', status: 'done', latency_ms: 184, metric: 'pp. 5–7 · 3 pages' },
    { id: 'parse', label: 'Cohere parse-v5.0', model: 'parse-v5.0', status: 'done', latency_ms: 1416, metric: 'OCR + tables' },
    { id: 'extract', label: 'SI Feature Vector', model: 'command-a-plus-05-2026', status: 'done', latency_ms: 262, metric: '20 features · SHR 0.53' },
    { id: 'stage1', label: 'Stage 1 ML Engine', model: 'models/stage1_model.json', status: 'done', latency_ms: 41, metric: '15.3% · Zero-PHI weights' },
  ],
  extracted_groups: [
    {
      group: 'Glycemic Trap',
      items: [
        { label: 'Admission glucose', value: '4.3 mmol/L', page: 6, flag: 'danger' },
        { label: 'HbA1c 6.7% → eAG', value: '8.1 mmol/L', page: 7, flag: 'neutral' },
        { label: 'Stress Hyperglycemia Ratio', value: '0.53', page: 7, flag: 'danger' },
      ],
    },
    {
      group: 'Renal & Intake Stress',
      items: [
        { label: 'Creatinine', value: '234 µmol/L', page: 6, flag: 'danger' },
        { label: 'eGFR', value: '19 mL/min/1.73m²', page: 6, flag: 'danger' },
        { label: 'Oral intake', value: 'Poor PO ×3d', page: 5, flag: 'danger' },
        { label: 'Diuresis', value: 'IV Furosemide 40 mg · BNP 4,850', page: 6, flag: 'teal' },
      ],
    },
    {
      group: 'Active Diabetes Meds',
      items: [
        { label: 'Insulin glargine', value: '16 U nightly', page: 5, flag: 'danger' },
        { label: 'Metformin', value: '500 mg BID', page: 5, flag: 'danger' },
        { label: 'Empagliflozin', value: '10 mg daily', page: 5, flag: 'danger' },
        { label: 'Linagliptin', value: '5 mg daily', page: 5, flag: 'teal' },
      ],
    },
  ],
  combined_markdown: `# Admission Note — Mrs. Gupta · 72F (parse-v5.0 · 3 pages)

## Page 5 — History & Home Medications
72-year-old woman, admitted via ED with acute decompensated heart failure.

**HPI:** 3 days of progressive dyspnea on exertion, orthopnea, and markedly reduced oral intake (~25% of usual). Family continued ALL home diabetes medications up to admission.

**PMH:** Type 2 diabetes (15 years), CKD stage 5, heart failure with reduced EF (35%), hypertension, dyslipidemia.

| Home medication | Dose | Frequency |
| --- | --- | --- |
| Insulin glargine | 16 U SC | nightly |
| Metformin | 500 mg PO | BID |
| Empagliflozin | 10 mg PO | daily |
| Linagliptin | 5 mg PO | daily |
| Ramipril | 5 mg PO | daily |
| HCTZ | 25 mg PO | daily |

## Page 6 — ED Vitals & Labs
**Vitals:** BP 96/58 · HR 102 · RR 22 · SpO2 91% RA · T 36.4 °C

**Labs (Canadian SI units):**

| Analyte | Value | Unit |
| --- | --- | --- |
| Random glucose | 4.3 | mmol/L |
| Creatinine (baseline 168) | 234 | µmol/L |
| eGFR | 19 | mL/min/1.73m² |
| HbA1c | 6.7 | % |
| Albumin | 35 | g/L |
| K+ | 4.9 | mmol/L |
| Lactate | 2.8 | mmol/L |
| NT-proBNP | 8,420 | ng/L |

**In-hospital:** IV furosemide 40 mg given (BNP 4,850 at repeat measure).

## Page 7 — Assessment & Plan
**Assessment:** ADHF with AKI on CKD. Relative hypoglycemia suspected — glucose 4.3 vs chronic eAG 8.1 mmol/L from HbA1c 6.7% (SHR 0.53, 47% below set-point). Usual glargine dose was given this morning. Poor PO intake ×3d — high risk of iatrogenic hypoglycemia.

**Plan:** diuresis, sick-day medication review, endocrine consult for insulin re-titration, frequent POC glucose checks.`,
  stage1_model: {
    active_name: 'GlucoGuard Stage 1 Ensemble',
    artifact_path: 'models/stage1_model.json',
    cv_auroc: 0.827,
    test_auroc: 0.827,
    test_r2: 0.150,
    test_eavg: 0.014,
    test_slope: 1.326,
    swap_ready: 'GlucoGuard ensemble live · integrated 2026-12-11',
  },
  stage1_result: {
    probability_72h: 0.153,
    conformal_interval_90: [0.086, 0.257],
    peak_risk_window: '8–24h',
    severity: 'critical',
  },
};

// --------------------------- Transcribe (voice round) -------------------------

export const fallbackTranscripts: Record<string, Transcript> = {
  en: {
    text: 'Bedside rounding note, bed 14 — Mrs. Gupta, 72, admitted with heart failure and a kidney injury. Sugar this morning is 4.3 — for her that is already low; her usual running average is around 8. She has eaten maybe a quarter of her meals for three days, but the family gave all her usual diabetes medicines this morning, including the 16 units of night insulin. Plan: we are holding the metformin because her kidney function is too low, holding the empagliflozin for the acute illness, and cutting the night insulin dose by about a third. Glucose checks every four hours, and I want the creatinine repeated tomorrow morning.',
    language: 'en',
    model: 'cohere-transcribe-03-2026',
    duration_sec: 38,
  },
  hi: {
    text: 'बिस्तर नंबर 14 पर बहत्तर वर्ष की महिला मरीज़, दिल की बीमारी और किडनी की कमज़ोरी के साथ भर्ती हैं। आज सुबह शुगर 4.3 mmol/L है — उनके शरीर के हिसाब से यह काफी कम है। तीन दिन से खाना ठीक से नहीं ले रहीं, फिर भी परिवार ने सारी दवाइयाँ दी हैं, रात वाली इंसुलिन भी। हमने मेटफॉर्मिन और एम्पाग्लिफ्लोज़िन रोक दी हैं, और रात की इंसुलिन की मात्रा घटा रहे हैं। हर चार घंटे में शुगर जांचें और कल सुबह क्रिएटिनिन दोहराएँ।',
    language: 'hi',
    model: 'cohere-transcribe-03-2026',
    duration_sec: 41,
  },
};

// ------------------- Discharge translations (5 languages) --------------------

export const fallbackDischarge: Record<string, Partial<Record<DischargeLanguage, DischargeContent>>> = {
  gupta: {
    en: {
      language: 'en',
      language_name: 'English',
      title: 'Discharge Diabetes Care — Low Blood Sugar Safety',
      patient_line: 'Mrs. Gupta · 72F — after heart failure treatment with a kidney injury · read together with a family member',
      plain_summary: 'Her kidneys and heart are unwell and her sugar already runs low — we stopped two tablets, reduced the night insulin, and check sugar often.',
      when_to_seek_help: 'Come back to hospital if she shakes, becomes confused, or her sugar stays below 4.0 mmol/L after treatment.',
      keep_meds_heading: 'Keep taking',
      keep_meds: [
        { med: 'Linagliptin 5 mg daily', instruction: 'Safe to continue — keep taking one tablet every morning.' },
      ],
      paused_meds_heading: 'Medications Paused in Hospital',
      paused_meds: [
        { med: 'Metformin 500 mg twice daily', instruction: 'STOPPED in hospital — kidney function too low (eGFR 19). Do not restart until your doctor reviews your kidney blood tests at the follow-up visit.' },
        { med: 'Empagliflozin 10 mg daily', instruction: 'PAUSED during illness with poor eating. Your heart doctor will discuss restarting once you are eating well and your kidneys are stable.' },
        { med: 'Insulin glargine (nightly)', instruction: 'REDUCED in hospital. Take only the NEW dose written on your insulin prescription — not your old home dose of 16 units.' },
      ],
      warning_heading: 'Warning signs of low blood sugar (below 4.0 mmol/L)',
      warning_items: [
        'Shakiness, sweating, or a fast heartbeat',
        'Sudden strong hunger',
        'Blurry vision, dizziness, or confusion',
        'Family may notice unusual behavior or heavy sleepiness — including at night',
      ],
      emergency_line: 'If sugar is below 3.0 mmol/L, she cannot swallow, or she faints — call 911 immediately (108 if in India).',
      rescue_heading: '15 g fast-carb rescue — take ONE of these now',
      rescue_note: 'Check sugar again after 15 minutes. If still below 4.0, take one more.',
      rescue_items: [
        { item: '3 level teaspoons of sugar in half a glass of water', amount: '15 g' },
        { item: 'Mango or orange juice', amount: '175 mL (¾ cup)' },
        { item: 'Regular chai with 2 teaspoons of sugar', amount: '1 cup' },
        { item: 'Glucose tablets', amount: '4 tablets' },
      ],
      recheck_line: 'After treating the low, eat the next meal if it is within 1 hour; otherwise take a snack with starch and protein.',
      footer_note: 'Synthetic demo — zero PHI. Bring this sheet and your glucose log to follow-up.',
    },
    hi: {
      language: 'hi',
      language_name: 'हिन्दी Hindi',
      title: 'छुट्टी के बाद मधुमेह देखभाल — कम शुगर से सावधानी',
      patient_line: 'श्रीमती गुप्ता · 72 वर्ष, महिला — दिल की बीमारी और किडनी की कमज़ोरी के बाद — परिवार के साथ पढ़ें',
      plain_summary: 'किडनी और दिल बीमार हैं, शुगर पहले से कम है — दो गोलियाँ रुकीं, रात की इंसुलिन घटी, शुगर की बार-बार जांच होगी।',
      when_to_seek_help: 'कांपना, चक्कर या गड़गड़ाहट हो, या इलाज के बाद भी शुगर 4.0 से कम रहे — तुरंत अस्पताल लाएँ।',
      keep_meds_heading: 'ये दवाइयाँ चालू रखें',
      keep_meds: [
        { med: 'लिनाग्लिप्टिन 5 mg रोज़ाना', instruction: 'रोज़ सुबह एक गोली लेते रहें — बंद न करें।' },
      ],
      paused_meds_heading: 'अस्पताल में रोकी गई दवाइयाँ',
      paused_meds: [
        { med: 'मेटफॉर्मिन 500 mg दिन में दो बार', instruction: 'अस्पताल में बंद कर दी गई — किडनी बहुत कमज़ोर है (eGFR 19)। फॉलो-अप में डॉक्टर किडनी की जांच देखने तक दोबारा शुरू न करें।' },
        { med: 'एम्पाग्लिफ्लोज़िन 10 mg रोज़ाना', instruction: 'बीमारी और कम खाने के दौरान रोकी गई। खान-पान ठीक होने पर डॉक्टर दोबारा शुरू करने की सलाह देंगे।' },
        { med: 'इंसुलिन ग्लार्जीन (रात में)', instruction: 'अस्पताल में मात्रा घटाई गई है। केवल नई पर्ची पर लिखी मात्रा ही लें — पुरानी 16 यूनिट नहीं।' },
      ],
      warning_heading: 'कम रक्त शुगर (4.0 mmol/L से कम) के लक्षण',
      warning_items: [
        'कांपना, पसीना या तेज़ धड़कन',
        'अचानक तेज़ भूख',
        'धुंधला दिखना, चक्कर या भ्रम',
        'परिवार को अजीब व्यवहार या गहरी नींद दिख सकती है — रात में भी',
      ],
      emergency_line: 'अगर शुगर 3.0 से कम हो, निगलने में तकलीफ हो, या बेहोशी आए — तुरंत 911 पर कॉल करें (भारत में 108)।',
      rescue_heading: '15 ग्राम तेज़ चीनी — अभी कोई एक लें',
      rescue_note: '15 मिनट बाद दोबारा शुगर जांचें। अगर अभी भी 4.0 से कम हो तो एक बार और लें।',
      rescue_items: [
        { item: 'आधे गिलास पानी में 3 चम्मच चीनी', amount: '15 ग्राम' },
        { item: 'आम या संतरे का रस', amount: '175 मिली' },
        { item: 'चाय में 2 चम्मच चीनी', amount: '1 कप' },
        { item: 'ग्लूकोज़ टैबलेट', amount: '4 टैबलेट' },
      ],
      recheck_line: 'कम शुगर ठीक करने के बाद, अगर 1 घंटे में खाने का समय हो तो भोजन कर लें; वरना थोड़ा नमकीन-मीठा नाश्ता लें।',
      footer_note: 'यह पत्रक डेमो के लिए है। फॉलो-अप की तारीख पर यह पत्रक और शुगर का रिकॉर्ड साथ लाएँ।',
    },
    fr: {
      language: 'fr',
      language_name: 'Français',
      title: 'Soins du diabète après la sortie — sécurité hypoglycémie',
      patient_line: 'Mme Gupta · 72 ans — après une insuffisance cardiaque avec atteinte rénale · à lire avec un proche',
      plain_summary: 'Reins et cœur fragiles, glycémie déjà basse : deux médicaments arrêtés, insuline du soir réduite, contrôles fréquents.',
      when_to_seek_help: 'Tremblements, confusion, ou glycémie qui reste sous 4,0 mmol/L malgré le traitement — retournez rapidement à l’hôpital.',
      keep_meds_heading: 'À continuer',
      keep_meds: [
        { med: 'Linagliptine 5 mg par jour', instruction: 'À prendre chaque matin — sans interruption.' },
      ],
      paused_meds_heading: 'Médicaments suspendus à l’hôpital',
      paused_meds: [
        { med: 'Metformine 500 mg 2 fois par jour', instruction: "ARRÊTÉE à l'hôpital — fonction rénale trop basse (DFG 19). Ne reprenez pas avant l'avis de votre médecin aux résultats de laboratoire." },
        { med: 'Empagliflozine 10 mg par jour', instruction: "SUSPENDUE pendant la maladie. Votre cardiologue discutera de la reprise une fois l'alimentation rétablie et les reins stabilisés." },
        { med: 'Insuline glargine (le soir)', instruction: "DOSE RÉDUITE à l'hôpital. Prenez uniquement la NOUVELLE dose inscrite sur l'ordonnance — pas l'ancienne dose de 16 unités." },
      ],
      warning_heading: 'Signes d’hypoglycémie (moins de 4,0 mmol/L)',
      warning_items: [
        'Tremblements, sueurs ou palpitations',
        'Faim soudaine',
        'Vision floue, étourdissements ou confusion',
        'Un proche peut remarquer un comportement inhabituel ou une somnolence anormale, y compris la nuit',
      ],
      emergency_line: 'Si la glycémie est inférieure à 3,0 mmol/L, si elle ne peut pas avaler, ou si elle perd connaissance — appelez le 911 immédiatement (108 en Inde).',
      rescue_heading: '15 g de glucides rapides — prenez-en UN maintenant',
      rescue_note: 'Revérifiez la glycémie après 15 minutes. Si elle est toujours inférieure à 4,0, reprenez une fois.',
      rescue_items: [
        { item: '3 cuillères à thé de sucre dans un demi-verre d’eau', amount: '15 g' },
        { item: 'Jus de mangue ou d’orange', amount: '175 mL' },
        { item: 'Chai sucré avec 2 cuillères à thé de sucre', amount: '1 tasse' },
        { item: 'Comprimés de glucose', amount: '4 comprimés' },
      ],
      recheck_line: 'Après avoir traité l’hypoglycémie, prenez le repas prévu s’il est dans l’heure ; sinon, prenez une collation avec féculents et protéines.',
      footer_note: 'Cette fiche est une démonstration synthétique. Conservez votre rendez-vous de suivi et apportez cette fiche ainsi que votre journal de glycémies.',
    },
    pa: {
      language: 'pa',
      language_name: 'ਪੰਜਾਬੀ Punjabi',
      title: 'ਛੁੱਟੀ ਤੋਂ ਬਾਅਦ ਸ਼ੂਗਰ ਦੀ ਦੇਖਭਾਲ — ਘੱਟ ਸ਼ੂਗਰ ਤੋਂ ਸਾਵਧਾਨੀ',
      patient_line: 'ਸ੍ਰੀਮਤੀ ਗੁਪਤਾ · 72 ਸਾਲ ਦੀ ਔਰਤ — ਦਿਲ ਦੀ ਬਿਮਾਰੀ ਅਤੇ ਗੁਰਦਿਆਂ ਦੀ ਕਮਜ਼ੋਰੀ ਤੋਂ ਬਾਅਦ — ਪਰਿਵਾਰ ਨਾਲ ਪੜ੍ਹੋ',
      plain_summary: 'ਗੁਰਦੇ ਤੇ ਦਿਲ ਬਿਮਾਰ ਹਨ, ਸ਼ੂਗਰ ਪਹਿਲਾਂ ਹੀ ਘੱਟ ਹੈ — ਦੋ ਗੋਲੀਆਂ ਰੁਕੀਆਂ, ਰਾਤ ਦੀ ਇੰਸੁਲਿਨ ਘਟਾਈ, ਸ਼ੂਗਰ ਦੀ ਵਾਰ-ਵਾਰ ਜਾਂਚ ਹੋਵੇਗੀ।',
      when_to_seek_help: 'ਹੱਥ ਕੰਬਣ, ਚੱਕਰ ਜਾਂ ਗੁੰਮ-ਗੁੰਮ ਹੋਵੇ, ਜਾਂ ਇਲਾਜ ਮਗਰੋਂ ਵੀ ਸ਼ੂਗਰ 4.0 ਤੋਂ ਘੱਟ ਰਹੇ — ਤੁਰੰਤ ਹਸਪਤਾਲ ਲਿਆਵੋ।',
      keep_meds_heading: 'ਇਹ ਦਵਾਈਆਂ ਜਾਰੀ ਰੱਖੋ',
      keep_meds: [
        { med: 'ਲਿਨਾਗਲਿਪਟਿਨ 5 mg ਰੋਜ਼ਾਨਾ', instruction: 'ਰੋਜ਼ ਸਵੇਰੇ ਇੱਕ ਗੋਲੀ ਲੈਂਦੇ ਰਹੋ — ਬੰਦ ਨਾ ਕਰੋ।' },
      ],
      paused_meds_heading: 'ਹਸਪਤਾਲ ਵਿੱਚ ਰੋਕੀਆਂ ਦਵਾਈਆਂ',
      paused_meds: [
        { med: 'ਮੈਟਫੋਰਮਿਨ 500 mg ਦਿਨ ਵਿੱਚ ਦੋ ਵਾਰ', instruction: 'ਹਸਪਤਾਲ ਵਿੱਚ ਬੰਦ ਕੀਤੀ — ਗੁਰਦੇ ਬਹੁਤ ਕਮਜ਼ੋਰ ਹਨ (eGFR 19)। ਅਗਲੀ ਮੁਲਾਕਾਤ ਤੱਕ ਦੁਬਾਰਾ ਸ਼ੁਰੂ ਨਾ ਕਰੋ।' },
        { med: 'ਐਮਪਾਗਲੀਫਲੋਜ਼ਿਨ 10 mg ਰੋਜ਼ਾਨਾ', instruction: 'ਬਿਮਾਰੀ ਅਤੇ ਘੱਟ ਖਾਣੇ ਦੌਰਾਨ ਰੋਕੀ ਗਈ। ਖਾਣ-ਪੀਣ ਠੀਕ ਹੋਣ ਤੇ ਡਾਕਟਰ ਦੁਬਾਰਾ ਸ਼ੁਰੂ ਕਰਨ ਦੀ ਸਲਾਹ ਦੇਣਗੇ।' },
        { med: 'ਇੰਸੁਲਿਨ ਗਲਾਰਜੀਨ (ਰਾਤ ਨੂੰ)', instruction: 'ਹਸਪਤਾਲ ਵਿੱਚ ਮਾਤਰਾ ਘਟਾਈ ਗਈ ਹੈ। ਸਿਰਫ਼ ਨਵੀਂ ਪਰਚੀ ਵਾਲੀ ਮਾਤਰਾ ਲਓ — ਪੁਰਾਣੀਆਂ 16 ਯੂਨਿਟ ਨਹੀਂ।' },
      ],
      warning_heading: 'ਖੂਨ ਵਿੱਚ ਸ਼ੱਕਰ ਘੱਟ (4.0 mmol/L ਤੋਂ ਘੱਟ) ਦੇ ਲੱਛਣ',
      warning_items: [
        'ਕੰਬਦੇ ਹੱਥ, ਪਸੀਨਾ ਜਾਂ ਤੇਜ਼ ਧੜਕਣ',
        'ਅਚਾਨਕ ਤੇਜ਼ ਭੁੱਖ',
        'ਧੁੰਦਲਾ ਦਿੱਖਣਾ, ਚੱਕਰ ਜਾਂ ਗੁੰਮ-ਗੁੰਮ',
        'ਪਰਿਵਾਰ ਨੂੰ ਅਜੀਬ ਵਿਵਹਾਰ ਜਾਂ ਡੂਹੀ ਨੀਂਦ ਦਿੱਸ ਸਕਦੀ ਹੈ — ਰਾਤ ਨੂੰ ਵੀ',
      ],
      emergency_line: 'ਜੇ ਸ਼ੱਕਰ 3.0 ਤੋਂ ਘੱਟ ਹੋਵੇ, ਨਿਗਲਣ ਵਿੱਚ ਦਿੱਕਤ ਹੋਵੇ, ਜਾਂ ਬੇਹੋਸ਼ੀ ਆਵੇ — ਤੁਰੰਤ 911 ਤੇ ਕਾਲ ਕਰੋ (ਭਾਰਤ ਵਿੱਚ 108)।',
      rescue_heading: '15 ਗ੍ਰਾਮ ਤੇਜ਼ ਖੰਡ — ਹੁਣੇ ਕੋਈ ਇੱਕ ਲਓ',
      rescue_note: '15 ਮਿੰਟ ਬਾਅਦ ਦੁਬਾਰਾ ਜਾਂਚੋ। ਜੇ ਹਾਲੇ ਵੀ 4.0 ਤੋਂ ਘੱਟ ਹੋਵੇ ਤਾਂ ਇੱਕ ਵਾਰ ਫਿਰ ਲਓ।',
      rescue_items: [
        { item: 'ਅੱਧੇ ਗਿਲਾਸ ਪਾਣੀ ਵਿੱਚ 3 ਚਮਚ ਖੰਡ', amount: '15 ਗ੍ਰਾਮ' },
        { item: 'ਅੰਬ ਜਾਂ ਸੰਤਰੇ ਦਾ ਜੂਸ', amount: '175 ਮਿਲੀ' },
        { item: 'ਚਾਹ ਵਿੱਚ 2 ਚਮਚ ਖੰਡ', amount: '1 ਕੱਪ' },
        { item: 'ਗਲੂਕੋਜ਼ ਗੋਲੀਆਂ', amount: '4 ਗੋਲੀਆਂ' },
      ],
      recheck_line: 'ਘੱਟ ਸ਼ੱਕਰ ਠੀਕ ਕਰਨ ਮਗਰੋਂ, ਜੇ 1 ਘੰਟੇ ਵਿੱਚ ਖਾਣੇ ਦਾ ਸਮਾਂ ਹੋਵੇ ਤਾਂ ਖਾਣਾ ਖਾ ਲਓ; ਨਹੀਂ ਤਾਂ ਹਲਕਾ ਸਨੈਕ ਲਓ।',
      footer_note: 'ਇਹ ਸ਼ੀਟ ਡੈਮੋ ਲਈ ਹੈ। ਮੁਲਾਕਾਤ ਵਾਲੇ ਦਿਨ ਇਹ ਸ਼ੀਟ ਅਤੇ ਸ਼ੱਕਰ ਦਾ ਰਿਕਾਰਡ ਨਾਲ ਲਿਆਓ।',
    },
    gu: {
      language: 'gu',
      language_name: 'ગુજરાતી Gujarati',
      title: 'છૂટા થયા પછી ડાયાબિટીસ ની કાળજી — ઓછી ખાંડથી સાવધાની',
      patient_line: 'શ્રીમતી ગુપ્તા · 72 વર્ષની મહિલા — હૃદય રોગ અને કિડની નબળાપણા પછી — પરિવાર સાથે વાંચો',
      plain_summary: 'કિડની અને હૃદય નબળાં છે, ખાંડ પહેલેથી ઓછી છે — બે ગોળી અટકી, રાતનો ઇન્સ્યુલિન ઓછો કર્યો, ખાંડની વારંવાર તપાસ થશે.',
      when_to_seek_help: 'ધ્રુજારી, ચક્કર કે ગરબડ હોય, કે સારવાર પછી પણ ખાંડ 4.0 થી ઓછી રહે — તરત હોસ્પિટલ લાવો.',
      keep_meds_heading: 'આ દવા ચાલુ રાખો',
      keep_meds: [
        { med: 'લિનાગ્લિપ્ટિન 5 mg રોજ', instruction: 'રોજ સવારે એક ગોળી લેતા રહો — બંધ ન કરો.' },
      ],
      paused_meds_heading: 'હોસ્પિટલમાં બંધ કરેલી દવાઓ',
      paused_meds: [
        { med: 'મેટફોર્મિન 500 mg દિવસમાં બે વાર', instruction: 'હોસ્પિટલમાં બંધ કરી — કિડની ખૂબ નબળી છે (eGFR 19). ફોલો-અપ સુધી ફરી શરૂ ન કરો.' },
        { med: 'એમ્પાગ્લિફ્લોઝિન 10 mg રોજ', instruction: 'બીમારી અને ઓછા ખાવાના સમયે રોકી. ખાણું ઠીક થાય એટલે ડોક્ટર ફરી શરૂ કરવાની સલાહ આપશે.' },
        { med: 'ઇન્સ્યુલિન ગ્લાર્જીન (રાત્રે)', instruction: 'હોસ્પિટલમાં માત્રા ઘટાડી છે. ફક્ત નવી પરચીની માત્રા લો — જૂની 16 યુનિટ નહીં.' },
      ],
      warning_heading: 'લોહીમાં ખાંડ ઓછી (4.0 mmol/L થી ઓછી) નાં લક્ષણો',
      warning_items: [
        'ધ્રુજારી, પરસેવો કે ઝડપી ધબકારા',
        'અચાનક તીવ્ર ભૂખ',
        'ધુંધળું દેખાવું, ચક્કર કે ગરબડ',
        'પરિવારને અસામાન્ય વર્તન કે ઊંઘમાં બેચેની દેખાઈ શકે — રાત્રે પણ',
      ],
      emergency_line: 'જો ખાંડ 3.0 થી ઓછી હોય, ગળવામાં તકલીફ હોય, કે બેહોશી આવે — તરત 911 પર કૉલ કરો (ભારતમાં 108).',
      rescue_heading: '15 ગ્રામ ઝડપી ખાંડ — હમણાં કોઈ એક લો',
      rescue_note: '15 મિનિટ પછી ફરી તપાસો. હજુ 4.0 થી ઓછી હોય તો એક વાર ફરી લો.',
      rescue_items: [
        { item: 'અડધા ગ્લાસ પાણીમાં 3 ચમચી ખાંડ', amount: '15 ગ્રામ' },
        { item: 'કેરી કે સંતરાનો રસ', amount: '175 મિલિ' },
        { item: 'ચામાં 2 ચમચી ખાંડ', amount: '1 કપ' },
        { item: 'ગ્લુકોઝ ટેબ્લેટ', amount: '4 ટેબ્લેટ' },
      ],
      recheck_line: 'ઓછી ખાંડ ઠીક કર્યા પછી, 1 કલાકમાં ભોજનનો સમય હોય તો ભોજન કરો; નહિંતર હલકો નાસ્તો લો.',
      footer_note: 'આ શીટ ડેમો માટે છે. ફોલો-અપના દિવસે આ શીટ અને ખાંડનો રેકોર્ડ સાથે લાવો.',
    },
  },
  patel: {
    en: {
      language: 'en',
      language_name: 'English',
      title: 'Discharge Diabetes Care — Low Blood Sugar Safety',
      patient_line: 'Mr. Patel · 68M — after treatment for infection with reduced kidney function · read together with a family member',
      plain_summary: 'Vomiting and weaker kidneys made his sugar tablet and night insulin risky — we stopped the tablet, reduced the insulin, and check sugar every 4 hours.',
      when_to_seek_help: 'Return to hospital if he shakes, becomes confused, or his sugar stays below 4.0 mmol/L after treatment.',
      keep_meds: [],
      paused_meds_heading: 'Medications Paused in Hospital',
      paused_meds: [
        { med: 'Glimepiride 2 mg daily', instruction: 'STOPPED in hospital — this tablet can push sugar dangerously low during illness and poor eating. Your doctor will decide at follow-up whether to restart a safer option.' },
        { med: 'Night insulin (glargine) 22 units', instruction: 'REDUCED in hospital because your kidney function dipped (eGFR 26) and you were not eating. Take only the new written dose; it may be adjusted again after your repeat kidney test.' },
      ],
      warning_heading: 'Warning signs of low blood sugar (below 4.0 mmol/L)',
      warning_items: [
        'Shakiness, sweating, or a fast heartbeat',
        'Sudden strong hunger',
        'Blurry vision, dizziness, or confusion',
        'Family may notice unusual behavior or heavy sleepiness — including at night',
      ],
      emergency_line: 'If sugar is below 3.0 mmol/L, he cannot swallow, or he faints — call 911 immediately (108 if in India).',
      rescue_heading: '15 g fast-carb rescue — take ONE of these now',
      rescue_note: 'Check sugar again after 15 minutes. If still below 4.0, take one more.',
      rescue_items: [
        { item: '3 level teaspoons of sugar in half a glass of water', amount: '15 g' },
        { item: 'Mango or orange juice', amount: '175 mL (¾ cup)' },
        { item: 'Regular chai with 2 teaspoons of sugar', amount: '1 cup' },
        { item: 'Glucose tablets', amount: '4 tablets' },
      ],
      recheck_line: 'After treating the low, eat the next meal if it is within 1 hour; otherwise take a snack with starch and protein.',
      footer_note: 'Synthetic demo — zero PHI. Bring this sheet and your glucose log to follow-up.',
    },
  },
  chen: {
    en: {
      language: 'en',
      language_name: 'English',
      title: 'Discharge Diabetes Care — Low Blood Sugar Safety',
      patient_line: 'Mrs. Chen · 59F — after treatment for a skin infection · diabetes well controlled',
      plain_summary: 'Her diabetes tablet was safely continued; her sugar stays near usual and no changes are needed.',
      when_to_seek_help: 'Seek care if she shakes, sweats, becomes confused, or a sugar reading is below 4.0 mmol/L.',
      paused_meds_heading: 'Medications Paused in Hospital',
      paused_meds: [],
      keep_meds_heading: 'Keep taking',
      keep_meds: [
        { med: 'Metformin 500 mg twice daily', instruction: 'Continued unchanged — keep taking it with meals as before.' },
      ],
      warning_heading: 'Warning signs of low blood sugar (below 4.0 mmol/L)',
      warning_items: [
        'Shakiness, sweating, or a fast heartbeat',
        'Sudden strong hunger',
        'Blurry vision, dizziness, or confusion',
        'Unusual behavior or heavy sleepiness — including at night',
      ],
      emergency_line: 'If sugar is below 3.0 mmol/L, unable to swallow, or fainting — call 911 immediately.',
      rescue_heading: '15 g fast-carb rescue — take ONE of these now',
      rescue_note: 'Check sugar again after 15 minutes. If still below 4.0, take one more.',
      rescue_items: [
        { item: '3 level teaspoons of sugar in half a glass of water', amount: '15 g' },
        { item: 'Orange juice', amount: '175 mL (¾ cup)' },
        { item: 'Regular tea with 2 teaspoons of sugar', amount: '1 cup' },
        { item: 'Glucose tablets', amount: '4 tablets' },
      ],
      recheck_line: 'After treating the low, eat the next meal if it is within 1 hour; otherwise take a snack with starch and protein.',
      footer_note: 'Synthetic demo — zero PHI. Finish antibiotics; keep your follow-up.',
    },
  },
};

// --------------------------- ask-clinical (grounded Q&A) ---------------------

export function fallbackClinicalAnswer(question: string, caseId: string): ClinicalAnswer {
  const q = question.toLowerCase();
  const a = fallbackAnalyses[caseId] ?? fallbackAnalyses.gupta;

  if (q.includes('24') || q.includes('next day') || q.includes('risk')) {
    return {
      answer: `The Stage 1 model places this patient at Risk Score ${computeRiskScore100(a.probability_72h)}/100 on the Suraksha Risk Index — a ${Math.round(a.probability_72h * 100)}% calibrated probability of hypoglycemia within 72h (90% conformal interval ${Math.round(a.conformal_interval_90[0] * 100)}–${Math.round(a.conformal_interval_90[1] * 100)}%), with the hazard peaking in the ${a.peak_risk_window} window — ${a.probability_72h >= a.action_threshold ? 'above the 8% action threshold (score 50) and ' : 'below the 8% action threshold (score 50), and '}${(a.probability_72h / a.gim_median).toFixed(1)}x the 2.5% GIM inpatient median (${a.cohort_percentile}th cohort percentile). The dominant drivers are ${a.drivers
        .filter((d) => d.contribution > 0)
        .slice(0, 3)
        .map((d) => `${d.feature} ${d.value_si}${d.unit ? ' ' + d.unit : ''}`)
        .join(', ')}. [1][3]`,
      citations: a.citations.filter((c) => c.index === 1 || c.index === 3),
    };
  }
  if (q.includes('hold') || q.includes('stop') || q.includes('medication') || q.includes('first')) {
    return {
      answer: `Highest-priority holds for this admission: ${a.guardrails
        .filter((g) => g.severity === 'critical' || g.severity === 'caution')
        .map((g) => g.title)
        .join('; ')}. Sick-day guidance lists metformin and SGLT2 inhibitors among medications to hold during acute illness with poor intake [1], and sulfonylureas carry the highest iatrogenic risk in older adults with reduced kidney function [3]. Metformin is dose-reduced below eGFR 45 and stopped below 30 [4].`,
      citations: a.citations.filter((c) => c.index === 1 || c.index === 3 || c.index === 4),
    };
  }
  if (q.includes('monitor') || q.includes('interval') || q.includes('checking') || q.includes('poct')) {
    return {
      answer: `While insulin or a secretagogue continues in a patient eating poorly, capillary point-of-care glucose should be checked at least every 4 hours [2]. Ordering the q4h POCT series narrows the 90% conformal interval by roughly 45% because dense surveillance removes the trajectory uncertainty Stage 1 currently imputes. Any value below 4.0 mmol/L is treated immediately with 15 g of fast-acting carbohydrate and rechecked within 15 minutes [2].`,
      citations: a.citations.filter((c) => c.index === 2),
    };
  }
  return {
    answer: `For this admission, the model places this patient at Risk Score ${computeRiskScore100(a.probability_72h)}/100 — a ${Math.round(a.probability_72h * 100)}% calibrated 72h hypoglycemia probability (${a.peak_risk_window} peak window) driven primarily by ${a.drivers[0].feature.toLowerCase()}. The guideline-grounded plan is: apply the sick-day holds listed under Deterministic Rules, start q4h POCT glucose, and reduce basal insulin where applicable [1][2]. The full dual-guideline synthesis (Diabetes Canada + RSSDI) appears in the Clinical Plan card.`,
    citations: a.citations.slice(0, 2),
  };
}

// ------------------- Counterfactual rationale (Command A) --------------------

export function fallbackCounterfactualRationale(
  probPctBefore: number,
  probPctAfter: number,
  _caseId: string,
): { rationale: string; citations: Citation[] } {
  const delta = Math.round((probPctBefore - probPctAfter) * 10) / 10;
  return {
    rationale: `Stage 1 re-score under these changes: 72h risk ${Math.round(probPctBefore)}% → ${Math.round(probPctAfter)}% (−${delta} pts), concentrated in the 8–24h window [1]. Sick-day holds plus impaired renal clearance drive the effect [3][4]; q4h POCT intercepts early falls [2]. Projection, not an order — clinician decides.`,
    citations: fallbackCitations,
  };
}

