"""Suraksha shared Pydantic v2 contracts.

Frozen field names for the inpatient hypoglycemia CDS backend. Every clinical
measurement is documented with its SI unit so that the Stage 1 model, the
Stage 2 Cohere agents, the API layer and the Streamlit demo all speak the same
language. Internal storage is always Canadian SI (glucose in mmol/L); Indian
mg/dL source values are converted at the parser boundary and the conversion is
recorded in :class:`UnitConversion`.

ZERO-PHI: these models describe synthetic teaching cases only. They must never
carry real patient identifiers, dates of birth, MRNs or free-text chart data.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "AnalyzeNoteRequest",
    "AskClinicalRequest",
    "AskClinicalResponse",
    "CitationSpan",
    "ClinicalSynthesis",
    "CohereTelemetry",
    "CohortBenchmark",
    "CounterfactualRequest",
    "CounterfactualResponse",
    "DemoManifestAct",
    "DemoManifestResponse",
    "DischargeCardResponse",
    "DriverItem",
    "DriverLens",
    "GlycoBridgeAssessment",
    "GuidelinePassage",
    "HazardBin",
    "ImputedField",
    "IntakeAdmissionPdfRequest",
    "IntakeAdmissionPdfResponse",
    "IntakeFeatureGroup",
    "IntakeFeatureItem",
    "IntakePdfPage",
    "IntakePipelineStage",
    "IntakeStage1Model",
    "IntakeStage1Result",
    "Interventions",
    "LabOrder",
    "ModelMetadata",
    "MonitoringCadence",
    "ParseDocumentResponse",
    "PatientFeatures",
    "ReasoningAuditResponse",
    "RerankDriverInput",
    "RerankDriversRequest",
    "RerankDriversResponse",
    "RerankedDriver",
    "RerankTelemetryItem",
    "SafetyFlag",
    "SHRResult",
    "SmsAlertRequest",
    "SmsAlertResponse",
    "Stage1Prediction",
    "TranscribeResponse",
    "UnitConversion",
    "VoiceAction",
    "VoiceIntentPlan",
    "VoiceCommandBody",
    "WardBed",
    "WardFloorResponse",
    "WardSummary",
]


class GlycoBridgeModel(BaseModel):
    """Base model: tolerant of extra keys so front-end payloads stay forward-compatible."""

    model_config = ConfigDict(
        extra="ignore",
        str_strip_whitespace=True,
        validate_assignment=False,
        populate_by_name=True,
    )


class StrictRequestModel(GlycoBridgeModel):
    """Base model for inbound API requests: reject unknown keys so typos surface early."""

    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Patient inputs
# ---------------------------------------------------------------------------


class PatientFeatures(BaseModel):
    """Structured admission features consumed by the Stage 1 hypoglycemia model.

    All concentrations are Canadian SI units. Optional fields are ``None`` when
    the value was not measured (the model imputes and reports it in
    ``Stage1Prediction.imputed_fields``).
    """

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    patient_id: str = Field(
        ...,
        description="Synthetic case identifier used in audit trails (no unit; never a real MRN).",
    )
    age_years: int = Field(..., ge=0, le=120, description="Age at admission in completed years (years).")
    sex: Literal["F", "M"] = Field(..., description="Biological sex recorded at admission: 'F' or 'M' (categorical, no unit).")
    country_context: Literal["canada", "india"] = Field(
        ...,
        description="Care setting that selects the guideline corpus and unit convention: 'canada' or 'india' (categorical, no unit).",
    )
    admission_diagnosis: str = Field(..., description="Primary admission diagnosis in free text (no unit).")
    weight_kg: float | None = Field(
        None, gt=0, description="Admission body weight in kilograms (kg); None when not documented."
    )
    admission_glucose_mmol: float = Field(
        ...,
        ge=0,
        le=60,
        description="First admission/random point-of-care glucose in millimoles per litre (mmol/L).",
    )
    glucose_min_8h_mmol: float | None = Field(
        None,
        ge=0,
        le=60,
        description="Minimum point-of-care glucose in the first 8 hours, in mmol/L; None when no repeat POC glucose was done.",
    )
    hba1c_pct: float = Field(
        ...,
        ge=3,
        le=20,
        description="Glycated hemoglobin HbA1c as a percentage of total hemoglobin (%).",
    )
    creatinine_umol: float = Field(
        ..., ge=0, le=2000, description="Serum creatinine in micromoles per litre (umol/L)."
    )
    egfr_ml_min: float = Field(
        ...,
        ge=0,
        le=200,
        description="Estimated glomerular filtration rate in millilitres per minute per 1.73 square metres (mL/min/1.73m2).",
    )
    albumin_g_l: float = Field(..., ge=0, le=80, description="Serum albumin in grams per litre (g/L).")
    hemoglobin_g_l: float = Field(..., ge=0, le=250, description="Hemoglobin in grams per litre (g/L).")
    sodium_mmol: float = Field(..., ge=90, le=190, description="Serum sodium in millimoles per litre (mmol/L).")
    potassium_mmol: float = Field(
        ..., ge=1, le=10, description="Serum potassium in millimoles per litre (mmol/L)."
    )
    chloride_mmol: float | None = Field(
        None, ge=50, le=150, description="Serum chloride in millimoles per litre (mmol/L); None when not measured."
    )
    bicarbonate_mmol: float | None = Field(
        None,
        ge=1,
        le=60,
        description="Serum bicarbonate (total CO2) in millimoles per litre (mmol/L); None when not measured.",
    )
    nt_probnp_ng_l: float | None = Field(
        None,
        ge=0,
        description="NT-proBNP in nanograms per litre (ng/L); None when not ordered at the reporting facility.",
    )
    poor_po_intake: bool = Field(
        ...,
        description="True when oral intake is documented as reduced below half of usual (boolean flag, no unit).",
    )
    po_intake_reduced_days: float | None = Field(
        None,
        ge=0,
        le=60,
        description="Number of consecutive days with reduced oral intake (days); None when not quantified.",
    )
    home_metformin: bool = Field(..., description="True when metformin is a home medication (boolean flag, no unit).")
    home_sulfonylurea: bool = Field(
        ..., description="True when a sulfonylurea (e.g. glimepiride, gliclazide) is a home medication (boolean flag, no unit)."
    )
    home_sglt2i: bool = Field(
        ..., description="True when an SGLT2 inhibitor (e.g. empagliflozin) is a home medication (boolean flag, no unit)."
    )
    home_dpp4i: bool = Field(
        ..., description="True when a DPP-4 inhibitor (e.g. linagliptin) is a home medication (boolean flag, no unit)."
    )
    insulin_glargine_units: float = Field(
        ...,
        ge=0,
        le=200,
        description="Total daily basal insulin glargine dose in international units per day (units/day; 0 when not prescribed).",
    )
    on_loop_diuretic_iv: bool = Field(
        ..., description="True when intravenous loop diuretic (e.g. furosemide IV) is running (boolean flag, no unit)."
    )
    heart_failure_admission: bool = Field(
        ..., description="True when the admission is for decompensated heart failure (boolean flag, no unit)."
    )


# ---------------------------------------------------------------------------
# Stage 1 model output
# ---------------------------------------------------------------------------


class HazardBin(GlycoBridgeModel):
    """One window of the discrete-time 72h hazard trajectory."""

    window: str = Field(..., description="Post-admission time window label, e.g. '0-8h', '8-24h', '24-72h' (hours).")
    hazard: float = Field(
        ..., ge=0, le=1, description="Predicted probability of a hypoglycemia event inside this window (0-1, dimensionless)."
    )
    ci_90: list[float] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="90% interval bounds [lower, upper] for the hazard, each a probability (0-1, dimensionless).",
    )


class DriverItem(GlycoBridgeModel):
    """A SHAP-ranked contributor to the 72h hypoglycemia risk."""

    feature: str = Field(..., description="Machine-readable feature key, e.g. 'egfr_ml_min' (no unit).")
    label: str = Field(..., description="Human-readable feature name for the UI (no unit).")
    value: float = Field(..., description="Observed feature value expressed in the unit given by `unit`.")
    unit: str = Field(..., description="SI unit of `value`, e.g. 'mmol/L', 'umol/L', 'g/L', 'mL/min/1.73m2', '%', 'kg'.")
    reference: str = Field(
        ..., description="Reference range or clinical anchor shown beside the value, in the same SI unit as `unit`."
    )
    shap: float = Field(
        ..., description="SHAP contribution to the log-odds of 72h hypoglycemia (log-odds, dimensionless)."
    )
    direction: Literal["increases_risk", "decreases_risk"] = Field(
        ..., description="Sign convention of the SHAP value: 'increases_risk' or 'decreases_risk' (categorical, no unit)."
    )
    modifiable: bool = Field(
        ..., description="True when the care team can act on this driver during the admission (boolean flag, no unit)."
    )


class SHRResult(GlycoBridgeModel):
    """Stress hyperglycemia ratio, which separates stress from chronic hyperglycemia."""

    value: float = Field(
        ..., ge=0, description="Stress hyperglycemia ratio = admission glucose / estimated average glucose (dimensionless ratio)."
    )
    admission_glucose_mmol: float = Field(..., ge=0, description="Admission glucose in millimoles per litre (mmol/L).")
    hba1c_pct: float = Field(..., ge=3, le=20, description="HbA1c as a percentage of total hemoglobin (%).")
    eag_mmol: float = Field(
        ..., ge=0, description="Estimated average glucose from HbA1c (1.59 x HbA1c% - 2.59) in millimoles per litre (mmol/L)."
    )
    interpretation: str = Field(..., description="Plain-language reading of the ratio for clinicians (no unit).")
    is_relative_hypo: bool = Field(
        ...,
        description="True when admission glucose sits below the HbA1c-implied average, i.e. relative hypoglycemia (boolean flag, no unit).",
    )


class ImputedField(GlycoBridgeModel):
    """A feature the model filled in, with the reason and confidence cost."""

    field: str = Field(..., description="Machine-readable name of the imputed feature (no unit).")
    label: str = Field(..., description="Human-readable feature name (no unit).")
    value: float = Field(..., description="Imputed value expressed in the unit given by `unit`.")
    unit: str = Field(..., description="SI unit of `value`, e.g. 'mmol/L', 'umol/L', 'g/L', 'mL/min/1.73m2', '%'.")
    reason: str = Field(..., description="Why the value was missing and how it was filled (no unit).")
    confidence_impact: float = Field(
        ...,
        ge=0,
        le=1,
        description="Drop in model confidence caused by this imputation, in probability points (0-1, dimensionless).",
    )


class SafetyFlag(GlycoBridgeModel):
    """Deterministic, rule-based safety alert that never depends on the LLM."""

    code: str = Field(..., description="Stable flag code, e.g. 'SGLT2I_EUGLYCEMIC_DKA_RISK' (no unit).")
    severity: Literal["critical", "high", "moderate"] = Field(
        ..., description="Severity tier: 'critical', 'high' or 'moderate' (categorical, no unit)."
    )
    title: str = Field(..., description="Short alert headline for the clinician (no unit).")
    detail: str = Field(..., description="Actionable explanation with the triggering values and their SI units.")
    guideline_ref: str = Field(..., description="Guideline citation backing the flag, e.g. 'Diabetes Canada 2018, Ch. 15' (no unit).")


class LabOrder(GlycoBridgeModel):
    """A suggested lab that would shrink the uncertainty interval."""

    code: str = Field(..., description="Order code, e.g. 'POC_GLUCOSE', 'BMP', 'BHB' (no unit).")
    name: str = Field(..., description="Display name of the test (no unit).")
    urgency: Literal["stat", "urgent", "routine"] = Field(
        ..., description="Turnaround expectation: 'stat', 'urgent' or 'routine' (categorical, no unit)."
    )
    rationale: str = Field(..., description="Why this test changes management, referencing SI thresholds (no unit).")
    narrows_ci_by: float = Field(
        ...,
        ge=0,
        le=1,
        description="Expected reduction in the width of the 90% conformal interval, in probability points (0-1, dimensionless).",
    )


class ModelMetadata(GlycoBridgeModel):
    """Held-out performance of the frozen Stage 1 model.

    The base four metrics (``auroc``/``auprc``/``brier``/``ece``) stay frozen
    for backwards compatibility; the GlucoGuard ensemble additionally reports
    its official hidden-test calibration metrics (``model_format``, ``r2``
    (Nagelkerke), ``emax``, ``eavg``, ``ece``, ``slope``, ``test_auroc``).
    Fields the active artifact does not measure stay ``None`` rather than
    being fabricated.
    """

    source: str = Field(..., description="Training/validation data provenance, e.g. 'Health Data Nexus synthetic benchmark' (no unit).")
    auroc: float = Field(..., ge=0, le=1, description="Area under the ROC curve on the held-out set (0-1, dimensionless).")
    auprc: float | None = Field(
        None, ge=0, le=1,
        description="Area under the precision-recall curve on the held-out set (0-1, dimensionless); None when not reported.",
    )
    brier: float | None = Field(
        None, ge=0, le=1,
        description="Brier score on the held-out set (0-1, lower is better; dimensionless); None when not reported.",
    )
    ece: float | None = Field(
        None, ge=0, le=1,
        description="Expected calibration error on the held-out set (0-1, lower is better; dimensionless); None when not reported.",
    )
    model_format: str | None = Field(
        None,
        description="Trained-bundle format id, e.g. 'glucoguard-ensemble-v1' (no unit).",
    )
    test_auroc: float | None = Field(
        None, ge=0, le=1, description="Official hidden-test AUROC (0-1, dimensionless); None when not evaluated.",
    )
    r2: float | None = Field(
        None,
        description="Official hidden-test Nagelkerke R-squared (dimensionless); None when not evaluated.",
    )
    emax: float | None = Field(
        None, ge=0, le=1,
        description="Official hidden-test maximum calibration error Emax (0-1, dimensionless); None when not evaluated.",
    )
    eavg: float | None = Field(
        None, ge=0, le=1,
        description="Official hidden-test average calibration error Eavg (0-1, dimensionless); None when not evaluated.",
    )
    slope: float | None = Field(
        None,
        description="Official hidden-test calibration slope (dimensionless); None when not evaluated.",
    )


class CohortBenchmark(GlycoBridgeModel):
    """Prevalence context so the probability is read against a base rate."""

    label: str = Field(..., description="Cohort description, e.g. 'Canadian inpatient T2DM, 72h' (no unit).")
    prevalence: float = Field(
        ..., ge=0, le=1, description="72h hypoglycemia prevalence in that cohort (0-1, dimensionless)."
    )
    source: str = Field(..., description="Where the prevalence estimate comes from (no unit).")


class MonitoringCadence(GlycoBridgeModel):
    """Risk-stratified bedside surveillance tier derived from the 72h probability."""

    tier: Literal["low", "moderate", "severe", "critical"] = Field(
        ..., description="Monitoring tier: 'low', 'moderate', 'severe' or 'critical' (categorical, no unit)."
    )
    label: str = Field(..., description="Human-readable tier label, e.g. 'Critical · Intensive' (no unit).")
    poc_interval: str = Field(
        ..., description="Point-of-care capillary glucose interval, e.g. 'q1–2h POC glucose' (no unit)."
    )
    lab_interval: str = Field(
        ..., description="Serum lab interval, e.g. 'q4–6h BMP / Cr / K+' (no unit)."
    )
    labs_recommended: list[str] = Field(
        default_factory=list, description="Ordered lab/monitoring recommendations for this tier (no unit)."
    )
    escalation: str = Field(..., description="Deterministic escalation action for this tier (no unit).")


class Stage1Prediction(GlycoBridgeModel):
    """Full Stage 1 output card: calibrated risk, uncertainty, drivers and guardrails."""

    case_id: str = Field(..., description="Synthetic case identifier (no unit).")
    probability_72h: float = Field(
        ..., ge=0, le=1, description="Calibrated probability of any serum glucose <4.0 mmol/L within 72h (0-1, dimensionless)."
    )
    conformal_interval_90: list[float] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="90% split-conformal interval [lower, upper] for probability_72h, each a probability (0-1, dimensionless).",
    )
    abstain: bool = Field(
        ..., description="True when the conformal interval is too wide to act on and the model abstains (boolean flag, no unit)."
    )
    threshold: float = Field(
        ..., ge=0, le=1, description="Decision threshold used to assign risk_band (0-1, dimensionless)."
    )
    risk_band: Literal["low", "moderate", "high"] = Field(
        ..., description="Traffic-light risk band: 'low', 'moderate' or 'high' (categorical, no unit)."
    )
    risk_score_100: int = Field(
        ...,
        ge=1,
        le=99,
        description=(
            "Suraksha Risk Index on the 0-100 acuity scale (1-99, dimensionless): the exact "
            "8% action threshold maps to 50. Deterministic rescaling of probability_72h; "
            "the calibrated probability remains the number of record."
        ),
    )
    cohort_benchmark: CohortBenchmark = Field(..., description="Base-rate context for this patient's risk band.")
    hazard_trajectory: list[HazardBin] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Three hazard bins covering 0-8h, 8-24h and 24-72h post-admission (probabilities, 0-1).",
    )
    peak_risk_window: str = Field(..., description="Window with the highest hazard, e.g. '8-24h' (hours).")
    top_drivers: list[DriverItem] = Field(
        default_factory=list, description="SHAP drivers sorted by absolute contribution (values carry their own SI units)."
    )
    shr: SHRResult = Field(..., description="Stress hyperglycemia ratio decomposition for this admission.")
    imputed_fields: list[ImputedField] = Field(
        default_factory=list, description="Features that were missing and filled, with SI values and confidence cost."
    )
    clinical_safety_flags: list[SafetyFlag] = Field(
        default_factory=list, description="Deterministic safety alerts raised for this case."
    )
    active_lab_orders: list[LabOrder] = Field(
        default_factory=list, description="Suggested labs that would narrow the conformal interval."
    )
    model_metadata: ModelMetadata = Field(..., description="Held-out performance of the Stage 1 model.")
    monitoring_cadence: MonitoringCadence | None = Field(
        default=None, description="Risk-stratified bedside monitoring and lab cadence for this probability."
    )


# ---------------------------------------------------------------------------
# Stage 2 RAG / Cohere output
# ---------------------------------------------------------------------------


class GuidelinePassage(GlycoBridgeModel):
    """A retrieved chunk from the Canada or India guideline corpus."""

    id: str = Field(..., description="Stable passage id, e.g. 'DC2018-15-3' (no unit).")
    source: str = Field(..., description="Guideline title, e.g. 'Diabetes Canada Clinical Practice Guidelines 2018' (no unit).")
    chapter: str = Field(..., description="Chapter or section heading inside the source (no unit).")
    country: Literal["canada", "india"] = Field(
        ..., description="Jurisdiction the passage applies to: 'canada' or 'india' (categorical, no unit)."
    )
    title: str = Field(..., description="Short passage title for the citation chip (no unit).")
    text: str = Field(..., description="Verbatim guideline text; glucose thresholds inside keep their original unit, with mmol/L added where the source is mg/dL.")


class RerankTelemetryItem(GlycoBridgeModel):
    """Per-passage before/after record of the Cohere rerank call."""

    passage_id: str = Field(..., description="Passage id this row describes (no unit).")
    title: str = Field(..., description="Passage title for display (no unit).")
    score_before: float | None = Field(
        None, description="Dense-retrieval similarity score before reranking (cosine, 0-1, dimensionless); None when absent."
    )
    score_after: float | None = Field(
        None, description="Cohere rerank relevance score after reranking (0-1, dimensionless); None when not scored."
    )
    rank_before: int = Field(..., ge=1, description="1-based rank before reranking (position, no unit).")
    rank_after: int = Field(..., ge=1, description="1-based rank after reranking (position, no unit).")
    kept: bool = Field(..., description="True when the passage survived into the final top-k context (boolean flag, no unit).")


class CitationSpan(GlycoBridgeModel):
    """Character offsets that anchor a sentence of the narrative to a passage."""

    start: int = Field(..., ge=0, description="Start character offset in the narrative (characters, 0-based).")
    end: int = Field(..., ge=0, description="End character offset in the narrative (characters, exclusive).")
    text: str = Field(..., description="Narrative text covered by the span (no unit).")
    passage_id: str = Field(..., description="Guideline passage id supporting the span (no unit).")
    source: str = Field(..., description="Guideline source name shown in the citation chip (no unit).")


class CohereTelemetry(GlycoBridgeModel):
    """One Cohere API call, recorded for the reasoning audit trail."""

    model: str = Field(..., description="Cohere model id, e.g. 'command-a-03-2025' (no unit).")
    purpose: str = Field(..., description="Call purpose, e.g. 'rerank', 'synthesize', 'translate' (no unit).")
    latency_ms: float = Field(..., ge=0, description="Wall-clock latency of the call in milliseconds (ms).")
    request_tokens: int | None = Field(
        None, ge=0, description="Prompt/input token count reported by Cohere (tokens, count); None when not reported."
    )
    response_tokens: int | None = Field(
        None, ge=0, description="Completion/output token count reported by Cohere (tokens, count); None when not reported."
    )
    cache_hit: bool = Field(..., description="True when the response came from the local cache (boolean flag, no unit).")
    success: bool = Field(..., description="True when the call returned a usable response (boolean flag, no unit).")


class ClinicalSynthesis(GlycoBridgeModel):
    """Grounded narrative plus the evidence and telemetry that produced it."""

    audience: Literal["physician", "patient"] = Field(
        ..., description="Target reader of the narrative: 'physician' or 'patient' (categorical, no unit)."
    )
    narrative: str = Field(..., description="Generated prose; all glucose values are stated in mmol/L with mg/dL in parentheses where useful.")
    citations: list[CitationSpan] = Field(
        default_factory=list, description="Character-offset citations into `narrative`."
    )
    rag_passages: list[GuidelinePassage] = Field(
        default_factory=list, description="Guideline passages supplied to the model as context."
    )
    cohere_telemetry: list[CohereTelemetry] = Field(
        default_factory=list, description="Every Cohere call made while producing this synthesis."
    )


class GlycoBridgeAssessment(GlycoBridgeModel):
    """Top-level payload returned by ``POST /analyze`` for one case."""

    case_id: str = Field(..., description="Synthetic case identifier (no unit).")
    features: PatientFeatures = Field(..., description="Structured admission features in SI units.")
    stage1: Stage1Prediction = Field(..., description="Stage 1 model output with uncertainty and drivers.")
    physician_synthesis: ClinicalSynthesis = Field(..., description="Clinician-facing grounded narrative.")
    patient_card: str = Field(..., description="Plain-language patient education card; glucose values in mmol/L.")
    generated_at: datetime = Field(..., description="UTC timestamp when the assessment was assembled (ISO 8601).")


# ---------------------------------------------------------------------------
# Counterfactuals
# ---------------------------------------------------------------------------


class Interventions(GlycoBridgeModel):
    """Discrete levers the clinician can toggle in the what-if panel."""

    hold_metformin: bool = Field(False, description="Hold metformin for the next 48h (boolean flag, no unit).")
    hold_empagliflozin: bool = Field(
        False, description="Hold the SGLT2 inhibitor (empagliflozin) for the next 48h (boolean flag, no unit)."
    )
    glargine_units: float | None = Field(
        None,
        ge=0,
        le=200,
        description="Simulated basal insulin glargine dose in international units per day (units/day); None keeps the current dose.",
    )
    hold_sulfonylurea: bool = Field(
        False, description="Hold the home sulfonylurea for the next 48h (boolean flag, no unit)."
    )
    q4h_poct_monitoring: bool = Field(
        False, description="Switch to point-of-care glucose checks every 4 hours (boolean flag, no unit)."
    )


class CounterfactualRequest(StrictRequestModel):
    """Inbound payload for ``POST /counterfactual``."""

    case_id: str = Field(..., description="Synthetic case identifier (no unit).")
    features: PatientFeatures = Field(..., description="Current admission features in SI units.")
    interventions: Interventions = Field(..., description="Levers to simulate; defaults mean 'no change'.")


class CounterfactualResponse(GlycoBridgeModel):
    """Simulated risk under the requested interventions, with per-lever attribution."""

    case_id: str = Field(..., description="Synthetic case identifier (no unit).")
    base_probability_72h: float = Field(
        ..., ge=0, le=1, description="72h hypoglycemia probability before any intervention (0-1, dimensionless)."
    )
    simulated_probability_72h: float = Field(
        ..., ge=0, le=1, description="72h hypoglycemia probability after applying the interventions (0-1, dimensionless)."
    )
    delta: float = Field(
        ..., ge=-1, le=1, description="simulated minus base probability, in probability points (dimensionless)."
    )
    base_risk_score_100: int = Field(
        ...,
        ge=1,
        le=99,
        description="Suraksha Risk Index (0-100 acuity scale) before any intervention (dimensionless).",
    )
    simulated_risk_score_100: int = Field(
        ...,
        ge=1,
        le=99,
        description="Suraksha Risk Index (0-100 acuity scale) after applying the interventions (dimensionless).",
    )
    score_delta: int = Field(
        ...,
        ge=-98,
        le=98,
        description="simulated_risk_score_100 minus base_risk_score_100, in index points (dimensionless).",
    )
    base_hazard_trajectory: list[HazardBin] = Field(
        ..., min_length=3, max_length=3, description="Hazard bins for 0-8h, 8-24h and 24-72h before intervention (probabilities, 0-1)."
    )
    simulated_hazard_trajectory: list[HazardBin] = Field(
        ..., min_length=3, max_length=3, description="Hazard bins for 0-8h, 8-24h and 24-72h after intervention (probabilities, 0-1)."
    )
    interventions_applied: list[str] = Field(
        default_factory=list, description="Human-readable list of the levers that actually changed the simulation (no unit)."
    )
    per_intervention_delta: list[dict[str, Any]] = Field(
        default_factory=list,
        description="One row per lever, each {'intervention': str, 'delta': float} where delta is in probability points (dimensionless).",
    )
    narrative: str = Field(..., description="Clinician-facing explanation of the simulated effect, with SI glucose values (mmol/L).")
    conformal_interval_90: list[float] = Field(
        ...,
        min_length=2,
        max_length=2,
        description="90% interval [lower, upper] around the simulated probability, each 0-1 (dimensionless).",
    )
    monitoring_cadence: MonitoringCadence | None = Field(
        default=None,
        description="Monitoring cadence re-stratified on simulated_probability_72h (the post-lever tier).",
    )
    base_monitoring_cadence: MonitoringCadence | None = Field(
        default=None,
        description="Monitoring cadence for the pre-intervention probability, for the step-down comparison.",
    )


class ReasoningAuditResponse(GlycoBridgeModel):
    """Evidence trail for ``GET /audit/{case_id}``."""

    case_id: str = Field(..., description="Synthetic case identifier (no unit).")
    stage1: Stage1Prediction = Field(..., description="Stage 1 output being audited.")
    rag_telemetry: list[RerankTelemetryItem] = Field(
        default_factory=list, description="Retrieval and rerank ranks for every candidate passage."
    )
    cohere_telemetry: list[CohereTelemetry] = Field(
        default_factory=list, description="Every Cohere call made while answering the audit questions."
    )
    citations: list[CitationSpan] = Field(default_factory=list, description="Citations backing the audit answers.")
    audit_questions: list[str] = Field(default_factory=list, description="Questions the audit answered (no unit).")
    audit_answers: list[str] = Field(default_factory=list, description="Answers aligned 1:1 with `audit_questions` (no unit).")


# ---------------------------------------------------------------------------
# Document parsing, transcription and discharge
# ---------------------------------------------------------------------------


class UnitConversion(GlycoBridgeModel):
    """An explicit mg/dL -> SI (or other) conversion so nothing is silently rescaled."""

    parameter: str = Field(..., description="Analyte name, e.g. 'Random glucose', 'Creatinine', 'Albumin' (no unit).")
    original_value: float = Field(..., description="Value as written in the source document (in `original_unit`).")
    original_unit: str = Field(..., description="Source unit, e.g. 'mg/dL', 'g/dL', 'umol/L'.")
    converted_value: float = Field(..., description="Value after conversion (in `converted_unit`).")
    converted_unit: str = Field(..., description="Target SI unit, e.g. 'mmol/L', 'umol/L', 'g/L'.")


class ParseDocumentResponse(GlycoBridgeModel):
    """Output of ``POST /parse-document`` for an uploaded lab sheet or note."""

    markdown_text: str = Field(..., description="Structured markdown rendering of the uploaded document (no unit).")
    parsed_fields: dict[str, str] = Field(
        default_factory=dict,
        description="Flattened key/value pairs extracted from the document; numeric values are strings in SI units.",
    )
    unit_conversions: list[UnitConversion] = Field(
        default_factory=list, description="Every unit conversion applied while normalizing to SI."
    )
    parse_model: str = Field(..., description="Model or parser that produced the markdown, e.g. 'command-a-vision' (no unit).")


class TranscribeResponse(GlycoBridgeModel):
    """Output of ``POST /transcribe`` for a clinician dictation clip."""

    text: str = Field(..., description="Transcript text (no unit).")
    language: str = Field(..., description="BCP-47 language code of the transcript, e.g. 'en', 'hi', 'pa' (no unit).")
    duration_s: float | None = Field(
        None, ge=0, description="Audio duration in seconds (s); None when the provider does not report it."
    )
    transcribe_model: str = Field(..., description="Speech model id, e.g. 'cohere-transcribe' (no unit).")


class DischargeCardResponse(GlycoBridgeModel):
    """Plain-language, translated discharge instructions for the patient."""

    case_id: str = Field(..., description="Synthetic case identifier (no unit).")
    language: str = Field(..., description="BCP-47 language code of the translated card, e.g. 'en', 'hi', 'pa' (no unit).")
    plain_summary: str = Field(..., description="Grade-6 reading level summary; glucose values in mmol/L (and mg/dL where useful).")
    warning_signs: list[str] = Field(
        default_factory=list, description="Symptoms that should trigger urgent care; each may carry a glucose threshold in mmol/L."
    )
    when_to_seek_help: str = Field(..., description="Escalation instructions with local emergency numbers (no unit).")
    translated_text: str = Field(..., description="The full card translated into `language` (no unit).")
    translation_model: str = Field(..., description="Model used for translation, e.g. 'command-a-03-2025' (no unit).")


# ---------------------------------------------------------------------------
# Request bodies
# ---------------------------------------------------------------------------


class AnalyzeNoteRequest(StrictRequestModel):
    """Inbound payload for ``POST /analyze-note``: free text, a case id, or both."""

    case_id: str | None = Field(None, description="Existing synthetic case id to load first (no unit).")
    note_text: str | None = Field(None, description="Raw admission note to parse; labs may be in mg/dL and are converted to SI.")
    features: PatientFeatures | None = Field(
        None, description="Pre-parsed features in SI units; overrides values parsed from `note_text`."
    )


class AskClinicalRequest(StrictRequestModel):
    """Inbound payload for ``POST /ask`` (guideline Q&A with citations)."""

    case_id: str | None = Field(None, description="Synthetic case id whose context should be injected (no unit).")
    question: str = Field(..., min_length=1, description="Clinician question in natural language (no unit).")
    features: PatientFeatures | None = Field(
        None, description="Optional structured features in SI units used to personalize retrieval."
    )
    top_k: int = Field(4, ge=1, le=12, description="Number of passages to keep after reranking (count, no unit).")


class AskClinicalResponse(GlycoBridgeModel):
    """Grounded answer with citations and full retrieval telemetry."""

    answer: str = Field(..., description="Answer text grounded in the retrieved passages; glucose thresholds in mmol/L.")
    citations: list[CitationSpan] = Field(default_factory=list, description="Character-offset citations into `answer`.")
    passages: list[GuidelinePassage] = Field(default_factory=list, description="Guideline passages used as context.")
    cohere_telemetry: list[CohereTelemetry] = Field(default_factory=list, description="Cohere calls made for this answer.")
    rerank_telemetry: list[RerankTelemetryItem] = Field(
        default_factory=list, description="Per-passage before/after ranks from the rerank step."
    )


# ---------------------------------------------------------------------------
# Dynamic clinical driver re-ranking (rerank-v5.0-pro)
# ---------------------------------------------------------------------------

DriverLens = Literal["shap", "modifiable", "renal", "overnight", "custom"]


class RerankDriverInput(GlycoBridgeModel):
    """One risk driver as sent by the frontend (Stage-1 ``DriverItem`` shape).

    All fields except ``feature`` default so partial driver objects still work;
    ``label`` falls back to the feature key and ``direction`` to the sign of
    ``shap`` when omitted.
    """

    feature: str = Field(..., description="Machine-readable feature key, e.g. 'egfr_ml_min' (no unit).")
    label: str | None = Field(None, description="Human-readable feature name; defaults to `feature` (no unit).")
    value: float = Field(0.0, description="Observed value in the unit given by `unit`.")
    unit: str = Field("", description="SI unit of `value`, e.g. 'mmol/L' (no unit).")
    reference: str = Field("", description="Cohort reference or clinical anchor in the same SI unit (no unit).")
    shap: float = Field(0.0, description="SHAP contribution to the log-odds of 72h hypoglycemia (log-odds, dimensionless).")
    direction: Literal["increases_risk", "decreases_risk"] | None = Field(
        None, description="Sign convention; derived from `shap` when omitted (categorical, no unit)."
    )
    modifiable: bool = Field(False, description="True when the care team can act on this driver now (boolean flag, no unit).")


class RerankDriversRequest(StrictRequestModel):
    """Inbound payload for ``POST /api/rerank-drivers``."""

    case_id: str | None = Field(
        None, description="Optional synthetic case id (short alias ok) whose Stage 1 drivers should be re-ranked (no unit)."
    )
    lens: DriverLens = Field(
        "shap", description="Clinical lens selecting the re-ranking query: shap/modifiable/renal/overnight/custom (categorical, no unit)."
    )
    query: str | None = Field(
        None, description="Free-text clinical question for the 'custom' lens; ignored for pre-defined lenses (no unit)."
    )
    drivers: list[RerankDriverInput] | None = Field(
        None, description="Explicit driver list; when omitted, drivers are resolved from the case's Stage 1 prediction."
    )
    force_refresh: bool = Field(False, description="Bypass the on-disk rerank cache for this call (boolean flag, no unit).")


class RerankedDriver(GlycoBridgeModel):
    """One driver carrying both the SHAP and the Cohere rerank view."""

    feature: str = Field(..., description="Machine-readable feature key (no unit).")
    label: str = Field(..., description="Human-readable feature name (no unit).")
    value: float = Field(..., description="Observed value in the unit given by `unit`.")
    unit: str = Field(..., description="SI unit of `value` (no unit).")
    reference: str = Field(..., description="Cohort reference or clinical anchor in the same SI unit (no unit).")
    shap: float = Field(..., description="SHAP contribution to the log-odds of 72h hypoglycemia (log-odds, dimensionless).")
    direction: Literal["increases_risk", "decreases_risk"] = Field(
        ..., description="Sign convention of the SHAP value (categorical, no unit)."
    )
    modifiable: bool = Field(..., description="True when the care team can act on this driver now (boolean flag, no unit).")
    rerank_score: float = Field(
        ..., ge=0, le=1, description="Cohere rerank-v5.0-pro relevance score for this driver under the active lens (0-1, dimensionless)."
    )
    rerank_rank: int = Field(..., ge=1, description="1-based rank under the active lens (position, no unit).")
    shap_rank: int = Field(..., ge=1, description="1-based rank by absolute SHAP contribution (position, no unit).")
    rank_delta: int = Field(
        ..., description="shap_rank minus rerank_rank: positive means the lens promotes this driver (position, no unit)."
    )
    clinical_rationale: str = Field(
        ..., description="Short deterministic explanation of the lens decision for this driver (no unit)."
    )


class RerankDriversResponse(GlycoBridgeModel):
    """Output of ``POST /api/rerank-drivers``."""

    lens: DriverLens = Field(..., description="Clinical lens used for this re-ranking (categorical, no unit).")
    query_used: str = Field(..., description="Exact rerank query sent to rerank-v5.0-pro (no unit).")
    model: str = Field(..., description="Cohere model id that produced the scores (no unit).")
    latency_ms: int = Field(..., ge=0, description="Wall-clock latency of the whole endpoint call in milliseconds (ms).")
    mode: Literal["live", "cached", "fallback"] = Field(
        ..., description="live = fresh Cohere call, cached = disk cache, fallback = deterministic offline ordering (categorical, no unit)."
    )
    ordered_drivers: list[RerankedDriver] = Field(
        ..., description="Drivers ordered by lens relevance, each with SHAP comparison fields."
    )


# ---------------------------------------------------------------------------
# Voice command (cohere-transcribe + command-a-plus structured intent router)
# ---------------------------------------------------------------------------


class VoiceSetInterventionsPayload(GlycoBridgeModel):
    """Medication/monitoring toggles emitted by the voice router."""

    hold_metformin: bool | None = Field(None, description="Hold metformin (boolean flag, no unit).")
    hold_empagliflozin: bool | None = Field(None, description="Hold the SGLT2 inhibitor empagliflozin (boolean flag, no unit).")
    hold_sulfonylurea: bool | None = Field(None, description="Hold the home sulfonylurea (boolean flag, no unit).")
    q4h_poct_monitoring: bool | None = Field(
        None, description="Start q4h point-of-care glucose monitoring (boolean flag, no unit)."
    )
    glargine_units: int | None = Field(
        None, ge=0, le=200, description="New basal insulin glargine dose in units/day (units/day); None keeps the current dose."
    )


class VoiceSetDriverLensPayload(GlycoBridgeModel):
    """Switch the driver panel lens."""

    lens: DriverLens = Field(..., description="Clinical lens: shap/modifiable/renal/overnight/custom (categorical, no unit).")
    query: str | None = Field(None, description="Free-text query for the 'custom' lens (no unit).")


class VoiceSwitchViewPayload(GlycoBridgeModel):
    """Switch the workstation view (and optionally the card language)."""

    view: Literal["workstation", "discharge"] = Field(..., description="Target view (categorical, no unit).")
    language: Literal["en", "hi", "pa", "gu", "fr"] | None = Field(
        None, description="Discharge-card language when the view is 'discharge' (categorical, no unit)."
    )


class VoiceOpenDrawerPayload(GlycoBridgeModel):
    """Open one tab of the Cohere audit drawer."""

    tab: Literal["thinking", "rerank", "parse", "voice", "note"] = Field(..., description="Drawer tab (categorical, no unit).")


class VoiceAskClinicalPayload(GlycoBridgeModel):
    """Forward a clinical question to the guideline Q&A."""

    question: str = Field(..., description="Verbatim clinical question for the cited RAG answer (no unit).")


class VoiceSwitchCasePayload(GlycoBridgeModel):
    """Load another synthetic case."""

    case_id: Literal["gupta", "patel", "chen"] = Field(..., description="Short case id (categorical, no unit).")


class SetInterventionsAction(GlycoBridgeModel):
    type: Literal["set_interventions"] = Field(..., description="Discriminator: always 'set_interventions' (no unit).")
    payload: VoiceSetInterventionsPayload = Field(..., description="Intervention toggles to apply.")


class SetDriverLensAction(GlycoBridgeModel):
    type: Literal["set_driver_lens"] = Field(..., description="Discriminator: always 'set_driver_lens' (no unit).")
    payload: VoiceSetDriverLensPayload = Field(..., description="Lens to select.")


class SwitchViewAction(GlycoBridgeModel):
    type: Literal["switch_view"] = Field(..., description="Discriminator: always 'switch_view' (no unit).")
    payload: VoiceSwitchViewPayload = Field(..., description="View (and optional language) to switch to.")


class OpenDrawerAction(GlycoBridgeModel):
    type: Literal["open_drawer"] = Field(..., description="Discriminator: always 'open_drawer' (no unit).")
    payload: VoiceOpenDrawerPayload = Field(..., description="Drawer tab to open.")


class AskClinicalAction(GlycoBridgeModel):
    type: Literal["ask_clinical"] = Field(..., description="Discriminator: always 'ask_clinical' (no unit).")
    payload: VoiceAskClinicalPayload = Field(..., description="Clinical question to answer with citations.")


class SwitchCaseAction(GlycoBridgeModel):
    type: Literal["switch_case"] = Field(..., description="Discriminator: always 'switch_case' (no unit).")
    payload: VoiceSwitchCasePayload = Field(..., description="Case to load.")


VoiceAction = Annotated[
    Union[
        SetInterventionsAction,
        SetDriverLensAction,
        SwitchViewAction,
        OpenDrawerAction,
        AskClinicalAction,
        SwitchCaseAction,
    ],
    Field(discriminator="type"),
]
"""The exact action union the voice router may emit (discriminated on `type`)."""


class VoiceIntentPlan(GlycoBridgeModel):
    """Structured plan the command-a-plus router must return for one transcript."""

    summary: str = Field(..., description="One-sentence confirmation of what the workstation will do (no unit).")
    actions: list[VoiceAction] = Field(..., min_length=1, description="One or more UI actions to apply, in order.")


class VoiceCommandBody(StrictRequestModel):
    """Inbound JSON payload for ``POST /api/voice-command`` (multipart: file + form fields)."""

    transcript: str | None = Field(None, description="Already-transcribed bedside utterance (no unit).")
    preset_id: Literal["titrate_gupta", "rerank_renal", "hindi_discharge", "open_thinking", "ask_linagliptin"] | None = Field(
        None, description="Demo preset id mapping to a realistic bedside utterance (categorical, no unit)."
    )
    case_id: str | None = Field(None, description="Optional current case id for routing context, e.g. 'gupta' (no unit).")
    language: str = Field("en", description="BCP-47 language hint for transcription, e.g. 'en', 'hi' (no unit).")
    force_refresh: bool = Field(False, description="Bypass the on-disk router cache for this call (boolean flag, no unit).")


# ---------------------------------------------------------------------------
# Guided demo manifest (GET /api/demo-manifest)
# ---------------------------------------------------------------------------


class DemoManifestAct(GlycoBridgeModel):
    """One act of the guided demo rail (backend of record, no Cohere call)."""

    id: str = Field(..., description="Stable act identifier used by the demo rail, e.g. 'live-intake' (no unit).")
    index: int = Field(
        ...,
        ge=1,
        description=(
            "Legacy 5-act rail position kept for backward compatibility: the pre-act "
            "intake step shares index 1 with 'risk-reveal' (position, no unit)."
        ),
    )
    flow_index: int = Field(
        1,
        ge=1,
        description="Unambiguous 1-based position in the 6-act guided flow, intake first (position, no unit).",
    )
    title: str = Field(..., description="Short act title shown on the rail (no unit).")
    headline: str = Field(..., description="One-line clinical hook shown above the act (no unit).")
    default_case_id: str = Field(..., description="Synthetic case loaded when the act starts (no unit).")
    cohere_models: list[str] = Field(
        default_factory=list, description="Cohere model ids exercised by this act, in call order (no unit)."
    )
    endpoints: list[str] = Field(
        default_factory=list, description="Backend routes this act calls, e.g. '/api/analyze-note' (no unit)."
    )
    presenter_cue: str = Field(..., description="Deterministic line the presenter says while the act runs (no unit).")
    optional_live_intake: list[str] = Field(
        default_factory=list, description="Optional live-capture detours offered during this act (no unit)."
    )
    languages: list[str] = Field(
        default_factory=list, description="Target language codes offered by this act, e.g. 'hi' (no unit)."
    )
    lenses: list[str] = Field(
        default_factory=list, description="Clinical lens ids offered by this act, e.g. 'renal' (no unit)."
    )


class DemoManifestResponse(GlycoBridgeModel):
    """Output of ``GET /api/demo-manifest``: the 6-act guided demo script."""

    demo_title: str = Field(..., description="Display title of the guided demo (no unit).")
    estimated_minutes: float = Field(..., ge=0, description="Presenter runtime estimate in minutes (min).")
    acts: list[DemoManifestAct] = Field(..., min_length=1, description="Acts in presentation order.")
    flow: list[str] = Field(
        default_factory=list,
        description="Act ids in 6-act presentation order, intake first (no unit).",
    )


# ---------------------------------------------------------------------------
# Live 3-page PDF intake (POST /api/intake-admission-pdf)
# ---------------------------------------------------------------------------
# The Act 0 contract: Diabetes Challenge.pdf pp. 5-7 -> parse-v5.0 markdown ->
# Canadian SI feature vector -> Stage 1 score. Every field name is pinned by
# app/frontend/src/types.ts (IntakePipelineResult).

IntakeFlag = Literal["danger", "teal", "neutral"]
IntakeStageId = Literal["document", "parse", "extract", "stage1"]
IntakeMode = Literal["live", "cached", "fallback"]


class IntakePdfPage(GlycoBridgeModel):
    """One parsed page of the admission PDF."""

    page_number: int = Field(..., ge=1, description="Page number inside the source PDF, e.g. 5 (page).")
    label: str = Field(..., description="Short page label for the viewer tab, e.g. 'HPI & Meds' (no unit).")
    image_url: str = Field(
        ...,
        description="Page render: a whitelisted /api/assets/... path for the preset, or an inline data: URI for an upload (no unit).",
    )
    markdown_snippet: str = Field(..., description="Whitespace-collapsed parse-v5.0 markdown excerpt for this page (no unit).")
    highlights: list[str] = Field(
        default_factory=list, description="Key OCR/table lines pulled from this page (no unit)."
    )


class IntakePipelineStage(GlycoBridgeModel):
    """One node of the 4-stage intake workflow diagram."""

    id: IntakeStageId = Field(..., description="Stage id: 'document', 'parse', 'extract' or 'stage1' (no unit).")
    label: str = Field(..., description="Human label, e.g. 'Cohere parse-v5.0' (no unit).")
    model: str = Field(..., description="Model or component that ran this stage, e.g. 'parse-v5.0' (no unit).")
    status: Literal["pending", "running", "done"] = Field(..., description="Stage lifecycle state (no unit).")
    latency_ms: int = Field(..., ge=0, description="Wall-clock time spent in this stage (ms).")
    metric: str = Field(..., description="One-line outcome, e.g. '3 pages' or '44.8%' (no unit).")


class IntakeFeatureItem(GlycoBridgeModel):
    """One extracted SI feature with page provenance."""

    label: str = Field(..., description="Feature label, e.g. 'Admission glucose' (no unit).")
    value: str = Field(..., description="Display value with its SI unit, e.g. '4.3 mmol/L' (no unit).")
    page: int = Field(..., ge=1, description="Source page number the provenance chip jumps to (page).")
    flag: IntakeFlag = Field(..., description="Traffic-light flag: 'danger', 'teal' or 'neutral' (no unit).")


class IntakeFeatureGroup(GlycoBridgeModel):
    """A hairline clinical signal group (Glycemic Trap, Renal & Intake Stress, ...)."""

    group: str = Field(..., description="Group heading, e.g. 'Glycemic Trap' (no unit).")
    items: list[IntakeFeatureItem] = Field(..., min_length=1, description="Items in this group.")


class IntakeStage1Model(GlycoBridgeModel):
    """Stage 1 model provenance: the zero-PHI weights-only artifact."""

    active_name: str = Field(..., description="Short active model slot name, e.g. 'HDN Champion v3' (no unit).")
    artifact_path: str = Field(..., description="Repo-relative weights artifact path, e.g. 'models/stage1_model.json' (no unit).")
    cv_auroc: float | None = Field(None, ge=0, le=1, description="5-fold grouped CV AUROC from the artifact (0-1).")
    test_auroc: float | None = Field(None, ge=0, le=1, description="Official hidden-test AUROC (0-1).")
    test_r2: float | None = Field(None, description="Official hidden-test R2 (dimensionless).")
    test_eavg: float | None = Field(None, ge=0, description="Official hidden-test expected calibration error Eavg (0-1).")
    test_slope: float | None = Field(None, description="Official hidden-test calibration slope (dimensionless).")
    swap_ready: str = Field(
        ...,
        description="Display label for the hot-swap slot, e.g. 'Noel C=0.827 drop-in ready' (no unit).",
    )


class IntakeStage1Result(GlycoBridgeModel):
    """Stage 1 risk handoff at the end of the intake pipeline."""

    probability_72h: float = Field(..., ge=0, le=1, description="Calibrated 72h hypoglycemia probability (0-1).")
    conformal_interval_90: list[float] = Field(
        ..., min_length=2, max_length=2, description="90% split-conformal interval [lower, upper] (0-1)."
    )
    peak_risk_window: str = Field(..., description="Window with the highest hazard, e.g. '8-24h' (hours).")
    severity: Literal["critical", "caution", "stable", "info"] = Field(
        ..., description="Presentation severity band derived from the Stage 1 risk band (no unit)."
    )


class IntakeAdmissionPdfResponse(GlycoBridgeModel):
    """Output of ``POST /api/intake-admission-pdf`` — the pinned Act 0 contract."""

    source_title: str = Field(..., description="Human source line, e.g. 'Diabetes Challenge.pdf · pp. 5–7 (Mrs. Gupta)' (no unit).")
    mode: IntakeMode = Field(..., description="'live' (fresh parse), 'cached' (disk replay) or 'fallback' (offline markdown).")
    total_latency_ms: int = Field(..., ge=0, description="End-to-end pipeline latency (ms).")
    pages: list[IntakePdfPage] = Field(..., min_length=1, description="Parsed pages in source order.")
    stages: list[IntakePipelineStage] = Field(..., min_length=1, description="Workflow stages: document, parse, extract, stage1.")
    extracted_groups: list[IntakeFeatureGroup] = Field(..., min_length=1, description="Grouped SI features with page provenance.")
    combined_markdown: str = Field(..., description="Verbatim parse-v5.0 markdown across all pages (no unit).")
    stage1_model: IntakeStage1Model = Field(..., description="Stage 1 artifact provenance and hidden-test metrics.")
    stage1_result: IntakeStage1Result = Field(..., description="Stage 1 risk handoff.")


class IntakeAdmissionPdfRequest(StrictRequestModel):
    """JSON body for the preset (no-upload) intake call."""

    preset: str = Field("mrs_gupta_pdf", description="Demo preset id; only 'mrs_gupta_pdf' is bundled (no unit).")
    force_live: bool = Field(False, description="Bypass the parse-v5.0 disk cache and force fresh API calls (boolean flag).")


# ---------------------------------------------------------------------------
# Ward command centre (35 synthetic beds, zero PHI)
# ---------------------------------------------------------------------------


class WardSummary(GlycoBridgeModel):
    """Header card for one synthetic hospital ward."""

    id: Literal["4A", "4B", "4C", "4D"] = Field(..., description="Ward id: '4A', '4B', '4C' or '4D' (no unit).")
    name: str = Field(..., description="Ward display name, e.g. '4A · North GIM' (no unit).")
    subtitle: str = Field(..., description="Short architecture / cohort description (no unit).")
    attending: str = Field(..., description="Synthetic attending physician label (no unit).")
    total_beds: int = Field(..., ge=0, description="Beds on this ward (count).")
    critical_count: int = Field(..., ge=0, description="Beds in the critical monitoring tier (count).")
    severe_count: int = Field(..., ge=0, description="Beds in the severe monitoring tier (count).")
    moderate_count: int = Field(..., ge=0, description="Beds in the moderate monitoring tier (count).")
    low_count: int = Field(..., ge=0, description="Beds in the low monitoring tier (count).")


class WardBed(GlycoBridgeModel):
    """One synthetic bed with its live Stage 1 risk and monitoring cadence."""

    bed_id: str = Field(..., description="Stable bed id, e.g. '4A-03' (no unit).")
    room: str = Field(..., description="Room label, e.g. '4A-03' (no unit).")
    ward: Literal["4A", "4B", "4C", "4D"] = Field(..., description="Ward id the bed belongs to (no unit).")
    patient_name: str = Field(..., description="Synthetic teaching-case name, e.g. 'Mrs. Gupta' (no unit).")
    age_sex: str = Field(..., description="Age and sex label, e.g. '72F' (no unit).")
    diagnosis: str = Field(..., description="Admission diagnosis summary (no unit).")
    case_id: Literal["mrs-gupta", "mr-patel", "mrs-chen"] | None = Field(
        default=None, description="Deep-dive synthetic case id when this bed is a hero case (no unit)."
    )
    probability_72h: float = Field(..., ge=0, le=1, description="72h hypoglycemia probability (0-1).")
    risk_score_100: int = Field(
        ...,
        ge=1,
        le=99,
        description=(
            "Suraksha Risk Index on the 0-100 acuity scale (1-99): the exact 8% action "
            "threshold maps to 50. Deterministic rescaling of probability_72h (dimensionless)."
        ),
    )
    risk_tier: Literal["low", "moderate", "severe", "critical"] = Field(
        ..., description="Monitoring tier for this probability (categorical, no unit)."
    )
    peak_window: str = Field(..., description="Peak hazard window, e.g. '8-24h' (hours).")
    admission_glucose_mmol: float = Field(..., ge=0, description="Admission glucose (mmol/L, SI).")
    egfr: float = Field(..., ge=0, description="eGFR (mL/min/1.73m2).")
    top_drivers: list[str] = Field(..., min_length=1, max_length=3, description="Three crisp risk drivers (no unit).")
    monitoring_cadence: MonitoringCadence = Field(..., description="Risk-stratified bedside monitoring cadence.")
    sms_alert_recommended: bool = Field(
        ..., description="True for critical/severe beds where an SMS page is recommended (boolean flag)."
    )
    last_sms_sent_at: str | None = Field(
        default=None, description="ISO UTC timestamp of the last SMS escalation for this bed, if any."
    )


class WardFloorResponse(GlycoBridgeModel):
    """``GET /api/ward-floor`` — the 4-ward, 35-bed synthetic command centre."""

    wards: list[WardSummary] = Field(..., description="Ward header cards (filtered to the requested ward when given).")
    beds: list[WardBed] = Field(..., description="Beds in floor order (filtered to the requested ward when given).")
    counts: dict[str, int] = Field(
        ..., description="Tier census: total, critical, severe, moderate, low (counts)."
    )


# ---------------------------------------------------------------------------
# Physician SMS escalation (Twilio / Textbelt / ntfy.sh / simulated)
# ---------------------------------------------------------------------------


class SmsAlertRequest(StrictRequestModel):
    """JSON body for ``POST /api/alerts/sms`` (synthetic beds only, zero PHI)."""

    to_phone: str | None = Field(
        default=None, description="Caregiver handset in E.164 form; falls back to ALERT_DEFAULT_PHONE (no unit)."
    )
    bed_id: str | None = Field(default=None, description="Ward bed id, e.g. '4A-03'; resolves the rest of the alert (no unit).")
    room: str | None = Field(default=None, description="Room label when bed_id is not supplied (no unit).")
    ward: str | None = Field(default=None, description="Ward id when bed_id is not supplied (no unit).")
    case_id: str | None = Field(default=None, description="Optional synthetic case id for deep-link context (no unit).")
    patient_label: str | None = Field(default=None, description="Synthetic patient label; defaults to the bed's name (no unit).")
    probability_72h: float | None = Field(
        default=None, ge=0, le=1, description="72h hypoglycemia probability; defaults to the bed's live score (0-1)."
    )
    poc_interval: str | None = Field(
        default=None, description="Point-of-care cadence override; defaults to the tier's interval (no unit)."
    )
    custom_note: str | None = Field(default=None, description="Optional clinician note appended to the page (no unit).")
    tier: Literal["low", "moderate", "severe", "critical"] | None = Field(
        default=None, description="Optional tier override; defaults to the cadence tier for the probability (no unit)."
    )


class SmsAlertResponse(GlycoBridgeModel):
    """Result of one physician SMS escalation (also the history row shape)."""

    status: Literal["sent", "simulated", "failed"] = Field(
        ..., description="Delivery status: 'sent', 'simulated' or 'failed' (no unit)."
    )
    provider: Literal["twilio", "textbelt", "ntfy", "simulated"] = Field(
        ..., description="Transport that handled the alert (no unit)."
    )
    message_id: str = Field(..., description="Carrier message id, or 'SM_SIM_<hex>' in simulated mode (no unit).")
    to_phone: str = Field(..., description="Caregiver handset the alert targeted (E.164, no unit).")
    body: str = Field(..., description="Exact alert text that was sent (no unit).")
    sent_at: str = Field(..., description="ISO UTC timestamp of the send attempt (no unit).")
    detail: str | None = Field(default=None, description="Human-readable transport detail or error (no unit).")
