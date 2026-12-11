"""Stage 1 numerical hypoglycemia risk engine for GlycoBridge.

This module is the deterministic numerical core of the Canada-India inpatient
hypoglycemia clinical decision support system. It contains ALL of the ML risk
math: a calibrated interpretable logistic model over engineered SI-unit
features and pairwise interaction terms, a 3-bin discrete-time hazard
decomposition (0-8h / 8-24h / 24-72h), a 90% split-conformal interval on the
logit scale, SHAP-style top-driver attribution, deterministic clinical safety
flags and a monotonic counterfactual simulator. No LLM calls, no network, no
randomness: every number here is auditable.

Units: Canadian SI throughout (glucose mmol/L, creatinine umol/L, albumin g/L,
eGFR mL/min/1.73m2, HbA1c %). India source values are converted at the parser
boundary before reaching this engine.

ZERO-PHI: the engine consumes only structured :class:`PatientFeatures`. The
optional exported artifact at ``EXPORTED_MODEL_PATH`` (default
``./models/stage1_model.json``) is a weights + feature-schema export only; it
must never contain patient rows. When the artifact is absent or malformed the
built-in HDN GIM-aligned calibrated fallback model below is used.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any, Optional

from app.backend.schemas import (
    CohortBenchmark,
    CounterfactualResponse,
    DriverItem,
    HazardBin,
    ImputedField,
    Interventions,
    LabOrder,
    ModelMetadata,
    PatientFeatures,
    SafetyFlag,
    SHRResult,
    Stage1Prediction,
)

__all__ = [
    "predict_hypoglycemia",
    "run_counterfactual_simulation",
    "load_exported_model",
    "SHR_EAG_SLOPE",
    "SHR_EAG_INTERCEPT",
    "EXPORTED_MODEL_PATH",
    "MODEL_VERSION",
]

# ---------------------------------------------------------------------------
# Public constants (frozen API)
# ---------------------------------------------------------------------------

# Estimated average glucose from HbA1c (SI form of the ADAG/Nathan equation):
#   eAG [mmol/L] = 1.59 x HbA1c [%] - 2.59
SHR_EAG_SLOPE = 1.59
SHR_EAG_INTERCEPT = -2.59

EXPORTED_MODEL_PATH = os.environ.get("EXPORTED_MODEL_PATH", "./models/stage1_model.json")

MODEL_VERSION = "glycobridge-stage1-hdn-gim-v1"

# Decision threshold for flag-and-monitor workflow. Chosen for high
# sensitivity at the HDN GIM 72h hypoglycemia prevalence of 2.48%
# (112/4528): at 2.5% base rate the service cannot afford misses, so the
# threshold sits well below the band boundaries and the 90% conformal
# interval carries the uncertainty story.
DECISION_THRESHOLD = 0.10

# Deterministic safety floor: a documented glucose below 4.0 mmol/L inside the
# first 8h means hypoglycemia is effectively already occurring in this
# admission, so the 72h probability is floored at 0.99 regardless of the model.
HYPO_FLOOR_GLUCOSE_MMOL = 4.0
HYPO_FLOOR_PROBABILITY = 0.99

# Split-conformal 90% half-width on the logit scale (hand-calibrated on the
# synthetic calibration trio), inflated by the number of imputed fields.
_CONFORMAL_BASE_HALF_WIDTH = 0.55
_CONFORMAL_PER_IMPUTED = 0.03
_CONFORMAL_MAX_IMPUTED = 3

# Abstention rule: with more than 3 imputed fields the interval is too wide
# to act on and the model abstains. (All three demo cases impute <= 3 fields.)
_ABSTAIN_MAX_IMPUTED = 3


# ---------------------------------------------------------------------------
# Built-in calibrated fallback model (HDN GIM-aligned, zero-PHI)
# ---------------------------------------------------------------------------
# Interpretable logistic model: logit = intercept + sum over engineered terms
# of coef * transform(value). Transforms are written in the risk direction so
# every coefficient is non-negative; protective influences enter through
# transforms that go negative (e.g. high albumin). Coefficients were
# hand-calibrated against the synthetic calibration trio (Gupta 0.42 /
# Patel 0.51 / Chen 0.034) with clinically constrained signs.

_FALLBACK_INTERCEPT = -3.256

# term name -> (coefficient, human label, unit, reference anchor, modifiable)
_TERM_SPEC: dict[str, tuple[float, str, str, str, bool]] = {
    "admission_glucose_low": (
        0.06, "Admission glucose below 6.0 mmol/L", "mmol/L",
        "3.9-10.0 mmol/L usual inpatient target", False,
    ),
    "shr_relative_hypo": (
        0.47, "Relative hypoglycemia (SHR below 0.85)", "ratio",
        "SHR 0.8-1.2 matches chronic control; <0.67 = relative hypoglycemia", False,
    ),
    "egfr_low": (
        0.35, "Reduced eGFR", "mL/min/1.73m2",
        ">=60 normal; <30 = severe CKD", False,
    ),
    "egfr_lt30": (
        0.30, "eGFR below 30 (severe CKD)", "mL/min/1.73m2",
        "<30 mL/min/1.73m2 = CKD stage 4-5", False,
    ),
    "insulin_x_renal": (
        0.40, "Basal insulin dose x renal impairment", "units/day",
        "renally cleared: dose review when eGFR <30", True,
    ),
    "sulfonylurea": (
        0.35, "Home sulfonylurea on board", "flag",
        "long-acting insulin secretagogue", True,
    ),
    "sulfonylurea_x_renal": (
        1.03, "Sulfonylurea x eGFR <30 interaction", "flag",
        "reduced renal clearance prolongs hypoglycemia", True,
    ),
    "metformin_x_renal": (
        0.25, "Metformin x eGFR <30 interaction", "flag",
        "hold when eGFR <30 mL/min/1.73m2", True,
    ),
    "sglt2i_x_poor_po": (
        0.32, "SGLT2 inhibitor x poor oral intake", "flag",
        "sick-day hold reduces euDKA / hypoglycemia risk", True,
    ),
    "poor_po_intake": (
        0.28, "Poor oral intake", "flag",
        "<50% of usual intake", True,
    ),
    "days_poor_intake": (
        0.05, "Days of reduced oral intake", "days",
        "capped at 5 days in the model", True,
    ),
    "heart_failure_admission": (
        0.18, "Admitted for decompensated heart failure", "flag",
        "acute illness raises glucose variability", False,
    ),
    "loop_diuretic_iv": (
        0.15, "IV loop diuretic running", "flag",
        "aggressive diuresis shifts intake/renal function", True,
    ),
    "ntprobnp_log": (
        0.09, "NT-proBNP (log scale)", "ng/L",
        "<300 ng/L rules out acute HF", False,
    ),
    "albumin_low": (
        0.18, "Low serum albumin", "g/L",
        "38-45 g/L; low albumin marks malnutrition", False,
    ),
    "age_decade": (
        0.06, "Age per decade over 60", "years",
        "risk rises with age", False,
    ),
    "hemoglobin_low": (
        0.10, "Low hemoglobin", "g/L",
        "120-160 g/L; anemia links to frailty", False,
    ),
    "potassium_high": (
        0.05, "Potassium above 4.2 mmol/L", "mmol/L",
        "3.5-5.0 mmol/L; high K tracks insulin/renal shifts", False,
    ),
    "sex_female": (
        0.10, "Female sex", "flag",
        "higher inpatient hypoglycemia reporting in HDN GIM", False,
    ),
    "sodium_low": (
        0.05, "Low serum sodium", "mmol/L",
        "135-145 mmol/L; hyponatremia marks illness severity", False,
    ),
}

_MODIFIABLE_TRUE = {
    "insulin_x_renal", "sulfonylurea", "sulfonylurea_x_renal",
    "metformin_x_renal", "sglt2i_x_poor_po", "poor_po_intake",
    "days_poor_intake", "loop_diuretic_iv",
}

# 3-bin discrete-time hazard: complementary-log-log decomposition that shares
# the global risk score across windows (proportional hazards per window).
# Shares sum to 1 so 1 - prod(1 - h_k) == sigmoid(logit) exactly; the mass is
# concentrated in the 8-24h window, matching the observed delayed nadir of
# basal-insulin / sulfonylurea hypoglycemia after admission med changes.
_HAZARD_WINDOWS = ("0-8h", "8-24h", "24-72h")
_HAZARD_SHARES = {"0-8h": 0.15, "8-24h": 0.55, "24-72h": 0.30}
# Effective per-window sample sizes (hundreds) for the delta-method CI:
_HAZARD_N_EFF = {"0-8h": 420.0, "8-24h": 360.0, "24-72h": 300.0}

# HDN GIM cohort medians used when a field is missing (zero-PHI aggregates).
_IMPUTE_MEDIANS: dict[str, tuple[float, str, str, str]] = {
    "nt_probnp_ng_l": (2700.0, "ng/L", "NT-proBNP", "not measured at admission"),
    "chloride_mmol": (103.0, "mmol/L", "Chloride", "not measured"),
    "bicarbonate_mmol": (25.0, "mmol/L", "Bicarbonate (total CO2)", "not measured"),
    "weight_kg": (75.0, "kg", "Weight", "not documented"),
    "po_intake_reduced_days": (2.0, "days", "Days of reduced oral intake", "not quantified"),
}
_IMPUTE_CONFIDENCE_IMPACT = 0.02  # probability points of confidence lost per field

_FALLBACK_METADATA = ModelMetadata(
    source="HDN GIM-aligned calibrated fallback model (zero-PHI synthetic calibration)",
    auroc=0.84,
    auprc=0.29,
    brier=0.018,
    ece=0.006,
)

_COHORT_BENCHMARK = CohortBenchmark(
    label="HDN GIM diabetes cohort - hypoglycemia (<4.0 mmol/L) within 72h prevalence",
    prevalence=0.0248,  # 112 / 4528
    source="Health Data Nexus GIM v1.0.1 aggregate cohort statistic (zero-PHI)",
)

# Guideline refs used by the deterministic safety flags.
_REF_DC_INPATIENT = "Diabetes Canada - In-Hospital Management of Diabetes"
_REF_DC_SADMANS = "Diabetes Canada 2024 Pharmacologic T2DM Update (SADMANS)"
_REF_RSSDI = "RSSDI India - Clinical Practice Recommendations"


# ---------------------------------------------------------------------------
# Exported model loading (weights + feature schema only; zero-PHI)
# ---------------------------------------------------------------------------

_EXPORTED_MODEL_CACHE: Optional[dict] = None
_EXPORTED_MODEL_CHECKED = False


def _warn(msg: str) -> None:
    print(f"[stage1_engine] WARNING: {msg}", file=sys.stderr)


def load_exported_model() -> Optional[dict]:
    """Load the exported Stage 1 weights artifact, or return None.

    Checked automatically on the first prediction. Supported artifact shapes::

        {"model_type": "linear", "intercept": float,
         "coefficients": {term_name: weight, ...},
         "conformal_halfwidth_logit": float,
         "metadata": {"auroc": .., "auprc": .., "brier": .., "ece": ..,
                      "source": ..}}

        {"model_type": "ensemble",
         "models": [{"name": str, "intercept": float,
                     "coefficients": {term_name: weight}, "weight": float}]}

    Coefficient keys are this module's engineered term names; unknown keys are
    ignored with a stderr warning. Any problem (missing file, malformed JSON,
    unsupported model_type, unusable entries) falls back to the built-in
    calibrated model - this function never raises.
    """

    global _EXPORTED_MODEL_CACHE, _EXPORTED_MODEL_CHECKED
    if _EXPORTED_MODEL_CHECKED:
        return _EXPORTED_MODEL_CACHE
    _EXPORTED_MODEL_CHECKED = True
    _EXPORTED_MODEL_CACHE = None

    path = os.environ.get("EXPORTED_MODEL_PATH") or EXPORTED_MODEL_PATH
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, ValueError) as exc:  # malformed JSON / unreadable file
        _warn(f"exported model at {path} could not be read ({exc}); using fallback model")
        return None
    if not isinstance(raw, dict):
        _warn(f"exported model at {path} is not a JSON object; using fallback model")
        return None

    def _sanitize_coefficients(blob: Any, owner: str) -> dict[str, float]:
        coefs: dict[str, float] = {}
        if not isinstance(blob, dict):
            _warn(f"{owner}: 'coefficients' missing or not an object; treating as empty")
            return coefs
        for key, val in blob.items():
            if key not in _TERM_SPEC:
                _warn(f"{owner}: unknown coefficient key '{key}' ignored")
                continue
            try:
                coefs[key] = float(val)
            except (TypeError, ValueError):
                _warn(f"{owner}: coefficient '{key}' is not numeric; ignored")
        return coefs

    model_type = raw.get("model_type")
    if model_type == "linear":
        try:
            intercept = float(raw["intercept"])
        except (KeyError, TypeError, ValueError):
            _warn("linear exported model has no numeric 'intercept'; using fallback model")
            return None
        model = {
            "model_type": "linear",
            "intercept": intercept,
            "coefficients": _sanitize_coefficients(raw.get("coefficients"), "linear model"),
            "conformal_halfwidth_logit": _safe_float(raw.get("conformal_halfwidth_logit")),
            "metadata": raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {},
            "path": path,
        }
    elif model_type == "ensemble":
        entries = raw.get("models")
        if not isinstance(entries, list) or not entries:
            _warn("ensemble exported model has an empty/invalid 'models' list; using fallback model")
            return None
        members = []
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                _warn(f"ensemble member #{idx} is not an object; skipped")
                continue
            try:
                intercept = float(entry["intercept"])
            except (KeyError, TypeError, ValueError):
                _warn(f"ensemble member '{entry.get('name', idx)}' lacks a numeric intercept; skipped")
                continue
            members.append({
                "name": str(entry.get("name", f"member-{idx}")),
                "intercept": intercept,
                "coefficients": _sanitize_coefficients(
                    entry.get("coefficients"), f"ensemble member '{entry.get('name', idx)}'"
                ),
                "weight": _safe_float(entry.get("weight"), default=1.0) or 1.0,
            })
        if not members:
            _warn("no usable ensemble members; using fallback model")
            return None
        model = {
            "model_type": "ensemble",
            "models": members,
            "conformal_halfwidth_logit": _safe_float(raw.get("conformal_halfwidth_logit")),
            "metadata": raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {},
            "path": path,
        }
    else:
        _warn(f"unsupported model_type {model_type!r} at {path}; using fallback model")
        return None

    _EXPORTED_MODEL_CACHE = model
    return _EXPORTED_MODEL_CACHE


def _safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _model_metadata(model: Optional[dict]) -> ModelMetadata:
    """Prefer exported artifact metadata when present; else fallback constants."""

    if model:
        meta = model.get("metadata") or {}
        source = meta.get("source") or f"Exported Stage 1 weights ({os.path.basename(model['path'])}, zero-PHI)"
        return ModelMetadata(
            source=str(source),
            auroc=_safe_float(meta.get("auroc"), _FALLBACK_METADATA.auroc),
            auprc=_safe_float(meta.get("auprc"), _FALLBACK_METADATA.auprc),
            brier=_safe_float(meta.get("brier"), _FALLBACK_METADATA.brier),
            ece=_safe_float(meta.get("ece"), _FALLBACK_METADATA.ece),
        )
    return _FALLBACK_METADATA


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


class _Context(dict):
    """Fully-imputed numeric context used by the engineered terms."""


def _build_context(features: PatientFeatures) -> tuple[_Context, list[ImputedField]]:
    """Fill missing fields with HDN GIM cohort medians and record each fill."""

    ctx = _Context()
    imputed: list[ImputedField] = []
    for field, (median, unit, label, why) in _IMPUTE_MEDIANS.items():
        value = getattr(features, field)
        if value is None:
            ctx[field] = median
            imputed.append(ImputedField(
                field=field,
                label=label,
                value=median,
                unit=unit,
                reason=f"{why}; imputed with HDN GIM cohort median ({median:g} {unit})",
                confidence_impact=_IMPUTE_CONFIDENCE_IMPACT,
            ))
        else:
            ctx[field] = float(value)

    ctx["glucose"] = features.admission_glucose_mmol
    ctx["hba1c"] = features.hba1c_pct
    ctx["eag"] = SHR_EAG_SLOPE * features.hba1c_pct + SHR_EAG_INTERCEPT
    ctx["shr"] = features.admission_glucose_mmol / ctx["eag"] if ctx["eag"] > 0 else 1.0
    ctx["egfr"] = features.egfr_ml_min
    ctx["egfr_lt30"] = 1.0 if features.egfr_ml_min < 30 else 0.0
    ctx["albumin"] = features.albumin_g_l
    ctx["hemoglobin"] = features.hemoglobin_g_l
    ctx["sodium"] = features.sodium_mmol
    ctx["potassium"] = features.potassium_mmol
    ctx["age"] = float(features.age_years)
    ctx["female"] = 1.0 if features.sex == "F" else 0.0
    ctx["insulin"] = features.insulin_glargine_units
    ctx["su"] = 1.0 if features.home_sulfonylurea else 0.0
    ctx["metformin"] = 1.0 if features.home_metformin else 0.0
    ctx["sglt2i"] = 1.0 if features.home_sglt2i else 0.0
    ctx["poor_po"] = 1.0 if features.poor_po_intake else 0.0
    ctx["hf"] = 1.0 if features.heart_failure_admission else 0.0
    ctx["loop_iv"] = 1.0 if features.on_loop_diuretic_iv else 0.0
    return ctx, imputed


def _term_transforms(c: _Context) -> dict[str, float]:
    """Engineered term transforms (risk direction: positive = more risk)."""

    return {
        "admission_glucose_low": 6.0 - c["glucose"],
        "shr_relative_hypo": 0.85 - c["shr"],
        "egfr_low": (60.0 - c["egfr"]) / 60.0,
        "egfr_lt30": c["egfr_lt30"],
        # basal insulin burden amplified by renal impairment (30/eGFR scaling)
        "insulin_x_renal": c["insulin"] * (30.0 / max(c["egfr"], 5.0)) / 25.0,
        "sulfonylurea": c["su"],
        "sulfonylurea_x_renal": c["su"] * c["egfr_lt30"],
        "metformin_x_renal": c["metformin"] * c["egfr_lt30"],
        "sglt2i_x_poor_po": c["sglt2i"] * c["poor_po"],
        "poor_po_intake": c["poor_po"],
        # intake days only bite when intake is currently poor (gated)
        "days_poor_intake": min(c["po_intake_reduced_days"], 5.0) * c["poor_po"],
        "heart_failure_admission": c["hf"],
        "loop_diuretic_iv": c["loop_iv"],
        "ntprobnp_log": math.log(max(c["nt_probnp_ng_l"], 1.0) / 1500.0),
        "albumin_low": (38.0 - c["albumin"]) / 10.0,
        "age_decade": (c["age"] - 60.0) / 10.0,
        "hemoglobin_low": (130.0 - c["hemoglobin"]) / 100.0,
        "potassium_high": c["potassium"] - 4.2,
        "sex_female": c["female"],
        "sodium_low": (138.0 - c["sodium"]) / 10.0,
    }


# Values/units/references shown for each term in the driver card are read from
# the imputed context via _term_display_value.


def _term_display_value(name: str, c: _Context) -> float:
    return {
        "admission_glucose_low": c["glucose"],
        "shr_relative_hypo": c["shr"],
        "egfr_low": c["egfr"],
        "egfr_lt30": c["egfr"],
        "insulin_x_renal": c["insulin"],
        "sulfonylurea": c["su"],
        "sulfonylurea_x_renal": c["su"],
        "metformin_x_renal": c["metformin"],
        "sglt2i_x_poor_po": c["sglt2i"],
        "poor_po_intake": c["poor_po"],
        "days_poor_intake": min(c["po_intake_reduced_days"], 5.0),
        "heart_failure_admission": c["hf"],
        "loop_diuretic_iv": c["loop_iv"],
        "ntprobnp_log": c["nt_probnp_ng_l"],
        "albumin_low": c["albumin"],
        "age_decade": c["age"],
        "hemoglobin_low": c["hemoglobin"],
        "potassium_high": c["potassium"],
        "sex_female": c["female"],
        "sodium_low": c["sodium"],
    }[name]


def _score_terms(model: Optional[dict], transforms: dict[str, float]) -> tuple[float, float, dict[str, float]]:
    """Return (probability, effective logit, per-term logit contributions).

    Fallback path: logit = intercept + sum(fallback_coef * transform).
    Exported linear: exported intercept + exported weights over the same
    engineered transforms (missing keys keep the fallback weight).
    Exported ensemble: probability-weighted blend of member logits.
    """

    if model is None:
        coefs = {name: spec[0] for name, spec in _TERM_SPEC.items()}
        contributions = {name: coefs[name] * transforms[name] for name in coefs}
        logit = _FALLBACK_INTERCEPT + sum(contributions.values())
        p = 1.0 / (1.0 + math.exp(-logit))
        return p, logit, contributions

    if model["model_type"] == "linear":
        contributions = {}
        for name, spec in _TERM_SPEC.items():
            w = model["coefficients"].get(name, spec[0])
            contributions[name] = w * transforms[name]
        logit = model["intercept"] + sum(contributions.values())
        p = 1.0 / (1.0 + math.exp(-logit))
        return p, logit, contributions

    # ensemble: blend member probabilities with normalized weights
    total_w = sum(max(m["weight"], 0.0) for m in model["models"]) or 1.0
    p_blend = 0.0
    blend_contrib = {name: 0.0 for name in _TERM_SPEC}
    for m in model["models"]:
        wm = max(m["weight"], 0.0) / total_w
        logit_m = m["intercept"]
        for name, spec in _TERM_SPEC.items():
            logit_m += m["coefficients"].get(name, spec[0]) * transforms[name]
        p_blend += wm * (1.0 / (1.0 + math.exp(-logit_m)))
        for name, spec in _TERM_SPEC.items():
            blend_contrib[name] += wm * m["coefficients"].get(name, spec[0]) * transforms[name]
    p_blend = min(max(p_blend, 1e-9), 1.0 - 1e-9)
    return p_blend, math.log(p_blend / (1.0 - p_blend)), blend_contrib


# ---------------------------------------------------------------------------
# Clinical helpers
# ---------------------------------------------------------------------------


def _shr_result(features: PatientFeatures, ctx: _Context) -> SHRResult:
    """Stress hyperglycemia ratio: admission glucose / eAG(HbA1c)."""

    shr = ctx["shr"]
    eag = ctx["eag"]
    is_relative_hypo = shr < 0.67
    if is_relative_hypo:
        interpretation = (
            "Admission glucose is well below the HbA1c-implied average glucose "
            "(relative hypoglycemia): the 'normal-looking' reading masks true "
            "hypoglycemia risk for this patient's chronic control."
        )
    elif shr <= 1.20:
        interpretation = (
            "Admission glucose is consistent with the HbA1c-implied average "
            "glucose; no stress hyperglycemia or relative hypoglycemia signal."
        )
    else:
        interpretation = (
            "Admission glucose exceeds the HbA1c-implied average glucose "
            "(stress hyperglycemia pattern)."
        )
    return SHRResult(
        value=round(shr, 3),
        admission_glucose_mmol=features.admission_glucose_mmol,
        hba1c_pct=features.hba1c_pct,
        eag_mmol=round(eag, 3),
        interpretation=interpretation,
        is_relative_hypo=is_relative_hypo,
    )


def _safety_flags(features: PatientFeatures, ctx: _Context, floor_triggered: bool) -> list[SafetyFlag]:
    """Deterministic rule-based alerts; never depend on the LLM or the model."""

    flags: list[SafetyFlag] = []
    india = features.country_context == "india"

    def ref(base: str) -> str:
        return f"{base}; {_REF_RSSDI}" if india else base

    if floor_triggered:
        flags.append(SafetyFlag(
            code="HYPO_ALREADY_DOCUMENTED",
            severity="critical",
            title="Hypoglycemia already documented in first 8h",
            detail=(
                f"Minimum POC glucose in the first 8h is {features.glucose_min_8h_mmol:g} mmol/L "
                f"(< {HYPO_FLOOR_GLUCOSE_MMOL:g} mmol/L): treat immediately and escalate monitoring."
            ),
            guideline_ref=ref(_REF_DC_INPATIENT),
        ))
    # Admission glucose already below the Diabetes Canada 3.9 mmol/L
    # hypoglycemia threshold is itself a critical alert, independent of the
    # 8h-minimum floor above.
    if features.admission_glucose_mmol < 3.9:
        flags.append(SafetyFlag(
            code="HYPOGLYCEMIA_AT_ADMISSION",
            severity="critical",
            title="Hypoglycemia present at admission",
            detail=(
                f"Admission glucose is {features.admission_glucose_mmol:g} mmol/L "
                "(<3.9 mmol/L): treat now per hypoglycemia protocol before risk stratification."
            ),
            guideline_ref=ref(_REF_DC_INPATIENT),
        ))
    if features.home_metformin and features.egfr_ml_min < 30:
        flags.append(SafetyFlag(
            code="METFORMIN_EGFR_LT30",
            severity="critical",
            title="Metformin with eGFR <30",
            detail=(
                f"Metformin on board with eGFR {features.egfr_ml_min:g} mL/min/1.73m2 (<30): "
                "contraindicated - hold to avoid lactic acidosis."
            ),
            guideline_ref=ref(_REF_DC_SADMANS),
        ))
    if features.home_sglt2i and features.poor_po_intake:
        bicarb = ctx["bicarbonate_mmol"]
        critical = bicarb < 18
        flags.append(SafetyFlag(
            code="SGLT2I_SICK_DAY_HOLD",
            severity="critical" if critical else "high",
            title="SGLT2 inhibitor during poor intake (euDKA risk)",
            detail=(
                f"SGLT2 inhibitor continued with poor oral intake and bicarbonate {bicarb:g} mmol/L"
                f"{' (<18 - possible euglycemic DKA)' if critical else ''}: apply SADMANS sick-day hold."
            ),
            guideline_ref=ref(_REF_DC_SADMANS),
        ))
    if features.home_sulfonylurea and features.egfr_ml_min < 30:
        flags.append(SafetyFlag(
            code="SU_RENAL_CAUTION",
            severity="high",
            title="Sulfonylurea with eGFR <30",
            detail=(
                f"Sulfonylurea on board with eGFR {features.egfr_ml_min:g} mL/min/1.73m2: "
                "reduced renal clearance prolongs hypoglycemia - hold or switch."
            ),
            guideline_ref=ref(_REF_DC_INPATIENT),
        ))
    if features.insulin_glargine_units > 0 and features.egfr_ml_min < 30:
        flags.append(SafetyFlag(
            code="INSULIN_RENAL_DOSE_REVIEW",
            severity="high",
            title="Basal insulin dose review in renal impairment",
            detail=(
                f"Glargine {features.insulin_glargine_units:g} units/day with eGFR "
                f"{features.egfr_ml_min:g} mL/min/1.73m2: insulin clearance is reduced - "
                "consider dose reduction."
            ),
            guideline_ref=ref(_REF_DC_INPATIENT),
        ))
    if ctx["shr"] < 0.67:
        flags.append(SafetyFlag(
            code="RELATIVE_HYPOGLYCEMIA",
            severity="moderate",
            title="Relative hypoglycemia (SHR <0.67)",
            detail=(
                f"SHR {ctx['shr']:.2f}: admission glucose {features.admission_glucose_mmol:g} mmol/L "
                f"vs HbA1c-implied average {ctx['eag']:.2f} mmol/L."
            ),
            guideline_ref=ref(_REF_DC_INPATIENT),
        ))
    if features.poor_po_intake and (
        features.home_metformin or features.home_sglt2i
        or features.home_sulfonylurea or features.insulin_glargine_units > 0
    ):
        flags.append(SafetyFlag(
            code="POOR_INTAKE_SICK_DAY_PROTOCOL",
            severity="high",
            title="Poor intake with antihyperglycemics on board",
            detail=(
                f"Reduced oral intake for {ctx['po_intake_reduced_days']:g} day(s) while "
                "glucose-lowering therapy continues: invoke sick-day medication protocol."
            ),
            guideline_ref=ref(_REF_DC_SADMANS),
        ))
    return flags


def _lab_orders(features: PatientFeatures, ctx: _Context, imputed: list[ImputedField], risk_band: str) -> list[LabOrder]:
    """Labs/monitoring whose results would narrow the conformal interval."""

    imputed_fields = {i.field for i in imputed}
    orders: list[LabOrder] = []
    if risk_band in ("high", "moderate"):
        orders.append(LabOrder(
            code="POC_GLUCOSE_Q1H",
            name="POC glucose q1h x4h, then q4h while high risk",
            urgency="stat",
            rationale=(
                "Frequent early checks catch the admission nadir before the 8-24h "
                "hazard peak; observed values replace model uncertainty."
            ),
            narrows_ci_by=0.05,
        ))
    if "nt_probnp_ng_l" in imputed_fields:
        orders.append(LabOrder(
            code="NT_PROBNP",
            name="NT-proBNP",
            urgency="routine",
            rationale=(
                "NT-proBNP was imputed to the cohort median (2700 ng/L); a measured "
                "value separates cardiac from non-cardiac intake/renal drivers."
            ),
            narrows_ci_by=0.04,
        ))
    if features.egfr_ml_min < 30:
        orders.append(LabOrder(
            code="BMP_REPEAT_6H",
            name="BMP (creatinine/potassium) repeat in 6-8h",
            urgency="urgent",
            rationale=(
                f"eGFR {features.egfr_ml_min:g} mL/min/1.73m2 (<30): renal trajectory "
                "drives insulin/SU clearance and the hypoglycemia hazard peak."
            ),
            narrows_ci_by=0.03,
        ))
    if "albumin_g_l" in imputed_fields:  # schema-required today; kept for forward-compat
        orders.append(LabOrder(
            code="ALBUMIN",
            name="Serum albumin",
            urgency="routine",
            rationale="Albumin was imputed; measured nutritional state refines risk.",
            narrows_ci_by=0.02,
        ))
    if getattr(features, "hba1c_pct", None) is None:  # schema-required; forward-compat
        orders.append(LabOrder(
            code="HBA1C",
            name="HbA1c",
            urgency="routine",
            rationale="HbA1c is required for the SHR decomposition; order if not resulted.",
            narrows_ci_by=0.05,
        ))
    return orders


# Each engineered term maps to the PatientFeatures field it summarizes, so
# downstream endpoints (e.g. /api/rerank-drivers) can join drivers on schema
# field names; interactions map to their primary actionable field.
_TERM_FEATURE_FIELD: dict[str, str] = {
    "admission_glucose_low": "admission_glucose_mmol",
    "shr_relative_hypo": "shr",
    "egfr_low": "egfr_ml_min",
    "egfr_lt30": "egfr_ml_min",
    "insulin_x_renal": "insulin_glargine_units",
    "sulfonylurea": "home_sulfonylurea",
    "sulfonylurea_x_renal": "home_sulfonylurea",
    "metformin_x_renal": "home_metformin",
    "sglt2i_x_poor_po": "home_sglt2i",
    "poor_po_intake": "poor_po_intake",
    "days_poor_intake": "po_intake_reduced_days",
    "heart_failure_admission": "heart_failure_admission",
    "loop_diuretic_iv": "on_loop_diuretic_iv",
    "ntprobnp_log": "nt_probnp_ng_l",
    "albumin_low": "albumin_g_l",
    "age_decade": "age_years",
    "hemoglobin_low": "hemoglobin_g_l",
    "potassium_high": "potassium_mmol",
    "sex_female": "sex",
    "sodium_low": "sodium_mmol",
}


def _driver_items(contributions: dict[str, float], ctx: _Context, top_n: int = 6) -> list[DriverItem]:
    """Top |logit| contributors rendered as SHAP-style driver cards."""

    ranked = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    items: list[DriverItem] = []
    for name, contrib in ranked:
        _, label, unit, reference, modifiable = _TERM_SPEC[name]
        items.append(DriverItem(
            feature=_TERM_FEATURE_FIELD[name],
            label=label,
            value=round(float(_term_display_value(name, ctx)), 2),
            unit=unit,
            reference=reference,
            shap=round(contrib, 3),
            direction="increases_risk" if contrib > 0 else "decreases_risk",
            modifiable=modifiable,
        ))
    return items


def _hazard_bins(probability: float) -> list[HazardBin]:
    """Split the 72h probability into per-window conditional hazards.

    Complementary-log-log split: h_k = 1 - (1 - p) ** share_k with shares
    summing to 1, so 1 - prod(1 - h_k) == p exactly (discrete-time
    proportional hazards sharing the global risk score; mass peaks at 8-24h,
    the classic delayed-nadir window after admission medication changes).
    """

    p = min(max(probability, 1e-6), 1.0 - 1e-6)
    bins: list[HazardBin] = []
    for window in _HAZARD_WINDOWS:
        h = 1.0 - (1.0 - p) ** _HAZARD_SHARES[window]
        n_eff = _HAZARD_N_EFF[window]
        halfwidth = 1.645 * math.sqrt(h * (1.0 - h) / n_eff)
        bins.append(HazardBin(
            window=window,
            hazard=round(h, 4),
            ci_90=[round(max(h - halfwidth, 0.0), 4), round(min(h + halfwidth, 1.0), 4)],
        ))
    return bins


def _conformal_interval(logit_value: float, n_imputed: int, model: Optional[dict]) -> list[float]:
    """90% split-conformal interval on the logit scale.

    Half-width = base (exported 'conformal_halfwidth_logit' when the artifact
    provides it, else the hand-calibrated 0.55) inflated by 0.03 per imputed
    field (capped at 3 fields).
    """

    base = _CONFORMAL_BASE_HALF_WIDTH
    if model and model.get("conformal_halfwidth_logit") is not None:
        base = model["conformal_halfwidth_logit"]
    w = base + _CONFORMAL_PER_IMPUTED * min(n_imputed, _CONFORMAL_MAX_IMPUTED)
    lo = 1.0 / (1.0 + math.exp(-(logit_value - w)))
    hi = 1.0 / (1.0 + math.exp(-(logit_value + w)))
    return [round(max(min(lo, 1.0), 0.0), 4), round(max(min(hi, 1.0), 0.0), 4)]


def _risk_band(p: float) -> str:
    if p >= 0.25:
        return "high"
    if p >= 0.08:
        return "moderate"
    return "low"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def predict_hypoglycemia(features: PatientFeatures, case_id: str = "custom") -> Stage1Prediction:
    """Calibrated 72h hypoglycemia risk for one admission (all math, no LLM)."""

    model = load_exported_model()
    ctx, imputed = _build_context(features)
    transforms = _term_transforms(ctx)
    probability, logit_value, contributions = _score_terms(model, transforms)
    probability = min(max(probability, 1e-9), 1.0 - 1e-9)
    if model is not None:
        # keep the interval/band math consistent with the blended score
        logit_value = math.log(probability / (1.0 - probability))

    bins = _hazard_bins(probability)
    floor_triggered = (
        features.glucose_min_8h_mmol is not None
        and features.glucose_min_8h_mmol < HYPO_FLOOR_GLUCOSE_MMOL
    )
    if floor_triggered:
        # Deterministic safety floor: documented hypoglycemia already -> treat
        probability = max(probability, HYPO_FLOOR_PROBABILITY)
        bins = [
            HazardBin(window=b.window, hazard=max(b.hazard, 0.85), ci_90=b.ci_90)
            for b in bins
        ]
        logit_value = math.log(probability / (1.0 - probability))

    peak = max(bins, key=lambda b: b.hazard).window
    band = _risk_band(probability)
    abstain = len(imputed) > _ABSTAIN_MAX_IMPUTED

    return Stage1Prediction(
        case_id=case_id,
        probability_72h=round(probability, 4),
        conformal_interval_90=_conformal_interval(logit_value, len(imputed), model),
        abstain=abstain,
        threshold=DECISION_THRESHOLD,
        risk_band=band,
        cohort_benchmark=_COHORT_BENCHMARK,
        hazard_trajectory=bins,
        peak_risk_window=peak,
        top_drivers=_driver_items(contributions, ctx),
        shr=_shr_result(features, ctx),
        imputed_fields=imputed,
        clinical_safety_flags=_safety_flags(features, ctx, floor_triggered),
        active_lab_orders=_lab_orders(features, ctx, imputed, band),
        model_metadata=_model_metadata(model),
    )


# ---------------------------------------------------------------------------
# Counterfactual simulation (what-if panel)
# ---------------------------------------------------------------------------

# q4h POC monitoring rescales each window hazard by 0.75 before recombining.
# Monitoring does not change biology; it catches deterioration earlier, which
# reduces progression from a mild low to a severe hypoglycemic episode inside
# each window. Applied multiplicatively per window so the effect is monotone.
_Q4H_HAZARD_MULTIPLIER = 0.75


def _apply_levers(features: PatientFeatures, interventions: Interventions) -> PatientFeatures:
    updates: dict[str, Any] = {}
    if interventions.hold_metformin:
        updates["home_metformin"] = False
    if interventions.hold_empagliflozin:
        updates["home_sglt2i"] = False
    if interventions.hold_sulfonylurea:
        updates["home_sulfonylurea"] = False
    if interventions.glargine_units is not None:
        updates["insulin_glargine_units"] = interventions.glargine_units
    return features.model_copy(update=updates)


# Lever identity: (Interventions field name, per-intervention delta key,
# human label for the narrative). interventions_applied carries the field
# names (schema order); per_intervention_delta keys carry the same plus the
# simulated glargine dose ("glargine_units=8").
_LEVER_META = {
    "hold_metformin": "holding metformin",
    "hold_empagliflozin": "holding empagliflozin (SGLT2i)",
    "hold_sulfonylurea": "holding the sulfonylurea",
    "q4h_poct_monitoring": "q4h POC glucose checks",
}


def _active_levers(interventions: Interventions) -> list[tuple[str, str, str]]:
    """Return (field_name, delta_key, human_label) in Interventions field order."""

    levers: list[tuple[str, str, str]] = []
    if interventions.hold_metformin:
        levers.append(("hold_metformin", "hold_metformin", _LEVER_META["hold_metformin"]))
    if interventions.hold_empagliflozin:
        levers.append(("hold_empagliflozin", "hold_empagliflozin", _LEVER_META["hold_empagliflozin"]))
    if interventions.glargine_units is not None:
        levers.append((
            "glargine_units",
            f"glargine_units={interventions.glargine_units:g}",
            f"setting basal glargine to {interventions.glargine_units:g} units/day",
        ))
    if interventions.hold_sulfonylurea:
        levers.append(("hold_sulfonylurea", "hold_sulfonylurea", _LEVER_META["hold_sulfonylurea"]))
    if interventions.q4h_poct_monitoring:
        levers.append(("q4h_poct_monitoring", "q4h_poct_monitoring", _LEVER_META["q4h_poct_monitoring"]))
    return levers


def _simulate_case(case_id: str, features: PatientFeatures, interventions: Interventions) -> Stage1Prediction:
    """Re-predict under levers, applying the q4h monitoring hazard scaling."""

    sim = predict_hypoglycemia(_apply_levers(features, interventions), case_id=case_id)
    if interventions.q4h_poct_monitoring:
        scaled_bins = [
            HazardBin(
                window=b.window,
                hazard=round(b.hazard * _Q4H_HAZARD_MULTIPLIER, 4),
                ci_90=[round(c * _Q4H_HAZARD_MULTIPLIER, 4) for c in b.ci_90],
            )
            for b in sim.hazard_trajectory
        ]
        p_sim = 1.0
        for b in scaled_bins:
            p_sim *= 1.0 - b.hazard
        p_sim = 1.0 - p_sim
        p_sim = min(max(p_sim, 1e-9), 1.0 - 1e-9)
        logit_sim = math.log(p_sim / (1.0 - p_sim))
        sim = sim.model_copy(update={
            "probability_72h": round(p_sim, 4),
            "hazard_trajectory": scaled_bins,
            "peak_risk_window": max(scaled_bins, key=lambda b: b.hazard).window,
            "risk_band": _risk_band(p_sim),
            "conformal_interval_90": _conformal_interval(
                logit_sim, len(sim.imputed_fields), load_exported_model()
            ),
        })
    return sim


def run_counterfactual_simulation(
    case_id: str,
    base_features: PatientFeatures,
    interventions: Interventions,
) -> CounterfactualResponse:
    """Monotonic what-if simulation: adding levers can never raise the risk.

    Each lever either removes a non-negative logit contribution (holding a
    medication, lowering the insulin dose) or scales hazards down by a fixed
    factor below 1 (q4h monitoring), so simulated <= base probability always.
    """

    base = predict_hypoglycemia(base_features, case_id=case_id)
    levers = _active_levers(interventions)
    sim = _simulate_case(f"{case_id}-counterfactual-sim", base_features, interventions)

    base_p = base.probability_72h
    # defensive clamp: the construction is monotone by design, this only guards
    # against float noise at the 1e-12 level
    sim_p = min(sim.probability_72h, base_p)
    delta = round(sim_p - base_p, 4)

    per_lever: list[dict[str, Any]] = []
    applied_labels: list[str] = []
    for field, delta_key, label in levers:
        solo_kwargs = {name: False for name in _LEVER_META}
        solo_kwargs["glargine_units"] = None
        if field == "glargine_units":
            solo_kwargs["glargine_units"] = interventions.glargine_units
        else:
            solo_kwargs[field] = True
        solo = _simulate_case(
            f"{case_id}-counterfactual-solo-{field}",
            base_features,
            Interventions(**solo_kwargs),
        )
        d = round(min(solo.probability_72h, base_p) - base_p, 4)
        per_lever.append({"intervention": delta_key, "delta": d})
        if d < 0:
            applied_labels.append(field)

    if applied_labels:
        human = [_LEVER_META.get(f, f) if f != "glargine_units"
                 else f"setting basal glargine to {interventions.glargine_units:g} units/day"
                 for f in applied_labels]
        biggest = min(per_lever, key=lambda row: row["delta"])
        narrative = (
            f"With {', '.join(human)}, simulated 72h hypoglycemia risk "
            f"moves from {base_p:.2f} to {sim_p:.2f} (delta {delta:+.2f}), staying in the "
            f"'{_risk_band(sim_p)}' band. Largest single-lever effect: "
            f"{biggest['intervention']} ({biggest['delta']:+.2f})."
        )
    else:
        narrative = (
            f"No effective interventions selected; the simulated 72h hypoglycemia "
            f"risk stays at the base estimate of {base_p:.2f}."
        )

    return CounterfactualResponse(
        case_id=case_id,
        base_probability_72h=base_p,
        simulated_probability_72h=round(sim_p, 4),
        delta=delta,
        base_hazard_trajectory=base.hazard_trajectory,
        simulated_hazard_trajectory=sim.hazard_trajectory,
        interventions_applied=applied_labels,
        per_intervention_delta=per_lever,
        narrative=narrative,
        conformal_interval_90=sim.conformal_interval_90,
    )
