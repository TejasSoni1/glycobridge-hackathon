"""Suraksha FastAPI backend: Stage 1 CDS + Cohere Stage 2 agents.

Endpoints (CORS allow_origins=['*']):
- GET  /api/health                 liveness, assets, case list + Cohere health_check probe
- GET  /api/cases                  demo case switcher payload
- POST /api/risk                   raw GlucoGuard scorer (glucoguard-ensemble-v1)
- POST /api/analyze-note           Stage 1 card + RAG-grounded physician synthesis
- POST /api/counterfactual         intervention re-scoring with cited rationale
- GET  /api/ward-floor             35-bed synthetic ward command centre (4 wards)
- POST /api/alerts/sms             physician SMS escalation (Twilio/Textbelt/ntfy)
- GET  /api/alerts/sms/history     recent physician pages (ring buffer, last 50)
- POST /api/reasoning-audit        thinking trace, tool calls, rerank telemetry
- POST /api/parse-document         upload image -> parse-v5.0 markdown + SI fields
- POST /api/parse-sample-slip      parse the bundled Indian lab slip
- POST /api/intake-admission-pdf   Act 0: 3-page PDF intake -> parse-v5.0 -> Stage 1
- POST /api/stage1-reload          hot-swap Stage 1 weights (Noel drop-in) without a restart
- POST /api/transcribe-audio       upload audio -> cohere-transcribe text
- POST /api/transcribe-sample      transcribe the bundled bedside rounding clip
- POST /api/translate-discharge    discharge card -> north-small-translate
- POST /api/ask-clinical           guideline Q&A with citations
- POST /api/rerank-drivers         rerank-v5.0-pro lens re-ranking of Stage 1 drivers
- POST /api/voice-command          transcribe + command-a-plus structured UI intent router
- GET  /api/assets/{filename}     static demo assets

Every response carries BOTH the frozen app.backend.schemas objects (exact
field names) and the flattened presentation fields the frontend
(app/frontend/src/types.ts) codes against.

Zero-PHI: only synthetic cases flow through the LLM layers.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import wave
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field, ValidationError

from app.backend import schemas, stage1_engine, sms_service, ward_fleet
from app.backend.cohere_service import (
    COHERE_FAST_CHAT_MODEL,
    COHERE_TRANSCRIBE_MODEL,
    COHERE_TRANSLATE_MODEL,
    COHERE_CHAT_MODEL,
    COHERE_RERANK_MODEL,
    get_cohere_service,
)
from app.backend import glucoguard_scorer, guidelines_rag
from app.backend.schemas import (
    AnalyzeNoteRequest,
    Interventions,
    PatientFeatures,
    StrictRequestModel,
)
from app.backend.synthetic_cases import SYNTHETIC_CASES, get_case, list_cases

__all__ = ["app"]

logger = logging.getLogger("suraksha.api")

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LAB_SLIP_PATH = ASSETS_DIR / "sample_indian_lab_slip.png"
ROUNDING_WAV_PATH = ASSETS_DIR / "sample_bedside_rounding.wav"

# Diabetes Challenge.pdf pp. 5-7, pre-rendered at 150 dpi (zero-PHI challenge
# document, not a patient chart). Act 0 (live intake) parses these pages.
INTAKE_PAGE_ASSETS: dict[int, str] = {
    5: "mrs_gupta_note_p5.png",
    6: "mrs_gupta_note_p6.png",
    7: "mrs_gupta_note_p7.png",
}
INTAKE_PAGE_NUMBERS = tuple(sorted(INTAKE_PAGE_ASSETS))

ASSET_WHITELIST = {
    "sample_indian_lab_slip.png",
    "sample_bedside_rounding.wav",
    *INTAKE_PAGE_ASSETS.values(),
}


def _assets_present() -> bool:
    return LAB_SLIP_PATH.is_file() and ROUNDING_WAV_PATH.is_file()


def _ensure_demo_assets() -> bool:
    """Generate the two demo assets when missing. Never raises."""
    if _assets_present():
        return True
    try:
        from app.backend import generate_demo_assets

        generate_demo_assets.main()
        logger.info(
            "startup asset check: generated demo assets (slip=%s, rounding=%s)",
            LAB_SLIP_PATH.is_file(), ROUNDING_WAV_PATH.is_file(),
        )
    except Exception as exc:  # never crash startup on generation failure
        logger.warning("startup asset check: generation failed (%s); endpoints will 404", exc)
    return _assets_present()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_demo_assets()
    yield


app = FastAPI(
    title="Suraksha API — Inpatient Hypoglycemia CDS (Canada-India)",
    description="Inpatient hypoglycemia CDS: Stage 1 ML + Cohere Stage 2 agents (zero-PHI).",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Stage 1 adapter (the engine module may expose either public API surface)
# ---------------------------------------------------------------------------


def _stage1_predict(features: PatientFeatures, case_id: str) -> schemas.Stage1Prediction:
    if hasattr(stage1_engine, "predict_hypoglycemia"):
        return stage1_engine.predict_hypoglycemia(features, case_id=case_id)
    if hasattr(stage1_engine, "predict"):
        return stage1_engine.predict(features, case_id=case_id)
    raise RuntimeError("stage1_engine exposes neither predict nor predict_hypoglycemia")


def _stage1_counterfactual(
    case_id: str,
    features: PatientFeatures,
    interventions: Interventions,
) -> schemas.CounterfactualResponse:
    if hasattr(stage1_engine, "run_counterfactual_simulation"):
        return stage1_engine.run_counterfactual_simulation(case_id, features, interventions)
    if hasattr(stage1_engine, "counterfactual"):
        return stage1_engine.counterfactual(features, interventions, case_id=case_id)
    raise RuntimeError("stage1_engine exposes no counterfactual API")


def _stage1_model_label() -> str:
    for attr in ("MODEL_VERSION", "MODEL_ARTIFACT", "EXPORTED_MODEL_PATH"):
        if hasattr(stage1_engine, attr):
            return str(getattr(stage1_engine, attr))
    return "suraksha-stage1 (HDN GIM aligned)"


# ---------------------------------------------------------------------------
# Feature coercion (frontend sends the flattened Analysis object as `features`)
# ---------------------------------------------------------------------------


# Frontend case pills use short ids; the synthetic corpus uses canonical ones.
_CASE_ALIASES = {"gupta": "mrs-gupta", "patel": "mr-patel", "chen": "mrs-chen"}


def _resolve_case_id(case_id: str | None) -> str | None:
    """Map short frontend case ids to canonical synthetic case ids."""

    if not case_id:
        return case_id
    return _CASE_ALIASES.get(case_id, case_id)


def _case_features(case_id: str | None) -> PatientFeatures | None:
    """Base features for a (possibly aliased) case id, or None when unknown."""

    if not case_id:
        return None
    try:
        return get_case(_resolve_case_id(case_id)).features
    except KeyError:
        return None


def _feature_patch(value: Any) -> dict[str, Any]:
    """Keep only PatientFeatures-named, non-None keys of a payload dict."""

    if not isinstance(value, dict):
        return {}
    return {k: v for k, v in value.items() if k in PatientFeatures.model_fields and v is not None}


def _coerce_features(value: Any) -> PatientFeatures | None:
    """Accept a PatientFeatures, a nested Analysis dict, a full/partial
    feature dict, or None.

    Returns ``None`` when the payload cannot form a complete PatientFeatures
    (e.g. the frontend's flattened demo Analysis object); callers then fall
    back to the synthetic case base features instead of failing with 422.
    """

    if value is None or isinstance(value, PatientFeatures):
        return value
    if not isinstance(value, dict):
        return None
    inner = value.get("features")
    if isinstance(inner, dict):
        nested = _coerce_features(inner)
        if nested is not None:
            return nested
    patch = _feature_patch(value)
    if patch:
        try:
            return PatientFeatures(**patch)
        except Exception:
            return None
    return None


def _request_features(value: Any, case_id: str | None) -> PatientFeatures | None:
    """Features for a request body: an explicit PatientFeatures wins, a
    partial dict patches the (alias-resolved) case base, otherwise the case
    base features are returned. ``None`` when nothing can be resolved."""

    explicit = _coerce_features(value)
    if explicit is not None:
        return explicit
    base = _case_features(case_id)
    if base is None:
        return None
    patch = _feature_patch(value)
    if patch:
        data = base.model_dump()
        data.update(patch)
        try:
            return PatientFeatures(**data)
        except Exception as err:
            raise HTTPException(status_code=422, detail=f"invalid features: {err}") from err
    return base


def _patch_features(base: PatientFeatures | None, value: Any) -> PatientFeatures:
    """Apply a features patch over the base case features.

    A dict patches only the keys it names (None values are ignored); a full
    PatientFeatures object replaces the base entirely (schema semantics:
    "overrides values parsed from note_text").
    """

    if value is None:
        if base is None:
            raise HTTPException(status_code=422, detail="no features available for this request")
        return base
    if isinstance(value, PatientFeatures):
        return value
    if isinstance(value, dict):
        if isinstance(value.get("features"), dict):
            value = value["features"]
        if base is not None:
            data = base.model_dump()
            data.update({k: v for k, v in value.items() if v is not None and k in data})
        else:
            data = {k: v for k, v in value.items() if v is not None}
        try:
            return PatientFeatures(**data)
        except Exception as err:
            raise HTTPException(status_code=422, detail=f"invalid features: {err}") from err
    raise HTTPException(status_code=422, detail="features must be an object")


# ---------------------------------------------------------------------------
# Note -> features extraction (chat model, JSON-only prompt, disk-cached)
# ---------------------------------------------------------------------------

_FEATURE_KEYS = [
    "age_years", "sex", "country_context", "admission_diagnosis", "weight_kg",
    "admission_glucose_mmol", "glucose_min_8h_mmol", "hba1c_pct", "creatinine_umol",
    "egfr_ml_min", "albumin_g_l", "hemoglobin_g_l", "sodium_mmol", "potassium_mmol",
    "chloride_mmol", "bicarbonate_mmol", "nt_probnp_ng_l", "poor_po_intake",
    "po_intake_reduced_days", "home_metformin", "home_sulfonylurea", "home_sglt2i",
    "home_dpp4i", "insulin_glargine_units", "on_loop_diuretic_iv",
    "heart_failure_admission",
]


def _extract_features_from_note(note_text: str) -> dict[str, Any]:
    """LLM extraction of PatientFeatures JSON from raw admission-note text.

    All labs are requested in Canadian SI units (mg/dL converted by the model).
    Returns {} when the Cohere layer is unavailable or returns unusable JSON.
    """

    service = get_cohere_service()
    prompt = (
        "Extract a structured admission-feature object from the clinical note below. "
        "Return ONLY a JSON object (no markdown fence, no prose) with exactly these keys: "
        + ", ".join(_FEATURE_KEYS)
        + ". Rules: every lab must be converted to Canadian SI units (glucose mmol/L = mg/dL/18.0; "
        "creatinine umol/L = mg/dL*88.4; albumin g/L = g/dL*10); booleans are true/false; "
        "use null for unmeasured optional fields (weight_kg, glucose_min_8h_mmol, chloride_mmol, "
        "bicarbonate_mmol, nt_probnp_ng_l, po_intake_reduced_days); "
        "sex is 'F' or 'M'; country_context is 'canada' or 'india'; "
        "patient_id is not needed. NOTE:\n" + note_text
    )
    res = service.fast_chat(
        messages=[{"role": "user", "content": prompt}],
        system="You extract clinical features into exact JSON. Output JSON only.",
    )
    if not res.text:
        return {}
    text = res.text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# RAG + grounded synthesis
# ---------------------------------------------------------------------------


def _rag_query(features: PatientFeatures) -> str:
    meds = []
    if features.home_metformin:
        meds.append("metformin")
    if features.home_sglt2i:
        meds.append("SGLT2 inhibitor (empagliflozin)")
    if features.home_sulfonylurea:
        meds.append("sulfonylurea (glimepiride)")
    if features.insulin_glargine_units > 0:
        meds.append(f"basal insulin glargine {features.insulin_glargine_units:.0f} units")
    intake = "poor oral intake" if features.poor_po_intake else "normal oral intake"
    return (
        f"Inpatient hypoglycemia prevention: {features.admission_diagnosis}; "
        f"{features.age_years}-year-old on {' + '.join(meds) if meds else 'no glucose-lowering drugs'}; "
        f"eGFR {features.egfr_ml_min:.0f} mL/min/1.73m2; admission glucose "
        f"{features.admission_glucose_mmol:.1f} mmol/L; {intake}; "
        f"{'recent heart failure admission; ' if features.heart_failure_admission else ''}"
        f"care setting: {features.country_context}."
    )


_PHYSICIAN_SYSTEM = (
    "You are Suraksha, an inpatient hypoglycemia clinical decision support assistant. "
    "Answer ONLY from the provided documents. Use Canadian SI units (mmol/L). "
    "Cite the provided guideline documents inline (native citations) wherever a claim relies "
    "on a passage, add mg/dL in parentheses when helpful, and never invent thresholds that "
    "are not in the documents. Write clinical shorthand: no preamble, no restating the question, "
    "no 'Based on the provided documents'."
)


def _documents_for(passages: list[schemas.GuidelinePassage]) -> list[dict[str, Any]]:
    return [
        {
            "id": p.id,
            "data": {
                "source": p.source,
                "chapter": p.chapter,
                "country": p.country,
                "title": p.title,
                "text": p.text,
            },
        }
        for p in passages
    ]


def _fallback_narrative(
    features: PatientFeatures, stage1: schemas.Stage1Prediction,
    passages: list[schemas.GuidelinePassage],
) -> str:
    """Deterministic, guideline-anchored text used when the Cohere layer is down."""

    top = stage1.top_drivers[:3] if stage1.top_drivers else []
    drivers = ", ".join(f"{d.label} ({d.direction.replace('_', ' ')})" for d in top) or "no dominant driver"
    flags = "; ".join(f.title for f in stage1.clinical_safety_flags[:3]) or "no deterministic flags"
    anchor = passages[0] if passages else None
    lines = [
        f"72h hypoglycemia probability {stage1.probability_72h * 100:.0f}% "
        f"(90% interval {stage1.conformal_interval_90[0] * 100:.0f}-{stage1.conformal_interval_90[1] * 100:.0f}%), "
        f"peak risk {stage1.peak_risk_window}, versus a cohort base rate of "
        f"{stage1.cohort_benchmark.prevalence * 100:.0f}%.",
        f"Dominant risk drivers: {drivers}. Deterministic guardrails: {flags}.",
    ]
    if anchor:
        lines.append(
            f"Guideline anchor [{anchor.source}, {anchor.chapter}]: {anchor.text}"
        )
    return " ".join(lines)


def _synthesize_physician(
    features: PatientFeatures,
    stage1: schemas.Stage1Prediction,
    force_refresh: bool = False,
) -> tuple[str, list[schemas.CitationSpan], list[schemas.GuidelinePassage],
            list[schemas.RerankTelemetryItem], list[schemas.CohereTelemetry]]:
    """RAG + grounded synthesis with graceful deterministic degradation."""

    query = _rag_query(features)
    country = features.country_context
    passages, rerank_tel, cohere_tel = guidelines_rag.retrieve(
        query, top_k=4, force_refresh=force_refresh
    )
    # keep jurisdiction-relevant passages first (demo shows both when present)
    same = [p for p in passages if p.country == country]
    if same:
        passages = same + [p for p in passages if p.country != country][:1]
    narrative = ""
    citations: list[schemas.CitationSpan] = []
    if passages:
        service = get_cohere_service()
        drivers_txt = "; ".join(
            f"{d.label} = {d.value:g} {d.unit} ({d.direction.replace('_', ' ')})"
            for d in stage1.top_drivers[:5]
        ) or "none dominant"
        flags_txt = "; ".join(f"{f_.severity}: {f_.title}" for f_ in stage1.clinical_safety_flags) or "none raised"
        lo, hi = stage1.conformal_interval_90
        res = service.chat_with_citations(
            messages=[{
                "role": "user",
                "content": (
                    f"Patient: {features.age_years}{features.sex}, admitted with "
                    f"{features.admission_diagnosis}. Admission glucose "
                    f"{features.admission_glucose_mmol:.1f} mmol/L, eGFR "
                    f"{features.egfr_ml_min:.0f} mL/min/1.73m2, HbA1c {features.hba1c_pct:.1f}%. "
                    f"Medications on board: metformin={features.home_metformin}, "
                    f"SGLT2 inhibitor={features.home_sglt2i}, "
                    f"sulfonylurea={features.home_sulfonylurea}, "
                    f"glargine {features.insulin_glargine_units:.0f} units. "
                    f"{'Poor oral intake for ' + str(features.po_intake_reduced_days or 0) + ' days.' if features.poor_po_intake else 'Normal oral intake.'} "
                    f"Stage 1 model output: 72h hypoglycemia probability "
                    f"{stage1.probability_72h * 100:.1f}% (90% conformal interval "
                    f"{lo * 100:.0f}-{hi * 100:.0f}%), risk band '{stage1.risk_band}', "
                    f"peak risk window {stage1.peak_risk_window}. Top drivers: {drivers_txt}. "
                    f"Stress hyperglycemia ratio {stage1.shr.value:.2f} "
                    f"(admission glucose {stage1.shr.admission_glucose_mmol:.1f} vs HbA1c-implied "
                    f"average {stage1.shr.eag_mmol:.1f} mmol/L"
                    f"{'; relative hypoglycemia' if stage1.shr.is_relative_hypo else ''}). "
                    f"Deterministic safety flags: {flags_txt}. "
                    "Output the bedside plan as AT MOST 3 short bullets, <=120 words total, "
                    "clinical shorthand only. Start directly with bullet 1. No preamble such as "
                    "'Based on the provided documents' or 'Here is the plan'. Each bullet: "
                    "action -> rationale -> inline citation of the document passage that supports it."
                ),
            }],
            documents=_documents_for(passages),
            system=_PHYSICIAN_SYSTEM,
            force_refresh=force_refresh,
        )
        cohere_tel.append(res.telemetry)
        if res.answer:
            narrative, citations = res.answer, res.citations
    if not narrative:
        narrative = _fallback_narrative(features, stage1, passages)
    return narrative, citations, passages, rerank_tel, cohere_tel


# ---------------------------------------------------------------------------
# Presentation mappers (frozen schema objects -> frontend types.ts shapes)
# ---------------------------------------------------------------------------

_SEVERITY_BAND = {"high": "critical", "moderate": "caution", "low": "stable"}
_FLAG_SEVERITY = {"critical": "critical", "high": "caution", "moderate": "info"}


def _hazard_points(stage1: schemas.Stage1Prediction) -> list[dict[str, Any]]:
    """Cumulative 0/8/24/48/72h curve from the 3-bin hazard trajectory."""

    p72 = stage1.probability_72h
    lo72, hi72 = stage1.conformal_interval_90
    half = max(0.0, (hi72 - lo72) / 2.0)
    bins = {b.window: b.hazard for b in stage1.hazard_trajectory}
    h8 = bins.get("0-8h", p72 * 0.2)
    h24 = bins.get("8-24h", p72 * 0.4)
    p8 = h8
    p24 = min(1.0, h8 + h24)
    p48 = p24 + (p72 - p24) * 0.5
    points = []
    for t, p in ((0, 0.0), (8, p8), (24, p24), (48, p48), (72, p72)):
        frac = t / 72.0
        lo = max(0.0, p - half * frac)
        hi = min(1.0, p + half * frac)
        points.append({"t": t, "p": round(p, 4), "lo": round(lo, 4), "hi": round(hi, 4)})
    return points


_DRIVER_LEVERS: dict[str, str] = {
    "home_metformin": "hold_metformin",
    "home_sglt2i": "hold_empagliflozin",
    "home_sulfonylurea": "hold_sulfonylurea",
    "insulin_glargine_units": "glargine_units",
    "poor_po_intake": "q4h_poct_monitoring",
    "po_intake_reduced_days": "q4h_poct_monitoring",
}

# SI units as displayed everywhere in the frontend (unicode µ, superscript ²).
_UNIT_DISPLAY = {"umol/L": "µmol/L", "mL/min/1.73m2": "mL/min/1.73m²"}


def _drivers(stage1: schemas.Stage1Prediction) -> list[dict[str, Any]]:
    out = []
    for d in stage1.top_drivers:
        out.append({
            "feature": d.label,
            "value_si": f"{d.value:g}",
            "unit": _UNIT_DISPLAY.get(d.unit, d.unit),
            "cohort_ref": d.reference,
            "contribution": d.shap,
            "modifiable": d.modifiable,
            **({"lever": _DRIVER_LEVERS[d.feature]} if d.feature in _DRIVER_LEVERS else {}),
        })
    return out


def _guardrails(stage1: schemas.Stage1Prediction) -> list[dict[str, Any]]:
    return [
        {
            "severity": _FLAG_SEVERITY.get(f.severity, "info"),
            "code": f.code,
            "title": f.title,
            "rationale": f.detail,
        }
        for f in stage1.clinical_safety_flags
    ]


def _cadence_for(stage1: schemas.Stage1Prediction) -> dict[str, Any]:
    """The prediction's cadence, recomputed for older/partial predictions."""

    if stage1.monitoring_cadence is not None:
        return stage1.monitoring_cadence.model_dump(mode="json")
    return stage1_engine.compute_monitoring_cadence(
        stage1.probability_72h, stage1.clinical_safety_flags
    )


def _lab_orders(stage1: schemas.Stage1Prediction) -> list[dict[str, Any]]:
    imputed = {i.field for i in stage1.imputed_fields}
    cadence = _cadence_for(stage1)
    tier = cadence["tier"]
    recommended: list[str] = cadence["labs_recommended"]

    # Cadence-driven orders come first so the panel reads q1–2h/q4–6h for a
    # critical bed and q6–8h routine for a low-risk one, never a generic q8h.
    orders: list[dict[str, Any]] = [{
        "order": recommended[0],
        "rationale": (
            f"{cadence['label']} — {cadence['poc_interval']} capillary glucose; "
            "act below 4.0 mmol/L (rule of 15)."
        ),
        "narrows_interval": tier != "low",
        "imputed": False,
        "tier": tier,
        "interval": cadence["poc_interval"],
    }]
    if tier != "low":
        orders.append({
            "order": recommended[1],
            "rationale": (
                f"{cadence['lab_interval']} while {cadence['label'].lower()} — tracks the "
                "renal clearance that drives insulin/sulfonylurea accumulation."
            ),
            "narrows_interval": bool(imputed & {"egfr_ml_min", "potassium_mmol", "sodium_mmol"}),
            "imputed": bool(imputed & {"egfr_ml_min", "potassium_mmol", "sodium_mmol"}),
            "tier": tier,
            "interval": cadence["lab_interval"],
        })

    # The engine's generic high-risk POC/BMP suggestions are superseded by the
    # cadence orders above; keep the case-specific ones (imputed analytes,
    # albumin, HbA1c) so the list stays additive.
    superseded = {"POC_GLUCOSE_Q1H"}
    if tier in {"critical", "severe"}:
        superseded.add("BMP_REPEAT_6H")
    orders.extend(
        {
            "order": o.name,
            "rationale": o.rationale,
            "narrows_interval": o.narrows_ci_by > 0,
            "imputed": any(o.code.lower() in f.lower() for f in imputed),
        }
        for o in stage1.active_lab_orders
        if o.code not in superseded
    )
    return orders


def _action_flow(
    features: PatientFeatures,
    stage1: schemas.Stage1Prediction,
    passages: list[schemas.GuidelinePassage],
) -> list[dict[str, Any]]:
    """Deterministic 3-4 node clinical action flow for the frontend flowchart.

    Additive presentation field on ``/api/analyze-note``: case-specific steps
    (hold / reduce / monitor / rescue) derived only from Stage 1 + the case
    features, so the flowchart is never a hardcoded mock. ``citation_idx`` is
    the 1-based index into the response's ``citations`` array when a retrieved
    passage matches the step's topic.
    """

    def _cite(*keywords: str) -> int | None:
        """Best-matching retrieved passage (most distinct keyword hits wins)."""

        best_idx: int | None = None
        best_hits = 0
        for i, passage in enumerate(passages, start=1):
            hay = f"{passage.title} {passage.chapter} {passage.text}".lower()
            hits = sum(1 for keyword in keywords if keyword in hay)
            if hits > best_hits:
                best_idx, best_hits = i, hits
        return best_idx

    steps: list[dict[str, Any]] = []

    holds: list[tuple[str, str, str]] = []  # (lever_key, med label, reason)
    if features.home_metformin and features.egfr_ml_min < 30:
        holds.append(("hold_metformin", "metformin", f"eGFR {features.egfr_ml_min:.0f} — lactic-acidosis risk"))
    if features.home_sglt2i and features.poor_po_intake:
        holds.append(("hold_empagliflozin", "empagliflozin", "poor oral intake — euglycaemic DKA risk"))
    if features.home_sulfonylurea:
        holds.append(("hold_sulfonylurea", "sulfonylurea", "renal impairment with poor intake — prolonged hypoglycaemia"))

    if holds:
        steps.append({
            "id": "hold-oral-agents",
            "step_type": "hold",
            "title": "Hold " + " + ".join(hold[1] for hold in holds),
            "detail": "; ".join(f"{hold[1]}: {hold[2]}" for hold in holds)
            + ". Restart only once eating normally and renal function is reviewed.",
            "lever_key": holds[0][0],
            "citation_idx": _cite("sick-day", "sadm", "metformin", "sglt2", "sulfonylurea"),
        })
    elif features.home_metformin:
        steps.append({
            "id": "continue-metformin",
            "step_type": "monitor",
            "title": "Continue metformin with meals",
            "detail": f"eGFR {features.egfr_ml_min:.0f} — no hold or dose change; routine glucose checks.",
            "citation_idx": _cite("metformin"),
        })

    if features.insulin_glargine_units > 0:
        current = features.insulin_glargine_units
        reduced = max(0.0, round(current / 2.0))
        steps.append({
            "id": "reduce-basal-insulin",
            "step_type": "reduce",
            "title": f"Reduce glargine {current:.0f} → {reduced:.0f} U/day",
            "detail": "Halve the basal dose while oral intake is poor; titrate against q4h point-of-care glucose.",
            "lever_key": "glargine_units",
            "citation_idx": _cite("basal insulin", "glargine", "insulin dose"),
        })

    if stage1.risk_band in {"high", "moderate"} or holds:
        cadence = _cadence_for(stage1)
        steps.append({
            "id": "monitor-poct",
            "step_type": "monitor",
            "title": f"Monitor · {cadence['poc_interval']}",
            "detail": (
                f"{cadence['label']} — {cadence['labs_recommended'][0]}; "
                f"{cadence['lab_interval']} through the {stage1.peak_risk_window} peak window. "
                "Act below 4.0 mmol/L."
            ),
            "lever_key": "q4h_poct_monitoring",
            "citation_idx": _cite("monitor", "point-of-care", "capillary"),
        })
    else:
        cadence = _cadence_for(stage1)
        steps.append({
            "id": "monitor-routine",
            "step_type": "monitor",
            "title": "Routine pre-meal glucose checks",
            "detail": (
                f"Low-risk admission: {cadence['labs_recommended'][0]}; "
                f"{cadence['lab_interval']} labs — q4h POCT not required."
            ),
            "citation_idx": _cite("monitor", "capillary"),
        })

    if len(steps) < 2:  # guarantee at least 3 nodes once rescue is appended
        steps.insert(-1, {
            "id": "review-medications",
            "step_type": "monitor",
            "title": "Review glucose-lowering medicines",
            "detail": "No high-risk home agent detected; review the medication list and continue routine monitoring.",
            "citation_idx": _cite("sick-day", "medication review"),
        })

    steps.append({
        "id": "rescue-rule-of-15",
        "step_type": "rescue",
        "title": "Rule of 15 rescue",
        "detail": "Glucose <4.0 mmol/L: 15 g fast carbohydrate, recheck in 15 min, repeat once; escalate if recurrent.",
        "citation_idx": _cite("hypoglycemia treatment", "15 g", "rule of 15", "glucose tablet"),
    })
    return steps


def _fmt_si(value: float, unit: str) -> str:
    """Clean SI display: 2 decimals for mmol/L, integers for µmol/L and g/L."""

    if unit == "mmol/L":
        return f"{value:.2f}"
    if unit in {"µmol/L", "umol/L", "g/L"}:
        return f"{value:.0f}"
    return f"{value:g}"


def _vitals_strip(features: PatientFeatures) -> list[dict[str, Any]]:
    glu = features.admission_glucose_mmol
    items = [
        {"label": "Glu", "value": f"{glu:.2f}", "unit": "mmol/L",
         "flag": "critical" if glu < 4.0 else ("caution" if glu < 5.0 else "stable"),
         "note": "poor PO x3d" if features.poor_po_intake and (features.po_intake_reduced_days or 0) >= 3 else None},
        {"label": "Cr", "value": f"{features.creatinine_umol:.0f}", "unit": "µmol/L",
         "flag": "critical" if features.creatinine_umol > 200 else ("caution" if features.creatinine_umol > 110 else "stable")},
        {"label": "eGFR", "value": f"{features.egfr_ml_min:g}", "unit": "mL/min/1.73m²",
         "flag": "critical" if features.egfr_ml_min < 30 else ("caution" if features.egfr_ml_min < 60 else "stable")},
        {"label": "K+", "value": f"{features.potassium_mmol:.2f}", "unit": "mmol/L", "flag": "stable"},
        {"label": "HbA1c", "value": f"{features.hba1c_pct:.1f}", "unit": "%", "flag": "stable"},
        {"label": "Alb", "value": f"{features.albumin_g_l:.0f}", "unit": "g/L",
         "flag": "caution" if features.albumin_g_l < 35 else "stable"},
    ]
    for item in items:
        if item["flag"] is None:
            item.pop("flag")
        if item.get("note") is None:
            item.pop("note", None)
    return items


def _meds(features: PatientFeatures) -> dict[str, Any]:
    return {
        "metformin": features.home_metformin,
        "empagliflozin": features.home_sglt2i,
        "sulfonylurea": features.home_sulfonylurea,
        "sulfonylurea_name": "Glimepiride 2 mg daily" if features.home_sulfonylurea else None,
        "linagliptin": features.home_dpp4i,
        "glargine_baseline_units": features.insulin_glargine_units,
    }


def _shr_metrics(stage1: schemas.Stage1Prediction) -> dict[str, Any]:
    shr = stage1.shr
    eag = shr.eag_mmol
    below = max(0.0, min(100.0, round((eag - shr.admission_glucose_mmol) / eag * 100.0)))
    return {
        "admission_glucose": shr.admission_glucose_mmol,
        "chronic_eag": round(eag, 1),
        "ratio": shr.value,
        "below_setpoint_pct": below,
        "threshold": 4.0,
    }


def _citations(
    passages: list[schemas.GuidelinePassage],
    rerank_tel: list[schemas.RerankTelemetryItem] | None = None,
) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    if rerank_tel:
        for item in rerank_tel:
            if item.score_after is not None:
                scores[item.passage_id] = item.score_after
    out = []
    for i, p in enumerate(passages, start=1):
        out.append({
            "index": i,
            "country": "CA" if p.country == "canada" else "IN",
            "guideline": p.source,
            "chapter": p.chapter,
            "passage": p.text,
            "relevance": round(scores.get(p.id, 0.5), 4),
        })
    return out


def _merged_citations(
    citations: list[schemas.CitationSpan],
    passages: list[schemas.GuidelinePassage],
    rerank_tel: list[schemas.RerankTelemetryItem] | None = None,
) -> list[dict[str, Any]]:
    """Citation list usable both as AskClinicalResponse.citations (CitationSpan
    fields) and as the frontend's citation chips (index/guideline/passage)."""

    chips = _citations(passages, rerank_tel)
    spans_by_passage: dict[str, schemas.CitationSpan] = {}
    loose_spans: list[schemas.CitationSpan] = []
    for span in citations:
        if span.passage_id in {p.id for p in passages}:
            spans_by_passage.setdefault(span.passage_id, span)
        else:
            loose_spans.append(span)
    merged: list[dict[str, Any]] = []
    for p, chip in zip(passages, chips):
        span = spans_by_passage.get(p.id)
        merged.append({
            **chip,
            "start": span.start if span else 0,
            "end": span.end if span else 0,
            "text": (span.text if span else p.text)[:280],
            "passage_id": p.id,
            "source": p.source,
        })
    for span in loose_spans:
        merged.append(span.model_dump(mode="json"))
    return merged


def _patient_card(features: PatientFeatures, stage1: schemas.Stage1Prediction) -> str:
    """Grade-6 plain-language card (mmol/L) - deterministic, LLM-independent."""

    p = stage1.probability_72h * 100
    band = stage1.risk_band
    advice = []
    if features.home_metformin and features.egfr_ml_min < 30:
        advice.append("Metformin is paused while you are unwell because your kidneys are struggling.")
    if features.home_sglt2i and features.poor_po_intake:
        advice.append("Empagliflozin is paused while you are not eating, to protect you from a rare but serious acid-build-up problem.")
    if features.home_sulfonylurea:
        advice.append("Glimepiride is paused: it can push your sugar dangerously low while you are unwell.")
    if features.insulin_glargine_units > 0 and features.poor_po_intake:
        advice.append("Your long-acting insulin dose is being reduced while you eat less than usual.")
    advice.append("Nurses will check your finger-prick sugar every 4 hours.")
    return (
        f"Your sugar could go low while you are in hospital. "
        f"Our risk estimate is about {p:.0f}% over the next 3 days "
        f"({'high' if band == 'high' else 'moderate' if band == 'moderate' else 'low'} risk). "
        + " ".join(advice) +
        " Low sugar signs: feeling shaky, sweaty, confused or very hungry. "
        "Tell your nurse right away if any of these happen. A sugar under 4.0 mmol/L is treated "
        "with fast sugar (juice or tablets) and rechecked after 15 minutes."
    )


def _patient_card_llm(
    features: PatientFeatures, stage1: schemas.Stage1Prediction,
    force_refresh: bool = False,
) -> tuple[str, list[schemas.CohereTelemetry]]:
    """Grade-6 patient card via fast_chat; deterministic template fallback."""

    fallback = _patient_card(features, stage1)
    service = get_cohere_service()
    res = service.fast_chat(
        messages=[{
            "role": "user",
            "content": (
                "Write a plain-language hospital card for this patient at a grade-6 reading "
                "level, exactly 2 short paragraphs. Paragraph 1: what the risk of low blood "
                f"sugar means (about {stage1.probability_72h * 100:.0f}% chance over the next "
                f"3 days, highest risk in the {stage1.peak_risk_window} window after admission). "
                "Paragraph 2: what the care team will do (which medicines are paused or reduced "
                "by name only — NEVER mention doses or units of insulin, and never tell the "
                "patient to change doses themselves — plus glucose checks every 4 hours). "
                "Use mmol/L for any glucose value. Warm, simple, no lists.\n"
                f"Context: {features.age_years}-year-old admitted with "
                f"{features.admission_diagnosis}; glucose "
                f"{features.admission_glucose_mmol:.1f} mmol/L; eGFR {features.egfr_ml_min:.0f}; "
                f"home medicines: metformin={features.home_metformin}, "
                f"empagliflozin={features.home_sglt2i}, sulfonylurea={features.home_sulfonylurea}, "
                f"insulin glargine={features.insulin_glargine_units:.0f} units; "
                f"{'poor oral intake' if features.poor_po_intake else 'eating normally'}."
            ),
        }],
        system=(
            "You write plain-language patient education cards. Grade-6 English. "
            "Never state medication doses or insulin unit numbers."
        ),
        force_refresh=force_refresh,
    )
    text = (res.text or "").strip()
    return (text if text else fallback), [res.telemetry]


def _unit_badges(case) -> list[dict[str, str]]:
    out = []
    for conv in case.unit_conversions if case else []:
        out.append({
            "label": f"{conv.original_unit} -> {conv.converted_unit}",
            "detail": f"{conv.original_value:g} -> {conv.converted_value:g}",
        })
    return out


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> dict[str, Any]:
    service = get_cohere_service()
    model_label = _stage1_model_label()
    payload: dict[str, Any] = {
        "status": "ok",
        "stage1_model_source": model_label,
        "cases": sorted(SYNTHETIC_CASES),
        "assets": {
            "slip": LAB_SLIP_PATH.is_file(),
            "rounding": ROUNDING_WAV_PATH.is_file(),
            # Act 0 intake page renders (pp. 5-7 of the challenge PDF)
            "intake_pages": all(
                (ASSETS_DIR / name).is_file() for name in INTAKE_PAGE_ASSETS.values()
            ),
        },
        # frontend-compatible keys (app/frontend/src/types.ts HealthInfo)
        "cohere_configured": service.is_configured(),
        "stage1_model": model_label,
        "models": [
            COHERE_CHAT_MODEL, COHERE_FAST_CHAT_MODEL, os.environ.get("COHERE_EMBED_MODEL", "embed-v5.0-pro"),
            os.environ.get("COHERE_RERANK_MODEL", "rerank-v5.0-pro"), os.environ.get("COHERE_PARSE_MODEL", "parse-v5.0"),
            COHERE_TRANSLATE_MODEL, COHERE_TRANSCRIBE_MODEL,
        ],
    }
    # Stage 1 artifact provenance: proves the active weights actually loaded.
    try:
        card = stage1_engine.active_model_card()
        metrics: dict[str, Any] = {
            "artifact_loaded": card["artifact_loaded"],
            "artifact_path": card["artifact_path"],
            # hot-swap slot + official hidden-test metrics
            "active_name": card["active_name"],
            "model_slot": card["model_slot"],
            "cv_auroc": card["cv_auroc"],
            "test_auroc": card["test_auroc"],
            "test_r2": card["test_r2"],
            "test_eavg": card["test_eavg"],
            "test_slope": card["test_slope"],
            "swap_ready": card["swap_ready"],
            "swap_ready_label": card["swap_ready_label"],
        }
        # GlucoGuard ensemble (glucoguard-ensemble-v1): official hidden-test
        # metrics come straight from the bundle card — model_format,
        # auroc=0.827, r2=0.150 (Nagelkerke), emax=0.099, eavg=0.014,
        # ece=0.014, slope=1.326 and its provenance source string.
        for key in ("model_format", "auroc", "r2", "emax", "eavg", "ece", "slope", "source"):
            if card.get(key) is not None:
                metrics[key] = card[key]
        if "source" not in metrics:
            # legacy linear/ensemble artifact: keep reporting its exported
            # metadata block (source/auroc/auprc/brier/ece) verbatim.
            exported = stage1_engine.load_exported_model()
            if hasattr(stage1_engine, "_model_metadata"):
                metrics.update(stage1_engine._model_metadata(exported).model_dump())
        payload["stage1_metrics"] = metrics
    except Exception as exc:  # degraded, never 500
        payload["stage1_metrics"] = {
            "artifact_loaded": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    try:
        payload["cohere"] = service.health_check()
    except Exception as exc:  # degraded, never 500
        payload["cohere"] = {
            "configured": service.is_configured(),
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    return payload


_CASE_LABELS = {"mrs-gupta": "ADHF/AKI", "mr-patel": "mg/dL Transfer", "mrs-chen": "Low-Risk"}


@app.get("/api/cases")
def cases() -> dict[str, Any]:
    summaries = []
    for row in list_cases():
        case = get_case(row["id"])
        f = case.features
        summaries.append({
            # list_cases() output (frozen contract) + case_id alias
            "id": row["id"],
            "case_id": row["id"],
            "display_name": row["display_name"],
            "country_context": row["country_context"],
            "summary": row["summary"],
            # presentation fields (app/frontend/src/types.ts CaseSummary)
            "name": case.display_name.split(" - ")[0],
            "age_sex": f"{f.age_years}{f.sex}",
            "label": _CASE_LABELS.get(row["id"], row["summary"].split(" - ")[0][:24]),
            "country": "CA" if row["country_context"] == "canada" else "IN",
            "unit_system": "mg/dL" if row["country_context"] == "india" else "SI",
            "default_case": row["id"] == "mrs-gupta",
        })
    return {"cases": summaries}


# ---------------------------------------------------------------------------
# Raw GlucoGuard scorer endpoint (Noel's hookup contract, final model/HOOKUP.md)
# ---------------------------------------------------------------------------


@app.post("/api/risk")
def risk(body: dict[str, Any] = Body(...)) -> dict[str, Any]:
    """Calibrated 72h hypoglycemia probability straight from GlucoGuard.

    Accepts any JSON dict of GlucoGuard request fields (SI units, hours 0-8;
    every field optional — omit unmeasured values instead of sending zeros)
    and returns ``glucoguard_scorer.predict`` verbatim: the calibrated
    ensemble ``probability``, Platt-calibrated ``xgb``/``lr`` components,
    ``relative_to_base_rate``, ``observed_hypo_0_8h`` and approximate
    per-feature log-odds ``top_drivers``. The probability is never rescaled.
    """

    try:
        return glucoguard_scorer.predict(body)
    except Exception as exc:  # bundle missing/unreadable: fail loud but clean
        raise HTTPException(
            status_code=503,
            detail=f"GlucoGuard scorer unavailable: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# Guided demo manifest (static, deterministic, zero Cohere calls)
# ---------------------------------------------------------------------------
# 6-act flow: Act 1 is the live 3-page PDF intake (Diabetes Challenge.pdf
# pp. 5-7 -> parse-v5.0 -> SI features -> Stage 1), then the original 5 acts.
# `index` keeps the legacy 5-act rail numbering (live-intake shares 1 as the
# pre-act intake step) so every existing consumer keeps working; `flow_index`
# is the unambiguous 1-6 position.

_DEMO_MANIFEST_ACTS: list[dict[str, Any]] = [
    {
        "id": "live-intake",
        "index": 1,
        "flow_index": 1,
        "title": "Live Intake",
        "headline": "Three pages of her admission note → parse-v5.0 → SI features → the 15.3% verdict, in one pass",
        "default_case_id": "mrs-gupta",
        "cohere_models": ["parse-v5.0"],
        "endpoints": ["/api/intake-admission-pdf"],
        "presenter_cue": "Run the 3-page intake: document -> parse -> extract -> Stage 1, then hand off to Risk Reveal",
        "optional_live_intake": ["pdf-pp-5-7", "image-upload"],
    },
    {
        "id": "risk-reveal",
        "index": 1,
        "flow_index": 2,
        "title": "Risk Reveal",
        "headline": "4.3 mmol/L looks normal — until you see her baseline",
        "default_case_id": "mrs-gupta",
        "cohere_models": ["embed-v5.0-pro", "rerank-v5.0-pro", "command-a-plus-05-2026"],
        "endpoints": ["/api/analyze-note"],
        "presenter_cue": "Reveal SHR 0.53 and the 15.3% GlucoGuard verdict — 6.1x the GIM base rate",
        "optional_live_intake": ["parse-slip", "voice-note"],
    },
    {
        "id": "lens-rerank",
        "index": 2,
        "flow_index": 3,
        "title": "Clinical Lenses",
        "headline": "Same drivers, four lenses — rerank-v5.0-pro reorders the clinical story",
        "default_case_id": "mrs-gupta",
        "cohere_models": ["rerank-v5.0-pro"],
        "endpoints": ["/api/rerank-drivers"],
        "presenter_cue": "Switch shap → modifiable → renal → overnight and read the rank deltas",
        "lenses": ["shap", "modifiable", "renal", "overnight"],
    },
    {
        "id": "bedside-orders",
        "index": 3,
        "flow_index": 4,
        "title": "Bedside Orders",
        "headline": "Four bedside levers take her from 15.3% → 6.2% — each scored on its own",
        "default_case_id": "mrs-gupta",
        "cohere_models": ["rerank-v5.0-pro", "command-a-plus-05-2026"],
        "endpoints": ["/api/counterfactual"],
        "presenter_cue": "Hold metformin, hold empagliflozin, glargine 16→8 U, q4h POCT: show each per-lever delta",
    },
    {
        "id": "patient-bridge",
        "index": 4,
        "flow_index": 5,
        "title": "Patient Bridge",
        "headline": "One discharge card, five languages — the same safety net in Hindi, Punjabi, Gujarati and French",
        "default_case_id": "mrs-gupta",
        "cohere_models": ["north-small-translate-1.0"],
        "endpoints": ["/api/translate-discharge"],
        "presenter_cue": "Translate the same card into hi, pa, gu and fr; the section headings move with the text",
        "languages": ["en", "hi", "pa", "gu", "fr"],
    },
    {
        "id": "glass-box",
        "index": 5,
        "flow_index": 6,
        "title": "Glass Box",
        "headline": "Every number traced: Stage 1 tool call, rerank order, cache hits and voice intent",
        "default_case_id": "mrs-gupta",
        "cohere_models": ["north-internal-experimental", "command-a-plus-05-2026", "cohere-transcribe-03-2026"],
        "endpoints": ["/api/reasoning-audit", "/api/voice-command"],
        "presenter_cue": "Open the audit trace, then dictate 'switch to the renal lens' and watch the plan apply",
    },
]

_DEMO_MANIFEST_FLOW: list[str] = [act["id"] for act in _DEMO_MANIFEST_ACTS]


@app.get("/api/demo-manifest")
def demo_manifest() -> dict[str, Any]:
    """The 6-act guided demo (live intake first), served from the backend of record."""

    manifest = schemas.DemoManifestResponse(
        demo_title="Suraksha Guided Demo",
        estimated_minutes=4.0,
        acts=[schemas.DemoManifestAct(**act) for act in _DEMO_MANIFEST_ACTS],
        flow=list(_DEMO_MANIFEST_FLOW),
    )
    return manifest.model_dump(mode="json")


class AnalyzeNoteBody(AnalyzeNoteRequest):
    """Frontend adds force_refresh; features may also arrive as a patch dict."""

    force_refresh: bool = False
    features: Any = None


@app.post("/api/analyze-note")
def analyze_note(body: AnalyzeNoteBody) -> dict[str, Any]:
    started = time.perf_counter()
    case = None
    base: PatientFeatures | None = None
    resolved_id = _resolve_case_id(body.case_id)
    if resolved_id:
        try:
            case = get_case(resolved_id)
            base = case.features
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
    if body.note_text:
        extracted = _extract_features_from_note(body.note_text)
        if not extracted and base is None and body.features is None:
            raise HTTPException(
                status_code=422,
                detail="note parsing is unavailable (Cohere layer down) and no case_id/features were given",
            )
        if extracted:
            if base is not None:
                data = base.model_dump()
                data.update({k: v for k, v in extracted.items() if v is not None and k in data})
                try:
                    base = PatientFeatures(**data)
                except Exception:
                    pass
            else:
                try:
                    base = PatientFeatures(**extracted)
                except Exception as err:
                    raise HTTPException(status_code=422, detail=f"incomplete features from note: {err}") from err
    base = _patch_features(base, body.features)
    if base is None:
        raise HTTPException(status_code=422, detail="provide case_id, features, or note_text")

    case_id = resolved_id or base.patient_id
    stage1 = _stage1_predict(base, case_id)
    narrative, citations, passages, rerank_tel, cohere_tel = _synthesize_physician(
        base, stage1, force_refresh=body.force_refresh
    )
    card, card_telemetry = _patient_card_llm(base, stage1, force_refresh=body.force_refresh)
    assessment = schemas.GlycoBridgeAssessment(
        case_id=case_id,
        features=base,
        stage1=stage1,
        physician_synthesis=schemas.ClinicalSynthesis(
            audience="physician",
            narrative=narrative,
            citations=citations,
            rag_passages=passages,
            cohere_telemetry=[*cohere_tel, *card_telemetry],
        ),
        patient_card=card,
        generated_at=datetime.now(timezone.utc),
    )
    prevalence = stage1.cohort_benchmark.prevalence
    ratio = stage1.probability_72h / max(prevalence, 1e-6)
    cohort_percentile = min(99, round(100 * ratio / (1.0 + ratio)))
    tel = stage1.model_metadata
    payload = {
        # --- frozen GlycoBridgeAssessment fields (exact schema names) ---
        **assessment.model_dump(mode="json"),
        "stage1_prediction": stage1.model_dump(mode="json"),
        # --- presentation fields (app/frontend/src/types.ts) ---
        "patient": (case.display_name.split(" - ")[0] if case else case_id)
        + f" - {base.age_years}{base.sex}",
        "probability_72h": stage1.probability_72h,
        "risk_score_100": stage1.risk_score_100,
        "action_threshold_score": stage1_engine.ACTION_THRESHOLD_SCORE,
        "conformal_interval_90": stage1.conformal_interval_90,
        "severity": _SEVERITY_BAND.get(stage1.risk_band, "info"),
        "peak_risk_window": stage1.peak_risk_window,
        "cohort_percentile": cohort_percentile,
        "gim_median": prevalence,
        "action_threshold": stage1_engine.ACTION_THRESHOLD,
        "shr": _shr_metrics(stage1),
        "hazard": _hazard_points(stage1),
        "drivers": _drivers(stage1),
        "guardrails": _guardrails(stage1),
        "lab_orders": _lab_orders(stage1),
        "monitoring_cadence": _cadence_for(stage1),
        "citations": _citations(passages, rerank_tel),
        "action_flow": _action_flow(base, stage1, passages),
        "guideline_synthesis": narrative,
        "assessment_summary": card,
        "patient_card_telemetry": [t.model_dump(mode="json") for t in card_telemetry],
        "admission_note": case.admission_note if case else (body.note_text or ""),
        "vitals_strip": _vitals_strip(base),
        "meds": _meds(base),
        "stage1": {
            # full frozen Stage1Prediction fields (incl. probability_72h)
            **stage1.model_dump(mode="json"),
            # frontend Stage1Telemetry aliases (app/frontend/src/types.ts)
            "auroc": tel.auroc,
            "auprc": tel.auprc,
            "brier": tel.brier,
            "ece": tel.ece,
            # GlucoGuard official hidden-test metrics (None on the legacy path)
            "model_format": tel.model_format,
            "test_auroc": tel.test_auroc,
            "r2": tel.r2,
            "emax": tel.emax,
            "eavg": tel.eavg,
            "slope": tel.slope,
            "model_artifact": _stage1_model_label(),
            "imputed_fields": [i.field for i in stage1.imputed_fields],
        },
        "unit_badges": _unit_badges(case),
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
    }
    return payload


class CounterfactualBody(StrictRequestModel):
    """Frontend sends the flattened Analysis as base_features."""

    case_id: str | None = None
    base_features: Any = None
    interventions: Interventions
    synthesize_rationale: bool = False
    force_refresh: bool = False


@app.post("/api/counterfactual")
def counterfactual(body: CounterfactualBody) -> dict[str, Any]:
    embedded_id = (
        body.base_features.get("case_id") if isinstance(body.base_features, dict) else None
    )
    resolved_id = _resolve_case_id(body.case_id or embedded_id)
    features = _coerce_features(body.base_features)
    if features is None:
        if not resolved_id:
            raise HTTPException(status_code=422, detail="base_features or case_id required")
        try:
            base_features = get_case(resolved_id).features
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        features = _patch_features(base_features, _feature_patch(body.base_features) or None)

    case_id = resolved_id or features.patient_id
    result = _stage1_counterfactual(case_id, features, body.interventions)
    sim_cadence = (
        result.monitoring_cadence.model_dump(mode="json")
        if result.monitoring_cadence
        else stage1_engine.compute_monitoring_cadence(result.simulated_probability_72h)
    )
    base_cadence = (
        result.base_monitoring_cadence.model_dump(mode="json")
        if result.base_monitoring_cadence
        else stage1_engine.compute_monitoring_cadence(result.base_probability_72h)
    )
    payload: dict[str, Any] = {
        # frozen CounterfactualResponse fields (exact schema names)
        **result.model_dump(mode="json"),
        # presentation fields
        "probability": result.simulated_probability_72h,
        "delta_pts": round(result.delta * 100),
        "interval": result.conformal_interval_90,
        # Re-stratified bedside surveillance: the simulated probability drives
        # the new tier, so a 15.3% -> 6.2% step-down visibly relaxes q1–2h to
        # q4–6h POC checks. base_monitoring_cadence is the pre-lever tier.
        "monitoring_cadence": sim_cadence,
        "base_monitoring_cadence": base_cadence,
        "cadence_step_down": sim_cadence["tier"] != base_cadence["tier"],
        "hazard": _hazard_points_from(result.simulated_probability_72h,
                                      result.simulated_hazard_trajectory,
                                      result.conformal_interval_90),
    }
    if body.synthesize_rationale:
        rationale, citations, passages, _, tel = _synthesize_physician(features, _stage1_predict(features, case_id), force_refresh=body.force_refresh)
        base = result.base_probability_72h * 100
        sim = result.simulated_probability_72h * 100
        applied = ", ".join(a.replace("_", " ") for a in result.interventions_applied) or "no levers"
        intro = (
            f"Re-scoring with {applied} moves the 72h hypoglycemia probability from "
            f"{base:.0f}% to {sim:.0f}% ({result.delta * 100:+.0f} points). "
        )
        payload["rationale"] = intro + (rationale if rationale else result.narrative)
        rationale_citations = _citations(passages)
        payload["rationale_citations"] = rationale_citations
        # Alias so any consumer (frontend, notebook, judge) can read `citations`.
        payload["citations"] = rationale_citations
        payload["rationale_citation_spans"] = citations
        payload["cohere_telemetry"] = tel
    return payload


def _hazard_points_from(
    probability: float,
    bins: list[schemas.HazardBin],
    interval: list[float],
) -> list[dict[str, Any]]:
    by_window = {b.window: b.hazard for b in bins}
    h8 = by_window.get("0-8h", probability * 0.2)
    h24 = by_window.get("8-24h", probability * 0.4)
    p8 = h8
    p24 = min(1.0, h8 + h24)
    p48 = p24 + (probability - p24) * 0.5
    half = max(0.0, (interval[1] - interval[0]) / 2.0)
    points = []
    for t, p in ((0, 0.0), (8, p8), (24, p24), (48, p48), (72, probability)):
        frac = t / 72.0
        points.append({
            "t": t, "p": round(p, 4),
            "lo": round(max(0.0, p - half * frac), 4),
            "hi": round(min(1.0, p + half * frac), 4),
        })
    return points


# ---------------------------------------------------------------------------
# Ward command centre — 35 synthetic beds across 4 GIM wards (zero PHI)
# ---------------------------------------------------------------------------


@app.get("/api/ward-floor")
def ward_floor(
    ward: str | None = Query(
        default=None,
        description="Optional ward filter: 4A, 4B, 4C or 4D (omit for the full floor).",
    ),
) -> dict[str, Any]:
    """The synthetic ward map: ward cards, beds, and the live tier census.

    Hero beds 4A-03 (Mrs. Gupta), 4A-07 (Mrs. Chen) and 4B-02 (Mr. Patel) carry
    the live Stage 1 probability, so the map can never disagree with the model.
    """

    normalized = (ward or "").strip().upper() or None
    if normalized is not None and normalized not in ward_fleet.WARD_IDS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown ward '{ward}'. Available wards: {', '.join(ward_fleet.WARD_IDS)}",
        )
    payload = ward_fleet.ward_floor(normalized)
    for bed in payload["beds"]:
        bed["last_sms_sent_at"] = sms_service.last_sent_at(bed["ward"], bed["room"])
    return payload


# ---------------------------------------------------------------------------
# Physician SMS escalation (Twilio -> Textbelt -> ntfy.sh -> simulated)
# ---------------------------------------------------------------------------


@app.post("/api/alerts/sms")
def send_sms_alert(body: schemas.SmsAlertRequest) -> Any:
    """Page the on-call physician for one synthetic bed.

    The alert text is composed server-side from synthetic fleet labels, the
    live Stage 1 probability and the derived cadence, so the demo never pages
    with a real chart value.
    """

    bed: dict[str, Any] | None = None
    if body.bed_id:
        bed = ward_fleet.get_bed_by_id(body.bed_id.strip().upper())
    elif body.ward and body.room:
        bed = ward_fleet.get_bed(body.ward.strip().upper(), body.room.strip().upper())
    if bed is None and (body.bed_id or (body.ward and body.room)):
        requested = body.bed_id or f"{body.ward}/{body.room}"
        raise HTTPException(
            status_code=404,
            detail=f"Unknown synthetic bed '{requested}'.",
        )
    if bed is None and body.probability_72h is None:
        raise HTTPException(
            status_code=422,
            detail="provide bed_id (or ward + room), or probability_72h with an optional poc_interval",
        )

    probability = (
        body.probability_72h if body.probability_72h is not None else bed["probability_72h"]
    )
    cadence = stage1_engine.compute_monitoring_cadence(probability)
    tier = body.tier or cadence["tier"]
    result = sms_service.send_alert(
        ward=(bed["ward"] if bed else (body.ward or "n/a")).upper(),
        room=bed["room"] if bed else (body.room or "n/a"),
        patient_label=body.patient_label or (bed["patient_name"] if bed else "Synthetic patient"),
        probability_72h=probability,
        poc_interval=body.poc_interval or cadence["poc_interval"],
        tier=tier,
        custom_note=body.custom_note,
        to_phone=body.to_phone,
    )
    if result["status"] == "failed":
        return JSONResponse(status_code=502, content=result)
    return result


@app.get("/api/alerts/sms/history")
def sms_history() -> list[dict[str, Any]]:
    """Recent physician pages, most recent first (in-memory ring buffer, 50)."""

    return sms_service.recent_alerts()


class ReasoningAuditBody(StrictRequestModel):
    """case_id is required when features are absent; features may be a patch."""

    case_id: str | None = None
    features: Any = None
    top_k: int = Field(4, ge=1, le=8)
    force_refresh: bool = False


_AUDIT_QUESTIONS = [
    "What is the predicted 72-hour hypoglycemia probability and interval?",
    "Why is this patient high/low risk (top drivers)?",
    "Which guideline passages were retrieved and used?",
    "What is the peak risk window and why?",
]


def _audit_answers_from_stage1(
    stage1: schemas.Stage1Prediction,
    passages: list[schemas.GuidelinePassage],
) -> list[str]:
    """Deterministic audit answers derived from Stage 1 fields (no LLM)."""

    lo, hi = stage1.conformal_interval_90
    a1 = (
        f"Predicted 72-hour hypoglycemia probability is {stage1.probability_72h * 100:.1f}% "
        f"(90% conformal interval {lo * 100:.1f}-{hi * 100:.1f}%), risk band "
        f"'{stage1.risk_band}' against a decision threshold of {stage1.threshold * 100:.0f}% "
        f"and a cohort base rate of {stage1.cohort_benchmark.prevalence * 100:.1f}%."
    )
    drivers = "; ".join(
        f"{d.label} = {d.value:g} {d.unit} ({d.direction.replace('_', ' ')}, SHAP {d.shap:+.3f})"
        for d in stage1.top_drivers[:5]
    ) or "no dominant driver"
    a2 = (
        f"Top risk drivers: {drivers}. "
        f"Stress hyperglycemia ratio {stage1.shr.value:.2f} "
        f"(admission glucose {stage1.shr.admission_glucose_mmol:.1f} vs HbA1c-implied average "
        f"{stage1.shr.eag_mmol:.1f} mmol/L"
        + (", relative hypoglycemia)." if stage1.shr.is_relative_hypo else ").")
    )
    if passages:
        a3 = "; ".join(f"{p.title} ({p.source}, {p.chapter})" for p in passages)
    else:
        a3 = "No guideline passages were retrieved (retrieval degraded)."
    peak_bin = max(stage1.hazard_trajectory, key=lambda b: b.hazard)
    a4 = (
        f"The peak risk window is {stage1.peak_risk_window} "
        f"(window hazard {peak_bin.hazard * 100:.1f}%): the delayed nadir of basal-insulin and "
        "sulfonylurea effect after admission medication changes concentrates risk there, "
        "rather than in the first 8 hours."
    )
    return [a1, a2, a3, a4]


@app.post("/api/reasoning-audit")
def reasoning_audit(body: ReasoningAuditBody) -> dict[str, Any]:
    started = time.perf_counter()
    resolved_id = _resolve_case_id(body.case_id) if body.case_id else None
    features = _request_features(body.features, resolved_id) if body.features is not None else None
    if features is None:
        if not body.case_id:
            raise HTTPException(status_code=422, detail="case_id is required when features are absent")
        try:
            case = get_case(resolved_id)
        except KeyError as err:
            raise HTTPException(status_code=404, detail=str(err)) from err
        features = case.features
    case_id = resolved_id or features.patient_id

    t0 = time.perf_counter()
    stage1 = _stage1_predict(features, case_id)
    stage1_latency = round((time.perf_counter() - t0) * 1000.0, 1)

    query = _rag_query(features)
    passages, rerank_tel, cohere_tel = guidelines_rag.retrieve(
        query, top_k=body.top_k, force_refresh=body.force_refresh
    )

    audit_answers = _audit_answers_from_stage1(stage1, passages)

    tool_calls = [
        {
            "tool": "stage1_predict",
            "args_summary": f"PatientFeatures(patient_id={case_id})",
            "result_summary": f"p72={stage1.probability_72h:.3f}, band={stage1.risk_band}, "
                              f"peak={stage1.peak_risk_window}",
            "latency_ms": stage1_latency,
        },
    ]
    for tel in cohere_tel:
        tool_calls.append({
            "tool": f"cohere.{tel.purpose}",
            "args_summary": tel.model[:32],
            "result_summary": f"cache_hit={tel.cache_hit}, success={tel.success}",
            "latency_ms": tel.latency_ms,
        })

    thinking = ""
    service = get_cohere_service()
    think = service.fast_chat(
        messages=[{
            "role": "user",
            "content": (
                "Clinician asks: audit why this patient is flagged. In 2-3 sentences of clinical "
                f"reasoning (not final advice), consider: {features.admission_diagnosis}; "
                f"glucose {features.admission_glucose_mmol:.1f} mmol/L; eGFR "
                f"{features.egfr_ml_min:.0f}; HbA1c {features.hba1c_pct:.1f}%; meds metformin="
                f"{features.home_metformin}, SGLT2i={features.home_sglt2i}, sulfonylurea="
                f"{features.home_sulfonylurea}, glargine={features.insulin_glargine_units:.0f}U; "
                f"{'poor intake; ' if features.poor_po_intake else ''}"
                f"model p72={stage1.probability_72h:.2f} peak {stage1.peak_risk_window}."
            ),
        }],
        system="You are a clinical reasoning model. Think briefly and concretely.",
    )
    cohere_tel.append(think.telemetry)
    thinking = think.thinking or think.text

    citations: list[schemas.CitationSpan] = []
    if passages:
        summary_res = service.chat_with_citations(
            messages=[{
                "role": "user",
                "content": (
                    "Summarize the reasoning behind this hypoglycemia risk assessment in 3-4 "
                    "sentences. Ground EVERY management claim in the provided documents: quote or "
                    "closely paraphrase the exact sentence that supports it and attach a native "
                    "citation to that sentence. Do not name-drop a guideline without citing the "
                    "passage. Deterministic audit trail:\n"
                    + "\n".join(f"Q: {q}\nA: {a}" for q, a in zip(_AUDIT_QUESTIONS, audit_answers))
                ),
            }],
            documents=_documents_for(passages),
            system=_PHYSICIAN_SYSTEM,
            force_refresh=body.force_refresh,
        )
        cohere_tel.append(summary_res.telemetry)
        citations = summary_res.citations
        if not citations:
            # Deterministic safety net: the audit must always carry the
            # retrieval evidence chips, even when the model answers in prose.
            citations = [
                schemas.CitationSpan.model_validate(row)
                for row in _merged_citations([], passages, rerank_tel)
            ]

    frozen = schemas.ReasoningAuditResponse(
        case_id=case_id,
        stage1=stage1,
        rag_telemetry=rerank_tel,
        cohere_telemetry=cohere_tel,
        citations=citations,
        audit_questions=list(_AUDIT_QUESTIONS),
        audit_answers=audit_answers,
    )
    telemetry_rows = [
        {"label": "stage1 latency", "value": f"{stage1_latency} ms"},
        {"label": "cohere calls", "value": str(len(cohere_tel))},
        {"label": "cache hits", "value": str(sum(1 for t in cohere_tel if t.cache_hit))},
    ] + [
        {"label": f"{t.purpose} ({t.model})", "value": f"{t.latency_ms:.0f} ms"}
        for t in cohere_tel
    ]
    rerank_rows = [
        {
            "id": item.passage_id,
            "country": "CA" if item.passage_id.startswith("dc") else "IN",
            "guideline": item.title,
            "chapter": "",
            "passage": item.title,
            "embed_score": item.score_before or 0.0,
            "rerank_score": item.score_after or 0.0,
            "selected": item.kept,
        }
        for item in rerank_tel
    ]
    return {
        **frozen.model_dump(mode="json"),
        "thinking_model": COHERE_FAST_CHAT_MODEL,
        "synthesis_model": COHERE_CHAT_MODEL,
        "thinking": thinking,
        "tool_calls": tool_calls,
        "telemetry": telemetry_rows,
        "rerank": rerank_rows,
        "latency_ms": round((time.perf_counter() - started) * 1000.0, 1),
    }


# ---------------------------------------------------------------------------
# Parse: image -> parse-v5.0 markdown -> SI fields
# ---------------------------------------------------------------------------

# canonical key -> (display label, markdown pattern, source unit, SI unit, factor)
# India -> Canada unit bridge: glucose mg/dL / 18.0 -> mmol/L; creatinine mg/dL
# x 88.4 -> umol/L; albumin g/dL x 10 -> g/L; HbA1c % unchanged; potassium
# mEq/L -> same value in mmol/L; eGFR mL/min/1.73m2 unchanged.
_PARSE_ANALYTES: list[tuple[str, str, str, str, str, float]] = [
    ("random_blood_glucose", "Random (Blood) Glucose",
     r"(?:random\s+(?:blood\s+)?glucose|\bglucose\b)", "mg/dL", "mmol/L", 1 / 18.0),
    ("creatinine", "Creatinine", r"\bcreatinine\b", "mg/dL", "umol/L", 88.4),
    ("hba1c", "HbA1c", r"hb\s*a1c", "%", "%", 1.0),
    ("albumin", "Albumin", r"\balbumin\b", "g/dL", "g/L", 10.0),
    ("potassium", "Potassium", r"\bpotassium\b", "mEq/L", "mmol/L", 1.0),
    ("egfr", "eGFR", r"e\s*g\s*f\s*r", "mL/min/1.73m2", "mL/min/1.73m2", 1.0),
]
_PARSE_KEYS = [a[0] for a in _PARSE_ANALYTES]


def _extract_fields_from_markdown(
    markdown: str,
) -> tuple[dict[str, Any], list[schemas.UnitConversion]]:
    """Regex extraction of analyte rows from parsed-slip markdown.

    The parse-v5.0 output inlines tables as HTML (``<td>`` cells), so the
    separators between label, value and unit are tag characters, not
    whitespace; regexes therefore allow short non-digit runs between them.
    ``parsed_fields`` carries every recognized analyte with its ORIGINAL unit
    ("77 mg/dL"); not-found fields are included as None. ``unit_conversions``
    applies the India->Canada bridge to every recognized value, rounded to
    2 decimals. Later rules never re-capture a span an earlier rule claimed.
    """

    fields: dict[str, Any] = {key: None for key in _PARSE_KEYS}
    conversions: list[schemas.UnitConversion] = []
    if not markdown:
        return fields, conversions
    flat = re.sub(r"\s+", " ", markdown)
    claimed: list[tuple[int, int]] = []
    for key, label, pattern, src_unit, si_unit, factor in _PARSE_ANALYTES:
        m = re.search(
            rf"{pattern}[^0-9]{{0,80}}?(\d+(?:\.\d+)?)[^0-9]{{0,40}}{re.escape(src_unit)}",
            flat, flags=re.IGNORECASE,
        )
        if not m:
            continue
        span = (m.start(), m.end())
        if any(s < span[1] and span[0] < e for s, e in claimed):
            continue  # an earlier, more specific rule owns this text
        claimed.append(span)
        raw = float(m.group(1))
        si = round(raw * factor, 2)
        fields[key] = f"{m.group(1)} {src_unit}"
        conversions.append(schemas.UnitConversion(
            parameter=label,
            original_value=raw,
            original_unit=src_unit,
            converted_value=si,
            converted_unit=si_unit,
        ))
    return fields, conversions


def _slip_rows(
    fields: dict[str, Any], conversions: list[schemas.UnitConversion],
) -> list[dict[str, Any]]:
    """Presentation rows for the frontend ParsedSlip.fields shape."""

    rows: list[dict[str, Any]] = []
    conv_by_param = {c.parameter: c for c in conversions}
    rule_by_key = {a[0]: a for a in _PARSE_ANALYTES}
    for key in _PARSE_KEYS:
        if fields.get(key) is None:
            continue
        _, label, _pattern, src_unit, si_unit, _factor = rule_by_key[key]
        conv = conv_by_param.get(label)
        if conv is None:
            rows.append({
                "analyte": label,
                "value_raw": fields[key],
                "unit_raw": src_unit,
                "value_si": fields[key],
                "unit_si": si_unit,
                "conversion": "unit unchanged",
            })
            continue
        flag = None
        if key in ("random_blood_glucose",):
            flag = ("critical" if conv.converted_value < 3.9
                    else "caution" if conv.converted_value < 4.5 else "stable")
        elif key == "creatinine":
            flag = "critical" if conv.original_value > 2.0 else "caution"
        elif key == "albumin":
            flag = "caution" if conv.converted_value < 35 else "stable"
        value_si = _fmt_si(conv.converted_value, conv.converted_unit)
        rows.append({
            "analyte": label,
            "value_raw": f"{conv.original_value:g}",
            "unit_raw": conv.original_unit,
            "value_si": value_si,
            "unit_si": conv.converted_unit,
            "conversion": (
                f"{conv.original_value:g} {conv.original_unit} × "
                f"{_pretty_factor(conv)} = {value_si} {conv.converted_unit}"
            ),
            **({"flag": flag} if flag else {}),
        })
    return rows


def _to_float(value: Any) -> float:
    try:
        return float(str(value).split()[0])
    except (ValueError, IndexError, TypeError):
        return float("nan")


def _pretty_factor(conv: schemas.UnitConversion) -> str:
    ratio = conv.converted_value / conv.original_value if conv.original_value else 1.0
    return f"{ratio:.4f}".rstrip("0").rstrip(".")


def _parsed_payload(markdown: str, parse_telemetry: list[schemas.CohereTelemetry] | None = None) -> dict[str, Any]:
    fields, conversions = _extract_fields_from_markdown(markdown)
    return {
        # frozen ParseDocumentResponse fields (parsed_fields: not-found -> None)
        "markdown_text": markdown,
        "parsed_fields": fields,
        "unit_conversions": [c.model_dump(mode="json") for c in conversions],
        "parse_model": os.environ.get("COHERE_PARSE_MODEL", "parse-v5.0"),
        "parse_telemetry": [t.model_dump(mode="json") for t in (parse_telemetry or [])],
        # presentation fields
        "source": "Sunrise Diagnostics (Mumbai) - synthetic sample",
        "patient_meta": "Mr. Rajesh Patel - 68/M",
        "fields": _slip_rows(fields, conversions),
    }


def _decode_b64_image(image_b64: str) -> bytes:
    """Decode base64 image data, with or without a data: prefix."""

    data = image_b64.strip()
    if data.startswith("data:"):
        # strip 'data:<mime>;base64,' (or a bare 'data:,')
        head, sep, payload = data.partition(",")
        if sep:
            data = payload
    return base64.b64decode(data, validate=False)


@app.post("/api/parse-document")
async def parse_document(
    request: Request,
    file: UploadFile | None = File(None),
    force_refresh: bool = Query(False),
) -> dict[str, Any]:
    """Accept BOTH multipart (UploadFile `file`) and JSON {'image_b64': str}."""

    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    image_bytes = b""
    if content_type.startswith("multipart/") or file is not None:
        upload = file
        if upload is None:
            form = await request.form()
            upload = form.get("file")
        if upload is None or getattr(upload, "filename", None) is None:
            raise HTTPException(status_code=422, detail="file field is required")
        image_bytes = await upload.read()
        if not image_bytes:
            raise HTTPException(status_code=422, detail="uploaded file is empty")
    else:
        try:
            payload = await request.json()
        except Exception as err:
            raise HTTPException(status_code=422, detail=f"invalid JSON body: {err}") from err
        if not isinstance(payload, dict) or not payload.get("image_b64"):
            raise HTTPException(status_code=422, detail="image_b64 is required in the JSON body")
        try:
            image_bytes = _decode_b64_image(str(payload["image_b64"]))
        except Exception as err:
            raise HTTPException(status_code=422, detail=f"invalid base64 image: {err}") from err
        if not image_bytes:
            raise HTTPException(status_code=422, detail="decoded image is empty")

    service = get_cohere_service()
    res = service.parse_document(image_bytes, force_refresh=force_refresh)
    if not res.markdown_text:
        # graceful degradation: schema-shaped 200, empty markdown + fields
        return _parsed_payload("", [res.telemetry])
    return _parsed_payload(res.markdown_text, [res.telemetry])


@app.post("/api/parse-sample-slip")
def parse_sample_slip(force_refresh: bool = Query(False)) -> dict[str, Any]:
    _ensure_demo_assets()
    if not LAB_SLIP_PATH.is_file():
        raise HTTPException(status_code=404, detail="sample slip asset missing")
    service = get_cohere_service()
    res = service.parse_document(LAB_SLIP_PATH.read_bytes(), force_refresh=force_refresh)
    if not res.markdown_text:
        return _parsed_payload("", [res.telemetry])
    return _parsed_payload(res.markdown_text, [res.telemetry])


# ---------------------------------------------------------------------------
# Live 3-page PDF intake (Act 0)
# Diabetes Challenge.pdf pp. 5-7 -> parse-v5.0 -> Canadian SI features ->
# Stage 1 score. The response is the pinned IntakeAdmissionPdfResponse
# contract (app/frontend/src/types.ts IntakePipelineResult).
# ---------------------------------------------------------------------------

_INTAKE_SOURCE_TITLE = "Diabetes Challenge.pdf · pp. 5–7 (Mrs. Gupta)"

_INTAKE_PAGE_LABELS: dict[int, str] = {
    5: "HPI & Meds",
    6: "Vitals & Labs",
    7: "HbA1c & Plan",
}

# Verbatim pp. 5-7 text as markdown: the deterministic fallback when
# parse-v5.0 is unreachable (no CO_API_KEY / no network). Zero-PHI challenge
# document, so nothing here is patient data.
_INTAKE_FALLBACK_MARKDOWN: dict[int, str] = {
    5: """\
# Hospital Admission Note
**Patient:** Mrs. Gupta · 72 years
**Admission diagnosis:** Acute decompensated heart failure

## History of Presenting Illness
Mrs. Gupta is a 72-year-old woman presenting with a 1-week history of progressive dyspnea,
bilateral lower extremity edema, three-pillow orthopnea, and paroxysmal nocturnal dyspnea.
She reports a 4 kg weight gain over the past 2 weeks. She denies chest pain, palpitations,
fever, or infectious symptoms. Her oral intake has been reduced over the past 3 days, but she
has continued taking all her usual medications.

## Past Medical History
- Hypertension
- Type 2 diabetes mellitus
- Dyslipidemia
- Chronic kidney disease
- Bilateral knee osteoarthritis

## Home Medications
| Medication | Dose and frequency |
| --- | --- |
| Ramipril | 10 mg PO daily |
| Amlodipine | 5 mg PO daily |
| Hydrochlorothiazide | 25 mg PO daily |
| Metformin | 500 mg PO BID |
| Insulin Glargine | 16 units SC daily |
| Empagliflozin | 10 mg PO daily |
| Linagliptin | 5 mg PO daily |
| Atorvastatin | 40 mg PO nightly |
| Acetaminophen | 1,000 mg PO TID PRN |
| Vitamin D3 | 25 µg PO daily |

**Allergies:** No known drug allergies.
**Social history:** Lives with her husband. Independent in activities of daily living.
Occasionally uses a cane. No tobacco or alcohol use.""",
    6: """\
# Initial Vital Signs
| Parameter | Value |
| --- | --- |
| Blood pressure | 158/86 mmHg |
| Heart rate | 96 beats/min |
| Respiratory rate | 24 breaths/min |
| Temperature | 36.7 °C |
| SpO₂ | 89% on room air |
| SpO₂ on 2 L/min oxygen | 95% |
| Weight | 78.4 kg |

## Physical Examination
Alert and oriented, with mildly increased work of breathing. JVP elevated 6 cm above the
sternal angle. Regular heart rhythm with an audible S3. Bilateral inspiratory crackles to the
mid-lung fields. Abdomen soft and non-tender. Bilateral 2+ pitting edema to the knees.

## Initial Laboratory Results
| Investigation | Result |
| --- | --- |
| Hemoglobin | 108 g/L |
| White blood cell count | 8.7 × 10⁹/L |
| Platelet count | 248 × 10⁹/L |
| Sodium | 134 mmol/L |
| Potassium | 4.9 mmol/L |
| Chloride | 102 mmol/L |
| Bicarbonate | 21 mmol/L |
| Creatinine | 234 µmol/L |
| Estimated GFR | 19 mL/min/1.73 m² |
| Random blood glucose | 4.3 mmol/L |
| Magnesium | 0.78 mmol/L |
| Calcium | 2.23 mmol/L |
| Albumin | 35 g/L |""",
    7: """\
# Initial Laboratory Results (continued)
| Investigation | Result |
| --- | --- |
| ALT | 28 U/L |
| High-sensitivity troponin | 42 ng/L |
| NT-proBNP | 4,850 ng/L |
| Hemoglobin A1c | 0.067 |

## Assessment and Plan
72-year-old woman presenting with acute decompensated heart failure and acute kidney injury on
chronic kidney disease. She will be admitted to hospital and treated with furosemide 40 mg IV,
supplemental oxygen, fluid and sodium restriction, daily weights, strict intake and output, and
echocardiogram.""",
}

_INTAKE_ALLOWED_UPLOADS = {".pdf", ".png", ".jpg", ".jpeg"}
_INTAKE_IMAGE_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
_INTAKE_MAX_PAGES = 3


def _truthy(value: Any) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def _intake_flatten(markdown: str) -> str:
    """Strip HTML table tags (parse-v5.0 inlines ``<td>`` cells) and collapse whitespace."""

    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", markdown or "")).strip()


def _intake_note_updates(markdown: str) -> tuple[dict[str, Any], set[str]]:
    """Deterministic SI extraction from the parsed note (works fully offline).

    Every value is read out of the *parsed markdown*, never hardcoded, so the
    Stage 1 score moves when a judge uploads a different note. Regexes tolerate
    parse-v5.0's HTML table separators (``<td>``) between label and value.
    """

    flat = _intake_flatten(markdown)
    updates: dict[str, Any] = {}
    found: set[str] = set()

    def grab(key: str, pattern: str, transform=None) -> None:
        match = re.search(pattern, flat, flags=re.IGNORECASE)
        if not match:
            return
        try:
            value = float(match.group(1).replace(",", ""))
        except (TypeError, ValueError):
            return
        updates[key] = transform(value) if transform is not None else value
        found.add(key)

    grab("admission_glucose_mmol",
         r"(?:random\s+(?:blood\s+)?glucose|admission\s+glucose|\bglucose\b)"
         r"[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*mmol/L")
    grab("creatinine_umol",
         r"\bcreatinine\b[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*(?:µmol|umol|μmol)/L")
    grab("egfr_ml_min",
         r"(?:estimated\s+gfr|e\s*g\s*f\s*r)[^0-9]{0,40}?(\d+(?:\.\d+)?)")
    grab("hba1c_pct",
         r"(?:hemoglobin\s+a1c|hb\s*a1c)[^0-9]{0,40}?(\d+(?:\.\d+)?)",
         transform=lambda v: round(v * 100.0, 2) if v < 0.2 else v)
    grab("albumin_g_l", r"\balbumin\b[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*g/L")
    grab("hemoglobin_g_l", r"\bhemoglobin\b(?!\s*a1c)[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*g/L")
    grab("sodium_mmol", r"\bsodium\b[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*mmol/L")
    grab("potassium_mmol", r"\bpotassium\b[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*mmol/L")
    grab("chloride_mmol", r"\bchloride\b[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*mmol/L")
    grab("bicarbonate_mmol", r"\bbicarbonate\b[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*mmol/L")
    grab("nt_probnp_ng_l", r"nt[-\s]?pro\s*bnp[^0-9]{0,40}?([\d,]+(?:\.\d+)?)\s*ng/L")
    grab("weight_kg", r"\bweight\b[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*kg")
    grab("age_years", r"(\d{2,3})[-\s]year[-\s]old")
    grab("insulin_glargine_units", r"glargine[^0-9]{0,40}?(\d+(?:\.\d+)?)\s*(?:units?|U)\b")
    grab("po_intake_reduced_days",
         r"(?:reduced|poor)[^.]{0,80}?(?:past|for)\s+(\d+)\s+days?")

    if re.search(r"poor\s+(?:oral\s+)?(?:intake|po)|(?:intake|po)\s+(?:has\s+been\s+)?reduced|"
                 r"reduced\s+(?:oral\s+)?intake", flat, re.IGNORECASE):
        updates["poor_po_intake"] = True
        found.add("poor_po_intake")
    for key, pattern in (
        ("home_metformin", r"\bmetformin\b"),
        ("home_sglt2i", r"\bempagliflozin\b|\bdapagliflozin\b|\bsglt2\b"),
        ("home_dpp4i", r"\blinagliptin\b|\bsitagliptin\b|\bdpp-?4\b"),
        ("home_sulfonylurea", r"\bglimepiride\b|\bgliclazide\b|\bglyburide\b|\bsulfonylurea\b"),
        ("heart_failure_admission", r"heart\s+failure"),
        ("on_loop_diuretic_iv", r"\bfurosemide\b|\blasix\b"),
    ):
        if re.search(pattern, flat, re.IGNORECASE):
            updates[key] = True
            found.add(key)
    if re.search(r"\bwoman\b|\bfemale\b", flat, re.IGNORECASE):
        updates["sex"] = "F"
        found.add("sex")
    elif re.search(r"\bmale\b|\bman\b", flat, re.IGNORECASE):
        updates["sex"] = "M"
        found.add("sex")
    return updates, found


def _intake_features(markdown: str, *, llm_fill: bool = False) -> tuple[PatientFeatures, set[str]]:
    """Build Mrs. Gupta's SI feature vector from parsed markdown.

    The synthetic ``mrs-gupta`` case is the schema anchor (it is the same
    challenge case), deterministic regex values from the parsed note override
    it, and — for arbitrary uploads only — the LLM extraction helper fills any
    field the regexes could not read.
    """

    base = get_case("mrs-gupta").features
    updates, found = _intake_note_updates(markdown)
    data = base.model_dump()
    data.update(updates)

    llm_updates: dict[str, Any] = {}
    if llm_fill and markdown.strip():
        try:
            extracted = _extract_features_from_note(markdown)
        except Exception:  # never let Stage 2 extraction break the intake
            extracted = {}
        for key, value in extracted.items():
            if key in PatientFeatures.model_fields and value is not None and key not in found:
                llm_updates[key] = value

    if llm_updates:
        data.update(llm_updates)
        try:
            features = PatientFeatures(**data)
        except Exception:
            # LLM value rejected by the schema: keep deterministic values only.
            data.update({k: v for k, v in base.model_dump().items() if k in llm_updates})
            try:
                features = PatientFeatures(**data)
            except Exception:
                features = base
        else:
            found |= set(llm_updates)
    else:
        try:
            features = PatientFeatures(**data)
        except Exception:
            features = base
    return features, found


def _intake_highlights(
    slot: int, features: PatientFeatures, shr_value: float, eag_mmol: float,
) -> list[str]:
    """Three deterministic highlight lines for page ``slot`` (0-based position)."""

    glucose = features.admission_glucose_mmol
    if slot == 0:
        if features.poor_po_intake:
            days = features.po_intake_reduced_days
            lines = [f"Poor PO intake ×{days:g}d" if days else "Poor PO intake documented"]
        else:
            lines = ["Oral intake preserved"]
        if features.insulin_glargine_units > 0:
            lines.append(
                f"Glargine {features.insulin_glargine_units:g} U daily — continued up to admission"
            )
        meds = []
        if features.home_metformin:
            meds.append("Metformin 500 BID")
        if features.home_sglt2i:
            meds.append("Empagliflozin 10 mg")
        if features.home_dpp4i:
            meds.append("Linagliptin 5 mg")
        if features.home_sulfonylurea:
            meds.append("Sulfonylurea on board")
        if meds:
            lines.append(" · ".join(meds))
        return lines[:3]
    if slot == 1:
        return [
            f"Glucose {glucose:.1f} mmol/L — at the hypo line already" if glucose < 4.5
            else f"Glucose {glucose:.1f} mmol/L",
            f"Cr {features.creatinine_umol:.0f} µmol/L · eGFR {features.egfr_ml_min:g}",
            f"Na {features.sodium_mmol:g} · K {features.potassium_mmol:g}"
            + (f" · HCO₃ {features.bicarbonate_mmol:g}" if features.bicarbonate_mmol else ""),
        ]
    return [
        f"HbA1c {features.hba1c_pct:.1f}% → eAG {eag_mmol:.1f} mmol/L",
        f"SHR {shr_value:.2f} — relative hypoglycemia" if shr_value < 0.67
        else f"SHR {shr_value:.2f}",
        "Plan: sick-day review · insulin re-titration",
    ]


def _intake_groups(
    features: PatientFeatures, shr_value: float, eag_mmol: float,
) -> list[dict[str, Any]]:
    """The three pinned clinical groups with SI values and page provenance."""

    glucose = features.admission_glucose_mmol
    creatinine = features.creatinine_umol
    egfr = features.egfr_ml_min
    days = features.po_intake_reduced_days
    ntprobnp = features.nt_probnp_ng_l

    if features.poor_po_intake:
        intake_value = f"Poor PO ×{days:g}d" if days else "Poor PO"
    else:
        intake_value = "Normal PO"

    glycemic = [
        {"label": "Admission glucose", "value": f"{glucose:.1f} mmol/L", "page": 6,
         "flag": "danger" if glucose < 4.5 else "neutral"},
        {"label": f"HbA1c {features.hba1c_pct:.1f}% → eAG",
         "value": f"{eag_mmol:.1f} mmol/L", "page": 7, "flag": "neutral"},
        {"label": "Stress Hyperglycemia Ratio", "value": f"{shr_value:.2f}", "page": 7,
         "flag": "danger" if shr_value < 0.67 else ("teal" if shr_value <= 1.2 else "neutral")},
    ]
    renal = [
        {"label": "Creatinine", "value": f"{creatinine:.0f} µmol/L", "page": 6,
         "flag": "danger" if creatinine > 176 else "neutral"},
        {"label": "eGFR", "value": f"{egfr:g} mL/min/1.73m²", "page": 6,
         "flag": "danger" if egfr < 30 else ("teal" if egfr < 60 else "neutral")},
        {"label": "Oral intake", "value": intake_value, "page": 5,
         "flag": "danger" if features.poor_po_intake else "neutral"},
        {"label": "Diuresis",
         "value": (f"IV Furosemide 40 mg · BNP {ntprobnp:,.0f}" if ntprobnp
                   else "IV Furosemide 40 mg"),
         "page": 7, "flag": "teal"},
    ]
    meds: list[dict[str, Any]] = []
    if features.insulin_glargine_units > 0:
        meds.append({"label": "Insulin glargine",
                     "value": f"{features.insulin_glargine_units:g} U daily", "page": 5,
                     "flag": "danger"})
    if features.home_metformin:
        meds.append({"label": "Metformin", "value": "500 mg BID", "page": 5,
                     "flag": "danger" if egfr < 30 else "teal"})
    if features.home_sglt2i:
        meds.append({"label": "Empagliflozin", "value": "10 mg daily", "page": 5,
                     "flag": "danger" if features.poor_po_intake else "teal"})
    if features.home_dpp4i:
        meds.append({"label": "Linagliptin", "value": "5 mg daily", "page": 5, "flag": "teal"})
    if features.home_sulfonylurea:
        meds.append({"label": "Sulfonylurea", "value": "on board at admission", "page": 5,
                     "flag": "danger"})
    if not meds:
        meds.append({"label": "Glucose-lowering agents", "value": "none on board", "page": 5,
                     "flag": "neutral"})

    return [
        {"group": "Glycemic Trap", "items": glycemic},
        {"group": "Renal & Intake Stress", "items": renal},
        {"group": "Active Diabetes Meds", "items": meds},
    ]


def _intake_mode(telemetry: list[schemas.CohereTelemetry], fallback_used: bool) -> str:
    """Honest liveness label: live (fresh parse) | cached (disk replay) | fallback."""

    if fallback_used:
        return "fallback"
    if any(t.success and not t.cache_hit for t in telemetry):
        return "live"
    if any(t.success for t in telemetry):
        return "cached"
    return "fallback"


def _render_pdf_pages(pdf_bytes: bytes, first_page: int = 1) -> tuple[list[bytes], str]:
    """Render up to 3 PDF pages to PNG at 150 dpi (``[]`` + reason on failure)."""

    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        return [], "pdftoppm is not installed"
    try:
        with tempfile.TemporaryDirectory(prefix="glycobridge-intake-") as tmp:
            pdf_path = Path(tmp) / "upload.pdf"
            pdf_path.write_bytes(pdf_bytes)
            prefix = Path(tmp) / "page"
            subprocess.run(
                [pdftoppm, "-png", "-r", "150",
                 "-f", str(first_page),
                 "-l", str(first_page + _INTAKE_MAX_PAGES - 1),
                 str(pdf_path), str(prefix)],
                check=True, capture_output=True, timeout=90,
            )
            renders = sorted(Path(tmp).glob("page-*.png"))
            return [render.read_bytes() for render in renders[:_INTAKE_MAX_PAGES]], "ok"
    except Exception as exc:  # missing binary, encrypted PDF, timeout: fall through
        return [], f"{type(exc).__name__}: {exc}"


def _pdf_text_pages(pdf_bytes: bytes, first_page: int = 1) -> list[str]:
    """Best-effort per-page text extraction with pypdf (fallback when rendering fails)."""

    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(pdf_bytes))
        start = max(first_page - 1, 0)
        return [(page.extract_text() or "") for page in reader.pages[start:start + _INTAKE_MAX_PAGES]]
    except Exception:
        return []


def _pdf_note_start_page(pdf_bytes: bytes) -> int:
    """1-based page where a hospital admission note starts (1 when undetectable).

    The bundled challenge PDF keeps Mrs. Gupta's note on pp. 5-7 behind four
    pages of instructions; uploading that same file should parse the note, not
    the cover pages. A line that is exactly an "Admission Note" heading wins;
    prose mentions (the instructions quote the note on p. 2) are ignored.
    """

    heading = re.compile(
        r"^[ \t]*(?:hospital\s+)?admission\s+note[ \t]*$", re.IGNORECASE | re.MULTILINE
    )
    loose = re.compile(r"hospital\s+admission\s+note", re.IGNORECASE)
    try:
        from pypdf import PdfReader

        texts = [(page.extract_text() or "") for page in PdfReader(io.BytesIO(pdf_bytes)).pages[:20]]
    except Exception:
        return 1
    for pattern in (heading, loose):
        for index, text in enumerate(texts):
            if pattern.search(text):
                return index + 1
    return 1


def _data_uri(data: bytes, suffix: str) -> str:
    mime = _INTAKE_IMAGE_MIME.get(suffix, "image/png")
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")


def _finish_intake(
    *,
    started: float,
    source_title: str,
    pages_raw: list[dict[str, Any]],
    parse_telemetry: list[schemas.CohereTelemetry],
    document_ms: int,
    parse_ms: int,
    document_model: str,
    document_metric: str,
    llm_fill: bool,
    fallback_used: bool,
) -> dict[str, Any]:
    """Shared tail: SI extraction -> Stage 1 -> pinned Act 0 contract."""

    combined_markdown = "\n\n".join(
        page["markdown"].strip() for page in pages_raw if page["markdown"].strip()
    ).strip()

    extract_started = time.perf_counter()
    features, found = _intake_features(combined_markdown, llm_fill=llm_fill)
    extract_ms = int(round((time.perf_counter() - extract_started) * 1000))

    stage1_started = time.perf_counter()
    prediction = _stage1_predict(features, features.patient_id)
    stage1_ms = int(round((time.perf_counter() - stage1_started) * 1000))

    card = stage1_engine.active_model_card()
    shr_value = prediction.shr.value
    eag_mmol = prediction.shr.eag_mmol
    mode = _intake_mode(parse_telemetry, fallback_used)

    parse_metric = {"live": "OCR + tables", "cached": "cached markdown"}.get(
        mode, "verbatim fallback"
    )
    extract_model = COHERE_FAST_CHAT_MODEL if llm_fill else "deterministic SI extractor"
    pages = [
        {
            "page_number": page["page_number"],
            "label": page["label"],
            "image_url": page["image_url"],
            "markdown_snippet": re.sub(r"\s+", " ", page["markdown"]).strip()[:280],
            "highlights": _intake_highlights(slot, features, shr_value, eag_mmol),
        }
        for slot, page in enumerate(pages_raw)
    ]
    stages = [
        {"id": "document", "label": "Admission PDF", "model": document_model,
         "status": "done", "latency_ms": document_ms, "metric": document_metric},
        {"id": "parse", "label": "Cohere parse-v5.0",
         "model": os.environ.get("COHERE_PARSE_MODEL", "parse-v5.0"),
         "status": "done", "latency_ms": parse_ms, "metric": parse_metric},
        {"id": "extract", "label": "SI Feature Vector", "model": extract_model,
         "status": "done", "latency_ms": extract_ms,
         "metric": f"{len(found)} features · SHR {shr_value:.2f}"},
        {"id": "stage1", "label": "Stage 1 ML Engine", "model": card["artifact_path"],
         "status": "done", "latency_ms": stage1_ms,
         "metric": f"{prediction.probability_72h * 100:.1f}% · Zero-PHI weights"},
    ]

    response = schemas.IntakeAdmissionPdfResponse(
        source_title=source_title,
        mode=mode,
        total_latency_ms=int(round((time.perf_counter() - started) * 1000)),
        pages=[schemas.IntakePdfPage(**page) for page in pages],
        stages=[schemas.IntakePipelineStage(**stage) for stage in stages],
        extracted_groups=[
            schemas.IntakeFeatureGroup(**group)
            for group in _intake_groups(features, shr_value, eag_mmol)
        ],
        combined_markdown=combined_markdown,
        stage1_model=schemas.IntakeStage1Model(
            active_name=card["active_name"],
            artifact_path=card["artifact_path"],
            cv_auroc=card["cv_auroc"],
            test_auroc=card["test_auroc"],
            test_r2=card["test_r2"],
            test_eavg=card["test_eavg"],
            test_slope=card["test_slope"],
            swap_ready=card["swap_ready_label"]
            or ("drop-in ready" if card["swap_ready"] else "locked"),
        ),
        stage1_result=schemas.IntakeStage1Result(
            probability_72h=prediction.probability_72h,
            conformal_interval_90=prediction.conformal_interval_90,
            peak_risk_window=prediction.peak_risk_window,
            severity=_SEVERITY_BAND.get(prediction.risk_band, "info"),
        ),
    )
    return response.model_dump(mode="json")


def _intake_from_preset(*, force_live: bool, started: float) -> dict[str, Any]:
    """Preset replay: the 3 bundled page PNGs -> parse-v5.0 -> Stage 1."""

    document_started = time.perf_counter()
    pages_raw: list[dict[str, Any]] = []
    for page_number in INTAKE_PAGE_NUMBERS:
        name = INTAKE_PAGE_ASSETS[page_number]
        path = ASSETS_DIR / name
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"intake page asset missing: {name}")
        pages_raw.append({
            "page_number": page_number,
            "label": _INTAKE_PAGE_LABELS.get(page_number, f"Page {page_number}"),
            "image_url": f"/api/assets/{name}",
            "bytes": path.read_bytes(),
        })
    document_ms = int(round((time.perf_counter() - document_started) * 1000))

    service = get_cohere_service()
    parse_started = time.perf_counter()
    telemetry: list[schemas.CohereTelemetry] = []
    fallback_used = False
    for page in pages_raw:
        res = service.parse_document(page.pop("bytes"), force_refresh=force_live)
        telemetry.append(res.telemetry)
        markdown = res.markdown_text.strip()
        if not markdown:
            fallback_used = True
            markdown = _INTAKE_FALLBACK_MARKDOWN[page["page_number"]]
        page["markdown"] = markdown
    parse_ms = int(round((time.perf_counter() - parse_started) * 1000))

    return _finish_intake(
        started=started,
        source_title=_INTAKE_SOURCE_TITLE,
        pages_raw=pages_raw,
        parse_telemetry=telemetry,
        document_ms=document_ms,
        parse_ms=parse_ms,
        document_model="document-ingest",
        document_metric=f"pp. {INTAKE_PAGE_NUMBERS[0]}–{INTAKE_PAGE_NUMBERS[-1]} · "
                        f"{len(pages_raw)} pages",
        llm_fill=False,
        fallback_used=fallback_used,
    )


def _intake_from_upload(
    *, data: bytes, filename: str, force_live: bool, started: float,
) -> dict[str, Any]:
    """Upload path: PDF (pdftoppm -> pypdf) or a single image -> parse-v5.0."""

    suffix = Path(filename).suffix.lower()
    if suffix not in _INTAKE_ALLOWED_UPLOADS:
        raise HTTPException(
            status_code=422,
            detail=f"unsupported file type '{suffix or 'unknown'}' (use .pdf, .png, .jpg, .jpeg)",
        )

    document_started = time.perf_counter()
    page_images: list[bytes] = []
    text_pages: list[str] = []
    first_page = 1
    if suffix == ".pdf":
        first_page = _pdf_note_start_page(data)
        text_pages = _pdf_text_pages(data, first_page=first_page)
        page_images, render_note = _render_pdf_pages(data, first_page=first_page)
        document_model = "pdftoppm -r 150" if page_images else "pypdf text"
        if not page_images and not any(text.strip() for text in text_pages):
            raise HTTPException(
                status_code=422,
                detail=f"could not read the uploaded PDF ({render_note})",
            )
    else:
        page_images = [data]
        document_model = "image-upload"
    document_ms = int(round((time.perf_counter() - document_started) * 1000))

    service = get_cohere_service()
    parse_started = time.perf_counter()
    telemetry: list[schemas.CohereTelemetry] = []
    pages_raw: list[dict[str, Any]] = []
    fallback_used = False
    for index in range(min(len(page_images), _INTAKE_MAX_PAGES)):
        res = service.parse_document(page_images[index], force_refresh=force_live)
        telemetry.append(res.telemetry)
        markdown = res.markdown_text.strip()
        if not markdown:
            fallback_used = True
            markdown = text_pages[index].strip() if index < len(text_pages) else ""
        page_number = first_page + index
        pages_raw.append({
            "page_number": page_number,
            "label": _INTAKE_PAGE_LABELS.get(page_number, f"Page {page_number}"),
            "image_url": _data_uri(page_images[index], suffix),
            "markdown": markdown,
        })
    if not pages_raw:
        # Text-only PDF: no page renders, so the parsed text IS the document.
        fallback_used = True
        pages_raw = [
            {
                "page_number": first_page + index,
                "label": _INTAKE_PAGE_LABELS.get(first_page + index, f"Page {first_page + index}"),
                "image_url": "",
                "markdown": text.strip(),
            }
            for index, text in enumerate(text_pages[:_INTAKE_MAX_PAGES])
            if text.strip()
        ]
    parse_ms = int(round((time.perf_counter() - parse_started) * 1000))

    page_count = len(pages_raw)
    if first_page > 1 and page_count > 1:
        document_metric = f"pp. {first_page}–{first_page + page_count - 1} · {page_count} pages"
    else:
        document_metric = f"{page_count} page{'s' if page_count != 1 else ''}"

    return _finish_intake(
        started=started,
        source_title=f"{filename} · {page_count} page{'s' if page_count != 1 else ''}",
        pages_raw=pages_raw,
        parse_telemetry=telemetry,
        document_ms=document_ms,
        parse_ms=parse_ms,
        document_model=document_model,
        document_metric=document_metric,
        llm_fill=True,
        fallback_used=fallback_used,
    )


@app.post("/api/intake-admission-pdf")
async def intake_admission_pdf(
    request: Request,
    file: UploadFile | None = File(None),
) -> dict[str, Any]:
    """Act 0 live intake: JSON preset replay OR multipart PDF/image upload.

    JSON body: ``{"preset": "mrs_gupta_pdf", "force_live": false}``.
    Multipart: ``file`` (.pdf/.png/.jpg/.jpeg) + optional ``force_live``.
    """

    started = time.perf_counter()
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    preset = "mrs_gupta_pdf"
    force_live = False
    upload_bytes: bytes | None = None
    upload_name = ""

    if content_type.startswith("multipart/") or file is not None:
        form = await request.form()
        upload = file or form.get("file")
        force_live = _truthy(form.get("force_live"))
        if upload is None or getattr(upload, "filename", None) is None:
            raise HTTPException(status_code=422, detail="file field is required")
        upload_name = str(upload.filename)
        upload_bytes = await upload.read()
        if not upload_bytes:
            raise HTTPException(status_code=422, detail="uploaded file is empty")
    else:
        try:
            payload = await request.json()
        except Exception as err:
            raise HTTPException(status_code=422, detail=f"invalid JSON body: {err}") from err
        if payload is None:
            payload = {}
        if not isinstance(payload, dict):
            raise HTTPException(status_code=422, detail="JSON body must be an object")
        try:
            body = schemas.IntakeAdmissionPdfRequest.model_validate(payload)
        except ValidationError as err:
            raise HTTPException(status_code=422, detail=json.loads(err.json())) from err
        preset = body.preset
        force_live = body.force_live

    if upload_bytes is not None:
        return _intake_from_upload(
            data=upload_bytes, filename=upload_name, force_live=force_live, started=started
        )
    if preset != "mrs_gupta_pdf":
        raise HTTPException(
            status_code=422,
            detail=f"unknown preset '{preset}' (available: mrs_gupta_pdf)",
        )
    return _intake_from_preset(force_live=force_live, started=started)


# ---------------------------------------------------------------------------
# Stage 1 hot-swap (Noel drop-in): re-read the weights artifact without a restart
# ---------------------------------------------------------------------------


@app.post("/api/stage1-reload")
def stage1_reload() -> dict[str, Any]:
    """Reload the active Stage 1 artifact from disk (hot-swap, no restart).

    Refreshes both slots: the GlucoGuard bundle (``glucoguard_model.json`` /
    ``GLUCOGUARD_MODEL_PATH``) and the legacy linear/ensemble artifact
    (``STAGE1_MODEL_PATH`` / ``models/stage1_model.json``).
    """

    stage1_engine.reload_exported_model()
    card = stage1_engine.active_model_card()
    return {
        "reloaded": True,
        **card,
    }


# ---------------------------------------------------------------------------
# Transcribe
# ---------------------------------------------------------------------------


def _wav_duration_s(audio_bytes: bytes) -> float | None:
    """Duration of a WAV clip in seconds when the bytes carry a valid header."""

    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            return round(wf.getnframes() / float(wf.getframerate()), 2)
    except Exception:
        return None


def _transcript_payload(
    text: str, language: str, duration_s: float | None = None,
    telemetry: list[schemas.CohereTelemetry] | None = None,
    sample_language: str | None = None,
) -> dict[str, Any]:
    model = COHERE_TRANSCRIBE_MODEL
    return {
        # frozen TranscribeResponse fields
        "text": text,
        "language": language,
        "duration_s": duration_s,
        "transcribe_model": model,
        # presentation fields
        "model": model,
        "duration_sec": duration_s,
        "transcribe_telemetry": [t.model_dump(mode="json") for t in (telemetry or [])],
        # honesty metadata for the bundled clip (always English)
        "sample_language": sample_language,
    }


@app.post("/api/transcribe-audio")
async def transcribe_audio(
    request: Request,
    file: UploadFile | None = File(None),
    language: str = Form("en"),
    force_refresh: bool = Query(False),
) -> dict[str, Any]:
    """Accept BOTH multipart (UploadFile `file` + `language` form field, default
    'en') and JSON {'audio_b64': str, 'language'?: str}."""

    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    audio_bytes = b""
    if content_type.startswith("multipart/") or file is not None:
        upload = file
        if upload is None:
            form = await request.form()
            upload = form.get("file")
            language = str(form.get("language") or language)
        if upload is None or getattr(upload, "filename", None) is None:
            raise HTTPException(status_code=422, detail="file field is required")
        audio_bytes = await upload.read()
        if not audio_bytes:
            raise HTTPException(status_code=422, detail="uploaded audio is empty")
    else:
        try:
            payload = await request.json()
        except Exception as err:
            raise HTTPException(status_code=422, detail=f"invalid JSON body: {err}") from err
        if not isinstance(payload, dict) or not payload.get("audio_b64"):
            raise HTTPException(status_code=422, detail="audio_b64 is required in the JSON body")
        try:
            audio_bytes = base64.b64decode(
                re.sub(r"^data:[^,]*,", "", str(payload["audio_b64"]).strip())
            )
        except Exception as err:
            raise HTTPException(status_code=422, detail=f"invalid base64 audio: {err}") from err
        if not audio_bytes:
            raise HTTPException(status_code=422, detail="decoded audio is empty")
        language = str(payload.get("language") or language)

    service = get_cohere_service()
    res = service.transcribe(audio_bytes, language=language, force_refresh=force_refresh)
    # graceful degradation: schema-shaped 200 with empty text, never a 5xx
    return _transcript_payload(res.text, language, _wav_duration_s(audio_bytes), [res.telemetry])


class TranscribeSampleBody(StrictRequestModel):
    language: str = "en"
    force_refresh: bool = False


@app.post("/api/transcribe-sample")
def transcribe_sample(body: TranscribeSampleBody | None = None) -> dict[str, Any]:
    _ensure_demo_assets()
    if not ROUNDING_WAV_PATH.is_file():
        raise HTTPException(status_code=404, detail="sample audio asset missing")
    lang = body.language if body else "en"
    service = get_cohere_service()
    res = service.transcribe(
        ROUNDING_WAV_PATH, language=lang, force_refresh=bool(body and body.force_refresh)
    )
    duration_s: float | None = None
    try:
        with wave.open(str(ROUNDING_WAV_PATH), "rb") as wf:
            duration_s = round(wf.getnframes() / float(wf.getframerate()), 2)
    except Exception:
        duration_s = None
    # graceful degradation: schema-shaped 200 with empty text, never a 5xx
    return _transcript_payload(
        res.text, lang, duration_s, [res.telemetry], sample_language="en"
    )


# ---------------------------------------------------------------------------
# Translate discharge (north-small-translate-1.0: hi / pa / gu / fr)
# ---------------------------------------------------------------------------

_LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "pa": "Punjabi", "gu": "Gujarati", "fr": "French"}

# Complete static localization of the deterministic discharge-card chrome for
# every supported language. The dynamic patient-specific strings (plain
# summary, patient line, each paused/keep instruction) are translated live by
# north-small-translate-1.0 in ONE batched numbered-lines call; the localized
# values here are both the English source scaffold and the offline fallback,
# so the card is never half-English even with Cohere unreachable.
_CARD_I18N: dict[str, dict[str, Any]] = {
    "en": {
        "title": "Your Diabetes Discharge Card",
        "patient_line_template": "{name} · {age}{sex} — Discharge Safety Card",
        "keep_meds_heading": "Medicines You Keep Taking",
        "paused_meds_heading": "Medications Paused in Hospital",
        "warning_heading": "Warning signs of low blood sugar (below 4.0 mmol/L)",
        "warning_items": [
            "Feeling shaky, sweaty, confused, dizzy or very hungry",
            "A finger-prick sugar under 4.0 mmol/L (70 mg/dL)",
            "Vomiting or unable to keep fluids down for more than half a day",
        ],
        "warning_sglt2": "Stomach pain, fast breathing or feeling very unwell while on empagliflozin (tell staff immediately)",
        "warning_severe": "SEVERE: unable to swallow or unresponsive — this is an emergency, call for help at once",
        "emergency_line": "Call 911 (Canada) or 108 (India) if you are confused, cannot swallow, or faint.",
        "when_to_seek_help": (
            "Treat a glucose below 4.0 mmol/L right away with 15 g of fast-acting carbohydrate "
            "(juice or glucose tablets), then recheck your sugar in 15 minutes and repeat once if "
            "it is still below 4.0 mmol/L. Call your care team for help if you have 2 episodes in "
            "one day, cannot keep fluids down, or feel confused or very unwell."
        ),
        "rescue_heading": "15 g fast-carb rescue — take ONE of these now",
        "rescue_note": "Take ONE of the fast-sugar options below, then recheck your sugar after 15 minutes. Repeat once if it is still under 4.0 mmol/L.",
        "rescue_items": [
            {"item": "Glucose tablets", "amount": "15 g (about 3 tablets)"},
            {"item": "Fruit juice", "amount": "120 mL (half a cup)"},
            {"item": "Sugar in water", "amount": "3 teaspoons in a glass"},
        ],
        "recheck_line": "Check your sugar before breakfast and before bed until your follow-up visit.",
        "footer_note": "This card is teaching material for the Suraksha demo — not a substitute for medical advice.",
        "med_names": {
            "metformin": "Metformin",
            "empagliflozin": "Empagliflozin",
            "sulfonylurea": "Glimepiride (sulfonylurea)",
            "glargine": "Insulin glargine",
            "linagliptin": "Linagliptin (DPP-4 inhibitor)",
        },
        "paused_instructions": {
            "metformin": "Paused while your kidneys are unwell. Do not restart until your doctor says so.",
            "empagliflozin": "Paused while you are not eating or drinking normally.",
            "sulfonylurea": "Paused: it can drop your sugar dangerously low while you are unwell.",
            "glargine": "Dose reduced while you eat less than usual; your team will tell you the new dose.",
        },
        "keep_instructions": {
            "linagliptin": "Continue at the same dose — it is safe with your kidneys and rarely causes low sugar alone.",
            "metformin": "Continue with meals — your kidney function is stable enough for the usual dose.",
        },
        "summary": {
            "intro": "While you are in hospital, your chance of a low blood sugar over the next 3 days is about {p}% ({band} risk) — higher than usual because you are unwell and eating less.",
            "bands": {"high": "high", "moderate": "moderate", "low": "low"},
            "changed_prefix": "While you were here, ",
            "changed": {
                "metformin": "metformin was paused because your kidneys are struggling",
                "empagliflozin": "empagliflozin was paused while you are not eating properly",
                "sulfonylurea": "your sulfonylurea tablet was paused because it can push your sugar too low",
                "glargine": "your long-acting insulin was reduced while you eat less than usual",
            },
            "changed_default": "your diabetes medicines were reviewed",
            "outro": "Nurses will check your finger-prick sugar every 4 hours and your team will review your medicines every day until you are eating normally again.",
        },
    },
    "hi": {
        "title": "आपका डायबिटीज़ डिस्चार्ज कार्ड",
        "patient_line_template": "{name} · {age}{sex} — सुरक्षा डिस्चार्ज कार्ड",
        "keep_meds_heading": "जो दवाइयाँ आप लेते रहेंगे",
        "paused_meds_heading": "अस्पताल में रोकी गई दवाइयाँ",
        "warning_heading": "कम रक्त शुगर (4.0 mmol/L से कम) के लक्षण",
        "warning_items": [
            "कंपन, पसीना, भ्रम, चक्कर या बहुत तेज़ भूख लगना",
            "उंगली की जाँच में शुगर 4.0 mmol/L (70 mg/dL) से कम होना",
            "उल्टी होना या आधे दिन से ज़्यादा तरल पदार्थ न पी पाना",
        ],
        "warning_sglt2": "एम्पाग्लिफ्लोज़िन लेते समय पेट दर्द, तेज़ साँस या बहुत अस्वस्थ महसूस होना (तुरंत स्टाफ़ को बताएँ)",
        "warning_severe": "गंभीर: निगलने में असमर्थ या बेहोश जैसी स्थिति — यह आपातकाल है, तुरंत मदद बुलाएँ",
        "emergency_line": "अगर आप भ्रमित हों, निगल न पाएँ या बेहोश हो जाएँ, तो 911 (कनाडा) या 108 (भारत) पर कॉल करें।",
        "when_to_seek_help": (
            "4.0 mmol/L से कम शुगर को तुरंत 15 ग्राम तेज़ कार्बोहाइड्रेट (जूस या ग्लूकोज़ की गोलियाँ) "
            "से ठीक करें, फिर 15 मिनट बाद शुगर दोबारा जाँचें और अगर अभी भी 4.0 mmol/L से कम हो तो एक बार "
            "दोहराएँ। अगर एक दिन में दो बार ऐसा हो, तरल पदार्थ न पी पाएँ, या भ्रमित या बहुत अस्वस्थ महसूस "
            "करें, तो अपनी देखभाल टीम को मदद के लिए बुलाएँ।"
        ),
        "rescue_heading": "15 ग्राम तेज़ चीनी — अभी कोई एक लें",
        "rescue_note": "नीचे दिए विकल्पों में से कोई एक तेज़ शुगर वाला विकल्प लें, फिर 15 मिनट बाद अपनी शुगर दोबारा जाँचें। अगर अभी भी 4.0 mmol/L से कम हो तो एक बार दोहराएँ।",
        "rescue_items": [
            {"item": "ग्लूकोज़ की गोलियाँ", "amount": "15 ग्राम (लगभग 3 गोलियाँ)"},
            {"item": "फलों का जूस", "amount": "120 mL (आधा कप)"},
            {"item": "पानी में चीनी", "amount": "एक गिलास में 3 चम्मच"},
        ],
        "recheck_line": "अगली जाँच तक सुबह नाश्ते से पहले और रात में सोने से पहले अपनी शुगर जाँचें।",
        "footer_note": "यह कार्ड Suraksha डेमो के लिए शिक्षण सामग्री है — चिकित्सकीय सलाह का विकल्प नहीं।",
        "med_names": {
            "metformin": "मेटफॉर्मिन",
            "empagliflozin": "एम्पाग्लिफ्लोज़िन",
            "sulfonylurea": "ग्लिमेपिराइड (सल्फोनिलयूरिया)",
            "glargine": "इंसुलिन ग्लार्जिन",
            "linagliptin": "लिनाग्लिप्टिन (DPP-4 इनहिबिटर)",
        },
        "paused_instructions": {
            "metformin": "जब तक आपकी किडनी ठीक नहीं होती, यह दवा रोकी गई है। डॉक्टर के कहने तक इसे दोबारा शुरू न करें।",
            "empagliflozin": "जब तक आप सामान्य रूप से खाना-पीना शुरू न करें, यह दवा रोकी गई है।",
            "sulfonylurea": "यह दवा रोकी गई है: अस्वस्थता में यह आपकी शुगर खतरनाक रूप से कम कर सकती है।",
            "glargine": "आपके सामान्य से कम खाने के कारण खुराक कम की गई है; नई खुराक आपकी टीम बताएगी।",
        },
        "keep_instructions": {
            "linagliptin": "इसी खुराक पर जारी रखें — यह किडनी के लिए सुरक्षित है और अकेले शुगर कम नहीं करती।",
            "metformin": "भोजन के साथ जारी रखें — आपकी किडनी सामान्य खुराक के लिए पर्याप्त स्थिर है।",
        },
        "summary": {
            "intro": "अस्पताल में रहते हुए, अगले 3 दिनों में आपकी शुगर कम होने की संभावना लगभग {p}% है ({band} जोखिम) — यह सामान्य से ज़्यादा है क्योंकि आप अस्वस्थ हैं और कम खा रहे हैं।",
            "bands": {"high": "उच्च", "moderate": "मध्यम", "low": "कम"},
            "changed_prefix": "यहाँ रहते हुए, ",
            "changed": {
                "metformin": "मेटफॉर्मिन रोक दी गई क्योंकि आपकी किडनी कमज़ोर है",
                "empagliflozin": "एम्पाग्लिफ्लोज़िन रोक दी गई क्योंकि आप ठीक से नहीं खा रहे",
                "sulfonylurea": "आपकी सल्फोनिलयूरिया गोली रोक दी गई क्योंकि यह शुगर बहुत कम कर सकती है",
                "glargine": "आपका लंबे समय तक काम करने वाला इंसुलिन कम किया गया क्योंकि आप सामान्य से कम खा रहे हैं",
            },
            "changed_default": "आपकी मधुमेह की दवाइयों की समीक्षा की गई",
            "outro": "नर्सें हर 4 घंटे में आपकी उंगली से शुगर जाँचेंगी और आपकी टीम हर दिन आपकी दवाइयों की समीक्षा करेगी, जब तक आप सामान्य रूप से खाने न लगें।",
        },
    },
    "pa": {
        "title": "ਤੁਹਾਡਾ ਸ਼ੂਗਰ ਡਿਸਚਾਰਜ ਕਾਰਡ",
        "patient_line_template": "{name} · {age}{sex} — ਸੁਰੱਖਿਆ ਡਿਸਚਾਰਜ ਕਾਰਡ",
        "keep_meds_heading": "ਜੋ ਦਵਾਈਆਂ ਤੁਸੀਂ ਲੈਂਦੇ ਰਹੋਗੇ",
        "paused_meds_heading": "ਹਸਪਤਾਲ ਵਿੱਚ ਰੋਕੀਆਂ ਦਵਾਈਆਂ",
        "warning_heading": "ਖੂਨ ਵਿੱਚ ਸ਼ੱਕਰ ਘੱਟ (4.0 mmol/L ਤੋਂ ਘੱਟ) ਦੇ ਲੱਛਣ",
        "warning_items": [
            "ਕੰਬਣੀ, ਪਸੀਨਾ, ਉਲਝਣ, ਚੱਕਰ ਜਾਂ ਬਹੁਤ ਜ਼ਿਆਦਾ ਭੁੱਖ ਲੱਗਣਾ",
            "ਉਂਗਲੀ ਦੀ ਜਾਂਚ ਵਿੱਚ ਸ਼ੱਕਰ 4.0 mmol/L (70 mg/dL) ਤੋਂ ਘੱਟ ਹੋਣਾ",
            "ਕੈ ਜਾਂ ਅੱਧੇ ਦਿਨ ਤੋਂ ਵੱਧ ਤਰਲ ਪਦਾਰਥ ਨਾ ਪੀਣਾ",
        ],
        "warning_sglt2": "ਐਂਪਾਗਲਿਫਲੋਜ਼ਿਨ ਲੈਂਦਿਆਂ ਪੇਟ ਦਰਦ, ਤੇਜ਼ ਸਾਹ ਜਾਂ ਬਹੁਤ ਬਿਮਾਰ ਮਹਿਸੂਸ ਹੋਣਾ (ਤੁਰੰਤ ਸਟਾਫ਼ ਨੂੰ ਦੱਸੋ)",
        "warning_severe": "ਗੰਭੀਰ: ਨਿਗਲਣ ਵਿੱਚ ਅਸਮਰੱਥ ਜਾਂ ਬੇਹੋਸ਼ੀ ਵਰਗੀ ਹਾਲਤ — ਇਹ ਐਮਰਜੈਂਸੀ ਹੈ, ਤੁਰੰਤ ਮਦਦ ਬੁਲਾਓ",
        "emergency_line": "ਜੇ ਤੁਸੀਂ ਉਲਝਣ ਵਿੱਚ ਹੋ, ਨਿਗਲ ਨਹੀਂ ਸਕਦੇ ਜਾਂ ਬੇਹੋਸ਼ ਹੋ ਜਾਂਦੇ ਹੋ, ਤਾਂ 911 (ਕੈਨੇਡਾ) ਜਾਂ 108 (ਭਾਰਤ) ’ਤੇ ਕਾਲ ਕਰੋ।",
        "when_to_seek_help": (
            "4.0 mmol/L ਤੋਂ ਘੱਟ ਸ਼ੱਕਰ ਨੂੰ ਤੁਰੰਤ 15 ਗ੍ਰਾਮ ਤੇਜ਼ ਕਾਰਬੋਹਾਈਡਰੇਟ (ਜੂਸ ਜਾਂ ਗਲੂਕੋਜ਼ ਦੀਆਂ ਗੋਲੀਆਂ) "
            "ਨਾਲ ਠੀਕ ਕਰੋ, ਫਿਰ 15 ਮਿੰਟ ਬਾਅਦ ਸ਼ੱਕਰ ਦੁਬਾਰਾ ਜਾਂਚੋ ਅਤੇ ਜੇ ਅਜੇ ਵੀ 4.0 mmol/L ਤੋਂ ਘੱਟ ਹੈ ਤਾਂ ਇੱਕ ਵਾਰ "
            "ਦੁਹਰਾਓ। ਜੇ ਇੱਕ ਦਿਨ ਵਿੱਚ ਦੋ ਵਾਰ ਇੱਕੋ ਜਿਹਾ ਹੋਵੇ, ਤਰਲ ਪਦਾਰਥ ਨਾ ਪੀ ਸਕੋ, ਜਾਂ ਉਲਝਣ ਜਾਂ ਬਹੁਤ ਬਿਮਾਰ ਮਹਿਸੂਸ "
            "ਕਰੋ, ਤਾਂ ਆਪਣੀ ਦੇਖਭਾਲ ਟੀਮ ਨੂੰ ਮਦਦ ਲਈ ਬੁਲਾਓ।"
        ),
        "rescue_heading": "15 ਗ੍ਰਾਮ ਤੇਜ਼ ਖੰਡ — ਹੁਣੇ ਕੋਈ ਇੱਕ ਲਓ",
        "rescue_note": "ਹੇਠਾਂ ਦਿੱਤੇ ਵਿਕਲਪਾਂ ਵਿੱਚੋਂ ਕੋਈ ਇੱਕ ਤੇਜ਼ ਸ਼ੱਕਰ ਵਾਲਾ ਵਿਕਲਪ ਲਓ, ਫਿਰ 15 ਮਿੰਟ ਬਾਅਦ ਆਪਣੀ ਸ਼ੱਕਰ ਦੁਬਾਰਾ ਜਾਂਚੋ। ਜੇ ਅਜੇ ਵੀ 4.0 mmol/L ਤੋਂ ਘੱਟ ਹੈ ਤਾਂ ਇੱਕ ਵਾਰ ਦੁਹਰਾਓ।",
        "rescue_items": [
            {"item": "ਗਲੂਕੋਜ਼ ਦੀਆਂ ਗੋਲੀਆਂ", "amount": "15 ਗ੍ਰਾਮ (ਲਗਭਗ 3 ਗੋਲੀਆਂ)"},
            {"item": "ਫਲਾਂ ਦਾ ਜੂਸ", "amount": "120 mL (ਅੱਧਾ ਕੱਪ)"},
            {"item": "ਪਾਣੀ ਵਿੱਚ ਖੰਡ", "amount": "ਇੱਕ ਗਲਾਸ ਵਿੱਚ 3 ਚਮਚ"},
        ],
        "recheck_line": "ਅਗਲੀ ਜਾਂਚ ਤੱਕ ਸਵੇਰੇ ਨਾਸ਼ਤੇ ਤੋਂ ਪਹਿਲਾਂ ਅਤੇ ਰਾਤ ਨੂੰ ਸੌਣ ਤੋਂ ਪਹਿਲਾਂ ਆਪਣੀ ਸ਼ੱਕਰ ਜਾਂਚੋ।",
        "footer_note": "ਇਹ ਕਾਰਡ Suraksha ਡੈਮੋ ਲਈ ਸਿੱਖਿਆ ਸਮੱਗਰੀ ਹੈ — ਡਾਕਟਰੀ ਸਲਾਹ ਦਾ ਬਦਲ ਨਹੀਂ।",
        "med_names": {
            "metformin": "ਮੈਟਫਾਰਮਿਨ",
            "empagliflozin": "ਐਂਪਾਗਲਿਫਲੋਜ਼ਿਨ",
            "sulfonylurea": "ਗਲਾਈਮੇਪੀਰਾਈਡ (ਸਲਫੋਨੀਲਿਊਰੀਆ)",
            "glargine": "ਇਨਸੁਲਿਨ ਗਲਾਰਜੀਨ",
            "linagliptin": "ਲਿਨਾਗਲਿਪਟਿਨ (DPP-4 ਇਨਹਿਬਿਟਰ)",
        },
        "paused_instructions": {
            "metformin": "ਜਦ ਤੱਕ ਤੁਹਾਡੇ ਗੁਰਦੇ ਠੀਕ ਨਹੀਂ ਹੁੰਦੇ, ਇਹ ਦਵਾਈ ਰੋਕੀ ਗਈ ਹੈ। ਡਾਕਟਰ ਦੇ ਕਹਿਣ ਤੱਕ ਦੁਬਾਰਾ ਸ਼ੁਰੂ ਨਾ ਕਰੋ।",
            "empagliflozin": "ਜਦ ਤੱਕ ਤੁਸੀਂ ਆਮ ਤਰ੍ਹਾਂ ਖਾਣਾ-ਪੀਣਾ ਸ਼ੁਰੂ ਨਹੀਂ ਕਰਦੇ, ਇਹ ਦਵਾਈ ਰੋਕੀ ਗਈ ਹੈ।",
            "sulfonylurea": "ਇਹ ਦਵਾਈ ਰੋਕੀ ਗਈ ਹੈ: ਬਿਮਾਰੀ ਵਿੱਚ ਇਹ ਤੁਹਾਡੀ ਸ਼ੱਕਰ ਖਤਰਨਾਕ ਢੰਗ ਨਾਲ ਘਟਾ ਸਕਦੀ ਹੈ।",
            "glargine": "ਆਮ ਨਾਲੋਂ ਘੱਟ ਖਾਣ ਕਰਕੇ ਖੁਰਾਕ ਘਟਾਈ ਗਈ ਹੈ; ਨਵੀਂ ਖੁਰਾਕ ਤੁਹਾਡੀ ਟੀਮ ਦੱਸੇਗੀ।",
        },
        "keep_instructions": {
            "linagliptin": "ਇਸੇ ਖੁਰਾਕ ’ਤੇ ਜਾਰੀ ਰੱਖੋ — ਇਹ ਗੁਰਦਿਆਂ ਲਈ ਸੁਰੱਖਿਅਤ ਹੈ ਅਤੇ ਇਕੱਲੀ ਸ਼ੱਕਰ ਘੱਟ ਨਹੀਂ ਕਰਦੀ।",
            "metformin": "ਭੋਜਨ ਨਾਲ ਜਾਰੀ ਰੱਖੋ — ਤੁਹਾਡੇ ਗੁਰਦੇ ਆਮ ਖੁਰਾਕ ਲਈ ਕਾਫ਼ੀ ਸਥਿਰ ਹਨ।",
        },
        "summary": {
            "intro": "ਹਸਪਤਾਲ ਵਿੱਚ ਰਹਿੰਦਿਆਂ, ਅਗਲੇ 3 ਦਿਨਾਂ ਵਿੱਚ ਤੁਹਾਡੀ ਸ਼ੱਕਰ ਘੱਟ ਹੋਣ ਦੀ ਸੰਭਾਵਨਾ ਲਗਭਗ {p}% ਹੈ ({band} ਜੋਖਮ) — ਇਹ ਆਮ ਨਾਲੋਂ ਵੱਧ ਹੈ ਕਿਉਂਕਿ ਤੁਸੀਂ ਬਿਮਾਰ ਹੋ ਅਤੇ ਘੱਟ ਖਾ ਰਹੇ ਹੋ।",
            "bands": {"high": "ਉੱਚ", "moderate": "ਦਰਮਿਆਨਾ", "low": "ਘੱਟ"},
            "changed_prefix": "ਇੱਥੇ ਰਹਿੰਦਿਆਂ, ",
            "changed": {
                "metformin": "ਮੈਟਫਾਰਮਿਨ ਰੋਕ ਦਿੱਤੀ ਗਈ ਕਿਉਂਕਿ ਤੁਹਾਡੇ ਗੁਰਦੇ ਕਮਜ਼ੋਰ ਹਨ",
                "empagliflozin": "ਐਂਪਾਗਲਿਫਲੋਜ਼ਿਨ ਰੋਕ ਦਿੱਤੀ ਗਈ ਕਿਉਂਕਿ ਤੁਸੀਂ ਠੀਕ ਤਰ੍ਹਾਂ ਨਹੀਂ ਖਾ ਰਹੇ",
                "sulfonylurea": "ਤੁਹਾਡੀ ਸਲਫੋਨੀਲਿਊਰੀਆ ਗੋਲੀ ਰੋਕ ਦਿੱਤੀ ਗਈ ਕਿਉਂਕਿ ਇਹ ਸ਼ੱਕਰ ਬਹੁਤ ਘੱਟ ਕਰ ਸਕਦੀ ਹੈ",
                "glargine": "ਤੁਹਾਡਾ ਲੰਬੇ ਸਮੇਂ ਵਾਲਾ ਇਨਸੁਲਿਨ ਘਟਾਇਆ ਗਿਆ ਕਿਉਂਕਿ ਤੁਸੀਂ ਆਮ ਨਾਲੋਂ ਘੱਟ ਖਾ ਰਹੇ ਹੋ",
            },
            "changed_default": "ਤੁਹਾਡੀਆਂ ਸ਼ੂਗਰ ਦੀਆਂ ਦਵਾਈਆਂ ਦੀ ਸਮੀਖਿਆ ਕੀਤੀ ਗਈ",
            "outro": "ਨਰਸਾਂ ਹਰ 4 ਘੰਟਿਆਂ ਵਿੱਚ ਤੁਹਾਡੀ ਉਂਗਲੀ ਤੋਂ ਸ਼ੱਕਰ ਜਾਂਚਣਗੀਆਂ ਅਤੇ ਤੁਹਾਡੀ ਟੀਮ ਹਰ ਦਿਨ ਤੁਹਾਡੀਆਂ ਦਵਾਈਆਂ ਦੀ ਸਮੀਖਿਆ ਕਰੇਗੀ, ਜਦ ਤੱਕ ਤੁਸੀਂ ਆਮ ਤਰ੍ਹਾਂ ਖਾਣਾ ਸ਼ੁਰੂ ਨਹੀਂ ਕਰਦੇ।",
        },
    },
    "gu": {
        "title": "તમારું ડાયાબિટીસ ડિસ્ચાર્જ કાર્ડ",
        "patient_line_template": "{name} · {age}{sex} — સલામતી ડિસ્ચાર્જ કાર્ડ",
        "keep_meds_heading": "જે દવાઓ તમે લેતા રહેશો",
        "paused_meds_heading": "હોસ્પિટલમાં બંધ કરેલી દવાઓ",
        "warning_heading": "લોહીમાં ખાંડ ઓછી (4.0 mmol/L થી ઓછી) નાં લક્ષણો",
        "warning_items": [
            "ધ્રૂજારી, પરસેવો, ગૂંચવણ, ચક્કર કે ખૂબ ભૂખ લાગવી",
            "આંગળીની તપાસમાં ખાંડ 4.0 mmol/L (70 mg/dL) થી ઓછી હોવી",
            "ઊલટી થવી કે અડધા દિવસથી વધુ પ્રવાહી ન પી શકવું",
        ],
        "warning_sglt2": "એમ્પાગ્લિફ્લોઝિન લેતી વખતે પેટમાં દુખાવો, ઝડપી શ્વાસ કે ખૂબ અસ્વસ્થતા (તરત સ્ટાફને જણાવો)",
        "warning_severe": "ગંભીર: ગળી ન શકવું કે બેભાન જેવી સ્થિતિ — આ કટોકટી છે, તરત મદદ બોલાવો",
        "emergency_line": "જો તમે ગૂંચવણમાં હો, ગળી ન શકો કે બેભાન થઈ જાઓ, તો 911 (કેનેડા) કે 108 (ભારત) પર કૉલ કરો.",
        "when_to_seek_help": (
            "4.0 mmol/L થી ઓછી ખાંડને તરત 15 ગ્રામ ઝડપી કાર્બોહાઇડ્રેટ (જ્યુસ કે ગ્લુકોઝની ગોળીઓ) થી "
            "સુધારો, પછી 15 મિનિટ પછી ખાંડ ફરી તપાસો અને જો હજી 4.0 mmol/L થી ઓછી હોય તો એક વાર પુનરાવર્તન "
            "કરો. જો એક દિવસમાં બે વાર આમ થાય, પ્રવાહી ન પી શકો, કે ગૂંચવણ કે ખૂબ અસ્વસ્થતા લાગે, તો તમારી "
            "સંભાળ ટીમને મદદ માટે બોલાવો."
        ),
        "rescue_heading": "15 ગ્રામ ઝડપી ખાંડ — હમણાં કોઈ એક લો",
        "rescue_note": "નીચેના વિકલ્પોમાંથી કોઈ એક ઝડપી ખાંડવાળો વિકલ્પ લો, પછી 15 મિનિટ પછી તમારી ખાંડ ફરી તપાસો. જો હજી 4.0 mmol/L થી ઓછી હોય તો એક વાર પુનરાવર્તન કરો.",
        "rescue_items": [
            {"item": "ગ્લુકોઝની ગોળીઓ", "amount": "15 ગ્રામ (લગભગ 3 ગોળીઓ)"},
            {"item": "ફળનો જ્યુસ", "amount": "120 mL (અડધો કપ)"},
            {"item": "પાણીમાં ખાંડ", "amount": "એક ગ્લાસમાં 3 ચમચી"},
        ],
        "recheck_line": "આગલી મુલાકાત સુધી સવારે નાસ્તા પહેલાં અને રાત્રે સૂતા પહેલાં તમારી ખાંડ તપાસો.",
        "footer_note": "આ કાર્ડ Suraksha ડેમો માટે શૈક્ષણિક સામગ્રી છે — તબીબી સલાહનો વિકલ્પ નથી.",
        "med_names": {
            "metformin": "મેટફોર્મિન",
            "empagliflozin": "એમ્પાગ્લિફ્લોઝિન",
            "sulfonylurea": "ગ્લાઇમેપિરાઇડ (સલ્ફોનિલયુરિયા)",
            "glargine": "ઇન્સ્યુલિન ગ્લાર્જિન",
            "linagliptin": "લિનાગ્લિપ્ટિન (DPP-4 ઇનહિબિટર)",
        },
        "paused_instructions": {
            "metformin": "જ્યાં સુધી તમારી કિડની સુધરે નહીં, આ દવા બંધ રાખવામાં આવી છે. ડૉક્ટર કહે ત્યાં સુધી ફરી શરૂ ન કરો.",
            "empagliflozin": "જ્યાં સુધી તમે સામાન્ય રીતે ખાવા-પીવાનું શરૂ ન કરો, આ દવા બંધ રાખવામાં આવી છે.",
            "sulfonylurea": "આ દવા બંધ કરવામાં આવી છે: અસ્વસ્થતામાં તે તમારી ખાંડ ખતરનાક રીતે ઘટાડી શકે છે.",
            "glargine": "સામાન્ય કરતાં ઓછું ખાવાને કારણે ડોઝ ઘટાડવામાં આવ્યો છે; નવો ડોઝ તમારી ટીમ જણાવશે.",
        },
        "keep_instructions": {
            "linagliptin": "આ જ ડોઝ પર ચાલુ રાખો — તે કિડની માટે સુરક્ષિત છે અને એકલા ખાંડ ઘટાડતું નથી.",
            "metformin": "ભોજન સાથે ચાલુ રાખો — તમારી કિડની સામાન્ય ડોઝ માટે પૂરતી સ્થિર છે.",
        },
        "summary": {
            "intro": "હોસ્પિટલમાં રહેતી વખતે, આગામી 3 દિવસમાં તમારી ખાંડ ઓછી થવાની શક્યતા લગભગ {p}% છે ({band} જોખમ) — આ સામાન્ય કરતાં વધુ છે કારણ કે તમે અસ્વસ્થ છો અને ઓછું ખાઓ છો.",
            "bands": {"high": "ઊંચું", "moderate": "મધ્યમ", "low": "ઓછું"},
            "changed_prefix": "અહીં રહેતી વખતે, ",
            "changed": {
                "metformin": "મેટફોર્મિન બંધ કરવામાં આવી કારણ કે તમારી કિડની નબળી છે",
                "empagliflozin": "એમ્પાગ્લિફ્લોઝિન બંધ કરવામાં આવી કારણ કે તમે બરાબર ખાતા નથી",
                "sulfonylurea": "તમારી સલ્ફોનિલયુરિયા ગોળી બંધ કરવામાં આવી કારણ કે તે ખાંડ ખૂબ નીચે લાવી શકે છે",
                "glargine": "તમારું લાંબા સમય સુધી કામ કરતું ઇન્સ્યુલિન ઘટાડવામાં આવ્યું કારણ કે તમે સામાન્ય કરતાં ઓછું ખાઓ છો",
            },
            "changed_default": "તમારી ડાયાબિટીસની દવાઓની સમીક્ષા કરવામાં આવી",
            "outro": "નર્સો દર 4 કલાકે તમારી આંગળીની ખાંડ તપાસશે અને તમારી ટીમ દરરોજ તમારી દવાઓની સમીક્ષા કરશે, જ્યાં સુધી તમે સામાન્ય રીતે ખાવાનું શરૂ ન કરો.",
        },
    },
    "fr": {
        "title": "Votre carte de sortie — diabète",
        "patient_line_template": "{name} · {age}{sex} — Carte de sécurité à la sortie",
        "keep_meds_heading": "Médicaments que vous continuez",
        "paused_meds_heading": "Médicaments suspendus à l’hôpital",
        "warning_heading": "Signes d’hypoglycémie (moins de 4,0 mmol/L)",
        "warning_items": [
            "Tremblements, sueurs, confusion, vertiges ou faim intense",
            "Une glycémie capillaire sous 4,0 mmol/L (70 mg/dL)",
            "Vomissements ou impossibilité de boire pendant plus d’une demi-journée",
        ],
        "warning_sglt2": "Douleur abdominale, respiration rapide ou malaise important sous empagliflozine (prévenez immédiatement le personnel)",
        "warning_severe": "GRAVE : incapable d’avaler ou inconscient — c’est une urgence, appelez à l’aide tout de suite",
        "emergency_line": "Appelez le 911 (Canada) ou le 108 (Inde) si vous êtes confus, incapable d’avaler ou si vous perdez connaissance.",
        "when_to_seek_help": (
            "Traitez immédiatement une glycémie sous 4,0 mmol/L avec 15 g de glucides rapides (jus ou "
            "comprimés de glucose), puis recontrôlez votre glycémie 15 minutes plus tard et répétez une "
            "fois si elle est encore sous 4,0 mmol/L. Appelez votre équipe soignante si vous avez 2 épisodes "
            "dans la même journée, si vous ne pouvez pas boire, ou si vous vous sentez confus ou très mal."
        ),
        "rescue_heading": "15 g de glucides rapides — prenez-en UNE maintenant",
        "rescue_note": "Prenez UNE des options de sucre rapide ci-dessous, puis recontrôlez votre glycémie après 15 minutes. Répétez une fois si elle est encore sous 4,0 mmol/L.",
        "rescue_items": [
            {"item": "Comprimés de glucose", "amount": "15 g (environ 3 comprimés)"},
            {"item": "Jus de fruits", "amount": "120 mL (un demi-verre)"},
            {"item": "Sucre dans l’eau", "amount": "3 cuillères à café dans un verre"},
        ],
        "recheck_line": "Contrôlez votre glycémie avant le petit-déjeuner et avant le coucher jusqu’à votre visite de suivi.",
        "footer_note": "Cette carte est du matériel pédagogique pour la démo Suraksha — elle ne remplace pas un avis médical.",
        "med_names": {
            "metformin": "Metformine",
            "empagliflozin": "Empagliflozine",
            "sulfonylurea": "Glimépiride (sulfonylurée)",
            "glargine": "Insuline glargine",
            "linagliptin": "Linagliptine (inhibiteur DPP-4)",
        },
        "paused_instructions": {
            "metformin": "Suspendue pendant que vos reins sont fragiles. Ne la reprenez pas avant l’accord de votre médecin.",
            "empagliflozin": "Suspendue pendant que vous ne mangez ni ne buvez normalement.",
            "sulfonylurea": "Ne plus prendre : ce médicament peut faire baisser votre glycémie dangereusement pendant la maladie.",
            "glargine": "Dose réduite pendant que vous mangez moins que d’habitude ; votre équipe vous donnera la nouvelle dose.",
        },
        "keep_instructions": {
            "linagliptin": "Continuez à la même dose — elle est sûre pour vos reins et ne provoque que rarement une hypoglycémie seule.",
            "metformin": "Continuez avec les repas — votre fonction rénale est assez stable pour la dose habituelle.",
        },
        "summary": {
            "intro": "Pendant votre séjour à l’hôpital, le risque d’hypoglycémie dans les 3 prochains jours est d’environ {p} % ({band}) — plus élevé que d’habitude car vous êtes malade et mangez moins.",
            "bands": {"high": "risque élevé", "moderate": "risque modéré", "low": "risque faible"},
            "changed_prefix": "Pendant votre séjour, ",
            "changed": {
                "metformin": "la metformine a été suspendue car vos reins sont fragiles",
                "empagliflozin": "l’empagliflozine a été suspendue car vous ne mangez pas normalement",
                "sulfonylurea": "votre comprimé de sulfonylurée a été suspendu car il peut faire baisser votre glycémie dangereusement",
                "glargine": "votre insuline lente a été réduite car vous mangez moins que d’habitude",
            },
            "changed_default": "vos médicaments contre le diabète ont été revus",
            "outro": "Les infirmières contrôleront votre glycémie capillaire toutes les 4 heures et votre équipe reverra vos médicaments chaque jour jusqu’à ce que vous mangiez normalement.",
        },
    },
}


class TranslateDischargeBody(StrictRequestModel):
    """Spec body {case_id?, text?, language, features?}; `target_language` and
    `assessment_summary` are accepted as frontend-compat aliases."""

    case_id: str | None = None
    text: str | None = None
    language: Literal["en", "hi", "pa", "gu", "fr"] | None = None
    target_language: Literal["en", "hi", "pa", "gu", "fr"] | None = None
    features: Any = None
    assessment_summary: str | None = None
    force_refresh: bool = False


def _plain_summary_from_stage1(
    features: PatientFeatures, stage1: schemas.Stage1Prediction, lang: str = "en",
) -> str:
    """Grade-6 plain summary: risk in plain words + what changed in hospital.

    Fully localized from the static scaffold so it is already in ``lang`` when
    the Cohere translation layer is unavailable.
    """

    i18n = _CARD_I18N.get(lang, _CARD_I18N["en"])["summary"]
    p = stage1.probability_72h * 100
    band = i18n["bands"].get(stage1.risk_band, stage1.risk_band)
    changed: list[str] = []
    if features.home_metformin and features.egfr_ml_min < 30:
        changed.append(i18n["changed"]["metformin"])
    if features.home_sglt2i and features.poor_po_intake:
        changed.append(i18n["changed"]["empagliflozin"])
    if features.home_sulfonylurea:
        changed.append(i18n["changed"]["sulfonylurea"])
    if features.insulin_glargine_units > 0 and features.poor_po_intake:
        changed.append(i18n["changed"]["glargine"])
    changed_text = "; ".join(changed) if changed else i18n["changed_default"]
    intro = i18n["intro"].format(p=f"{p:.0f}", band=band)
    return f"{intro} {i18n['changed_prefix']}{changed_text}. {i18n['outro']}"


def _discharge_card(
    features: PatientFeatures,
    stage1: schemas.Stage1Prediction,
    lang: str,
    display_name: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build the fully localized card + the dynamic fields to translate live.

    Chrome (title, headings, warnings, rescue rows, escalation, footer) comes
    from ``_CARD_I18N`` so it is in ``lang`` even offline. Each dynamic row is
    ``{"slot", "index", "source", "fallback"}``: ``source`` is the English text
    sent to the batched north-small-translate call, ``fallback`` is the
    localized template used when that call is unavailable.
    """

    i18n = _CARD_I18N.get(lang, _CARD_I18N["en"])
    en_i18n = _CARD_I18N["en"]
    name = display_name or features.patient_id
    age_sex = f"{features.age_years}{features.sex}"

    patient_line = i18n["patient_line_template"].format(
        name=name, age=features.age_years, sex=features.sex
    )
    en_patient_line = en_i18n["patient_line_template"].format(
        name=name, age=features.age_years, sex=features.sex
    )

    dynamic: list[dict[str, Any]] = [
        {"slot": "patient_line", "index": None, "source": en_patient_line, "fallback": patient_line},
    ]

    paused: list[dict[str, Any]] = []

    def _paused(key: str) -> None:
        idx = len(paused)
        paused.append({
            "key": key,
            "med": i18n["med_names"][key],
            "instruction": i18n["paused_instructions"][key],
        })
        dynamic.append({
            "slot": "paused",
            "index": idx,
            "source": en_i18n["paused_instructions"][key],
            "fallback": i18n["paused_instructions"][key],
        })

    if features.home_metformin and features.egfr_ml_min < 30:
        _paused("metformin")
    if features.home_sglt2i and features.poor_po_intake:
        _paused("empagliflozin")
    if features.home_sulfonylurea:
        _paused("sulfonylurea")
    if features.insulin_glargine_units > 0 and features.poor_po_intake:
        _paused("glargine")

    keep: list[dict[str, Any]] = []

    def _keep(key: str) -> None:
        idx = len(keep)
        keep.append({
            "key": key,
            "med": i18n["med_names"][key],
            "instruction": i18n["keep_instructions"][key],
        })
        dynamic.append({
            "slot": "keep",
            "index": idx,
            "source": en_i18n["keep_instructions"][key],
            "fallback": i18n["keep_instructions"][key],
        })

    if features.home_dpp4i:
        _keep("linagliptin")
    elif features.home_metformin and not (features.egfr_ml_min < 30):
        _keep("metformin")

    warnings = list(i18n["warning_items"])
    if features.home_sglt2i:
        warnings.append(i18n["warning_sglt2"])
    warnings.append(i18n["warning_severe"])

    card = {
        "language": lang,
        "language_name": _LANGUAGE_NAMES[lang],
        "title": i18n["title"],
        "patient_line": patient_line,
        "keep_meds_heading": i18n["keep_meds_heading"],
        "keep_meds": keep,
        "paused_meds_heading": i18n["paused_meds_heading"],
        "paused_meds": paused,
        "warning_heading": i18n["warning_heading"],
        "warning_items": warnings,
        "emergency_line": i18n["emergency_line"],
        "when_to_seek_help": i18n["when_to_seek_help"],
        "rescue_heading": i18n["rescue_heading"],
        "rescue_note": i18n["rescue_note"],
        "rescue_items": [dict(row) for row in i18n["rescue_items"]],
        "recheck_line": i18n["recheck_line"],
        "footer_note": i18n["footer_note"],
    }
    return card, dynamic


_GENERIC_PATIENT_LINE = {
    "en": "Discharge Safety Card",
    "hi": "सुरक्षा डिस्चार्ज कार्ड",
    "pa": "ਸੁਰੱਖਿਆ ਡਿਸਚਾਰਜ ਕਾਰਡ",
    "gu": "સલામતી ડિસ્ચાર્જ કાર્ડ",
    "fr": "Carte de sécurité à la sortie",
}


def _generic_discharge_card(case_id: str, lang: str = "en") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Card for a text-only discharge request (no case features available)."""

    i18n = _CARD_I18N.get(lang, _CARD_I18N["en"])
    warnings = list(i18n["warning_items"]) + [i18n["warning_severe"]]
    card = {
        "language": lang,
        "language_name": _LANGUAGE_NAMES[lang],
        "title": i18n["title"],
        "patient_line": _GENERIC_PATIENT_LINE.get(lang, _GENERIC_PATIENT_LINE["en"]),
        "keep_meds_heading": i18n["keep_meds_heading"],
        "keep_meds": [],
        "paused_meds_heading": i18n["paused_meds_heading"],
        "paused_meds": [],
        "warning_heading": i18n["warning_heading"],
        "warning_items": warnings,
        "emergency_line": i18n["emergency_line"],
        "when_to_seek_help": i18n["when_to_seek_help"],
        "rescue_heading": i18n["rescue_heading"],
        "rescue_note": i18n["rescue_note"],
        "rescue_items": [dict(row) for row in i18n["rescue_items"]],
        "recheck_line": i18n["recheck_line"],
        "footer_note": i18n["footer_note"],
    }
    return card, []


def _card_text(card: dict[str, Any], summary: str) -> str:
    """Flat, fully localized card text (``translated_text`` contract)."""

    lines = [card["title"], card["patient_line"], summary, card["paused_meds_heading"]]
    lines += [f"{m['med']}: {m['instruction']}" for m in card["paused_meds"]]
    if card["keep_meds"]:
        lines.append(card["keep_meds_heading"])
        lines += [f"{m['med']}: {m['instruction']}" for m in card["keep_meds"]]
    lines += [
        card["warning_heading"], *card["warning_items"],
        card["when_to_seek_help"], card["emergency_line"],
        card["rescue_heading"], card["rescue_note"],
    ]
    lines += [f"{r['item']}: {r['amount']}" for r in card["rescue_items"]]
    lines += [card["recheck_line"], card["footer_note"]]
    return "\n".join(line for line in lines if line)


_SCRIPT_RANGES = {
    "hi": ("\u0900", "\u097f"),  # Devanagari
    "pa": ("\u0a00", "\u0a7f"),  # Gurmukhi
    "gu": ("\u0a80", "\u0aff"),  # Gujarati
}


def _is_localized(text: str, lang: str) -> bool:
    """True when ``text`` is non-empty and (for Indic languages) in-script."""

    if not text or not text.strip():
        return False
    script = _SCRIPT_RANGES.get(lang)
    if script is None:
        return True  # French/Latin: no script gate
    return any(script[0] <= char <= script[1] for char in text)


@app.post("/api/translate-discharge")
def translate_discharge(body: TranslateDischargeBody) -> dict[str, Any]:
    resolved_id = _resolve_case_id(body.case_id) if body.case_id else None
    if body.case_id and resolved_id not in SYNTHETIC_CASES:
        raise HTTPException(status_code=404, detail=f"unknown case_id: {body.case_id}")
    text = (body.text or body.assessment_summary or "").strip()
    features = _request_features(body.features, resolved_id) if body.features is not None else None
    if features is None and resolved_id:
        features = get_case(resolved_id).features
    if features is None and not text:
        raise HTTPException(status_code=422, detail="provide case_id, text, or features")

    lang = body.language or body.target_language or "hi"
    case_id = resolved_id or (features.patient_id if features is not None else "custom")
    case = get_case(resolved_id) if resolved_id else None
    display_name = case.display_name.split(" - ")[0] if case else None

    telemetry: list[schemas.CohereTelemetry] = []
    if features is not None:
        stage1 = _stage1_predict(features, case_id)
        card, dynamic = _discharge_card(features, stage1, lang, display_name=display_name)
        summary_en = text or _plain_summary_from_stage1(features, stage1, "en")
        summary = summary_en
        summary_fallback = _plain_summary_from_stage1(features, stage1, lang)
    else:
        card, dynamic = _generic_discharge_card(case_id, lang)
        summary_en = summary = summary_fallback = text

    if lang != "en":
        # ONE batched north-small-translate call localizes every dynamic field
        # (summary, patient line, each paused/keep instruction). Numbered lines
        # keep the call fast and the parse line-by-line; anything the model
        # drops falls back to the static localized template, never English.
        dynamic = [{
            "slot": "summary", "index": None,
            "source": summary_en, "fallback": summary_fallback,
        }] + dynamic
        service = get_cohere_service()
        res = service.translate_batch(
            [row["source"] for row in dynamic],
            target_language=lang,
            force_refresh=body.force_refresh,
        )
        telemetry.append(res.telemetry)
        for row, translated in zip(dynamic, res.lines):
            value = translated if _is_localized(translated, lang) else row["fallback"]
            if row["slot"] == "summary":
                summary = value
            elif row["slot"] == "patient_line":
                card["patient_line"] = value
            elif row["slot"] == "paused":
                card["paused_meds"][row["index"]]["instruction"] = value
            elif row["slot"] == "keep":
                card["keep_meds"][row["index"]]["instruction"] = value

    return {
        # frozen DischargeCardResponse fields
        "case_id": case_id,
        "language": lang,
        "plain_summary": summary,
        "warning_signs": card["warning_items"],
        "when_to_seek_help": card["when_to_seek_help"],
        "translated_text": _card_text(card, summary),
        "translation_model": COHERE_TRANSLATE_MODEL,
        # presentation fields
        "translation_telemetry": [t.model_dump(mode="json") for t in telemetry],
        "cohere_telemetry": [t.model_dump(mode="json") for t in telemetry],
        **card,
    }


# ---------------------------------------------------------------------------
# Ask clinical (guideline Q&A with citations)
# ---------------------------------------------------------------------------


class AskClinicalBody(schemas.AskClinicalRequest):
    """Frontend adds assessment_summary + force_refresh to the frozen body."""

    assessment_summary: str | None = None
    force_refresh: bool = False
    features: Any = None  # accepts the flattened Analysis object too


@app.post("/api/ask-clinical")
def ask_clinical(body: AskClinicalBody) -> dict[str, Any]:
    resolved_id = _resolve_case_id(body.case_id)
    if body.case_id and resolved_id not in SYNTHETIC_CASES:
        raise HTTPException(status_code=404, detail=f"unknown case_id: {body.case_id}")
    features = _request_features(body.features, resolved_id)

    passages, rerank_tel, cohere_tel = guidelines_rag.retrieve(
        body.question, top_k=body.top_k, force_refresh=body.force_refresh
    )
    answer = ""
    citations: list[schemas.CitationSpan] = []
    if passages:
        service = get_cohere_service()
        context = ""
        if features is not None:
            context = (
                f"Context: {features.age_years}{features.sex}, {features.admission_diagnosis}, "
                f"eGFR {features.egfr_ml_min:.0f} mL/min/1.73m2, glucose "
                f"{features.admission_glucose_mmol:.1f} mmol/L. "
            )
        res = service.chat_with_citations(
            messages=[{"role": "user", "content": context + body.question}],
            documents=_documents_for(passages),
            system=_PHYSICIAN_SYSTEM,
            force_refresh=body.force_refresh,
        )
        cohere_tel.append(res.telemetry)
        answer, citations = res.answer, res.citations
    if not answer:
        answer = (
            "Guideline-based answer (offline mode): "
            + " ".join(p.text for p in passages[:2])
            if passages
            else "The guideline corpus is unavailable right now."
        )

    return {
        # frozen AskClinicalResponse fields; `citations` merges the native
        # CitationSpan offsets with the frontend citation-chip fields so both
        # consumers read the same list.
        "answer": answer,
        "citations": _merged_citations(citations, passages, rerank_tel),
        "citation_spans": [c.model_dump(mode="json") for c in citations],
        "passages": [p.model_dump(mode="json") for p in passages],
        "cohere_telemetry": [t.model_dump(mode="json") for t in cohere_tel],
        "rerank_telemetry": [t.model_dump(mode="json") for t in rerank_tel],
        # presentation fields
        "citation_chips": _citations(passages, rerank_tel),
    }


# ---------------------------------------------------------------------------
# Dynamic driver re-ranking (POST /api/rerank-drivers, rerank-v5.0-pro)
# ---------------------------------------------------------------------------

# Pre-defined clinical lens queries; "custom" uses the request's query.
LENS_QUERIES: dict[str, str] = {
    "shap": (
        "Overall Stage 1 model attribution of 72-hour inpatient hypoglycemia risk: "
        "medication burden, basal insulin dosing, kidney function, glycemic control "
        "and nutritional status of the hospitalized patient with diabetes"
    ),
    "modifiable": (
        "Immediately modifiable admission diabetes medications, insulin dosing, oral "
        "intake, or bedside interventions a physician can act on right now to prevent "
        "inpatient hypoglycemia"
    ),
    "renal": (
        "Acute kidney injury, low eGFR, impaired renal insulin clearance, metformin "
        "lactic acidosis, and renal drug accumulation risk factors"
    ),
    "overnight": (
        "Overnight nadir hypoglycemia, 8 to 24 hour peak window, basal insulin "
        "duration, poor oral intake, and relative hypoglycemia gap"
    ),
}

_LENS_STOPWORDS = frozenset(
    "a an and or of to in on at for with the this that now right prevent act can "
    "be is are was were risk factors factor".split()
)


def _normalize_driver(row: schemas.RerankDriverInput) -> dict[str, Any]:
    """Fill the optional driver fields with Stage-1-consistent defaults."""

    return {
        "feature": row.feature,
        "label": row.label or row.feature,
        "value": row.value,
        "unit": row.unit or "",
        "reference": row.reference or "",
        "shap": row.shap,
        "direction": row.direction or ("increases_risk" if row.shap >= 0 else "decreases_risk"),
        "modifiable": row.modifiable,
    }


def _driver_risk_group(driver: dict[str, Any]) -> int:
    """Sort group for one driver: 0 = risk-raising (+risk), 1 = protective (-risk)."""

    return 0 if float(driver.get("shap") or 0.0) > 0 else 1


def _resolve_lens_drivers(
    body: schemas.RerankDriversRequest,
) -> tuple[str, Optional[float], list[dict[str, Any]]]:
    """Driver list for the request: explicit drivers win, else the (alias
    resolved) case's Stage 1 prediction. Returns (canonical case_id or '',
    the case's calibrated probability when a case was resolved, drivers)."""

    resolved_id = ""
    if body.case_id:
        resolved_id = _resolve_case_id(body.case_id)
        if resolved_id not in SYNTHETIC_CASES:
            raise HTTPException(status_code=404, detail=f"unknown case_id: {body.case_id}")
    if body.drivers:
        drivers = [_normalize_driver(d) for d in body.drivers if d.feature]
        if drivers:
            return resolved_id, _case_probability(resolved_id), drivers
    if not body.case_id:
        raise HTTPException(status_code=422, detail="provide case_id or a non-empty drivers list")
    try:
        stage1 = _stage1_predict(get_case(resolved_id).features, resolved_id)
    except KeyError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    drivers = [_normalize_driver(schemas.RerankDriverInput(**d.model_dump())) for d in stage1.top_drivers]
    if not drivers:
        raise HTTPException(status_code=422, detail=f"case {resolved_id} produced no drivers to re-rank")
    return resolved_id, stage1.probability_72h, drivers


def _case_probability(case_id: str) -> Optional[float]:
    """Calibrated Stage 1 probability for a resolved case (None when unknown)."""

    if not case_id:
        return None
    try:
        return _stage1_predict(get_case(case_id).features, case_id).probability_72h
    except KeyError:
        return None


def _driver_document_text(d: dict[str, Any]) -> str:
    """Rich clinical text per driver for rerank-v5.0-pro."""

    return (
        f"{d['label']} ({d['feature']}): value {d['value']:g} {d['unit']}; "
        f"cohort reference {d['reference'] or 'not available'}; "
        f"SHAP contribution {d['shap']:+.3f} log-odds to 72h hypoglycemia "
        f"({'increases' if d['direction'] == 'increases_risk' else 'decreases'} risk); "
        f"{'modifiable at the bedside during this admission' if d['modifiable'] else 'not modifiable during this admission'}."
    )


def _lexical_fallback_scores(query: str, documents: list[str]) -> list[float]:
    """Deterministic offline fallback: token-overlap relevance in [0, 1]."""

    q_tokens = {t for t in re.findall(r"[a-z0-9]+", query.lower()) if t not in _LENS_STOPWORDS}
    scores: list[float] = []
    for doc in documents:
        d_tokens = set(re.findall(r"[a-z0-9]+", doc.lower()))
        scores.append(round(len(q_tokens & d_tokens) / len(q_tokens), 3) if q_tokens else 0.0)
    return scores


def _driver_rationale(lens: str, d: dict[str, Any], score: float, rank: int, shap_rank: int) -> str:
    """Deterministic per-driver explanation of the lens decision."""

    value = f"{d['value']:g} {d['unit']}".strip()
    ref = f" (cohort ref {d['reference']})" if d["reference"] else ""
    move = (
        f"lens rank #{rank} vs SHAP rank #{shap_rank}"
        + (" (promoted by this lens)" if rank < shap_rank else " (demoted by this lens)" if rank > shap_rank else "")
    )
    if lens == "modifiable":
        lead = (
            "Bedside-modifiable now" if d["modifiable"] else "Not modifiable at the bedside"
        ) + f" — {d['label']} at {value}{ref}"
    elif lens == "renal":
        lead = f"Renal lens — {d['label']} at {value}{ref} weighs renal insulin clearance and drug accumulation"
    elif lens == "overnight":
        lead = f"Overnight lens — {d['label']} at {value}{ref} shapes the 8-24h nadir window"
    elif lens == "custom":
        lead = f"Custom-query relevance — {d['label']} at {value}{ref}"
    else:
        lead = f"Stage 1 attribution — {d['label']} at {value}{ref} contributes {d['shap']:+.3f} log-odds"
    return f"{lead}; relevance {score:.3f}; {move}."


class RerankDriversBody(schemas.RerankDriversRequest):
    """Alias for the frozen request model (kept name parity with other bodies)."""


@app.post("/api/rerank-drivers")
def rerank_drivers(body: RerankDriversBody) -> dict[str, Any]:
    started = time.perf_counter()
    lens = body.lens
    if lens == "custom":
        if not body.query or not body.query.strip():
            raise HTTPException(status_code=422, detail="custom lens requires a query")
        query_used = body.query.strip()
    else:
        query_used = LENS_QUERIES[lens]

    resolved_id, case_probability, drivers = _resolve_lens_drivers(body)

    # SHAP ranks: 1..N by absolute contribution (stable on ties by input order)
    n = len(drivers)
    shap_order = sorted(range(n), key=lambda i: (-abs(drivers[i]["shap"]), i))
    shap_ranks = [0] * n
    for pos, idx in enumerate(shap_order, start=1):
        shap_ranks[idx] = pos

    documents = [_driver_document_text(d) for d in drivers]
    feature_keys = [f"{d['feature']}={d['value']:g}" for d in drivers]
    service = get_cohere_service()
    res = service.rerank_drivers(
        case_id=resolved_id or None,
        lens=lens,
        query=query_used,
        documents=documents,
        features=feature_keys,
        force_refresh=body.force_refresh,
    )
    if res.telemetry.success:
        scores = [max(0.0, min(1.0, float(s))) for s in res.scores]
        mode = "cached" if res.telemetry.cache_hit else "live"
    else:
        scores = _lexical_fallback_scores(query_used, documents)
        mode = "fallback"
    scores = [round(s, 3) for s in scores]

    # Lens ranks: 1..N by relevance score. Ties never let a protective (-risk)
    # driver outrank a risk-raising (+risk) one: positives win the tie, then
    # |shap|, then input order.
    rerank_order = sorted(
        range(n),
        key=lambda i: (-scores[i], _driver_risk_group(drivers[i]), -abs(drivers[i]["shap"]), i),
    )
    if mode == "fallback" or (
        case_probability is not None and case_probability >= stage1_engine.ACTION_THRESHOLD
    ):
        # Offline lexical fallback (and every high-band patient at/above the 8%
        # action threshold, i.e. the critical/severe demo cases) must not let
        # negative protective drivers crowd the top slots: group all +risk
        # drivers strictly ahead of -risk ones, lens relevance still ordering
        # each group.
        rerank_order = sorted(
            range(n),
            key=lambda i: (_driver_risk_group(drivers[i]), -scores[i], -abs(drivers[i]["shap"]), i),
        )
    ordered: list[dict[str, Any]] = []
    for rank, idx in enumerate(rerank_order, start=1):
        d = drivers[idx]
        ordered.append({
            **d,
            "rerank_score": scores[idx],
            "rerank_rank": rank,
            "shap_rank": shap_ranks[idx],
            "rank_delta": shap_ranks[idx] - rank,
            "clinical_rationale": _driver_rationale(lens, d, scores[idx], rank, shap_ranks[idx]),
        })

    return {
        "lens": lens,
        "query_used": query_used,
        "model": COHERE_RERANK_MODEL,
        "latency_ms": int(round((time.perf_counter() - started) * 1000.0)),
        "mode": mode,
        "ordered_drivers": ordered,
    }


# ---------------------------------------------------------------------------
# Voice command (POST /api/voice-command: transcribe + structured intent router)
# ---------------------------------------------------------------------------

VOICE_PRESET_UTTERANCES: dict[str, str] = {
    "titrate_gupta": (
        "Hold metformin and empagliflozin, reduce glargine to 10 units, and order "
        "q4h point of care glucose"
    ),
    "rerank_renal": "Prioritize risk drivers by renal clearance and kidney injury",
    "hindi_discharge": "Switch to the Hindi patient discharge card",
    "open_thinking": "Open the clinical reasoning audit trace",
    "ask_linagliptin": "Can Mrs. Gupta safely stay on linagliptin with her eGFR of 19?",
}

_VOICE_LANGS = {"hindi": "hi", "punjabi": "pa", "gujarati": "gu", "french": "fr", "english": "en"}
_VOICE_NUMBER_WORDS = {
    "six": 6, "eight": 8, "ten": 10, "twelve": 12,
    "fourteen": 14, "sixteen": 16, "twenty": 20,
}
_VOICE_DRAWERS = {
    "rerank": r"rerank",
    "parse": r"parse|slip|lab sheet",
    "voice": r"voice|dictation|microphone",
    "note": r"\bnote\b",
    "thinking": r"thinking|reasoning|audit trace",
}
_VOICE_LENS = {
    "renal": r"renal|kidney",
    "modifiable": r"modifiable",
    "overnight": r"overnight|nocturnal",
    "shap": r"\bshap\b",
}


def _regex_fallback_plan(transcript: str, case_id: str | None) -> tuple[str, list[dict[str, Any]]]:
    """Deterministic offline intent router: keyword rules -> exact action union.

    Returns (summary, actions) matching the command-a-plus plan shape so the
    endpoint degrades transparently when the Cohere layer is unavailable.
    """

    t = transcript.lower()
    actions: list[dict[str, Any]] = []
    if not t.strip():
        return "Empty transcript: no actions taken.", [{"type": "ask_clinical", "payload": {"question": ""}}]

    def _act(type_: str, **payload: Any) -> None:
        actions.append({"type": type_, "payload": payload})

    is_question = transcript.strip().endswith("?") or re.match(
        r"\s*(can|could|is|are|should|does|do|what|why|how|would)\b", t
    ) is not None

    if is_question:
        _act("ask_clinical", question=transcript.strip())
    else:
        iv: dict[str, Any] = {}
        if re.search(r"\bmetformin\b", t) and re.search(r"\b(hold|stop|pause|discontinue)\b", t):
            iv["hold_metformin"] = True
        if re.search(r"\b(empagliflozin|sglt2|sglt2i)\b", t) and re.search(r"\b(hold|stop|pause|discontinue)\b", t):
            iv["hold_empagliflozin"] = True
        if re.search(r"\b(sulfonylurea|sulphonylurea|glimepiride|gliclazide)\b", t) and re.search(r"\b(hold|stop|pause|discontinue)\b", t):
            iv["hold_sulfonylurea"] = True
        if re.search(r"q4h|q 4 h|every (?:4|four) hours|4 hourly|point of care|poct", t):
            iv["q4h_poct_monitoring"] = True
        # Basal-insulin lever. Accept "10U", "8 u", "12 units", "cut glargine
        # to 10U", number words ("twelve") and "halve" against the case
        # baseline (50%), so the offline router matches the live one.
        m = re.search(
            r"(?:glargine|lantus|basal insulin)[^.]{0,60}?\b(?:to|=|at|:)\s*(\d{1,3})\s*(?:units?\b|u\b)?",
            t,
        )
        if m:
            iv["glargine_units"] = int(m.group(1))
        else:
            m = re.search(
                r"(?:glargine|lantus|basal insulin)[^.]{0,60}?\b(?:to|=|at|:)\s*"
                r"(six|eight|ten|twelve|fourteen|sixteen|twenty)\b",
                t,
            )
            if m:
                iv["glargine_units"] = _VOICE_NUMBER_WORDS[m.group(1)]
        if "glargine_units" not in iv and re.search(r"\b(halve|half)\b", t):
            baseline = _case_features(case_id)
            if baseline is not None and baseline.insulin_glargine_units > 0:
                iv["glargine_units"] = int(round(baseline.insulin_glargine_units / 2.0))
        if iv:
            _act("set_interventions", **iv)

        for lens, pattern in _VOICE_LENS.items():
            if re.search(pattern, t):
                _act("set_driver_lens", lens=lens)
                break

        if "discharge" in t:
            lang = next((code for name, code in _VOICE_LANGS.items() if re.search(rf"\b{name}\b", t)), None)
            _act("switch_view", view="discharge", language=lang)
        elif "workstation" in t:
            _act("switch_view", view="workstation")

        for tab, pattern in _VOICE_DRAWERS.items():
            if re.search(pattern, t):
                _act("open_drawer", tab=tab)
                break

        if not actions:
            for short in ("gupta", "patel", "chen"):
                if re.search(rf"\b{short}\b", t):
                    _act("switch_case", case_id=short)
                    break
        if not actions:
            _act("ask_clinical", question=transcript.strip())

    summary = "Offline parse of the bedside command: " + "; ".join(
        f"{a['type']}({', '.join(f'{k}={v}' for k, v in a['payload'].items() if v is not None) or 'no payload'})"
        for a in actions
    )
    return summary, actions


@app.post("/api/voice-command")
async def voice_command(request: Request) -> dict[str, Any]:
    """Accepts EITHER multipart/form-data (audio file + optional language /
    case_id / preset_id form fields) OR application/json (transcript or
    preset_id). Returns a structured UI action plan."""

    started = time.perf_counter()
    content_type = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    transcript: str | None = None
    preset_id: str | None = None
    case_id: str | None = None
    language = "en"
    force_refresh = False
    models_used: list[str] = []
    transcribed_live_or_cached = False

    service = get_cohere_service()

    if content_type.startswith("multipart/") or content_type.startswith("application/x-www-form-urlencoded"):
        audio_attempted = False
        form = await request.form()
        preset_id = form.get("preset_id") or None
        case_id = form.get("case_id") or None
        language = str(form.get("language") or "en")
        force_refresh = str(form.get("force_refresh") or "").lower() in {"1", "true", "yes"}
        upload = form.get("file") or form.get("audio")
        if upload is not None and getattr(upload, "filename", None):
            audio_attempted = True
            audio_bytes = await upload.read()
            if not audio_bytes:
                raise HTTPException(status_code=422, detail="uploaded audio is empty")
            res = service.transcribe(audio_bytes, language=language, force_refresh=force_refresh)
            if res.text:
                transcript = res.text
                transcribed_live_or_cached = True
                models_used.append(COHERE_TRANSCRIBE_MODEL)
    else:
        audio_attempted = False
        try:
            payload = schemas.VoiceCommandBody.model_validate(await request.json())
        except json.JSONDecodeError as err:
            raise HTTPException(status_code=422, detail=f"invalid JSON body: {err}") from err
        except ValidationError as err:
            raise HTTPException(status_code=422, detail=json.loads(err.json())) from err
        transcript = payload.transcript.strip() if payload.transcript else None
        preset_id = payload.preset_id
        case_id = payload.case_id
        language = payload.language
        force_refresh = payload.force_refresh

    if not transcript and preset_id:
        transcript = VOICE_PRESET_UTTERANCES[preset_id]
    if not transcript:
        if audio_attempted:
            raise HTTPException(
                status_code=503,
                detail="voice transcription is unavailable (Cohere layer down)",
            )
        raise HTTPException(status_code=422, detail="provide an audio file, transcript, or preset_id")

    if case_id:
        resolved_case = _resolve_case_id(case_id)
        if resolved_case not in SYNTHETIC_CASES:
            raise HTTPException(status_code=404, detail=f"unknown case_id: {case_id}")
    else:
        resolved_case = None

    summary = ""
    actions: list[dict[str, Any]] = []
    routed = service.route_voice_intent(transcript, case_id=resolved_case, force_refresh=force_refresh)
    if routed.plan is not None:
        summary = str(routed.plan.get("summary", ""))
        actions = routed.plan.get("actions", []) or []
        mode = "cached" if routed.telemetry.cache_hit else "live"
        models_used.append(COHERE_CHAT_MODEL)
    else:
        summary, actions = _regex_fallback_plan(transcript, resolved_case)
        mode = "fallback"

    return {
        "transcript": transcript,
        "language": language,
        "models_used": models_used,
        "latency_ms": int(round((time.perf_counter() - started) * 1000.0)),
        "summary": summary,
        "actions": actions,
        "mode": mode,
    }


# ---------------------------------------------------------------------------
# Static assets
# ---------------------------------------------------------------------------

_MIME = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".wav": "audio/wav", ".pdf": "application/pdf", ".md": "text/markdown",
}


@app.get("/api/assets/{filename}")
def assets(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=404, detail="asset not found")
    if filename not in ASSET_WHITELIST:
        raise HTTPException(status_code=404, detail="asset not found")
    path = ASSETS_DIR / filename
    if not path.is_file():
        # last-chance regeneration for fresh clones whose startup hook ran
        # before the assets directory existed
        _ensure_demo_assets()
        if not path.is_file():
            raise HTTPException(status_code=404, detail="asset not found")
    return FileResponse(path, media_type=_MIME.get(path.suffix.lower(), "application/octet-stream"))


# ---------------------------------------------------------------------------
# Single-URL hosting: serve the built React SPA from this same FastAPI app
# ---------------------------------------------------------------------------
# Registered last, after every /api/* route, so the catch-all can never shadow
# an API endpoint. When `npm run build` has produced app/frontend/dist, a single
# `cloudflared tunnel --url http://127.0.0.1:8000` exposes the UI *and* the live
# Cohere backend on one HTTPS origin: the browser calls fetch('/api/…')
# same-origin, so there is no CORS preflight and no mixed-content risk. With no
# dist (fresh clone, Vite dev on :5173, Firebase Hosting, pytest) nothing is
# mounted and behaviour is exactly what it was before.

FRONTEND_DIST_DIR = Path(__file__).resolve().parents[1] / "frontend" / "dist"
FRONTEND_INDEX = FRONTEND_DIST_DIR / "index.html"

# Namespaces that must 404 rather than fall through to the SPA shell.
_RESERVED_ROOTS = ("api", "openapi.json", "docs", "redoc")


def _is_reserved_path(full_path: str) -> bool:
    return full_path.split("/", 1)[0] in _RESERVED_ROOTS


if FRONTEND_INDEX.is_file():
    _frontend_assets = FRONTEND_DIST_DIR / "assets"
    if _frontend_assets.is_dir():
        app.mount("/assets", StaticFiles(directory=_frontend_assets), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def frontend_spa(full_path: str) -> FileResponse:
        """Serve a real file from dist when present, else index.html (SPA routing)."""
        if _is_reserved_path(full_path):
            # Unknown /api/* is a genuine 404 — never the SPA shell.
            raise HTTPException(status_code=404, detail="Not Found")
        if full_path:
            candidate = (FRONTEND_DIST_DIR / full_path).resolve()
            # Traversal guard: only files that genuinely live under dist.
            if candidate.is_relative_to(FRONTEND_DIST_DIR.resolve()) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(FRONTEND_INDEX)
