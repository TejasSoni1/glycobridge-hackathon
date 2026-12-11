"""GlycoBridge FastAPI backend: Stage 1 CDS + Cohere Stage 2 agents.

Endpoints (CORS allow_origins=['*']):
- GET  /api/health                 liveness, assets, case list + Cohere health_check probe
- GET  /api/cases                  demo case switcher payload
- POST /api/analyze-note           Stage 1 card + RAG-grounded physician synthesis
- POST /api/counterfactual         intervention re-scoring with cited rationale
- POST /api/reasoning-audit        thinking trace, tool calls, rerank telemetry
- POST /api/parse-document         upload image -> parse-v5.0 markdown + SI fields
- POST /api/parse-sample-slip      parse the bundled Indian lab slip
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
import time
import wave
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field, ValidationError

from app.backend import schemas, stage1_engine
from app.backend.cohere_service import (
    COHERE_FAST_CHAT_MODEL,
    COHERE_TRANSCRIBE_MODEL,
    COHERE_TRANSLATE_MODEL,
    COHERE_CHAT_MODEL,
    COHERE_RERANK_MODEL,
    get_cohere_service,
)
from app.backend import discharge_i18n, guidelines_rag
from app.backend.schemas import (
    AnalyzeNoteRequest,
    Interventions,
    PatientFeatures,
    StrictRequestModel,
)
from app.backend.synthetic_cases import SYNTHETIC_CASES, get_case, list_cases

__all__ = ["app"]

logger = logging.getLogger("glycobridge.api")

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LAB_SLIP_PATH = ASSETS_DIR / "sample_indian_lab_slip.png"
ROUNDING_WAV_PATH = ASSETS_DIR / "sample_bedside_rounding.wav"
ASSET_WHITELIST = {"sample_indian_lab_slip.png", "sample_bedside_rounding.wav"}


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
    title="GlycoBridge API — Inpatient Hypoglycemia CDS (Canada-India)",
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
    return "glycobridge-stage1 (HDN GIM aligned)"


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
    "You are GlycoBridge, an inpatient hypoglycemia clinical decision support assistant. "
    "Answer ONLY from the provided documents. Use Canadian SI units (mmol/L). "
    "Cite the provided guideline documents inline (native citations) wherever a claim relies "
    "on a passage, add mg/dL in parentheses when helpful, and never invent thresholds that "
    "are not in the documents."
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
                    "Write the physician-facing synthesis covering, in order: "
                    "(1) interpretation of this risk; (2) medication review against sick-day rules "
                    "(SADMANS) — hold/reduce decisions for this patient; (3) a glucose monitoring plan; "
                    "(4) exactly 3 concrete next steps for the team."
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


def _lab_orders(stage1: schemas.Stage1Prediction) -> list[dict[str, Any]]:
    imputed = {i.field for i in stage1.imputed_fields}
    return [
        {
            "order": o.name,
            "rationale": o.rationale,
            "narrows_interval": o.narrows_ci_by > 0,
            "imputed": any(o.code.lower() in f.lower() for f in imputed),
        }
        for o in stage1.active_lab_orders
    ]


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
    # Stage 1 artifact provenance: proves the HDN-trained weights actually loaded.
    try:
        exported = stage1_engine.load_exported_model()
        meta = stage1_engine._model_metadata(exported) if hasattr(stage1_engine, "_model_metadata") else None
        payload["stage1_metrics"] = {
            "artifact_loaded": exported is not None,
            "artifact_path": str(getattr(stage1_engine, "EXPORTED_MODEL_PATH", "")),
            **(meta.model_dump() if meta is not None else {}),
        }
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
# Guided demo manifest (static, deterministic, zero Cohere calls)
# ---------------------------------------------------------------------------

_DEMO_MANIFEST_ACTS: list[dict[str, Any]] = [
    {
        "id": "risk-reveal",
        "index": 1,
        "title": "Risk Reveal",
        "headline": "4.3 mmol/L looks normal — until you see her baseline",
        "default_case_id": "mrs-gupta",
        "cohere_models": ["embed-v5.0-pro", "rerank-v5.0-pro", "command-a-plus-05-2026"],
        "endpoints": ["/api/analyze-note"],
        "presenter_cue": "Reveal SHR 0.53 and the 44.8% HDN-trained verdict",
        "optional_live_intake": ["parse-slip", "voice-note"],
    },
    {
        "id": "lens-rerank",
        "index": 2,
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
        "title": "Bedside Orders",
        "headline": "Four bedside levers take her from 44.8% to 25.6% — each scored on its own",
        "default_case_id": "mrs-gupta",
        "cohere_models": ["rerank-v5.0-pro", "command-a-plus-05-2026"],
        "endpoints": ["/api/counterfactual"],
        "presenter_cue": "Hold metformin, hold empagliflozin, glargine 16→8 U, q4h POCT: show each per-lever delta",
    },
    {
        "id": "patient-bridge",
        "index": 4,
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
        "title": "Glass Box",
        "headline": "Every number traced: Stage 1 tool call, rerank order, cache hits and voice intent",
        "default_case_id": "mrs-gupta",
        "cohere_models": ["north-internal-experimental", "command-a-plus-05-2026", "cohere-transcribe-03-2026"],
        "endpoints": ["/api/reasoning-audit", "/api/voice-command"],
        "presenter_cue": "Open the audit trace, then dictate 'switch to the renal lens' and watch the plan apply",
    },
]


@app.get("/api/demo-manifest")
def demo_manifest() -> dict[str, Any]:
    """The 5-act guided demo, served from the backend of record (deterministic)."""

    manifest = schemas.DemoManifestResponse(
        demo_title="GlycoBridge Guided Demo",
        estimated_minutes=3.5,
        acts=[schemas.DemoManifestAct(**act) for act in _DEMO_MANIFEST_ACTS],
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
        "conformal_interval_90": stage1.conformal_interval_90,
        "severity": _SEVERITY_BAND.get(stage1.risk_band, "info"),
        "peak_risk_window": stage1.peak_risk_window,
        "cohort_percentile": cohort_percentile,
        "gim_median": prevalence,
        "action_threshold": 0.15,
        "shr": _shr_metrics(stage1),
        "hazard": _hazard_points(stage1),
        "drivers": _drivers(stage1),
        "guardrails": _guardrails(stage1),
        "lab_orders": _lab_orders(stage1),
        "citations": _citations(passages, rerank_tel),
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
    payload: dict[str, Any] = {
        # frozen CounterfactualResponse fields (exact schema names)
        **result.model_dump(mode="json"),
        # presentation fields
        "probability": result.simulated_probability_72h,
        "delta_pts": round(result.delta * 100),
        "interval": result.conformal_interval_90,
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
        payload["rationale_citations"] = _citations(passages)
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
                    "sentences. Support each management claim by quoting the exact sentence "
                    "from the provided documents; anchor every claim to a document passage. "
                    f"Deterministic audit trail:\n"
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
            # The model sometimes name-drops guidelines in prose without native
            # spans; the retrieved evidence still backs the audit trail.
            citations = [
                schemas.CitationSpan(
                    start=0, end=0, text=p.text[:280], passage_id=p.id, source=p.source
                )
                for p in passages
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
    return _transcript_payload(res.text, lang, duration_s, [res.telemetry])


# ---------------------------------------------------------------------------
# Translate discharge (north-small-translate-1.0: hi / pa / gu / fr)
# ---------------------------------------------------------------------------

_LANGUAGE_NAMES = {"en": "English", "hi": "Hindi", "pa": "Punjabi", "gu": "Gujarati", "fr": "French"}

# Section headers, translated per target language so the structured discharge
# card is never half-English (matches app/frontend/src/data/fallbackData.ts).
_CARD_HEADING_TRANSLATIONS: dict[str, dict[str, str]] = {
    "hi": {
        "paused_meds_heading": "अस्पताल में रोकी गई दवाइयाँ",
        "warning_heading": "कम रक्त शुगर (4.0 mmol/L से कम) के लक्षण",
        "rescue_heading": "15 ग्राम तेज़ चीनी — अभी कोई एक लें",
    },
    "pa": {
        "paused_meds_heading": "ਹਸਪਤਾਲ ਵਿੱਚ ਰੋਕੀਆਂ ਦਵਾਈਆਂ",
        "warning_heading": "ਖੂਨ ਵਿੱਚ ਸ਼ੱਕਰ ਘੱਟ (4.0 mmol/L ਤੋਂ ਘੱਟ) ਦੇ ਲੱਛਣ",
        "rescue_heading": "15 ਗ੍ਰਾਮ ਤੇਜ਼ ਖੰਡ — ਹੁਣੇ ਕੋਈ ਇੱਕ ਲਓ",
    },
    "gu": {
        "paused_meds_heading": "હોસ્પિટલમાં બંધ કરેલી દવાઓ",
        "warning_heading": "લોહીમાં ખાંડ ઓછી (4.0 mmol/L થી ઓછી) નાં લક્ષણો",
        "rescue_heading": "15 ગ્રામ ઝડપી ખાંડ — હમણાં કોઈ એક લો",
    },
    "fr": {
        "paused_meds_heading": "Médicaments suspendus à l’hôpital",
        "warning_heading": "Signes d’hypoglycémie (moins de 4,0 mmol/L)",
        "rescue_heading": "15 g de glucides rapides — prenez-en UN maintenant",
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
    features: PatientFeatures, stage1: schemas.Stage1Prediction,
) -> str:
    """Grade-6 plain summary: risk in plain words + what changed in hospital."""

    p = stage1.probability_72h * 100
    band = stage1.risk_band
    changed: list[str] = []
    if features.home_metformin and features.egfr_ml_min < 30:
        changed.append("metformin was paused because your kidneys are struggling")
    if features.home_sglt2i and features.poor_po_intake:
        changed.append("empagliflozin was paused while you are not eating properly")
    if features.home_sulfonylurea:
        changed.append("your sulfonylurea tablet was paused because it can push your sugar too low")
    if features.insulin_glargine_units > 0 and features.poor_po_intake:
        changed.append("your long-acting insulin was reduced while you eat less than usual")
    changed_text = "; ".join(changed) if changed else "your diabetes medicines were reviewed"
    return (
        f"While you are in hospital, your chance of a low blood sugar over the next 3 days is "
        f"about {p:.0f}% ({band} risk) - higher than usual because you are unwell and eating less. "
        f"While you were here, {changed_text}. "
        "Nurses will check your finger-prick sugar every 4 hours and your team will review your "
        "medicines every day until you are eating normally again."
    )


_EN_WARNINGS: dict[str, str] = {
    "symptoms": "Feeling shaky, sweaty, confused, dizzy or very hungry",
    "fingerprick": "A finger-prick sugar under 4.0 mmol/L (70 mg/dL)",
    "vomiting": "Vomiting or unable to keep fluids down for more than half a day",
    "sglt2i": "Stomach pain, fast breathing or feeling very unwell while on empagliflozin (tell staff immediately)",
    "severe": "SEVERE: unable to swallow or unresponsive - this is an emergency, call for help at once",
}
_EN_MEDS: dict[str, tuple[str, str]] = {
    "metformin": ("Metformin", "Paused while your kidneys are unwell. Do not restart until your doctor says so."),
    "empagliflozin": ("Empagliflozin", "Paused while you are not eating or drinking normally."),
    "sulfonylurea": ("Glimepiride (sulfonylurea)", "Paused: it can drop your sugar dangerously low while you are unwell."),
    "glargine": ("Insulin glargine", "Dose reduced while you eat less than usual; your team will tell you the new dose."),
}
_WHEN_TO_SEEK_HELP_EN = (
    "Treat a glucose below 4.0 mmol/L right away with 15 g of fast-acting carbohydrate "
    "(juice or glucose tablets), then recheck your sugar in 15 minutes and repeat once if "
    "it is still below 4.0 mmol/L. Call your care team for help if you have 2 episodes in "
    "one day, cannot keep fluids down, or feel confused or very unwell."
)


def _discharge_card_en(
    case_id: str, med_keys: list[str], warning_keys: list[str],
) -> dict[str, Any]:
    """Structured English card; keys index the pre-localized scaffold."""

    return {
        "language": "en",
        "language_name": "English",
        "title": "Your Diabetes Discharge Card",
        "patient_line": f"Prepared for {discharge_i18n.patient_name(case_id)} (synthetic teaching case).",
        "paused_meds_heading": "Medications Paused in Hospital",
        "paused_meds": [{"med": _EN_MEDS[k][0], "instruction": _EN_MEDS[k][1]} for k in med_keys],
        "warning_heading": "Warning signs of low blood sugar (below 4.0 mmol/L)",
        "warning_items": [_EN_WARNINGS[k] for k in warning_keys],
        "emergency_line": "Call 911 (Canada) or 108 (India) if you are confused, cannot swallow, or faint.",
        "when_to_seek_help": _WHEN_TO_SEEK_HELP_EN,
        "rescue_heading": "15 g fast-carb rescue — take ONE of these now",
        "rescue_note": "Take ONE of the fast-sugar options below, then recheck your sugar after 15 minutes. Repeat once if it is still under 4.0 mmol/L.",
        "rescue_items": [
            {"item": "Glucose tablets", "amount": "15 g (about 3 tablets)"},
            {"item": "Fruit juice", "amount": "120 mL (half a cup)"},
            {"item": "Sugar in water", "amount": "3 teaspoons in a glass"},
        ],
        "recheck_line": "Check your sugar before breakfast and before bed until your follow-up visit.",
        "footer_note": "This card is teaching material for the GlycoBridge demo - not a substitute for medical advice.",
    }


def _card_keys(features: PatientFeatures | None) -> tuple[list[str], list[str]]:
    """(paused-med keys, warning keys) for a case; generic card when no features."""

    if features is None:
        return [], ["symptoms", "fingerprick", "vomiting", "severe"]
    meds: list[str] = []
    if features.home_metformin and features.egfr_ml_min < 30:
        meds.append("metformin")
    if features.home_sglt2i and features.poor_po_intake:
        meds.append("empagliflozin")
    if features.home_sulfonylurea:
        meds.append("sulfonylurea")
    if features.insulin_glargine_units > 0 and features.poor_po_intake:
        meds.append("glargine")
    warnings = ["symptoms", "fingerprick", "vomiting"]
    if features.home_sglt2i:
        warnings.append("sglt2i")
    warnings.append("severe")
    return meds, warnings


def _localize_card(
    card: dict[str, Any], med_keys: list[str], warning_keys: list[str], lang: str, case_id: str,
) -> None:
    t = discharge_i18n.CARD_I18N[lang]
    card.update(_CARD_HEADING_TRANSLATIONS[lang])
    card["language"] = lang
    card["language_name"] = _LANGUAGE_NAMES[lang]
    card["title"] = t["title"]
    card["patient_line"] = t["patient_line"].format(name=discharge_i18n.patient_name(case_id, lang))
    card["paused_meds"] = [{"med": t["meds"][k][0], "instruction": t["meds"][k][1]} for k in med_keys]
    card["warning_items"] = [t["warnings"][k] for k in warning_keys]
    for field in ("when_to_seek_help", "emergency_line", "rescue_note", "recheck_line", "footer_note"):
        card[field] = t[field]
    card["rescue_items"] = [{"item": item, "amount": amount} for item, amount in t["rescue_items"]]


def _card_lines(card: dict[str, Any]) -> list[str]:
    lines = [card["title"], card["patient_line"], card["paused_meds_heading"]]
    lines += [f"{p['med']}: {p['instruction']}" for p in card["paused_meds"]]
    lines += [card["warning_heading"], *card["warning_items"], card["when_to_seek_help"],
              card["emergency_line"], card["rescue_heading"], card["rescue_note"]]
    lines += [f"{r['item']}: {r['amount']}" for r in card["rescue_items"]]
    lines += [card["recheck_line"], card["footer_note"]]
    return lines


_NUMBERED_LINE = re.compile(r"^\s*(\d+)\s*[.)]\s*(.+?)\s*$")


def _parse_numbered(text: str, n: int) -> list[str] | None:
    """Lines '1. …' … 'n. …' back into a list; None unless every item is present."""

    found: dict[int, str] = {}
    for line in text.splitlines():
        m = _NUMBERED_LINE.match(line)
        if m and 1 <= int(m.group(1)) <= n:
            found.setdefault(int(m.group(1)), m.group(2))
    if len(found) != n:
        return None
    return [found[i] for i in range(1, n + 1)]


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
    if features is not None:
        stage1 = _stage1_predict(features, case_id)
        summary = text or _plain_summary_from_stage1(features, stage1)
    else:
        summary = text
    med_keys, warning_keys = _card_keys(features)
    card = _discharge_card_en(case_id, med_keys, warning_keys)

    summary_text = summary
    translation_mode = "live"
    if lang != "en":
        english_instructions = [p["instruction"] for p in card["paused_meds"]]
        _localize_card(card, med_keys, warning_keys, lang, case_id)
        # One batched live call for the dynamic strings; the scaffold is static.
        dynamic = [s for s in [summary] if s] + english_instructions
        numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(dynamic, start=1))
        res = get_cohere_service().translate(numbered, target_language=lang, force_refresh=body.force_refresh)
        parsed = _parse_numbered(res.text, len(dynamic)) if res.telemetry.success and dynamic else None
        if parsed is not None:
            translation_mode = "cached" if res.telemetry.cache_hit else "live"
            if summary:
                summary_text, parsed = parsed[0], parsed[1:]
            for med, instruction in zip(card["paused_meds"], parsed):
                med["instruction"] = instruction
        else:
            translation_mode = "fallback"
            summary_text = ""
    translated_text = "\n".join([s for s in [summary_text] if s] + _card_lines(card))

    return {
        # frozen DischargeCardResponse fields
        "case_id": case_id,
        "language": lang,
        "plain_summary": summary,
        "warning_signs": card["warning_items"],
        "when_to_seek_help": card["when_to_seek_help"],
        "translated_text": translated_text,
        "translation_model": COHERE_TRANSLATE_MODEL,
        # presentation fields
        **card,
        "summary_text": summary_text,
        "translation_mode": translation_mode,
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


def _resolve_lens_drivers(body: schemas.RerankDriversRequest) -> tuple[str, list[dict[str, Any]]]:
    """Driver list for the request: explicit drivers win, else the (alias
    resolved) case's Stage 1 prediction. Returns (canonical case_id or '', drivers)."""

    resolved_id = ""
    if body.case_id:
        resolved_id = _resolve_case_id(body.case_id)
        if resolved_id not in SYNTHETIC_CASES:
            raise HTTPException(status_code=404, detail=f"unknown case_id: {body.case_id}")
    if body.drivers:
        drivers = [_normalize_driver(d) for d in body.drivers if d.feature]
        if drivers:
            return resolved_id, drivers
    if not body.case_id:
        raise HTTPException(status_code=422, detail="provide case_id or a non-empty drivers list")
    try:
        stage1 = _stage1_predict(get_case(resolved_id).features, resolved_id)
    except KeyError as err:
        raise HTTPException(status_code=404, detail=str(err)) from err
    drivers = [_normalize_driver(schemas.RerankDriverInput(**d.model_dump())) for d in stage1.top_drivers]
    if not drivers:
        raise HTTPException(status_code=422, detail=f"case {resolved_id} produced no drivers to re-rank")
    return resolved_id, drivers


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

    resolved_id, drivers = _resolve_lens_drivers(body)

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

    # Lens ranks: 1..N by relevance score (ties broken by |shap| then input order)
    rerank_order = sorted(range(n), key=lambda i: (-scores[i], -abs(drivers[i]["shap"]), i))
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


_NUMBER_WORDS = {
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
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
        dose = rf"(\d{{1,3}}|{'|'.join(sorted(_NUMBER_WORDS, key=len, reverse=True))})"
        m = re.search(
            rf"(?:glargine|lantus|basal insulin)[^.]{{0,60}}?\b(?:to|=|at)\s*{dose}\s*(?:units?\b|u\b)", t
        ) or re.search(rf"\b(?:reduce|cut|lower|decrease)\b[^.]{{0,30}}?(?:glargine|lantus|basal insulin) to\s*{dose}\b", t)
        if m:
            raw = m.group(1)
            iv["glargine_units"] = int(raw) if raw.isdigit() else _NUMBER_WORDS[raw]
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
