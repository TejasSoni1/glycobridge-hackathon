"""Suraksha ward command centre — 4 synthetic GIM wards, 35 beds, zero PHI.

The demo floor mirrors a Canadian General Internal Medicine unit:

* ``4A`` North GIM - 10 single bay rooms (Rooms 4A-01 … 4A-10)
* ``4B`` South GIM - 10 single bay rooms (Rooms 4B-01 … 4B-10)
* ``4C`` East Acute - 8 beds in two 4-bed bays (4C-01 … 4C-08)
* ``4D`` West Observation - 7 beds: one 4-bed bay + 3 single rooms

Three hero beds are anchored to the live Stage 1 engine scores of the bundled
synthetic teaching cases (Mrs. Gupta 4A-03, Mrs. Chen 4A-07, Mr. Patel 4B-02),
so the ward map can never drift from the model. Every other row is a fictional
teaching label with a hand-set probability calibrated onto the real GlucoGuard
scale (2.5% inpatient GIM base rate): 3 critical (>= 0.15), 3 severe
(0.08-0.15), 6 moderate (0.04-0.08) and 23 low (< 0.04).

ZERO-PHI: every name, diagnosis and lab value here is invented for the
hackathon. No Health Data Nexus row, MRN, date of birth or chart text is
reproduced. Monitoring cadence is derived from the probability, never stored
independently, so tier and cadence can never disagree.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from app.backend import stage1_engine
from app.backend.schemas import WardBed, WardSummary
from app.backend.synthetic_cases import get_case

__all__ = [
    "WARD_IDS",
    "list_wards",
    "list_beds",
    "ward_floor",
    "get_bed",
    "get_bed_by_id",
    "counts_for",
]

WARD_IDS: tuple[str, ...] = ("4A", "4B", "4C", "4D")

_WARDS: tuple[dict[str, Any], ...] = (
    {
        "id": "4A",
        "name": "4A · North GIM",
        "subtitle": "General Internal Medicine · 10 single bay rooms",
        "attending": "Dr. R. Whitfield",
    },
    {
        "id": "4B",
        "name": "4B · South GIM",
        "subtitle": "General Internal Medicine · 10 single bay rooms",
        "attending": "Dr. S. Ahuja",
    },
    {
        "id": "4C",
        "name": "4C · East Acute",
        "subtitle": "Acute Medical Unit · two 4-bed bays",
        "attending": "Dr. M. Osei",
    },
    {
        "id": "4D",
        "name": "4D · West Observation",
        "subtitle": "Short-stay observation · 4-bed bay + 3 single rooms",
        "attending": "Dr. L. Fontaine",
    },
)

# Clinician-facing paraphrase of the live Stage 1 top-driver labels: three crisp
# 3-5 word strings per hero bed. Keys are the exact engine labels; unknown
# labels fall back to the first five words.
_DRIVER_COPY: dict[str, str] = {
    "Admission glucose below 6.0 mmol/L": "Admission glucose below 6.0",
    "Basal insulin dose x renal impairment": "Basal insulin × renal impairment",
    "Basal insulin x CKD": "Basal insulin × CKD",
    "SGLT2 inhibitor x poor oral intake": "SGLT2i × poor oral intake",
    "Sulfonylurea x eGFR <30 interaction": "Sulfonylurea × eGFR < 30",
    "Home sulfonylurea on board": "Home sulfonylurea on board",
    "Poor oral intake": "Poor oral intake, 2 days",
    "Female sex": "Female sex, age 59",
    "Low serum albumin": "Low serum albumin",
    "NT-proBNP (log scale)": "NT-proBNP elevation",
    # GlucoGuard ensemble model attributions (glucoguard-ensemble-v1)
    "Admission serum glucose": "Admission serum glucose",
    "eGFR below 30 (severe CKD)": "eGFR < 30, CKD 4-5",
    "Hemoglobin": "Hemoglobin low, anemia",
    "Creatinine": "Creatinine elevated, AKI",
    "On metformin": "Metformin on board",
    "On sglt2": "SGLT2i on board",
    "On insulin": "Insulin on board",
    "On sulfonylurea": "Sulfonylurea on board",
    "On dpp4": "DPP-4i on board",
}


def _crisp_driver(label: str) -> str:
    copied = _DRIVER_COPY.get(label)
    if copied:
        return copied
    words = label.replace(" x ", " × ").strip().rstrip(".").split()
    return " ".join(words[:5])


@lru_cache(maxsize=3)
def _anchor_prediction(case_id: str):
    """Live Stage 1 prediction for a bundled hero case (cached per process)."""

    case = get_case(case_id)
    return case.features, stage1_engine.predict_hypoglycemia(case.features, case_id=case_id)


def _tier(probability: float) -> str:
    return stage1_engine.compute_monitoring_cadence(probability)["tier"]


def _default_peak(tier: str) -> str:
    if tier in {"critical", "severe"}:
        return "8-24h"
    return "24-72h"


def _make_bed(
    bed_id: str,
    patient_name: str,
    age_sex: str,
    diagnosis: str,
    probability_72h: float,
    admission_glucose_mmol: float,
    egfr: float,
    top_drivers: list[str],
    *,
    case_id: str | None = None,
    peak_window: str | None = None,
) -> WardBed:
    probability = round(float(probability_72h), 4)
    cadence = stage1_engine.compute_monitoring_cadence(probability)
    tier = cadence["tier"]
    ward = bed_id.split("-", 1)[0]
    return WardBed(
        bed_id=bed_id,
        room=bed_id,
        ward=ward,
        patient_name=patient_name,
        age_sex=age_sex,
        diagnosis=diagnosis,
        case_id=case_id,
        probability_72h=probability,
        risk_score_100=stage1_engine.compute_risk_score_100(probability),
        risk_tier=tier,
        peak_window=peak_window or _default_peak(tier),
        admission_glucose_mmol=admission_glucose_mmol,
        egfr=egfr,
        top_drivers=top_drivers,
        monitoring_cadence=cadence,
        sms_alert_recommended=tier in {"critical", "severe"},
    )


def _anchor_bed(bed_id: str, case_id: str, diagnosis: str) -> WardBed:
    features, prediction = _anchor_prediction(case_id)
    drivers = [_crisp_driver(item.label) for item in prediction.top_drivers[:3]]
    return _make_bed(
        bed_id,
        patient_name={
            "mrs-gupta": "Mrs. Gupta",
            "mr-patel": "Mr. Patel",
            "mrs-chen": "Mrs. Chen",
        }[case_id],
        age_sex=f"{features.age_years}{features.sex}",
        diagnosis=diagnosis,
        probability_72h=prediction.probability_72h,
        admission_glucose_mmol=features.admission_glucose_mmol,
        egfr=features.egfr_ml_min,
        top_drivers=drivers,
        case_id=case_id,
        peak_window=prediction.peak_risk_window,
    )


@lru_cache(maxsize=1)
def _bed_template() -> tuple[WardBed, ...]:
    """Build the 35 synthetic beds once (hero probabilities are live)."""

    return (
        # ------------------------- 4A · North GIM (10) -------------------------
        _make_bed(
            "4A-01", "Mr. Okafor", "74M",
            "Sepsis + T2DM · poor oral intake",
            0.118, 4.4, 21,
            ["Sepsis × basal insulin", "Poor oral intake, 3 days", "eGFR < 30"],
        ),
        _make_bed(
            "4A-02", "Ms. Tremblay", "66F",
            "COPD exacerbation · steroid hyperglycaemia",
            0.058, 6.2, 52,
            ["Prednisone 40 mg daily", "Metformin × eGFR 52", "Variable oral intake"],
        ),
        _anchor_bed(
            "4A-03", "mrs-gupta",
            "ADHF + CKD 4 · SGLT2i and basal insulin on board",
        ),
        _make_bed(
            "4A-04", "Mr. Lévesque", "58M",
            "Cellulitis · diet-controlled T2DM",
            0.026, 7.1, 81,
            ["Diet-controlled T2DM, stable", "Regular diet, tolerating", "No hypoglycemic agents"],
        ),
        _make_bed(
            "4A-05", "Mrs. Kaur", "71F",
            "ADHF + CKD 3b · basal insulin",
            0.068, 5.6, 41,
            ["Basal insulin × CKD 3b", "Loop diuretic IV", "Reduced oral intake"],
        ),
        _make_bed(
            "4A-06", "Mr. Roy", "63M",
            "Pneumonia · metformin held",
            0.033, 7.4, 74,
            ["Metformin held on admission", "Regular diet, tolerating", "eGFR 74 mL/min"],
        ),
        _anchor_bed(
            "4A-07", "mrs-chen",
            "Cellulitis · elective GIM workup, metformin monotherapy",
        ),
        _make_bed(
            "4A-08", "Ms. MacDonald", "49F",
            "GIM workup · no glucose-lowering agents",
            0.014, 8.0, 92,
            ["No hypoglycemic agents", "Regular diet, tolerating", "eGFR 92 mL/min"],
        ),
        _make_bed(
            "4A-09", "Mr. Singh", "77M",
            "AKI on CKD + sulfonylurea · poor intake",
            0.072, 5.0, 27,
            ["Sulfonylurea × AKI", "eGFR < 30", "Poor oral intake, 2 days"],
        ),
        _make_bed(
            "4A-10", "Mrs. Bianchi", "69F",
            "UTI · T2DM on metformin",
            0.031, 7.6, 66,
            ["Metformin monotherapy, stable", "Regular diet, tolerating", "eGFR 66 mL/min"],
        ),
        # ------------------------- 4B · South GIM (10) -------------------------
        _make_bed(
            "4B-01", "Mr. Nguyen", "70M",
            "GI bleed · NPO for endoscopy",
            0.066, 5.3, 44,
            ["NPO for endoscopy", "Basal insulin × CKD", "Reduced oral intake"],
        ),
        _anchor_bed(
            "4B-02", "mr-patel",
            "AKI-on-CKD after vomiting · transfer from Mumbai",
        ),
        _make_bed(
            "4B-03", "Mrs. Ahmed", "61F",
            "Cholecystitis · T2DM on metformin",
            0.029, 7.9, 77,
            ["Metformin monotherapy, stable", "Regular diet, tolerating", "eGFR 77 mL/min"],
        ),
        _make_bed(
            "4B-04", "Mr. Dubois", "55M",
            "Alcohol withdrawal · no diabetes",
            0.016, 8.3, 88,
            ["No diabetes, no insulin", "Regular diet, tolerating", "Thiamine withdrawal protocol"],
        ),
        _make_bed(
            "4B-05", "Ms. Sharma", "68F",
            "CKD 4 + basal insulin · poor intake",
            0.106, 5.8, 24,
            ["Basal insulin × CKD 4", "eGFR < 30", "Reduced oral intake"],
        ),
        _make_bed(
            "4B-06", "Mr. Wilson", "72M",
            "COPD · prednisone taper",
            0.035, 7.0, 63,
            ["Prednisone taper, day 3", "Metformin × eGFR 63", "Regular diet, tolerating"],
        ),
        _make_bed(
            "4B-07", "Mrs. Garcia", "64F",
            "Pneumonia · T2DM",
            0.024, 7.5, 70,
            ["Metformin monotherapy, stable", "Regular diet, tolerating", "eGFR 70 mL/min"],
        ),
        _make_bed(
            "4B-08", "Mr. Zhao", "60M",
            "Pancreatitis · T2DM, no insulin",
            0.033, 6.9, 79,
            ["Reduced oral intake", "No insulin or SU", "eGFR 79 mL/min"],
        ),
        _make_bed(
            "4B-09", "Ms. Osei", "52F",
            "Anaemia workup · observation",
            0.018, 8.1, 90,
            ["No hypoglycemic agents", "Regular diet, tolerating", "eGFR 90 mL/min"],
        ),
        _make_bed(
            "4B-10", "Mr. Kowalski", "75M",
            "Delirium + T2DM · medication review",
            0.034, 6.7, 58,
            ["Metformin × eGFR 58", "Variable oral intake", "Age > 70 years"],
        ),
        # ------------------------ 4C · East Acute (8) --------------------------
        _make_bed(
            "4C-01", "Mr. Haddad", "67M",
            "AF with rapid ventricular response",
            0.021, 7.8, 83,
            ["No insulin or SU", "Regular diet, tolerating", "eGFR 83 mL/min"],
        ),
        _make_bed(
            "4C-02", "Mrs. Silva", "73F",
            "Sepsis + T2DM on gliclazide",
            0.184, 5.5, 38,
            ["Sulfonylurea × sepsis", "eGFR 38 mL/min", "Reduced oral intake"],
        ),
        _make_bed(
            "4C-03", "Mr. Brown", "50M",
            "Chest pain rule-out · observation",
            0.013, 8.4, 94,
            ["No diabetes, no insulin", "Regular diet, tolerating", "eGFR 94 mL/min"],
        ),
        _make_bed(
            "4C-04", "Ms. Patel", "45F",
            "Asthma exacerbation · steroids",
            0.017, 8.6, 98,
            ["No hypoglycemic agents", "Regular diet, tolerating", "eGFR 98 mL/min"],
        ),
        _make_bed(
            "4C-05", "Mr. Ibrahim", "62M",
            "Cirrhosis + T2DM · poor intake",
            0.062, 7.2, 61,
            ["Metformin held on admission", "Reduced oral intake", "eGFR 61 mL/min"],
        ),
        _make_bed(
            "4C-06", "Mrs. Thompson", "70F",
            "Hip fracture · NPO, basal insulin",
            0.101, 6.0, 49,
            ["NPO for procedure", "Basal insulin × CKD", "Age > 70 years"],
        ),
        _make_bed(
            "4C-07", "Mr. Ali", "56M",
            "Syncope · no diabetes",
            0.019, 8.2, 87,
            ["No diabetes, no insulin", "Regular diet, tolerating", "eGFR 87 mL/min"],
        ),
        _make_bed(
            "4C-08", "Ms. Fortin", "59F",
            "Cellulitis + T2DM",
            0.030, 7.7, 72,
            ["Metformin monotherapy, stable", "Regular diet, tolerating", "eGFR 72 mL/min"],
        ),
        # --------------------- 4D · West Observation (7) -----------------------
        _make_bed(
            "4D-01", "Mr. Moreau", "48M",
            "Chest pain observation",
            0.015, 8.5, 95,
            ["No diabetes, no insulin", "Regular diet, tolerating", "eGFR 95 mL/min"],
        ),
        _make_bed(
            "4D-02", "Mrs. Wong", "65F",
            "TIA observation · T2DM",
            0.023, 7.9, 76,
            ["Metformin monotherapy, stable", "Regular diet, tolerating", "eGFR 76 mL/min"],
        ),
        _make_bed(
            "4D-03", "Mr. Fernández", "57M",
            "Dehydration + T2DM",
            0.055, 7.1, 68,
            ["Reduced oral intake", "Metformin × eGFR 68", "Regular diet, tolerating"],
        ),
        _make_bed(
            "4D-04", "Ms. Kapoor", "41F",
            "Migraine observation",
            0.012, 8.8, 99,
            ["No diabetes, no insulin", "Regular diet, tolerating", "eGFR 99 mL/min"],
        ),
        _make_bed(
            "4D-05", "Mr. Stewart", "71M",
            "COPD observation",
            0.034, 7.6, 64,
            ["No insulin or SU", "Regular diet, tolerating", "eGFR 64 mL/min"],
        ),
        _make_bed(
            "4D-06", "Mrs. Nakamura", "63F",
            "Post-procedure observation",
            0.020, 8.0, 82,
            ["No hypoglycemic agents", "Regular diet, tolerating", "eGFR 82 mL/min"],
        ),
        _make_bed(
            "4D-07", "Mr. Bouchard", "66M",
            "Cellulitis observation",
            0.027, 7.4, 71,
            ["Metformin monotherapy, stable", "Regular diet, tolerating", "eGFR 71 mL/min"],
        ),
    )


def counts_for(beds: list[dict[str, Any]]) -> dict[str, int]:
    """Tier census for a list of serialised beds."""

    return {
        "total": len(beds),
        "critical": sum(1 for bed in beds if bed["risk_tier"] == "critical"),
        "severe": sum(1 for bed in beds if bed["risk_tier"] == "severe"),
        "moderate": sum(1 for bed in beds if bed["risk_tier"] == "moderate"),
        "low": sum(1 for bed in beds if bed["risk_tier"] == "low"),
    }


def list_beds(ward: str | None = None) -> list[dict[str, Any]]:
    """Serialised beds in floor order, optionally restricted to one ward."""

    beds = [bed.model_dump(mode="json") for bed in _bed_template()]
    if ward:
        beds = [bed for bed in beds if bed["ward"] == ward]
    return beds


def list_wards() -> list[dict[str, Any]]:
    """Ward header cards with their per-ward tier census."""

    beds = list_beds()
    wards: list[dict[str, Any]] = []
    for spec in _WARDS:
        ward_beds = [bed for bed in beds if bed["ward"] == spec["id"]]
        counts = counts_for(ward_beds)
        wards.append(
            WardSummary(
                **spec,
                total_beds=counts["total"],
                critical_count=counts["critical"],
                severe_count=counts["severe"],
                moderate_count=counts["moderate"],
                low_count=counts["low"],
            ).model_dump(mode="json")
        )
    return wards


def ward_floor(ward: str | None = None) -> dict[str, Any]:
    """``GET /api/ward-floor`` payload: wards, beds and the tier census."""

    beds = list_beds(ward)
    ward_ids = {bed["ward"] for bed in beds}
    return {
        "wards": [row for row in list_wards() if row["id"] in ward_ids],
        "beds": beds,
        "counts": counts_for(beds),
    }


def get_bed(ward: str, room: str) -> dict[str, Any] | None:
    """Look up one bed by ward + room label."""

    for bed in list_beds(ward):
        if bed["room"] == room or bed["bed_id"] == room:
            return bed
    return None


def get_bed_by_id(bed_id: str) -> dict[str, Any] | None:
    """Look up one bed by its stable id (e.g. '4A-03')."""

    for bed in list_beds():
        if bed["bed_id"] == bed_id:
            return bed
    return None
