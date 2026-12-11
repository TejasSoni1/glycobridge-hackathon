"""Zero-PHI synthetic teaching cases for GlycoBridge.

Every case in this module is fictional and hand-written for the Canada-India AI
Hackathon. No real patient record, MRN, date of birth or Health Data Nexus row
is reproduced here. The three cases span the demo matrix:

* ``mrs-gupta`` - Canadian HFrEF admission with CKD 4, reduced oral intake and
  an SGLT2 inhibitor plus basal insulin still on board (euglycemic DKA and
  delayed hypoglycemia risk).
* ``mr-patel``  - Indian transfer with mg/dL labs, vomiting, sulfonylurea plus
  basal insulin and AKI-on-CKD; demonstrates explicit SI conversion.
* ``mrs-chen``  - stable elective admission on metformin only, used as the
  low-risk control.

Usage::

    from app.backend.synthetic_cases import SYNTHETIC_CASES, get_case, list_cases

    case = get_case("mrs-gupta")
    case.features.admission_glucose_mmol  # 4.3 (mmol/L, SI)
"""

from __future__ import annotations

from typing import Literal

from pydantic import ConfigDict, Field

from app.backend.schemas import GlycoBridgeModel, PatientFeatures, UnitConversion

__all__ = [
    "SYNTHETIC_CASES",
    "SyntheticCase",
    "get_case",
    "list_cases",
]


class SyntheticCase(GlycoBridgeModel):
    """A self-contained synthetic admission used to drive the whole pipeline."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    case_id: str = Field(..., description="Stable synthetic case identifier used by the API (no unit).")
    display_name: str = Field(..., description="Name shown on the demo case switcher (synthetic person, no unit).")
    country_context: Literal["canada", "india"] = Field(
        ..., description="Care setting of the case: 'canada' or 'india'; selects the guideline corpus (categorical, no unit)."
    )
    zero_phi: bool = Field(
        True, description="True when the case is fully synthetic and contains no protected health information (boolean flag, no unit)."
    )
    admission_note: str = Field(
        ..., description="Rich prose admission note used as LLM input; labs inside are in SI units, with source units shown for India."
    )
    features: PatientFeatures = Field(..., description="Structured admission features in Canadian SI units.")
    unit_conversions: list[UnitConversion] = Field(
        default_factory=list,
        description="mg/dL -> SI conversions applied to the source note; empty for Canadian cases already in SI.",
    )

    @property
    def poor_po_intake(self) -> bool:
        """Convenience alias for ``features.poor_po_intake`` (boolean flag, no unit)."""

        return self.features.poor_po_intake


# ---------------------------------------------------------------------------
# (a) Mrs. Gupta - Canada, ADHF with CKD 4
# ---------------------------------------------------------------------------

_MRS_GUPTA_NOTE = """\
PATIENT
Mrs. Gupta (synthetic case, no PHI). 72-year-old female.
Setting: Canadian tertiary-care emergency department, direct medical admission.

ADMISSION DIAGNOSIS
Acute decompensated heart failure with volume overload, on a background of
stage 4 chronic kidney disease and type 2 diabetes mellitus.

HISTORY OF PRESENT ILLNESS
One week of progressive dyspnea, now at rest, with bilateral leg edema. She
reports three-pillow orthopnea and paroxysmal nocturnal dyspnea, and has gained
4 kg over the past two weeks. Oral intake has been reduced for 3 days, but she
continued all of her home medications throughout, including metformin,
empagliflozin and her evening insulin glargine. No fever, no chest pain, no
syncope. No hypoglycemia symptoms reported, although she has not been checking
capillary glucose at home.

PAST MEDICAL HISTORY
Hypertension. Type 2 diabetes mellitus. Dyslipidemia. Chronic kidney disease.
Bilateral knee osteoarthritis.

HOME MEDICATIONS (continued up to admission)
Ramipril 10 mg PO daily. Amlodipine 5 mg PO daily. Hydrochlorothiazide 25 mg PO
daily. Metformin 500 mg PO BID. Insulin glargine 16 units SC daily.
Empagliflozin 10 mg PO daily. Linagliptin 5 mg PO daily. Atorvastatin 40 mg PO
daily. Acetaminophen 1000 mg PO TID PRN. Vitamin D3 25 ug PO daily.

VITALS
BP 158/86 mmHg. HR 96 bpm. RR 24/min. Temperature 36.7 C. SpO2 89% on room air,
95% on 2 L nasal prongs. Weight 78.4 kg.

LABS (Canadian SI units)
Hemoglobin 108 g/L. WBC 8.7 x10^9/L. Platelets 248 x10^9/L. Sodium 134 mmol/L.
Potassium 4.9 mmol/L. Chloride 102 mmol/L. Bicarbonate 21 mmol/L. Creatinine
234 umol/L. eGFR 19 mL/min/1.73m2. Random glucose 4.3 mmol/L. Magnesium
0.78 mmol/L. Calcium 2.23 mmol/L. Albumin 35 g/L. ALT 28 U/L. hs-troponin
42 ng/L. NT-proBNP 4850 ng/L. HbA1c 0.067 (6.7%).

ASSESSMENT
Volume-overloaded heart failure precipitating acute-on-chronic kidney injury.
Admission glucose of 4.3 mmol/L is low-normal despite an HbA1c of 6.7%, and she
has had three days of poor oral intake while still taking metformin,
empagliflozin and 16 units of basal insulin - a high-risk combination for
delayed hypoglycemia and for euglycemic diabetic ketoacidosis.

PLAN
Furosemide 40 mg IV. Supplemental oxygen to keep SpO2 above 92%. Fluid and
sodium restriction. Daily weights. Transthoracic echocardiogram. Review
antihyperglycemic therapy and point-of-care glucose monitoring frequency.
"""


# ---------------------------------------------------------------------------
# (b) Mr. Patel - India, transfer with mg/dL source labs
# ---------------------------------------------------------------------------

_MR_PATEL_NOTE = """\
PATIENT
Mr. Patel (synthetic case, no PHI). 68-year-old male.
Setting: transferred to a Canadian tertiary centre from a hospital in Mumbai,
India. Source laboratory values were reported in Indian conventional units and
have been converted to Canadian SI units below.

ADMISSION DIAGNOSIS
Acute kidney injury on chronic kidney disease, with sulfonylurea-associated
hypoglycemia risk after three days of vomiting and poor oral intake.

HISTORY OF PRESENT ILLNESS
Three days of vomiting and poor oral intake. He continued his home diabetes
medications throughout, including glimepiride 2 mg daily and insulin glargine
22 units subcutaneously daily. Transfer laboratories show acute-on-chronic
kidney injury. No fever, no diarrhea, no hematemesis. He reports no
hypoglycemia symptoms but has not been monitoring glucose while unwell.

PAST MEDICAL HISTORY
Type 2 diabetes mellitus. Chronic kidney disease. Hypertension.

HOME MEDICATIONS (continued until transfer)
Glimepiride 2 mg PO daily. Insulin glargine 22 units SC daily.

VITALS
Weight 70 kg. Afebrile on arrival. Hemodynamically stable after initial
resuscitation at the transferring facility.

LABS (Indian source units -> Canadian SI)
Random glucose 76 mg/dL -> 4.22 mmol/L (conversion: mg/dL / 18.0).
Creatinine 2.4 mg/dL -> 212 umol/L (conversion: mg/dL x 88.4).
HbA1c 7.9% (unit unchanged).
Albumin 3.1 g/dL -> 31 g/L (conversion: g/dL x 10).
eGFR 26 mL/min/1.73m2. Potassium 4.6 mmol/L. Sodium 136 mmol/L.
Hemoglobin 112 g/L. NT-proBNP not measured at the transferring facility.

ASSESSMENT
A sulfonylurea plus basal insulin continued through three days of vomiting in a
patient with an eGFR of 26 mL/min/1.73m2. Admission glucose of 4.22 mmol/L is
already at the lower limit of normal, and sulfonylurea clearance is reduced in
kidney injury, so the 72-hour hypoglycemia risk is high. The 7.9% HbA1c
indicates chronic hyperglycemia, so this reading represents relative
hypoglycemia rather than tightly controlled diabetes.

PLAN
Hold glimepiride. Reduce or hold basal insulin while nil by mouth. Start
capillary glucose monitoring every 4 hours. Repeat basic metabolic panel and
creatinine in 12 hours. Fluid resuscitation and review of nephrotoxins.
"""


# ---------------------------------------------------------------------------
# (c) Mrs. Chen - Canada, stable low-risk control
# ---------------------------------------------------------------------------

_MRS_CHEN_NOTE = """\
PATIENT
Mrs. Chen (synthetic case, no PHI). 59-year-old female.
Setting: Canadian general internal medicine ward, elective admission.

ADMISSION DIAGNOSIS
Elective general internal medicine admission for a stable diagnostic workup.

HISTORY OF PRESENT ILLNESS
Admitted electively for workup of longstanding fatigue. She is eating and
drinking normally, has no nausea or vomiting, and reports no hypoglycemia
symptoms. No dyspnea, no orthopnea, no edema. No recent weight change.

PAST MEDICAL HISTORY
Type 2 diabetes mellitus, well controlled on metformin monotherapy. No known
heart failure. No chronic kidney disease.

HOME MEDICATIONS (continued)
Metformin 500 mg PO BID. No insulin, no sulfonylurea, no SGLT2 inhibitor.

VITALS
Weight 66 kg. Afebrile. Hemodynamically stable. SpO2 98% on room air.

LABS (Canadian SI units)
Random glucose 7.8 mmol/L. HbA1c 7.1%. Creatinine 82 umol/L. eGFR
68 mL/min/1.73m2. Albumin 41 g/L. Hemoglobin 132 g/L. Sodium 139 mmol/L.
Potassium 4.2 mmol/L. Chloride 103 mmol/L. Bicarbonate 25 mmol/L.
NT-proBNP not ordered.

ASSESSMENT
Stable elective admission with type 2 diabetes managed by metformin alone.
Normal oral intake, preserved kidney function and no insulin or sulfonylurea
exposure. Admission glucose of 7.8 mmol/L with an HbA1c of 7.1% is consistent
with her usual glycemic control; the 72-hour hypoglycemia risk is low and this
case serves as the low-risk control for the demo.

PLAN
Continue metformin with meals. Routine ward glucose monitoring before meals.
Proceed with the elective workup.
"""


_MRS_GUPTA = SyntheticCase(
    case_id="mrs-gupta",
    display_name="Mrs. Gupta - 72F, ADHF + CKD 4 (Canada)",
    country_context="canada",
    zero_phi=True,
    admission_note=_MRS_GUPTA_NOTE,
    features=PatientFeatures(
        patient_id="mrs-gupta",
        age_years=72,
        sex="F",
        country_context="canada",
        admission_diagnosis="Acute decompensated heart failure with volume overload, stage 4 CKD and type 2 diabetes",
        weight_kg=78.4,
        admission_glucose_mmol=4.3,
        glucose_min_8h_mmol=None,
        hba1c_pct=6.7,
        creatinine_umol=234.0,
        egfr_ml_min=19.0,
        albumin_g_l=35.0,
        hemoglobin_g_l=108.0,
        sodium_mmol=134.0,
        potassium_mmol=4.9,
        chloride_mmol=102.0,
        bicarbonate_mmol=21.0,
        nt_probnp_ng_l=4850.0,
        poor_po_intake=True,
        po_intake_reduced_days=3.0,
        home_metformin=True,
        home_sulfonylurea=False,
        home_sglt2i=True,
        home_dpp4i=True,
        insulin_glargine_units=16.0,
        on_loop_diuretic_iv=True,
        heart_failure_admission=True,
    ),
    unit_conversions=[],
)


_MR_PATEL = SyntheticCase(
    case_id="mr-patel",
    display_name="Mr. Patel - 68M, AKI-on-CKD after vomiting (India -> Canada)",
    country_context="india",
    zero_phi=True,
    admission_note=_MR_PATEL_NOTE,
    features=PatientFeatures(
        patient_id="mr-patel",
        age_years=68,
        sex="M",
        country_context="india",
        admission_diagnosis="Acute kidney injury on chronic kidney disease with sulfonylurea-associated hypoglycemia risk",
        weight_kg=70.0,
        admission_glucose_mmol=4.22,
        glucose_min_8h_mmol=None,
        hba1c_pct=7.9,
        creatinine_umol=212.0,
        egfr_ml_min=26.0,
        albumin_g_l=31.0,
        hemoglobin_g_l=112.0,
        sodium_mmol=136.0,
        potassium_mmol=4.6,
        chloride_mmol=None,
        bicarbonate_mmol=None,
        nt_probnp_ng_l=None,
        poor_po_intake=True,
        po_intake_reduced_days=3.0,
        home_metformin=False,
        home_sulfonylurea=True,
        home_sglt2i=False,
        home_dpp4i=False,
        insulin_glargine_units=22.0,
        on_loop_diuretic_iv=False,
        heart_failure_admission=False,
    ),
    unit_conversions=[
        UnitConversion(
            parameter="Random glucose",
            original_value=76.0,
            original_unit="mg/dL",
            converted_value=4.22,
            converted_unit="mmol/L",
        ),
        UnitConversion(
            parameter="Creatinine",
            original_value=2.4,
            original_unit="mg/dL",
            converted_value=212.0,
            converted_unit="umol/L",
        ),
        UnitConversion(
            parameter="Albumin",
            original_value=3.1,
            original_unit="g/dL",
            converted_value=31.0,
            converted_unit="g/L",
        ),
    ],
)


_MRS_CHEN = SyntheticCase(
    case_id="mrs-chen",
    display_name="Mrs. Chen - 59F, elective GIM workup (Canada, low risk)",
    country_context="canada",
    zero_phi=True,
    admission_note=_MRS_CHEN_NOTE,
    features=PatientFeatures(
        patient_id="mrs-chen",
        age_years=59,
        sex="F",
        country_context="canada",
        admission_diagnosis="Elective general internal medicine admission for stable diagnostic workup",
        weight_kg=66.0,
        admission_glucose_mmol=7.8,
        glucose_min_8h_mmol=None,
        hba1c_pct=7.1,
        creatinine_umol=82.0,
        egfr_ml_min=68.0,
        albumin_g_l=41.0,
        hemoglobin_g_l=132.0,
        sodium_mmol=139.0,
        potassium_mmol=4.2,
        chloride_mmol=103.0,
        bicarbonate_mmol=25.0,
        nt_probnp_ng_l=None,
        poor_po_intake=False,
        po_intake_reduced_days=None,
        home_metformin=True,
        home_sulfonylurea=False,
        home_sglt2i=False,
        home_dpp4i=False,
        insulin_glargine_units=0.0,
        on_loop_diuretic_iv=False,
        heart_failure_admission=False,
    ),
    unit_conversions=[],
)


SYNTHETIC_CASES: dict[str, SyntheticCase] = {
    "mrs-gupta": _MRS_GUPTA,
    "mr-patel": _MR_PATEL,
    "mrs-chen": _MRS_CHEN,
}


# One-line summaries for the case switcher; kept outside the model so the
# frozen SyntheticCase contract stays minimal.
_SUMMARIES: dict[str, str] = {
    "mrs-gupta": (
        "72F with decompensated heart failure, CKD 4 and reduced intake for 3 days while still on "
        "metformin, empagliflozin and glargine - high 72h hypoglycemia risk."
    ),
    "mr-patel": (
        "68M transferred from Mumbai after 3 days of vomiting, still on glimepiride and glargine with "
        "AKI-on-CKD - Indian mg/dL labs converted to SI."
    ),
    "mrs-chen": (
        "59F on metformin only, eating normally during an elective GIM workup - low-risk control case."
    ),
}


def get_case(case_id: str) -> SyntheticCase:
    """Return one synthetic case by id, with a helpful error for unknown ids."""

    try:
        return SYNTHETIC_CASES[case_id]
    except KeyError:
        known = ", ".join(sorted(SYNTHETIC_CASES))
        raise KeyError(f"Unknown synthetic case '{case_id}'. Available cases: {known}") from None


def list_cases() -> list[dict]:
    """Return the demo case switcher payload: id, display name, country and summary."""

    return [
        {
            "id": case.case_id,
            "display_name": case.display_name,
            "country_context": case.country_context,
            "summary": _SUMMARIES.get(case.case_id, ""),
        }
        for case in SYNTHETIC_CASES.values()
    ]
