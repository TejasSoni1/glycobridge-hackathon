"""Thorough pytest suite for the Suraksha backend.

Covers four layers:

* the deterministic Stage 1 engine (risk envelope, SHR, safety floor, safety
  flags, lab orders, counterfactual monotonicity, hazard bins, metadata);
* the India -> Canada unit bridge (mg/dL -> mmol/L, umol/L, g/L);
* the FastAPI contract (health, cases, analyze-note, counterfactual, parse,
  transcribe, translate, ask, assets, error paths);
* the guideline RAG corpus and live Cohere retrieval / citation parsing.

Live Cohere tests are skipped with an explicit reason when ``CO_API_KEY`` is
absent after ``load_dotenv()``; when present they reuse the service's on-disk
cache and make only a handful of live calls. The health endpoint is exercised
with a stubbed Cohere probe so its deterministic contract test never spends
quota on seven live model probes.

Run:
    .venv/bin/pytest tests/test_glycobridge_backend.py -v
"""

from __future__ import annotations

import itertools
import json
import os
import re
from pathlib import Path

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from app.backend import guidelines_rag, stage1_engine, sms_service, ward_fleet
from app.backend import main as main_mod
from app.backend.cohere_service import CohereService, ParseResult, get_cohere_service
from app.backend.main import app
from app.backend.schemas import (
    CitationSpan,
    CohereTelemetry,
    GuidelinePassage,
    Interventions,
    PatientFeatures,
    UnitConversion,
)
from app.backend.synthetic_cases import SYNTHETIC_CASES

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")

CO_API_KEY = os.environ.get("CO_API_KEY")
LIVE_SKIP_REASON = (
    "live Cohere test skipped: CO_API_KEY is not set after load_dotenv(); "
    "the backend degrades gracefully offline"
)
requires_cohere = pytest.mark.skipif(not CO_API_KEY, reason=LIVE_SKIP_REASON)

CASE_IDS = ("mrs-gupta", "mr-patel", "mrs-chen")
LAB_SLIP_PATH = REPO_ROOT / "app" / "backend" / "assets" / "sample_indian_lab_slip.png"

GUPTA_ALL_INTERVENTIONS = Interventions(
    hold_metformin=True,
    hold_empagliflozin=True,
    glargine_units=8.0,
    q4h_poct_monitoring=True,
)

SINGLE_LEVERS = [
    pytest.param(Interventions(hold_metformin=True), id="hold-metformin"),
    pytest.param(Interventions(hold_empagliflozin=True), id="hold-empagliflozin"),
    pytest.param(Interventions(glargine_units=8.0), id="glargine-8-units"),
    pytest.param(Interventions(q4h_poct_monitoring=True), id="q4h-poct"),
]


# ---------------------------------------------------------------------------
# Fixtures and small helpers
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    """FastAPI TestClient with lifespan (demo-asset check) run once."""

    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def cases():
    """The three synthetic teaching cases, loaded once."""

    assert tuple(SYNTHETIC_CASES) == CASE_IDS
    return SYNTHETIC_CASES


@pytest.fixture(scope="module")
def predictions(cases):
    """Stage 1 prediction for every synthetic case, computed once."""

    return {
        case_id: stage1_engine.predict_hypoglycemia(case.features, case_id=case_id)
        for case_id, case in cases.items()
    }


def _flag_codes(prediction) -> set[str]:
    return {flag.code for flag in prediction.clinical_safety_flags}


def _order_codes(prediction) -> set[str]:
    return {order.code for order in prediction.active_lab_orders}


def _intervention_keys(rows) -> set[str]:
    return {row["intervention"] for row in rows}


# ---------------------------------------------------------------------------
# 1-2. Stage 1 synthetic cases and SHR math
# ---------------------------------------------------------------------------


class TestStage1SyntheticCases:
    def test_mrs_gupta_high_risk_envelope(self, predictions):
        prediction = predictions["mrs-gupta"]

        # Noel's exact calibrated GlucoGuard probability (glucoguard-ensemble-v1)
        assert prediction.probability_72h == pytest.approx(0.1533, abs=5e-4), (
            f"Gupta probability {prediction.probability_72h} is not the calibrated "
            "GlucoGuard ensemble value (~0.1533)"
        )

        low, high = prediction.conformal_interval_90
        assert low <= prediction.probability_72h <= high, (
            f"conformal interval {prediction.conformal_interval_90} does not bracket "
            f"p={prediction.probability_72h}"
        )
        # 15.3% [8.6%-25.7%]: qhat_logit=0.65 around the calibrated logit
        assert low == pytest.approx(0.0863, abs=2e-3)
        assert high == pytest.approx(0.2574, abs=2e-3)

        assert prediction.peak_risk_window == "8-24h"
        assert prediction.risk_band == "high"
        assert prediction.case_id == "mrs-gupta"
        assert prediction.abstain is False
        assert prediction.threshold == pytest.approx(0.08), "action threshold must be 0.08"

        # 15.3% >= 0.15 -> >= 6x the 2.5% GIM base rate -> critical surveillance
        assert prediction.monitoring_cadence.tier == "critical"
        assert prediction.monitoring_cadence.poc_interval == "q1–2h POC glucose"

    def test_mr_patel_elevated_risk_envelope(self, predictions):
        prediction = predictions["mr-patel"]

        assert prediction.probability_72h == pytest.approx(0.2217, abs=5e-4), (
            f"Patel probability {prediction.probability_72h} is not the calibrated "
            "GlucoGuard ensemble value (~0.2217)"
        )
        low, high = prediction.conformal_interval_90
        assert low <= prediction.probability_72h <= high
        # 22.2% [13.0%-35.2%]
        assert low == pytest.approx(0.1294, abs=2e-3)
        assert high == pytest.approx(0.3530, abs=2e-3)
        assert prediction.risk_band == "high"
        assert prediction.case_id == "mr-patel"
        assert prediction.monitoring_cadence.tier == "critical"

    def test_mrs_chen_low_risk_control(self, predictions):
        prediction = predictions["mrs-chen"]

        assert prediction.probability_72h == pytest.approx(0.0273, abs=5e-4), (
            f"Chen probability {prediction.probability_72h} is not the calibrated "
            "GlucoGuard ensemble value (~0.0273)"
        )
        assert prediction.risk_band == "low"
        low, high = prediction.conformal_interval_90
        assert low <= prediction.probability_72h <= high
        # 2.7% [1.4%-5.1%]
        assert low == pytest.approx(0.0144, abs=2e-3)
        assert high == pytest.approx(0.0510, abs=2e-3)
        # 2.7% < 0.04 -> < 1.6x base rate -> routine surveillance
        assert prediction.monitoring_cadence.tier == "low"

    def test_glucoguard_metadata_reports_official_metrics(self, predictions):
        metadata = predictions["mrs-gupta"].model_metadata

        assert metadata.model_format == "glucoguard-ensemble-v1"
        assert metadata.auroc == pytest.approx(0.827)
        assert metadata.test_auroc == pytest.approx(0.827)
        assert metadata.r2 == pytest.approx(0.150)
        assert metadata.emax == pytest.approx(0.099)
        assert metadata.eavg == pytest.approx(0.014)
        assert metadata.ece == pytest.approx(0.014)
        assert metadata.slope == pytest.approx(1.326)
        assert "GlucoGuard" in metadata.source and "0.827" in metadata.source

    def test_glucoguard_drivers_blend_model_and_levers(self, predictions):
        drivers = predictions["mrs-gupta"].top_drivers

        labels = {d.label for d in drivers}
        # real GlucoGuard attribution for the dominant feature...
        assert "Admission serum glucose" in labels
        # ...plus the bedside-modifiable clinical interactions
        assert "Basal insulin x CKD" in labels
        assert "Metformin x eGFR <30 interaction" in labels
        assert "SGLT2 inhibitor x poor oral intake" in labels
        assert "Poor oral intake" in labels
        # no driver may come from an unmeasured input
        assert all(isinstance(d.value, float) for d in drivers)
        modifiable = {d.label for d in drivers if d.modifiable}
        assert modifiable & {"Basal insulin x CKD", "Metformin x eGFR <30 interaction"}
        # sorted by |SHAP|
        shap_order = [abs(d.shap) for d in drivers]
        assert shap_order == sorted(shap_order, reverse=True)


class TestStage1SHR:
    def test_mrs_gupta_shr_math(self, predictions):
        shr = predictions["mrs-gupta"].shr

        assert round(shr.value, 2) == 0.53, f"SHR {shr.value} does not round to 0.53"

        expected_eag = stage1_engine.SHR_EAG_SLOPE * 6.7 + stage1_engine.SHR_EAG_INTERCEPT
        assert expected_eag == pytest.approx(8.063, abs=1e-9)

        # _shr_result rounds eAG to 2 decimals (8.063 -> 8.06), so the exposed
        # field matches the ADAG formula within rounding, not to 1e-9.
        assert shr.eag_mmol == pytest.approx(expected_eag, abs=0.01), (
            f"eAG {shr.eag_mmol} does not match the 1.59 * HbA1c - 2.59 formula"
        )
        assert shr.admission_glucose_mmol == pytest.approx(4.3, abs=1e-9)
        assert shr.hba1c_pct == pytest.approx(6.7)
        assert shr.is_relative_hypo is True

    def test_relative_hypoglycemia_flags(self, predictions):
        assert predictions["mrs-gupta"].shr.is_relative_hypo is True
        assert predictions["mr-patel"].shr.is_relative_hypo is True
        assert predictions["mrs-chen"].shr.is_relative_hypo is False

    def test_patel_and_chen_shr_ratios(self, predictions):
        assert predictions["mr-patel"].shr.value == pytest.approx(0.42, abs=0.01)
        assert predictions["mrs-chen"].shr.value == pytest.approx(0.90, abs=0.01)


# ---------------------------------------------------------------------------
# 3-5. Safety floor, deterministic flags, lab orders
# ---------------------------------------------------------------------------


class TestStage1SafetyAndOrders:
    def test_safety_floor_for_documented_hypoglycemia(self, cases):
        features = cases["mrs-gupta"].features
        assert isinstance(features, PatientFeatures)

        floored = features.model_copy(update={"glucose_min_8h_mmol": 3.5})
        prediction = stage1_engine.predict_hypoglycemia(floored, case_id="mrs-gupta-floor")

        assert prediction.probability_72h >= 0.99, (
            f"documented 3.5 mmol/L glucose must floor the risk, got {prediction.probability_72h}"
        )
        assert "HYPO_ALREADY_DOCUMENTED" in _flag_codes(prediction)

    def test_mrs_gupta_safety_flags(self, predictions):
        codes = _flag_codes(predictions["mrs-gupta"])
        assert "METFORMIN_EGFR_LT30" in codes
        assert "SGLT2I_SICK_DAY_HOLD" in codes

    def test_mr_patel_safety_flags(self, predictions):
        codes = _flag_codes(predictions["mr-patel"])
        assert "SU_RENAL_CAUTION" in codes
        assert "INSULIN_RENAL_DOSE_REVIEW" in codes

    def test_mrs_chen_has_no_high_risk_medication_flags(self, predictions):
        codes = _flag_codes(predictions["mrs-chen"])
        forbidden = {
            "METFORMIN_EGFR_LT30",
            "SGLT2I_SICK_DAY_HOLD",
            "SU_RENAL_CAUTION",
            "INSULIN_RENAL_DOSE_REVIEW",
        }
        assert codes.isdisjoint(forbidden), f"unexpected Chen flags: {codes & forbidden}"

    def test_lab_orders_follow_imputation(self, predictions):
        gupta = predictions["mrs-gupta"]
        patel = predictions["mr-patel"]
        chen = predictions["mrs-chen"]

        assert "POC_GLUCOSE_Q1H" in _order_codes(gupta)
        assert "NT_PROBNP" in _order_codes(patel), "Patel imputes NT-proBNP and should get the order"
        assert "NT_PROBNP" in _order_codes(chen), "Chen imputes NT-proBNP and should get the order"

        assert gupta.imputed_fields == []
        assert patel.imputed_fields, "Patel should report imputed NT-proBNP/chloride/bicarbonate"
        assert chen.imputed_fields, "Chen should report imputed NT-proBNP/intake days"
        assert {item.field for item in patel.imputed_fields} >= {"nt_probnp_ng_l"}


# ---------------------------------------------------------------------------
# 6-8. Counterfactuals, hazard trajectory, model metadata
# ---------------------------------------------------------------------------


class TestCounterfactualSimulation:
    def test_all_interventions_cross_below_the_action_threshold(self, cases):
        features = cases["mrs-gupta"].features
        base = stage1_engine.predict_hypoglycemia(features, case_id="mrs-gupta")

        result = stage1_engine.run_counterfactual_simulation(
            "mrs-gupta", features, GUPTA_ALL_INTERVENTIONS
        )

        assert result.base_probability_72h == pytest.approx(base.probability_72h)
        # Mrs. Gupta's full safety bundle: 15.3% -> ~6.2% (-9.1 points)
        assert result.simulated_probability_72h == pytest.approx(0.0622, abs=5e-3), (
            f"full safety bundle must land near 6.2%, got {result.simulated_probability_72h}"
        )
        assert result.delta == pytest.approx(-0.0911, abs=5e-3)
        assert result.delta <= -0.09
        # ...crossing BELOW the 8% action threshold
        assert result.simulated_probability_72h < stage1_engine.ACTION_THRESHOLD
        assert set(result.interventions_applied) == {
            "hold_metformin",
            "hold_empagliflozin",
            "glargine_units",
            "q4h_poct_monitoring",
        }
        assert _intervention_keys(result.per_intervention_delta) == {
            "hold_metformin",
            "hold_empagliflozin",
            "glargine_units=8",
            "q4h_poct_monitoring",
        }
        assert all(row["delta"] < 0.0 for row in result.per_intervention_delta)
        # bedside surveillance steps down with the probability: critical -> moderate
        assert result.base_monitoring_cadence.tier == "critical"
        assert result.monitoring_cadence.tier == "moderate"

    @pytest.mark.parametrize("interventions", SINGLE_LEVERS)
    def test_single_intervention_never_increases_risk(self, cases, interventions):
        features = cases["mrs-gupta"].features
        base = stage1_engine.predict_hypoglycemia(features, case_id="mrs-gupta")

        result = stage1_engine.run_counterfactual_simulation(
            "mrs-gupta", features, interventions
        )

        assert result.simulated_probability_72h <= base.probability_72h + 1e-9
        assert result.delta <= 0.0

    def test_any_intervention_subset_is_monotone(self, cases):
        features = cases["mrs-gupta"].features
        base = stage1_engine.predict_hypoglycemia(features, case_id="mrs-gupta")
        lever_values = {
            "hold_metformin": True,
            "hold_empagliflozin": True,
            "glargine_units": 8.0,
            "q4h_poct_monitoring": True,
        }
        lever_names = list(lever_values)

        for size in range(len(lever_names) + 1):
            for subset in itertools.combinations(lever_names, size):
                kwargs = {name: lever_values[name] for name in subset}
                result = stage1_engine.run_counterfactual_simulation(
                    "mrs-gupta", features, Interventions(**kwargs)
                )
                assert result.simulated_probability_72h <= base.probability_72h + 1e-9, (
                    f"subset {subset} increased risk from {base.probability_72h} "
                    f"to {result.simulated_probability_72h}"
                )

    def test_simulated_hazard_bins_do_not_exceed_base(self, cases):
        features = cases["mrs-gupta"].features
        result = stage1_engine.run_counterfactual_simulation(
            "mrs-gupta", features, GUPTA_ALL_INTERVENTIONS
        )

        base_hazards = {b.window: b.hazard for b in result.base_hazard_trajectory}
        assert len(result.simulated_hazard_trajectory) == 3
        for simulated in result.simulated_hazard_trajectory:
            assert simulated.window in base_hazards
            assert simulated.hazard <= base_hazards[simulated.window] + 1e-9


class TestHazardTrajectory:
    def test_three_windows_in_order(self, predictions):
        for case_id, prediction in predictions.items():
            assert [b.window for b in prediction.hazard_trajectory] == [
                "0-8h",
                "8-24h",
                "24-72h",
            ], case_id

    def test_every_hazard_is_a_probability(self, predictions):
        for case_id, prediction in predictions.items():
            for hazard_bin in prediction.hazard_trajectory:
                assert 0.0 < hazard_bin.hazard < 1.0, f"{case_id} {hazard_bin.window}"
                low, high = hazard_bin.ci_90
                assert 0.0 <= low <= hazard_bin.hazard <= high <= 1.0

    def test_gupta_peak_hazard_is_8_24h(self, predictions):
        bins = predictions["mrs-gupta"].hazard_trajectory
        peak = max(bins, key=lambda b: b.hazard)
        assert peak.window == "8-24h"


class TestModelMetadata:
    def test_metadata_and_cohort_benchmark_are_sane(self, predictions):
        prediction = predictions["mrs-gupta"]
        metadata = prediction.model_metadata

        assert metadata.source.strip()
        for name in ("auroc", "auprc", "brier", "ece"):
            value = getattr(metadata, name)
            if value is not None:  # GlucoGuard does not report auprc/brier
                assert 0.0 <= value <= 1.0, f"{name}={value} is not a valid metric"

        benchmark = prediction.cohort_benchmark
        assert benchmark.label.strip()
        assert benchmark.source.strip()
        assert 0.0 < benchmark.prevalence < 0.10, (
            f"cohort prevalence {benchmark.prevalence} is not a plausible inpatient base rate"
        )


# ---------------------------------------------------------------------------
# 9b. Suraksha Risk Index: the deterministic 0-100 acuity scale
# ---------------------------------------------------------------------------


class TestSurakshaRiskScore100:
    """The 0-100 index mirrors the frontend formula 1:1.

    The exact 8% action threshold maps to the 50/100 midpoint; the exact
    calibrated GlucoGuard probability stays the number of record and is never
    rescaled — the index is a pure deterministic view of it.
    """

    @pytest.mark.parametrize(
        ("probability", "expected_score"),
        [
            (0.2217, 87),  # Mr. Patel 22.2% -> Critical (>= 75)
            (0.184, 82),   # Mrs. Silva 18.4% -> Critical (>= 75)
            (0.1533, 76),  # Mrs. Gupta 15.3% -> Critical (>= 75)
            (0.08, 50),    # exact action threshold -> exact 50/100 midpoint
            (0.0622, 39),  # Mrs. Gupta post-orders 6.2% -> Moderate, crosses below 50
            (0.0273, 14),  # Mrs. Chen 2.7% -> Low (< 25)
        ],
    )
    def test_reference_probabilities_map_to_reference_scores(self, probability, expected_score):
        assert stage1_engine.compute_risk_score_100(probability) == expected_score

    def test_action_threshold_score_constant_and_midpoint(self):
        assert stage1_engine.ACTION_THRESHOLD_SCORE == 50
        assert stage1_engine.compute_risk_score_100(stage1_engine.ACTION_THRESHOLD) == 50

    def test_score_is_monotone_in_the_probability(self):
        scores = [stage1_engine.compute_risk_score_100(p / 200.0) for p in range(0, 201)]
        assert scores == sorted(scores)

    def test_score_is_clamped_to_the_1_99_range(self):
        assert stage1_engine.compute_risk_score_100(0.0) == 1
        assert stage1_engine.compute_risk_score_100(1e-6) == 1
        # documented hypoglycemia floors the probability at 0.99 -> 99
        assert stage1_engine.compute_risk_score_100(0.99) == 99
        assert stage1_engine.compute_risk_score_100(1.0) == 99

    def test_predictions_carry_the_index_beside_the_untouched_probability(self, predictions):
        assert predictions["mrs-gupta"].risk_score_100 == 76
        assert predictions["mr-patel"].risk_score_100 == 87
        assert predictions["mrs-chen"].risk_score_100 == 14
        # the exact calibrated GlucoGuard probabilities remain 100% intact
        assert predictions["mrs-gupta"].probability_72h == pytest.approx(0.1533, abs=5e-4)
        assert predictions["mr-patel"].probability_72h == pytest.approx(0.2217, abs=5e-4)
        assert predictions["mrs-chen"].probability_72h == pytest.approx(0.0273, abs=5e-4)

    def test_counterfactual_score_trio_crosses_below_the_midpoint(self, cases):
        result = stage1_engine.run_counterfactual_simulation(
            "mrs-gupta", cases["mrs-gupta"].features, GUPTA_ALL_INTERVENTIONS
        )

        assert result.base_risk_score_100 == 76
        assert result.simulated_risk_score_100 == 39
        assert result.score_delta == 39 - 76
        # the index and the probability tell one consistent story
        assert result.base_probability_72h == pytest.approx(0.1533, abs=5e-4)
        assert result.simulated_probability_72h == pytest.approx(0.0622, abs=5e-3)

    def test_analyze_note_exposes_risk_score_and_action_threshold_score(self, client):
        payload = client.post("/api/analyze-note", json={"case_id": "mrs-gupta"}).json()

        assert payload["probability_72h"] == pytest.approx(0.1533, abs=5e-4)
        assert payload["risk_score_100"] == 76
        assert payload["action_threshold_score"] == 50
        assert payload["stage1"]["risk_score_100"] == 76
        assert payload["stage1_prediction"]["risk_score_100"] == 76

    def test_counterfactual_endpoint_exposes_the_score_trio(self, client):
        payload = client.post(
            "/api/counterfactual",
            json={
                "case_id": "mrs-gupta",
                "interventions": {
                    "hold_metformin": True,
                    "hold_empagliflozin": True,
                    "glargine_units": 8,
                    "q4h_poct_monitoring": True,
                },
            },
        ).json()

        assert payload["base_probability_72h"] == pytest.approx(0.1533, abs=5e-4)
        assert payload["simulated_probability_72h"] == pytest.approx(0.0622, abs=5e-3)
        assert payload["base_risk_score_100"] == 76
        assert payload["simulated_risk_score_100"] == 39
        assert payload["score_delta"] == -37

    def test_ward_floor_beds_carry_the_index(self, client, predictions):
        payload = client.get("/api/ward-floor").json()

        assert len(payload["beds"]) == 35
        for bed in payload["beds"]:
            assert isinstance(bed["risk_score_100"], int)
            assert 1 <= bed["risk_score_100"] <= 99
            assert bed["risk_score_100"] == stage1_engine.compute_risk_score_100(
                bed["probability_72h"]
            )

        by_id = {bed["bed_id"]: bed for bed in payload["beds"]}
        # hero beds anchor to the live Stage 1 index
        assert by_id["4A-03"]["risk_score_100"] == predictions["mrs-gupta"].risk_score_100 == 76
        assert by_id["4B-02"]["risk_score_100"] == predictions["mr-patel"].risk_score_100 == 87
        assert by_id["4A-07"]["risk_score_100"] == predictions["mrs-chen"].risk_score_100 == 14
        # Mrs. Silva (18.4%) reads unmistakably critical on the 0-100 scale
        assert by_id["4C-02"]["risk_score_100"] == 82


# ---------------------------------------------------------------------------
# 9. Unit bridge conversion math
# ---------------------------------------------------------------------------


class TestUnitBridge:
    def test_glucose_mgdl_to_mmol(self):
        assert 76.0 / 18.0 == pytest.approx(4.22, abs=0.01)

    def test_creatinine_mgdl_to_umol(self):
        assert 2.4 * 88.4 == pytest.approx(212.0, abs=0.5)

    def test_albumin_gdl_to_gl(self):
        assert 3.1 * 10.0 == 31.0

    def test_unit_conversion_schema_fields(self):
        conversion = UnitConversion(
            parameter="Random glucose",
            original_value=76.0,
            original_unit="mg/dL",
            converted_value=4.22,
            converted_unit="mmol/L",
        )

        assert conversion.parameter == "Random glucose"
        assert conversion.original_value == 76.0
        assert conversion.original_unit == "mg/dL"
        assert conversion.converted_value == 4.22
        assert conversion.converted_unit == "mmol/L"
        assert conversion.model_dump() == {
            "parameter": "Random glucose",
            "original_value": 76.0,
            "original_unit": "mg/dL",
            "converted_value": 4.22,
            "converted_unit": "mmol/L",
        }

    def test_mr_patel_case_has_three_conversions(self, cases):
        conversions = cases["mr-patel"].unit_conversions
        assert len(conversions) == 3

        by_parameter = {conversion.parameter: conversion for conversion in conversions}
        assert set(by_parameter) == {"Random glucose", "Creatinine", "Albumin"}

        glucose = by_parameter["Random glucose"]
        assert glucose.original_value == pytest.approx(76.0)
        assert glucose.original_unit == "mg/dL"
        assert glucose.converted_value == pytest.approx(4.22, abs=0.01)
        assert glucose.converted_unit == "mmol/L"

        creatinine = by_parameter["Creatinine"]
        assert creatinine.original_value == pytest.approx(2.4)
        assert creatinine.original_unit == "mg/dL"
        assert creatinine.converted_value == pytest.approx(212.0, abs=0.5)
        assert creatinine.converted_unit == "umol/L"

        albumin = by_parameter["Albumin"]
        assert albumin.original_value == pytest.approx(3.1)
        assert albumin.original_unit == "g/dL"
        assert albumin.converted_value == pytest.approx(31.0)
        assert albumin.converted_unit == "g/L"


# ---------------------------------------------------------------------------
# 10-20. FastAPI endpoints
# ---------------------------------------------------------------------------


class TestFastAPIEndpoints:
    def test_health_contract(self, client, cases, monkeypatch):
        """Stub the live 7-model probe so this stays deterministic and offline."""

        class _StubService:
            def is_configured(self) -> bool:
                return True

            def health_check(self) -> dict:
                return {"configured": True, "ok": True, "models": {}}

        monkeypatch.setattr(main_mod, "get_cohere_service", lambda: _StubService())

        response = client.get("/api/health")
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["status"] == "ok"
        assert len(payload["cases"]) == 3
        assert set(payload["cases"]) == set(cases)
        assert payload["assets"]["slip"] is True
        assert payload["assets"]["rounding"] is True

    def test_cases_contract(self, client, cases):
        response = client.get("/api/cases")
        assert response.status_code == 200, response.text
        payload = response.json()

        assert [row["case_id"] for row in payload["cases"]] == list(cases)
        for row in payload["cases"]:
            assert row["display_name"].strip()
            assert row["country_context"] in {"canada", "india"}

    def test_api_risk_returns_raw_glucoguard_prediction(self, client):
        """POST /api/risk is Noel's raw endpoint: calibrated probability verbatim."""

        response = client.post(
            "/api/risk",
            json={
                "age": 72, "sex": "F", "egfr": 19, "glucose_mmol_l": 4.3,
                "meds": ["metformin", "glargine", "empagliflozin", "linagliptin"],
                "other_med_classes": 2,
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        # HOOKUP.md sanity table: Mrs. Gupta scores 0.1694 on this exact request
        assert payload["probability"] == pytest.approx(0.1694, abs=5e-4)
        assert payload["risk_band"] == "high"
        assert payload["xgb"] == pytest.approx(0.3242, abs=5e-4)
        assert payload["lr"] == pytest.approx(0.0146, abs=5e-4)
        assert payload["relative_to_base_rate"] == pytest.approx(
            payload["probability"] / 0.025, abs=1e-3
        )
        assert payload["top_drivers"] and all(
            {"feature", "label", "log_odds", "missing"} <= set(d) for d in payload["top_drivers"]
        )

        # partial/empty requests stay valid: every GlucoGuard field is optional
        minimal = client.post("/api/risk", json={"age": 65, "meds": ["metformin"], "sex": "M"})
        assert minimal.status_code == 200, minimal.text
        assert 0.0 < minimal.json()["probability"] < 1.0

        empty = client.post("/api/risk", json={})
        assert empty.status_code == 200, empty.text
        assert 0.0 < empty.json()["probability"] < 1.0

    @requires_cohere
    def test_analyze_note_gupta(self, client):
        response = client.post("/api/analyze-note", json={"case_id": "mrs-gupta"})
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["case_id"] == "mrs-gupta"
        assert payload["features"]["patient_id"] == "mrs-gupta"

        stage1 = payload["stage1"]
        assert 0.0 < stage1["probability_72h"] < 1.0
        assert len(stage1["conformal_interval_90"]) == 2
        low, high = stage1["conformal_interval_90"]
        assert low <= stage1["probability_72h"] <= high
        assert stage1["risk_band"] == "high"
        assert [b["window"] for b in stage1["hazard_trajectory"]] == [
            "0-8h",
            "8-24h",
            "24-72h",
        ]
        assert stage1["shr"]["value"] > 0
        assert stage1["top_drivers"]
        assert stage1["model_metadata"]["auroc"] > 0

        synthesis = payload["physician_synthesis"]
        assert synthesis["narrative"].strip(), "physician narrative must not be empty"
        assert isinstance(synthesis["citations"], list)
        assert payload["patient_card"].strip(), "patient card must not be empty"

        telemetry = synthesis["cohere_telemetry"]
        assert telemetry, "expected at least one Cohere telemetry row"
        for row in telemetry:
            assert row["model"].strip()
            assert row["purpose"].strip()
            assert isinstance(row["success"], bool)

    def test_counterfactual_endpoint_is_deterministic(self, client):
        response = client.post(
            "/api/counterfactual",
            json={
                "case_id": "mrs-gupta",
                "interventions": {
                    "hold_metformin": True,
                    "hold_empagliflozin": True,
                    "glargine_units": 8,
                    "q4h_poct_monitoring": True,
                },
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["case_id"] == "mrs-gupta"
        assert payload["simulated_probability_72h"] < payload["base_probability_72h"]
        assert payload["delta"] < 0.0

        applied = set(payload["interventions_applied"])
        assert applied == {
            "hold_metformin",
            "hold_empagliflozin",
            "glargine_units",
            "q4h_poct_monitoring",
        }

        covered = _intervention_keys(payload["per_intervention_delta"])
        for row in payload["per_intervention_delta"]:
            assert set(row) >= {"intervention", "delta"}
            assert row["delta"] <= 0.0

        for field in applied:
            assert any(key == field or key.startswith(f"{field}=") for key in covered), (
                f"per_intervention_delta does not cover applied intervention {field}"
            )
        assert "glargine_units=8" in covered

    @requires_cohere
    def test_parse_sample_slip(self, client):
        response = client.post("/api/parse-sample-slip")
        assert response.status_code == 200, response.text
        payload = response.json()

        markdown = payload["markdown_text"]
        assert markdown.strip()
        assert "glucose" in markdown.lower()

        conversions = {row["parameter"]: row for row in payload["unit_conversions"]}

        glucose = conversions["Random (Blood) Glucose"]
        assert glucose["original_value"] == pytest.approx(77.0)
        assert glucose["original_unit"] == "mg/dL"
        assert glucose["converted_value"] == pytest.approx(4.28, abs=0.01)
        assert glucose["converted_unit"] == "mmol/L"

        creatinine = conversions["Creatinine"]
        assert creatinine["original_value"] == pytest.approx(2.65)
        assert creatinine["original_unit"] == "mg/dL"
        assert creatinine["converted_value"] == pytest.approx(234.0, abs=1.0)
        assert creatinine["converted_unit"] == "umol/L"

    @requires_cohere
    def test_transcribe_sample(self, client):
        response = client.post("/api/transcribe-sample", json={"language": "en"})
        assert response.status_code == 200, response.text
        payload = response.json()

        text = payload["text"]
        assert text.strip(), "transcription must not be empty"
        assert re.search(r"glucose|creatinine|gupta|heart failure", text, re.IGNORECASE), (
            f"transcript does not mention an expected clinical term: {text!r}"
        )

    @requires_cohere
    def test_translate_discharge_hindi(self, client):
        response = client.post(
            "/api/translate-discharge",
            json={"case_id": "mrs-gupta", "language": "hi"},
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["language"] == "hi"
        assert payload["plain_summary"].strip()
        assert payload["translated_text"].strip()

    @requires_cohere
    def test_ask_clinical_with_citations(self, client):
        response = client.post(
            "/api/ask-clinical",
            json={"question": "Should empagliflozin be held with poor oral intake?"},
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["answer"].strip()
        assert len(payload["passages"]) >= 1
        assert len(payload["rerank_telemetry"]) == 8
        for row in payload["rerank_telemetry"]:
            assert row["rank_before"] >= 1
            assert row["rank_after"] >= 1

    def test_assets_and_path_traversal(self, client):
        response = client.get("/api/assets/sample_indian_lab_slip.png")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("image/png")
        assert response.content.startswith(b"\x89PNG\r\n\x1a\n")

        for path in (
            "/api/assets/../schemas.py",
            "/api/assets/%2e%2e%2fschemas.py",
            "/api/assets/not-whitelisted.png",
        ):
            assert client.get(path).status_code == 404, path

    @requires_cohere
    def test_parse_document_multipart(self, client):
        image = LAB_SLIP_PATH.read_bytes()
        response = client.post(
            "/api/parse-document",
            files={"file": ("sample_indian_lab_slip.png", image, "image/png")},
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["markdown_text"].strip()
        assert payload["unit_conversions"], "multipart parse must return SI conversions"

    def test_unknown_case_and_empty_body(self, client):
        unknown = client.post("/api/analyze-note", json={"case_id": "no-such-case"})
        assert unknown.status_code == 404

        empty = client.post("/api/analyze-note", json={})
        assert empty.status_code == 422

        empty_counterfactual = client.post("/api/counterfactual", json={})
        assert empty_counterfactual.status_code == 422


# ---------------------------------------------------------------------------
# 20b. Suraksha rebrand + P0/P1 regression guards
# ---------------------------------------------------------------------------

_DEVANAGARI = re.compile(r"[\u0900-\u097f]")

_ACTION_FLOW_TYPES = {"hold", "reduce", "monitor", "rescue"}


def _interventions_payload(actions: list[dict]) -> dict:
    for action in actions:
        if action["type"] == "set_interventions":
            return action["payload"]
    raise AssertionError(f"no set_interventions action in {actions!r}")


class TestSurakshaFixes:
    def test_demo_manifest_is_rebranded(self, client):
        payload = client.get("/api/demo-manifest").json()
        assert payload["demo_title"] == "Suraksha Guided Demo"

        act3 = next(act for act in payload["acts"] if act["index"] == 3)
        assert "15.3%" in act3["headline"]
        assert "6.2%" in act3["headline"]

        for act in payload["acts"]:
            assert "GlycoBridge" not in act["headline"]
            assert "GlycoBridge" not in act["presenter_cue"]

    def test_static_card_scaffold_covers_every_language(self):
        chrome_keys = (
            "title", "keep_meds_heading", "paused_meds_heading", "warning_heading",
            "emergency_line", "when_to_seek_help", "rescue_heading", "rescue_note",
            "recheck_line", "footer_note",
        )
        for lang in ("hi", "pa", "gu", "fr"):
            i18n = main_mod._CARD_I18N[lang]
            for key in chrome_keys:
                assert i18n[key].strip(), f"{lang}.{key} is empty"
            assert len(i18n["warning_items"]) >= 3
            assert len(i18n["rescue_items"]) == 3
            for row in i18n["rescue_items"]:
                assert row["item"].strip() and row["amount"].strip()
            assert set(i18n["med_names"]) == {
                "metformin", "empagliflozin", "sulfonylurea", "glargine", "linagliptin",
            }
            assert set(i18n["paused_instructions"]) == {
                "metformin", "empagliflozin", "sulfonylurea", "glargine",
            }
            assert "Suraksha" in i18n["footer_note"]
            assert "GlycoBridge" not in i18n["footer_note"]

    def test_translate_discharge_hindi_is_fully_localized(self, client):
        response = client.post(
            "/api/translate-discharge",
            json={"case_id": "mrs-gupta", "language": "hi"},
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["language"] == "hi"
        assert payload["paused_meds"], "Gupta must have paused medications"
        assert payload["rescue_items"], "rescue rows must be present"

        for field in ("title", "patient_line", "plain_summary", "when_to_seek_help", "footer_note"):
            assert _DEVANAGARI.search(payload[field]), f"{field} is not Hindi: {payload[field]!r}"

        assert _DEVANAGARI.search(payload["paused_meds"][0]["instruction"]), (
            f"paused instruction is not Hindi: {payload['paused_meds'][0]['instruction']!r}"
        )
        assert _DEVANAGARI.search(payload["warning_items"][0]), (
            f"warning item is not Hindi: {payload['warning_items'][0]!r}"
        )
        assert _DEVANAGARI.search(payload["rescue_items"][0]["item"]), (
            f"rescue item is not Hindi: {payload['rescue_items'][0]['item']!r}"
        )
        assert _DEVANAGARI.search(payload["rescue_items"][0]["amount"])
        assert _DEVANAGARI.search(payload["emergency_line"])

        # Clean patient line: no AI-filler clutter, no synthetic-case disclosure.
        assert "synthetic teaching case" not in payload["patient_line"]
        assert "Mrs. Gupta" in payload["patient_line"] or "गुप्ता" in payload["patient_line"]

    def test_translate_discharge_offline_uses_localized_templates(self, client, monkeypatch):
        """With Cohere down, every dynamic field must still come back in Hindi."""

        from app.backend import schemas as schema_mod
        from app.backend.cohere_service import TranslateLinesResult

        def _offline_translate_batch(self, texts, target_language, force_refresh=False, strict=False):
            telemetry = schema_mod.CohereTelemetry(
                model="north-small-translate-1.0",
                purpose="translate-lines",
                latency_ms=0.0,
                cache_hit=False,
                success=False,
            )
            return TranslateLinesResult([""] * len(texts), telemetry)

        monkeypatch.setattr(CohereService, "translate_batch", _offline_translate_batch)

        payload = client.post(
            "/api/translate-discharge",
            json={"case_id": "mrs-gupta", "language": "hi"},
        ).json()

        for field in ("title", "patient_line", "plain_summary", "when_to_seek_help"):
            assert _DEVANAGARI.search(payload[field]), f"{field} leaked English offline: {payload[field]!r}"
        assert _DEVANAGARI.search(payload["paused_meds"][0]["instruction"])
        assert _DEVANAGARI.search(payload["keep_meds"][0]["instruction"])
        assert "synthetic teaching case" not in payload["plain_summary"]

    @pytest.mark.parametrize("lang", ["hi", "pa", "gu", "fr"])
    def test_translate_discharge_chrome_localized_all_languages(self, client, lang):
        payload = client.post(
            "/api/translate-discharge",
            json={"case_id": "mr-patel", "language": lang},
        ).json()
        english_chrome = main_mod._CARD_I18N["en"]
        assert payload["title"] != english_chrome["title"]
        assert payload["warning_heading"] != english_chrome["warning_heading"]
        assert payload["rescue_heading"] != english_chrome["rescue_heading"]
        assert payload["footer_note"] != english_chrome["footer_note"]

    def test_counterfactual_exposes_both_citation_keys(self, client):
        response = client.post(
            "/api/counterfactual",
            json={
                "case_id": "mrs-gupta",
                "interventions": {
                    "hold_metformin": True,
                    "hold_empagliflozin": True,
                    "q4h_poct_monitoring": True,
                    "glargine_units": 8,
                },
                "synthesize_rationale": True,
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["simulated_probability_72h"] < payload["base_probability_72h"]
        assert "citations" in payload
        assert "rationale_citations" in payload
        assert payload["citations"] == payload["rationale_citations"]
        assert payload["citations"], "counterfactual must carry guideline evidence"
        for row in payload["citations"]:
            assert row["guideline"].strip()
            assert row["passage"].strip()

    def test_reasoning_audit_always_returns_citations(self, client):
        response = client.post("/api/reasoning-audit", json={"case_id": "mrs-gupta"})
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["citations"], "audit citations must never be empty when passages exist"
        for span in payload["citations"]:
            assert span["passage_id"].strip()
            assert span["source"].strip()
            assert span["end"] >= span["start"] >= 0

    def test_sniff_audio_type_recognizes_webm(self):
        assert CohereService._sniff_audio_type(b"\x1a\x45\xdf\xa3" + b"\x00" * 32) == (
            "audio/webm", "webm",
        )
        assert CohereService._sniff_audio_type(b"RIFF\x00\x00\x00\x00WAVEfmt ") == (
            "audio/wav", "wav",
        )

    def test_transcode_falls_back_cleanly_without_ffmpeg(self, monkeypatch):
        monkeypatch.setattr("app.backend.cohere_service.shutil.which", lambda _cmd: None)
        assert CohereService._transcode_to_wav(b"\x1a\x45\xdf\xa3garbage", "webm") is None

    def test_transcribe_sample_reports_sample_language(self, client):
        response = client.post("/api/transcribe-sample", json={"language": "hi"})
        assert response.status_code == 200, response.text
        assert response.json()["sample_language"] == "en"

    def test_regex_fallback_plan_extracts_glargine_10u(self):
        summary, actions = main_mod._regex_fallback_plan(
            "Hold metformin & empagliflozin, cut glargine to 10U, q4h POCT", "gupta"
        )
        plan = _interventions_payload(actions)
        assert plan["glargine_units"] == 10
        assert plan["hold_metformin"] is True
        assert plan["hold_empagliflozin"] is True
        assert plan["q4h_poct_monitoring"] is True
        assert "glargine_units=10" in summary

    @pytest.mark.parametrize(
        ("transcript", "expected_units"),
        [
            ("reduce the basal insulin to twelve units", 12),
            ("cut glargine to 8u", 8),
            ("titrate lantus at 20 units", 20),
            ("halve the glargine", 8),  # Gupta baseline 16 U/day -> 50%
        ],
    )
    def test_regex_fallback_plan_glargine_variants(self, transcript, expected_units):
        _, actions = main_mod._regex_fallback_plan(transcript, "gupta")
        assert _interventions_payload(actions)["glargine_units"] == expected_units

    @pytest.mark.parametrize(
        ("case_id", "min_steps"),
        [("mrs-gupta", 4), ("mr-patel", 4), ("mrs-chen", 3)],
    )
    def test_analyze_note_returns_structured_action_flow(self, client, case_id, min_steps):
        response = client.post("/api/analyze-note", json={"case_id": case_id})
        assert response.status_code == 200, response.text
        flow = response.json()["action_flow"]

        assert 3 <= len(flow) <= 4
        assert len(flow) >= min_steps
        assert "rescue" in {step["step_type"] for step in flow}
        for step in flow:
            assert step["id"].strip()
            assert step["title"].strip()
            assert step["detail"].strip()
            assert step["step_type"] in _ACTION_FLOW_TYPES
            citation_idx = step.get("citation_idx")
            assert citation_idx is None or citation_idx >= 1
        if case_id != "mrs-chen":  # the low-risk control has no medication levers
            assert any(step.get("lever_key") for step in flow)


# ---------------------------------------------------------------------------
# 20c. Act 0 live intake: bundled page assets, health provenance, preset replay
# ---------------------------------------------------------------------------


class TestAct0IntakePipeline:
    """Offline-safe guards for the 3-page PDF intake pinned by the frontend.

    The Cohere parse layer is stubbed to "unreachable" so the preset path
    replays the verbatim pp. 5-7 fallback markdown deterministically, exactly
    like a demo machine with no CO_API_KEY and no network.
    """

    def test_intake_page_assets_are_served(self, client):
        for name in ("mrs_gupta_note_p5.png", "mrs_gupta_note_p6.png", "mrs_gupta_note_p7.png"):
            response = client.get(f"/api/assets/{name}")
            assert response.status_code == 200, name
            assert response.headers["content-type"].startswith("image/png"), name
            assert response.content.startswith(b"\x89PNG\r\n\x1a\n"), name

    def test_health_reports_stage1_provenance(self, client, monkeypatch):
        class _StubService:
            def is_configured(self) -> bool:
                return False

            def health_check(self) -> dict:
                return {"configured": False, "ok": False, "models": {}}

        monkeypatch.setattr(main_mod, "get_cohere_service", lambda: _StubService())

        response = client.get("/api/health")
        assert response.status_code == 200, response.text
        payload = response.json()

        metrics = payload["stage1_metrics"]
        assert metrics["artifact_loaded"] is True
        assert metrics["test_auroc"] == pytest.approx(0.827), (
            "hidden-test AUROC must come straight from the GlucoGuard bundle metrics"
        )
        assert metrics["swap_ready"] is True
        assert metrics["active_name"].strip()
        assert metrics["artifact_path"].endswith("app/backend/glucoguard_model.json")
        # Noel's official hidden-test metrics, reported accurately
        assert metrics["model_format"] == "glucoguard-ensemble-v1"
        assert metrics["auroc"] == pytest.approx(0.827)
        assert metrics["r2"] == pytest.approx(0.150)
        assert metrics["emax"] == pytest.approx(0.099)
        assert metrics["eavg"] == pytest.approx(0.014)
        assert metrics["ece"] == pytest.approx(0.014)
        assert metrics["slope"] == pytest.approx(1.326)
        assert "GlucoGuard" in metrics["source"] and "0.827" in metrics["source"]
        assert payload["assets"]["intake_pages"] is True

    def test_intake_preset_replays_offline_pipeline(self, client, monkeypatch):
        class _OfflineService:
            def parse_document(self, image_bytes, force_refresh=False, strict=False):
                telemetry = CohereTelemetry(
                    model="parse-v5.0",
                    purpose="parse",
                    latency_ms=0.0,
                    cache_hit=False,
                    success=False,
                )
                return ParseResult("", telemetry)

        monkeypatch.setattr(main_mod, "get_cohere_service", lambda: _OfflineService())

        response = client.post("/api/intake-admission-pdf", json={"preset": "mrs_gupta_pdf"})
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["mode"] == "fallback"
        assert payload["source_title"].strip()
        assert payload["total_latency_ms"] >= 0

        assert [page["page_number"] for page in payload["pages"]] == [5, 6, 7]
        for page in payload["pages"]:
            assert page["image_url"].startswith("/api/assets/mrs_gupta_note_p"), page
            assert page["label"].strip()
            assert page["markdown_snippet"].strip()
            assert page["highlights"], f"page {page['page_number']} has no highlights"

        assert [stage["id"] for stage in payload["stages"]] == [
            "document", "parse", "extract", "stage1",
        ]
        for stage in payload["stages"]:
            assert stage["status"] == "done"
            assert stage["latency_ms"] >= 0
            assert stage["metric"].strip()

        assert [group["group"] for group in payload["extracted_groups"]] == [
            "Glycemic Trap", "Renal & Intake Stress", "Active Diabetes Meds",
        ]
        for group in payload["extracted_groups"]:
            assert group["items"]
            for item in group["items"]:
                assert item["label"].strip() and item["value"].strip()
                assert item["page"] in {5, 6, 7}
                assert item["flag"] in {"danger", "teal", "neutral"}

        assert payload["combined_markdown"].strip()
        assert payload["stage1_model"]["test_auroc"] == pytest.approx(0.827)
        assert payload["stage1_model"]["artifact_path"].endswith(
            "app/backend/glucoguard_model.json"
        )
        assert payload["stage1_model"]["swap_ready"].strip()

        result = payload["stage1_result"]
        assert 0.0 < result["probability_72h"] < 1.0
        low, high = result["conformal_interval_90"]
        assert 0.0 <= low <= result["probability_72h"] <= high <= 1.0
        assert result["peak_risk_window"].strip()
        assert result["severity"] in {"critical", "caution", "stable", "info"}

    def test_intake_rejects_unknown_preset(self, client):
        response = client.post("/api/intake-admission-pdf", json={"preset": "no_such_preset"})
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# 21-22. Guideline corpus integrity + live retrieval
# ---------------------------------------------------------------------------


class TestGuidelinesRAG:
    def test_corpus_integrity(self):
        passages = guidelines_rag.GUIDELINE_PASSAGES
        assert len(passages) == 14

        canada = [p for p in passages if p.country == "canada"]
        india = [p for p in passages if p.country == "india"]
        assert len(canada) == 10
        assert len(india) == 4

        assert {p.chapter for p in canada} == {
            "In-Hospital Management of Diabetes",
            "Hypoglycemia in Adults",
            "Pharmacologic Glycemic Management of Type 2 Diabetes in Adults - 2024 Update",
            "Glycemic Management in Adults with Type 1 Diabetes",
        }

        for passage in passages:
            assert isinstance(passage, GuidelinePassage)
            for field in ("id", "source", "chapter", "title", "text"):
                assert getattr(passage, field).strip(), f"{passage.id}: empty {field}"

        ids = [p.id for p in passages]
        assert len(ids) == len(set(ids)), "guideline passage ids must be unique"

    @requires_cohere
    def test_ensure_index_skips_reembedding(self, monkeypatch):
        embed_calls: list[str] = []
        original_embed = guidelines_rag._default_service.embed_documents

        def counting_embed_documents(*args, **kwargs):
            embed_calls.append("embed")
            return original_embed(*args, **kwargs)

        monkeypatch.setattr(
            guidelines_rag._default_service, "embed_documents", counting_embed_documents
        )

        # Clear the in-process guard so the on-disk completeness check runs.
        saved_attempted = guidelines_rag._index_attempted
        saved_collection = guidelines_rag._collection
        collection = None
        guidelines_rag._index_attempted = False
        guidelines_rag._collection = None
        try:
            collection = guidelines_rag.ensure_index()
            assert collection is not None, "ChromaDB index unavailable"
            assert collection.count() == len(guidelines_rag.GUIDELINE_PASSAGES)

            calls_after_first = len(embed_calls)
            again = guidelines_rag.ensure_index()
            assert again is not None
            assert len(embed_calls) == calls_after_first, (
                "ensure_index re-embedded an already complete collection"
            )
        finally:
            guidelines_rag._collection = collection if collection is not None else saved_collection
            guidelines_rag._index_attempted = (
                True if guidelines_rag._collection is not None else saved_attempted
            )

    @requires_cohere
    def test_retrieve_returns_four_passages_with_eight_rerank_rows(self):
        passages, rerank_telemetry, cohere_telemetry = guidelines_rag.retrieve(
            "poor oral intake eGFR 19 metformin SGLT2 inhibitor sick day", top_k=4
        )

        assert len(passages) == 4
        assert all(p.id in guidelines_rag.PASSAGE_BY_ID for p in passages)

        assert len(rerank_telemetry) == 8
        assert {row.rank_before for row in rerank_telemetry} == set(range(1, 9))
        for row in rerank_telemetry:
            assert row.rank_after >= 1
            assert row.title.strip()
            if row.kept:
                assert row.score_after is not None

        assert any(row.kept for row in rerank_telemetry)
        assert len(cohere_telemetry) >= 2, "expected embed-query + rerank telemetry"

        top_ids = {p.id for p in passages}
        assert "dc-pharm-sglt2i-sadmans" in top_ids, (
            f"sick-day/SGLT2i/metformin passage missing from top 4: {sorted(top_ids)}"
        )


# ---------------------------------------------------------------------------
# 23. Live chat-with-citations smoke
# ---------------------------------------------------------------------------


class TestCohereChatCitations:
    @requires_cohere
    def test_chat_with_citations_parses_spans_and_sources(self):
        passages = guidelines_rag.GUIDELINE_PASSAGES[:2]
        documents = [
            {
                "id": passage.id,
                "data": {
                    "source": passage.source,
                    "chapter": passage.chapter,
                    "country": passage.country,
                    "title": passage.title,
                    "text": passage.text,
                },
            }
            for passage in passages
        ]
        doc_ids = {document["id"] for document in documents}
        doc_sources = {document["data"]["source"] for document in documents}

        result = get_cohere_service().chat_with_citations(
            messages=[
                {
                    "role": "user",
                    "content": (
                        "According to the documents, at what blood glucose should "
                        "inpatient hypoglycemia be treated? Cite the source."
                    ),
                }
            ],
            documents=documents,
            system="Answer ONLY from the provided documents. Cite them.",
        )

        assert result.telemetry.success, result.telemetry
        assert result.answer.strip()
        assert result.citations, "expected at least one parsed citation"

        for citation in result.citations:
            assert isinstance(citation, CitationSpan)
            assert isinstance(citation.start, int) and citation.start >= 0
            assert isinstance(citation.end, int) and citation.end >= citation.start
            assert isinstance(citation.text, str)
            assert citation.passage_id in doc_ids
            assert citation.source in doc_sources

        assert any(citation.text.strip() for citation in result.citations)


# ---------------------------------------------------------------------------
# 24. Act 0 pinned contract, 6-act manifest and the upload path
# ---------------------------------------------------------------------------

_INTAKE_RESPONSE_KEYS = {
    "source_title",
    "mode",
    "total_latency_ms",
    "pages",
    "stages",
    "extracted_groups",
    "combined_markdown",
    "stage1_model",
    "stage1_result",
}
_INTAKE_PAGE_KEYS = {"page_number", "label", "image_url", "markdown_snippet", "highlights"}
_INTAKE_STAGE_KEYS = {"id", "label", "model", "status", "latency_ms", "metric"}
_INTAKE_ITEM_KEYS = {"label", "value", "page", "flag"}
_INTAKE_MODEL_KEYS = {
    "active_name", "artifact_path", "cv_auroc", "test_auroc",
    "test_r2", "test_eavg", "test_slope", "swap_ready",
}
_INTAKE_RESULT_KEYS = {
    "probability_72h", "conformal_interval_90", "peak_risk_window", "severity",
}


def _offline_parse_service():
    """A Cohere stand-in whose parse-v5.0 calls always fail (offline demo mode)."""

    class _OfflineService:
        def parse_document(self, image_bytes, force_refresh=False, strict=False):
            telemetry = CohereTelemetry(
                model="parse-v5.0",
                purpose="parse",
                latency_ms=0.0,
                cache_hit=False,
                success=False,
            )
            return ParseResult("", telemetry)

    return _OfflineService()


class TestAct0PinnedContract:
    def test_preset_json_is_the_exact_pinned_contract(self, client, monkeypatch):
        monkeypatch.setattr(main_mod, "get_cohere_service", _offline_parse_service)

        response = client.post(
            "/api/intake-admission-pdf",
            json={"preset": "mrs_gupta_pdf", "force_live": False},
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert set(payload) == _INTAKE_RESPONSE_KEYS, sorted(set(payload))
        assert payload["source_title"] == "Diabetes Challenge.pdf · pp. 5–7 (Mrs. Gupta)"
        assert payload["mode"] == "fallback"
        assert isinstance(payload["total_latency_ms"], int) and payload["total_latency_ms"] >= 0

        assert len(payload["pages"]) == 3
        for page in payload["pages"]:
            assert set(page) == _INTAKE_PAGE_KEYS, sorted(set(page))
            number = page["page_number"]
            assert number in {5, 6, 7}
            assert page["image_url"] == f"/api/assets/mrs_gupta_note_p{number}.png"
            assert page["markdown_snippet"].strip()
            assert page["highlights"] and all(line.strip() for line in page["highlights"])

        assert len(payload["stages"]) == 4
        assert [stage["id"] for stage in payload["stages"]] == [
            "document", "parse", "extract", "stage1",
        ]
        for stage in payload["stages"]:
            assert set(stage) == _INTAKE_STAGE_KEYS, sorted(set(stage))
            assert stage["status"] == "done"
            assert isinstance(stage["latency_ms"], int) and stage["latency_ms"] >= 0
            assert stage["model"].strip() and stage["metric"].strip()

        assert len(payload["extracted_groups"]) == 3
        assert [group["group"] for group in payload["extracted_groups"]] == [
            "Glycemic Trap", "Renal & Intake Stress", "Active Diabetes Meds",
        ]
        for group in payload["extracted_groups"]:
            assert group["items"], group["group"]
            for item in group["items"]:
                assert set(item) == _INTAKE_ITEM_KEYS, sorted(set(item))
                assert item["flag"] in {"danger", "teal", "neutral"}
                assert item["page"] in {5, 6, 7}

        assert payload["combined_markdown"].strip()

        model = payload["stage1_model"]
        assert set(model) == _INTAKE_MODEL_KEYS, sorted(set(model))
        assert model["active_name"] == "GlucoGuard Ensemble"
        assert model["artifact_path"] == "app/backend/glucoguard_model.json"
        assert model["cv_auroc"] is None
        assert model["test_auroc"] == pytest.approx(0.827)
        assert model["test_r2"] == pytest.approx(0.150)
        assert model["test_eavg"] == pytest.approx(0.014)
        assert model["test_slope"] == pytest.approx(1.326)
        assert model["swap_ready"].strip()

        result = payload["stage1_result"]
        assert set(result) == _INTAKE_RESULT_KEYS, sorted(set(result))
        # The intake must hand off the *real* Stage 1 engine value, not a mock.
        expected = stage1_engine.predict_hypoglycemia(
            SYNTHETIC_CASES["mrs-gupta"].features, case_id="mrs-gupta"
        )
        assert result["probability_72h"] == pytest.approx(expected.probability_72h)
        assert result["conformal_interval_90"] == pytest.approx(expected.conformal_interval_90)
        assert result["peak_risk_window"] == expected.peak_risk_window
        assert result["severity"] == "critical"

    def test_preset_runs_the_real_parse_cache(self, client):
        """No stub: the live/cached parse-v5.0 path must also honour the contract."""

        response = client.post("/api/intake-admission-pdf", json={"preset": "mrs_gupta_pdf"})
        assert response.status_code == 200, response.text
        payload = response.json()

        assert set(payload) == _INTAKE_RESPONSE_KEYS
        assert payload["mode"] in {"live", "cached", "fallback"}
        assert [page["page_number"] for page in payload["pages"]] == [5, 6, 7]
        assert 0.0 < payload["stage1_result"]["probability_72h"] < 1.0

    def test_upload_png_returns_the_same_contract(self, client, monkeypatch):
        def _fake_parse(self, image_bytes, force_refresh=False, strict=False):
            markdown = (
                "| Investigation | Result |\n| --- | --- |\n"
                "| Random blood glucose | 4.3 mmol/L |\n"
                "| Creatinine | 234 µmol/L |\n"
                "| Estimated GFR | 19 |\n"
            )
            telemetry = CohereTelemetry(
                model="parse-v5.0", purpose="parse", latency_ms=1.0,
                cache_hit=False, success=True,
            )
            return ParseResult(markdown, telemetry)

        monkeypatch.setattr(CohereService, "parse_document", _fake_parse)
        monkeypatch.setattr(main_mod, "_extract_features_from_note", lambda note_text: {})

        image = LAB_SLIP_PATH.read_bytes()
        response = client.post(
            "/api/intake-admission-pdf",
            files={"file": ("admission-note.png", image, "image/png")},
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert set(payload) == _INTAKE_RESPONSE_KEYS
        assert payload["mode"] == "live"
        assert payload["source_title"].startswith("admission-note.png")
        assert len(payload["pages"]) == 1
        assert payload["pages"][0]["image_url"].startswith("data:image/png;base64,")
        assert payload["stage1_result"]["probability_72h"] > 0.0
        assert payload["stage1_model"]["test_auroc"] == pytest.approx(0.827)

    def test_upload_rejects_unsupported_types(self, client):
        response = client.post(
            "/api/intake-admission-pdf",
            files={"file": ("notes.txt", b"not a document", "text/plain")},
        )
        assert response.status_code == 422

    def test_demo_manifest_is_a_six_act_flow_starting_with_live_intake(self, client):
        payload = client.get("/api/demo-manifest").json()

        assert payload["flow"] == [
            "live-intake", "risk-reveal", "lens-rerank",
            "bedside-orders", "patient-bridge", "glass-box",
        ]
        assert [act["id"] for act in payload["acts"]] == payload["flow"]
        assert [act["flow_index"] for act in payload["acts"]] == [1, 2, 3, 4, 5, 6]

        intake = payload["acts"][0]
        assert intake["endpoints"] == ["/api/intake-admission-pdf"]
        assert intake["cohere_models"] == ["parse-v5.0"]
        assert intake["default_case_id"] == "mrs-gupta"

        # Backward compatibility: the legacy 5-act rail indexes are unchanged.
        legacy = {act["id"]: act["index"] for act in payload["acts"]}
        assert legacy["risk-reveal"] == 1
        assert legacy["bedside-orders"] == 3
        assert legacy["glass-box"] == 5

    def test_stage1_reload_reads_the_artifact_from_disk(self, client):
        response = client.post("/api/stage1-reload")
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["reloaded"] is True
        assert payload["artifact_loaded"] is True
        assert payload["test_auroc"] == pytest.approx(0.827)
        assert payload["swap_ready"] is True


# ---------------------------------------------------------------------------
# 21. Risk-stratified monitoring cadence (Act 3 step-down + plan card)
# ---------------------------------------------------------------------------


class TestMonitoringCadence:
    """The four clinical tiers, their boundaries, and the safety override."""

    @pytest.mark.parametrize(
        ("probability", "tier", "poc_prefix"),
        [
            (0.55, "critical", "q1–2h"),
            (0.12, "severe", "q2–4h"),
            (0.05, "moderate", "q4–6h"),
            (0.02, "low", "q6–8h"),
        ],
    )
    def test_all_four_tiers(self, probability, tier, poc_prefix):
        cadence = stage1_engine.compute_monitoring_cadence(probability)

        assert cadence["tier"] == tier
        assert cadence["poc_interval"].startswith(poc_prefix)
        assert cadence["label"].strip()
        assert cadence["lab_interval"].strip()
        assert cadence["labs_recommended"] and all(row.strip() for row in cadence["labs_recommended"])
        assert cadence["escalation"].strip()
        # Exact frontend MonitoringCadence contract: six keys, no more.
        assert set(cadence) == {
            "tier", "label", "poc_interval", "lab_interval", "labs_recommended", "escalation",
        }

    @pytest.mark.parametrize(
        ("probability", "tier"),
        [
            (0.15, "critical"),  # >= 6x the 2.5% GIM base rate (inclusive bound)
            (0.08, "severe"),    # action threshold bound
            (0.04, "moderate"),  # 1.6x base rate bound
            (0.0399, "low"),
            (0.0, "low"),
            (1.0, "critical"),
        ],
    )
    def test_tier_boundaries_are_inclusive(self, probability, tier):
        assert stage1_engine.compute_monitoring_cadence(probability)["tier"] == tier

    def test_critical_safety_flag_escalates_one_tier(self):
        cadence = stage1_engine.compute_monitoring_cadence(
            0.05, [{"code": "HYPO_DOCUMENTED", "severity": "critical"}]
        )

        assert cadence["tier"] == "severe"
        assert cadence["poc_interval"].startswith("q2–4h")

    def test_non_critical_flag_does_not_escalate(self):
        cadence = stage1_engine.compute_monitoring_cadence(
            0.05, [{"code": "POOR_INTAKE", "severity": "high"}]
        )

        assert cadence["tier"] == "moderate"

    def test_escalation_never_exceeds_critical(self):
        cadence = stage1_engine.compute_monitoring_cadence(
            0.55, [{"code": "HYPO_DOCUMENTED", "severity": "critical"}]
        )

        assert cadence["tier"] == "critical"


class TestCadenceOnAnalyzeNote:
    """`POST /api/analyze-note` must expose and act on the cadence."""

    def test_gupta_is_critical_with_intensive_orders(self, client):
        response = client.post("/api/analyze-note", json={"case_id": "mrs-gupta"})
        assert response.status_code == 200, response.text
        payload = response.json()

        cadence = payload["monitoring_cadence"]
        assert cadence["tier"] == "critical"
        assert cadence["poc_interval"] == "q1–2h POC glucose"
        assert cadence["lab_interval"] == "q4–6h BMP / Cr / K+"
        assert payload["stage1"]["monitoring_cadence"]["tier"] == "critical"

        orders = " | ".join(row["order"] for row in payload["lab_orders"])
        assert "q1–2h" in orders, orders
        assert "q4–6h" in orders, orders

        monitor = [step for step in payload["action_flow"] if step["step_type"] == "monitor"]
        assert monitor, payload["action_flow"]
        assert any("q1–2h" in step["title"] for step in monitor), monitor

    def test_chen_is_low_with_routine_orders(self, client):
        response = client.post("/api/analyze-note", json={"case_id": "mrs-chen"})
        assert response.status_code == 200, response.text
        payload = response.json()

        cadence = payload["monitoring_cadence"]
        assert cadence["tier"] == "low"
        assert cadence["poc_interval"] == "q6–8h routine"
        assert cadence["lab_interval"] == "Routine / PRN"

        orders = " | ".join(row["order"] for row in payload["lab_orders"])
        assert "q6–8h" in orders, orders
        assert "q1–2h" not in orders, orders


class TestCadenceOnCounterfactual:
    """All four Gupta levers step the cadence down critical -> moderate."""

    def test_all_four_levers_step_cadence_down(self, client):
        response = client.post(
            "/api/counterfactual",
            json={
                "case_id": "mrs-gupta",
                "interventions": {
                    "hold_metformin": True,
                    "hold_empagliflozin": True,
                    "glargine_units": 8,
                    "q4h_poct_monitoring": True,
                },
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        # Calibrated GlucoGuard scale: 15.3% -> ~6.2%, crossing below the 8% action threshold
        assert payload["base_probability_72h"] == pytest.approx(0.1533, abs=5e-4)
        assert payload["simulated_probability_72h"] == pytest.approx(0.0622, abs=5e-3)

        assert payload["base_monitoring_cadence"]["tier"] == "critical"
        assert payload["base_monitoring_cadence"]["poc_interval"] == "q1–2h POC glucose"

        simulated = payload["monitoring_cadence"]
        assert simulated["tier"] == "moderate"
        assert simulated["poc_interval"] == "q4–6h (AC + HS)"
        assert payload["cadence_step_down"] is True

    def test_zero_levers_keep_the_critical_tier(self, client):
        response = client.post(
            "/api/counterfactual",
            json={"case_id": "mrs-gupta", "interventions": {}},
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["monitoring_cadence"]["tier"] == "critical"
        assert payload["base_monitoring_cadence"]["tier"] == "critical"
        assert payload["cadence_step_down"] is False


# ---------------------------------------------------------------------------
# 22. Ward command centre fleet (35 synthetic beds, 4 wards)
# ---------------------------------------------------------------------------


class TestWardFloor:
    def test_full_floor_shape_and_census(self, client):
        response = client.get("/api/ward-floor")
        assert response.status_code == 200, response.text
        payload = response.json()

        assert [ward["id"] for ward in payload["wards"]] == ["4A", "4B", "4C", "4D"]
        assert len(payload["beds"]) == 35
        # Calibrated GlucoGuard scale (2.5% GIM base rate): 3 critical, 3 severe,
        # 6 moderate, 23 low.
        assert payload["counts"] == {
            "total": 35, "critical": 3, "severe": 3, "moderate": 6, "low": 23,
        }
        assert sum(ward["total_beds"] for ward in payload["wards"]) == 35

        for ward in payload["wards"]:
            assert ward["name"].strip()
            assert ward["subtitle"].strip()
            assert ward["attending"].strip()
            tier_sum = (
                ward["critical_count"] + ward["severe_count"]
                + ward["moderate_count"] + ward["low_count"]
            )
            assert tier_sum == ward["total_beds"]

        for bed in payload["beds"]:
            assert bed["ward"] in {"4A", "4B", "4C", "4D"}
            assert bed["bed_id"].startswith(bed["ward"])
            assert bed["room"].strip()
            assert bed["patient_name"].strip()
            assert bed["age_sex"].strip()
            assert bed["diagnosis"].strip()
            assert 0.0 <= bed["probability_72h"] <= 1.0
            assert bed["monitoring_cadence"]["tier"] == bed["risk_tier"]
            # Hero beds show up to three live Stage 1 driver cards; the
            # low-risk control (Mrs. Chen) honestly shows only her two real
            # drivers now that misleading observational negative med weights
            # (e.g. "On metformin lowers risk") are filtered from the card.
            assert 2 <= len(bed["top_drivers"]) <= 3, bed
            assert all(3 <= len(driver.split()) <= 5 for driver in bed["top_drivers"]), bed
            assert bed["sms_alert_recommended"] == (bed["risk_tier"] in {"critical", "severe"})
            assert bed["admission_glucose_mmol"] > 0
            assert bed["egfr"] > 0
            assert bed["peak_window"] in {"0-8h", "8-24h", "24-72h"}

    def test_hero_beds_anchor_to_live_stage1_scores(self, client, predictions):
        payload = client.get("/api/ward-floor").json()
        by_id = {bed["bed_id"]: bed for bed in payload["beds"]}

        anchors = {
            "4A-03": ("mrs-gupta", "Mrs. Gupta", "critical"),
            "4A-07": ("mrs-chen", "Mrs. Chen", "low"),
            "4B-02": ("mr-patel", "Mr. Patel", "critical"),
        }
        for bed_id, (case_id, name, tier) in anchors.items():
            bed = by_id[bed_id]
            assert bed["case_id"] == case_id
            assert bed["patient_name"] == name
            assert bed["ward"] == bed_id.split("-")[0]
            assert bed["risk_tier"] == tier
            assert bed["probability_72h"] == pytest.approx(
                predictions[case_id].probability_72h, abs=1e-4
            )
            assert bed["monitoring_cadence"]["tier"] == tier
            assert bed["sms_alert_recommended"] is (tier in {"critical", "severe"})

        assert by_id["4A-03"]["monitoring_cadence"]["poc_interval"] == "q1–2h POC glucose"
        assert by_id["4A-07"]["monitoring_cadence"]["poc_interval"] == "q6–8h routine"
        assert by_id["4B-02"]["probability_72h"] == pytest.approx(0.2217, abs=5e-3)

    def test_ward_filter_slices_beds_and_counts(self, client):
        response = client.get("/api/ward-floor", params={"ward": "4A"})
        assert response.status_code == 200, response.text
        payload = response.json()

        assert [ward["id"] for ward in payload["wards"]] == ["4A"]
        assert len(payload["beds"]) == 10
        assert all(bed["ward"] == "4A" for bed in payload["beds"])
        assert payload["counts"] == {
            "total": 10, "critical": 1, "severe": 1, "moderate": 3, "low": 5,
        }
        assert payload["wards"][0]["total_beds"] == 10

    def test_unknown_ward_is_a_clean_404(self, client):
        response = client.get("/api/ward-floor", params={"ward": "9Z"})
        assert response.status_code == 404
        assert "9Z" in response.json()["detail"]

    def test_module_helpers_agree_with_the_endpoint(self, client):
        payload = client.get("/api/ward-floor").json()

        assert len(ward_fleet.list_beds()) == 35
        assert ward_fleet.get_bed("4A", "4A-03")["case_id"] == "mrs-gupta"
        assert ward_fleet.get_bed_by_id("4B-02")["case_id"] == "mr-patel"
        assert ward_fleet.get_bed_by_id("nope") is None
        assert ward_fleet.counts_for(payload["beds"]) == payload["counts"]


# ---------------------------------------------------------------------------
# 23. Physician SMS escalation (simulated + mocked Twilio + history ring)
# ---------------------------------------------------------------------------


_SMS_ENV_KEYS = (
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
    "TWILIO_FROM_NUMBER",
    "TEXTBELT_API_KEY",
    "NTFY_TOPIC",
    "ALERT_DEFAULT_PHONE",
)


class _FakeHttpResponse:
    """Minimal urlopen() stand-in for the mocked Twilio POST."""

    def __init__(self, payload, status=201):
        self._payload = payload
        self.status = status

    def read(self):
        return json.dumps(self._payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class TestSmsEscalation:
    @pytest.fixture(autouse=True)
    def _clean_sms(self, monkeypatch):
        sms_service.reset_history()
        for key in _SMS_ENV_KEYS:
            monkeypatch.delenv(key, raising=False)
        yield
        sms_service.reset_history()

    def test_simulated_mode_formats_and_records_the_page(self, client):
        response = client.post(
            "/api/alerts/sms",
            json={"bed_id": "4A-03", "to_phone": "+15551234567"},
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["status"] == "simulated"
        assert payload["provider"] == "simulated"
        assert payload["message_id"].startswith("SM_SIM_")
        assert payload["to_phone"] == "+15551234567"
        assert payload["detail"] == (
            "Simulated SMS delivery — add TWILIO_* or NTFY_TOPIC to .env for live carrier push"
        )
        assert payload["body"] == (
            "[SURAKSHA CRITICAL] Ward 4A Rm 4A-03 (Mrs. Gupta): "
            "Risk Score 76/100 (15.3% 72h prob) | "
            "Cadence: q1–2h POC glucose. Review basal insulin & hold sick-day agents in Suraksha."
        )
        assert payload["sent_at"].endswith("+00:00")

        history = client.get("/api/alerts/sms/history")
        assert history.status_code == 200
        rows = history.json()
        assert isinstance(rows, list)
        assert len(rows) == 1
        assert rows[0]["message_id"] == payload["message_id"]
        assert rows[0]["body"] == payload["body"]

        floor = client.get("/api/ward-floor").json()
        bed = next(row for row in floor["beds"] if row["bed_id"] == "4A-03")
        assert bed["last_sms_sent_at"] == payload["sent_at"]

    def test_normalize_phone_e164_strict_forms(self):
        assert sms_service.normalize_phone_e164("+1-647-285-0749") == "+16472850749"
        assert sms_service.normalize_phone_e164("(647) 285-0749") == "+16472850749"
        assert sms_service.normalize_phone_e164("647 285 0749") == "+16472850749"
        assert sms_service.normalize_phone_e164("16472850749") == "+16472850749"

    def test_send_alert_normalizes_the_recipient_for_history_and_carriers(self, client):
        response = client.post(
            "/api/alerts/sms",
            json={"bed_id": "4A-03", "to_phone": "+1-647-285-0749"},
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        # recorded history and any carrier both see clean E.164
        assert payload["to_phone"] == "+16472850749"
        assert "Risk Score 76/100 (15.3% 72h prob)" in payload["body"]
        rows = client.get("/api/alerts/sms/history").json()
        assert rows[0]["to_phone"] == "+16472850749"

    def test_custom_note_and_low_risk_cadence_in_body(self, client):
        response = client.post(
            "/api/alerts/sms",
            json={
                "bed_id": "4A-07",
                "to_phone": "+15551234567",
                "custom_note": "Family meeting at 16:00.",
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["body"].startswith("[SURAKSHA LOW] Ward 4A Rm 4A-07 (Mrs. Chen)")
        assert "Cadence: q6–8h routine." in payload["body"]
        assert payload["body"].endswith("Family meeting at 16:00.")

    def test_mocked_twilio_http_post(self, client, monkeypatch):
        monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC_test_sid")
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test_token")
        monkeypatch.setenv("TWILIO_FROM_NUMBER", "+15550001111")
        captured: list[dict] = []

        def fake_urlopen(request, timeout=None):
            captured.append({
                "url": request.full_url,
                "headers": {key.lower(): value for key, value in request.header_items()},
                "data": request.data.decode(),
                "timeout": timeout,
            })
            return _FakeHttpResponse({"sid": "SM_TEST_123", "status": "queued"})

        monkeypatch.setattr(sms_service.urllib.request, "urlopen", fake_urlopen)

        response = client.post(
            "/api/alerts/sms",
            json={"bed_id": "4B-02", "to_phone": "+15557654321"},
        )
        assert response.status_code == 200, response.text
        payload = response.json()

        assert payload["status"] == "sent"
        assert payload["provider"] == "twilio"
        assert payload["message_id"] == "SM_TEST_123"
        assert "Twilio accepted message SM_TEST_123" in payload["detail"]

        assert len(captured) == 1
        call = captured[0]
        assert call["url"] == (
            "https://api.twilio.com/2010-04-01/Accounts/AC_test_sid/Messages.json"
        )
        assert call["timeout"] == sms_service.HTTP_TIMEOUT_SECONDS
        assert call["headers"]["authorization"].startswith("Basic ")
        assert "application/x-www-form-urlencoded" in call["headers"]["content-type"]

        from urllib.parse import parse_qs

        form = parse_qs(call["data"])
        assert form["To"] == ["+15557654321"]
        assert form["From"] == ["+15550001111"]
        assert form["Body"][0].startswith("[SURAKSHA CRITICAL] Ward 4B Rm 4B-02 (Mr. Patel)")
        assert "Risk Score 87/100 (22.2% 72h prob)" in form["Body"][0]

    def test_twilio_wins_over_ntfy(self, client, monkeypatch):
        monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC_test_sid")
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test_token")
        monkeypatch.setenv("TWILIO_FROM_NUMBER", "+15550001111")
        monkeypatch.setenv("NTFY_TOPIC", "suraksha-test")
        monkeypatch.setattr(
            sms_service.urllib.request,
            "urlopen",
            lambda request, timeout=None: _FakeHttpResponse({"sid": "SM_PRIORITY"}),
        )

        payload = client.post(
            "/api/alerts/sms",
            json={"bed_id": "4A-03", "to_phone": "+15557654321"},
        ).json()

        assert payload["provider"] == "twilio"
        assert payload["message_id"] == "SM_PRIORITY"

    def test_failed_carrier_returns_502_and_is_recorded(self, client, monkeypatch):
        monkeypatch.setenv("TWILIO_ACCOUNT_SID", "AC_test_sid")
        monkeypatch.setenv("TWILIO_AUTH_TOKEN", "test_token")
        monkeypatch.setenv("TWILIO_FROM_NUMBER", "+15550001111")

        def boom(request, timeout=None):
            raise sms_service.urllib.error.URLError("carrier down")

        monkeypatch.setattr(sms_service.urllib.request, "urlopen", boom)

        response = client.post(
            "/api/alerts/sms",
            json={"bed_id": "4A-03", "to_phone": "+15557654321"},
        )
        assert response.status_code == 502, response.text
        payload = response.json()
        assert payload["status"] == "failed"
        assert payload["provider"] == "twilio"

        rows = client.get("/api/alerts/sms/history").json()
        assert rows[0]["status"] == "failed"

    def test_history_ring_buffer_caps_at_fifty(self, client):
        for _ in range(55):
            response = client.post(
                "/api/alerts/sms",
                json={"probability_72h": 0.5, "to_phone": "+15551234567"},
            )
            assert response.status_code == 200, response.text

        rows = client.get("/api/alerts/sms/history").json()
        assert len(rows) == sms_service.RING_SIZE == 50
        assert len({row["message_id"] for row in rows}) == 50

    def test_unknown_bed_and_missing_input_are_rejected(self, client):
        assert client.post(
            "/api/alerts/sms", json={"bed_id": "9Z-99", "to_phone": "+15551234567"}
        ).status_code == 404
        assert client.post(
            "/api/alerts/sms", json={"ward": "4A", "room": "4A-99", "to_phone": "+15551234567"}
        ).status_code == 404
        assert client.post(
            "/api/alerts/sms", json={"to_phone": "+15551234567"}
        ).status_code == 422

    def test_ntfy_mobile_push_transport(self, client, monkeypatch):
        monkeypatch.setenv("NTFY_TOPIC", "suraksha-demo")
        captured: dict = {}

        def fake_urlopen(request, timeout=None):
            captured.update({
                "url": request.full_url,
                "headers": {key.lower(): value for key, value in request.header_items()},
                "data": request.data.decode(),
                "timeout": timeout,
            })
            return _FakeHttpResponse({"id": "ntfy_abc123"})

        monkeypatch.setattr(sms_service.urllib.request, "urlopen", fake_urlopen)

        payload = client.post(
            "/api/alerts/sms",
            json={"bed_id": "4B-02", "to_phone": "+15557654321"},
        ).json()

        assert payload["status"] == "sent"
        assert payload["provider"] == "ntfy"
        assert payload["message_id"] == "ntfy_abc123"
        assert captured["url"] == "https://ntfy.sh/suraksha-demo"
        assert captured["headers"]["priority"] == "5"
        assert "SURAKSHA CRITICAL" in captured["headers"]["title"]
        assert "Ward 4B Rm 4B-02" in captured["headers"]["title"]
        assert captured["data"].startswith("[SURAKSHA CRITICAL]")

    def test_textbelt_transport_and_priority_over_ntfy(self, client, monkeypatch):
        monkeypatch.setenv("TEXTBELT_API_KEY", "tb_test_key")
        monkeypatch.setenv("NTFY_TOPIC", "suraksha-demo")
        captured: dict = {}

        def fake_urlopen(request, timeout=None):
            captured.update({"url": request.full_url, "data": request.data.decode()})
            return _FakeHttpResponse({"success": True, "textId": "12345", "quotaRemaining": 99})

        monkeypatch.setattr(sms_service.urllib.request, "urlopen", fake_urlopen)

        payload = client.post(
            "/api/alerts/sms",
            json={"bed_id": "4A-07", "to_phone": "+15557654321"},
        ).json()

        assert payload["status"] == "sent"
        assert payload["provider"] == "textbelt"
        assert payload["message_id"] == "12345"
        assert captured["url"] == "https://textbelt.com/text"
        assert "key=tb_test_key" in captured["data"]
        assert "phone=%2B15557654321" in captured["data"]


# ---------------------------------------------------------------------------
# 25. Driver-ordering regression guards: protective factors never outrank
#     risk-raising ones (GlucoGuard med filter + positives-first ordering)
# ---------------------------------------------------------------------------


def _assert_positives_first(entries: list[dict], contribution_key: str, context: str) -> None:
    """No negative (-risk) driver may hold a lower index than a positive one."""

    assert entries, f"{context}: no drivers to check"
    first_negative = next(
        (i for i, d in enumerate(entries) if d[contribution_key] <= 0), len(entries)
    )
    last_positive = max(
        (i for i, d in enumerate(entries) if d[contribution_key] > 0), default=-1
    )
    assert last_positive < first_negative, (
        f"{context}: protective driver at index {first_negative} ranks above a "
        f"+risk driver at index {last_positive}: "
        f"{[(d.get('feature'), d[contribution_key]) for d in entries]}"
    )


class TestDriverOrderingNeverProtectiveFirst:
    """A green -risk factor must never crowd out a red +risk factor.

    GlucoGuard's observational negative med weights (med_sglt2, med_dpp4, ...)
    are cohort artifacts: "On SGLT2i lowers risk" is never displayed on an
    acute sick-day patient, and every +risk driver precedes every -risk one.
    """

    @pytest.mark.parametrize("case_id", ["mrs-gupta", "mr-patel"])
    def test_analyze_note_positives_precede_protective(self, client, case_id):
        response = client.post("/api/analyze-note", json={"case_id": case_id})
        assert response.status_code == 200, response.text
        payload = response.json()

        stage1_drivers = payload["stage1"]["top_drivers"]
        presentation_drivers = payload["drivers"]
        assert stage1_drivers and presentation_drivers, case_id

        _assert_positives_first(stage1_drivers, "shap", f"{case_id} stage1.top_drivers")
        _assert_positives_first(
            presentation_drivers, "contribution", f"{case_id} drivers"
        )

    @pytest.mark.parametrize("case_id", ["mrs-gupta", "mr-patel"])
    def test_analyze_note_med_sglt2_never_negative(self, client, case_id):
        response = client.post("/api/analyze-note", json={"case_id": case_id})
        assert response.status_code == 200, response.text
        payload = response.json()

        for d in payload["stage1"]["top_drivers"]:
            is_sglt2 = d["feature"] == "home_sglt2i" or "sglt2" in d["label"].lower()
            if is_sglt2:
                assert d["shap"] > 0, (
                    f"{case_id}: med_sglt2 surfaced with negative contribution "
                    f"({d['label']}, shap={d['shap']})"
                )
        # and the same guarantee on the presentation list
        for d in payload["drivers"]:
            if "sglt2" in str(d["feature"]).lower():
                assert d["contribution"] > 0, f"{case_id}: {d}"

    def test_engine_filters_negative_observational_med_weights(self, predictions):
        for case_id in ("mrs-gupta", "mr-patel", "mrs-chen"):
            for d in predictions[case_id].top_drivers:
                if d.feature == "home_sglt2i":
                    assert d.shap > 0, f"{case_id}: med_sglt2 driver has shap={d.shap}"

    def test_rerank_lens_never_leads_with_protective_on_critical_patients(self, client):
        for lens in ("shap", "modifiable", "renal", "overnight"):
            response = client.post(
                "/api/rerank-drivers", json={"case_id": "mrs-gupta", "lens": lens}
            )
            assert response.status_code == 200, response.text
            _assert_positives_first(
                response.json()["ordered_drivers"], "shap", f"mrs-gupta lens={lens}"
            )

    def test_rerank_explicit_drivers_on_critical_case_keep_positives_first(self, client):
        response = client.post(
            "/api/rerank-drivers",
            json={
                "case_id": "mrs-gupta",
                "lens": "shap",
                "drivers": [
                    {"feature": "a", "label": "Protective big", "value": 1,
                     "shap": -0.9, "modifiable": False},
                    {"feature": "b", "label": "Positive small", "value": 1,
                     "shap": 0.1, "modifiable": False},
                    {"feature": "c", "label": "Positive big", "value": 1,
                     "shap": 0.5, "modifiable": False},
                ],
            },
        )
        assert response.status_code == 200, response.text
        _assert_positives_first(
            response.json()["ordered_drivers"], "shap", "explicit drivers on mrs-gupta"
        )

    def test_format_alert_leads_with_the_100_point_risk_score(self):
        body = sms_service.format_alert(
            tier="critical",
            ward="4A",
            room="4A-03",
            patient_label="Mrs. Gupta",
            probability_72h=0.1533,
            poc_interval="q1–2h POC glucose",
        )

        assert "Risk Score 76/100" in body
        assert "Risk Score 76/100 (15.3% 72h prob)" in body
        # the 0-100 index leads the numeric readouts, right after the bed line
        assert body.startswith("[SURAKSHA CRITICAL] Ward 4A Rm 4A-03 (Mrs. Gupta): Risk Score 76/100")
        assert body == (
            "[SURAKSHA CRITICAL] Ward 4A Rm 4A-03 (Mrs. Gupta): "
            "Risk Score 76/100 (15.3% 72h prob) | "
            "Cadence: q1–2h POC glucose. Review basal insulin & hold sick-day agents in Suraksha."
        )
