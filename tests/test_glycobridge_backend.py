"""Thorough pytest suite for the GlycoBridge backend.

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
import os
import re
from pathlib import Path

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from app.backend import guidelines_rag, stage1_engine
from app.backend import main as main_mod
from app.backend.cohere_service import get_cohere_service
from app.backend.main import app
from app.backend.schemas import (
    CitationSpan,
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

        assert 0.29 < prediction.probability_72h < 0.55, (
            f"Gupta probability {prediction.probability_72h} outside the calibrated envelope"
        )
        assert prediction.probability_72h >= 0.30, "Gupta must clear the high-risk floor"

        low, high = prediction.conformal_interval_90
        assert low <= prediction.probability_72h <= high, (
            f"conformal interval {prediction.conformal_interval_90} does not bracket "
            f"p={prediction.probability_72h}"
        )
        assert prediction.peak_risk_window == "8-24h"
        assert prediction.risk_band == "high"
        assert prediction.case_id == "mrs-gupta"
        assert prediction.abstain is False

    def test_mr_patel_elevated_risk_envelope(self, predictions):
        prediction = predictions["mr-patel"]

        assert 0.37 < prediction.probability_72h < 0.65, (
            f"Patel probability {prediction.probability_72h} outside the calibrated envelope"
        )
        low, high = prediction.conformal_interval_90
        assert low <= prediction.probability_72h <= high
        assert prediction.risk_band == "high"
        assert prediction.case_id == "mr-patel"

    def test_mrs_chen_low_risk_control(self, predictions):
        prediction = predictions["mrs-chen"]

        assert prediction.probability_72h < 0.10, (
            f"Chen probability {prediction.probability_72h} is not a low-risk control"
        )
        assert prediction.risk_band == "low"
        low, high = prediction.conformal_interval_90
        assert low <= prediction.probability_72h <= high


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
    def test_all_interventions_reduce_risk_by_at_least_ten_points(self, cases):
        features = cases["mrs-gupta"].features
        base = stage1_engine.predict_hypoglycemia(features, case_id="mrs-gupta")

        result = stage1_engine.run_counterfactual_simulation(
            "mrs-gupta", features, GUPTA_ALL_INTERVENTIONS
        )

        assert result.base_probability_72h == pytest.approx(base.probability_72h)
        assert result.simulated_probability_72h <= base.probability_72h - 0.10, (
            f"combined interventions only moved risk to {result.simulated_probability_72h}"
        )
        assert result.delta <= -0.10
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
            assert 0.0 <= value <= 1.0, f"{name}={value} is not a valid metric"

        benchmark = prediction.cohort_benchmark
        assert benchmark.label.strip()
        assert benchmark.source.strip()
        assert 0.0 < benchmark.prevalence < 0.10, (
            f"cohort prevalence {benchmark.prevalence} is not a plausible inpatient base rate"
        )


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

    def test_counterfactual_applies_levers_from_frontend_payload(self, client):
        # Mirrors lib/api.ts counterfactual(): the flattened Analysis as
        # base_features plus the frontend Interventions shape. Drifted lever
        # keys would parse into "no levers" with a 200, so assert they land.
        analysis = client.post("/api/analyze-note", json={"case_id": "gupta"}).json()
        response = client.post(
            "/api/counterfactual",
            json={
                "base_features": analysis,
                "interventions": {
                    "hold_metformin": True,
                    "hold_empagliflozin": True,
                    "hold_sulfonylurea": False,
                    "q4h_poct_monitoring": True,
                    "glargine_units": 8,
                },
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["interventions_applied"] != []
        assert {"hold_metformin", "hold_empagliflozin", "q4h_poct_monitoring"} <= set(
            payload["interventions_applied"]
        )
        assert payload["simulated_probability_72h"] < payload["base_probability_72h"]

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

    def test_translate_discharge_card_is_fully_localized(self, client):
        payload = client.post(
            "/api/translate-discharge",
            json={"case_id": "mr-patel", "language": "hi"},
        ).json()

        def devanagari(text: str) -> bool:
            return any("\u0900" <= ch <= "\u097f" for ch in text)

        rendered = [
            payload["title"], payload["patient_line"], payload["paused_meds_heading"],
            payload["warning_heading"], payload["emergency_line"], payload["rescue_heading"],
            payload["rescue_note"], payload["recheck_line"], payload["footer_note"],
            payload["when_to_seek_help"],
            *payload["warning_items"],
            *(r["item"] for r in payload["rescue_items"]),
            *(m["med"] for m in payload["paused_meds"]),
            *(m["instruction"] for m in payload["paused_meds"]),
        ]
        assert payload["paused_meds"], "Mr. Patel has paused medications"
        untranslated = [s for s in rendered if not devanagari(s)]
        assert not untranslated, untranslated
        assert "mr-patel" not in payload["patient_line"]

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


def test_sniff_audio_type_recognises_browser_webm():
    from app.backend.cohere_service import CohereService

    assert CohereService._sniff_audio_type(b"\x1a\x45\xdf\xa3" + b"\x00" * 16) == ("audio/webm", "webm")
    assert CohereService._sniff_audio_type(b"RIFF\x00\x00\x00\x00WAVE") == ("audio/wav", "wav")
