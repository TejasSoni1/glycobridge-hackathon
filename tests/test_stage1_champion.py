"""Synthetic end-to-end tests for the Stage 1 CHAMPION v3 pipeline + bundle.

The fixture builds a miniature but schema-faithful HDN workspace::

    <tmp>/outputs/cohort/{train,valid,test}/
    <tmp>/gcs/raw-data/{train,valid,test}/
    <tmp>/gcs/pre-processed/{train,valid,test}/

with ``train = 240 stays (15 positives)``, ``valid = 80 stays (5 positives)``
and ``test = 60 stays`` (no labels — exactly like the Friday challenge set).
The cohort ``baseline.csv`` is ``[0,1]``-scaled while the raw 0-8 h numeric
events are real Canadian SI values, so the quantile/CDF SI recovery is fully
exercised.  Synthetic ``alternate_outcome_timeseries_8hr`` (long format) and
``outcome_timeseries_8hr`` (wide format) provide the training-only sepsis /
outcome auxiliary targets; ``clinical_orders_on_off_timeseries_8hr`` provides
the window-0 order groups.

Test 1 proves the DEFAULT run never touches ``test/`` (every test file is
poisoned with unparseable bytes — any read would crash), verifies all four
champion models + the combined-CV metrics, and loads the exported
``stage1_model.json`` through the REAL ``app.backend.stage1_engine`` on
Mrs. Gupta with zero warnings.

Test 2 runs the single-file ``scripts/hdn_stage1_champion.py`` bundle in
``--score-test`` mode and verifies the exact challenge submission contract.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import warnings
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CHAMPION = ROOT / "scripts" / "stage1_v3" / "champion.py"
BUNDLER = ROOT / "scripts" / "bundle_stage1_champion.py"
BUNDLE = ROOT / "scripts" / "hdn_stage1_champion.py"

pytestmark = pytest.mark.skipif(
    not CHAMPION.exists(),
    reason="scripts/stage1_v3/champion.py is not available yet",
)

EXPECTED_MODELS = {
    "C1_super_hurdle_v3",
    "C2_pruned_boosted_v3",
    "C3_survival_spline_v3",
    "C_champion",
}
EXPECTED_ARTIFACTS = [
    "leaderboard_v3.csv",
    "champion_summary.md",
    "champion_roc_cal.png",
    "conformal_calibration.json",
    "quantile_si_scalers.json",
    "stage1_model.json",
]
ID_PATTERNS = [
    re.compile(p)
    for p in (r"ENCOUNTER_NUM", r"PATIENT_DK", r"\bE\d{4}\b", r"\bP\d{4}\b")
]

# [0,1]-scaled baseline columns with their raw-SI event counterparts.
# (baseline column, raw variable, SI lo, SI hi, noise sigma)
SI_COLUMNS = [
    ("lab_cr", "lab_cr", 40.0, 300.0, 6.0),
    ("lab_urea", "lab_urea", 2.0, 20.0, 0.4),
    ("lab_glur", "lab_glur", 3.0, 18.0, 0.3),
    ("lab_alb", "lab_alb", 20.0, 48.0, 1.5),
    ("lab_k", "lab_k", 3.0, 6.0, 0.15),
    ("lab_ca", "lab_ca", 1.8, 2.6, 0.05),
    ("lab_tbil", "lab_tbil", 3.0, 60.0, 2.0),
    ("lab_rinr", "lab_rinr", 0.8, 2.5, 0.08),
    ("lab_hgb", "lab_hgb", 70.0, 170.0, 4.0),
    ("lab_iwbcr", "lab_iwbcr", 0.2, 4.0, 0.1),
    ("lab_aneut", "lab_neut", 1.0, 15.0, 0.5),
    ("lab_alymp", "lab_lymph", 0.5, 4.0, 0.2),
    ("vital_spulse", "vital_spulse", 55.0, 130.0, 3.0),
    ("vital_sbpsystolic", "vital_sbpsystolic", 95.0, 185.0, 4.0),
    ("vital_stemperature", "vital_stemperature", 35.5, 39.5, 0.2),
    ("vital_srespirations", "vital_srespirations", 12.0, 28.0, 1.0),
    ("lab_na", "lab_na", 130.0, 148.0, 1.5),
    ("lab_glpoc", "lab_glpoc", 3.5, 18.0, 0.4),
    ("lab_wbc", "lab_wbc", 3.0, 25.0, 1.0),
]
KEY_MEDS = ["med_68_20_08", "med_68_20_04", "med_68_20_20", "med_24_24_00", "med_20_12_04"]
FILLER_MEDS = [f"med_x_{i:03d}" for i in range(1, 21)]
EVENT_TIMES = [0.5, 3.5, 6.5]


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _make_split(root: Path, split: str, n: int, n_pos: int, rng: np.random.Generator,
                with_labels: bool = True, id_prefix: str = "E") -> List[str]:
    cohort = root / "outputs" / "cohort" / split
    raw = root / "gcs" / "raw-data" / split
    preproc = root / "gcs" / "pre-processed" / split

    ids = [f"{id_prefix}{i:04d}" for i in range(1, n + 1)]
    n_pat = max(10, n - 10)
    patients = [f"{'T' if id_prefix == 'T' else 'P'}{(i % n_pat) + 1:04d}" for i in range(n)]

    y = np.zeros(n, dtype=int)
    if with_labels and n_pos > 0:
        pos_idx = rng.choice(n, size=n_pos, replace=False)
        y[pos_idx] = 1
    n_adm = 2 if split == "valid" else 4
    adm = np.zeros(n, dtype=int)
    if with_labels and n_pos > 0:
        adm_idx = rng.choice(np.flatnonzero(y == 1), size=min(n_adm, n_pos), replace=False)
        adm[adm_idx] = 1

    if with_labels:
        _write(
            pd.DataFrame(
                {"ENCOUNTER_NUM": ids, "PATIENT_DK": patients,
                 "hypo_72h": y, "hypo_at_admission": adm}
            ),
            cohort / "labels.csv",
        )
    _write(
        pd.DataFrame(
            {
                "ENCOUNTER_NUM": ids,
                "PATIENT_DK": patients,
                "FROM_SERVICE": rng.choice(["GIM", "ICU", "Cardiology", "Nephrology"], size=n),
                "FROM_UNIT": rng.choice(["GIM A", "GIM B", "ICU", "CCU", "EMU"], size=n),
                "FROM_LOCATION_SERVICE": rng.choice(
                    ["ED Major", "ED Minor", "ICU Transfer", "Surgery"], size=n),
                "pre_gim_icu": rng.integers(0, 2, size=n),
                "ICD10": "E11.9",  # poison: forbidden column, must never enter X
            }
        ),
        cohort / "encounters.csv",
    )
    _write(
        pd.DataFrame(
            {
                "ENCOUNTER_NUM": ids,
                "marital": rng.choice(["Single", "Married", "Widowed"], size=n),
                "province": rng.choice(["ON", "BC", "AB", "QC"], size=n),
                "language": rng.choice(["English", "French", "Punjabi", "Unknown"], size=n),
                "religion": rng.choice(["None", "Christian", "Sikh"], size=n),
                "no_housing": rng.integers(0, 2, size=n),
                "age": rng.integers(30, 96, size=n),
                "sex": rng.integers(0, 2, size=n),
            }
        ),
        cohort / "demographics.csv",
    )

    # [0,1]-scaled baseline (HDN-style); positives carry lower baseline glucose.
    u = rng.random((n, len(SI_COLUMNS)))
    base: dict[str, object] = {"ENCOUNTER_NUM": ids}
    for j, (bcol, _, _, _, _) in enumerate(SI_COLUMNS):
        col = u[:, j]
        if bcol == "lab_glur":
            col = np.where(y == 1, col * 0.55, col)
        base[bcol] = np.round(col, 6)
    _write(pd.DataFrame(base), cohort / "baseline.csv")

    meds: dict[str, object] = {"ENCOUNTER_NUM": ids}
    for col in KEY_MEDS + FILLER_MEDS:
        p = 0.55 if col == "med_68_20_08" else (0.3 if col in KEY_MEDS else 0.02)
        meds[col] = rng.binomial(1, p + (0.25 if col == "med_68_20_08" else 0.0), n)
    _write(pd.DataFrame(meds), cohort / "medications_window0.csv")

    # Raw 0-8 h numeric events in REAL SI units (quantile-recoverable).
    rows: list[tuple[str, str, float, float]] = []
    for i, eid in enumerate(ids):
        is_pos = int(y[i]) == 1
        is_adm = int(adm[i]) == 1
        for t in EVENT_TIMES:
            for j, (bcol, rvar, lo, hi, sigma) in enumerate(SI_COLUMNS):
                if rvar in ("lab_glur", "lab_glpoc"):
                    v = lo + u[i, j] * (hi - lo)
                    if is_pos:
                        v -= 2.6
                    if is_adm:
                        v -= 0.4
                    v = float(np.clip(v + rng.normal(0, sigma), 1.8, 40.0))
                else:
                    v = lo + u[i, j] * (hi - lo) + rng.normal(0, sigma)
                rows.append((eid, rvar, t, round(float(v), 3)))
            # HbA1c assay (drift-forced out of features, still in raw events).
            rows.append((eid, "lab_hba1", t, round(float(rng.uniform(0.055, 0.085)), 4)))
            rows.append((eid, "vital_sbpdiastolic", t, round(float(rng.uniform(55, 100)), 1)))
            rows.append((eid, "vital_so2saturation", t, round(float(rng.uniform(88, 100)), 1)))
    _write(
        pd.DataFrame(rows, columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"]),
        raw / f"{split}_numeric_variables.csv",
    )

    admin_rows: list[tuple[str, str, float]] = []
    codes = ["68:20.08", "68:20.04", "68:20.20", "24:24.00", "68:04.00", "40:28.08", "40:12.00"]
    for i, eid in enumerate(ids):
        k = int(rng.integers(0, 4))
        for _ in range(k):
            admin_rows.append(
                (eid, codes[int(rng.integers(0, len(codes)))], round(float(rng.uniform(0, 7.9)), 2))
            )
        if y[i] == 1:
            admin_rows.append((eid, "68:20.08", round(float(rng.uniform(0, 7.9)), 2)))
    _write(
        pd.DataFrame(admin_rows, columns=["ENCOUNTER_NUM", "AHFS_CODE", "admin_time"]),
        raw / f"{split}_medication_admin.csv",
    )

    order_rows: list[tuple[str, str, str, str, float, float]] = []
    names = ["NPO after midnight", "Insulin sliding scale", "Diabetic diet",
             "CBC", "Glucose point of care"]
    for eid in ids:
        if rng.random() < 0.5:
            st = float(rng.uniform(0, 7.9))
            order_rows.append((eid, "NPO after midnight", "", "order", st, st + 1))
        if rng.random() < 0.6:
            st = float(rng.uniform(0, 7.9))
            order_rows.append((eid, "Insulin sliding scale", "", "order", st, st + 1))
        for _ in range(int(rng.integers(0, 3))):
            nm = names[int(rng.integers(0, len(names)))]
            st = float(rng.uniform(0, 7.9))
            order_rows.append((eid, nm, "", "order", st, st + 1))
    _write(
        pd.DataFrame(
            order_rows,
            columns=["ENCOUNTER_NUM", "order_name", "value", "type", "start_time", "end_time"],
        ),
        raw / f"{split}_clinical_orders.csv",
    )

    # --- pre-processed tables -------------------------------------------------
    # Training-only auxiliary sepsis/outcome targets (long + wide formats).
    if with_labels:
        alt_rows: list[tuple[str, int, str, float]] = []
        outc_rows: list[tuple[str, int, int, int]] = []
        for i, eid in enumerate(ids):
            is_pos = int(y[i]) == 1
            sepsis = float(is_pos or rng.random() < 0.08)
            resp = float(rng.random() < 0.05)
            alt_rows.append((eid, 0, "sepsis_72", sepsis))
            alt_rows.append((eid, 0, "resp_72", resp))
            alt_rows.append((eid, 1, "sepsis_72", sepsis))
            outc_rows.append((eid, 0, int(is_pos or rng.random() < 0.10), int(rng.random() < 0.05)))
            outc_rows.append((eid, 1, int(rng.random() < 0.05), int(rng.random() < 0.02)))
        _write(
            pd.DataFrame(alt_rows, columns=["ENCOUNTER_NUM", "time_window", "variable", "value"]),
            preproc / f"{split}_alternate_outcome_timeseries_8hr.csv",
        )
        _write(
            pd.DataFrame(
                outc_rows,
                columns=["ENCOUNTER_NUM", "time_window", "outcome_all_72", "outcome_icu_72"],
            ),
            preproc / f"{split}_outcome_timeseries_8hr.csv",
        )

    # Window-0 clinical orders on/off (feature-only table).
    co_rows: list[tuple[str, int, str, int]] = []
    co_groups = ["Diet diabetic", "Diet clear fluid", "Diet regular", "Consult dietitian"]
    for eid in ids:
        for g in co_groups:
            if rng.random() < 0.4:
                co_rows.append((eid, 0, g, 1))
    _write(
        pd.DataFrame(co_rows, columns=["ENCOUNTER_NUM", "time_window", "order_name", "on_flag"]),
        preproc / f"{split}_clinical_orders_on_off_timeseries_8hr.csv",
    )
    return ids


def _build_workspace(root: Path) -> None:
    rng = np.random.default_rng(11)
    _make_split(root, "train", n=240, n_pos=15, rng=rng)
    _make_split(root, "valid", n=80, n_pos=5, rng=rng)
    _make_split(root, "test", n=60, n_pos=0, rng=rng, with_labels=False, id_prefix="T")


def _poison_test(root: Path) -> bytes:
    """Overwrite every file under the test/ trees with unparseable bytes.

    Any read attempt would raise inside pandas and crash the run, so a clean
    exit proves the default pipeline never touched ``test/``.  Returns the
    poison bytes for an unchanged-content assertion afterwards.
    """
    poison = b"\x00\x01GARBAGE-NOT-CSV\xff\xfe"
    for sub in ("outputs/cohort/test", "gcs/raw-data/test", "gcs/pre-processed/test"):
        d = root / sub
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*")):
            if f.is_file():
                f.write_bytes(poison)
    return poison


def _run(cmd_args: list, timeout: int = 3600) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *[str(a) for a in cmd_args]],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _champion_args(runner: Path, root: Path, out_dir: Path, splits: int = 3,
                   score_test: bool = False) -> list:
    args = [
        runner,
        "--cohort-dir", root / "outputs" / "cohort",
        "--raw-data-dir", root / "gcs" / "raw-data",
        "--preproc-dir", root / "gcs" / "pre-processed",
        "--output-dir", out_dir,
        "--splits", splits,
        "--seed", 42,
    ]
    if score_test:
        args.append("--score-test")
    return args


# ---------------------------------------------------------------------------
# Test 1: default mode never touches test/ + native GlycoBridge export
# ---------------------------------------------------------------------------


def test_champion_default_never_touches_test_and_exports_glycobridge_json(
    tmp_path: Path,
) -> None:
    _build_workspace(tmp_path)
    poison = _poison_test(tmp_path)
    out_dir = tmp_path / "outputs" / "stage1_champion"

    proc = _run(_champion_args(CHAMPION, tmp_path, out_dir))
    assert proc.returncode == 0, (
        f"champion default run failed ({proc.returncode})\n--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}"
    )

    # --- proof that test/ was never touched: poison bytes still in place ---
    for sub in ("outputs/cohort/test", "gcs/raw-data/test", "gcs/pre-processed/test"):
        for f in sorted((tmp_path / sub).rglob("*")):
            if f.is_file():
                assert f.read_bytes() == poison, f"test/ file was read/modified: {f.name}"

    # --- artifacts ------------------------------------------------------------
    missing = [n for n in EXPECTED_ARTIFACTS if not (out_dir / n).exists()]
    assert not missing, f"missing artifacts {missing}\n{proc.stdout}"

    lb = pd.read_csv(out_dir / "leaderboard_v3.csv")
    got = set(lb["model"].astype(str))
    assert got == EXPECTED_MODELS, f"leaderboard models {sorted(got)} != {sorted(EXPECTED_MODELS)}"
    for col in ("cv_auroc", "cv_auprc", "cv_brier", "cv_ece",
                "valid_auroc", "valid_brier"):
        assert col in lb.columns
    vals = lb[["cv_auroc", "valid_auroc"]].to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    assert finite.size > 0 and np.isfinite(finite).all()
    assert np.nanmin(vals) >= 0.0 and np.nanmax(vals) <= 1.0

    conformal = json.loads((out_dir / "conformal_calibration.json").read_text())
    assert 0.0 <= float(conformal["alpha"]) <= 1.0
    assert conformal.get("calibration_method") == "platt"
    assert "qhat" in conformal and "conformal_halfwidth_logit" in conformal
    mode2 = conformal["mode2_metrics"]
    for k in ("auroc", "auprc", "brier", "ece"):
        assert np.isfinite(float(mode2[k])), f"combined CV metric {k} not finite"

    scalers = json.loads((out_dir / "quantile_si_scalers.json").read_text())
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from stage1_v3.champion import SI_TARGET_BASELINE_COLS, build_champion_bundle
    mapped_targets = [c for c in SI_TARGET_BASELINE_COLS if c in scalers]
    assert len(mapped_targets) >= 12, (
        f"only {len(mapped_targets)} target SI mappers recovered: {sorted(scalers)}"
    )
    for col in mapped_targets:
        assert scalers[col]["spearman"] > 0.5, (
            f"quantile SI recovery for {col} is weak (spearman={scalers[col]['spearman']})"
        )

    md = (out_dir / "champion_summary.md").read_text()
    for m in EXPECTED_MODELS:
        assert m in md, f"{m} missing from champion_summary.md"

    # Zero identifier leaks in stdout/stderr.
    for pat in ID_PATTERNS[2:]:
        assert not pat.search(proc.stdout), f"identifier leak in stdout: {pat.pattern}"
        assert not pat.search(proc.stderr), f"identifier leak in stderr: {pat.pattern}"

    # --- in-process: 100% SI coverage of the quantile-recovered features -----
    bundle = build_champion_bundle(
        tmp_path / "outputs" / "cohort",
        tmp_path / "gcs" / "raw-data",
        preproc_data_dir=tmp_path / "gcs" / "pre-processed",
        verbose=False,
    )
    for col in ("si_base_lab_cr", "si_base_lab_urea", "si_base_lab_glur", "si_base_lab_alb"):
        assert col in bundle.X_train.columns, f"{col} missing from the feature pool"
        coverage = float(bundle.X_train[col].notna().mean())
        assert coverage >= 0.95, f"{col} coverage {coverage:.2%} < 95%"
    assert "si_base_lab_cr" in bundle.X_valid.columns
    # Deduplicated pool: no near-identical drug duplicates.
    pharm_cols = [c for c in bundle.X_train.columns if c.startswith("ahfs_")]
    assert "ahfs_anticoag_admin_8h" not in bundle.X_train.columns
    assert not any(c.startswith("med_") for c in bundle.X_train.columns)
    assert 60 <= bundle.X_train.shape[1] <= 300, (
        f"feature pool size {bundle.X_train.shape[1]} outside the dedup target"
    )
    assert len(pharm_cols) >= 20

    # --- native GlycoBridge live compatibility (real engine, Mrs. Gupta) ------
    from app.backend import stage1_engine
    from app.backend.synthetic_cases import get_case

    model_path = out_dir / "stage1_model.json"
    doc = json.loads(model_path.read_text())
    assert doc["model_type"] == "linear"
    assert set(doc["coefficients"].keys()) == set(stage1_engine._TERM_SPEC.keys()), (
        "exported coefficient keys do not match _TERM_SPEC exactly"
    )
    assert isinstance(doc["intercept"], (int, float))
    assert isinstance(doc["conformal_halfwidth_logit"], (int, float))
    for k in ("auroc", "auprc", "brier", "ece", "source"):
        assert k in doc["metadata"]
    assert doc["metadata"]["source"].startswith("HDN GIM Stage 1 Champion v3")

    old_path = os.environ.get("EXPORTED_MODEL_PATH")
    os.environ["EXPORTED_MODEL_PATH"] = str(model_path)
    stage1_engine._EXPORTED_MODEL_CACHE = None
    stage1_engine._EXPORTED_MODEL_CHECKED = False
    try:
        stderr_buf = io.StringIO()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with redirect_stderr(stderr_buf):
                loaded = stage1_engine.load_exported_model()
                assert loaded is not None, "load_exported_model() rejected the artifact"
                mrs_gupta = get_case("mrs-gupta")
                pred = stage1_engine.predict_hypoglycemia(mrs_gupta.features, case_id="mrs-gupta")
        engine_warnings = [str(w.message) for w in caught]
        assert not engine_warnings, f"warnings during engine load/predict: {engine_warnings}"
        assert "WARNING" not in stderr_buf.getvalue(), (
            f"engine stderr not clean: {stderr_buf.getvalue()}"
        )
        assert 0.0 <= pred.probability_72h <= 1.0
        assert pred.model_metadata.source.startswith("HDN GIM Stage 1 Champion v3")
        assert len(pred.hazard_trajectory) == 3
    finally:
        stage1_engine._EXPORTED_MODEL_CACHE = None
        stage1_engine._EXPORTED_MODEL_CHECKED = False
        if old_path is None:
            os.environ.pop("EXPORTED_MODEL_PATH", None)
        else:
            os.environ["EXPORTED_MODEL_PATH"] = old_path


# ---------------------------------------------------------------------------
# Test 2: single-file bundle --score-test submission mode
# ---------------------------------------------------------------------------


def test_champion_score_test_mode_and_single_file_bundle(tmp_path: Path) -> None:
    _build_workspace(tmp_path)

    # Build the self-extracting bundle (hermetic: fresh copy in the tmp dir).
    bundle_path = tmp_path / "hdn_stage1_champion.py"
    proc = _run([BUNDLER, "--output", bundle_path])
    assert proc.returncode == 0, f"bundler failed\n{proc.stdout}\n{proc.stderr}"
    assert bundle_path.exists()

    test_ids = pd.read_csv(
        tmp_path / "outputs" / "cohort" / "test" / "encounters.csv", dtype=str
    )["ENCOUNTER_NUM"].tolist()

    out_dir = tmp_path / "outputs" / "stage1_champion_score"
    proc2 = _run(_champion_args(bundle_path, tmp_path, out_dir, score_test=True))
    assert proc2.returncode == 0, (
        f"bundled --score-test run failed ({proc2.returncode})\n--- STDOUT ---\n{proc2.stdout}\n"
        f"--- STDERR ---\n{proc2.stderr}"
    )

    pred_path = out_dir / "test_predictions.csv"
    assert pred_path.exists(), f"test_predictions.csv missing\n{proc2.stdout}"

    # Exact 2-column challenge header.
    header = pred_path.read_text().splitlines()[0]
    assert header == "encounter_num,predicted_probability", f"bad header: {header!r}"

    sub = pd.read_csv(pred_path, dtype={"encounter_num": str})
    assert list(sub.columns) == ["encounter_num", "predicted_probability"]
    assert len(sub) == len(test_ids), (
        f"row count {len(sub)} != test encounters {len(test_ids)}"
    )
    assert sub["encounter_num"].tolist() == test_ids, "encounter ids/order mismatch"
    probs = sub["predicted_probability"].to_numpy(dtype=float)
    assert np.isfinite(probs).all(), "non-finite probabilities"
    assert (probs >= 0.0).all() and (probs <= 1.0).all(), "probabilities outside [0, 1]"

    # Zero PHI in stdout: no identifiers, aggregate distribution stats only.
    test_id_patterns = ID_PATTERNS[2:] + [re.compile(r"\bT\d{4}\b")]
    for pat in test_id_patterns:
        assert not pat.search(proc2.stdout), f"identifier leak in stdout: {pat.pattern}"
    assert "distribution" in proc2.stdout, "aggregate distribution stats not printed"

    # The bundle also produced the full default artifact set.
    for name in EXPECTED_ARTIFACTS:
        assert (out_dir / name).exists(), f"{name} missing from --score-test run"

    # The single file itself must be PHI-free (it embeds code only).
    blob = bundle_path.read_text()
    for pat in ID_PATTERNS[2:]:
        assert not pat.search(blob), f"identifier leak in bundle: {pat.pattern}"
