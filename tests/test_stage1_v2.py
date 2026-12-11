"""Synthetic end-to-end test for the Stage 1 Arena v2 runner and HDN bundle.

The fixture builds a miniature but schema-faithful HDN workspace::

    <tmp>/outputs/cohort/{train,valid}/
    <tmp>/gcs/raw-data/{train,valid}/
    <tmp>/gcs/pre-processed/{train,valid}/

with ``train = 240 stays (15 positives)`` and ``valid = 80 stays (5
positives)``, then runs ``scripts/run_stage1_v2.py`` as a subprocess and the
single-file ``hdn_stage1_arena_v2.py`` self-extracting bundle produced by
``scripts/bundle_stage1_v2.py``.

Assertions: exit code 0, all five v2 models on ``leaderboard_v2.csv``, finite
probabilities inside ``[0, 1]``, the portable Stage 2 hand-off, the conformal
document, and zero encounter / patient identifier leaks in stdout, stderr or
the bundled single file.

The v2 feature builder (``scripts/stage1_v2/features_v2.py``) is built by a
sibling worker; when it is absent this module skips instead of failing.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_stage1_v2.py"
BUNDLER = ROOT / "scripts" / "bundle_stage1_v2.py"
FEATURES_V2 = ROOT / "scripts" / "stage1_v2" / "features_v2.py"

pytestmark = pytest.mark.skipif(
    not FEATURES_V2.exists(),
    reason="scripts/stage1_v2/features_v2.py (sibling worker) is not available yet",
)

EXPECTED_MODELS = {
    "V1_super_hurdle_multitask",
    "V2_boosted_syndrome_ensemble",
    "V3_soft_label_distilled_gbdt",
    "V4_survival_and_syndrome_spline",
    "V5_fixed_platt_super_ensemble",
}
EXPECTED_ARTIFACTS = [
    "leaderboard_v2.csv",
    "oof_summary_v2.json",
    "syndrome_feature_audit.csv",
    "arena_v2_summary.md",
    "arena_v2_roc_cal.png",
    "si_scalers.json",
    "conformal_calibration.json",
    "stage2_portable_model.json",
]
ID_PATTERNS = [
    re.compile(p)
    for p in (r"ENCOUNTER_NUM", r"PATIENT_DK", r"\bE0\d{3}\b", r"\bP0\d{3}\b")
]

# Schema-faithful synthetic column sets (mirrors tests/test_stage1_benchmark.py).
LAB_BASE = [f"lab_bl_{i:02d}" for i in range(1, 44)] + [
    "lab_cr",
    "lab_hba1",
    "lab_igab",
    "lab_glpoc",
    "lab_k",
    "lab_na",
]
VITAL_BASE = [
    "vital_spulse",
    "vital_sbpsystolic",
    "vital_sbpdiastolic",
    "vital_srespirations",
    "vital_so2saturation",
    "vital_stemperature",
]
BASELINE_COLS = LAB_BASE + VITAL_BASE
CORE_LABS = [
    "lab_cr", "lab_k", "lab_na", "lab_cl", "lab_co2", "lab_agap", "lab_alb",
    "lab_hgb", "lab_iwbcr", "lab_plt", "lab_rdw", "lab_urea", "lab_tni",
    "lab_vlact", "lab_mg", "lab_ca", "lab_po4",
]
KEY_MEDS = ["med_68_20_08", "med_68_20_04", "med_68_20_05", "med_68_20_20", "med_24_24_00"]
FILLER_MEDS = [f"med_x_{i:03d}" for i in range(1, 41)]


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _make_split(root: Path, split: str, n: int, n_pos: int, rng: np.random.Generator) -> None:
    cohort = root / "outputs" / "cohort" / split
    raw = root / "gcs" / "raw-data" / split

    ids = [f"E{i:04d}" for i in range(1, n + 1)]
    n_pat = max(10, n - 10)
    patients = [f"P{(i % n_pat) + 1:04d}" for i in range(n)]

    y = np.zeros(n, dtype=int)
    pos_idx = rng.choice(n, size=n_pos, replace=False)
    y[pos_idx] = 1
    n_adm = 2 if split == "valid" else 4
    adm_idx = rng.choice(pos_idx, size=min(n_adm, len(pos_idx)), replace=False)
    adm = np.zeros(n, dtype=int)
    adm[adm_idx] = 1

    _write(
        pd.DataFrame(
            {"ENCOUNTER_NUM": ids, "PATIENT_DK": patients, "hypo_72h": y, "hypo_at_admission": adm}
        ),
        cohort / "labels.csv",
    )
    _write(
        pd.DataFrame(
            {
                "ENCOUNTER_NUM": ids,
                "PATIENT_DK": patients,
                "FROM_SERVICE": rng.choice(["GIM", "ICU", "Cardiology", "Nephrology"], size=n),
                "pre_gim_icu": rng.integers(0, 2, size=n),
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
                "language": rng.choice(["English", "French", "Punjabi"], size=n),
                "religion": rng.choice(["None", "Christian", "Sikh"], size=n),
                "no_housing": rng.integers(0, 2, size=n),
                "age": rng.integers(30, 96, size=n),
                "sex": rng.integers(0, 2, size=n),
            }
        ),
        cohort / "demographics.csv",
    )

    base = pd.DataFrame(rng.random((n, len(BASELINE_COLS))), columns=BASELINE_COLS)
    base.insert(0, "ENCOUNTER_NUM", ids)
    _write(base, cohort / "baseline.csv")

    raw_base: dict[str, object] = {"ENCOUNTER_NUM": ids}
    for col in LAB_BASE:
        if col == "lab_cr":
            vals = rng.uniform(50, 250, n)
        elif col == "lab_hba1":
            vals = rng.uniform(5.5, 8.5, n)
        elif col == "lab_glpoc":
            vals = rng.uniform(5.0, 15.0, n)
        elif col == "lab_k":
            vals = rng.uniform(3.0, 6.0, n)
        elif col == "lab_na":
            vals = rng.uniform(130.0, 145.0, n)
        else:
            vals = rng.uniform(5.0, 150.0, n)
        raw_base[col] = vals
    for col in VITAL_BASE:
        if col == "vital_spulse":
            vals = rng.uniform(55, 120, n)
        elif col == "vital_sbpsystolic":
            vals = rng.uniform(95, 170, n)
        elif col == "vital_sbpdiastolic":
            vals = rng.uniform(55, 95, n)
        elif col == "vital_stemperature":
            vals = rng.uniform(35.0, 39.0, n)
        else:
            vals = rng.uniform(88, 100, n)
        raw_base[col] = vals
    raw_base_df = pd.DataFrame(raw_base)
    for col in LAB_BASE[:20]:
        raw_base_df.loc[rng.random(n) < 0.05, col] = np.nan
    _write(raw_base_df, raw / f"{split}_baseline_values.csv")

    meds: dict[str, object] = {"ENCOUNTER_NUM": ids}
    for i, col in enumerate(KEY_MEDS + FILLER_MEDS):
        p = 0.55 if col == "med_68_20_08" else (0.3 if col in KEY_MEDS else 0.02)
        meds[col] = rng.binomial(1, p + (0.25 if col == "med_68_20_08" else 0.0), n)
    _write(pd.DataFrame(meds), cohort / "medications_window0.csv")

    # Long 0-8 h numeric variables with a learnable hypoglycaemia signal.
    rows: list[tuple[str, str, float, float]] = []
    times = [0.5, 1.5, 3.5, 6.5]
    glur_lt4 = set(rng.choice(ids, size=3, replace=False).tolist())
    for i, eid in enumerate(ids):
        is_pos = int(y[i]) == 1
        is_adm = int(adm[i]) == 1
        for t in times:
            glucose = 6.8 + 1.0 * rng.normal()
            if is_pos:
                glucose -= 2.6
            if is_adm:
                glucose -= 0.4
            if eid in glur_lt4:
                glucose = 3.4
            glucose = float(max(1.8, glucose))
            rows.append((eid, "lab_glpoc", t, round(glucose, 2)))
            rows.append((eid, "lab_glur", t, round(max(1.8, glucose + 0.2), 2)))
            lab_values = {var: rng.uniform(0.5, 1.5) * 100 for var in CORE_LABS}
            for var, val in lab_values.items():
                rows.append((eid, var, t, round(float(val), 3)))
            pulse = rng.uniform(60, 110) + (18 if is_pos else 0)
            rows.extend(
                [
                    (eid, "vital_spulse", t, round(float(pulse), 1)),
                    (eid, "vital_sbpsystolic", t, round(float(rng.uniform(100, 160)), 1)),
                    (eid, "vital_sbpdiastolic", t, round(float(rng.uniform(60, 95)), 1)),
                    (eid, "vital_srespirations", t, round(float(rng.uniform(12, 26)), 1)),
                    (eid, "vital_so2saturation", t, round(float(rng.uniform(88, 100)), 1)),
                    (eid, "vital_stemperature", t, round(float(rng.uniform(35.0, 39.0)), 1)),
                ]
            )
    _write(
        pd.DataFrame(rows, columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"]),
        raw / f"{split}_numeric_variables.csv",
    )

    admin_rows: list[tuple[str, str, float]] = []
    codes = ["68:20.08", "68:20.04", "68:20.20", "24:24.00", "68:04.00", "40:28.08"]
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
    names = ["NPO after midnight", "Insulin sliding scale", "Diabetic diet", "CBC", "Glucose point of care"]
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


def _build_workspace(root: Path) -> None:
    rng = np.random.default_rng(11)
    _make_split(root, "train", n=240, n_pos=15, rng=rng)
    _make_split(root, "valid", n=80, n_pos=5, rng=rng)
    for split in ("train", "valid"):
        (root / "gcs" / "pre-processed" / split).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _run(cmd_args: list, timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *[str(a) for a in cmd_args]],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _arena_args(runner: Path, root: Path, out_dir: Path, splits: int = 5) -> list:
    return [
        runner,
        "--cohort-dir", root / "outputs" / "cohort",
        "--raw-data-dir", root / "gcs" / "raw-data",
        "--preproc-data-dir", root / "gcs" / "pre-processed",
        "--output-dir", out_dir,
        "--splits", splits,
        "--seed", 42,
    ]


def _assert_artifacts(out_dir: Path, proc: subprocess.CompletedProcess) -> None:
    missing = [n for n in EXPECTED_ARTIFACTS if not (out_dir / n).exists()]
    assert not missing, (
        f"missing artifacts {missing}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
    )

    lb = pd.read_csv(out_dir / "leaderboard_v2.csv")
    got = set(lb["model"].astype(str))
    assert got == EXPECTED_MODELS, (
        f"leaderboard models {sorted(got)} != {sorted(EXPECTED_MODELS)}\n"
        f"--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}"
    )
    for col in ("cv_auroc", "val_auroc", "cv_brier", "cv_ece"):
        assert col in lb.columns
    vals = lb[["cv_auroc", "val_auroc"]].to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]
    assert finite.size > 0 and np.isfinite(finite).all()
    assert np.nanmin(vals) >= 0.0 and np.nanmax(vals) <= 1.0

    summary = json.loads((out_dir / "oof_summary_v2.json").read_text())
    assert set(summary["models"]) == EXPECTED_MODELS
    for model, doc in summary["models"].items():
        for key in ("oof_prob_stats", "valid_prob_stats"):
            st = doc[key]
            assert st["n"] > 0, f"{model}.{key}: no rows"
            assert st["min"] >= 0.0 and st["max"] <= 1.0, f"{model}.{key} outside [0,1]: {st}"
            assert np.isfinite(st["min"]) and np.isfinite(st["max"]), f"{model}.{key} not finite"

    conformal = json.loads((out_dir / "conformal_calibration.json").read_text())
    assert 0.0 <= float(conformal["alpha"]) <= 1.0
    assert conformal.get("calibration_method") == "platt"
    assert "per_model_calibration" in conformal
    assert "qhat" in conformal

    portable = json.loads((out_dir / "stage2_portable_model.json").read_text())
    assert portable["model_name"] == "portable_logreg_v2"
    assert portable["n_features"] == len(portable["features"]) > 0
    assert len(portable["coefficients"]) == portable["n_features"]
    assert portable["calibration"]["method"] == "platt"
    assert portable["floor_rule"]["min_prob"] >= 0.99

    md = (out_dir / "arena_v2_summary.md").read_text()
    assert "Stage 1 Arena v2 Summary" in md
    for r in EXPECTED_MODELS:
        assert r in md

    audit = pd.read_csv(out_dir / "syndrome_feature_audit.csv")
    assert "feature" in audit.columns and "auc" in audit.columns

    for pat in ID_PATTERNS:
        assert not pat.search(proc.stdout), f"identifier leak in stdout: {pat.pattern}"
    for pat in ID_PATTERNS[2:]:  # value-level ids must never appear anywhere
        assert not pat.search(proc.stderr), f"identifier value leak in stderr: {pat.pattern}"


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_stage1_v2_end_to_end(tmp_path: Path) -> None:
    _build_workspace(tmp_path)
    out_dir = tmp_path / "outputs" / "stage1_arena_v2"
    proc = _run(_arena_args(RUNNER, tmp_path, out_dir))
    assert proc.returncode == 0, (
        f"arena v2 failed ({proc.returncode})\n--- STDOUT ---\n{proc.stdout}\n"
        f"--- STDERR ---\n{proc.stderr}"
    )
    _assert_artifacts(out_dir, proc)

    # The workspace must be untouched by the run (no test/ reads, no row dumps).
    assert not (tmp_path / "test").exists()


def test_hdn_stage1_v2_single_file_bundle(tmp_path: Path) -> None:
    _build_workspace(tmp_path)
    bundle_path = tmp_path / "hdn_stage1_arena_v2.py"
    proc = _run([BUNDLER, "--output", bundle_path])
    assert proc.returncode == 0, f"bundler failed\n{proc.stdout}\n{proc.stderr}"
    assert bundle_path.exists()

    out_dir = tmp_path / "outputs" / "stage1_arena_v2_bundle"
    proc2 = _run(_arena_args(bundle_path, tmp_path, out_dir))
    assert proc2.returncode == 0, (
        f"bundled arena v2 failed ({proc2.returncode})\n--- STDOUT ---\n{proc2.stdout}\n"
        f"--- STDERR ---\n{proc2.stderr}"
    )
    _assert_artifacts(out_dir, proc2)

    # The launcher extracted the full arena next to itself.
    assert (tmp_path / "run_stage1_v2.py").exists()
    for mod in ("features_v2.py", "models_v2.py", "__init__.py"):
        assert (tmp_path / "stage1_v2" / mod).exists(), f"stage1_v2/{mod} not extracted"

    # The single file itself must be PHI-free (it embeds code only).
    blob = bundle_path.read_text()
    for pat in ID_PATTERNS:
        assert not pat.search(blob), f"identifier leak in bundle: {pat.pattern}"
