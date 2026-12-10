"""Synthetic end-to-end test for ``scripts/hdn_diabetes_analysis.py``.

The fixture builds a miniature but schema-faithful HDN workspace:

    <tmp>/outputs/cohort/{train,valid}/
    <tmp>/gcs/raw-data/{train,valid}/

and then runs the entire script as a subprocess.  The test asserts exit code 0,
that every promised artifact exists, that drift/outlier logic fires on known
synthetic sentinels, and that no encounter/patient identifiers leak to stdout.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "hdn_diabetes_analysis.py"

# 49 lab + 6 vital baseline columns = the HDN 56-column baseline schema.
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
assert len(LAB_BASE) == 49 and len(BASELINE_COLS) == 55

KEY_MEDS = [
    "med_68_20_08",
    "med_68_20_04",
    "med_68_20_05",
    "med_68_20_",
    "med_68_20_20",
    "med_68_20_18",
    "med_68_20_06",
    "med_68_04_00",
    "med_24_24_00",
    "med_40_28_08",
]
FILLER_MEDS = [f"med_x_{i:03d}" for i in range(1, 223)]
assert len(KEY_MEDS) + len(FILLER_MEDS) == 232

CORE_LABS = [
    "lab_cr",
    "lab_k",
    "lab_na",
    "lab_cl",
    "lab_co2",
    "lab_agap",
    "lab_alb",
    "lab_hgb",
    "lab_iwbcr",
    "lab_plt",
    "lab_rdw",
    "lab_urea",
    "lab_tni",
    "lab_vlact",
    "lab_mg",
    "lab_ca",
    "lab_po4",
]


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _make_split(
    root: Path, split: str, n: int, n_pos: int, rng: np.random.Generator
) -> None:
    cohort = root / "outputs" / "cohort" / split
    raw = root / "gcs" / "raw-data" / split

    ids = [f"E{i:04d}" for i in range(1, n + 1)]
    n_pat = max(10, n - 10)
    patients = [f"P{(i % n_pat) + 1:04d}" for i in range(n)]

    # Labels: positives are randomly placed; a subset is already hypoglycaemic
    # at admission, leaving a smaller incident-only cohort.
    y = np.zeros(n, dtype=int)
    pos_idx = rng.choice(n, size=n_pos, replace=False)
    y[pos_idx] = 1
    n_adm = 2 if split == "valid" else 4
    adm_idx = rng.choice(pos_idx, size=min(n_adm, len(pos_idx)), replace=False)
    adm = np.zeros(n, dtype=int)
    adm[adm_idx] = 1

    labels = pd.DataFrame(
        {
            "ENCOUNTER_NUM": ids,
            "PATIENT_DK": patients,
            "hypo_72h": y,
            "hypo_at_admission": adm,
        }
    )
    _write(labels, cohort / "labels.csv")

    _write(
        pd.DataFrame(
            {
                "ENCOUNTER_NUM": ids,
                "PATIENT_DK": patients,
                "FROM_SERVICE": rng.choice(
                    ["GIM", "ICU", "Cardiology", "Nephrology"], size=n
                ),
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

    # Pre-processed baseline: all [0,1], zero missingness.
    base = pd.DataFrame(rng.random((n, len(BASELINE_COLS))), columns=BASELINE_COLS)
    base.insert(0, "ENCOUNTER_NUM", ids)
    _write(base, cohort / "baseline.csv")

    # Raw baseline values in Canadian SI units, with realistic missingness.
    raw_base: dict[str, object] = {"ENCOUNTER_NUM": ids}
    for col in LAB_BASE:
        if col == "lab_cr":
            vals = rng.uniform(50, 250, n)
        elif col == "lab_hba1":
            vals = rng.uniform(5.5, 8.5, n)
        elif col == "lab_igab":
            vals = rng.uniform(0.5, 2.0, n)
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
        elif col == "vital_srespirations":
            vals = rng.uniform(12, 26, n)
        elif col == "vital_so2saturation":
            vals = rng.uniform(88, 100, n)
        else:
            vals = rng.uniform(35.0, 39.0, n)
        raw_base[col] = vals
    raw_base_df = pd.DataFrame(raw_base)
    for col in LAB_BASE[:20]:
        raw_base_df.loc[rng.random(n) < 0.05, col] = np.nan
    # One impossible SBP<=DBP pair for the wide-baseline audit.
    raw_base_df.loc[0, "vital_sbpsystolic"] = 70.0
    raw_base_df.loc[0, "vital_sbpdiastolic"] = 80.0
    _write(raw_base_df, raw / f"{split}_baseline_values.csv")

    # 232 medication columns; key drugs are common, filler drugs are rare.
    meds: dict[str, object] = {"ENCOUNTER_NUM": ids}
    for col in KEY_MEDS:
        p = 0.50 if col == "med_68_20_08" else 0.35
        meds[col] = rng.binomial(1, p, n)
    for col in FILLER_MEDS:
        meds[col] = rng.binomial(1, 0.02, n)
    _write(pd.DataFrame(meds), cohort / "medications_window0.csv")

    # Long 0-8 h numeric variables.
    rows: list[tuple[str, str, float, float]] = []
    times = [0.5, 1.5, 3.5, 6.5]
    hba_stays = set(
        rng.choice(ids, size=12 if split == "train" else 1, replace=False).tolist()
    )
    igab_stays = set(
        rng.choice(ids, size=6 if split == "train" else 15, replace=False).tolist()
    )
    spoc_stays = set(
        rng.choice(ids, size=15 if split == "train" else 0, replace=False).tolist()
    )

    for i, eid in enumerate(ids):
        is_pos = int(y[i]) == 1
        is_adm = int(adm[i]) == 1
        for t in times:
            glucose = 6.5 + 1.2 * rng.normal()
            if is_pos:
                glucose -= 2.0
            if is_adm:
                glucose -= 0.5
            glucose = float(max(2.0, glucose))
            rows.append((eid, "lab_glpoc", t, round(glucose, 2)))
            rows.append((eid, "lab_glur", t, round(max(2.0, glucose + 0.3), 2)))

            lab_values = {
                "lab_cr": rng.uniform(60, 180),
                "lab_k": rng.uniform(3.5, 5.5),
                "lab_na": rng.uniform(135, 145),
                "lab_cl": rng.uniform(100, 110),
                "lab_co2": rng.uniform(20, 30),
                "lab_agap": rng.uniform(8, 18),
                "lab_alb": rng.uniform(30, 45),
                "lab_hgb": rng.uniform(90, 160),
                "lab_iwbcr": rng.uniform(0.8, 1.5),
                "lab_plt": rng.uniform(150, 400),
                "lab_rdw": rng.uniform(12, 18),
                "lab_urea": rng.uniform(4, 12),
                "lab_tni": rng.uniform(0.01, 0.10),
                "lab_vlact": rng.uniform(0.8, 2.5),
                "lab_mg": rng.uniform(0.7, 1.1),
                "lab_ca": rng.uniform(2.1, 2.6),
                "lab_po4": rng.uniform(0.8, 1.5),
            }
            for var, val in lab_values.items():
                rows.append((eid, var, t, round(float(val), 3)))

            pulse = rng.uniform(60, 110) + (20 if is_pos else 0)
            sbp = rng.uniform(100, 160)
            dbp = rng.uniform(60, 95)
            if eid == ids[2] and t == 3.5:
                sbp, dbp = 70.0, 80.0  # impossible pair sentinel
            rows.extend(
                [
                    (eid, "vital_spulse", t, round(float(pulse), 1)),
                    (eid, "vital_sbpsystolic", t, round(float(sbp), 1)),
                    (eid, "vital_sbpdiastolic", t, round(float(dbp), 1)),
                    (eid, "vital_srespirations", t, round(float(rng.uniform(12, 26)), 1)),
                    (eid, "vital_so2saturation", t, round(float(rng.uniform(88, 100)), 1)),
                    (eid, "vital_stemperature", t, round(float(rng.uniform(35.0, 39.0)), 1)),
                ]
            )

            if eid in hba_stays and t == 0.5:
                # Percentage form sentinel; script must divide by 100.
                rows.append((eid, "lab_hba1", t, 7.2 if split == "train" else 6.8))
            if eid in igab_stays and t == 0.5:
                rows.append((eid, "lab_igab", t, round(float(rng.uniform(0.8, 1.8)), 2)))
            if eid in spoc_stays and t == 0.5:
                rows.append(
                    (eid, "diabetic_spocglucresult", t, round(float(rng.uniform(5, 12)), 2))
                )

    # Impossible glucose sentinels for the outlier audit.
    rows.append((ids[0], "lab_glpoc", 2.0, 999.0))
    rows.append((ids[1], "lab_glpoc", 2.0, -5.0))

    numeric = pd.DataFrame(
        rows, columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"]
    )
    _write(numeric, raw / f"{split}_numeric_variables.csv")

    # Medication administration in 0-8 h; late rows must be filtered out.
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
    admin_rows.append((ids[0], "68:20.08", 8.5))
    admin_rows.append((ids[1], "68:20.08", 9.0))
    _write(
        pd.DataFrame(
            admin_rows, columns=["ENCOUNTER_NUM", "AHFS_CODE", "admin_time"]
        ),
        raw / f"{split}_medication_admin.csv",
    )

    # Clinical orders; NPO and insulin orders are common enough to print.
    order_rows: list[tuple[str, str, str, str, float, float]] = []
    names = [
        "NPO after midnight",
        "Insulin sliding scale",
        "Diabetic diet",
        "CBC",
        "Basic metabolic panel",
        "Glucose point of care",
    ]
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
    order_rows.append((ids[0], "NPO after midnight", "", "order", 9.0, 10.0))
    _write(
        pd.DataFrame(
            order_rows,
            columns=[
                "ENCOUNTER_NUM",
                "order_name",
                "value",
                "type",
                "start_time",
                "end_time",
            ],
        ),
        raw / f"{split}_clinical_orders.csv",
    )


def _build_workspace(root: Path) -> None:
    rng = np.random.default_rng(7)
    _make_split(root, "train", n=60, n_pos=12, rng=rng)
    _make_split(root, "valid", n=24, n_pos=4, rng=rng)


def _run_script(root: Path) -> subprocess.CompletedProcess[str]:
    out_dir = root / "outputs" / "eda"
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--cohort-dir",
            str(root / "outputs" / "cohort"),
            "--raw-data-dir",
            str(root / "gcs" / "raw-data"),
            "--output-dir",
            str(out_dir),
            "--seed",
            "11",
        ],
        capture_output=True,
        text=True,
        timeout=900,
    )


def test_hdn_diabetes_analysis_end_to_end(tmp_path: Path) -> None:
    _build_workspace(tmp_path)
    result = _run_script(tmp_path)

    # Always show diagnostics if the subprocess failed.
    assert result.returncode == 0, (
        f"script failed with exit code {result.returncode}\n"
        f"--- STDOUT ---\n{result.stdout}\n--- STDERR ---\n{result.stderr}"
    )

    out = tmp_path / "outputs" / "eda"
    expected = [
        "cohort_audit.csv",
        "baseline_missingness.csv",
        "drift_audit.csv",
        "medication_sparsity.csv",
        "outlier_audit.csv",
        "order_name_counts.csv",
        "train_features_clean.csv",
        "valid_features_clean.csv",
        "train_labels_clean.csv",
        "valid_labels_clean.csv",
        "feature_blocks.csv",
        "pca_scree.png",
        "pca_loadings.csv",
        "pca_pc_auroc.csv",
        "feature_power_ranking.csv",
        "top25_features.png",
        "ablation_results.csv",
        "ablation_roc_cal.png",
        "eda_summary.md",
        "run_manifest.json",
    ]
    for name in expected:
        assert (out / name).exists(), f"missing artifact: {name}"

    # Drift sentinels: these three must be flagged; glucose must not be.
    drift = pd.read_csv(out / "drift_audit.csv")
    flagged = set(drift.loc[drift["flag_drift"], "variable"])
    assert {"diabetic_spocglucresult", "lab_hba1", "lab_igab"}.issubset(flagged)
    assert "lab_glpoc" not in flagged

    # Outlier sentinels: impossible glucose, HbA1c rescale, SBP<=DBP.
    outliers = pd.read_csv(out / "outlier_audit.csv")
    glpoc = outliers[outliers["variable"] == "lab_glpoc"]
    assert int(glpoc["n_removed"].sum()) >= 2
    hba = outliers[outliers["variable"] == "lab_hba1"]
    assert int(hba["n_rescaled"].sum()) >= 1
    sbp_rule = outliers[outliers["rule"].astype(str).str.contains("sbp_le_dbp")]
    assert int(sbp_rule["n_removed"].sum()) >= 1

    # Medication pruning: key insulin must survive, and pruning must be real.
    meds = pd.read_csv(out / "medication_sparsity.csv")
    assert int(meds["kept"].sum()) < len(meds)
    assert bool(meds.loc[meds["column"] == "med_68_20_08", "kept"].iloc[0])

    # Feature matrices are aligned and have the expected row counts.
    train_f = pd.read_csv(out / "train_features_clean.csv")
    valid_f = pd.read_csv(out / "valid_features_clean.csv")
    assert len(train_f) == 60
    assert len(valid_f) == 24
    assert list(train_f.columns) == list(valid_f.columns)
    assert train_f.columns[0] == "ENCOUNTER_NUM"
    assert "glpoc_last_8h" in train_f.columns
    assert "egfr_ckd_epi" in train_f.columns
    assert "insulin_admin_count_8h" in train_f.columns
    assert "npo_fasting_order_8h" in train_f.columns

    # Ranking has all four methods and all three tiers.
    ranking = pd.read_csv(out / "feature_power_ranking.csv")
    for col in (
        "univariate_auc",
        "mann_whitney_p",
        "mutual_info",
        "l1_mean_abs_coef",
        "hgb_perm_importance",
        "consensus_rank",
        "tier",
    ):
        assert col in ranking.columns
    assert ranking["tier"].nunique() == 3

    # Ablation: 4 stages x 2 models, with incident-only leakage columns.
    ablation = pd.read_csv(out / "ablation_results.csv")
    assert len(ablation) == 8
    assert ablation["stage"].nunique() == 4
    assert ablation["model"].nunique() == 2
    assert "valid_auroc_incident" in ablation.columns
    assert "valid_auroc_all" in ablation.columns

    # PCA artifacts have the expected shape.
    loadings = pd.read_csv(out / "pca_loadings.csv")
    assert not loadings.empty
    assert {"pc", "feature", "loading", "direction"}.issubset(loadings.columns)
    pc_auroc = pd.read_csv(out / "pca_pc_auroc.csv")
    assert not pc_auroc.empty
    assert "auroc_hypo_72h" in pc_auroc.columns

    # Manifest confirms the test split was untouched.
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["test_split_touched"] is False
    assert manifest["n_train_features"] > 0

    # Zero-PHI stdout: no encounter/patient identifiers, no raw rows.
    assert "E0001" not in result.stdout
    assert "P0001" not in result.stdout
    assert "DONE" in result.stdout
    assert "Drift audit" in result.stdout
    assert "Leakage sanity check" in result.stdout

    # Summary is present and carries the zero-PHI statement.
    summary = (out / "eda_summary.md").read_text()
    assert "Zero-PHI" in summary
    assert "Ablation" in summary or "ablation" in summary
    assert "E0001" not in summary
    assert "P0001" not in summary


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        _build_workspace(Path(td))
        proc = _run_script(Path(td))
        print(proc.stdout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
        raise SystemExit(proc.returncode)
