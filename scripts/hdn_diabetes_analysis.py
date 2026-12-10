#!/usr/bin/env python3
"""HDN Track 1 — Diabetes 0–72 h Hypoglycemia: zero-PHI EDA, feature engineering,
and a progressive 4-stage predictive benchmark.

Designed for the Health Data Nexus (HDN) Jupyter VM:

    cp hdn_diabetes_analysis.py ~/
    python ~/hdn_diabetes_analysis.py

Defaults
--------
Cohort tables : ~/outputs/cohort/{train,valid}/
Raw tables    : ~/gcs/raw-data/{train,valid}/
Outputs       : ~/outputs/eda/

The script uses only the Python standard library plus numpy, pandas, scipy,
scikit-learn, and matplotlib, so it runs in a stock HDN base conda environment.

Privacy
-------
* Never reads ``test/``.
* Never prints ``ENCOUNTER_NUM``, ``PATIENT_DK``, raw rows, or single-patient
  min/max values.  Only aggregate counts, percentages, quantiles, AUROC,
  mutual information, PCA loadings, and Brier/ECE scores are printed.
* Per-stay feature matrices are written only inside the HDN VM output folder;
  they contain ``ENCOUNTER_NUM`` as a join key and no patient identifiers.

Clinical conventions
--------------------
* Canadian SI units are assumed (glucose mmol/L, creatinine umol/L, urea
  mmol/L, albumin g/L, haemoglobin g/L, temperature Celsius).
* The 0–8 h window is strictly ``0 <= time < 8.0``.
* ``sex == 1`` is treated as male and ``sex == 0`` as female for CKD-EPI 2021.
  This is documented in the generated summary so the team can flip it if the
  HDN data dictionary says otherwise.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

# Keep matplotlib headless on the Jupyter VM.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scipy import stats  # noqa: E402

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.feature_selection import mutual_info_classif  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold  # noqa: E402

try:  # scikit-learn >= 1.0
    from sklearn.model_selection import StratifiedGroupKFold  # type: ignore
except Exception:  # pragma: no cover - very old sklearn
    StratifiedGroupKFold = None  # type: ignore

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
try:
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
except Exception:  # pragma: no cover - older pandas
    pass


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW_HOURS = 8.0
EPS = 1e-9

GLUCOSE_VARS = ("lab_glpoc", "lab_glur")

CORE_LABS = (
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
)

VITALS = (
    "vital_spulse",
    "vital_sbpsystolic",
    "vital_sbpdiastolic",
    "vital_srespirations",
    "vital_so2saturation",
    "vital_stemperature",
)

# Clinically grounded hard bounds for Canadian SI units.  Values outside these
# ranges are impossible/artifactual (unit errors, keying errors, device faults)
# and are set to NaN rather than used to drop a whole high-risk stay.
SI_HARD_BOUNDS: Dict[str, Tuple[float, float]] = {
    # Glucose (mmol/L) — keep the lower bound permissive so real severe
    # hypoglycaemia is never discarded as an artifact.
    "lab_glpoc": (0.10, 50.0),
    "lab_glur": (0.10, 80.0),
    # Renal / electrolytes
    "lab_cr": (10.0, 2500.0),          # umol/L
    "lab_na": (90.0, 200.0),           # mmol/L
    "lab_k": (1.0, 10.0),              # mmol/L
    "lab_cl": (50.0, 150.0),           # mmol/L
    "lab_co2": (2.0, 60.0),            # mmol/L
    "lab_agap": (0.0, 80.0),           # mmol/L
    "lab_urea": (0.30, 150.0),         # mmol/L
    # Proteins / haematology
    "lab_alb": (5.0, 70.0),            # g/L
    "lab_hgb": (20.0, 250.0),          # g/L
    "lab_hct": (0.05, 0.75),           # proportion
    "lab_plt": (1.0, 2000.0),          # x10^9/L
    "lab_iwbcr": (0.01, 30.0),         # ratio
    "lab_rdw": (5.0, 50.0),            # %
    "lab_hba1": (0.01, 0.30),          # proportion (auto /100 if >1)
    # Cardiac / enzymes
    "lab_tni": (0.0, 100.0),           # ug/L
    "lab_mg": (0.10, 10.0),            # mmol/L
    "lab_ca": (0.30, 5.0),             # mmol/L
    "lab_po4": (0.05, 10.0),           # mmol/L
    "lab_ast": (0.0, 50000.0),         # U/L
    "lab_alt": (0.0, 50000.0),         # U/L
    "lab_tbil": (0.0, 2000.0),         # umol/L
    "lab_alp": (0.0, 10000.0),         # U/L
    "lab_vlact": (0.10, 40.0),         # mmol/L
    # Vital signs
    "vital_spulse": (10.0, 300.0),     # bpm
    "vital_sbpsystolic": (20.0, 300.0),  # mmHg
    "vital_sbpdiastolic": (5.0, 200.0),  # mmHg
    "vital_srespirations": (1.0, 80.0),  # breaths/min
    "vital_so2saturation": (20.0, 100.0),  # %
    "vital_stemperature": (20.0, 45.0),  # Celsius
}

# Raw variables that must never enter the model.  ``diabetic_spocglucresult``
# is present in train but absent from valid; including it would be pure drift.
FORCE_DROP_VARS = {"diabetic_spocglucresult"}

KEY_MED_COLS = (
    "med_68_20_08",  # insulin
    "med_68_20_04",  # metformin
    "med_68_20_05",  # DPP-4 inhibitor
    "med_68_20_",    # gliclazide
    "med_68_20_20",  # sulfonylurea
    "med_68_20_18",  # SGLT2 inhibitor
    "med_68_20_06",  # GLP-1 receptor agonist
    "med_68_04_00",  # systemic steroid
    "med_24_24_00",  # beta-blocker
    "med_40_28_08",  # loop diuretic
)

STAGE_LABELS = {
    "M0": "M0_starter_cohort",
    "M1": "M1_pruned_and_raw_si",
    "M2": "M2_plus_0_8h_glucose_ts",
    "M3": "M3_plus_clinical_ratios_orders",
}

MODEL_LABELS = {
    "lr": "LogReg(C=0.1)",
    "hgb": "HGB(depth=3, leaf=30)",
}

NPO_RE = re.compile(
    r"\bnpo\b|nil per os|nothing by mouth|\bfast(?:ing|ed)?\b|"
    r"no food|no oral intake",
    re.IGNORECASE,
)
DIET_RE = re.compile(
    r"\bdiet\b|diabetic diet|renal diet|clear liquid|full liquid|soft diet|"
    r"nutrition|enteral|parenteral",
    re.IGNORECASE,
)
INSULIN_ORDER_RE = re.compile(
    r"\binsulin\b|sliding scale|humalog|novolin|novorapid|glargine|aspart|"
    r"lispro|detemir|degludec|lantus|basaglar|toujeo",
    re.IGNORECASE,
)
GLUCOSE_ORDER_RE = re.compile(
    r"\bglucose\b|accu-?check|point of care|\bpoc\b|blood sugar|glucometer",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def log(msg: str = "") -> None:
    print(msg, flush=True)


def section(title: str) -> None:
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


def _norm_id(series: pd.Series) -> pd.Series:
    """Normalise encounter/patient identifiers to strings without .0 suffixes."""
    s = series.astype("string").str.strip()
    s = s.str.replace(r"\.0+$", "", regex=True)
    s = s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})
    return s


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def read_table(path: Path) -> Optional[pd.DataFrame]:
    """Read a cohort CSV safely, normalising IDs and column names."""
    if not path.exists():
        return None
    df = pd.read_csv(
        path,
        dtype={"ENCOUNTER_NUM": "string", "PATIENT_DK": "string"},
        low_memory=False,
    )
    df = _strip_columns(df)
    for col in ("ENCOUNTER_NUM", "PATIENT_DK"):
        if col in df.columns:
            df[col] = _norm_id(df[col])
    return df


def _to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    return df.apply(pd.to_numeric, errors="coerce")


def _dedupe_columns(df: pd.DataFrame) -> pd.DataFrame:
    if df.columns.is_unique:
        return df
    seen: Dict[str, int] = {}
    new_cols: List[str] = []
    for col in df.columns:
        if col not in seen:
            seen[col] = 0
            new_cols.append(col)
        else:
            seen[col] += 1
            new_cols.append(f"{col}__dup{seen[col]}")
    df = df.copy()
    df.columns = new_cols
    return df


def _safe_slope(t: np.ndarray, v: np.ndarray) -> float:
    if len(t) < 2 or np.ptp(t) <= 0:
        return float("nan")
    try:
        return float(np.polyfit(t.astype(float), v.astype(float), 1)[0])
    except Exception:
        return float("nan")


def _safe_div(a: pd.Series, b: pd.Series) -> pd.Series:
    b = b.replace(0, np.nan)
    return a / b


def _num_col(df: pd.DataFrame, name: str) -> pd.Series:
    """Return a numeric column, or an all-NaN series if it is absent."""
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _flag_from_condition(cond: pd.Series, valid: pd.Series) -> pd.Series:
    out = cond.astype(float)
    out[~valid] = np.nan
    return out


def _md_table(df: pd.DataFrame, cols: Sequence[str], digits: int = 3) -> str:
    """Small Markdown table renderer that does not require tabulate."""
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return "_(no rows)_"
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        vals: List[str] = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append("NA" if not np.isfinite(v) else f"{float(v):.{digits}f}")
            elif isinstance(v, (int, np.integer)):
                vals.append(str(int(v)))
            else:
                vals.append(str(v).replace("|", "/"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_cohort_split(cohort_dir: Path, split: str) -> Dict[str, pd.DataFrame]:
    base = cohort_dir / split
    names = {
        "labels": "labels.csv",
        "encounters": "encounters.csv",
        "demographics": "demographics.csv",
        "baseline": "baseline.csv",
        "medications": "medications_window0.csv",
    }
    tables: Dict[str, pd.DataFrame] = {}
    for key, fname in names.items():
        df = read_table(base / fname)
        if df is None:
            log(f"  [warn] missing {base / fname}")
            df = pd.DataFrame()
        tables[key] = df
    if tables["labels"].empty or "ENCOUNTER_NUM" not in tables["labels"].columns:
        raise FileNotFoundError(f"labels.csv not found or empty for split={split!r}: {base}")
    labels = tables["labels"].copy()
    if "hypo_72h" not in labels.columns:
        raise ValueError(f"labels.csv for split={split!r} has no hypo_72h column")
    labels["hypo_72h"] = pd.to_numeric(labels["hypo_72h"], errors="coerce")
    if "hypo_at_admission" in labels.columns:
        labels["hypo_at_admission"] = pd.to_numeric(
            labels["hypo_at_admission"], errors="coerce"
        ).fillna(0)
    else:
        labels["hypo_at_admission"] = 0
    labels = labels[labels["hypo_72h"].notna()].copy()
    labels["hypo_72h"] = labels["hypo_72h"].astype(int)
    labels = labels.drop_duplicates(subset=["ENCOUNTER_NUM"]).reset_index(drop=True)
    tables["labels"] = labels
    return tables


def _read_numeric_chunks(
    path: Path,
    wanted_vars: Set[str],
    presence: Dict[str, Set[str]],
) -> Optional[pd.DataFrame]:
    """Stream a long numeric table in 500k-row chunks and keep 0–8 h rows.

    Presence sets are accumulated for *all* variables so the train/valid drift
    audit can compare unique-stay coverage.  Only ``wanted_vars`` rows are kept
    in memory for feature engineering.
    """
    if not path.exists():
        return None

    head = _strip_columns(pd.read_csv(path, nrows=0))
    required = ["ENCOUNTER_NUM", "variable", "time", "numeric_value"]
    usecols = required if all(c in head.columns for c in required) else None
    if usecols is None:
        raise ValueError(f"{path.name} does not contain the expected long-format columns")

    kept: List[pd.DataFrame] = []
    reader = pd.read_csv(
        path,
        usecols=usecols,
        dtype={"ENCOUNTER_NUM": "string"},
        chunksize=500_000,
        low_memory=False,
    )
    for chunk in reader:
        chunk = _strip_columns(chunk)
        chunk["ENCOUNTER_NUM"] = _norm_id(chunk["ENCOUNTER_NUM"])
        chunk["variable"] = chunk["variable"].astype("string").str.strip()
        chunk["time"] = pd.to_numeric(chunk["time"], errors="coerce")
        chunk["numeric_value"] = pd.to_numeric(chunk["numeric_value"], errors="coerce")
        chunk = chunk[
            chunk["time"].notna()
            & (chunk["time"] >= 0)
            & (chunk["time"] < WINDOW_HOURS)
        ]
        if chunk.empty:
            continue

        # Presence: unique stays with a non-null value for each variable.
        for var, grp in chunk.groupby("variable", sort=False):
            if pd.isna(var):
                continue
            presence.setdefault(str(var), set()).update(
                grp["ENCOUNTER_NUM"].dropna().tolist()
            )

        sub = chunk[chunk["variable"].isin(wanted_vars)]
        if not sub.empty:
            kept.append(sub[["ENCOUNTER_NUM", "variable", "time", "numeric_value"]])

    if not kept:
        return pd.DataFrame(
            columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"]
        )
    return pd.concat(kept, ignore_index=True)


def load_raw_split(
    raw_dir: Path,
    split: str,
    wanted_vars: Set[str],
    presence: Dict[str, Set[str]],
) -> Dict[str, Optional[pd.DataFrame]]:
    base = raw_dir / split
    numeric = _read_numeric_chunks(
        base / f"{split}_numeric_variables.csv", wanted_vars, presence
    )
    return {
        "numeric": numeric,
        "baseline_values": read_table(base / f"{split}_baseline_values.csv"),
        "medication_admin": read_table(base / f"{split}_medication_admin.csv"),
        "clinical_orders": read_table(base / f"{split}_clinical_orders.csv"),
    }


# ---------------------------------------------------------------------------
# Cohort audit / baseline scale / drift
# ---------------------------------------------------------------------------


def cohort_audit(tables_by_split: Dict[str, Dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for split, tables in tables_by_split.items():
        labels = tables["labels"]
        n = len(labels)
        if "PATIENT_DK" in labels.columns:
            n_pat = int(labels["PATIENT_DK"].nunique(dropna=True))
        elif "PATIENT_DK" in tables["encounters"].columns:
            n_pat = int(tables["encounters"]["PATIENT_DK"].nunique(dropna=True))
        else:
            n_pat = n
        pos = int(labels["hypo_72h"].sum())
        adm = int(labels["hypo_at_admission"].sum())
        incident = int(
            ((labels["hypo_72h"] == 1) & (labels["hypo_at_admission"] == 0)).sum()
        )
        rows.append(
            {
                "split": split,
                "stays": n,
                "unique_patients": n_pat,
                "stays_per_patient": n / max(n_pat, 1),
                "repeat_patient_rate_pct": 100.0 * (1.0 - n_pat / max(n, 1)),
                "hypo_72h_positive": pos,
                "hypo_72h_prevalence_pct": 100.0 * pos / max(n, 1),
                "hypo_at_admission_positive": adm,
                "incident_post_8h_positive": incident,
                "incident_prevalence_pct": 100.0 * incident / max(n, 1),
            }
        )
    return pd.DataFrame(rows)


def detect_baseline_scale(df: Optional[pd.DataFrame]) -> Tuple[str, Dict[str, float]]:
    """Decide whether a raw baseline table is SI units or already [0, 1]."""
    if df is None or df.empty:
        return "unknown", {}
    cols = [
        c for c in df.columns if c not in {"ENCOUNTER_NUM", "PATIENT_DK"}
    ]
    if not cols:
        return "unknown", {}
    vals = df[cols].apply(pd.to_numeric, errors="coerce")
    flat_parts: List[np.ndarray] = []
    n_cols = 0
    n_p99_le_1 = 0
    for c in cols:
        v = vals[c].dropna().to_numpy(dtype=float)
        if v.size == 0:
            continue
        n_cols += 1
        flat_parts.append(v)
        if np.nanmin(v) >= 0 and np.nanpercentile(v, 99) <= 1.0:
            n_p99_le_1 += 1
    if n_cols == 0 or not flat_parts:
        return "unknown", {}
    flat = np.concatenate(flat_parts)
    frac_0_1 = float(np.mean((flat >= 0) & (flat <= 1)))
    frac_cols = n_p99_le_1 / n_cols
    scale = "normalized" if (frac_cols >= 0.90 or frac_0_1 >= 0.98) else "si"
    stats_out = {
        "n_columns": float(n_cols),
        "frac_columns_p99_le_1": float(frac_cols),
        "frac_values_in_0_1": frac_0_1,
        "p01": float(np.nanpercentile(flat, 1)),
        "p50": float(np.nanpercentile(flat, 50)),
        "p99": float(np.nanpercentile(flat, 99)),
    }
    return scale, stats_out


def baseline_missingness(
    tables_by_split: Dict[str, Dict[str, pd.DataFrame]],
    raw_by_split: Dict[str, Dict[str, Optional[pd.DataFrame]]],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for split, tables in tables_by_split.items():
        for source, df in (
            ("baseline_preprocessed", tables.get("baseline")),
            ("baseline_raw_values", raw_by_split.get(split, {}).get("baseline_values")),
        ):
            if df is None or df.empty:
                continue
            cols = [
                c
                for c in df.columns
                if c not in {"ENCOUNTER_NUM", "PATIENT_DK"}
            ]
            for c in cols:
                miss = float(pd.to_numeric(df[c], errors="coerce").isna().mean() * 100.0)
                rows.append(
                    {
                        "split": split,
                        "source": source,
                        "column": c,
                        "missing_pct": miss,
                    }
                )
    return pd.DataFrame(rows)


def drift_audit(
    tables_by_split: Dict[str, Dict[str, pd.DataFrame]],
    presence: Dict[str, Dict[str, Set[str]]],
) -> pd.DataFrame:
    train_labels = tables_by_split.get("train", {}).get("labels")
    valid_labels = tables_by_split.get("valid", {}).get("labels")
    if train_labels is None or train_labels.empty:
        return pd.DataFrame()
    train_ids = set(train_labels["ENCOUNTER_NUM"].dropna().tolist())
    valid_ids = (
        set(valid_labels["ENCOUNTER_NUM"].dropna().tolist())
        if valid_labels is not None
        else set()
    )
    n_train = max(len(train_ids), 1)
    n_valid = max(len(valid_ids), 1)
    has_train = bool(presence.get("train"))
    has_valid = (
        valid_labels is not None
        and not valid_labels.empty
        and bool(presence.get("valid"))
    )

    all_vars = sorted(set(presence.get("train", {})) | set(presence.get("valid", {})))
    rows: List[Dict[str, Any]] = []
    for var in all_vars:
        tr_ids = presence.get("train", {}).get(var, set()) & train_ids
        va_ids = presence.get("valid", {}).get(var, set()) & valid_ids
        tr_count = len(tr_ids)
        va_count = len(va_ids)
        tr_rate = tr_count / n_train
        va_rate = va_count / n_valid
        ratio = (va_rate + EPS) / (tr_rate + EPS)
        low_valid = va_count < 5
        drift = has_train and has_valid and (
            (ratio > 3.0) or (ratio < (1.0 / 3.0)) or low_valid
        )
        reasons: List[str] = []
        if has_train and has_valid:
            if ratio > 3.0:
                reasons.append("valid_presence_gt_3x_train")
            if ratio < (1.0 / 3.0):
                reasons.append("valid_presence_lt_1/3_train")
            if low_valid:
                reasons.append("valid_count_lt_5")
        rows.append(
            {
                "variable": var,
                "train_count": tr_count,
                "train_presence_pct": 100.0 * tr_rate,
                "valid_count": va_count,
                "valid_presence_pct": 100.0 * va_rate,
                "valid_to_train_ratio": ratio,
                "flag_drift": bool(drift),
                "reason": ";".join(reasons) if reasons else "",
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(
        ["flag_drift", "valid_to_train_ratio"], ascending=[False, False]
    ).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# SI outlier cleaning
# ---------------------------------------------------------------------------


def clean_numeric_events(
    events: Optional[pd.DataFrame],
    source: str,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Apply hard SI bounds and SBP<=DBP checks to long 0–8 h events."""
    empty = pd.DataFrame(
        columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"]
    )
    if events is None or events.empty:
        return empty, []

    df = events.copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["numeric_value"] = pd.to_numeric(df["numeric_value"], errors="coerce")
    df = df[
        df["time"].notna()
        & (df["time"] >= 0)
        & (df["time"] < WINDOW_HOURS)
        & df["numeric_value"].notna()
    ].copy()

    # HbA1c may arrive as a percentage (e.g. 7.2) instead of a proportion.
    hba_mask = (df["variable"] == "lab_hba1") & (df["numeric_value"] > 1.0)
    n_hba_rescaled = int(hba_mask.sum())
    df.loc[hba_mask, "numeric_value"] = (
        df.loc[hba_mask, "numeric_value"] / 100.0
    )

    lo_map = {k: v[0] for k, v in SI_HARD_BOUNDS.items()}
    hi_map = {k: v[1] for k, v in SI_HARD_BOUNDS.items()}
    df["_lo"] = df["variable"].map(lo_map)
    df["_hi"] = df["variable"].map(hi_map)
    has_bound = df["_lo"].notna() & df["_hi"].notna()
    bad = has_bound & (
        (df["numeric_value"] < df["_lo"]) | (df["numeric_value"] > df["_hi"])
    )

    audit: List[Dict[str, Any]] = []
    for var, (lo, hi) in SI_HARD_BOUNDS.items():
        m = df["variable"] == var
        n_total = int(m.sum())
        if n_total == 0:
            continue
        n_bad = int((m & bad).sum())
        audit.append(
            {
                "split": source.split(":")[0],
                "source": source,
                "variable": var,
                "rule": f"hard_bounds[{lo:g},{hi:g}]",
                "n_total": n_total,
                "n_removed": n_bad,
                "pct_removed": 100.0 * n_bad / max(n_total, 1),
                "n_rescaled": n_hba_rescaled if var == "lab_hba1" else 0,
            }
        )

    df.loc[bad, "numeric_value"] = np.nan

    # SBP <= DBP at the same stay/timestamp is physiologically impossible.
    sbp = df[df["variable"] == "vital_sbpsystolic"][
        ["ENCOUNTER_NUM", "time", "numeric_value"]
    ].rename(columns={"numeric_value": "sbp"})
    dbp = df[df["variable"] == "vital_sbpdiastolic"][
        ["ENCOUNTER_NUM", "time", "numeric_value"]
    ].rename(columns={"numeric_value": "dbp"})
    n_sbp_total = int(len(sbp))
    n_sbp_removed = 0
    if not sbp.empty and not dbp.empty:
        pair = sbp.merge(dbp, on=["ENCOUNTER_NUM", "time"], how="inner")
        bad_pair = pair[pair["sbp"] <= pair["dbp"]]
        if not bad_pair.empty:
            bad_keys = set(
                bad_pair["ENCOUNTER_NUM"].astype(str)
                + "|"
                + bad_pair["time"].round(6).astype(str)
            )
            df["_key"] = (
                df["ENCOUNTER_NUM"].astype(str)
                + "|"
                + df["time"].round(6).astype(str)
            )
            mask = (df["variable"] == "vital_sbpsystolic") & df["_key"].isin(
                bad_keys
            )
            n_sbp_removed = int(mask.sum())
            df.loc[mask, "numeric_value"] = np.nan
            df = df.drop(columns=["_key"])

    if n_sbp_total > 0:
        audit.append(
            {
                "split": source.split(":")[0],
                "source": source,
                "variable": "vital_sbpsystolic",
                "rule": "sbp_le_dbp_same_timestamp",
                "n_total": n_sbp_total,
                "n_removed": n_sbp_removed,
                "pct_removed": 100.0 * n_sbp_removed / max(n_sbp_total, 1),
                "n_rescaled": 0,
            }
        )

    df = df.drop(columns=["_lo", "_hi"])
    df = df[df["numeric_value"].notna()].copy()
    return df, audit


def clean_baseline_wide(
    df: Optional[pd.DataFrame],
    source: str,
    apply_bounds: bool,
) -> Tuple[Optional[pd.DataFrame], List[Dict[str, Any]]]:
    """Clean a wide baseline table in SI units, returning audit rows."""
    if df is None or df.empty:
        return df, []
    out = df.copy()
    audit: List[Dict[str, Any]] = []
    cols = [c for c in out.columns if c != "ENCOUNTER_NUM"]

    if apply_bounds:
        for c in cols:
            if c not in SI_HARD_BOUNDS:
                continue
            v = pd.to_numeric(out[c], errors="coerce")
            finite = v.dropna()
            # Guard against a mixed table: if a non-proportion column is
            # entirely in [0, 1], it is almost certainly already normalized.
            if (
                c not in {"lab_hct", "lab_hba1"}
                and not finite.empty
                and finite.min() >= 0
                and finite.max() <= 1.0
            ):
                out[c] = v
                continue
            lo, hi = SI_HARD_BOUNDS[c]
            if c == "lab_hba1":
                rescale = v > 1.0
                n_resc = int(rescale.sum())
                v = v.where(~rescale, v / 100.0)
            else:
                n_resc = 0
            bad = v.notna() & ((v < lo) | (v > hi))
            n_total = int(v.notna().sum())
            n_bad = int(bad.sum())
            if n_total > 0:
                audit.append(
                    {
                        "split": source.split(":")[0],
                        "source": source,
                        "variable": c,
                        "rule": f"hard_bounds[{lo:g},{hi:g}]",
                        "n_total": n_total,
                        "n_removed": n_bad,
                        "pct_removed": 100.0 * n_bad / max(n_total, 1),
                        "n_rescaled": n_resc,
                    }
                )
            out[c] = v.where(~bad, np.nan)

        # Wide SBP <= DBP check.
        if "vital_sbpsystolic" in out.columns and "vital_sbpdiastolic" in out.columns:
            sbp = pd.to_numeric(out["vital_sbpsystolic"], errors="coerce")
            dbp = pd.to_numeric(out["vital_sbpdiastolic"], errors="coerce")
            # Only apply the physiological ordering check when both columns
            # actually look like mmHg, not [0, 1] normalized values.
            looks_si = (
                sbp.dropna().empty
                or dbp.dropna().empty
                or (sbp.max() > 1.0 and dbp.max() > 1.0)
            )
            bad = (
                looks_si
                & sbp.notna()
                & dbp.notna()
                & (sbp <= dbp)
            )
            n_bad = int(bad.sum())
            if n_bad:
                out.loc[bad, "vital_sbpsystolic"] = np.nan
            audit.append(
                {
                    "split": source.split(":")[0],
                    "source": source,
                    "variable": "vital_sbpsystolic",
                    "rule": "sbp_le_dbp_wide_row",
                    "n_total": int(sbp.notna().sum()),
                    "n_removed": n_bad,
                    "pct_removed": 100.0 * n_bad / max(int(sbp.notna().sum()), 1),
                    "n_rescaled": 0,
                }
            )
    return out, audit


# ---------------------------------------------------------------------------
# Demographics / encounters
# ---------------------------------------------------------------------------


def _sex_to_numeric(s: pd.Series) -> pd.Series:
    """Map sex to 0/1 with 1=male, 0=female.  Numeric input is preserved."""
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() >= 0.8:
        return num
    txt = s.astype("string").str.strip().str.upper()
    return txt.map(
        {
            "M": 1.0,
            "MALE": 1.0,
            "1": 1.0,
            "F": 0.0,
            "FEMALE": 0.0,
            "0": 0.0,
        }
    )


def _one_hot_pair(
    train_s: pd.Series,
    valid_s: pd.Series,
    prefix: str,
    min_count: int = 20,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Fit one-hot categories on train only, mapping rare/unseen to 'other'."""
    tr = train_s.astype("string").fillna("__missing__")
    va = valid_s.astype("string").fillna("__missing__")
    vc = tr.value_counts(dropna=False)
    keep = set(vc[vc >= min_count].index.tolist())
    keep.add("other")
    tr = tr.where(tr.isin(keep), "other")
    va = va.where(va.isin(keep), "other")

    tr_d = pd.get_dummies(tr, prefix=prefix, dtype=float)
    va_d = pd.get_dummies(va, prefix=prefix, dtype=float)
    if f"{prefix}_other" not in tr_d.columns:
        tr_d[f"{prefix}_other"] = 0.0
    if f"{prefix}_other" not in va_d.columns:
        va_d[f"{prefix}_other"] = 0.0
    va_d = va_d.reindex(columns=tr_d.columns, fill_value=0.0)
    return tr_d, va_d


def build_demo_features(
    tables_by_split: Dict[str, Dict[str, pd.DataFrame]],
    ids_by_split: Dict[str, pd.Series],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Build aligned demographics + encounter features for train and valid."""
    blocks: Dict[str, str] = {}
    parts: Dict[str, List[pd.DataFrame]] = {"train": [], "valid": []}
    meta: Dict[str, pd.DataFrame] = {}

    for split in ("train", "valid"):
        ids = ids_by_split[split]
        m = pd.DataFrame({"ENCOUNTER_NUM": ids})
        for key in ("encounters", "demographics"):
            df = tables_by_split.get(split, {}).get(key)
            if df is not None and not df.empty and "ENCOUNTER_NUM" in df.columns:
                m = m.merge(df, on="ENCOUNTER_NUM", how="left", suffixes=("", f"_{key}"))
        m = m.set_index("ENCOUNTER_NUM").reindex(ids)
        meta[split] = m

    tr = meta["train"]
    va = meta["valid"]

    # Numeric demographics.
    for split, frame in (("train", tr), ("valid", va)):
        num = pd.DataFrame(index=frame.index)
        num["demo_age"] = pd.to_numeric(frame.get("age"), errors="coerce")
        num["demo_sex"] = _sex_to_numeric(frame.get("sex", pd.Series(index=frame.index)))
        if "pre_gim_icu" in frame.columns:
            num["enc_pre_gim_icu"] = pd.to_numeric(
                frame["pre_gim_icu"], errors="coerce"
            )
        else:
            num["enc_pre_gim_icu"] = np.nan
        if "no_housing" in frame.columns:
            nh = pd.to_numeric(frame["no_housing"], errors="coerce")
            if nh.notna().mean() >= 0.8:
                num["demo_no_housing"] = nh
        parts[split].append(num)
    for c in ("demo_age", "demo_sex", "enc_pre_gim_icu", "demo_no_housing"):
        blocks[c] = "demo"

    # Categorical demographics and service.
    cat_specs = [
        ("marital", "demo_marital"),
        ("province", "demo_province"),
        ("language", "demo_language"),
        ("religion", "demo_religion"),
        ("FROM_SERVICE", "enc_service"),
    ]
    if "no_housing" in tr.columns:
        nh_num = pd.to_numeric(tr["no_housing"], errors="coerce")
        if nh_num.notna().mean() < 0.8:
            cat_specs.append(("no_housing", "demo_no_housing_cat"))

    for col, prefix in cat_specs:
        if col not in tr.columns:
            continue
        tr_d, va_d = _one_hot_pair(
            tr[col], va.get(col, pd.Series(index=va.index)), prefix=prefix
        )
        parts["train"].append(tr_d)
        parts["valid"].append(va_d)
        for c in tr_d.columns:
            blocks[c] = "demo"

    out: Dict[str, pd.DataFrame] = {}
    for split in ("train", "valid"):
        frame = pd.concat(parts[split], axis=1)
        frame.index = ids_by_split[split]
        out[split] = _dedupe_columns(frame)
    # Rebuild blocks from the final train columns (dedupe may rename).
    blocks_final: Dict[str, str] = {}
    for c in out["train"].columns:
        base = c.split("__dup")[0]
        blocks_final[c] = blocks.get(base, "demo")
    return out, blocks_final


# ---------------------------------------------------------------------------
# Time-series feature blocks
# ---------------------------------------------------------------------------


def glucose_block(
    events: pd.DataFrame,
    ids: pd.Series,
    variables: Sequence[str],
    prefix: str,
) -> pd.DataFrame:
    """Per-stay 0–8 h glucose trajectory summary."""
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"

    sub = events[events["variable"].isin(list(variables))].copy()
    sub = sub.dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    sub = sub.sort_values(["ENCOUNTER_NUM", "time"])

    names = [
        "min",
        "max",
        "last",
        "mean",
        "std",
        "gap",
        "cv",
        "slope",
        "count",
        "below_5",
        "below_4",
    ]
    for n in names:
        out[f"{prefix}_{n}_8h"] = np.nan

    if not sub.empty:
        g = sub.groupby("ENCOUNTER_NUM", sort=False)
        out[f"{prefix}_min_8h"] = g["numeric_value"].min()
        out[f"{prefix}_max_8h"] = g["numeric_value"].max()
        out[f"{prefix}_last_8h"] = g["numeric_value"].last()
        out[f"{prefix}_mean_8h"] = g["numeric_value"].mean()
        out[f"{prefix}_std_8h"] = g["numeric_value"].std()
        out[f"{prefix}_count_8h"] = g["numeric_value"].count()

        out[f"{prefix}_gap_8h"] = (
            out[f"{prefix}_max_8h"] - out[f"{prefix}_min_8h"]
        )
        out[f"{prefix}_cv_8h"] = _safe_div(
            out[f"{prefix}_std_8h"], out[f"{prefix}_mean_8h"]
        )

        # Vectorised per-group OLS slope of value on time.
        n = g.size().astype(float)
        mt = g["time"].mean()
        mv = g["numeric_value"].mean()
        sub["_dt"] = sub["time"] - sub["ENCOUNTER_NUM"].map(mt)
        sub["_dv"] = sub["numeric_value"] - sub["ENCOUNTER_NUM"].map(mv)
        num = (sub["_dt"] * sub["_dv"]).groupby(sub["ENCOUNTER_NUM"]).sum()
        den = (sub["_dt"] ** 2).groupby(sub["ENCOUNTER_NUM"]).sum()
        slope = num / den.replace(0, np.nan)
        out[f"{prefix}_slope_8h"] = slope

        out[f"{prefix}_below_5_8h"] = (
            (sub["numeric_value"] < 5.0)
            .groupby(sub["ENCOUNTER_NUM"])
            .max()
            .astype(float)
        )
        out[f"{prefix}_below_4_8h"] = (
            (sub["numeric_value"] < 4.0)
            .groupby(sub["ENCOUNTER_NUM"])
            .max()
            .astype(float)
        )

    out[f"{prefix}_count_8h"] = out[f"{prefix}_count_8h"].fillna(0.0)
    out[f"{prefix}_below_5_8h"] = out[f"{prefix}_below_5_8h"].fillna(0.0)
    out[f"{prefix}_below_4_8h"] = out[f"{prefix}_below_4_8h"].fillna(0.0)
    out[f"has_{prefix}_8h"] = (out[f"{prefix}_count_8h"] > 0).astype(float)
    return out


def lab_block(events: pd.DataFrame, ids: pd.Series, var: str) -> pd.DataFrame:
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    sub = events[events["variable"] == var].dropna(
        subset=["ENCOUNTER_NUM", "time", "numeric_value"]
    )
    sub = sub.sort_values(["ENCOUNTER_NUM", "time"])
    for stat in ("last", "min", "max", "mean", "std"):
        out[f"{var}_{stat}_8h"] = np.nan
    out[f"{var}_count_8h"] = 0.0
    if not sub.empty:
        g = sub.groupby("ENCOUNTER_NUM", sort=False)
        out[f"{var}_last_8h"] = g["numeric_value"].last()
        out[f"{var}_min_8h"] = g["numeric_value"].min()
        out[f"{var}_max_8h"] = g["numeric_value"].max()
        out[f"{var}_mean_8h"] = g["numeric_value"].mean()
        out[f"{var}_std_8h"] = g["numeric_value"].std()
        out[f"{var}_count_8h"] = g["numeric_value"].count()
    out[f"{var}_missing_8h"] = (out[f"{var}_count_8h"] == 0).astype(float)
    return out


def vital_block(events: pd.DataFrame, ids: pd.Series, var: str) -> pd.DataFrame:
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    sub = events[events["variable"] == var].dropna(
        subset=["ENCOUNTER_NUM", "time", "numeric_value"]
    )
    sub = sub.sort_values(["ENCOUNTER_NUM", "time"])
    for stat in ("last", "min", "max", "std"):
        out[f"{var}_{stat}_8h"] = np.nan
    out[f"{var}_count_8h"] = 0.0
    if not sub.empty:
        g = sub.groupby("ENCOUNTER_NUM", sort=False)
        out[f"{var}_last_8h"] = g["numeric_value"].last()
        out[f"{var}_min_8h"] = g["numeric_value"].min()
        out[f"{var}_max_8h"] = g["numeric_value"].max()
        out[f"{var}_std_8h"] = g["numeric_value"].std()
        out[f"{var}_count_8h"] = g["numeric_value"].count()
    out[f"{var}_missing_8h"] = (out[f"{var}_count_8h"] == 0).astype(float)
    return out


# ---------------------------------------------------------------------------
# Medication administration / clinical orders
# ---------------------------------------------------------------------------


def medication_admin_block(
    df: Optional[pd.DataFrame], ids: pd.Series
) -> pd.DataFrame:
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    out["insulin_admin_count_8h"] = 0.0
    out["total_antidiabetic_admins_8h"] = 0.0
    out["last_insulin_hour_8h"] = np.nan
    out["has_insulin_8h"] = 0.0
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return out

    work = df.copy()
    if "admin_time" not in work.columns or "AHFS_CODE" not in work.columns:
        return out
    work["admin_time"] = pd.to_numeric(work["admin_time"], errors="coerce")
    work = work[
        work["admin_time"].notna()
        & (work["admin_time"] >= 0)
        & (work["admin_time"] < WINDOW_HOURS)
    ].copy()
    if work.empty:
        return out

    digits = (
        work["AHFS_CODE"]
        .astype("string")
        .str.replace(r"\D", "", regex=True)
    )
    is_insulin = digits.str.startswith("682008", na=False)
    is_antidiabetic = digits.str.startswith("6820", na=False)

    ins_count = is_insulin.groupby(work["ENCOUNTER_NUM"]).sum()
    ad_count = is_antidiabetic.groupby(work["ENCOUNTER_NUM"]).sum()
    last_ins = (
        work.loc[is_insulin]
        .groupby("ENCOUNTER_NUM")["admin_time"]
        .max()
    )

    out["insulin_admin_count_8h"] = (
        ins_count.reindex(ids).fillna(0.0).astype(float)
    )
    out["total_antidiabetic_admins_8h"] = (
        ad_count.reindex(ids).fillna(0.0).astype(float)
    )
    out["last_insulin_hour_8h"] = last_ins.reindex(ids).astype(float)
    out["has_insulin_8h"] = (
        out["insulin_admin_count_8h"] > 0
    ).astype(float)
    return out


def orders_block(
    df: Optional[pd.DataFrame], ids: pd.Series
) -> pd.DataFrame:
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    for c in (
        "npo_fasting_order_8h",
        "insulin_order_8h",
        "diet_order_8h",
        "glucose_check_order_8h",
        "total_orders_8h",
    ):
        out[c] = 0.0
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return out
    if "order_name" not in df.columns or "start_time" not in df.columns:
        return out

    work = df.copy()
    work["start_time"] = pd.to_numeric(work["start_time"], errors="coerce")
    # Per the HDN order schema, the window rule is start_time < 8.0.  Negative
    # times (pre-admission orders) are retained deliberately.
    work = work[
        work["start_time"].notna() & (work["start_time"] < WINDOW_HOURS)
    ].copy()
    if work.empty:
        return out

    name = work["order_name"].astype("string").fillna("").str.lower()
    npo = name.str.contains(NPO_RE, regex=True, na=False)
    insulin = name.str.contains(INSULIN_ORDER_RE, regex=True, na=False)
    diet = name.str.contains(DIET_RE, regex=True, na=False)
    glucose = name.str.contains(GLUCOSE_ORDER_RE, regex=True, na=False)

    grp = work["ENCOUNTER_NUM"]
    out["npo_fasting_order_8h"] = npo.groupby(grp).sum().reindex(ids).fillna(0.0)
    out["insulin_order_8h"] = insulin.groupby(grp).sum().reindex(ids).fillna(0.0)
    out["diet_order_8h"] = diet.groupby(grp).sum().reindex(ids).fillna(0.0)
    out["glucose_check_order_8h"] = (
        glucose.groupby(grp).sum().reindex(ids).fillna(0.0)
    )
    out["total_orders_8h"] = grp.groupby(grp).size().reindex(ids).fillna(0.0)
    return out


def order_name_counts(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=["order_name", "count"])
    if "order_name" not in df.columns or "start_time" not in df.columns:
        return pd.DataFrame(columns=["order_name", "count"])
    work = df.copy()
    work["start_time"] = pd.to_numeric(work["start_time"], errors="coerce")
    work = work[
        work["start_time"].notna() & (work["start_time"] < WINDOW_HOURS)
    ]
    name = work["order_name"].astype("string").fillna("").str.lower().str.strip()
    name = name[name != ""]
    vc = name.value_counts()
    vc = vc[vc >= 20]
    out = vc.rename_axis("order_name").reset_index(name="count")
    return out.head(100)


# ---------------------------------------------------------------------------
# Ratios
# ---------------------------------------------------------------------------


def ratio_block(
    feat: pd.DataFrame,
    raw_baseline_available: bool,
) -> pd.DataFrame:
    out = pd.DataFrame(index=feat.index)
    out.index.name = "ENCOUNTER_NUM"

    age = _num_col(feat, "demo_age")
    sex = _num_col(feat, "demo_sex")
    female = (sex == 0).astype(float)
    female[sex.isna()] = np.nan

    cr = _num_col(feat, "lab_cr_last_8h")
    if raw_baseline_available and "baser_lab_cr" in feat.columns:
        base_cr = _num_col(feat, "baser_lab_cr")
        # Only fall back to baseline creatinine if it looks like umol/L.
        if base_cr.dropna().median() > 10.0:
            cr = cr.fillna(base_cr)
    scr_mgdl = cr / 88.4

    kappa = np.where(female == 1, 0.7, 0.9)
    alpha = np.where(female == 1, -0.241, -0.302)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        ratio = scr_mgdl / kappa
        egfr = (
            142.0
            * np.minimum(ratio, 1.0) ** alpha
            * np.maximum(ratio, 1.0) ** (-1.200)
            * (0.9938 ** age)
            * np.where(female == 1, 1.012, 1.0)
        )
    egfr = pd.Series(egfr, index=feat.index)
    valid_egfr = (
        scr_mgdl.notna()
        & (scr_mgdl > 0)
        & age.notna()
        & (age >= 18)
        & (age <= 120)
        & female.notna()
    )
    egfr = egfr.where(valid_egfr, np.nan)
    out["egfr_ckd_epi"] = egfr
    out["egfr_lt_30"] = _flag_from_condition(egfr < 30, egfr.notna())
    out["egfr_lt_60"] = _flag_from_condition(egfr < 60, egfr.notna())

    urea = _num_col(feat, "lab_urea_last_8h")
    out["bun_cr_ratio"] = _safe_div(urea, scr_mgdl)

    insulin_count = _num_col(feat, "insulin_admin_count_8h").fillna(0.0)
    inv_egfr = 60.0 / np.clip(egfr, 10.0, 120.0)
    out["insulin_x_inv_egfr"] = insulin_count * inv_egfr
    out.loc[insulin_count == 0, "insulin_x_inv_egfr"] = 0.0

    pulse = _num_col(feat, "vital_spulse_last_8h")
    sbp = _num_col(feat, "vital_sbpsystolic_last_8h")
    dbp = _num_col(feat, "vital_sbpdiastolic_last_8h")
    out["shock_index"] = _safe_div(pulse, sbp.where(sbp > 0))
    out["pulse_pressure"] = sbp - dbp

    alb = _num_col(feat, "lab_alb_last_8h")
    out["hypoalbuminemia"] = _flag_from_condition(alb < 35.0, alb.notna())
    agap = _num_col(feat, "lab_agap_last_8h")
    out["anion_gap_gt12"] = _flag_from_condition(agap > 12.0, agap.notna())
    return out


# ---------------------------------------------------------------------------
# Feature assembly
# ---------------------------------------------------------------------------


def build_feature_frame(
    split: str,
    ids: pd.Series,
    tables: Dict[str, pd.DataFrame],
    events: pd.DataFrame,
    raw_tables: Dict[str, Optional[pd.DataFrame]],
    demo_feat: pd.DataFrame,
    meds_cols_all: Sequence[str],
    key_med_cols: Sequence[str],
    drifted_vars: Set[str],
    use_raw_baseline: bool,
    baseline_scale: str,
) -> Tuple[pd.DataFrame, Dict[str, str], List[Dict[str, Any]]]:
    """Build one split's full M3 feature frame plus a column->block map."""
    parts: List[pd.DataFrame] = []
    blocks: Dict[str, str] = {}

    def add(frame: pd.DataFrame, block: str) -> None:
        frame = frame.copy()
        for c in frame.columns:
            blocks[c] = block
        parts.append(frame)

    # Demo / encounters (already aligned to ids).
    demo = demo_feat.reindex(ids).copy()
    add(demo, "demo")

    # Pre-processed baseline (M0).
    baseline_pre = tables.get("baseline", pd.DataFrame())
    if not baseline_pre.empty and "ENCOUNTER_NUM" in baseline_pre.columns:
        base_cols = [
            c
            for c in baseline_pre.columns
            if c not in {"ENCOUNTER_NUM", "PATIENT_DK"}
        ]
        bp = (
            baseline_pre[["ENCOUNTER_NUM"] + base_cols]
            .drop_duplicates(subset=["ENCOUNTER_NUM"])
            .set_index("ENCOUNTER_NUM")
            .reindex(ids)
            .apply(pd.to_numeric, errors="coerce")
        )
        bp.columns = [f"basep_{c}" for c in bp.columns]
        add(bp, "baseline_pre")
        # Filtered pre-processed baseline for M1 fallback (zero drift vars).
        keep_cols = [
            f"basep_{c}" for c in base_cols if c not in drifted_vars
        ]
        if keep_cols and not use_raw_baseline:
            fallback = bp[keep_cols].copy()
            fallback.columns = [
                "basem1_" + c[len("basep_") :] for c in fallback.columns
            ]
            add(fallback, "baseline_pre_m1")
    else:
        bp = pd.DataFrame(index=ids)

    # Raw baseline values (SI) for M1.
    baseline_audit: List[Dict[str, Any]] = []
    if use_raw_baseline:
        raw_b = raw_tables.get("baseline_values")
        if raw_b is not None and not raw_b.empty and "ENCOUNTER_NUM" in raw_b.columns:
            cleaned, baseline_audit = clean_baseline_wide(
                raw_b, f"{split}:baseline_raw", apply_bounds=True
            )
            if cleaned is not None and not cleaned.empty:
                br = cleaned.drop(
                    columns=[c for c in ("PATIENT_DK",) if c in cleaned.columns]
                )
                br = (
                    br.drop_duplicates(subset=["ENCOUNTER_NUM"])
                    .set_index("ENCOUNTER_NUM")
                    .reindex(ids)
                    .apply(pd.to_numeric, errors="coerce")
                )
                # Drop any drift-flagged raw baseline columns.
                drop = [c for c in br.columns if c in drifted_vars]
                br = br.drop(columns=drop, errors="ignore")
                br.columns = [f"baser_{c}" for c in br.columns]
                add(br, "baseline_raw")
                miss = br.isna().astype(float)
                miss.columns = [f"{c}_missing" for c in br.columns]
                add(miss, "baseline_raw")

    # Window-0 medications (all 232; stage selection prunes later).
    meds = tables.get("medications", pd.DataFrame())
    if not meds.empty and "ENCOUNTER_NUM" in meds.columns:
        md = (
            meds.drop_duplicates(subset=["ENCOUNTER_NUM"])
            .set_index("ENCOUNTER_NUM")
            .reindex(ids)
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
        )
        md = md.reindex(columns=list(meds_cols_all), fill_value=0.0)
        add(md, "meds")
    else:
        md = pd.DataFrame(index=ids)

    # Medication-derived flags.
    derived = pd.DataFrame(index=ids)
    for c in key_med_cols:
        derived[f"key_{c}"] = (
            (md[c] > 0).astype(float) if c in md.columns else 0.0
        )
    diabetes_cols = [c for c in md.columns if str(c).startswith("med_68_20")]
    if diabetes_cols:
        derived["n_diabetes_med_classes_8h"] = (
            (md[diabetes_cols] > 0).sum(axis=1).astype(float)
        )
    else:
        derived["n_diabetes_med_classes_8h"] = 0.0
    add(derived, "meds_derived")

    # 0–8 h glucose trajectories.
    glucose_parts: List[pd.DataFrame] = []
    for var, prefix in (("lab_glpoc", "glpoc"), ("lab_glur", "glur")):
        if var in drifted_vars:
            continue
        glucose_parts.append(glucose_block(events, ids, [var], prefix))
    if not any(v in drifted_vars for v in GLUCOSE_VARS):
        glucose_parts.append(glucose_block(events, ids, list(GLUCOSE_VARS), "gluc_any"))
    if glucose_parts:
        add(pd.concat(glucose_parts, axis=1), "glucose_ts")

    # Core SI labs.
    core_parts: List[pd.DataFrame] = []
    used_labs: List[str] = []
    for var in CORE_LABS:
        if var in drifted_vars:
            continue
        used_labs.append(var)
        core_parts.append(lab_block(events, ids, var))
    if core_parts:
        core = pd.concat(core_parts, axis=1)
        core["n_total_labs_8h"] = core[
            [f"{v}_count_8h" for v in used_labs]
        ].sum(axis=1)
        add(core, "core_labs_ts")

    # Vitals.
    vital_parts: List[pd.DataFrame] = []
    used_vitals: List[str] = []
    for var in VITALS:
        if var in drifted_vars:
            continue
        used_vitals.append(var)
        vital_parts.append(vital_block(events, ids, var))
    if vital_parts:
        vit = pd.concat(vital_parts, axis=1)
        vit["n_total_vitals_8h"] = vit[
            [f"{v}_count_8h" for v in used_vitals]
        ].sum(axis=1)
        add(vit, "vitals_ts")

    # Medication administration and clinical orders.
    add(
        medication_admin_block(raw_tables.get("medication_admin"), ids),
        "insulin_admin",
    )
    add(orders_block(raw_tables.get("clinical_orders"), ids), "orders")

    # Ratios need the assembled frame.
    interim = pd.concat(parts, axis=1)
    interim.index = ids
    add(ratio_block(interim, raw_baseline_available=use_raw_baseline), "ratios")

    feat = pd.concat(parts, axis=1)
    feat.index = ids
    feat = _dedupe_columns(feat)
    # Rebuild block map after dedupe.
    final_blocks: Dict[str, str] = {}
    for c in feat.columns:
        base = c.split("__dup")[0]
        final_blocks[c] = blocks.get(base, "unknown")
    feat = feat.apply(pd.to_numeric, errors="coerce")
    feat.insert(0, "ENCOUNTER_NUM", ids.astype("string").to_numpy())
    return feat, final_blocks, baseline_audit


# ---------------------------------------------------------------------------
# Winsorisation / model compatibility
# ---------------------------------------------------------------------------


def winsorize_pair(
    X_train: np.ndarray,
    X_valid: np.ndarray,
    lower: float = 0.005,
    upper: float = 0.995,
    min_n: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clip continuous columns to train-only [lower, upper] quantiles."""
    Xtr = np.array(X_train, dtype=float, copy=True)
    Xva = np.array(X_valid, dtype=float, copy=True)
    Xtr[~np.isfinite(Xtr)] = np.nan
    Xva[~np.isfinite(Xva)] = np.nan
    if Xtr.shape[1] == 0:
        return Xtr, Xva
    for j in range(Xtr.shape[1]):
        col = Xtr[:, j]
        col = col[np.isfinite(col)]
        if col.size < min_n or np.unique(col).size <= 10:
            continue
        lo, hi = np.quantile(col, [lower, upper])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            continue
        Xtr[:, j] = np.clip(Xtr[:, j], lo, hi)
        Xva[:, j] = np.clip(Xva[:, j], lo, hi)
    return Xtr, Xva


def make_logreg(C: float, penalty: str, seed: int, max_iter: int = 5000):
    """Create a LogisticRegression across old and new scikit-learn APIs.

    scikit-learn 1.10 replaced ``penalty``/``C`` with ``l1_ratio``/``alpha``.
    Older versions use ``penalty``/``C``.  Both are supported here.
    """
    params = inspect.signature(LogisticRegression).parameters
    if "alpha" in params and "l1_ratio" in params and "penalty" not in params:
        return LogisticRegression(
            alpha=1.0 / max(C, 1e-9),
            l1_ratio=1.0 if penalty == "l1" else 0.0,
            solver="liblinear",
            max_iter=max_iter,
            random_state=seed,
        )
    return LogisticRegression(
        C=C,
        penalty=penalty,
        solver="liblinear",
        max_iter=max_iter,
        random_state=seed,
    )


def make_hgb(
    n_train: int,
    max_depth: int = 3,
    min_samples_leaf: int = 30,
    learning_rate: float = 0.05,
    max_iter: int = 100,
    seed: int = 42,
) -> HistGradientBoostingClassifier:
    """HGB with small-data guard and signature filtering for old versions."""
    if n_train < 100:
        msl = max(5, min(min_samples_leaf, n_train // 10))
    else:
        msl = min_samples_leaf
    params: Dict[str, Any] = {
        "max_depth": max_depth,
        "min_samples_leaf": msl,
        "learning_rate": learning_rate,
        "max_iter": max_iter,
        "random_state": seed,
        "early_stopping": False,
    }
    sig = inspect.signature(HistGradientBoostingClassifier).parameters
    params = {k: v for k, v in params.items() if k in sig}
    return HistGradientBoostingClassifier(**params)


def _impute_scale(
    X_train: np.ndarray, X_valid: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    Xtr = np.array(X_train, dtype=float, copy=True)
    Xva = np.array(X_valid, dtype=float, copy=True)
    if Xtr.shape[1] == 0:
        return Xtr, Xva
    Xtr[~np.isfinite(Xtr)] = np.nan
    Xva[~np.isfinite(Xva)] = np.nan
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xva = np.where(np.isfinite(Xva), Xva, med)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (Xtr - mu) / sd, (Xva - mu) / sd


def fit_predict_lr(
    X_train: np.ndarray, y_train: np.ndarray, X_valid: np.ndarray, seed: int
) -> np.ndarray:
    Xtr, Xva = _impute_scale(X_train, X_valid)
    model = make_logreg(C=0.1, penalty="l2", seed=seed)
    model.fit(Xtr, y_train)
    return model.predict_proba(Xva)[:, 1]


def fit_l1_coef(
    X_train: np.ndarray, y_train: np.ndarray, seed: int
) -> np.ndarray:
    Xtr, _ = _impute_scale(X_train, X_train[:1])
    model = make_logreg(C=0.2, penalty="l1", seed=seed)
    model.fit(Xtr, y_train)
    return np.abs(model.coef_.ravel())


def fit_predict_hgb(
    X_train: np.ndarray, y_train: np.ndarray, X_valid: np.ndarray, seed: int
) -> np.ndarray:
    model = make_hgb(n_train=len(y_train), seed=seed)
    model.fit(X_train, y_train)
    return model.predict_proba(X_valid)[:, 1]


def make_cv(
    y: np.ndarray, groups: np.ndarray, n_splits: int = 5, seed: int = 42
):
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    n = len(y)
    if n < 6 or len(np.unique(y)) < 2:
        return None
    counts = np.bincount(y, minlength=2)
    counts = counts[counts > 0]
    if counts.size < 2:
        return None
    k = int(min(n_splits, counts.min(), len(np.unique(groups)), n))
    if k < 2:
        return None
    if StratifiedGroupKFold is not None:
        try:
            return StratifiedGroupKFold(
                n_splits=k, shuffle=True, random_state=seed
            )
        except TypeError:
            try:
                return StratifiedGroupKFold(n_splits=k)
            except Exception:
                pass
        except Exception:
            pass
    try:
        return GroupKFold(n_splits=k)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def expected_calibration_error(
    y: np.ndarray, p: np.ndarray, n_bins: int = 10
) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    if y.size == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not np.any(m):
            continue
        ece += float(m.mean()) * abs(float(y[m].mean()) - float(p[m].mean()))
    return ece


def binary_metrics(y: np.ndarray, p: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    mask = np.isfinite(y) & np.isfinite(p)
    y, p = y[mask], p[mask]
    out: Dict[str, float] = {
        "n": float(y.size),
        "positives": float(y.sum()) if y.size else float("nan"),
        "prevalence": float(y.mean()) if y.size else float("nan"),
        "auroc": float("nan"),
        "auprc": float("nan"),
        "brier": float("nan"),
        "ece": float("nan"),
    }
    if y.size == 0:
        return out
    if 0 < y.sum() < y.size:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    out["brier"] = float(brier_score_loss(y, p))
    out["ece"] = float(expected_calibration_error(y, p))
    return out


# ---------------------------------------------------------------------------
# PCA
# ---------------------------------------------------------------------------


def run_pca(
    train_features: pd.DataFrame,
    y_train: np.ndarray,
    blocks: Dict[str, str],
    out_dir: Path,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    # Choose one baseline representation (never both M0 pre-processed and M1
    # raw SI copies) to avoid duplicate scale versions in the PCA.
    if any(blocks.get(c) == "baseline_raw" for c in train_features.columns):
        baseline_block = "baseline_raw"
    elif any(blocks.get(c) == "baseline_pre_m1" for c in train_features.columns):
        baseline_block = "baseline_pre_m1"
    else:
        baseline_block = "baseline_pre"

    candidates = [
        c
        for c in train_features.columns
        if c != "ENCOUNTER_NUM"
        and blocks.get(c) in {
            "glucose_ts",
            "core_labs_ts",
            "vitals_ts",
            "ratios",
            "demo",
            baseline_block,
        }
        and pd.to_numeric(train_features[c], errors="coerce").nunique(dropna=True) > 2
        and pd.to_numeric(train_features[c], errors="coerce").notna().mean() >= 0.50
    ]
    # Keep the most interpretable continuous block: drop missing flags and
    # one-hot/demo dummies, retain age and clinical ratios.
    candidates = [
        c
        for c in candidates
        if not c.endswith("_missing_8h")
        and not c.endswith("_missing")
        and not c.endswith("_below_5_8h")
        and not c.endswith("_below_4_8h")
        and not c.startswith("has_")
        and not c.startswith("demo_")
        and c not in {"enc_pre_gim_icu"}
    ]
    candidates = candidates + [
        c for c in ("demo_age",) if c in train_features.columns
    ]
    candidates = list(dict.fromkeys(candidates))
    if len(candidates) < 2 or len(y_train) < 5:
        return pd.DataFrame(), pd.DataFrame(), {}

    X = train_features[candidates].to_numpy(dtype=float)
    X, _ = winsorize_pair(X, X[:1])
    X, _ = _impute_scale(X, X[:1])
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X - mu) / sd

    n_comp = int(min(15, Xs.shape[0] - 1, Xs.shape[1]))
    if n_comp < 1:
        return pd.DataFrame(), pd.DataFrame(), {}
    pca = PCA(n_components=n_comp, random_state=seed)
    scores = pca.fit_transform(Xs)
    evr = pca.explained_variance_ratio_

    # Scree plot.
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.bar(
        np.arange(1, n_comp + 1),
        evr * 100.0,
        color="#3b6ea5",
        alpha=0.85,
        label="Explained variance",
    )
    ax1.set_xlabel("Principal component")
    ax1.set_ylabel("Explained variance (%)")
    ax1.set_xticks(np.arange(1, n_comp + 1))
    ax2 = ax1.twinx()
    ax2.plot(
        np.arange(1, n_comp + 1),
        np.cumsum(evr) * 100.0,
        color="#c44e52",
        marker="o",
        label="Cumulative",
    )
    ax2.set_ylabel("Cumulative variance (%)")
    ax1.set_title("PCA scree — core 0–8 h continuous features (train only)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "pca_scree.png", dpi=150)
    plt.close(fig)

    # Loadings: top 5 positive and negative for PC1..PC10.
    loading_rows: List[Dict[str, Any]] = []
    n_pc_load = min(10, n_comp)
    for i in range(n_pc_load):
        comp = pca.components_[i]
        order = np.argsort(comp)
        neg = [j for j in order if comp[j] < 0][:5]
        pos = [j for j in order[::-1] if comp[j] > 0][:5]
        for direction, idxs in (("negative", neg), ("positive", pos)):
            for rank, j in enumerate(idxs, start=1):
                loading_rows.append(
                    {
                        "pc": f"PC{i + 1}",
                        "explained_variance_ratio": float(evr[i]),
                        "feature": candidates[j],
                        "loading": float(comp[j]),
                        "direction": direction,
                        "loading_rank": rank,
                    }
                )
    loadings = pd.DataFrame(loading_rows)
    loadings.to_csv(out_dir / "pca_loadings.csv", index=False)

    # Univariate AUROC of PC scores.
    pc_rows: List[Dict[str, Any]] = []
    for i in range(n_comp):
        s = scores[:, i]
        auc = float("nan")
        pval = float("nan")
        direction = ""
        if 0 < y_train.sum() < len(y_train):
            auc = float(roc_auc_score(y_train, s))
            direction = "+" if auc >= 0.5 else "-"
            try:
                pval = float(
                    stats.mannwhitneyu(
                        s[y_train == 1], s[y_train == 0], alternative="two-sided"
                    ).pvalue
                )
            except Exception:
                pval = float("nan")
        pc_rows.append(
            {
                "pc": f"PC{i + 1}",
                "explained_variance_ratio": float(evr[i]),
                "cumulative_variance_ratio": float(np.cumsum(evr)[i]),
                "auroc_hypo_72h": auc,
                "direction": direction,
                "mann_whitney_p": pval,
            }
        )
    pc_auroc = pd.DataFrame(pc_rows)
    pc_auroc.to_csv(out_dir / "pca_pc_auroc.csv", index=False)
    return loadings, pc_auroc, {
        "n_components": float(n_comp),
        "pc1_evr": float(evr[0]) if n_comp else float("nan"),
        "pc1_5_cum": float(np.cumsum(evr)[min(4, n_comp - 1)]) if n_comp else float("nan"),
        "pc1_auroc": float(pc_auroc.loc[0, "auroc_hypo_72h"]) if n_comp else float("nan"),
    }


# ---------------------------------------------------------------------------
# 4-method feature ranking
# ---------------------------------------------------------------------------


def rank_features(
    train_features: pd.DataFrame,
    y_train: np.ndarray,
    groups: np.ndarray,
    blocks: Dict[str, str],
    n_splits: int,
    seed: int,
) -> pd.DataFrame:
    feature_cols = [
        c for c in train_features.columns if c != "ENCOUNTER_NUM"
    ]
    X = train_features[feature_cols].to_numpy(dtype=float)
    X[~np.isfinite(X)] = np.nan
    n_features = X.shape[1]
    # Linear copies use train-only winsorisation; trees keep raw SI values.
    X_lin, _ = winsorize_pair(X, X[:1])

    # 1) Univariate AUROC + Mann-Whitney.
    aucs = np.full(n_features, np.nan)
    pvals = np.full(n_features, np.nan)
    for j in range(n_features):
        col = X[:, j]
        mask = np.isfinite(col)
        if mask.sum() < 5 or len(np.unique(col[mask])) < 2:
            continue
        yv = y_train[mask]
        xv = col[mask]
        if 0 < yv.sum() < yv.size:
            try:
                aucs[j] = float(roc_auc_score(yv, xv))
            except Exception:
                pass
            try:
                pvals[j] = float(
                    stats.mannwhitneyu(
                        xv[yv == 1], xv[yv == 0], alternative="two-sided"
                    ).pvalue
                )
            except Exception:
                pass
    strength = np.where(np.isfinite(aucs), np.maximum(aucs, 1.0 - aucs), 0.0)
    direction = np.where(np.isfinite(aucs), np.where(aucs >= 0.5, "+", "-"), "")

    # 2) Mutual information on median-imputed train data.
    mi = np.zeros(n_features, dtype=float)
    try:
        med = np.nanmedian(X, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        X_imp = np.where(np.isfinite(X), X, med)
        k = int(min(3, max(2, len(y_train) // 20)))
        try:
            mi = mutual_info_classif(
                X_imp,
                y_train,
                discrete_features=False,
                random_state=seed,
                n_neighbors=k,
            )
        except TypeError:  # very old sklearn without n_neighbors
            mi = mutual_info_classif(
                X_imp,
                y_train,
                discrete_features=False,
                random_state=seed,
            )
        mi = np.asarray(mi, dtype=float)
    except Exception:
        mi = np.zeros(n_features, dtype=float)

    # 3) L1 logistic regression, mean |coef| across StratifiedGroupKFold.
    l1 = np.zeros(n_features, dtype=float)
    cv = make_cv(y_train, groups, n_splits=n_splits, seed=seed)
    if cv is not None:
        coefs: List[np.ndarray] = []
        for tr_idx, _ in cv.split(X, y_train, groups):
            if len(np.unique(y_train[tr_idx])) < 2:
                continue
            try:
                coefs.append(fit_l1_coef(X_lin[tr_idx], y_train[tr_idx], seed))
            except Exception:
                continue
        if coefs:
            l1 = np.mean(np.vstack(coefs), axis=0)

    # 4) HGB permutation importance across StratifiedGroupKFold.
    perm = np.zeros(n_features, dtype=float)
    if cv is not None:
        imps: List[np.ndarray] = []
        for tr_idx, te_idx in cv.split(X, y_train, groups):
            if len(np.unique(y_train[tr_idx])) < 2:
                continue
            if len(np.unique(y_train[te_idx])) < 2:
                continue
            try:
                model = make_hgb(n_train=len(tr_idx), seed=seed)
                model.fit(X[tr_idx], y_train[tr_idx])
                r = permutation_importance(
                    model,
                    X[te_idx],
                    y_train[te_idx],
                    scoring="roc_auc",
                    n_repeats=3,
                    random_state=seed,
                    n_jobs=1,
                )
                imps.append(np.asarray(r.importances_mean, dtype=float))
            except Exception:
                continue
        if imps:
            perm = np.mean(np.vstack(imps), axis=0)

    df = pd.DataFrame(
        {
            "feature": feature_cols,
            "block": [blocks.get(c, "unknown") for c in feature_cols],
            "n_nonnull": np.isfinite(X).sum(axis=0),
            "univariate_auc": aucs,
            "univariate_direction": direction,
            "univariate_strength": strength,
            "mann_whitney_p": pvals,
            "mutual_info": mi,
            "l1_mean_abs_coef": l1,
            "hgb_perm_importance": perm,
        }
    )

    df["rank_univariate"] = stats.rankdata(-df["univariate_strength"], method="average")
    df["rank_mi"] = stats.rankdata(-df["mutual_info"], method="average")
    df["rank_l1"] = stats.rankdata(-df["l1_mean_abs_coef"], method="average")
    df["rank_hgb"] = stats.rankdata(-df["hgb_perm_importance"], method="average")
    df["consensus_score"] = df[
        ["rank_univariate", "rank_mi", "rank_l1", "rank_hgb"]
    ].mean(axis=1)
    # Ordinal rank after a stable sort gives an exact Top-25 Tier 1 even when
    # several features have tied consensus scores.
    df = df.sort_values("consensus_score", kind="mergesort").reset_index(drop=True)
    df["consensus_rank"] = np.arange(1, len(df) + 1, dtype=int)

    derived_blocks = {
        "glucose_ts",
        "core_labs_ts",
        "vitals_ts",
        "ratios",
        "insulin_admin",
        "orders",
        "meds_derived",
    }
    df["is_derived_or_ts"] = df["block"].isin(derived_blocks)
    tiers: List[str] = []
    for _, row in df.iterrows():
        if row["consensus_rank"] <= 25:
            tiers.append("Tier 1 (Core Top 25)")
        elif row["consensus_rank"] <= 75 or (
            row["is_derived_or_ts"] and row["univariate_strength"] >= 0.55
        ):
            tiers.append("Tier 2 (Strong Derived/TS)")
        else:
            tiers.append("Tier 3 (Low Signal / Prune)")
    df["tier"] = tiers
    return df


def plot_top25(ranking: pd.DataFrame, out_path: Path) -> None:
    top = ranking.head(25).iloc[::-1]
    if top.empty:
        return
    block_colors = {
        "demo": "#4c72b0",
        "baseline_pre": "#8c8c8c",
        "baseline_raw": "#937860",
        "meds": "#55a868",
        "meds_derived": "#2e7d32",
        "glucose_ts": "#c44e52",
        "core_labs_ts": "#8172b2",
        "vitals_ts": "#ccb974",
        "ratios": "#64b5cd",
        "insulin_admin": "#e07b39",
        "orders": "#7f7f7f",
    }
    colors = [block_colors.get(b, "#888888") for b in top["block"]]
    fig, ax = plt.subplots(figsize=(10, 8))
    y = np.arange(len(top))
    ax.barh(y, top["univariate_strength"], color=colors, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(top["feature"], fontsize=8)
    ax.axvline(0.5, color="black", lw=0.8, ls="--", alpha=0.6)
    ax.set_xlim(0.45, 1.0)
    ax.set_xlabel("Univariate AUROC strength (max(AUROC, 1-AUROC))")
    ax.set_title("Top 25 consensus features — train only")
    for i, (_, row) in enumerate(top.iterrows()):
        ax.text(
            min(row["univariate_strength"] + 0.005, 0.995),
            i,
            f"{row['univariate_direction']} {row['univariate_auc']:.2f}",
            va="center",
            fontsize=7,
        )
    handles = [
        plt.Line2D([0], [0], color=c, lw=6, label=b)
        for b, c in block_colors.items()
        if b in set(top["block"])
    ]
    ax.legend(handles=handles, fontsize=7, loc="lower right", title="Block")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Ablation benchmark
# ---------------------------------------------------------------------------


def stage_columns(
    blocks: Dict[str, str],
    meds_cols_all: Sequence[str],
    meds_cols_keep: Sequence[str],
    m1_baseline_block: str,
) -> Dict[str, List[str]]:
    all_cols = list(blocks.keys())
    meds_all = set(meds_cols_all)
    meds_keep = set(meds_cols_keep)

    def cols_for(stage: str) -> List[str]:
        if stage == "M0":
            allowed = {"demo", "baseline_pre"}
            return [
                c
                for c in all_cols
                if blocks[c] in allowed or (blocks[c] == "meds" and c in meds_all)
            ]
        if stage == "M1":
            allowed = {
                "demo",
                m1_baseline_block,
                "core_labs_ts",
                "vitals_ts",
                "meds_derived",
            }
            return [
                c
                for c in all_cols
                if blocks[c] in allowed or (blocks[c] == "meds" and c in meds_keep)
            ]
        if stage == "M2":
            allowed = {
                "demo",
                m1_baseline_block,
                "core_labs_ts",
                "vitals_ts",
                "meds_derived",
                "glucose_ts",
            }
            return [
                c
                for c in all_cols
                if blocks[c] in allowed or (blocks[c] == "meds" and c in meds_keep)
            ]
        allowed = {
            "demo",
            m1_baseline_block,
            "core_labs_ts",
            "vitals_ts",
            "meds_derived",
            "glucose_ts",
            "ratios",
            "insulin_admin",
            "orders",
        }
        return [
            c
            for c in all_cols
            if blocks[c] in allowed or (blocks[c] == "meds" and c in meds_keep)
        ]

    return {s: cols_for(s) for s in ("M0", "M1", "M2", "M3")}


def cv_oof_predictions(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    model_kind: str,
    n_splits: int,
    seed: int,
) -> np.ndarray:
    oof = np.full(len(y), np.nan, dtype=float)
    cv = make_cv(y, groups, n_splits=n_splits, seed=seed)
    if cv is None:
        return oof
    for tr_idx, te_idx in cv.split(X, y, groups):
        if len(np.unique(y[tr_idx])) < 2:
            continue
        try:
            if model_kind == "lr":
                p = fit_predict_lr(X[tr_idx], y[tr_idx], X[te_idx], seed)
            else:
                p = fit_predict_hgb(X[tr_idx], y[tr_idx], X[te_idx], seed)
            oof[te_idx] = p
        except Exception:
            continue
    return oof


def run_ablation(
    train_features: pd.DataFrame,
    valid_features: Optional[pd.DataFrame],
    train_labels: pd.DataFrame,
    valid_labels: Optional[pd.DataFrame],
    groups: np.ndarray,
    stage_cols: Dict[str, List[str]],
    n_splits: int,
    seed: int,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Optional[np.ndarray]]:
    y_train = train_labels["hypo_72h"].to_numpy(dtype=int)
    inc_train = (
        train_labels["hypo_at_admission"].fillna(0).to_numpy(dtype=int) == 0
    )
    y_valid: Optional[np.ndarray] = None
    inc_valid: Optional[np.ndarray] = None
    if valid_features is not None and valid_labels is not None and not valid_labels.empty:
        y_valid = valid_labels["hypo_72h"].to_numpy(dtype=int)
        inc_valid = (
            valid_labels["hypo_at_admission"].fillna(0).to_numpy(dtype=int) == 0
        )

    rows: List[Dict[str, Any]] = []
    valid_preds: Dict[str, np.ndarray] = {}

    for stage in ("M0", "M1", "M2", "M3"):
        cols = stage_cols.get(stage, [])
        if not cols:
            continue
        Xtr = train_features[cols].to_numpy(dtype=float)
        Xtr[~np.isfinite(Xtr)] = np.nan
        Xva = None
        if valid_features is not None:
            Xva = valid_features[cols].to_numpy(dtype=float)
            Xva[~np.isfinite(Xva)] = np.nan
        Xtr_lin, Xva_lin = winsorize_pair(
            Xtr, Xva if Xva is not None else Xtr[:1]
        )

        for model_kind in ("lr", "hgb"):
            if model_kind == "lr":
                oof = cv_oof_predictions(
                    Xtr_lin, y_train, groups, "lr", n_splits, seed
                )
                p_valid = (
                    fit_predict_lr(Xtr_lin, y_train, Xva_lin, seed)
                    if Xva_lin is not None
                    else None
                )
            else:
                oof = cv_oof_predictions(
                    Xtr, y_train, groups, "hgb", n_splits, seed
                )
                p_valid = (
                    fit_predict_hgb(Xtr, y_train, Xva, seed)
                    if Xva is not None
                    else None
                )

            m_oof = binary_metrics(y_train, oof)
            m_oof_inc = binary_metrics(y_train[inc_train], oof[inc_train])
            m_val = (
                binary_metrics(y_valid, p_valid)
                if y_valid is not None and p_valid is not None
                else {}
            )
            m_val_inc = (
                binary_metrics(y_valid[inc_valid], p_valid[inc_valid])
                if y_valid is not None
                and p_valid is not None
                and inc_valid is not None
                else {}
            )

            row: Dict[str, Any] = {
                "stage": STAGE_LABELS[stage],
                "model": MODEL_LABELS[model_kind],
                "n_features": len(cols),
                "n_train": int(len(y_train)),
                "n_valid": int(len(y_valid)) if y_valid is not None else 0,
                "prevalence_train_pct": 100.0 * float(y_train.mean()),
                "prevalence_valid_pct": (
                    100.0 * float(y_valid.mean()) if y_valid is not None else np.nan
                ),
                "cv_auroc_all": m_oof.get("auroc", np.nan),
                "cv_auprc_all": m_oof.get("auprc", np.nan),
                "cv_brier_all": m_oof.get("brier", np.nan),
                "cv_ece_all": m_oof.get("ece", np.nan),
                "cv_auroc_incident": m_oof_inc.get("auroc", np.nan),
                "cv_auprc_incident": m_oof_inc.get("auprc", np.nan),
                "valid_auroc_all": m_val.get("auroc", np.nan),
                "valid_auprc_all": m_val.get("auprc", np.nan),
                "valid_brier_all": m_val.get("brier", np.nan),
                "valid_ece_all": m_val.get("ece", np.nan),
                "valid_auroc_incident": m_val_inc.get("auroc", np.nan),
                "valid_auprc_incident": m_val_inc.get("auprc", np.nan),
                "valid_brier_incident": m_val_inc.get("brier", np.nan),
                "valid_ece_incident": m_val_inc.get("ece", np.nan),
            }
            row["cv_auroc_delta_all_minus_incident"] = (
                row["cv_auroc_all"] - row["cv_auroc_incident"]
            )
            row["valid_auroc_delta_all_minus_incident"] = (
                row["valid_auroc_all"] - row["valid_auroc_incident"]
            )
            rows.append(row)
            if p_valid is not None:
                valid_preds[f"{stage}|{model_kind}"] = np.asarray(p_valid)

    return pd.DataFrame(rows), valid_preds, y_valid


def plot_ablation(
    valid_preds: Dict[str, np.ndarray],
    y_valid: Optional[np.ndarray],
    out_path: Path,
) -> None:
    if y_valid is None or not valid_preds:
        return
    stage_colors = {
        "M0": "#4c72b0",
        "M1": "#dd8452",
        "M2": "#55a868",
        "M3": "#c44e52",
    }
    fig, (ax_roc, ax_cal) = plt.subplots(1, 2, figsize=(12, 5))
    ax_roc.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--", alpha=0.5)
    ax_cal.plot([0, 1], [0, 1], color="black", lw=0.8, ls="--", alpha=0.5)

    for key, p in valid_preds.items():
        stage, model_kind = key.split("|")
        color = stage_colors.get(stage, "#777777")
        ls = "-" if model_kind == "lr" else "--"
        marker = "o" if model_kind == "lr" else "s"
        label = f"{stage} {'LR' if model_kind == 'lr' else 'HGB'}"
        try:
            fpr, tpr, _ = roc_curve(y_valid, p)
            auc = roc_auc_score(y_valid, p)
            ax_roc.plot(
                fpr,
                tpr,
                color=color,
                ls=ls,
                lw=1.4,
                label=f"{label} AUC={auc:.3f}",
            )
        except Exception:
            pass

        # Manual reliability curve (8 bins).
        bins = np.linspace(0.0, 1.0, 9)
        idx = np.clip(np.digitize(p, bins[1:-1]), 0, 7)
        xs: List[float] = []
        ys: List[float] = []
        for b in range(8):
            m = idx == b
            if np.any(m):
                xs.append(float(p[m].mean()))
                ys.append(float(y_valid[m].mean()))
        if xs:
            ax_cal.plot(
                xs,
                ys,
                color=color,
                ls=ls,
                marker=marker,
                ms=4,
                lw=1.2,
                label=label,
            )

    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("Held-out validation ROC")
    ax_roc.legend(fontsize=6.5, loc="lower right")
    ax_roc.grid(alpha=0.2)

    ax_cal.set_xlabel("Predicted probability")
    ax_cal.set_ylabel("Observed event rate")
    ax_cal.set_title("Held-out validation calibration (8 bins)")
    ax_cal.legend(fontsize=6.5, loc="upper left")
    ax_cal.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def write_summary(
    out_dir: Path,
    cohort: pd.DataFrame,
    baseline_scale: str,
    baseline_stats: Dict[str, float],
    baseline_miss: pd.DataFrame,
    drift: pd.DataFrame,
    med_sparsity: pd.DataFrame,
    outliers: pd.DataFrame,
    feature_blocks: pd.DataFrame,
    pca_stats: Dict[str, float],
    pc_auroc: pd.DataFrame,
    ranking: pd.DataFrame,
    ablation: pd.DataFrame,
    order_names: pd.DataFrame,
    n_train_features: int,
    n_valid_features: int,
    m1_baseline_block: str,
) -> None:
    lines: List[str] = []
    lines.append("# HDN Track 1 — Diabetes 0–72 h Hypoglycemia: EDA & Benchmark")
    lines.append("")
    lines.append(
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  "
    )
    lines.append(
        "Scope: **train + valid only**. The `test/` split was never read, printed, "
        "or copied. No patient identifiers or raw rows appear in this report."
    )
    lines.append("")

    lines.append("## 1. Cohort & target sanity")
    lines.append("")
    lines.append(
        _md_table(
            cohort,
            [
                "split",
                "stays",
                "unique_patients",
                "stays_per_patient",
                "repeat_patient_rate_pct",
                "hypo_72h_positive",
                "hypo_72h_prevalence_pct",
                "hypo_at_admission_positive",
                "incident_post_8h_positive",
                "incident_prevalence_pct",
            ],
        )
    )
    lines.append("")
    lines.append(
        "Repeat-patient stays mean a random row split leaks the same patient "
        "across folds; all CV below therefore uses `StratifiedGroupKFold` grouped "
        "by `PATIENT_DK`."
    )
    lines.append("")

    lines.append("## 2. Baseline scale & missingness")
    lines.append("")
    lines.append(
        f"Raw `baseline_values.csv` scale verdict: **{baseline_scale}** "
        f"(columns with p99 <= 1: {baseline_stats.get('frac_columns_p99_le_1', float('nan')):.1%}; "
        f"values in [0,1]: {baseline_stats.get('frac_values_in_0_1', float('nan')):.1%}; "
        f"p01/p50/p99 = {baseline_stats.get('p01', float('nan')):.3g} / "
        f"{baseline_stats.get('p50', float('nan')):.3g} / "
        f"{baseline_stats.get('p99', float('nan')):.3g})."
    )
    lines.append("")
    if not baseline_miss.empty:
        summary = (
            baseline_miss.groupby(["split", "source"])["missing_pct"]
            .agg(["mean", "max", "count"])
            .reset_index()
            .rename(
                columns={
                    "mean": "mean_missing_pct",
                    "max": "max_missing_pct",
                    "count": "n_columns",
                }
            )
        )
        lines.append(_md_table(summary, ["split", "source", "n_columns", "mean_missing_pct", "max_missing_pct"]))
        lines.append("")
        top_miss = baseline_miss.sort_values("missing_pct", ascending=False).head(10)
        lines.append("Top missing baseline columns:")
        lines.append("")
        lines.append(_md_table(top_miss, ["split", "source", "column", "missing_pct"]))
        lines.append("")

    lines.append("## 3. Train→valid drift & medication sparsity")
    lines.append("")
    if not drift.empty and drift["flag_drift"].any():
        flagged = drift[drift["flag_drift"]].copy()
        lines.append(
            f"{len(flagged)} raw 0–8 h variables were flagged (valid presence >3× train, "
            "<1/3 of train, or valid count <5) and excluded from every model:"
        )
        lines.append("")
        lines.append(
            _md_table(
                flagged,
                [
                    "variable",
                    "train_count",
                    "train_presence_pct",
                    "valid_count",
                    "valid_presence_pct",
                    "valid_to_train_ratio",
                    "reason",
                ],
            )
        )
        lines.append("")
    else:
        lines.append("No raw 0–8 h variable met the drift rule.")
        lines.append("")
    if not med_sparsity.empty:
        kept = int(med_sparsity["kept"].sum())
        total = len(med_sparsity)
        lines.append(
            f"Medication sparsity: **{kept}/{total}** window-0 medication columns have "
            f">=20 positive train stays; the rest were pruned using a mask fitted on "
            f"train only."
        )
        lines.append("")

    lines.append("## 4. SI outlier cleaning")
    lines.append("")
    if not outliers.empty:
        agg = (
            outliers.groupby(["source", "variable"], as_index=False)[
                ["n_total", "n_removed"]
            ]
            .sum()
            .sort_values("n_removed", ascending=False)
        )
        agg = agg[agg["n_removed"] > 0].copy()
        agg["pct_removed"] = 100.0 * agg["n_removed"] / agg["n_total"].clip(lower=1)
        if not agg.empty:
            lines.append(
                f"Hard SI bounds set **{int(agg['n_removed'].sum()):,}** values to NaN "
                f"across **{len(agg)}** variable/source combinations. No stay was dropped."
            )
            lines.append("")
            lines.append(
                _md_table(
                    agg.head(15),
                    ["source", "variable", "n_total", "n_removed", "pct_removed"],
                )
            )
            lines.append("")
        else:
            lines.append("No values fell outside the hard SI bounds.")
            lines.append("")
        lines.append(
            "Linear/PCA copies use train-only [0.5%, 99.5%] winsorisation; tree "
            "copies keep the cleaned raw SI values."
        )
        lines.append("")

    lines.append("## 5. Engineered feature blocks")
    lines.append("")
    if not feature_blocks.empty:
        block_summary = (
            feature_blocks.groupby("block")
            .agg(n_features=("feature", "size"))
            .reset_index()
            .sort_values("n_features", ascending=False)
        )
        lines.append(_md_table(block_summary, ["block", "n_features"]))
        lines.append("")
    lines.append(
        f"Train feature matrix: **{n_train_features:,}** columns; valid: "
        f"**{n_valid_features:,}** columns (aligned to train). M1 baseline source: "
        f"`{m1_baseline_block}`."
    )
    lines.append("")
    lines.append(
        "Stage composition: M0 = pre-processed baseline + demographics/encounters + "
        "all 232 window-0 medications; M1 = cleaned raw SI baseline + missingness "
        "flags + core 0–8 h lab/vital aggregates + pruned medications + med flags; "
        "M2 = M1 + glucose trajectories; M3 = M2 + CKD-EPI/ratios + insulin "
        "administration + clinical orders."
    )
    lines.append(
        "CKD-EPI 2021 assumes `sex == 1` is male and `sex == 0` is female. Flip "
        "that mapping in `ratio_block` if the HDN data dictionary says otherwise."
    )
    lines.append("")

    lines.append("## 6. PCA / factor structure (train only)")
    lines.append("")
    if pca_stats:
        lines.append(
            f"PC1 explains **{pca_stats.get('pc1_evr', float('nan')):.1%}**; "
            f"PC1–5 explain **{pca_stats.get('pc1_5_cum', float('nan')):.1%}**. "
            f"PC1 univariate AUROC = **{pca_stats.get('pc1_auroc', float('nan')):.3f}**."
        )
        lines.append("")
    if not pc_auroc.empty:
        lines.append(
            _md_table(
                pc_auroc.head(10),
                ["pc", "explained_variance_ratio", "cumulative_variance_ratio", "auroc_hypo_72h", "direction", "mann_whitney_p"],
            )
        )
        lines.append("")

    lines.append("## 7. 4-method predictive ranking (train only)")
    lines.append("")
    if not ranking.empty:
        tier_counts = ranking["tier"].value_counts().reset_index()
        tier_counts.columns = ["tier", "n_features"]
        lines.append(_md_table(tier_counts, ["tier", "n_features"]))
        lines.append("")
        lines.append(
            "Ranking uses the M3 final-model candidate set; M0–M2 are ablation "
            "subsets, so their duplicate baseline/medication columns are not "
            "ranked twice. Methods: univariate AUROC + Mann–Whitney U, mutual "
            "information, L1 logistic regression (`C=0.2`, `liblinear`, 5-fold "
            "grouped), and HistGradientBoosting permutation importance (5-fold "
            "grouped). Consensus is the mean of the four ranks."
        )
        lines.append("")
        lines.append(
            _md_table(
                ranking.head(15),
                [
                    "feature",
                    "block",
                    "univariate_auc",
                    "univariate_direction",
                    "mutual_info",
                    "l1_mean_abs_coef",
                    "hgb_perm_importance",
                    "consensus_rank",
                    "tier",
                ],
            )
        )
        lines.append("")

    lines.append("## 8. Progressive ablation benchmark")
    lines.append("")
    if not ablation.empty:
        lines.append(
            _md_table(
                ablation,
                [
                    "stage",
                    "model",
                    "n_features",
                    "cv_auroc_all",
                    "cv_auprc_all",
                    "valid_auroc_all",
                    "valid_auprc_all",
                    "valid_brier_all",
                    "valid_ece_all",
                    "valid_auroc_incident",
                ],
            )
        )
        lines.append("")
        lines.append(
            "`cv_*` are out-of-fold predictions from 5-fold `StratifiedGroupKFold` "
            "grouped by `PATIENT_DK`; `valid_*` are held-out validation metrics. "
            "`*_incident` restricts to stays with `hypo_at_admission == 0`, i.e. "
            "true post-8 h incident hypoglycaemia."
        )
        lines.append("")

    lines.append("## 9. Leakage sanity check")
    lines.append("")
    if not ablation.empty:
        leak = ablation[
            [
                "stage",
                "model",
                "valid_auroc_all",
                "valid_auroc_incident",
                "valid_auroc_delta_all_minus_incident",
                "cv_auroc_all",
                "cv_auroc_incident",
                "cv_auroc_delta_all_minus_incident",
            ]
        ].copy()
        lines.append(_md_table(leak, list(leak.columns)))
        lines.append("")
        lines.append(
            "A large positive `all − incident` delta means part of the apparent "
            "performance comes from predicting hypoglycaemia that was already "
            "present at admission. The incident-only column is the honest "
            "prospective target."
        )
        lines.append("")

    if not order_names.empty:
        lines.append("## 10. Common clinical order names (train, >=20 occurrences)")
        lines.append("")
        lines.append(_md_table(order_names.head(15), ["order_name", "count"]))
        lines.append("")

    lines.append("## 11. Recommended next steps")
    lines.append("")
    lines.append(
        "1. Start with the M3 feature set and a grouped CV protocol; the M0→M3 "
        "delta shows how much signal comes from 0–8 h physiology versus the "
        "starter cohort."
    )
    lines.append(
        "2. Treat `valid_auroc_incident` as the primary model-selection metric, "
        "not `valid_auroc_all`."
    )
    lines.append(
        "3. Keep `StratifiedGroupKFold` on `PATIENT_DK` for every experiment; "
        "repeat-patient leakage is material."
    )
    lines.append(
        "4. Do not re-introduce the drift-flagged raw variables or the pruned "
        "medication columns; they are excluded for a reason."
    )
    lines.append(
        "5. Calibrate the final model (isotonic/Platt) because AUPRC and ECE "
        "matter more than AUROC at 2.5–2.7% prevalence."
    )
    lines.append("")
    lines.append("---")
    lines.append(
        "Zero-PHI note: this report contains only aggregate counts, percentages, "
        "quantiles, model metrics, feature names, and PCA loadings. It contains "
        "no `ENCOUNTER_NUM`, `PATIENT_DK`, raw rows, or single-patient values."
    )
    lines.append("")

    (out_dir / "eda_summary.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HDN Track 1 diabetes 0–72 h hypoglycemia EDA and benchmark"
    )
    p.add_argument(
        "--cohort-dir",
        default=str(Path.home() / "outputs" / "cohort"),
        help="Cohort directory containing train/ and valid/",
    )
    p.add_argument(
        "--raw-data-dir",
        default=str(Path.home() / "gcs" / "raw-data"),
        help="Raw data directory containing train/ and valid/",
    )
    p.add_argument(
        "--output-dir",
        default=str(Path.home() / "outputs" / "eda"),
        help="Output directory for zero-PHI artifacts",
    )
    p.add_argument("--n-splits", type=int, default=5, help="Grouped CV folds")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    cohort_dir = Path(args.cohort_dir).expanduser().resolve()
    raw_dir = Path(args.raw_data_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)
    n_splits = int(args.n_splits)

    section("HDN TRACK 1 — DIABETES 0–72 h HYPOGLYCEMIA — ZERO-PHI EDA")
    log(f"Cohort dir : {cohort_dir}")
    log(f"Raw dir    : {raw_dir}")
    log(f"Output dir : {out_dir}")
    log(f"Seed       : {seed} | CV folds: {n_splits}")
    log("Reading train and valid only. `test/` is never touched.")

    # ------------------------------------------------------------------
    # Load cohort tables.
    # ------------------------------------------------------------------
    tables_by_split: Dict[str, Dict[str, pd.DataFrame]] = {}
    for split in ("train", "valid"):
        tables_by_split[split] = load_cohort_split(cohort_dir, split)
    ids_by_split = {
        s: tables_by_split[s]["labels"]["ENCOUNTER_NUM"].reset_index(drop=True)
        for s in ("train", "valid")
    }

    cohort = cohort_audit(tables_by_split)
    cohort.to_csv(out_dir / "cohort_audit.csv", index=False)

    section("1. COHORT & TARGET SANITY")
    for _, r in cohort.iterrows():
        log(
            f"{r['split']:>5}: {int(r['stays']):,} stays | "
            f"{int(r['unique_patients']):,} patients | "
            f"repeat-patient {r['repeat_patient_rate_pct']:.1f}% | "
            f"hypo_72h {int(r['hypo_72h_positive']):,} "
            f"({r['hypo_72h_prevalence_pct']:.2f}%) | "
            f"at-admission {int(r['hypo_at_admission_positive']):,} | "
            f"post-8h incident {int(r['incident_post_8h_positive']):,} "
            f"({r['incident_prevalence_pct']:.2f}%)"
        )
    log("Grouped CV is mandatory: repeat patients would otherwise leak across folds.")

    # ------------------------------------------------------------------
    # Raw data presence + drift.
    # ------------------------------------------------------------------
    wanted_vars = set(SI_HARD_BOUNDS) | set(GLUCOSE_VARS) | {"lab_tni", "lab_alp"}
    presence: Dict[str, Dict[str, Set[str]]] = {"train": {}, "valid": {}}
    raw_by_split: Dict[str, Dict[str, Optional[pd.DataFrame]]] = {}

    section("2. RAW DATA LOAD & TRAIN→VALID DRIFT AUDIT")
    for split in ("train", "valid"):
        try:
            raw_by_split[split] = load_raw_split(
                raw_dir, split, wanted_vars, presence[split]
            )
            num = raw_by_split[split].get("numeric")
            log(
                f"{split:>5}: numeric 0–8 h rows kept = "
                f"{0 if num is None else len(num):,}; "
                f"raw baseline = {'yes' if raw_by_split[split].get('baseline_values') is not None else 'no'}; "
                f"med admin = {'yes' if raw_by_split[split].get('medication_admin') is not None else 'no'}; "
                f"orders = {'yes' if raw_by_split[split].get('clinical_orders') is not None else 'no'}"
            )
        except Exception as exc:
            log(f"  [warn] raw {split} load failed: {type(exc).__name__}: {exc}")
            raw_by_split[split] = {
                "numeric": None,
                "baseline_values": None,
                "medication_admin": None,
                "clinical_orders": None,
            }

    drift = drift_audit(tables_by_split, presence)
    if not drift.empty:
        drift.to_csv(out_dir / "drift_audit.csv", index=False)
        flagged = drift[drift["flag_drift"]]
        log(
            f"Drift audit: {len(flagged)} variable(s) flagged out of {len(drift)} "
            f"observed raw 0–8 h variables."
        )
        for _, r in flagged.head(20).iterrows():
            log(
                f"  - {r['variable']}: train {r['train_presence_pct']:.1f}% "
                f"vs valid {r['valid_presence_pct']:.1f}% "
                f"(ratio {r['valid_to_train_ratio']:.2f}; {r['reason']})"
            )
    else:
        log("Drift audit: no raw numeric presence data available.")
    drifted_vars = set(
        drift.loc[drift["flag_drift"], "variable"].tolist()
    ) if not drift.empty else set()
    drifted_vars |= FORCE_DROP_VARS
    log(
        f"Variables excluded from all models: {len(drifted_vars)} "
        f"(includes forced drop of diabetic_spocglucresult)."
    )

    # ------------------------------------------------------------------
    # Clean events.
    # ------------------------------------------------------------------
    cleaned_events: Dict[str, pd.DataFrame] = {}
    outlier_rows: List[Dict[str, Any]] = []
    for split in ("train", "valid"):
        cleaned, audit = clean_numeric_events(
            raw_by_split[split].get("numeric"), f"{split}:numeric_0_8h"
        )
        cleaned_events[split] = cleaned
        outlier_rows.extend(audit)
        log(
            f"{split:>5}: cleaned 0–8 h rows = {len(cleaned):,}; "
            f"outlier audit rows = {len(audit)}"
        )

    # ------------------------------------------------------------------
    # Baseline scale + missingness.
    # ------------------------------------------------------------------
    section("3. BASELINE SCALE & MISSINGNESS")
    raw_train_baseline = raw_by_split["train"].get("baseline_values")
    baseline_scale, baseline_stats = detect_baseline_scale(raw_train_baseline)
    use_raw_baseline = baseline_scale == "si" and raw_train_baseline is not None
    log(
        f"Raw baseline verdict: {baseline_scale} | "
        f"columns p99<=1: {baseline_stats.get('frac_columns_p99_le_1', float('nan')):.1%} | "
        f"values in [0,1]: {baseline_stats.get('frac_values_in_0_1', float('nan')):.1%} | "
        f"p01/p50/p99: {baseline_stats.get('p01', float('nan')):.3g}/"
        f"{baseline_stats.get('p50', float('nan')):.3g}/"
        f"{baseline_stats.get('p99', float('nan')):.3g}"
    )
    log(
        "M1 baseline source: "
        + ("raw SI values" if use_raw_baseline else "pre-processed baseline (raw is already [0,1] or missing)")
    )
    baseline_miss = baseline_missingness(tables_by_split, raw_by_split)
    if not baseline_miss.empty:
        baseline_miss.to_csv(out_dir / "baseline_missingness.csv", index=False)
        for (split, source), grp in baseline_miss.groupby(["split", "source"]):
            log(
                f"  {split:>5} {source:<24}: mean missing "
                f"{grp['missing_pct'].mean():.2f}% | max {grp['missing_pct'].max():.2f}% "
                f"| columns with any missing {int((grp['missing_pct'] > 0).sum())}/{len(grp)}"
            )

    # Baseline cleaning audit (for M1 raw baseline).
    for split in ("train", "valid"):
        rb = raw_by_split[split].get("baseline_values")
        if use_raw_baseline and rb is not None:
            _, audit = clean_baseline_wide(
                rb, f"{split}:baseline_raw", apply_bounds=True
            )
            outlier_rows.extend(audit)
    outliers = pd.DataFrame(outlier_rows)
    if not outliers.empty:
        outliers.to_csv(out_dir / "outlier_audit.csv", index=False)
        total_removed = int(outliers["n_removed"].sum())
        removed_vars = int(
            outliers.loc[outliers["n_removed"] > 0, "variable"].nunique()
        )
        log(
            f"Outlier audit: {total_removed:,} values set to NaN across "
            f"{removed_vars} variables; no stays dropped."
        )
    else:
        outliers = pd.DataFrame(
            columns=[
                "split",
                "source",
                "variable",
                "rule",
                "n_total",
                "n_removed",
                "pct_removed",
                "n_rescaled",
            ]
        )
        outliers.to_csv(out_dir / "outlier_audit.csv", index=False)

    # ------------------------------------------------------------------
    # Medication sparsity (fit on train only).
    # ------------------------------------------------------------------
    section("4. MEDICATION SPARSITY & PRUNING")
    meds_train = tables_by_split["train"].get("medications", pd.DataFrame())
    meds_cols_all: List[str] = []
    meds_cols_keep: List[str] = []
    med_sparsity = pd.DataFrame(columns=["column", "train_positive_count", "kept"])
    if not meds_train.empty and "ENCOUNTER_NUM" in meds_train.columns:
        meds_cols_all = [
            c
            for c in meds_train.columns
            if c not in {"ENCOUNTER_NUM", "PATIENT_DK"}
        ]
        pos_counts = (
            meds_train[meds_cols_all]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .gt(0)
            .sum()
        )
        med_sparsity = pd.DataFrame(
            {
                "column": meds_cols_all,
                "train_positive_count": [int(pos_counts[c]) for c in meds_cols_all],
            }
        )
        med_sparsity["kept"] = med_sparsity["train_positive_count"] >= 20
        meds_cols_keep = med_sparsity.loc[med_sparsity["kept"], "column"].tolist()
        med_sparsity.to_csv(out_dir / "medication_sparsity.csv", index=False)
        log(
            f"Medication columns: {len(meds_cols_all)} total -> "
            f"{len(meds_cols_keep)} kept (>=20 positive train stays)."
        )
    else:
        log("Medication window-0 table missing; med blocks will be empty.")

    # ------------------------------------------------------------------
    # Build features.
    # ------------------------------------------------------------------
    section("5. FEATURE ENGINEERING (0 <= time < 8.0)")
    demo_by_split, demo_blocks = build_demo_features(tables_by_split, ids_by_split)
    key_med_cols = [c for c in KEY_MED_COLS if c in meds_cols_all]
    m1_baseline_block = "baseline_raw" if use_raw_baseline else "baseline_pre_m1"

    features: Dict[str, pd.DataFrame] = {}
    blocks: Dict[str, str] = {}
    for split in ("train", "valid"):
        feat, blk, _ = build_feature_frame(
            split=split,
            ids=ids_by_split[split],
            tables=tables_by_split[split],
            events=cleaned_events[split],
            raw_tables=raw_by_split[split],
            demo_feat=demo_by_split[split],
            meds_cols_all=meds_cols_all,
            key_med_cols=key_med_cols,
            drifted_vars=drifted_vars,
            use_raw_baseline=use_raw_baseline,
            baseline_scale=baseline_scale,
        )
        features[split] = feat
        if split == "train":
            blocks = blk
        log(
            f"{split:>5}: {feat.shape[1] - 1:,} candidate features | "
            f"{feat.shape[0]:,} stays"
        )

    # Align valid to train columns.
    train_features = features["train"]
    valid_features = features["valid"].reindex(
        columns=train_features.columns, fill_value=np.nan
    )
    # Medication absence in valid is a true zero, not missing.
    med_like = [
        c
        for c in valid_features.columns
        if c.startswith("med_")
        or c.startswith("key_med_")
        or c == "n_diabetes_med_classes_8h"
    ]
    if med_like:
        valid_features[med_like] = valid_features[med_like].fillna(0.0)

    # Save feature matrices and convenience labels (no patient IDs).
    train_features.to_csv(out_dir / "train_features_clean.csv", index=False)
    valid_features.to_csv(out_dir / "valid_features_clean.csv", index=False)
    for split, feat in (("train", train_features), ("valid", valid_features)):
        labels = tables_by_split[split]["labels"][
            ["ENCOUNTER_NUM", "hypo_72h", "hypo_at_admission"]
        ].copy()
        labels.to_csv(out_dir / f"{split}_labels_clean.csv", index=False)

    feature_blocks = pd.DataFrame(
        {
            "feature": [c for c in train_features.columns if c != "ENCOUNTER_NUM"],
            "block": [blocks.get(c, "unknown") for c in train_features.columns if c != "ENCOUNTER_NUM"],
        }
    )
    feature_blocks.to_csv(out_dir / "feature_blocks.csv", index=False)

    log(
        f"Saved train_features_clean.csv ({train_features.shape[1] - 1:,} features) "
        f"and valid_features_clean.csv ({valid_features.shape[1] - 1:,} features)."
    )
    log(
        f"Feature blocks: {feature_blocks['block'].nunique()} | "
        f"glucose availability train = "
        f"{100.0 * train_features.get('has_glpoc_8h', pd.Series(dtype=float)).mean():.1f}%"
    )

    # Orders top names.
    order_names = order_name_counts(
        raw_by_split["train"].get("clinical_orders")
    )
    if not order_names.empty:
        order_names.to_csv(out_dir / "order_name_counts.csv", index=False)
        log("Top clinical order names (train, >=20 occurrences):")
        for _, r in order_names.head(10).iterrows():
            log(f"  - {str(r['order_name'])[:90]} ({int(r['count'])})")
    else:
        order_names = pd.DataFrame(columns=["order_name", "count"])
        order_names.to_csv(out_dir / "order_name_counts.csv", index=False)

    # Stage definitions are needed both for ranking (M3 is the final candidate
    # set) and for the ablation benchmark.
    stage_cols = stage_columns(
        blocks, meds_cols_all, meds_cols_keep, m1_baseline_block
    )

    # ------------------------------------------------------------------
    # PCA.
    # ------------------------------------------------------------------
    section("6. PCA / FACTOR STRUCTURE (TRAIN ONLY)")
    y_train = tables_by_split["train"]["labels"]["hypo_72h"].to_numpy(dtype=int)
    _pca_loadings, pc_auroc, pca_stats = run_pca(
        train_features, y_train, blocks, out_dir, seed
    )
    if pca_stats:
        log(
            f"PCA components: {int(pca_stats['n_components'])} | "
            f"PC1 EVR {pca_stats['pc1_evr']:.1%} | "
            f"PC1–5 cumulative {pca_stats['pc1_5_cum']:.1%} | "
            f"PC1 AUROC {pca_stats['pc1_auroc']:.3f}"
        )
    else:
        log("PCA skipped (too few continuous features or rows).")

    # ------------------------------------------------------------------
    # Feature ranking.
    # ------------------------------------------------------------------
    section("7. 4-METHOD PREDICTIVE POWER RANKING (TRAIN ONLY)")
    train_labels = tables_by_split["train"]["labels"]
    if "PATIENT_DK" in train_labels.columns:
        groups_train = train_labels["PATIENT_DK"].astype("string")
    else:
        groups_train = ids_by_split["train"].astype("string")
    groups_train = groups_train.fillna(
        pd.Series(ids_by_split["train"].to_numpy(), index=groups_train.index)
    ).to_numpy()
    rank_cols = stage_cols.get("M3", [])
    rank_frame = train_features[["ENCOUNTER_NUM"] + rank_cols]
    ranking = rank_features(
        rank_frame,
        y_train,
        groups_train,
        blocks,
        n_splits=n_splits,
        seed=seed,
    )
    ranking.to_csv(out_dir / "feature_power_ranking.csv", index=False)
    plot_top25(ranking, out_dir / "top25_features.png")
    tier_counts = ranking["tier"].value_counts()
    log(
        "Tiers: "
        + " | ".join(f"{k}={v}" for k, v in tier_counts.items())
    )
    log("Top 10 consensus features:")
    for _, r in ranking.head(10).iterrows():
        log(
            f"  {int(r['consensus_rank']):>3}. {r['feature']} "
            f"[{r['block']}] AUC={r['univariate_auc']:.3f}{r['univariate_direction']} "
            f"MI={r['mutual_info']:.4f} L1={r['l1_mean_abs_coef']:.4f} "
            f"perm={r['hgb_perm_importance']:.4f} -> {r['tier']}"
        )

    # ------------------------------------------------------------------
    # Ablation.
    # ------------------------------------------------------------------
    section("8. PROGRESSIVE 4-STAGE ABLATION (GROUPED CV + HELD-OUT VALID)")
    for s in ("M0", "M1", "M2", "M3"):
        log(f"  {STAGE_LABELS[s]}: {len(stage_cols[s])} features")

    ablation, valid_preds, y_valid = run_ablation(
        train_features=train_features,
        valid_features=valid_features,
        train_labels=tables_by_split["train"]["labels"],
        valid_labels=tables_by_split["valid"]["labels"],
        groups=groups_train,
        stage_cols=stage_cols,
        n_splits=n_splits,
        seed=seed,
    )
    ablation.to_csv(out_dir / "ablation_results.csv", index=False)
    plot_ablation(valid_preds, y_valid, out_dir / "ablation_roc_cal.png")

    log("")
    log(
        f"{'stage':<36} {'model':<22} {'n':>4} "
        f"{'CV AUC':>7} {'CV AUPRC':>9} {'VAL AUC':>8} "
        f"{'VAL AUPRC':>10} {'VAL Brier':>10} {'VAL ECE':>8} {'VAL INC AUC':>12}"
    )
    for _, r in ablation.iterrows():
        log(
            f"{r['stage']:<36} {r['model']:<22} {int(r['n_features']):>4} "
            f"{r['cv_auroc_all']:>7.3f} {r['cv_auprc_all']:>9.3f} "
            f"{r['valid_auroc_all']:>8.3f} {r['valid_auprc_all']:>10.3f} "
            f"{r['valid_brier_all']:>10.3f} {r['valid_ece_all']:>8.3f} "
            f"{r['valid_auroc_incident']:>12.3f}"
        )

    log("")
    log("Leakage sanity check (valid AUROC all vs incident-only):")
    for _, r in ablation.iterrows():
        log(
            f"  {r['stage']:<36} {r['model']:<22} "
            f"all={r['valid_auroc_all']:.3f} | incident={r['valid_auroc_incident']:.3f} "
            f"| delta={r['valid_auroc_delta_all_minus_incident']:+.3f}"
        )

    # ------------------------------------------------------------------
    # Summary + manifest.
    # ------------------------------------------------------------------
    write_summary(
        out_dir=out_dir,
        cohort=cohort,
        baseline_scale=baseline_scale,
        baseline_stats=baseline_stats,
        baseline_miss=baseline_miss,
        drift=drift,
        med_sparsity=med_sparsity,
        outliers=outliers,
        feature_blocks=feature_blocks,
        pca_stats=pca_stats,
        pc_auroc=pc_auroc,
        ranking=ranking,
        ablation=ablation,
        order_names=order_names,
        n_train_features=train_features.shape[1] - 1,
        n_valid_features=valid_features.shape[1] - 1,
        m1_baseline_block=m1_baseline_block,
    )

    artifacts = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "sklearn": __import__("sklearn").__version__,
        "args": {
            "cohort_dir": str(cohort_dir),
            "raw_data_dir": str(raw_dir),
            "output_dir": str(out_dir),
            "n_splits": n_splits,
            "seed": seed,
        },
        "cohort": cohort.to_dict(orient="records"),
        "n_train_features": int(train_features.shape[1] - 1),
        "n_valid_features": int(valid_features.shape[1] - 1),
        "drift_flagged": (
            drift.loc[drift["flag_drift"], "variable"].tolist()
            if not drift.empty
            else []
        ),
        "meds_kept": len(meds_cols_keep),
        "meds_total": len(meds_cols_all),
        "m1_baseline_block": m1_baseline_block,
        "artifacts": artifacts,
        "test_split_touched": False,
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )

    section("DONE — ZERO-PHI ARTIFACTS")
    log(f"Wrote {len(artifacts)} files to {out_dir}")
    for name in artifacts:
        log(f"  - {name}")
    log("")
    log(
        "Privacy: no ENCOUNTER_NUM, PATIENT_DK, raw rows, or single-patient "
        "values were printed. The test split was never touched."
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
        return 0
    except Exception as exc:
        print(f"[FATAL] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
