#!/usr/bin/env python3
"""Stage 1 CHAMPION v3 — Track 1 (Diabetes 0-72 h inpatient hypoglycemia).

The final Stage 1 pipeline for the Canada-India AI Hackathon: quantile/CDF
matched SI recovery (100% coverage), a deduplicated high-signal feature pool,
a 9-head super-hurdle with training-only sepsis/outcome auxiliary targets, a
Platt-only champion ensemble, the Friday 8:45 AM ``--score-test`` mode and
the native GlycoBridge ``stage1_model.json`` exporter.

Usage (HDN VM or laptop)::

    python scripts/stage1_v3/champion.py \
        --cohort-dir ~/outputs/cohort \
        --raw-data-dir ~/gcs/raw-data \
        --preproc-dir ~/gcs/pre-processed \
        --output-dir ~/outputs/stage1_champion [--score-test]

Privacy (zero-PHI, non-negotiable)
----------------------------------
* Default mode NEVER opens, reads or lists anything under ``test/``.
* ``--score-test`` (Friday submission only) reads test feature tables purely
  to score them; it never reads test labels (there are none) and prints only
  aggregate distribution statistics — zero encounter ids, zero rows.
* Identifiers (``ENCOUNTER_NUM`` / ``PATIENT_DK``) never enter feature
  matrices, artifacts or stdout.

Leakage discipline
------------------
* Every ``X`` feature lives strictly inside ``0 <= t < 8 h`` or at admission
  (``t = 0``).  Auxiliary 0-72 h targets (glucose, sepsis, outcome) are
  *training targets only* — never features, never used for test rows.
* Quantile SI mappers, one-hot vocabularies, imputation medians, winsor
  bounds, scalers, fold-local feature selections, blend weights, Platt
  calibration and conformal quantiles are fit on training rows only.

Only numpy / pandas / scipy / scikit-learn / matplotlib are required;
``xgboost`` / ``lightgbm`` / ``catboost`` are auto-detected accelerators.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler, SplineTransformer, StandardScaler

try:  # scikit-learn >= 1.0
    from sklearn.model_selection import StratifiedGroupKFold as SGKF
except Exception:  # pragma: no cover
    SGKF = None

try:
    import xgboost as _xgb
    _HAS_XGB = True
except Exception:
    _xgb = None
    _HAS_XGB = False

try:
    import lightgbm as _lgb
    _HAS_LGBM = True
except Exception:
    _lgb = None
    _HAS_LGBM = False

try:
    import catboost as _cat
    _HAS_CAT = True
except Exception:
    _cat = None
    _HAS_CAT = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
except Exception:
    pass

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW_HOURS = 8.0
AUX_WINDOW_HOURS = 72.0
EPS = 1e-9
SEED = 42
_P_MIN = 1e-6
_FLOOR_P = 0.99
_CONFORMAL_ALPHA = 0.10

SPLITS: Tuple[str, ...] = ("train", "valid")

GLUCOSE_VARS: Tuple[str, ...] = ("lab_glpoc", "lab_glur")
GLUCOSE_PAIRS: Tuple[Tuple[str, str], ...] = (("lab_glur", "glur"), ("lab_glpoc", "glpoc"))

CORE_LABS: Tuple[str, ...] = (
    "lab_cr", "lab_k", "lab_na", "lab_cl", "lab_co2", "lab_agap", "lab_alb",
    "lab_hgb", "lab_iwbcr", "lab_plt", "lab_rdw", "lab_urea", "lab_tni",
    "lab_vlact", "lab_mg", "lab_ca", "lab_po4",
)
EXTRA_LABS: Tuple[str, ...] = (
    "lab_neut", "lab_lymph", "lab_wbc", "lab_hct", "lab_ast", "lab_alt",
    "lab_tbil", "lab_rinr",
)
VITALS: Tuple[str, ...] = (
    "vital_spulse", "vital_sbpsystolic", "vital_sbpdiastolic",
    "vital_srespirations", "vital_so2saturation", "vital_stemperature",
)

# The 16 clinically-critical baseline columns targeted for 100% SI coverage
# (baseline-side names; lab_aneut/lab_alymp alias raw lab_neut/lab_lymph).
SI_TARGET_BASELINE_COLS: Tuple[str, ...] = (
    "lab_cr", "lab_urea", "lab_glur", "lab_alb", "lab_k", "lab_ca",
    "lab_tbil", "lab_rinr", "lab_hgb", "lab_iwbcr", "lab_aneut",
    "lab_alymp", "vital_spulse", "vital_sbpsystolic",
    "vital_stemperature", "vital_srespirations",
)
BASELINE_TO_RAW_ALIAS: Dict[str, str] = {"lab_aneut": "lab_neut", "lab_alymp": "lab_lymph"}

SI_HARD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "lab_glpoc": (0.10, 50.0), "lab_glur": (0.10, 80.0),
    "lab_cr": (10.0, 2500.0), "lab_na": (90.0, 200.0), "lab_k": (1.0, 10.0),
    "lab_cl": (50.0, 150.0), "lab_co2": (2.0, 60.0), "lab_agap": (0.0, 80.0),
    "lab_urea": (0.30, 150.0), "lab_alb": (5.0, 70.0), "lab_hgb": (20.0, 250.0),
    "lab_hct": (0.05, 0.75), "lab_plt": (1.0, 2000.0), "lab_iwbcr": (0.01, 30.0),
    "lab_rdw": (5.0, 50.0), "lab_hba1": (0.01, 0.30), "lab_tni": (0.0, 100.0),
    "lab_mg": (0.10, 10.0), "lab_ca": (0.30, 5.0), "lab_po4": (0.05, 10.0),
    "lab_ast": (0.0, 50000.0), "lab_alt": (0.0, 50000.0), "lab_tbil": (0.0, 2000.0),
    "lab_alp": (0.0, 10000.0), "lab_vlact": (0.10, 40.0), "lab_wbc": (0.05, 500.0),
    "lab_neut": (0.0, 1000.0), "lab_lymph": (0.0, 1000.0), "lab_rinr": (0.2, 20.0),
    "vital_spulse": (10.0, 300.0), "vital_sbpsystolic": (20.0, 300.0),
    "vital_sbpdiastolic": (5.0, 200.0), "vital_srespirations": (1.0, 80.0),
    "vital_so2saturation": (20.0, 100.0), "vital_stemperature": (20.0, 45.0),
}

# Raw variables that must never enter the model (drift / known-drifting assays).
FORCE_DROP_VARS: Set[str] = {"diabetic_spocglucresult", "lab_hba1", "lab_igab"}
_ID_COLUMNS: Set[str] = {"ENCOUNTER_NUM", "PATIENT_DK", "ENCOUNTER_NUM_x", "index"}

# Strict admission-time whitelist for the encounters table; everything
# discharge/outcome/diagnosis related is forbidden (belt and braces).
ENCOUNTER_SAFE_COLUMNS: Tuple[str, ...] = (
    "FROM_LOCATION_SERVICE", "FROM_UNIT", "FROM_SERVICE", "pre_gim_icu",
)
ENCOUNTER_FORBIDDEN_COLUMNS: Set[str] = {
    "ADT_DISCHARGE", "ICD10", "MRP_DIAGNOSIS", "post_gim_icu", "death",
    "palliative_transfer", "OUTCOME_TYPE", "OUTCOME_ALL", "gim_to_outcome",
    "ccc", "outcome_no_ccc", "time_to_event", "DISCHARGE_DISPOSITION",
    "DISCHARGE_TIME", "ADT_ADMIT",
}

# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

_LR_USES_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _logreg_kwargs(C: float, penalty: str = "l2", seed: int = SEED, max_iter: int = 4000) -> Dict[str, Any]:
    if _LR_USES_ALPHA:
        kw: Dict[str, Any] = {
            "alpha": 1.0 / max(float(C), 1e-9),
            "l1_ratio": 1.0 if penalty == "l1" else 0.0,
            "max_iter": int(max_iter),
            "random_state": seed,
        }
        if penalty == "l1":
            kw["solver"] = "saga"
        return kw
    return {
        "C": float(C), "penalty": penalty,
        "solver": "liblinear" if penalty == "l1" else "lbfgs",
        "max_iter": int(max_iter), "random_state": seed,
    }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=float), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _P_MIN, 1.0 - _P_MIN)
    return np.log(p / (1.0 - p))


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float).ravel()
    p = np.clip(np.asarray(p, dtype=float).ravel(), _P_MIN, 1.0 - _P_MIN)
    if len(y) == 0:
        return float("nan")
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        total += float(m.mean()) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(total)


def _safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).ravel()
    p = np.asarray(p, dtype=float).ravel()
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 2 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y[m], p[m]))


def _safe_auprc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).ravel()
    p = np.asarray(p, dtype=float).ravel()
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() < 2 or len(np.unique(y[m])) < 2:
        return float("nan")
    return float(average_precision_score(y[m], p[m]))


def compute_metrics(y_true: Any, prob: Any) -> Dict[str, float]:
    """Zero-PHI metric suite (auroc / auprc / brier / ece)."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(prob, dtype=float).ravel()
    keep = np.isfinite(y) & np.isfinite(p)
    y, p = y[keep], np.clip(p[keep], 0.0, 1.0)
    out = {"auroc": float("nan"), "auprc": float("nan"), "brier": float("nan"), "ece": float("nan")}
    if len(y) == 0:
        out["ece"] = float("nan")
        return out
    out["brier"] = float(np.mean((p - y) ** 2))
    out["ece"] = _ece(y, p)
    if len(np.unique(y)) == 2:
        out["auroc"] = _safe_auroc(y, p)
        out["auprc"] = _safe_auprc(y, p)
    return out


def _finalize_prob(p: Any, n: int, prior: float) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=float)
    arr = np.asarray(p, dtype=float).ravel() if p is not None else np.array([])
    if arr.size == 0 or arr.size != n:
        out = np.full(n, float(np.clip(prior, _P_MIN, 1.0 - _P_MIN)))
        k = min(n, arr.size)
        out[:k] = arr[:k]
        arr = out
    arr = np.where(np.isfinite(arr), arr, float(np.clip(prior, _P_MIN, 1.0 - _P_MIN)))
    return np.clip(arr, _P_MIN, 1.0 - _P_MIN)


def _median_stats(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(X, axis=0) if X.size else np.array([])
    return np.where(np.isfinite(med), med, 0.0)


def _impute(X: np.ndarray, med: np.ndarray) -> np.ndarray:
    X = np.array(X, dtype=float, copy=True)
    if X.ndim == 1:
        X = X.reshape(1, -1)
    if X.size == 0:
        return X
    bad = ~np.isfinite(X)
    if bad.any():
        if med.size == X.shape[1]:
            X[bad] = np.take(med, np.where(bad)[1])
        else:
            X[bad] = 0.0
    return X


def _winsor_bounds(X: np.ndarray, lo_q: float = 0.01, hi_q: float = 0.99) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    if X.size == 0:
        return np.array([]), np.array([])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lo = np.nanquantile(X, lo_q, axis=0)
        hi = np.nanquantile(X, hi_q, axis=0)
    return np.where(np.isfinite(lo), lo, -np.inf), np.where(np.isfinite(hi), hi, np.inf)


def _clip_cols(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.size == 0:
        return X
    if lo.size == X.shape[1] and hi.size == X.shape[1]:
        return np.clip(X, lo, hi)
    return X


def _rank_pct(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    v = np.nan_to_num(v, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    if v.size == 0:
        return v
    return stats.rankdata(v) / float(v.size)


def _json_safe(obj: Any, max_list: int = 400) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return [_json_safe(v, max_list) for v in obj.ravel()[:max_list]]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, max_list) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, max_list) for v in list(obj)[:max_list]]
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return _json_safe(obj.to_dict() if isinstance(obj, pd.DataFrame) else obj.tolist(), max_list)
    return str(obj)


def _fmt(v: Any, digits: int = 3) -> str:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "n/a"
    return f"{f:.{digits}f}" if np.isfinite(f) else "n/a"


# ---------------------------------------------------------------------------
# Table loading (chunked, presence-aware)
# ---------------------------------------------------------------------------


def _norm_id(series: pd.Series) -> pd.Series:
    s = series.astype("string").str.strip()
    s = s.str.replace(r"\.0+$", "", regex=True)
    return s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def read_table(path: Path) -> Optional[pd.DataFrame]:
    if not Path(path).exists():
        return None
    df = pd.read_csv(path, dtype={"ENCOUNTER_NUM": "string", "PATIENT_DK": "string"}, low_memory=False)
    df = _strip_columns(df)
    for col in ("ENCOUNTER_NUM", "PATIENT_DK"):
        if col in df.columns:
            df[col] = _norm_id(df[col])
    return df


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


def _num_col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _flag_from_condition(cond: pd.Series, valid: pd.Series) -> pd.Series:
    out = cond.astype(float)
    out[~valid] = np.nan
    return out


def _sex_to_numeric(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() >= 0.8:
        return num
    txt = s.astype("string").str.strip().str.upper()
    return txt.map({"M": 1.0, "MALE": 1.0, "1": 1.0, "F": 0.0, "FEMALE": 0.0, "0": 0.0})


def _wanted_vars() -> Set[str]:
    return (
        set(GLUCOSE_VARS) | set(CORE_LABS) | set(VITALS) | set(EXTRA_LABS)
        | set(SI_HARD_BOUNDS) | {BASELINE_TO_RAW_ALIAS.get(c, c) for c in SI_TARGET_BASELINE_COLS}
    )


def _read_numeric_chunks(
    path: Path,
    wanted_vars: Set[str],
    presence: Dict[str, Set[str]],
    t_min: float = 0.0,
    t_max: float = WINDOW_HOURS,
) -> Optional[pd.DataFrame]:
    """Stream a long numeric table in 500k-row chunks, keeping [t_min, t_max) rows."""
    if not path.exists():
        return None
    head = _strip_columns(pd.read_csv(path, nrows=0))
    required = ["ENCOUNTER_NUM", "variable", "time", "numeric_value"]
    usecols = required if all(c in head.columns for c in required) else None
    if usecols is None:
        return None
    kept: List[pd.DataFrame] = []
    reader = pd.read_csv(path, usecols=usecols, dtype={"ENCOUNTER_NUM": "string"},
                         chunksize=500_000, low_memory=False)
    for chunk in reader:
        chunk = _strip_columns(chunk)
        chunk["ENCOUNTER_NUM"] = _norm_id(chunk["ENCOUNTER_NUM"])
        chunk["variable"] = chunk["variable"].astype("string").str.strip()
        chunk["time"] = pd.to_numeric(chunk["time"], errors="coerce")
        chunk["numeric_value"] = pd.to_numeric(chunk["numeric_value"], errors="coerce")
        chunk = chunk[chunk["time"].notna() & (chunk["time"] >= t_min) & (chunk["time"] < t_max)]
        if chunk.empty:
            continue
        for var, grp in chunk.groupby("variable", sort=False):
            if pd.isna(var):
                continue
            presence.setdefault(str(var), set()).update(grp["ENCOUNTER_NUM"].dropna().tolist())
        sub = chunk[chunk["variable"].isin(wanted_vars)]
        if not sub.empty:
            kept.append(sub[["ENCOUNTER_NUM", "variable", "time", "numeric_value"]])
    if not kept:
        return pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    return pd.concat(kept, ignore_index=True)


def clean_numeric_events(events: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Apply hard SI bounds + SBP<=DBP checks to long 0-8 h events."""
    empty = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    if events is None or events.empty:
        return empty
    df = events.copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["numeric_value"] = pd.to_numeric(df["numeric_value"], errors="coerce")
    df = df[df["time"].notna() & (df["time"] >= 0.0) & (df["time"] < WINDOW_HOURS)
            & df["numeric_value"].notna()].copy()
    if df.empty:
        return empty
    lo_map = {k: v[0] for k, v in SI_HARD_BOUNDS.items()}
    hi_map = {k: v[1] for k, v in SI_HARD_BOUNDS.items()}
    df["_lo"] = df["variable"].map(lo_map)
    df["_hi"] = df["variable"].map(hi_map)
    has_bound = df["_lo"].notna() & df["_hi"].notna()
    bad = has_bound & ((df["numeric_value"] < df["_lo"]) | (df["numeric_value"] > df["_hi"]))
    df.loc[bad, "numeric_value"] = np.nan
    sbp = df[df["variable"] == "vital_sbpsystolic"][["ENCOUNTER_NUM", "time", "numeric_value"]].rename(
        columns={"numeric_value": "sbp"})
    dbp = df[df["variable"] == "vital_sbpdiastolic"][["ENCOUNTER_NUM", "time", "numeric_value"]].rename(
        columns={"numeric_value": "dbp"})
    if not sbp.empty and not dbp.empty:
        pair = sbp.merge(dbp, on=["ENCOUNTER_NUM", "time"], how="inner")
        bad_pair = pair[pair["sbp"] <= pair["dbp"]]
        if not bad_pair.empty:
            bad_keys = set(bad_pair["ENCOUNTER_NUM"].astype(str) + "|" + bad_pair["time"].round(6).astype(str))
            df["_key"] = df["ENCOUNTER_NUM"].astype(str) + "|" + df["time"].round(6).astype(str)
            mask = (df["variable"] == "vital_sbpsystolic") & df["_key"].isin(bad_keys)
            df.loc[mask, "numeric_value"] = np.nan
            df = df.drop(columns=["_key"])
    df = df.drop(columns=["_lo", "_hi"])
    df = df[df["numeric_value"].notna()].copy()
    return df if not df.empty else empty


def compute_drift_drops(presence_by_split: Dict[str, Dict[str, Any]], n_by_split: Dict[str, int]) -> Set[str]:
    """Forced drift vars + raw variables whose valid/train presence differs >3x."""
    drops: Set[str] = set(FORCE_DROP_VARS)
    n_train = max(int(n_by_split.get("train", 0)), 1)
    n_valid = max(int(n_by_split.get("valid", 0)), 1)
    tiny = n_train < 300
    min_valid = 5 if not tiny else max(2, int(round(0.05 * n_valid)))
    train_p = presence_by_split.get("train", {})
    valid_p = presence_by_split.get("valid", {})
    for var in set(train_p) | set(valid_p):
        tr, va = int(train_p.get(var, 0)), int(valid_p.get(var, 0))
        if tr == 0 and va == 0:
            continue
        if tr >= 20:
            ratio = ((va / n_valid) + EPS) / ((tr / n_train) + EPS)
            if ratio > 3.0 or ratio < (1.0 / 3.0) or va < min_valid:
                drops.add(var)
        elif va >= 20 and tr < min_valid:
            drops.add(var)
    return drops


def detect_baseline_scale(df: Optional[pd.DataFrame]) -> str:
    """Decide whether a baseline table is SI units or already [0,1] scaled."""
    if df is None or df.empty:
        return "unknown"
    cols = [c for c in df.columns if c not in {"ENCOUNTER_NUM", "PATIENT_DK"}]
    if not cols:
        return "unknown"
    vals = df[cols].apply(pd.to_numeric, errors="coerce")
    flat_parts, n_cols, n_p99_le_1 = [], 0, 0
    for c in cols:
        v = vals[c].dropna().to_numpy(dtype=float)
        if v.size == 0:
            continue
        n_cols += 1
        flat_parts.append(v)
        if np.nanmin(v) >= 0 and np.nanpercentile(v, 99) <= 1.0:
            n_p99_le_1 += 1
    if n_cols == 0 or not flat_parts:
        return "unknown"
    flat = np.concatenate(flat_parts)
    if (n_p99_le_1 / n_cols) >= 0.90 or float(np.mean((flat >= 0) & (flat <= 1))) >= 0.98:
        return "normalized"
    return "si"


# ---------------------------------------------------------------------------
# Empirical quantile/CDF SI recovery (train-fitted, ~100% coverage)
# ---------------------------------------------------------------------------

_QUANTILE_GRID: np.ndarray = np.array(
    [0.01, 0.05] + [round(0.05 * k, 2) for k in range(2, 20)] + [0.99]
)


def _per_stay_stat(events: pd.DataFrame, var: str, stat: str) -> pd.Series:
    sub = events[events["variable"] == var].dropna(subset=["ENCOUNTER_NUM", "numeric_value"])
    if sub.empty:
        return pd.Series(dtype=float)
    if stat == "mean":
        return sub.groupby("ENCOUNTER_NUM")["numeric_value"].mean()
    s = sub.sort_values(["ENCOUNTER_NUM", "time"], kind="stable")
    return s.groupby("ENCOUNTER_NUM")["numeric_value"].first()


def fit_quantile_si_mappers(
    baseline_train: Optional[pd.DataFrame],
    events_train: pd.DataFrame,
    baseline_scale: str,
    min_pairs: int = 10,
) -> Dict[str, Dict[str, Any]]:
    """Empirical quantile/CDF matching from [0,1] baseline to raw SI units.

    For every baseline column that exists in the raw 0-8 h numeric events
    (through :data:`BASELINE_TO_RAW_ALIAS`), the empirical quantiles of the
    *train* baseline column are mapped monotonically (``np.interp``) onto the
    empirical quantiles of the train raw SI values.  Both per-stay *mean* and
    *first* statistics are tried; the one whose mapped baseline correlates
    better (Spearman) with the observed raw SI wins.  Train split only.
    """
    mappers: Dict[str, Dict[str, Any]] = {}
    if baseline_train is None or baseline_train.empty or "ENCOUNTER_NUM" not in baseline_train.columns:
        return mappers
    if events_train is None or events_train.empty:
        return mappers
    base = (
        baseline_train.drop(columns=[c for c in ("PATIENT_DK",) if c in baseline_train.columns])
        .drop_duplicates(subset=["ENCOUNTER_NUM"])
        .set_index("ENCOUNTER_NUM")
        .apply(pd.to_numeric, errors="coerce")
    )
    for col in base.columns:
        if col in _ID_COLUMNS or col in FORCE_DROP_VARS:
            continue
        raw_var = BASELINE_TO_RAW_ALIAS.get(col, col)
        if raw_var in FORCE_DROP_VARS:
            continue
        best: Optional[Dict[str, Any]] = None
        for stat in ("mean", "first"):
            raw_si = _per_stay_stat(events_train, raw_var, stat)
            if raw_si.empty:
                continue
            joined = pd.concat([base[col].rename("norm"), raw_si.rename("si")], axis=1, join="inner").dropna()
            if len(joined) < min_pairs:
                continue
            x = joined["norm"].to_numpy(dtype=float)
            y = joined["si"].to_numpy(dtype=float)
            base_qs = np.quantile(x, _QUANTILE_GRID)
            si_qs = np.quantile(y, _QUANTILE_GRID)
            base_qs = np.maximum.accumulate(base_qs)
            si_qs = np.maximum.accumulate(si_qs)
            if base_qs[-1] <= base_qs[0]:  # degenerate baseline column
                continue
            mapped = np.interp(x, base_qs, si_qs)
            rho = float(stats.spearmanr(mapped, y).correlation) if len(x) >= 3 else 0.0
            if not np.isfinite(rho):
                rho = 0.0
            if best is None or rho > best["spearman"]:
                best = {
                    "raw_variable": raw_var, "stat": stat, "spearman": rho,
                    "n_pairs": int(len(x)), "baseline_quantiles": base_qs.tolist(),
                    "si_quantiles": si_qs.tolist(),
                }
        if best is not None:
            mappers[col] = best
    return mappers


def apply_quantile_si_mapper(values: pd.Series, mapper: Dict[str, Any]) -> pd.Series:
    """Map [0,1]-scaled baseline values through the empirical quantile CDF."""
    base_qs = np.asarray(mapper["baseline_quantiles"], dtype=float)
    si_qs = np.asarray(mapper["si_quantiles"], dtype=float)
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    out = np.interp(x, base_qs, si_qs)
    return pd.Series(out, index=values.index, dtype=float)


def _si_clean(series: pd.Series, col: str) -> pd.Series:
    if col in SI_HARD_BOUNDS:
        lo, hi = SI_HARD_BOUNDS[col]
        return series.where(series.notna() & (series >= lo) & (series <= hi), np.nan)
    return series


def si_base_block(
    cohort_base: Optional[pd.DataFrame],
    quantile_mappers: Dict[str, Dict[str, Any]],
    ids: pd.Series,
    drifted: Set[str],
    baseline_scale: str,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, pd.Series]]:
    """``si_base_*`` features in real Canadian SI units (~100% coverage)."""
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    blocks: Dict[str, str] = {}
    si_lookup: Dict[str, pd.Series] = {}
    if cohort_base is None or cohort_base.empty or "ENCOUNTER_NUM" not in cohort_base.columns:
        return out, blocks, si_lookup
    base = (
        cohort_base.drop(columns=[c for c in ("PATIENT_DK",) if c in cohort_base.columns])
        .drop_duplicates(subset=["ENCOUNTER_NUM"])
        .set_index("ENCOUNTER_NUM")
        .reindex(ids)
        .apply(pd.to_numeric, errors="coerce")
    )
    for col in base.columns:
        if col in _ID_COLUMNS or col in drifted or col in FORCE_DROP_VARS:
            continue
        v = base[col]
        if baseline_scale == "si":
            si = v
        elif col in quantile_mappers:
            si = apply_quantile_si_mapper(v, quantile_mappers[col])
        else:
            out[f"basep_{col}"] = v
            blocks[f"basep_{col}"] = "baseline_pre"
            continue
        si = _si_clean(si, BASELINE_TO_RAW_ALIAS.get(col, col))
        out[f"si_base_{col}"] = si
        blocks[f"si_base_{col}"] = "baseline_si"
        si_lookup[col] = si.copy()
    return out, blocks, si_lookup


# ---------------------------------------------------------------------------
# One-hot helpers (train-fitted vocabularies)
# ---------------------------------------------------------------------------


def _one_hot_pair(
    train_s: pd.Series, other_s: pd.Series, prefix: str, min_count: int = 20, max_cats: int = 8,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Train-fitted one-hot with a capped category list (rest -> 'other')."""
    tr = train_s.astype("string").fillna("__missing__")
    oth = other_s.astype("string").fillna("__missing__")
    vc = tr.value_counts(dropna=False)
    keep = set(vc[vc >= min_count].index.tolist())
    keep.add("other")
    tr = tr.where(tr.isin(keep), "other")
    oth = oth.where(oth.isin(keep), "other")

    # Cap the number of columns: top (max_cats - 1) train categories + other.
    top = [c for c in vc.index.tolist() if c != "other" and c in keep][: max_cats - 1]
    cats = top + ["other"]
    tr = tr.where(tr.isin(cats), "other")
    oth = oth.where(oth.isin(cats), "other")

    tr_d = pd.get_dummies(tr, prefix=prefix, dtype=float)
    oth_d = pd.get_dummies(oth, prefix=prefix, dtype=float)
    if f"{prefix}_other" not in tr_d.columns:
        tr_d[f"{prefix}_other"] = 0.0
    if f"{prefix}_other" not in oth_d.columns:
        oth_d[f"{prefix}_other"] = 0.0
    oth_d = oth_d.reindex(columns=tr_d.columns, fill_value=0.0)
    return tr_d, oth_d


# ---------------------------------------------------------------------------
# 0-8 h glucose trajectory blocks
# ---------------------------------------------------------------------------


def _exp_weighted_last(times: np.ndarray, vals: np.ndarray) -> float:
    if len(times) == 0:
        return float("nan")
    order = np.argsort(times, kind="stable")
    t = np.asarray(times, dtype=float)[order]
    v = np.asarray(vals, dtype=float)[order]
    span = max(t[-1] - t[0], 0.0)
    if span <= 0.0:
        return float(v[-1])
    decay = np.exp(-np.log(2.0) * (t[-1] - t) / 3.0)
    denom = float(decay.sum())
    if denom <= 0.0:
        return float(v[-1])
    return float((decay * v).sum() / denom)


_FULL_GLUCOSE_STATS = ("min", "max", "last", "first", "mean", "std", "count",
                      "slope", "time_of_min_hr", "exp_weighted_last")
_REDUCED_GLUCOSE_STATS = ("min", "last", "count")


def glucose_block(
    events: pd.DataFrame, ids: pd.Series, variables: Sequence[str], prefix: str,
    stats: Sequence[str] = _FULL_GLUCOSE_STATS,
) -> pd.DataFrame:
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    for stat in stats:
        out[f"{prefix}_{stat}_8h"] = np.nan
    out[f"{prefix}_count_8h"] = 0.0

    sub = events[events["variable"].isin(list(variables))].copy()
    sub = sub.dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    sub = sub.sort_values(["ENCOUNTER_NUM", "time"], kind="stable")
    if sub.empty:
        out[f"has_{prefix}_8h"] = 0.0
        return out
    g = sub.groupby("ENCOUNTER_NUM", sort=False)
    for stat in stats:
        if stat in ("min", "max", "last", "first", "mean", "std", "count"):
            out[f"{prefix}_{stat}_8h"] = getattr(g["numeric_value"], stat)()
    if "slope" in stats:
        with np.errstate(invalid="ignore", divide="ignore"):
            mt = g["time"].mean()
            mv = g["numeric_value"].mean()
            sub["_dt"] = sub["time"] - sub["ENCOUNTER_NUM"].map(mt)
            sub["_dv"] = sub["numeric_value"] - sub["ENCOUNTER_NUM"].map(mv)
            num = (sub["_dt"] * sub["_dv"]).groupby(sub["ENCOUNTER_NUM"]).sum()
            den = (sub["_dt"] ** 2).groupby(sub["ENCOUNTER_NUM"]).sum()
            out[f"{prefix}_slope_8h"] = num / den.replace(0, np.nan)
    if "exp_weighted_last" in stats:
        out[f"{prefix}_exp_weighted_last_8h"] = g.apply(
            lambda d: _exp_weighted_last(d["time"].to_numpy(), d["numeric_value"].to_numpy())
        )
    if "time_of_min_hr" in stats:
        out[f"{prefix}_time_of_min_hr_8h"] = g.apply(
            lambda d: float(d.loc[d["numeric_value"].idxmin(), "time"])
        )
    out[f"{prefix}_count_8h"] = out[f"{prefix}_count_8h"].fillna(0.0)
    out[f"has_{prefix}_8h"] = (out[f"{prefix}_count_8h"] > 0).astype(float)
    return out


def glucose_cross_block(events: pd.DataFrame, ids: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    for var, tag in GLUCOSE_PAIRS:
        for thr in (4.0, 5.0, 6.0):
            out[f"{tag}_below_{int(thr)}_8h"] = 0.0
    sub = events[events["variable"].isin([v for v, _ in GLUCOSE_PAIRS])].copy()
    sub = sub.dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    sub = sub.sort_values(["ENCOUNTER_NUM", "time"], kind="stable")
    if not sub.empty:
        for var, tag in GLUCOSE_PAIRS:
            vsub = sub[sub["variable"] == var]
            for thr in (4.0, 5.0, 6.0):
                out[f"{tag}_below_{int(thr)}_8h"] = (
                    (vsub["numeric_value"] < thr).groupby(vsub["ENCOUNTER_NUM"]).max()
                    .astype(float).reindex(ids).fillna(0.0)
                )
    any_min = sub.groupby("ENCOUNTER_NUM")["numeric_value"].min().reindex(ids)
    out["gluc_any_min_8h"] = any_min
    out["gluc_any_below_4_8h"] = _flag_from_condition(any_min < 4.0, any_min.notna())
    out["gluc_any_below_5_8h"] = _flag_from_condition(any_min < 5.0, any_min.notna())
    out["gluc_any_below_6_8h"] = _flag_from_condition(any_min < 6.0, any_min.notna())
    hours_last = sub.groupby("ENCOUNTER_NUM")["time"].max().reindex(ids)
    out["hours_since_last_gluc_8h"] = WINDOW_HOURS - hours_last
    return out


def _ts_block(events: pd.DataFrame, ids: pd.Series, var: str, stats: Sequence[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    for stat in stats:
        out[f"{var}_{stat}_8h"] = np.nan
    out[f"{var}_count_8h"] = 0.0
    sub = events[events["variable"] == var].dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    sub = sub.sort_values(["ENCOUNTER_NUM", "time"], kind="stable")
    if not sub.empty:
        g = sub.groupby("ENCOUNTER_NUM", sort=False)
        for stat in stats:
            out[f"{var}_{stat}_8h"] = getattr(g["numeric_value"], stat)()
        out[f"{var}_count_8h"] = g["numeric_value"].count()
    out[f"{var}_count_8h"] = out[f"{var}_count_8h"].fillna(0.0)
    return out


# ---------------------------------------------------------------------------
# AHFS pharmacology rollups — DEDUPLICATED (one canonical copy per concept)
# ---------------------------------------------------------------------------

def _ahfs_digits(code: Any) -> str:
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return ""
    return re.sub(r"\D", "", str(code))


def _ahfs_in_class(digits: str, prefixes: Sequence[str], excludes: Sequence[str], exacts: Sequence[str]) -> bool:
    if not digits:
        return False
    if digits in set(exacts):
        return True
    if any(digits.startswith(e) for e in excludes):
        return False
    return any(digits.startswith(c) for c in prefixes)


# Each spec: (feature_name, prefix_codes, excluded_prefixes, exact_codes).
AHFS_CLASS_SPECS: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]], ...] = (
    ("ahfs_insulin", ("682008",), (), ()),
    ("ahfs_metformin", ("682004",), (), ()),
    ("ahfs_dpp4", ("682005",), (), ()),
    ("ahfs_sulfonylurea", ("682020",), (), ("6820",)),
    ("ahfs_sglt2", ("682018",), (), ()),
    ("ahfs_glp1", ("682006",), (), ()),
    ("ahfs_meglitinide", ("682016",), (), ()),
    ("ahfs_caloric_dextrose", ("4020",), (), ()),
    ("ahfs_fluoroquinolone", ("081218",), (), ()),
    ("ahfs_sulfonamide", ("081220", "0824"), (), ()),
    ("ahfs_broad_abx", ("0812",), ("081218",), ()),
    ("ahfs_any_abx", ("0812", "0814", "0822", "0824", "0836"), (), ()),
    ("ahfs_beta_blocker", ("2424",), (), ()),
    ("ahfs_ace_arb", ("243204", "243208"), (), ()),
    ("ahfs_loop_diuretic", ("402808",), (), ()),
    ("ahfs_steroid", ("6804",), (), ()),
    ("ahfs_thiamine_vitb", ("8808",), (), ()),
    ("ahfs_opioid", ("280808",), (), ()),
    ("ahfs_sedative_psych", ("2816", "2824"), (), ()),
    ("ahfs_electrolyte_iv", ("4012",), (), ()),
    ("ahfs_k_binder_ammonia", ("4010",), (), ()),
    ("ahfs_anticoag", ("201204",), (), ()),
    ("ahfs_antiemetic_gi", ("5622", "5628", "5632"), (), ()),
)

AHFS_DIABETES_CLASSES: Tuple[str, ...] = (
    "ahfs_insulin", "ahfs_metformin", "ahfs_dpp4", "ahfs_sulfonylurea",
    "ahfs_sglt2", "ahfs_glp1", "ahfs_meglitinide",
)
AHFS_NON_DIAB_HYPO_CLASSES: Tuple[str, ...] = (
    "ahfs_fluoroquinolone", "ahfs_sulfonamide", "ahfs_beta_blocker",
    "ahfs_ace_arb", "ahfs_opioid",
)
# Only these concepts keep an exact <8h admin count alongside the binary:
# near-identical admin-count duplicates for the remaining classes are DROPPED.
AHFS_ADMIN_COUNT_CLASSES: Tuple[str, ...] = (
    "ahfs_insulin", "ahfs_caloric_dextrose", "ahfs_electrolyte_iv",
)


def _clean_admin_window(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return pd.DataFrame(columns=["ENCOUNTER_NUM", "AHFS_CODE", "admin_time"])
    if "admin_time" not in df.columns or "AHFS_CODE" not in df.columns:
        return pd.DataFrame(columns=["ENCOUNTER_NUM", "AHFS_CODE", "admin_time"])
    work = df.copy()
    work["admin_time"] = pd.to_numeric(work["admin_time"], errors="coerce")
    work = work[work["admin_time"].notna() & (work["admin_time"] >= 0.0)
                & (work["admin_time"] < WINDOW_HOURS)].copy()
    if work.empty:
        return pd.DataFrame(columns=["ENCOUNTER_NUM", "AHFS_CODE", "admin_time"])
    return work


def ahfs_rollup_block(
    meds_window0: Optional[pd.DataFrame],
    admin: Optional[pd.DataFrame],
    ids: pd.Series,
) -> pd.DataFrame:
    """ONE canonical copy of each drug concept.

    Per class: the binary ``ahfs_<class>`` flag (window-0 med present OR exact
    <8h administration).  Exact <8h admin *counts* survive only for the
    insulin / dextrose / electrolyte concepts; every other ``*_admin_8h``
    near-duplicate and every individual ``med_*`` column is dropped.
    """
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"

    md = pd.DataFrame(index=ids)
    if meds_window0 is not None and not meds_window0.empty and "ENCOUNTER_NUM" in meds_window0.columns:
        md = (
            meds_window0.drop(columns=[c for c in ("PATIENT_DK",) if c in meds_window0.columns])
            .drop_duplicates(subset=["ENCOUNTER_NUM"])
            .set_index("ENCOUNTER_NUM")
            .reindex(ids)
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
        )

    admin_work = _clean_admin_window(admin)
    admin_digits = (
        admin_work["AHFS_CODE"].astype("string").str.replace(r"\D", "", regex=True)
        if not admin_work.empty else pd.Series(dtype="string")
    )
    admin_per_stay = (
        admin_work.groupby("ENCOUNTER_NUM").size().reindex(ids).fillna(0.0).astype(float)
        if not admin_work.empty else pd.Series(0.0, index=ids)
    )

    class_digits: Dict[str, Set[str]] = {}
    for col in md.columns:
        d = _ahfs_digits(col)
        if d:
            class_digits.setdefault(d, set()).add(str(col))

    for name, prefixes, excludes, exacts in AHFS_CLASS_SPECS:
        window0_any = pd.Series(False, index=ids)
        for d, cols in class_digits.items():
            if _ahfs_in_class(d, prefixes, excludes, exacts):
                for c in cols:
                    window0_any = window0_any | (md[c] > 0)
        binary = window0_any.astype(float)

        admin_count = pd.Series(0.0, index=ids)
        if not admin_work.empty:
            in_class = admin_digits.map(
                lambda d: _ahfs_in_class(str(d), prefixes, excludes, exacts)
            ).fillna(False)
            admin_count = (
                in_class.groupby(admin_work["ENCOUNTER_NUM"]).sum()
                .reindex(ids).fillna(0.0).astype(float)
            )
            binary = pd.concat([binary, (admin_count > 0).astype(float)], axis=1).max(axis=1)

        out[name] = binary.astype(float)
        if name in AHFS_ADMIN_COUNT_CLASSES:
            out[f"{name}_admin_8h"] = admin_count.astype(float)

    out["antidiab_admin_count_8h"] = 0.0
    if not admin_work.empty:
        is_antidiab = admin_digits.str.startswith("6820", na=False)
        out["antidiab_admin_count_8h"] = (
            is_antidiab.groupby(admin_work["ENCOUNTER_NUM"]).sum()
            .reindex(ids).fillna(0.0).astype(float)
        )
    if AHFS_DIABETES_CLASSES[0] in out.columns:
        out["n_diab_med_classes_8h"] = out[list(AHFS_DIABETES_CLASSES)].sum(axis=1)
    else:
        out["n_diab_med_classes_8h"] = 0.0
    out["non_diab_hypo_drug_count_8h"] = (
        out[list(AHFS_NON_DIAB_HYPO_CLASSES)].sum(axis=1)
        if AHFS_NON_DIAB_HYPO_CLASSES[0] in out.columns else 0.0
    )
    present_cols = [c for c in md.columns if str(c) not in ("ENCOUNTER_NUM", "PATIENT_DK") and md[c].sum() > 0]
    out["total_unique_med_classes_8h"] = (
        (md[present_cols] > 0).sum(axis=1).astype(float) if present_cols else 0.0
    )
    out["total_med_admins_8h"] = admin_per_stay
    out["polypharmacy_gt5_8h"] = (out["total_unique_med_classes_8h"] > 5).astype(float)
    return out


def medication_admin_block(df: Optional[pd.DataFrame], ids: pd.Series) -> pd.DataFrame:
    """Insulin timing features from the exact <8h administration table."""
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    out["first_insulin_hour_8h"] = np.nan
    out["last_insulin_hour_8h"] = np.nan
    out["hours_since_last_insulin"] = np.nan
    out["insulin_late_window_4_8h"] = 0.0
    work = _clean_admin_window(df)
    if work.empty:
        return out
    digits = work["AHFS_CODE"].astype("string").str.replace(r"\D", "", regex=True)
    is_insulin = digits.str.startswith("682008", na=False)
    ins_first = work.loc[is_insulin].groupby("ENCOUNTER_NUM")["admin_time"].min()
    ins_last = work.loc[is_insulin].groupby("ENCOUNTER_NUM")["admin_time"].max()
    ins_late = (
        work.loc[is_insulin & (work["admin_time"] >= 4.0)].groupby("ENCOUNTER_NUM").size()
    )
    out["first_insulin_hour_8h"] = ins_first.reindex(ids).astype(float)
    out["last_insulin_hour_8h"] = ins_last.reindex(ids).astype(float)
    out["hours_since_last_insulin"] = WINDOW_HOURS - out["last_insulin_hour_8h"]
    out["insulin_late_window_4_8h"] = ins_late.reindex(ids).fillna(0.0).astype(float)
    return out


def insulin_glucose_coupling(
    admin: Optional[pd.DataFrame], events: pd.DataFrame, ids: pd.Series,
) -> pd.DataFrame:
    """0-8h insulin admins paired with the 0-8h glucose series."""
    out = medication_admin_block(admin, ids)
    insulin_count = out.get("first_insulin_hour_8h", pd.Series(np.nan, index=ids)).notna().astype(float)
    out["insulin_admin_flag_8h"] = insulin_count

    gluc = events[events["variable"].isin([v for v, _ in GLUCOSE_PAIRS])].copy()
    gluc = gluc.dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    n = len(ids)
    post_min = np.full(n, np.nan)
    post_delta = np.full(n, np.nan)
    if not gluc.empty and out["first_insulin_hour_8h"].notna().any():
        idx_pos = {e: i for i, e in enumerate(ids)}
        gluc_by_id = {
            k: v[["time", "numeric_value"]].sort_values("time", kind="stable")
            for k, v in gluc.groupby("ENCOUNTER_NUM")
        }
        for eid, t0 in out["first_insulin_hour_8h"].dropna().items():
            i = idx_pos.get(eid)
            if i is None:
                continue
            g = gluc_by_id.get(eid)
            if g is None or g.empty:
                continue
            post = g[g["time"] >= float(t0)]["numeric_value"]
            if post.empty:
                continue
            pre = g[g["time"] < float(t0)]["numeric_value"]
            post_min[i] = float(post.min())
            if not pre.empty:
                post_delta[i] = float(post.iloc[-1]) - float(pre.iloc[-1])
    out["min_gluc_after_first_insulin"] = post_min
    out["delta_gluc_post_insulin"] = post_delta
    out["gluc_drop_after_insulin_flag"] = _flag_from_condition(
        pd.Series(post_delta, index=ids) < -1.0, pd.Series(post_delta, index=ids).notna()
    )
    low_gluc = {}
    if not gluc.empty:
        low = gluc[gluc["numeric_value"] < 5.0].groupby("ENCOUNTER_NUM").size()
        low_gluc = low.to_dict()
    low_flags = np.zeros(n, dtype=float)
    for i, eid in enumerate(ids):
        if insulin_count.iloc[i] > 0 and low_gluc.get(eid, 0) > 0:
            low_flags[i] = 1.0
    out["low_gluc_with_insulin_flag"] = low_flags
    return out


# ---------------------------------------------------------------------------
# Clinical orders (strictly start_time < 8 h)
# ---------------------------------------------------------------------------

ORDER_RE: Dict[str, "re.Pattern[str]"] = {
    "npo": re.compile(r"\bnpo\b|nil per os|nothing by mouth|\bfast(?:ing|ed)?\b|no food|no oral intake", re.IGNORECASE),
    "diet_diabetic": re.compile(r"diabetic", re.IGNORECASE),
    "diet_oral": re.compile(r"\boral\b|clear liquid|full liquid|soft diet|advance diet", re.IGNORECASE),
    "diet_regular": re.compile(r"diet_regular|regular\s*diet", re.IGNORECASE),
    "consult_dietitian": re.compile(r"consult.*diet|dietitian|dietician|nutrition", re.IGNORECASE),
    "consult_speech": re.compile(r"consult.*speech|\bspeech\b|swallow(?:ing)?\s*(?:assessment|study|eval)?", re.IGNORECASE),
    "ciwa": re.compile(r"opcociwacare|\bciwa\b", re.IGNORECASE),
    "resp_oxygen": re.compile(r"oxygen|\bo2\b|nasal cannula|\bcpap\b|\bbipap\b|hypoxia", re.IGNORECASE),
    "trans_prbc": re.compile(r"transfuse|transfusion|packed red blood|\bprbc\b|cross.?match|type and screen", re.IGNORECASE),
    "code_gmc": re.compile(r"opcogmc|\bgmc\b|goals? of (?:medical )?care|comfort care|palliative", re.IGNORECASE),
    "code_full": re.compile(r"code_full|full code|opcocodefull|resuscitat", re.IGNORECASE),
    "cardio_echo": re.compile(r"echo\w*\s*cardiogram|\becho\b|cardiac ultrasound", re.IGNORECASE),
    "cardio_ecg": re.compile(r"\becg\b|electrocardiogram|\bekg\b", re.IGNORECASE),
    "wound_care": re.compile(r"wound|dressing|negative pressure|vac therapy", re.IGNORECASE),
    "imaging": re.compile(r"^img_|_img_|\bimg\b|x-?ray|computed tomography|\bmri\b|ultrasound|\bct\b", re.IGNORECASE),
    "consult": re.compile(r"^consult_|_consult|\bconsult\b", re.IGNORECASE),
    "insulin": re.compile(r"\binsulin\b|sliding scale|humalog|novolin|novorapid|glargine|aspart|lispro|detemir|degludec|lantus|basaglar|toujeo", re.IGNORECASE),
}

_ORDER_OUT_COLS = [
    "order_diet_npo", "order_diet_diabetic", "order_diet_oral", "order_diet_regular",
    "order_consult_dietitian", "order_consult_speech", "order_ciwa",
    "order_resp_oxygen", "order_trans_prbc", "order_code_gmc", "order_code_full",
    "order_cardio_echo", "order_cardio_ecg", "order_wound_care",
    "order_imaging_count_8h", "order_consult_count_8h", "order_insulin", "total_orders_8h",
]


def orders_block(df: Optional[pd.DataFrame], ids: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    for c in _ORDER_OUT_COLS:
        out[c] = 0.0
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        out["npo_x_insulin"] = 0.0
        out["ciwa_x_insulin"] = 0.0
        return out
    if "order_name" not in df.columns or "start_time" not in df.columns:
        out["npo_x_insulin"] = 0.0
        out["ciwa_x_insulin"] = 0.0
        return out
    work = df.copy()
    work["start_time"] = pd.to_numeric(work["start_time"], errors="coerce")
    work = work[work["start_time"].notna() & (work["start_time"] >= 0.0)
                & (work["start_time"] < WINDOW_HOURS)].copy()
    if work.empty:
        out["npo_x_insulin"] = 0.0
        out["ciwa_x_insulin"] = 0.0
        return out
    name = work["order_name"].astype("string").fillna("").str.lower()
    otype = (
        work["type"].astype("string").fillna("").str.lower()
        if "type" in work.columns else pd.Series("", index=work.index)
    )
    grp = work["ENCOUNTER_NUM"]
    matches: Dict[str, pd.Series] = {
        key: name.str.contains(rx, regex=True, na=False) for key, rx in ORDER_RE.items()
    }
    matches["imaging"] = matches["imaging"] | otype.str.contains("imag", na=False)
    matches["consult"] = matches["consult"] | otype.str.contains("cons", na=False)

    def _cnt(mask: pd.Series) -> pd.Series:
        return mask.groupby(grp).sum().reindex(ids).fillna(0.0).astype(float)

    out["order_diet_npo"] = _cnt(matches["npo"])
    out["order_diet_diabetic"] = _cnt(matches["diet_diabetic"] & ~matches["npo"])
    out["order_diet_oral"] = _cnt(matches["diet_oral"] & ~matches["npo"])
    out["order_diet_regular"] = _cnt(matches["diet_regular"] & ~matches["npo"])
    out["order_consult_dietitian"] = _cnt(matches["consult_dietitian"])
    out["order_consult_speech"] = _cnt(matches["consult_speech"])
    out["order_ciwa"] = _cnt(matches["ciwa"])
    out["order_resp_oxygen"] = _cnt(matches["resp_oxygen"])
    out["order_trans_prbc"] = _cnt(matches["trans_prbc"])
    out["order_code_gmc"] = _cnt(matches["code_gmc"])
    out["order_code_full"] = _cnt(matches["code_full"])
    out["order_cardio_echo"] = _cnt(matches["cardio_echo"])
    out["order_cardio_ecg"] = _cnt(matches["cardio_ecg"])
    out["order_wound_care"] = _cnt(matches["wound_care"])
    out["order_imaging_count_8h"] = _cnt(matches["imaging"])
    out["order_consult_count_8h"] = _cnt(matches["consult"])
    out["order_insulin"] = _cnt(matches["insulin"])
    out["total_orders_8h"] = grp.groupby(grp).size().reindex(ids).fillna(0.0).astype(float)
    out["npo_x_insulin"] = out["order_diet_npo"].clip(upper=1.0) * out["order_insulin"].clip(upper=1.0)
    out["ciwa_x_insulin"] = out["order_ciwa"].clip(upper=1.0) * out["order_insulin"].clip(upper=1.0)
    return out


def preproc_orders_window0_block(
    preproc_dir: Optional[Path], split: str, ids: pd.Series, keep_groups: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Window-0 clinical-order groups from the pre-processed timeseries (optional).

    Reads ``{preproc_dir}/{split}/{split}_clinical_orders_on_off_timeseries_8hr.csv``
    when present, keeps ``time_window == 0`` rows and emits one per-stay count
    per train-selected order group (``co0_<slug>``).  Missing file -> empty.
    """
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    blocks: Dict[str, str] = {}
    if preproc_dir is None or not keep_groups:
        return out, blocks
    path = Path(preproc_dir) / split / f"{split}_clinical_orders_on_off_timeseries_8hr.csv"
    df = read_table(path)
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return out, blocks
    win_col = next((c for c in ("time_window", "window", "time_bin") if c in df.columns), None)
    if win_col is not None:
        df = df[pd.to_numeric(df[win_col], errors="coerce") == 0]
        if df.empty:
            return out, blocks
    name_col = next((c for c in ("order_name", "order", "clinical_order", "order_group", "name") if c in df.columns), None)
    if name_col is None:
        return out, blocks
    names = df[name_col].astype("string").fillna("")
    counts = names.groupby(df["ENCOUNTER_NUM"]).value_counts()
    for group in keep_groups:
        slug = re.sub(r"\W+", "_", str(group).lower())[:24]
        col = f"co0_{slug}"
        sel = df[name_col].astype("string") == str(group)
        out[col] = (
            sel.groupby(df["ENCOUNTER_NUM"]).sum().reindex(ids).fillna(0.0).astype(float)
        )
        blocks[col] = "orders_preproc"
    return out, blocks


# ---------------------------------------------------------------------------
# Higher-order compounding clinical syndromes (SI-first: prefer 100%-coverage
# quantile-recovered si_base values, fall back to sparse 0-8h event stats)
# ---------------------------------------------------------------------------


def _lookup_series(si_lookup: Dict[str, pd.Series], names: Sequence[str], index: pd.Index) -> pd.Series:
    for nm in names:
        s = si_lookup.get(nm)
        if s is not None and s.notna().any():
            return s
    return pd.Series(np.nan, index=index, dtype=float)


def _first_col(feat: pd.DataFrame, names: Sequence[str]) -> pd.Series:
    for nm in names:
        if nm in feat.columns:
            s = feat[nm]
            if s.notna().any():
                return s
    return pd.Series(np.nan, index=feat.index, dtype=float)


def _si_or_event(
    interim: pd.DataFrame, si_lookup: Dict[str, pd.Series], si_name: str, event_names: Sequence[str],
) -> pd.Series:
    """Prefer the ~100%-coverage si_base value; fall back to 0-8h event stats."""
    si = si_lookup.get(si_name)
    if si is not None and si.notna().any():
        return si
    return _first_col(interim, event_names)


def _weighted_flag_score(
    components: Sequence[Tuple[Optional[pd.Series], float]], index: pd.Index,
) -> pd.Series:
    total = pd.Series(0.0, index=index)
    measured = pd.Series(False, index=index)
    for flag, weight in components:
        if flag is None:
            continue
        f = flag.reindex(index) if isinstance(flag, pd.Series) else flag
        total = total + weight * f.fillna(0.0)
        measured = measured | f.notna()
    return total.where(measured, np.nan)


def syndrome_block(
    interim: pd.DataFrame, si_lookup: Dict[str, pd.Series], ahfs: Dict[str, pd.Series],
) -> pd.DataFrame:
    """Compounding syndromes recomputed on the 100%-coverage SI values."""
    idx = interim.index
    out = pd.DataFrame(index=idx)
    out.index.name = "ENCOUNTER_NUM"

    def flag(cond: pd.Series) -> pd.Series:
        return _flag_from_condition(cond, cond.notna())

    age = _num_col(interim, "demo_age")

    # ---- Sepsis / infection burden (SIRS + qSOFA + antibiotics + lactate) ----
    temp_hi = _si_or_event(interim, si_lookup, "vital_stemperature", ["vital_stemperature_max_8h", "vital_stemperature_last_8h"])
    temp_lo = _si_or_event(interim, si_lookup, "vital_stemperature", ["vital_stemperature_min_8h", "vital_stemperature_last_8h"])
    sirs_temp = flag((temp_hi > 38.0) | (temp_lo < 36.0))
    pulse_hi = _si_or_event(interim, si_lookup, "vital_spulse", ["vital_spulse_max_8h", "vital_spulse_last_8h"])
    sirs_hr = flag(pulse_hi > 90.0)
    rr_hi = _si_or_event(interim, si_lookup, "vital_srespirations", ["vital_srespirations_max_8h", "vital_srespirations_last_8h"])
    sirs_rr = flag(rr_hi > 20.0)
    wbc_hi = _si_or_event(interim, si_lookup, "lab_wbc", ["lab_wbc_max_8h", "lab_wbc_last_8h"])
    wbc_lo = _si_or_event(interim, si_lookup, "lab_wbc", ["lab_wbc_min_8h", "lab_wbc_last_8h"])
    sirs_wbc = flag((wbc_hi > 12.0) | (wbc_lo < 4.0))
    out["sepsis_sirs_score"] = _weighted_flag_score(
        [(sirs_temp, 1.0), (sirs_hr, 1.0), (sirs_rr, 1.0), (sirs_wbc, 1.0)], idx
    )
    sbp_lo = _si_or_event(interim, si_lookup, "vital_sbpsystolic", ["vital_sbpsystolic_min_8h", "vital_sbpsystolic_last_8h"])
    out["qsofa_score"] = _weighted_flag_score(
        [(flag(rr_hi >= 22.0), 1.0), (flag(sbp_lo <= 100.0), 1.0)], idx
    )
    lactate = _first_col(interim, ["lab_vlact_last_8h", "lab_vlact_mean_8h"])
    out["lactate_high"] = flag(lactate > 2.0)
    out["sepsis_composite"] = _weighted_flag_score(
        [(out["sepsis_sirs_score"], 1.0), (out["qsofa_score"], 1.0),
         (out["lactate_high"], 2.0), (ahfs.get("ahfs_any_abx"), 2.0)], idx,
    )
    out["sepsis_x_insulin"] = out["sepsis_composite"] * (
        ahfs["ahfs_insulin"] + 0.5 * ahfs["ahfs_sulfonylurea"]
    )
    neut = _si_or_event(interim, si_lookup, "lab_aneut", ["lab_neut_last_8h", "lab_neut_mean_8h"])
    lymph = _si_or_event(interim, si_lookup, "lab_alymp", ["lab_lymph_last_8h", "lab_lymph_mean_8h"])
    out["nlr"] = neut / (lymph + 0.1)
    out["log_nlr"] = np.log1p(out["nlr"].clip(lower=0.0))

    # ---- Hyperkalemia x CKD x IV-insulin trap (CKD-EPI 2021) ---------------
    cr = _si_or_event(interim, si_lookup, "lab_cr", ["lab_cr_last_8h", "lab_cr_mean_8h"])
    sex = _num_col(interim, "demo_sex")
    female = (sex == 0).astype(float)
    female[sex.isna()] = np.nan
    scr_mgdl = cr / 88.4
    kappa = np.where(female == 1, 0.7, 0.9)
    alpha = np.where(female == 1, -0.241, -0.302)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        ratio = scr_mgdl / kappa
        egfr = (
            142.0 * np.minimum(ratio, 1.0) ** alpha * np.maximum(ratio, 1.0) ** (-1.200)
            * (0.9938 ** age) * np.where(female == 1, 1.012, 1.0)
        )
    egfr = pd.Series(egfr, index=idx)
    valid_egfr = (
        scr_mgdl.notna() & (scr_mgdl > 0) & age.notna() & (age >= 18) & (age <= 120) & female.notna()
    )
    egfr = egfr.where(valid_egfr, np.nan)
    out["egfr_ckd_epi"] = egfr
    out["egfr_lt_30"] = flag(egfr < 30.0)
    out["egfr_lt_60"] = flag(egfr < 60.0)
    urea = _si_or_event(interim, si_lookup, "lab_urea", ["lab_urea_last_8h", "lab_urea_mean_8h"])
    out["urea_cr_ratio"] = urea / (cr / 88.4)
    k = _si_or_event(interim, si_lookup, "lab_k", ["lab_k_last_8h", "lab_k_mean_8h"])
    inv_egfr = 60.0 / egfr.clip(lower=10.0, upper=120.0)
    hyperk_flag = flag(k >= 5.2)
    drug_sum = ahfs["ahfs_insulin"] + ahfs["ahfs_caloric_dextrose"] + ahfs["ahfs_k_binder_ammonia"]
    out["hyperk_insulin_ckd_trap"] = hyperk_flag * flag(egfr < 45.0) * drug_sum
    insulin_admin = _num_col(interim, "antidiab_admin_count_8h").fillna(0.0) + _num_col(
        interim, "ahfs_insulin_admin_8h").fillna(0.0)
    out["k_x_inv_egfr_x_insulin"] = (k - 4.0).clip(lower=0.0) * inv_egfr * (
        ahfs["ahfs_insulin"] + 0.5 * insulin_admin
    )
    out["renal_insulin_load"] = (
        ahfs["ahfs_insulin"] + 0.5 * insulin_admin + ahfs["ahfs_sulfonylurea"]
    ) * inv_egfr

    # ---- Hepatic glycogen depletion / alcohol / malnutrition -----------------
    ast = _si_or_event(interim, si_lookup, "lab_ast", ["lab_ast_last_8h", "lab_ast_max_8h"])
    alt = _si_or_event(interim, si_lookup, "lab_alt", ["lab_alt_last_8h", "lab_alt_max_8h"])
    out["de_ritis_ast_alt"] = ast / (alt + 1.0)
    tbil = _si_or_event(interim, si_lookup, "lab_tbil", ["lab_tbil_last_8h", "lab_tbil_max_8h"])
    rinr = _si_or_event(interim, si_lookup, "lab_rinr", ["lab_rinr_last_8h", "lab_rinr_max_8h"])
    alb = _si_or_event(interim, si_lookup, "lab_alb", ["lab_alb_last_8h", "lab_alb_mean_8h"])
    ca = _si_or_event(interim, si_lookup, "lab_ca", ["lab_ca_last_8h", "lab_ca_mean_8h"])
    out["glycogen_depletion_score"] = _weighted_flag_score(
        [(flag(tbil > 20.0), 1.0), (flag(rinr > 1.3), 1.0), (flag(alb < 32.0), 1.0),
         (flag(out["de_ritis_ast_alt"] > 2.0), 1.0), (_num_col(interim, "order_ciwa").clip(upper=1.0), 1.0),
         (ahfs["ahfs_thiamine_vitb"], 1.0)], idx,
    )
    out["starvation_npo_score"] = _weighted_flag_score(
        [(_num_col(interim, "order_diet_npo").clip(upper=1.0), 2.0),
         (_num_col(interim, "order_consult_dietitian").clip(upper=1.0), 1.0),
         (_num_col(interim, "order_consult_speech").clip(upper=1.0), 1.0),
         (_num_col(interim, "order_ciwa").clip(upper=1.0), 1.0),
         (ahfs["ahfs_thiamine_vitb"], 1.0), (flag(alb < 32.0), 1.0),
         (flag(ca < 2.10), 1.0), (ahfs["ahfs_antiemetic_gi"], 1.0)], idx,
    )
    out["starvation_x_insulin"] = out["starvation_npo_score"] * (
        ahfs["ahfs_insulin"] + 0.5 * ahfs["ahfs_sulfonylurea"]
    )

    # ---- Acute hemodynamic acuity / hypoxia / bleed ---------------------------
    pulse = _si_or_event(interim, si_lookup, "vital_spulse", ["vital_spulse_last_8h", "vital_spulse_max_8h"])
    sbp = _si_or_event(interim, si_lookup, "vital_sbpsystolic", ["vital_sbpsystolic_last_8h", "vital_sbpsystolic_min_8h"])
    dbp = _si_or_event(interim, si_lookup, "vital_sbpdiastolic", ["vital_sbpdiastolic_last_8h"])
    out["shock_index"] = pulse / sbp.where(sbp > 0)
    out["age_shock_index"] = age * out["shock_index"]
    out["pulse_pressure"] = sbp - dbp
    hgb = _si_or_event(interim, si_lookup, "lab_hgb", ["lab_hgb_last_8h", "lab_hgb_min_8h"])
    out["acuity_bleed_score"] = _weighted_flag_score(
        [(_num_col(interim, "enc_pre_gim_icu").fillna(0.0), 1.0),
         (_num_col(interim, "from_ed_major").fillna(0.0), 1.0),
         (_num_col(interim, "order_resp_oxygen").clip(upper=1.0), 1.0),
         (_num_col(interim, "order_trans_prbc").clip(upper=1.0), 1.0),
         (flag(hgb < 90.0), 1.0), (flag(out["shock_index"] > 0.9), 1.0),
         (_num_col(interim, "order_code_gmc").clip(upper=1.0), 1.0)], idx,
    )

    # ---- Relative hypoglycemia & insulin-glucose coupling ---------------------
    gluc_min = _first_col(interim, ["gluc_any_min_8h", "glur_min_8h", "glpoc_min_8h"])
    base_gluc = si_lookup.get("lab_glur")
    if base_gluc is None or base_gluc.isna().all():
        base_gluc = _lookup_series(si_lookup, ["lab_glpoc"], idx)
    if base_gluc is None or base_gluc.isna().all():
        base_gluc = _first_col(interim, ["si_base_lab_glur", "si_base_lab_glpoc", "basep_lab_glur", "basep_lab_glpoc"])
    out["gluc_drop_vs_base"] = gluc_min - base_gluc
    out["gluc_ratio_vs_base"] = gluc_min / base_gluc.clip(lower=2.0, upper=40.0)
    insulin_load = ahfs["ahfs_insulin"] + 0.5 * insulin_admin
    out["dextrose_x_low_gluc"] = ahfs["ahfs_caloric_dextrose"] * flag(gluc_min < 6.0).fillna(0.0)
    out["low_gluc_x_insulin"] = insulin_load * flag(gluc_min < 5.0).fillna(0.0)
    out["insulin_on_borderline_gluc"] = insulin_load * (7.0 - gluc_min).clip(lower=0.0)
    has_glur = _num_col(interim, "has_glur_8h").fillna(0.0)
    out["compounding_risk_index"] = (
        (out["renal_insulin_load"] > 1.0).astype(float).fillna(0.0)
        + (out["starvation_npo_score"] >= 2.0).astype(float).fillna(0.0)
        + (out["sepsis_composite"] >= 3.0).astype(float).fillna(0.0)
        + flag(gluc_min < 5.5).fillna(0.0)
        + out["hyperk_insulin_ckd_trap"].fillna(0.0)
        + has_glur
    )
    return out


# ---------------------------------------------------------------------------
# Demographics + leakage-safe admission-time encounter features
# ---------------------------------------------------------------------------


def build_demo_features(
    tables_by_split: Dict[str, Dict[str, pd.DataFrame]],
    enc_by_split: Dict[str, Optional[pd.DataFrame]],
    ids_by_split: Dict[str, pd.Series],
    fit_split: str = "train",
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Demographics + safe admission-time encounters, deduplicated.

    Keeps exactly: age, sex, no_housing, marital_single, language_unknown,
    pre_gim_icu, FROM_LOCATION_SERVICE flags, FROM_UNIT top-8 one-hot and a
    FROM_SERVICE one-hot (train-fitted, capped).  Forbidden discharge /
    outcome / diagnosis columns can never enter (whitelist projection).
    The vocabulary is fit on ``fit_split`` (train) and every other split in
    ``tables_by_split`` (valid, and test only under ``--score-test``) is
    mapped through it.
    """
    map_splits = [s for s in tables_by_split if s != fit_split]
    all_splits = [fit_split] + [s for s in map_splits]
    n_train = len(ids_by_split.get(fit_split, pd.Series(dtype="string")))
    tiny = n_train < 300
    cat_min = 2 if tiny else 20

    meta: Dict[str, pd.DataFrame] = {}
    for split in all_splits:
        ids = ids_by_split[split]
        m = pd.DataFrame({"ENCOUNTER_NUM": ids})
        for key in ("encounters", "demographics"):
            df = tables_by_split.get(split, {}).get(key)
            if df is not None and not df.empty and "ENCOUNTER_NUM" in df.columns:
                m = m.merge(df, on="ENCOUNTER_NUM", how="left", suffixes=("", f"_{key}"))
        enc = enc_by_split.get(split)
        if enc is not None and not enc.empty and "ENCOUNTER_NUM" in enc.columns:
            m = m.merge(enc, on="ENCOUNTER_NUM", how="left", suffixes=("", "_safe"))
            for col in ENCOUNTER_SAFE_COLUMNS:
                if col in m.columns and f"{col}_safe" in m.columns:
                    m[col] = m[f"{col}_safe"].fillna(m[col])
                    m = m.drop(columns=[f"{col}_safe"])
        m = m.set_index("ENCOUNTER_NUM").reindex(ids)
        meta[split] = m

    tr = meta[fit_split]
    blocks: Dict[str, str] = {}
    parts: Dict[str, List[pd.DataFrame]] = {s: [] for s in all_splits}
    for split, frame in ((s, meta[s]) for s in all_splits):
        num = pd.DataFrame(index=frame.index)
        num["demo_age"] = pd.to_numeric(frame.get("age"), errors="coerce")
        num["demo_sex"] = _sex_to_numeric(frame.get("sex", pd.Series(index=frame.index)))
        pic = (
            pd.to_numeric(frame["pre_gim_icu"], errors="coerce")
            if "pre_gim_icu" in frame.columns else pd.Series(np.nan, index=frame.index)
        )
        num["enc_pre_gim_icu"] = pic.fillna(0.0)
        if "no_housing" in frame.columns:
            num["demo_no_housing"] = pd.to_numeric(frame["no_housing"], errors="coerce")
        if "marital" in frame.columns:
            mtxt = frame["marital"].astype("string").fillna("").str.lower()
            mnum = pd.to_numeric(frame["marital"], errors="coerce")
            # HDN stores marital status as text ("Single"/"Married"/...).
            num["marital_single"] = (
                (mtxt.str.contains("single", na=False)).astype(float).where(mtxt != "")
                if mnum.notna().mean() < 0.8 else mnum
            )
        if "language" in frame.columns:
            ltxt = frame["language"].astype("string").fillna("").str.lower()
            lnum = pd.to_numeric(frame["language"], errors="coerce")
            unknown = ltxt.isna() | (ltxt == "") | ltxt.str.contains(
                r"unknown|not stated|other", regex=True, na=False)
            num["language_unknown"] = (
                unknown.astype(float) if lnum.notna().mean() < 0.8 else lnum
            )
        if "FROM_LOCATION_SERVICE" in frame.columns:
            loc = frame["FROM_LOCATION_SERVICE"].astype("string").fillna("").str.lower()
            num["from_ed_major"] = loc.str.contains("major", na=False).astype(float)
            num["from_ed_minor"] = loc.str.contains("minor", na=False).astype(float)
            num["from_ed_intermediate"] = loc.str.contains("intermediate", na=False).astype(float)
            num["from_icu"] = loc.str.contains("icu", na=False).astype(float)
            num["from_surgery"] = loc.str.contains("surg", na=False).astype(float)
        else:
            for c in ("from_ed_major", "from_ed_minor", "from_ed_intermediate", "from_icu", "from_surgery"):
                num[c] = 0.0
        parts[split].append(num)
    for c in (
        "demo_age", "demo_sex", "enc_pre_gim_icu", "demo_no_housing",
        "marital_single", "language_unknown",
        "from_ed_major", "from_ed_minor", "from_ed_intermediate", "from_icu", "from_surgery",
    ):
        blocks[c] = "demo"

    for col, prefix, cap in (("FROM_SERVICE", "enc_service", 6), ("FROM_UNIT", "from_unit", 9)):
        if col in tr.columns:
            tr_d: Optional[pd.DataFrame] = None
            for split in map_splits:
                tr_d, oth_d = _one_hot_pair(
                    tr[col], meta[split].get(col, pd.Series(index=meta[split].index)),
                    prefix=prefix, min_count=cat_min, max_cats=cap,
                )
                parts[split].append(oth_d)
            if tr_d is not None:
                parts[fit_split].append(tr_d)
            for c in (tr_d.columns if tr_d is not None else []):
                blocks[c] = "demo"

    out: Dict[str, pd.DataFrame] = {}
    for split in all_splits:
        frame = pd.concat(parts[split], axis=1)
        frame.index = ids_by_split[split]
        out[split] = _dedupe_columns(frame)
    blocks_final: Dict[str, str] = {}
    for c in out[fit_split].columns:
        blocks_final[c] = blocks.get(c.split("__dup")[0], "demo")
    return out, blocks_final


# ---------------------------------------------------------------------------
# Training-only auxiliary supervision
# ---------------------------------------------------------------------------

AUX_GLUCAUX_KEYS: Tuple[str, ...] = (
    "has_glur_72h", "log_min_glur_72h", "log_min_glpoc_72h", "aux_any_hypo_72h",
    "aux_soft_glur_lt5_72h", "aux_soft_any_lt45_72h", "soft_target_72h",
    "event_time_hr", "censor_time_hr", "aux_sepsis_72", "aux_outcome_all_72",
)


def _read_numeric_chunks_aux(path: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """Stream the numeric table in [0, 72] h keeping glucose rows + censoring."""
    empty = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    if not path.exists():
        return empty, pd.Series(dtype=float)
    head = _strip_columns(pd.read_csv(path, nrows=0))
    required = ["ENCOUNTER_NUM", "variable", "time", "numeric_value"]
    if not all(c in head.columns for c in required):
        return empty, pd.Series(dtype=float)
    kept: List[pd.DataFrame] = []
    max_time: Dict[str, float] = {}
    reader = pd.read_csv(path, usecols=required, dtype={"ENCOUNTER_NUM": "string"},
                         chunksize=500_000, low_memory=False)
    for chunk in reader:
        chunk = _strip_columns(chunk)
        chunk["ENCOUNTER_NUM"] = _norm_id(chunk["ENCOUNTER_NUM"])
        chunk["variable"] = chunk["variable"].astype("string").str.strip()
        chunk["time"] = pd.to_numeric(chunk["time"], errors="coerce")
        chunk["numeric_value"] = pd.to_numeric(chunk["numeric_value"], errors="coerce")
        chunk = chunk[chunk["time"].notna() & (chunk["time"] >= 0.0) & (chunk["time"] <= AUX_WINDOW_HOURS)]
        if chunk.empty:
            continue
        mt = chunk.groupby("ENCOUNTER_NUM")["time"].max()
        for eid, t in mt.items():
            if pd.isna(eid):
                continue
            key = str(eid)
            if key not in max_time or float(t) > max_time[key]:
                max_time[key] = float(t)
        sub = chunk[chunk["variable"].isin(GLUCOSE_VARS)]
        if not sub.empty:
            kept.append(sub[["ENCOUNTER_NUM", "variable", "time", "numeric_value"]])
    glucose = pd.concat(kept, ignore_index=True) if kept else empty
    censor = pd.Series(max_time, dtype=float)
    censor.index.name = "ENCOUNTER_NUM"
    return glucose, censor


def build_aux_targets(
    glucose: pd.DataFrame, censor_times: pd.Series, ids: pd.Series, y: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Training-only 0-72 h glucose supervision (hard + soft-threshold)."""
    idx = pd.Index(ids)
    glur = glucose[glucose["variable"] == "lab_glur"].dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    glpoc = glucose[glucose["variable"] == "lab_glpoc"].dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    has_glur = (glur.groupby("ENCOUNTER_NUM").size() > 0).reindex(idx).fillna(False).astype(float)
    min_glur = glur.groupby("ENCOUNTER_NUM")["numeric_value"].min().reindex(idx)
    min_glpoc = glpoc.groupby("ENCOUNTER_NUM")["numeric_value"].min().reindex(idx)
    log_min_glur = np.log1p(min_glur)
    log_min_glpoc = np.log1p(min_glpoc)

    aux_any_hypo = pd.Series(0.0, index=idx)
    soft_glur = pd.Series(0.0, index=idx)
    soft_any45 = pd.Series(0.0, index=idx)
    any_min = pd.concat([min_glur, min_glpoc], axis=1).min(axis=1)
    aux_any_hypo[any_min < 4.0] = 1.0
    soft_any45[any_min < 4.5] = 1.0
    soft_glur[min_glur < 5.0] = 1.0

    y_series = pd.Series(np.asarray(y, dtype=float).ravel(), index=idx)
    soft_target = y_series.copy()
    soft_neg = (y_series == 0) & ((min_glur < 4.8) | (min_glpoc < 4.0))
    soft_target[soft_neg] = 0.30

    hypo = pd.concat(
        [glur[glur["numeric_value"] < 4.0][["ENCOUNTER_NUM", "time"]],
         glpoc[glpoc["numeric_value"] < 4.0][["ENCOUNTER_NUM", "time"]]],
        ignore_index=True,
    )
    first_hypo = (
        hypo.sort_values("time", kind="stable").groupby("ENCOUNTER_NUM")["time"].first().reindex(idx)
    )
    censor = censor_times.reindex(idx).astype(float)
    censor = censor.clip(lower=0.5, upper=AUX_WINDOW_HOURS)
    event_time = first_hypo.fillna(censor).astype(float)
    event_time = event_time.clip(lower=0.5, upper=AUX_WINDOW_HOURS)

    return {
        "has_glur_72h": has_glur.to_numpy(dtype=float),
        "log_min_glur_72h": log_min_glur.to_numpy(dtype=float),
        "log_min_glpoc_72h": log_min_glpoc.to_numpy(dtype=float),
        "aux_any_hypo_72h": aux_any_hypo.to_numpy(dtype=float),
        "aux_soft_glur_lt5_72h": soft_glur.to_numpy(dtype=float),
        "aux_soft_any_lt45_72h": soft_any45.to_numpy(dtype=float),
        "soft_target_72h": soft_target.to_numpy(dtype=float),
        "event_time_hr": event_time.to_numpy(dtype=float),
        "censor_time_hr": censor.to_numpy(dtype=float),
    }


def _preproc_window0_flags(path: Path, wanted_cols: Sequence[str]) -> pd.Series:
    """Per-stay window-0 flags for one preproc timeseries column, or empty."""
    if not path.exists():
        return pd.Series(dtype=float)
    df = read_table(path)
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return pd.Series(dtype=float)
    win_col = next((c for c in ("time_window", "window", "time_bin") if c in df.columns), None)
    if win_col is not None:
        df = df[pd.to_numeric(df[win_col], errors="coerce") == 0]
        if df.empty:
            return pd.Series(dtype=float)
    present = [c for c in wanted_cols if c in df.columns]
    if present:
        vals = df[present].apply(pd.to_numeric, errors="coerce")
        flag = (vals >= 0.5).any(axis=1).astype(float)
        out = pd.Series(flag.to_numpy(), index=df["ENCOUNTER_NUM"].to_numpy(), dtype=float)
        return out[~out.index.duplicated(keep="first")]
    if {"variable", "value"}.issubset(df.columns):
        sub = df[df["variable"].astype("string").str.strip().isin(wanted_cols)]
        sub = sub.assign(_v=pd.to_numeric(sub["value"], errors="coerce"))
        out = (sub[sub["_v"] >= 0.5].groupby("ENCOUNTER_NUM").size() > 0).astype(float)
        return out
    return pd.Series(dtype=float)


def load_preproc_aux(
    preproc_dir: Optional[Path], split: str, ids: pd.Series,
) -> Dict[str, np.ndarray]:
    """Training-only auxiliary sepsis / outcome targets (window == 0).

    Reads ``{split}_alternate_outcome_timeseries_8hr.csv`` (``sepsis_72``,
    ``resp_72``) and ``{split}_outcome_timeseries_8hr.csv``
    (``outcome_all_72``, ``outcome_icu_72``) strictly as *training-only*
    auxiliary targets; gracefully skips anything missing.
    """
    n = len(ids)
    out = {
        "aux_sepsis_72": np.full(n, np.nan),
        "aux_outcome_all_72": np.full(n, np.nan),
    }
    if preproc_dir is None:
        return out
    base = Path(preproc_dir) / split

    def _attach(series: pd.Series, key: str) -> None:
        if series.empty:
            return
        joined = series.reindex(pd.Index(ids)).fillna(0.0)
        out[key] = joined.to_numpy(dtype=float)

    alt = _preproc_window0_flags(base / f"{split}_alternate_outcome_timeseries_8hr.csv", ("sepsis_72",))
    _attach(alt, "aux_sepsis_72")
    outc = _preproc_window0_flags(base / f"{split}_outcome_timeseries_8hr.csv", ("outcome_all_72",))
    _attach(outc, "aux_outcome_all_72")
    return out


def _floor_flags(events: pd.DataFrame, ids: pd.Series) -> np.ndarray:
    """True where any raw 0-8 h ``lab_glur`` value is < 4.0 mmol/L."""
    sub = events[(events["variable"] == "lab_glur")].dropna(subset=["ENCOUNTER_NUM", "numeric_value"])
    flagged: Set[str] = set(sub.loc[sub["numeric_value"] < 4.0, "ENCOUNTER_NUM"].tolist())
    return np.array([e in flagged for e in ids], dtype=bool)


def _top_preproc_order_groups(
    preproc_dir: Optional[Path], n_train: int,
) -> List[str]:
    """Order groups present in >= 40 train stays (scaled down on tiny fixtures)."""
    if preproc_dir is None:
        return []
    path = Path(preproc_dir) / "train" / "train_clinical_orders_on_off_timeseries_8hr.csv"
    if not path.exists():
        return []
    df = read_table(path)
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return []
    win_col = next((c for c in ("time_window", "window", "time_bin") if c in df.columns), None)
    if win_col is not None:
        df = df[pd.to_numeric(df[win_col], errors="coerce") == 0]
        if df.empty:
            return []
    name_col = next((c for c in ("order_name", "order", "clinical_order", "order_group", "name") if c in df.columns), None)
    if name_col is None:
        return []
    threshold = 40 if n_train >= 400 else max(3, int(round(0.05 * n_train)))
    names = df[name_col].astype("string").fillna("")
    counts = names.groupby(df["ENCOUNTER_NUM"]).first().value_counts()
    keep = [g for g, c in counts.items() if c >= threshold]
    keep.sort(key=lambda g: (-int(counts[g]), str(g)))
    return keep[:10]


# ---------------------------------------------------------------------------
# Champion bundle
# ---------------------------------------------------------------------------


@dataclass
class ChampionBundle:
    """Leakage-safe Stage 1 champion modelling bundle (zero identifiers, zero PHI)."""

    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    y_train: np.ndarray
    y_valid: np.ndarray
    groups_train: np.ndarray
    groups_valid: np.ndarray
    adm_hypo_train: np.ndarray
    adm_hypo_valid: np.ndarray
    glur_lt4_8h_train: np.ndarray
    glur_lt4_8h_valid: np.ndarray
    aux_train: Dict[str, np.ndarray] = field(default_factory=dict)
    aux_valid: Dict[str, np.ndarray] = field(default_factory=dict)
    feature_groups: Dict[str, List[str]] = field(default_factory=dict)
    quantile_mappers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    ids_train: Optional[pd.Series] = None
    ids_valid: Optional[pd.Series] = None
    raw_events_train: Optional[pd.DataFrame] = None
    raw_events_valid: Optional[pd.DataFrame] = None


def _labels_frame(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    labels = tables["labels"]
    out = pd.DataFrame(index=range(len(labels)))
    out["ENCOUNTER_NUM"] = _norm_id(labels["ENCOUNTER_NUM"]) if "ENCOUNTER_NUM" in labels.columns else ""
    for col in ("hypo_72h", "hypo_at_admission"):
        out[col] = pd.to_numeric(labels[col], errors="coerce") if col in labels.columns else np.nan
    if "PATIENT_DK" in labels.columns:
        out["PATIENT_DK"] = _norm_id(labels["PATIENT_DK"])
    elif "PATIENT_DK" in tables.get("encounters", pd.DataFrame()).columns:
        enc = tables["encounters"][["ENCOUNTER_NUM", "PATIENT_DK"]].copy()
        enc["ENCOUNTER_NUM"] = _norm_id(enc["ENCOUNTER_NUM"])
        enc["PATIENT_DK"] = _norm_id(enc["PATIENT_DK"])
        merged = pd.Series(out["ENCOUNTER_NUM"]).to_frame("ENCOUNTER_NUM").merge(
            enc.drop_duplicates(subset=["ENCOUNTER_NUM"]), on="ENCOUNTER_NUM", how="left"
        )
        out["PATIENT_DK"] = merged["PATIENT_DK"].to_numpy()
    else:
        out["PATIENT_DK"] = [f"stay_{i}" for i in range(len(out))]
    return out


def _load_encounters_split(
    preproc_data_dir: Optional[Path], raw_data_dir: Path, cohort_dir: Path, split: str,
) -> Optional[pd.DataFrame]:
    candidates: List[Path] = []
    if preproc_data_dir is not None:
        candidates.append(Path(preproc_data_dir) / split / f"{split}_encounters.csv")
    candidates.append(Path(raw_data_dir) / split / f"{split}_encounters.csv")
    candidates.append(Path(cohort_dir) / split / "encounters.csv")
    keep = ["ENCOUNTER_NUM"] + list(ENCOUNTER_SAFE_COLUMNS)
    for path in candidates:
        df = read_table(path)
        if df is None or df.empty:
            continue
        present = [c for c in keep if c in df.columns]
        present += [c for c in ("PATIENT_DK",) if c in df.columns and c not in present]
        out = df[present].copy()
        out = out.drop(columns=[c for c in out.columns if c in ENCOUNTER_FORBIDDEN_COLUMNS], errors="ignore")
        return out
    return None


def load_cohort_split(cohort_dir: Path, split: str) -> Dict[str, pd.DataFrame]:
    base = Path(cohort_dir) / split
    files = {
        "labels": "labels.csv", "encounters": "encounters.csv",
        "demographics": "demographics.csv", "baseline": "baseline.csv",
        "medications": "medications_window0.csv",
    }
    out: Dict[str, pd.DataFrame] = {}
    for key, name in files.items():
        df = read_table(base / name)
        if df is None and key == "labels":
            raise FileNotFoundError(f"labels.csv missing for split '{split}'")
        if df is not None:
            out[key] = df
    return out


def load_raw_split(
    raw_dir: Path, split: str, presence: Dict[str, Set[str]],
) -> Dict[str, Optional[pd.DataFrame]]:
    base = Path(raw_dir) / split
    wanted = _wanted_vars()
    return {
        "numeric": _read_numeric_chunks(base / f"{split}_numeric_variables.csv", wanted, presence),
        "medication_admin": read_table(base / f"{split}_medication_admin.csv"),
        "clinical_orders": read_table(base / f"{split}_clinical_orders.csv"),
    }


def _assemble_split_features(
    split: str,
    ids: pd.Series,
    tables: Dict[str, pd.DataFrame],
    raw_tables: Dict[str, Optional[pd.DataFrame]],
    demo_feat: pd.DataFrame,
    drifted: Set[str],
    quantile_mappers: Dict[str, Dict[str, Any]],
    baseline_scale: str,
    preproc_dir: Optional[Path],
    keep_preproc_groups: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, pd.Series]]:
    """Build one split's full deduplicated feature frame (0-8 h / t=0 only)."""
    events = raw_tables.get("numeric")
    if events is None:
        events = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    events = clean_numeric_events(events)

    parts: List[pd.DataFrame] = []
    blocks: Dict[str, str] = {}

    demo = demo_feat.reindex(ids).copy()
    parts.append(demo)
    for c in demo.columns:
        blocks[c] = "demo"

    si_feat, si_blocks, si_lookup = si_base_block(
        tables.get("baseline"), quantile_mappers, ids, drifted, baseline_scale
    )
    parts.append(si_feat)
    blocks.update(si_blocks)

    pharm = ahfs_rollup_block(tables.get("medications"), raw_tables.get("medication_admin"), ids)
    parts.append(pharm)
    for c in pharm.columns:
        blocks[c] = "pharm"

    gluc_parts = []
    if "lab_glur" not in drifted:
        gluc_parts.append(glucose_block(events, ids, ["lab_glur"], "glur"))
    if not any(v in drifted for v, _ in GLUCOSE_PAIRS):
        # "min" is provided canonically by glucose_cross_block (gluc_any_min_8h).
        gluc_parts.append(glucose_block(
            events, ids, [v for v, _ in GLUCOSE_PAIRS], "gluc_any",
            stats=("max", "last", "first", "mean", "std", "count", "slope",
                   "time_of_min_hr", "exp_weighted_last"),
        ))
    if "lab_glpoc" not in drifted:
        gluc_parts.append(glucose_block(events, ids, ["lab_glpoc"], "glpoc", stats=_REDUCED_GLUCOSE_STATS))
    gluc_parts.append(glucose_cross_block(events, ids))
    gluc = pd.concat(gluc_parts, axis=1)
    parts.append(gluc)
    for c in gluc.columns:
        blocks[c] = "glucose"

    ts_parts: List[pd.DataFrame] = []
    lab_vars = [v for v in CORE_LABS if v not in drifted]
    core = pd.concat([_ts_block(events, ids, v, ("last", "mean")) for v in lab_vars], axis=1) if lab_vars else pd.DataFrame(index=ids)
    if not core.empty:
        core["lab_draw_intensity_8h"] = core[[f"{v}_last_8h" for v in lab_vars]].notna().sum(axis=1).astype(float)
        ts_parts.append(core)
        for c in core.columns:
            blocks[c] = "core_labs"
    vital_vars = [v for v in VITALS if v not in drifted]
    vit = pd.concat([_ts_block(events, ids, v, ("last", "min", "max")) for v in vital_vars], axis=1) if vital_vars else pd.DataFrame(index=ids)
    if not vit.empty:
        ts_parts.append(vit)
        for c in vit.columns:
            blocks[c] = "vitals"
    if ts_parts:
        ts = pd.concat(ts_parts, axis=1)
        parts.append(ts)

    insul = insulin_glucose_coupling(raw_tables.get("medication_admin"), events, ids)
    parts.append(insul)
    for c in insul.columns:
        blocks[c] = "insulin_admin"

    orders = orders_block(raw_tables.get("clinical_orders"), ids)
    parts.append(orders)
    for c in orders.columns:
        blocks[c] = "orders"

    co0, co0_blocks = preproc_orders_window0_block(preproc_dir, split, ids, keep_preproc_groups)
    parts.append(co0)
    blocks.update(co0_blocks)

    interim = pd.concat(parts, axis=1)
    interim.index = ids
    interim = _dedupe_columns(interim)

    ahfs = {name: _num_col(interim, name).fillna(0.0) for name, _, _, _ in AHFS_CLASS_SPECS}
    synd = syndrome_block(interim, si_lookup, ahfs)
    parts.append(synd)
    for c in synd.columns:
        blocks[c] = "syndromes"

    feat = pd.concat(parts, axis=1)
    feat.index = ids
    feat = _dedupe_columns(feat)
    final_blocks: Dict[str, str] = {}
    for c in feat.columns:
        final_blocks[c] = blocks.get(c.split("__dup")[0], "unknown")
    feat = feat.apply(pd.to_numeric, errors="coerce")
    feat = feat.replace([np.inf, -np.inf], np.nan)
    return feat, final_blocks, si_lookup


def build_champion_bundle(
    cohort_dir: Path,
    raw_data_dir: Path,
    preproc_data_dir: Optional[Path] = None,
    verbose: bool = True,
) -> ChampionBundle:
    """Assemble the champion bundle from HDN cohort + raw tables (train/valid ONLY)."""

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    cohort_dir, raw_data_dir = Path(cohort_dir), Path(raw_data_dir)
    preproc = Path(preproc_data_dir) if preproc_data_dir is not None else None

    tables_by_split = {s: load_cohort_split(cohort_dir, s) for s in SPLITS}
    labels_by_split = {s: _labels_frame(tables_by_split[s]) for s in SPLITS}
    ids_by_split = {s: pd.Series(labels_by_split[s]["ENCOUNTER_NUM"], dtype="string") for s in SPLITS}
    n_by_split = {s: len(labels_by_split[s]) for s in SPLITS}
    y = {
        s: np.nan_to_num(
            pd.to_numeric(labels_by_split[s]["hypo_72h"], errors="coerce").to_numpy(dtype=float), nan=0.0
        ).astype(np.int64)
        for s in SPLITS
    }
    adm = {
        s: np.nan_to_num(
            pd.to_numeric(labels_by_split[s]["hypo_at_admission"], errors="coerce").to_numpy(dtype=float), nan=0.0
        ).astype(np.int64)
        for s in SPLITS
    }
    groups = {
        s: np.asarray(labels_by_split[s]["PATIENT_DK"].fillna("unknown").astype(str), dtype=object)
        for s in SPLITS
    }

    presence: Dict[str, Dict[str, Any]] = {s: {} for s in SPLITS}
    raw_by_split: Dict[str, Dict[str, Optional[pd.DataFrame]]] = {}
    for s in SPLITS:
        raw_by_split[s] = load_raw_split(raw_data_dir, s, presence[s])
        base = tables_by_split.get(s, {}).get("baseline")
        if base is not None and not base.empty:
            for c in base.columns:
                if c in ("ENCOUNTER_NUM", "PATIENT_DK"):
                    continue
                presence[s][f"baseline:{c}"] = int(pd.to_numeric(base[c], errors="coerce").notna().sum())

    presence_counts = {
        s: {var: (len(val) if isinstance(val, set) else int(val)) for var, val in presence[s].items()}
        for s in SPLITS
    }
    dropped_raw = compute_drift_drops(presence_counts, n_by_split)
    drifted: Set[str] = {d.split(":", 1)[1] if ":" in d else d for d in dropped_raw}
    log(f"[champion] stays train={n_by_split['train']} valid={n_by_split['valid']} | drift-dropped vars: {len(drifted)}")

    baseline_train = tables_by_split.get("train", {}).get("baseline")
    baseline_scale = detect_baseline_scale(baseline_train)
    cleaned_train_events = clean_numeric_events(raw_by_split["train"]["numeric"])
    quantile_mappers = fit_quantile_si_mappers(baseline_train, cleaned_train_events, baseline_scale)
    n_target = sum(1 for c in SI_TARGET_BASELINE_COLS if c in quantile_mappers)
    log(
        f"[champion] baseline scale: {baseline_scale} | quantile SI mappers: {len(quantile_mappers)} "
        f"({n_target}/{len(SI_TARGET_BASELINE_COLS)} target cols recovered)"
    )

    demo_feat, _ = build_demo_features(tables_by_split, {
        s: _load_encounters_split(preproc, raw_data_dir, cohort_dir, s) for s in SPLITS
    }, ids_by_split)

    keep_preproc_groups = _top_preproc_order_groups(preproc, n_by_split["train"])
    log(f"[champion] window-0 preproc order groups kept: {len(keep_preproc_groups)}")

    feats: Dict[str, pd.DataFrame] = {}
    blocks_by_split: Dict[str, Dict[str, str]] = {}
    for s in SPLITS:
        feat, blocks, _ = _assemble_split_features(
            split=s, ids=ids_by_split[s], tables=tables_by_split[s],
            raw_tables=raw_by_split[s], demo_feat=demo_feat[s], drifted=drifted,
            quantile_mappers=quantile_mappers, baseline_scale=baseline_scale,
            preproc_dir=preproc, keep_preproc_groups=keep_preproc_groups,
        )
        feats[s] = feat
        blocks_by_split[s] = blocks

    X_train = feats["train"].reset_index(drop=True)
    X_valid = feats["valid"].reset_index(drop=True)
    drop_ids = [c for c in X_train.columns if str(c) in _ID_COLUMNS]
    X_train = X_train.drop(columns=drop_ids, errors="ignore")
    X_valid = X_valid.drop(columns=drop_ids, errors="ignore")
    keep = [c for c in X_train.columns if X_train[c].notna().any()]
    X_train = X_train.loc[:, keep]
    X_valid = X_valid.reindex(columns=keep)
    X_train.columns = [str(c) for c in X_train.columns]
    X_valid.columns = [str(c) for c in X_valid.columns]
    log(f"[champion] deduplicated feature matrix: {X_train.shape[1]} columns x {len(X_train)} train stays")

    floor_flags: Dict[str, np.ndarray] = {}
    for s in SPLITS:
        events = raw_by_split[s]["numeric"]
        if events is None:
            events = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
        floor_flags[s] = _floor_flags(clean_numeric_events(events), ids_by_split[s])

    aux_train: Dict[str, np.ndarray] = {}
    glucose_72h, censor_times = _read_numeric_chunks_aux(raw_data_dir / "train" / "train_numeric_variables.csv")
    aux_train.update(build_aux_targets(glucose_72h, censor_times, ids_by_split["train"], y["train"]))
    glucose_72h_v, censor_v = _read_numeric_chunks_aux(raw_data_dir / "valid" / "valid_numeric_variables.csv")
    aux_valid_glucose = build_aux_targets(glucose_72h_v, censor_v, ids_by_split["valid"], y["valid"])
    pre_aux_tr = load_preproc_aux(preproc, "train", ids_by_split["train"])
    pre_aux_va = load_preproc_aux(preproc, "valid", ids_by_split["valid"])
    aux_train.update(pre_aux_tr)
    aux_valid = {**aux_valid_glucose, **pre_aux_va}
    log(
        f"[champion] aux targets: {len(aux_train)} train | "
        f"aux_sepsis_72={'yes' if np.isfinite(aux_train.get('aux_sepsis_72', np.full(1, np.nan))).any() else 'skipped'} | "
        f"aux_outcome_all_72={'yes' if np.isfinite(aux_train.get('aux_outcome_all_72', np.full(1, np.nan))).any() else 'skipped'}"
    )

    feature_groups: Dict[str, List[str]] = {}
    for c in X_train.columns:
        grp = blocks_by_split["train"].get(c, "unknown")
        feature_groups.setdefault(grp, []).append(c)

    log(
        f"[champion] positives train={int(y['train'].sum())} valid={int(y['valid'].sum())} | "
        f"glur<4 floor train={int(floor_flags['train'].sum())} valid={int(floor_flags['valid'].sum())}"
    )
    return ChampionBundle(
        X_train=X_train, X_valid=X_valid, y_train=y["train"], y_valid=y["valid"],
        groups_train=groups["train"], groups_valid=groups["valid"],
        adm_hypo_train=adm["train"], adm_hypo_valid=adm["valid"],
        glur_lt4_8h_train=floor_flags["train"], glur_lt4_8h_valid=floor_flags["valid"],
        aux_train=aux_train, aux_valid=aux_valid, feature_groups=feature_groups,
        quantile_mappers=quantile_mappers,
        ids_train=ids_by_split["train"], ids_valid=ids_by_split["valid"],
        raw_events_train=clean_numeric_events(raw_by_split["train"]["numeric"]),
        raw_events_valid=clean_numeric_events(raw_by_split["valid"]["numeric"]),
    )


# ---------------------------------------------------------------------------
# Model engine: uniform wrappers + auto-detected base learners
# ---------------------------------------------------------------------------


class _Model:
    __slots__ = ("name", "kind", "_fn", "info")

    def __init__(self, name: str, kind: str, fn: Callable[[np.ndarray], np.ndarray],
                 info: Optional[Dict[str, Any]] = None):
        self.name = name
        self.kind = kind
        self._fn = fn
        self.info = info or {}

    def predict(self, X: Any) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[0] == 0:
            return np.array([], dtype=float)
        p = np.asarray(self._fn(X), dtype=float).ravel()
        p = np.where(np.isfinite(p), p, 0.5)
        return np.clip(p, _P_MIN, 1.0 - _P_MIN)

    def predict_logit(self, X: Any) -> np.ndarray:
        return _logit(self.predict(X))


class _Constant(_Model):
    def __init__(self, name: str, p: float):
        p = float(np.clip(p, _P_MIN, 1.0 - _P_MIN))
        super().__init__(name, "constant", lambda X, _p=p: np.full(X.shape[0], _p), {"constant_p": p})


class _Reg:
    __slots__ = ("name", "_fn", "info")

    def __init__(self, name: str, fn: Callable[[np.ndarray], np.ndarray],
                 info: Optional[Dict[str, Any]] = None):
        self.name = name
        self._fn = fn
        self.info = info or {}

    def predict(self, X: Any) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[0] == 0:
            return np.array([], dtype=float)
        out = np.asarray(self._fn(X), dtype=float).ravel()
        return np.where(np.isfinite(out), out, 0.0)


def _fit_logreg(Xtr: np.ndarray, ytr: np.ndarray, C: float, seed: int, name: str) -> _Model:
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) == 0:
        return _Constant(name, 0.05)
    if len(np.unique(y)) < 2 or len(y) < 25:
        return _Constant(name, float(np.clip(y.mean(), 0.01, 0.99)))
    X = np.asarray(Xtr, dtype=float)
    med = _median_stats(X)
    Xf = _impute(X, med)
    lo, hi = _winsor_bounds(Xf)
    Xw = np.clip(Xf, lo, hi)
    sc = RobustScaler().fit(Xw)
    Z = sc.transform(Xw)
    clf = LogisticRegression(**_logreg_kwargs(C, "l2", seed, 4000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(Z, y)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        Xn = _impute(np.asarray(Xn, dtype=float), med)
        Xn = np.clip(Xn, lo, hi)
        return clf.predict_proba(sc.transform(Xn))[:, 1]

    return _Model(name, "logreg", _fn, {
        "C": float(C), "impute_medians": [float(v) for v in med],
        "scaler_center": [float(v) for v in sc.center_],
        "scaler_scale": [float(v) if np.isfinite(v) and v != 0 else 1.0 for v in sc.scale_],
        "coefficients": [float(v) for v in np.asarray(clf.coef_, dtype=float).ravel()],
        "intercept": float(np.asarray(clf.intercept_).ravel()[0]),
        "winsor_lo": [float(v) for v in lo], "winsor_hi": [float(v) for v in hi],
    })


def _fit_hgb_clf(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str,
                 max_depth: int = 2, min_samples_leaf: int = 25, l2: float = 8.0,
                 lr: float = 0.05, max_iter: int = 180) -> Optional[_Model]:
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None
    X = np.asarray(Xtr, dtype=float)
    med = _median_stats(X)
    Xf = _impute(X, med)
    est = HistGradientBoostingClassifier(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf, l2_regularization=l2,
        learning_rate=lr, max_iter=max_iter, early_stopping=False, random_state=seed,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, y)
    except Exception:
        return None

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return est.predict_proba(_impute(np.asarray(Xn, dtype=float), med))[:, 1]

    return _Model(name, "hgb", _fn)


def _fit_xgb_clf(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str, **ov: Any) -> Optional[_Model]:
    if not _HAS_XGB:
        return None
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None
    med = _median_stats(Xtr)
    Xf = _impute(np.asarray(Xtr, dtype=float), med)
    params: Dict[str, Any] = dict(
        max_depth=2, min_child_weight=15, reg_lambda=12.0, reg_alpha=1.0,
        subsample=0.75, colsample_bytree=0.6, learning_rate=0.03, n_estimators=250,
        eval_metric="logloss", random_state=seed, n_jobs=2, tree_method="hist", verbosity=0,
    )
    params.update(ov)
    try:
        est = _xgb.XGBClassifier(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, y)
    except Exception:
        return None

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return est.predict_proba(_impute(np.asarray(Xn, dtype=float), med))[:, 1]

    return _Model(name, "xgboost", _fn)


def _fit_lgbm_clf(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str, **ov: Any) -> Optional[_Model]:
    if not _HAS_LGBM:
        return None
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None
    med = _median_stats(Xtr)
    Xf = _impute(np.asarray(Xtr, dtype=float), med)
    params: Dict[str, Any] = dict(
        max_depth=3, num_leaves=7, min_child_samples=35, reg_lambda=10.0,
        subsample=0.75, subsample_freq=1, colsample_bytree=0.6, learning_rate=0.03,
        n_estimators=250, verbose=-1, random_state=seed, n_jobs=2,
    )
    params.update(ov)
    try:
        est = _lgb.LGBMClassifier(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, y)
    except Exception:
        return None

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return est.predict_proba(_impute(np.asarray(Xn, dtype=float), med))[:, 1]

    return _Model(name, "lightgbm", _fn)


def _fit_cat_clf(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str, **ov: Any) -> Optional[_Model]:
    if not _HAS_CAT:
        return None
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None
    med = _median_stats(Xtr)
    Xf = _impute(np.asarray(Xtr, dtype=float), med)
    params: Dict[str, Any] = dict(
        depth=4, l2_leaf_reg=12.0, learning_rate=0.03, iterations=300,
        verbose=0, random_seed=seed, allow_writing_files=False, thread_count=2,
    )
    params.update(ov)
    try:
        est = _cat.CatBoostClassifier(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, y)
    except Exception:
        return None

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return est.predict_proba(_impute(np.asarray(Xn, dtype=float), med))[:, 1]

    return _Model(name, "catboost", _fn)


def _fit_ridge(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str, alpha: float = 10.0) -> _Reg:
    y = np.asarray(ytr, dtype=float).ravel()
    m = np.isfinite(y)
    if m.sum() < 20:
        c = float(np.nanmedian(y)) if m.any() else 0.0
        return _Reg(name, lambda X, _c=c: np.full(X.shape[0], _c), {"constant": c})
    X = np.asarray(Xtr, dtype=float)[m]
    yy = y[m]
    med = _median_stats(X)
    Xf = _impute(X, med)
    lo, hi = _winsor_bounds(Xf)
    Xw = np.clip(Xf, lo, hi)
    sc = StandardScaler().fit(Xw)
    est = Ridge(alpha=alpha, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(sc.transform(Xw), yy)
    span = float(np.nanmax(yy) - np.nanmin(yy)) if len(yy) else 1.0
    margin = max(0.1, 0.25 * span)
    c_lo, c_hi = float(np.nanmin(yy) - margin), float(np.nanmax(yy) + margin)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        Xn = _impute(np.asarray(Xn, dtype=float), med)
        Xn = np.clip(Xn, lo, hi)
        return np.clip(est.predict(sc.transform(Xn)), c_lo, c_hi)

    return _Reg(name, _fn, {"alpha": float(alpha)})


def _fit_hgb_reg(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str,
                 max_depth: int = 2, min_samples_leaf: int = 25, l2: float = 8.0,
                 lr: float = 0.05, max_iter: int = 180) -> _Reg:
    y = np.asarray(ytr, dtype=float).ravel()
    m = np.isfinite(y)
    if m.sum() < 20:
        c = float(np.nanmedian(y)) if m.any() else 0.0
        return _Reg(name, lambda X, _c=c: np.full(X.shape[0], _c), {"constant": c})
    X = np.asarray(Xtr, dtype=float)[m]
    yy = y[m]
    med = _median_stats(X)
    Xf = _impute(X, med)
    est = HistGradientBoostingRegressor(
        loss="squared_error", max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        l2_regularization=l2, learning_rate=lr, max_iter=max_iter,
        early_stopping=False, random_state=seed,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, yy)
    except Exception:
        c = float(np.nanmedian(yy))
        return _Reg(name, lambda X, _c=c: np.full(X.shape[0], _c), {"constant": c})
    span = float(np.nanmax(yy) - np.nanmin(yy)) if len(yy) else 1.0
    margin = max(0.1, 0.25 * span)
    c_lo, c_hi = float(np.nanmin(yy) - margin), float(np.nanmax(yy) + margin)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return np.clip(est.predict(_impute(np.asarray(Xn, dtype=float), med)), c_lo, c_hi)

    return _Reg(name, _fn)


def _fit_classifier_blend(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str) -> _Model:
    """LogReg + shallow HGB (+ optional XGB/LGBM/Cat) equal-logit blend."""
    y = np.asarray(ytr).astype(int).ravel()
    if len(np.unique(y)) < 2 or len(y) < 25:
        return _Constant(name, float(np.clip(y.mean() if len(y) else 0.05, 0.01, 0.99)))
    members: List[_Model] = [_fit_logreg(Xtr, y, 0.08, seed, f"{name}_lr")]
    hgb = _fit_hgb_clf(Xtr, y, seed, f"{name}_hgb")
    if hgb is not None:
        members.append(hgb)
    for fitter, tag in ((_fit_xgb_clf, "xgb"), (_fit_lgbm_clf, "lgbm"), (_fit_cat_clf, "cat")):
        m = fitter(Xtr, y, seed, f"{name}_{tag}")
        if m is not None:
            members.append(m)
    if len(members) == 1:
        return members[0]

    def _fn(X: np.ndarray) -> np.ndarray:
        zs = [_logit(m.predict(X)) for m in members]
        return _sigmoid(np.mean(np.vstack(zs), axis=0))

    return _Model(name, "blend", _fn, {"members": [m.name for m in members]})


def _fit_regressor_blend(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str) -> _Reg:
    y = np.asarray(ytr, dtype=float).ravel()
    m = np.isfinite(y)
    if m.sum() < 20:
        c = float(np.nanmedian(y)) if m.any() else 0.0
        return _Reg(name, lambda X, _c=c: np.full(X.shape[0], _c), {"constant": c})
    X = np.asarray(Xtr, dtype=float)[m]
    yy = y[m]
    members: List[_Reg] = [_fit_ridge(X, yy, seed, f"{name}_ridge")]
    members.append(_fit_hgb_reg(X, yy, seed, f"{name}_hgb"))

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return np.mean(np.vstack([r.predict(Xn) for r in members]), axis=0)

    return _Reg(name, _fn, {"members": [r.name for r in members]})


def active_boosting_libraries() -> Dict[str, bool]:
    return {"xgboost": bool(_HAS_XGB), "lightgbm": bool(_HAS_LGBM), "catboost": bool(_HAS_CAT)}


# ---------------------------------------------------------------------------
# Fold-local consensus feature ranking + selection
# ---------------------------------------------------------------------------

_CORE_RE = re.compile(
    r"glur|glpoc|glucose|gluc|lab_cr|(^|_)creat|urea|egfr|bun|"
    r"insulin|antidiabetic|syndrom|ahfs", re.IGNORECASE,
)
_GLUCOSE_RE = re.compile(r"glur|glpoc|glucose|gluc", re.IGNORECASE)
_RENAL_RE = re.compile(r"lab_cr|(^|_)creat|urea|egfr|bun|kdigo|aki", re.IGNORECASE)
_INSULIN_RE = re.compile(r"insulin|antidiabetic|sulf|gliclaz|sliding", re.IGNORECASE)
_SYNDROME_RE = re.compile(
    r"syndrom|ahfs|npo|fast|sepsis|sirs|qsofa|shock|renal|starvation|glycogen|"
    r"hyperk|egfr|score|index|dextrose|polypharmacy", re.IGNORECASE,
)


def _consensus_ranking(X_df: pd.DataFrame, y: np.ndarray, seed: int = SEED) -> pd.DataFrame:
    cols = [str(c) for c in X_df.columns]
    X = np.asarray(X_df.to_numpy(dtype=float, copy=False), dtype=float)
    y = np.asarray(y).astype(int).ravel()
    n, p = X.shape
    empty = pd.DataFrame(columns=["feature", "auc", "auc_strength", "spearman", "l1", "score"])
    if p == 0 or n == 0:
        return empty
    finite = np.isfinite(X)
    counts = finite.sum(axis=0)
    med = _median_stats(X)
    Xf = _impute(X, med)
    auc = np.full(p, 0.5, dtype=float)
    spear = np.zeros(p, dtype=float)
    l1 = np.zeros(p, dtype=float)
    if len(np.unique(y)) > 1:
        R = stats.rankdata(Xf, axis=0)
        n1, n0 = int(y.sum()), int(n - y.sum())
        if n1 > 0 and n0 > 0:
            auc = (R[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
            auc = np.where(counts >= 10, auc, 0.5)
        Rc = R - R.mean(axis=0, keepdims=True)
        yc = y.astype(float) - float(y.mean())
        den = np.sqrt((Rc**2).sum(axis=0) * float((yc**2).sum()))
        with np.errstate(invalid="ignore", divide="ignore"):
            spear = np.where(den > 0, (Rc * yc[:, None]).sum(axis=0) / np.maximum(den, 1e-12), 0.0)
        try:
            sd = Xf.std(axis=0)
            sd = np.where(sd > 0, sd, 1.0)
            Z = (Xf - Xf.mean(axis=0)) / sd
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                l1m = LogisticRegression(**_logreg_kwargs(0.05, "l1", seed, 300))
                l1m.fit(Z, y)
            l1 = np.abs(np.asarray(l1m.coef_, dtype=float).ravel())
        except Exception:
            l1 = np.zeros(p)
    strength = np.abs(np.nan_to_num(auc, nan=0.5) - 0.5)
    var = np.nan_to_num(Xf.var(axis=0), nan=0.0)
    score = (
        0.45 * _rank_pct(strength) + 0.20 * _rank_pct(np.abs(spear))
        + 0.30 * _rank_pct(l1) + 0.05 * _rank_pct(var)
    )
    frame = pd.DataFrame({
        "feature": cols, "auc": auc, "auc_strength": strength,
        "spearman": spear, "l1": l1, "score": score,
    })
    return frame.sort_values(["score", "auc_strength"], ascending=False).reset_index(drop=True)


def _select_features(
    X_df: pd.DataFrame, y: np.ndarray, K: int, seed: int = SEED,
    ranking: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    rank = ranking if ranking is not None else _consensus_ranking(X_df, y, seed)
    ranked = [str(c) for c in rank["feature"].tolist()]
    if not ranked:
        return {"features": [], "ranked": [], "ranking": rank, "K": 0}
    k_eff = int(min(max(4, int(K)), len(ranked)))
    core = [c for c in ranked if _CORE_RE.search(c)]
    core_pick = core[: min(len(core), max(4, k_eff // 3))]
    core_set = set(core_pick)
    rest = [c for c in ranked if c not in core_set]
    final = core_pick + rest[: max(0, k_eff - len(core_pick))]
    if not final:
        final = ranked[:k_eff]
    return {"features": final, "ranked": ranked, "ranking": rank, "K": len(final)}


def _top_raw_meta(cols: Sequence[str], ranked: Sequence[str], k: int) -> List[str]:
    colset = set(cols)
    picked: List[str] = []
    for c in ranked:
        if c not in colset:
            continue
        if _GLUCOSE_RE.search(c) or _RENAL_RE.search(c) or _INSULIN_RE.search(c) or _SYNDROME_RE.search(c):
            if c not in picked:
                picked.append(c)
        if len(picked) >= k:
            break
    for c in cols:
        if len(picked) >= k:
            break
        if c not in picked:
            picked.append(c)
    return picked[:k]


# ---------------------------------------------------------------------------
# CV helpers, blend weights, Platt
# ---------------------------------------------------------------------------


def _inner_cv(y: np.ndarray, n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    y = np.asarray(y).astype(int).ravel()
    n = len(y)
    if n < 8:
        return [(np.arange(n), np.arange(n))]
    k = int(max(2, min(int(n_splits), max(2, n // 40))))
    counts = np.bincount(y, minlength=2) if n else np.array([0, 0])
    Xdummy = np.zeros((n, 1))
    splitter: Any = (
        StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        if counts.min() >= k and n >= k * 8 else KFold(n_splits=k, shuffle=True, random_state=seed)
    )
    try:
        return [(np.asarray(a), np.asarray(b)) for a, b in splitter.split(Xdummy, y)]
    except Exception:
        return [(np.arange(n), np.arange(n))]


def make_cv_splits(y: Any, groups: Any, n_splits: int = 5, seed: int = SEED) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Leakage-safe ``(train_idx, valid_idx)`` pairs grouped by PATIENT_DK."""
    y = np.asarray(y).ravel()
    y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    y = np.nan_to_num(y, nan=0.0).astype(int)
    n = len(y)
    if n < 4:
        idx = np.arange(n)
        return [(idx, idx.copy())]
    g = np.asarray(groups).ravel() if groups is not None else np.arange(n)
    if len(g) != n:
        g = np.arange(n)
    groups_arr = np.array([str(x) for x in g], dtype=object)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    k = int(max(2, min(int(n_splits), n // 4)))
    k = min(k, max(2, min(n_pos, n_neg)) if min(n_pos, n_neg) >= 2 else max(2, n // 4))
    k = max(2, min(k, n - 1))
    Xdummy = np.zeros((n, 1))
    if SGKF is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sg = SGKF(n_splits=k, shuffle=True, random_state=seed)
                out = [(np.asarray(a), np.asarray(b)) for a, b in sg.split(Xdummy, y, groups_arr)]
            if out:
                return out
        except Exception:
            pass
    try:
        from sklearn.model_selection import GroupKFold
        gk = GroupKFold(n_splits=k)
        return [(np.asarray(a), np.asarray(b)) for a, b in gk.split(Xdummy, y, groups_arr)]
    except Exception:
        pass
    from sklearn.model_selection import StratifiedKFold
    sk = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(np.asarray(a), np.asarray(b)) for a, b in sk.split(Xdummy, y)]


def _fit_platt(z: np.ndarray, y: np.ndarray, seed: int = SEED) -> Tuple[float, float]:
    z = np.asarray(z, dtype=float).ravel()
    y = np.asarray(y).astype(int).ravel()
    m = np.isfinite(z) & np.isfinite(y)
    if m.sum() < 30 or len(np.unique(y[m])) < 2:
        return 1.0, 0.0
    zc = np.clip(z[m], -40.0, 40.0)
    try:
        lr = LogisticRegression(**_logreg_kwargs(1e6, "l2", seed, 2000))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr.fit(zc.reshape(-1, 1), y[m])
        a = float(np.asarray(lr.coef_).ravel()[0])
        b = float(np.asarray(lr.intercept_).ravel()[0])
    except Exception:
        return 1.0, 0.0
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0.02:
        return 1.0, 0.0
    return a, b


def _apply_platt(z: np.ndarray, a: float, b: float) -> np.ndarray:
    return _sigmoid(float(a) * np.asarray(z, dtype=float) + float(b))


def _inverse_logloss_weights(
    logits: Dict[str, np.ndarray], y: np.ndarray, shrink: float = 0.5, temperature: float = 0.05,
) -> Dict[str, float]:
    y = np.asarray(y).astype(int).ravel()
    lls: Dict[str, float] = {}
    for name, z in logits.items():
        z = np.asarray(z, dtype=float).ravel()
        m = np.isfinite(z)
        if m.sum() < 10:
            continue
        ll = _logloss(y[m], _sigmoid(z[m]))
        if np.isfinite(ll):
            lls[name] = float(ll)
    names = list(logits)
    uniform = 1.0 / max(len(names), 1)
    if not lls:
        return {n: uniform for n in names}
    best = min(lls.values())
    raw = {n: math.exp(-(lls[n] - best) / temperature) if n in lls else 0.0 for n in names}
    total = sum(raw.values())
    if total <= 0:
        return {n: uniform for n in names}
    w = {n: raw[n] / total for n in names}
    return {n: (1.0 - shrink) * w[n] + shrink * uniform for n in names}


def _blend_weighted(logits: Dict[str, np.ndarray], weights: Dict[str, float], n: int) -> np.ndarray:
    acc = np.zeros(n, dtype=float)
    denom = np.zeros(n, dtype=float)
    for name, z in logits.items():
        w = float(weights.get(name, 0.0))
        if w <= 0:
            continue
        z = np.asarray(z, dtype=float).ravel()
        m = np.isfinite(z)
        acc[m] += w * z[m]
        denom[m] += w
    denom = np.where(denom > 0, denom, 1.0)
    return acc / denom


def _optimize_weights(L: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    m = int(L.shape[0])
    u = np.full(m, 1.0 / max(m, 1))

    def _obj(w: np.ndarray) -> float:
        p = _sigmoid(L.T @ w)
        return _logloss(y, p) + 0.5 * float(np.sum((w - u) ** 2))

    try:
        from scipy.optimize import minimize
        res = minimize(
            _obj, u.copy(), method="SLSQP", bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
            options={"maxiter": 250, "ftol": 1e-10},
        )
        w = np.asarray(res.x, dtype=float)
        if np.isfinite(w).all() and w.sum() > 0:
            w = np.clip(w, 0.0, None)
            return w / w.sum()
    except Exception:
        pass
    rng = np.random.default_rng(seed)
    cands = [u] + [np.eye(m)[j] for j in range(m)] + [rng.dirichlet(np.ones(m)) for _ in range(200)]
    best_w, best_s = u, np.inf
    for w in cands:
        s = _obj(np.asarray(w, dtype=float))
        if np.isfinite(s) and s < best_s:
            best_s, best_w = s, np.asarray(w, dtype=float)
    return best_w


# ---------------------------------------------------------------------------
# C1 — 9-head super hurdle (7 glucose aux + sepsis + outcome aux)
# ---------------------------------------------------------------------------

C1_K = 45
C1_RAW_META = 10

_META_NAMES: Tuple[str, ...] = (
    "logit_p_has_glur", "pred_log_min_glur", "pred_log_min_glpoc",
    "logit_p_hypo_given_draw", "logit_p_aux_any_hypo", "logit_p_soft_lt5",
    "logit_p_soft_any_lt45", "logit_p_aux_sepsis_72", "logit_p_aux_outcome_all_72",
    "logit_p_draw_x_cond", "logit_p_draw_x_soft_lt5",
)


def _binary_fill(arr: np.ndarray, default: float = 0.0) -> np.ndarray:
    a = np.asarray(arr, dtype=float).ravel()
    fill = float(np.nanmean(a)) if np.isfinite(a).any() else default
    return np.where(np.isfinite(a), (a >= 0.5).astype(float), float(np.clip(fill, 0.0, 1.0)))


def _fit_aux_models_v3(
    Xtr: np.ndarray, ytr: np.ndarray, aux: Dict[str, np.ndarray], seed: int,
) -> Dict[str, Any]:
    """Fit the 9 auxiliary heads A-I on one training block (train rows only)."""
    Xtr = np.asarray(Xtr, dtype=float)
    ytr = np.asarray(ytr).astype(int).ravel()
    n = len(ytr)

    def tgt(key: str) -> np.ndarray:
        return np.asarray(aux.get(key, np.full(n, np.nan)), dtype=float)

    has = tgt("has_glur_72h")
    has_bin = _binary_fill(has, default=1.0)
    a_model = _fit_classifier_blend(Xtr, has_bin, seed, "aux_A_has_glur")

    def _reg_head(key: str, name: str) -> Tuple[_Reg, bool]:
        t = tgt(key)
        m = np.isfinite(t)
        if m.sum() >= 40:
            return _fit_regressor_blend(Xtr[m], t[m], seed, name), True
        c = float(np.nanmedian(t)) if m.any() else 0.0
        return _Reg(name, lambda X, _c=c: np.full(X.shape[0], _c), {"constant": c}), False

    b_model, b_trained = _reg_head("log_min_glur_72h", "aux_B_log_min_glur")
    c_model, c_trained = _reg_head("log_min_glpoc_72h", "aux_C_log_min_glpoc")

    draw_mask = has_bin >= 0.5
    n_draw = int(draw_mask.sum())
    pos_draw = int(ytr[draw_mask].sum()) if n_draw else 0
    if n_draw >= 60 and pos_draw >= 8 and (n_draw - pos_draw) >= 8:
        d_model = _fit_classifier_blend(Xtr[draw_mask], ytr[draw_mask], seed, "aux_D_hypo_given_draw")
        d_subset = True
    else:
        d_model = _fit_classifier_blend(Xtr, ytr, seed, "aux_D_hypo_given_draw")
        d_subset = False

    def _bin_head(key: str, name: str) -> Tuple[_Model, bool]:
        t = tgt(key)
        if np.isfinite(t).sum() >= 20 and len(np.unique(t[np.isfinite(t)])) > 1:
            return _fit_classifier_blend(Xtr, _binary_fill(t), seed, name), True
        return _fit_classifier_blend(Xtr, ytr, seed, name), False

    e_model, e_trained = _bin_head("aux_any_hypo_72h", "aux_E_any_hypo")
    f_model, f_trained = _bin_head("aux_soft_glur_lt5_72h", "aux_F_soft_glur_lt5")
    g_model, g_trained = _bin_head("aux_soft_any_lt45_72h", "aux_G_soft_any_lt45")
    # NEW training-only auxiliary heads: sepsis / outcome (graceful fallback to y).
    h_model, h_trained = _bin_head("aux_sepsis_72", "aux_H_sepsis_72")
    i_model, i_trained = _bin_head("aux_outcome_all_72", "aux_I_outcome_all_72")
    return {
        "A": a_model, "B": b_model, "C": c_model, "D": d_model, "E": e_model,
        "F": f_model, "G": g_model, "H": h_model, "I": i_model,
        "flags": {
            "draw_subset": bool(d_subset),
            "reg_glur_trained": bool(b_trained), "reg_glpoc_trained": bool(c_trained),
            "any_hypo_trained": bool(e_trained), "soft_glur_trained": bool(f_trained),
            "soft_any_trained": bool(g_trained),
            "sepsis_aux_trained": bool(h_trained), "outcome_aux_trained": bool(i_trained),
        },
    }


def _meta_from_aux(models: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        return np.zeros((0, len(_META_NAMES)))
    p_a = models["A"].predict(X)
    p_d = models["D"].predict(X)
    p_f = models["F"].predict(X)
    return np.column_stack([
        _logit(p_a), models["B"].predict(X), models["C"].predict(X),
        _logit(p_d), _logit(models["E"].predict(X)), _logit(p_f),
        _logit(models["G"].predict(X)), _logit(models["H"].predict(X)),
        _logit(models["I"].predict(X)),
        _logit(np.clip(p_a * p_d, _P_MIN, 1.0 - _P_MIN)),
        _logit(np.clip(p_a * p_f, _P_MIN, 1.0 - _P_MIN)),
    ])


def _hurdle_inner_oof(
    X: np.ndarray, y: np.ndarray, aux: Dict[str, np.ndarray], seed: int, n_inner: int,
) -> np.ndarray:
    n = len(y)
    meta = np.full((n, len(_META_NAMES)), np.nan, dtype=float)
    for tr, va in _inner_cv(y, n_inner, seed):
        if len(tr) < 30:
            continue
        sub_aux = {k: np.asarray(v)[tr] for k, v in aux.items()}
        models = _fit_aux_models_v3(X[tr], y[tr], sub_aux, seed)
        meta[va] = _meta_from_aux(models, X[va])
    if np.isnan(meta).any():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            med = np.nanmedian(meta, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        bad = ~np.isfinite(meta)
        if bad.any():
            rows, cols = np.where(bad)
            meta[rows, cols] = med[cols]
    return meta


def _fit_meta_model(M: np.ndarray, y: np.ndarray, seed: int) -> _Model:
    return _fit_logreg(M, y, 0.2, seed, "hurdle_meta")


def _nested_meta_logits(M: np.ndarray, y: np.ndarray, seed: int, n_inner: int) -> np.ndarray:
    z = np.full(len(y), np.nan, dtype=float)
    for tr, va in _inner_cv(y, n_inner, seed):
        if len(np.unique(y[tr])) < 2:
            continue
        m = _fit_meta_model(M[tr], y[tr], seed)
        z[va] = m.predict_logit(M[va])
    if not np.isfinite(z).all():
        fill = _fit_meta_model(M, y, seed).predict_logit(M)
        z = np.where(np.isfinite(z), z, fill)
    return z


def run_c1_super_hurdle(
    X_df: pd.DataFrame, y: np.ndarray, aux: Dict[str, np.ndarray], floor: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    eval_sets: Dict[str, Tuple[pd.DataFrame, np.ndarray]],
    seed: int = SEED,
) -> Dict[str, Any]:
    """C1_super_hurdle_v3: Top-45 + 9 aux heads + inner-OOF meta + Platt + floor."""
    n = len(y)
    prior = float(np.clip(np.mean(y), 0.01, 0.5)) if n else 0.05
    oof = np.full(n, np.nan, dtype=float)
    eval_parts: Dict[str, List[np.ndarray]] = {k: [] for k in eval_sets}
    calib: List[Tuple[float, float]] = []
    aux_flags: Dict[str, Any] = {}

    for tr_idx, va_idx in splits:
        y_fold = y[tr_idx]
        if len(tr_idx) < 30 or len(np.unique(y_fold)) < 2:
            continue
        rank = _consensus_ranking(X_df.iloc[tr_idx], y_fold, seed)
        sel = _select_features(X_df.iloc[tr_idx], y_fold, C1_K, seed, ranking=rank)
        cols = sel["features"]
        if len(cols) < 3:
            continue
        Xall = X_df[cols].to_numpy(dtype=float)
        Xf_tr, Xf_va = Xall[tr_idx], Xall[va_idx]

        aux_fold = {k: np.asarray(v)[tr_idx] for k, v in aux.items()}
        raw_cols = _top_raw_meta(cols, sel["ranked"], C1_RAW_META)
        ridx = [cols.index(c) for c in raw_cols]
        lo, hi = _winsor_bounds(Xf_tr[:, ridx]) if ridx else (np.array([]), np.array([]))

        n_inner = 4 if len(tr_idx) >= 1200 else 3
        meta_inner = _hurdle_inner_oof(Xf_tr, y_fold, aux_fold, seed, n_inner)
        M_inner = (
            np.hstack([meta_inner, _clip_cols(Xf_tr[:, ridx], lo, hi)]) if ridx else meta_inner
        )
        meta_model = _fit_meta_model(M_inner, y_fold, seed)
        z_nested = _nested_meta_logits(M_inner, y_fold, seed, n_inner)
        a, b = _fit_platt(z_nested, y_fold, seed)

        models = _fit_aux_models_v3(Xf_tr, y_fold, aux_fold, seed)
        M_va = (
            np.hstack([_meta_from_aux(models, Xf_va), _clip_cols(Xf_va[:, ridx], lo, hi)]) if ridx
            else _meta_from_aux(models, Xf_va)
        )
        oof[va_idx] = _apply_platt(meta_model.predict_logit(M_va), a, b)

        for key, (X_eval_df, _) in eval_sets.items():
            X_full = X_eval_df[cols].to_numpy(dtype=float)
            M_full = (
                np.hstack([_meta_from_aux(models, X_full), _clip_cols(X_full[:, ridx], lo, hi)]) if ridx
                else _meta_from_aux(models, X_full)
            )
            eval_parts[key].append(_apply_platt(meta_model.predict_logit(M_full), a, b))
        calib.append((a, b))
        aux_flags = models["flags"]

    oof_raw = _finalize_prob(oof, n, prior)
    oof_prob = np.where(floor, np.maximum(oof_raw, _FLOOR_P), oof_raw)
    oof_prob = np.clip(oof_prob, _P_MIN, 1.0 - _P_MIN)
    eval_probs: Dict[str, np.ndarray] = {}
    for key, (X_eval_df, floor_eval) in eval_sets.items():
        n_e = len(X_eval_df)
        raw = _finalize_prob(
            np.mean(np.vstack(eval_parts[key]), axis=0) if eval_parts[key] else np.array([]),
            n_e, prior,
        )
        p = np.where(np.asarray(floor_eval, dtype=bool), np.maximum(raw, _FLOOR_P), raw)
        eval_probs[key] = np.clip(p, _P_MIN, 1.0 - _P_MIN)

    a_mean = float(np.mean([c[0] for c in calib])) if calib else 1.0
    b_mean = float(np.mean([c[1] for c in calib])) if calib else 0.0
    return {
        "name": "C1_super_hurdle_v3", "oof_prob": oof_prob, "eval_probs": eval_probs,
        "extra": {
            "K": C1_K, "meta_features": list(_META_NAMES), "aux_flags": aux_flags,
            "calibration": {"method": "platt", "a": a_mean, "b": b_mean},
            "floor_rate": float(np.mean(floor)) if n else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# C2 — pruned boosted ensemble (K in (35, 55))
# ---------------------------------------------------------------------------

C2_KS: Tuple[int, ...] = (35, 55)


def _fit_boosted_members(X: np.ndarray, y: np.ndarray, seed: int) -> Dict[str, _Model]:
    members: Dict[str, _Model] = {
        "lr005": _fit_logreg(X, y, 0.05, seed, "c2_lr005"),
        "lr02": _fit_logreg(X, y, 0.2, seed, "c2_lr02"),
    }
    hgb = _fit_hgb_clf(X, y, seed, "c2_hgb", max_depth=2, min_samples_leaf=30, l2=8.0, lr=0.03, max_iter=200)
    if hgb is not None:
        members["hgb"] = hgb
    for fitter, tag in ((_fit_xgb_clf, "xgb"), (_fit_lgbm_clf, "lgbm"), (_fit_cat_clf, "cat")):
        m = fitter(X, y, seed, f"c2_{tag}")
        if m is not None:
            members[tag] = m
    return members


def run_c2_pruned_boosted(
    X_df: pd.DataFrame, y: np.ndarray, floor: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    eval_sets: Dict[str, Tuple[pd.DataFrame, np.ndarray]],
    seed: int = SEED,
) -> Dict[str, Any]:
    """C2_pruned_boosted_v3: K in (35, 55) regularized boosted blend + Platt + floor."""
    n = len(y)
    prior = float(np.clip(np.mean(y), 0.01, 0.5)) if n else 0.05
    oof = np.full(n, np.nan, dtype=float)
    eval_parts: Dict[str, List[np.ndarray]] = {k: [] for k in eval_sets}
    calib: List[Tuple[float, float]] = []

    for tr_idx, va_idx in splits:
        y_fold = y[tr_idx]
        if len(tr_idx) < 30 or len(np.unique(y_fold)) < 2:
            continue
        rank = _consensus_ranking(X_df.iloc[tr_idx], y_fold, seed)
        n_inner = 3 if len(tr_idx) < 1500 else 4
        inner_folds = _inner_cv(y_fold, n_inner, seed)

        z_inner_parts: List[np.ndarray] = []
        z_va_parts: List[np.ndarray] = []
        z_eval_parts: Dict[str, List[np.ndarray]] = {k: [] for k in eval_sets}

        for K in C2_KS:
            sel = _select_features(X_df.iloc[tr_idx], y_fold, K, seed, ranking=rank)
            cols = sel["features"]
            if len(cols) < 3:
                continue
            Xall = X_df[cols].to_numpy(dtype=float)
            Xk_tr, Xk_va = Xall[tr_idx], Xall[va_idx]

            inner_preds: Dict[str, np.ndarray] = {}
            for itr, iva in inner_folds:
                if len(itr) < 30 or len(np.unique(y_fold[itr])) < 2:
                    continue
                mems = _fit_boosted_members(Xk_tr[itr], y_fold[itr], seed)
                for nm, m in mems.items():
                    arr = inner_preds.setdefault(nm, np.full(len(tr_idx), np.nan))
                    arr[iva] = m.predict(Xk_tr[iva])

            mems = _fit_boosted_members(Xk_tr, y_fold, seed)
            logits = {nm: _logit(inner_preds.get(nm, np.full(len(tr_idx), np.nan))) for nm in mems}
            weights = _inverse_logloss_weights(logits, y_fold, shrink=0.5)
            z_inner_parts.append(_blend_weighted(logits, weights, len(tr_idx)))
            z_va_parts.append(
                _blend_weighted({nm: _logit(m.predict(Xk_va)) for nm, m in mems.items()}, weights, len(va_idx))
            )
            for key, (X_eval_df, _) in eval_sets.items():
                Xk_eval = X_eval_df[cols].to_numpy(dtype=float)
                z_eval_parts[key].append(
                    _blend_weighted({nm: _logit(m.predict(Xk_eval)) for nm, m in mems.items()}, weights, len(X_eval_df))
                )
        if not z_va_parts:
            continue
        z_inner = np.mean(np.vstack(z_inner_parts), axis=0)
        z_va = np.mean(np.vstack(z_va_parts), axis=0)
        a, b = _fit_platt(z_inner, y_fold, seed)
        oof[va_idx] = _apply_platt(z_va, a, b)
        for key in eval_sets:
            z_eval = np.mean(np.vstack(z_eval_parts[key]), axis=0)
            eval_parts[key].append(_apply_platt(z_eval, a, b))
        calib.append((a, b))

    oof_raw = _finalize_prob(oof, n, prior)
    oof_prob = np.clip(np.where(floor, np.maximum(oof_raw, _FLOOR_P), oof_raw), _P_MIN, 1.0 - _P_MIN)
    eval_probs: Dict[str, np.ndarray] = {}
    for key, (X_eval_df, floor_eval) in eval_sets.items():
        raw = _finalize_prob(
            np.mean(np.vstack(eval_parts[key]), axis=0) if eval_parts[key] else np.array([]),
            len(X_eval_df), prior,
        )
        p = np.where(np.asarray(floor_eval, dtype=bool), np.maximum(raw, _FLOOR_P), raw)
        eval_probs[key] = np.clip(p, _P_MIN, 1.0 - _P_MIN)

    a_mean = float(np.mean([c[0] for c in calib])) if calib else 1.0
    b_mean = float(np.mean([c[1] for c in calib])) if calib else 0.0
    libs = [k for k, v in active_boosting_libraries().items() if v]
    return {
        "name": "C2_pruned_boosted_v3", "oof_prob": oof_prob, "eval_probs": eval_probs,
        "extra": {
            "K": list(C2_KS), "boosting_libraries": libs,
            "calibration": {"method": "platt", "a": a_mean, "b": b_mean},
            "floor_rate": float(np.mean(floor)) if n else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# C3 — 3-bin discrete-time survival + PCA/4-knot spline
# ---------------------------------------------------------------------------

C3_K = 45
_SURVIVAL_BINS: Tuple[Tuple[float, float], ...] = ((0.0, 8.0), (8.0, 24.0), (24.0, 72.0))


def _fit_hazard_models(
    X: np.ndarray, y: np.ndarray, event_time: np.ndarray, censor_time: np.ndarray, seed: int,
) -> List[_Model]:
    y = np.asarray(y).astype(int).ravel()
    et = np.asarray(event_time, dtype=float).ravel()
    ct = np.asarray(censor_time, dtype=float).ravel()
    obs = np.where(y == 1, et, ct)
    obs = np.where(np.isfinite(obs), obs, 72.0)
    obs = np.clip(obs, 0.5, 72.0)
    models: List[_Model] = []
    for i, (lo, hi) in enumerate(_SURVIVAL_BINS):
        at_risk = obs > lo
        last = i == len(_SURVIVAL_BINS) - 1
        in_bin = (obs >= lo) & ((obs <= hi) if last else (obs < hi))
        y_bin = ((y == 1) & in_bin).astype(int)
        n_risk = int(at_risk.sum())
        pos = int(y_bin[at_risk].sum()) if n_risk else 0
        if n_risk < 40 or pos < 3 or (n_risk - pos) < 3:
            base = float(pos / max(n_risk, 1))
            models.append(_Constant(f"hazard_{int(lo)}_{int(hi)}", float(np.clip(base, 0.01, 0.99))))
            continue
        models.append(_fit_classifier_blend(X[at_risk], y_bin[at_risk], seed, f"hazard_{int(lo)}_{int(hi)}"))
    return models


def _cif_from_hazards(models: Sequence[_Model], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    surv = np.ones(X.shape[0], dtype=float)
    for m in models:
        surv *= 1.0 - m.predict(X)
    return np.clip(1.0 - surv, _P_MIN, 1.0 - _P_MIN)


def _fit_pca_spline_model(
    Xtr: np.ndarray, ytr: np.ndarray, seed: int, spline_idx: Sequence[int],
) -> _Model:
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) < 30 or len(np.unique(y)) < 2:
        return _Constant("pca_spline", float(np.clip(y.mean() if len(y) else 0.05, 0.01, 0.99)))
    X = np.asarray(Xtr, dtype=float)
    med = _median_stats(X)
    Xf = _impute(X, med)
    lo, hi = _winsor_bounds(Xf)
    Xw = np.clip(Xf, lo, hi)
    sc = StandardScaler().fit(Xw)
    Z = sc.transform(Xw)
    n_comp = int(min(12, Z.shape[1], max(2, Z.shape[0] - 1)))
    pca = PCA(n_components=n_comp, random_state=seed)
    P = pca.fit_transform(Z)
    strengths = np.array([abs(_safe_auroc(y, P[:, j]) - 0.5) for j in range(P.shape[1])])
    strengths = np.nan_to_num(strengths, nan=0.0)
    order = np.argsort(-strengths)[: min(6, P.shape[1])]
    idx = [int(i) for i in spline_idx if 0 <= int(i) < Xw.shape[1]][:4]
    sp: Optional[SplineTransformer] = None
    if idx:
        sp = SplineTransformer(n_knots=4, degree=3, include_bias=False, extrapolation="constant")
        S = sp.fit_transform(Xw[:, idx])
    else:
        S = np.zeros((len(y), 0))
    D = np.hstack([P[:, order], S]) if S.size else P[:, order]
    clf = LogisticRegression(**_logreg_kwargs(0.2, "l2", seed, 4000))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(D, y)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        Xn = _impute(np.asarray(Xn, dtype=float), med)
        Xn = np.clip(Xn, lo, hi)
        Pn = pca.transform(sc.transform(Xn))
        parts = [Pn[:, order]]
        if sp is not None and idx:
            parts.append(sp.transform(Xn[:, idx]))
        return clf.predict_proba(np.hstack(parts))[:, 1]

    return _Model("pca_spline", "pca_spline", _fn)


def run_c3_survival_spline(
    X_df: pd.DataFrame, y: np.ndarray, aux: Dict[str, np.ndarray], floor: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    eval_sets: Dict[str, Tuple[pd.DataFrame, np.ndarray]],
    seed: int = SEED,
) -> Dict[str, Any]:
    """C3_survival_spline_v3: 3-bin hazard + PCA/spline blend + Platt + floor."""
    n = len(y)
    prior = float(np.clip(np.mean(y), 0.01, 0.5)) if n else 0.05
    et_all = np.asarray(aux.get("event_time_hr", np.full(n, np.nan)), dtype=float)
    ct_all = np.asarray(aux.get("censor_time_hr", np.full(n, np.nan)), dtype=float)
    has_survival = bool(np.isfinite(et_all).sum() >= 0.5 * max(n, 1))

    oof = np.full(n, np.nan, dtype=float)
    eval_parts: Dict[str, List[np.ndarray]] = {k: [] for k in eval_sets}
    calib: List[Tuple[float, float]] = []
    peak_bins: List[int] = []

    for tr_idx, va_idx in splits:
        y_fold = y[tr_idx]
        if len(tr_idx) < 30 or len(np.unique(y_fold)) < 2:
            continue
        rank = _consensus_ranking(X_df.iloc[tr_idx], y_fold, seed)
        sel = _select_features(X_df.iloc[tr_idx], y_fold, C3_K, seed, ranking=rank)
        cols = sel["features"]
        if len(cols) < 3:
            continue
        Xall = X_df[cols].to_numpy(dtype=float)
        Xk_tr, Xk_va = Xall[tr_idx], Xall[va_idx]
        spline_cols = _top_raw_meta(cols, sel["ranked"], 4)
        spline_idx = [cols.index(c) for c in spline_cols]
        n_inner = 3 if len(tr_idx) < 1500 else 4
        inner_folds = _inner_cv(y_fold, n_inner, seed)

        z_haz_inner = np.full(len(tr_idx), np.nan)
        z_spl_inner = np.full(len(tr_idx), np.nan)
        for itr, iva in inner_folds:
            if len(itr) < 30 or len(np.unique(y_fold[itr])) < 2:
                continue
            if has_survival:
                hz = _fit_hazard_models(
                    Xk_tr[itr], y_fold[itr], et_all[tr_idx][itr], ct_all[tr_idx][itr], seed
                )
                z_haz_inner[iva] = _logit(_cif_from_hazards(hz, Xk_tr[iva]))
            sp = _fit_pca_spline_model(Xk_tr[itr], y_fold[itr], seed, spline_idx)
            z_spl_inner[iva] = sp.predict_logit(Xk_tr[iva])

        z_haz_va = np.full(len(va_idx), np.nan)
        z_haz_eval: Dict[str, np.ndarray] = {k: np.full(len(Xe), np.nan) for k, (Xe, _) in eval_sets.items()}
        if has_survival:
            hazard_models = _fit_hazard_models(Xk_tr, y_fold, et_all[tr_idx], ct_all[tr_idx], seed)
            z_haz_va = _logit(_cif_from_hazards(hazard_models, Xk_va))
            for key, (X_eval_df, _) in eval_sets.items():
                z_haz_eval[key] = _logit(_cif_from_hazards(hazard_models, X_eval_df[cols].to_numpy(dtype=float)))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                peak = int(np.nanargmax([float(np.mean(m.predict(Xk_tr))) for m in hazard_models]))
            peak_bins.append(peak)

        spline_model = _fit_pca_spline_model(Xk_tr, y_fold, seed, spline_idx)
        z_spl_va = spline_model.predict_logit(Xk_va)
        z_spl_eval = {
            key: spline_model.predict_logit(X_eval_df[cols].to_numpy(dtype=float))
            for key, (X_eval_df, _) in eval_sets.items()
        }

        comp_logits: Dict[str, np.ndarray] = {"spline": z_spl_inner}
        if has_survival:
            comp_logits["hazard"] = z_haz_inner
        weights = _inverse_logloss_weights(comp_logits, y_fold, shrink=0.5)
        z_inner = _blend_weighted(comp_logits, weights, len(tr_idx))
        z_va_logits = {"spline": z_spl_va}
        if has_survival:
            z_va_logits["hazard"] = z_haz_va
        z_va = _blend_weighted(z_va_logits, weights, len(va_idx))
        a, b = _fit_platt(z_inner, y_fold, seed)
        oof[va_idx] = _apply_platt(z_va, a, b)
        for key in eval_sets:
            z_e_logits = {"spline": z_spl_eval[key]}
            if has_survival:
                z_e_logits["hazard"] = z_haz_eval[key]
            z_eval = _blend_weighted(z_e_logits, weights, len(z_spl_eval[key]))
            eval_parts[key].append(_apply_platt(z_eval, a, b))
        calib.append((a, b))

    oof_raw = _finalize_prob(oof, n, prior)
    oof_prob = np.clip(np.where(floor, np.maximum(oof_raw, _FLOOR_P), oof_raw), _P_MIN, 1.0 - _P_MIN)
    eval_probs: Dict[str, np.ndarray] = {}
    for key, (X_eval_df, floor_eval) in eval_sets.items():
        raw = _finalize_prob(
            np.mean(np.vstack(eval_parts[key]), axis=0) if eval_parts[key] else np.array([]),
            len(X_eval_df), prior,
        )
        p = np.where(np.asarray(floor_eval, dtype=bool), np.maximum(raw, _FLOOR_P), raw)
        eval_probs[key] = np.clip(p, _P_MIN, 1.0 - _P_MIN)

    a_mean = float(np.mean([c[0] for c in calib])) if calib else 1.0
    b_mean = float(np.mean([c[1] for c in calib])) if calib else 0.0
    peak_label = (
        f"[{int(_SURVIVAL_BINS[peak_bins[-1]][0])},{int(_SURVIVAL_BINS[peak_bins[-1]][1])})h"
        if peak_bins else "n/a"
    )
    return {
        "name": "C3_survival_spline_v3", "oof_prob": oof_prob, "eval_probs": eval_probs,
        "extra": {
            "survival_available": has_survival, "peak_bin_hr": peak_label,
            "calibration": {"method": "platt", "a": a_mean, "b": b_mean},
            "floor_rate": float(np.mean(floor)) if n else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# C_champion — Platt-only shrunk logit blend of C1 + C2 + C3 (+ conformal)
# ---------------------------------------------------------------------------


def conformal_calibration(
    y: np.ndarray, oof_prob: np.ndarray, alpha: float = _CONFORMAL_ALPHA,
) -> Dict[str, Any]:
    """90% split conformal on the probability scale + its logit-scale twin.

    * ``qhat``: the classic split-conformal 90% quantile of ``|p - y|`` on the
      probability scale.
    * ``conformal_halfwidth_logit``: the same probability half-width expressed
      on the logit scale at the median prediction — i.e. how many logit units
      the median calibrated probability moves by ``qhat`` probability points.
      This is the value ``stage1_engine._conformal_interval`` consumes
      (bounded to ``[0.2, 4.0]`` for sanity; the engine's hand-calibrated
      default is 0.55).
    """
    n = len(y)
    out: Dict[str, Any] = {"alpha": alpha, "qhat": None, "coverage_prob": None,
                           "conformal_halfwidth_logit": None,
                           "calibration_method": "platt"}
    if n == 0:
        return out
    p = np.asarray(oof_prob, dtype=float)
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    resid = np.abs(p - np.asarray(y, dtype=float))
    qhat = float(np.partition(resid, min(k, n) - 1)[min(k, n) - 1])
    qhat = float(min(max(qhat, 0.0), 1.0))
    lo = np.clip(p - qhat, 0.0, 1.0)
    hi = np.clip(p + qhat, 0.0, 1.0)
    out["qhat"] = qhat
    out["coverage_prob"] = float(np.mean((y >= lo) & (y <= hi)))

    p50 = float(np.clip(np.median(p), 1e-6, 1.0 - 1e-6))
    w = _logit(np.array([min(p50 + qhat, 1.0 - 1e-6)]))[0] - _logit(np.array([p50]))[0]
    out["conformal_halfwidth_logit"] = round(float(min(max(w, 0.2), 4.0)), 4)
    return out


def run_champion_ensemble(
    candidate_results: List[Dict[str, Any]],
    y: np.ndarray, floor: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    eval_sets: Dict[str, Tuple[pd.DataFrame, np.ndarray]],
    seed: int = SEED,
) -> Dict[str, Any]:
    """C_champion: Platt-only shrunk logit blend of C1 + C2 + C3.

    NO isotonic staircase ties, NO weak extra members: exactly the three
    strong candidates, weights shrunk 50% toward uniform, smooth Platt only.
    """
    if not candidate_results:
        raise ValueError("C_champion needs at least one candidate result")
    names = [str(r["name"]) for r in candidate_results]
    n = len(y)
    prior = float(np.clip(np.mean(y), 0.01, 0.5)) if n else 0.05
    m = len(candidate_results)

    L_oof = np.vstack([_logit(r["oof_prob"]) for r in candidate_results])
    uniform = np.full(m, 1.0 / m)

    oof_logits = np.full(n, np.nan, dtype=float)
    for tr_idx, va_idx in splits:
        if len(tr_idx) < 30 or len(np.unique(y[tr_idx])) < 2:
            continue
        w_opt = _optimize_weights(L_oof[:, tr_idx], y[tr_idx], seed)
        w_fold = 0.5 * w_opt + 0.5 * uniform
        z_tr = L_oof[:, tr_idx].T @ w_fold
        a, b = _fit_platt(z_tr, y[tr_idx], seed)
        oof_logits[va_idx] = a * (L_oof[:, va_idx].T @ w_fold) + b

    w_opt = _optimize_weights(L_oof, y, seed)
    w_final = 0.5 * w_opt + 0.5 * uniform
    z_oof = L_oof.T @ w_final
    a_final, b_final = _fit_platt(z_oof, y, seed)
    if not np.isfinite(oof_logits).all():
        fallback = a_final * z_oof + b_final
        oof_logits = np.where(np.isfinite(oof_logits), oof_logits, fallback)

    oof_prob = np.clip(_sigmoid(oof_logits), _P_MIN, 1.0 - _P_MIN)
    oof_prob = np.clip(np.where(floor, np.maximum(oof_prob, _FLOOR_P), oof_prob), _P_MIN, 1.0 - _P_MIN)

    eval_probs: Dict[str, np.ndarray] = {}
    for key, (X_eval_df, floor_eval) in eval_sets.items():
        n_e = len(X_eval_df)
        prior_e = prior
        L_val = np.vstack([
            _logit(_finalize_prob(r["eval_probs"].get(key, np.array([])), n_e, prior_e))
            for r in candidate_results
        ])
        z_val = L_val.T @ w_final
        p = _sigmoid(a_final * z_val + b_final)
        p = np.where(np.asarray(floor_eval, dtype=bool), np.maximum(p, _FLOOR_P), p)
        eval_probs[key] = np.clip(p, _P_MIN, 1.0 - _P_MIN)

    conformal = conformal_calibration(y, oof_prob)
    weights = {names[i]: float(w_final[i]) for i in range(m)}
    return {
        "name": "C_champion", "oof_prob": oof_prob, "eval_probs": eval_probs,
        "extra": {
            "base_models": names, "weights": weights, "shrinkage": 0.5,
            "calibration": {"method": "platt", "a": float(a_final), "b": float(b_final),
                            "isotonic_used": False},
            "conformal": conformal,
            "floor_rate": float(np.mean(floor)) if n else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# Native GlycoBridge exporter — stage1_model.json over the exact _TERM_SPEC
# ---------------------------------------------------------------------------
# The 20 engineered term names and transforms below mirror
# ``app/backend/stage1_engine.py`` (``_TERM_SPEC`` / ``_term_transforms``)
# EXACTLY, so ``load_exported_model()`` consumes the artifact with zero
# warnings.  ``_GLYCO_PRIOR`` is the engine's hand-calibrated fallback
# coefficient set, inlined here as the gentle clinical-sign prior.

_GLYCO_TERMS: Tuple[str, ...] = (
    "admission_glucose_low", "shr_relative_hypo", "egfr_low", "egfr_lt30",
    "insulin_x_renal", "sulfonylurea", "sulfonylurea_x_renal",
    "metformin_x_renal", "sglt2i_x_poor_po", "poor_po_intake",
    "days_poor_intake", "heart_failure_admission", "loop_diuretic_iv",
    "ntprobnp_log", "albumin_low", "age_decade", "hemoglobin_low",
    "potassium_high", "sex_female", "sodium_low",
)

_GLYCO_PRIOR: Dict[str, float] = {
    "admission_glucose_low": 0.06, "shr_relative_hypo": 0.47, "egfr_low": 0.35,
    "egfr_lt30": 0.30, "insulin_x_renal": 0.40, "sulfonylurea": 0.35,
    "sulfonylurea_x_renal": 1.03, "metformin_x_renal": 0.25,
    "sglt2i_x_poor_po": 0.32, "poor_po_intake": 0.28, "days_poor_intake": 0.05,
    "heart_failure_admission": 0.18, "loop_diuretic_iv": 0.15,
    "ntprobnp_log": 0.09, "albumin_low": 0.18, "age_decade": 0.06,
    "hemoglobin_low": 0.10, "potassium_high": 0.05, "sex_female": 0.10,
    "sodium_low": 0.05,
}

SHR_EAG_SLOPE = 1.59
SHR_EAG_INTERCEPT = -2.59


def _exporter_context(
    feat: pd.DataFrame, si_lookup: Dict[str, pd.Series], events: pd.DataFrame, ids: pd.Series,
) -> Dict[str, pd.Series]:
    """Per-stay SI values feeding the exact GlycoBridge term transforms."""
    idx = feat.index
    ctx: Dict[str, pd.Series] = {}

    gluc_first = _first_col(feat, ["glur_first_8h", "gluc_any_first_8h"])
    if gluc_first.isna().all():
        gluc_first = si_lookup.get("lab_glur", pd.Series(np.nan, index=idx))
    ctx["glucose"] = gluc_first

    hba1c = _per_stay_stat(events, "lab_hba1", "mean") * 100.0
    ctx["hba1c_pct"] = hba1c.reindex(idx) if not hba1c.empty else pd.Series(np.nan, index=idx)

    ctx["egfr"] = _first_col(feat, ["egfr_ckd_epi"])
    ins_admin = _num_col(feat, "ahfs_insulin_admin_8h").fillna(0.0)
    ins_onboard = _num_col(feat, "ahfs_insulin").fillna(0.0)
    ctx["insulin"] = (8.0 * ins_onboard + 4.0 * ins_admin).clip(upper=200.0)
    ctx["albumin"] = _si_or_event(feat, si_lookup, "lab_alb", ["lab_alb_last_8h", "lab_alb_mean_8h"])
    ctx["hemoglobin"] = _si_or_event(feat, si_lookup, "lab_hgb", ["lab_hgb_last_8h"])
    ctx["age"] = _num_col(feat, "demo_age")
    ctx["potassium"] = _si_or_event(feat, si_lookup, "lab_k", ["lab_k_last_8h", "lab_k_mean_8h"])
    ctx["sodium"] = _si_or_event(feat, si_lookup, "lab_na", ["lab_na_last_8h", "lab_na_mean_8h"])
    sex = _num_col(feat, "demo_sex")
    ctx["female"] = (sex == 0).astype(float).where(sex.notna())
    ctx["su"] = _num_col(feat, "ahfs_sulfonylurea").fillna(0.0)
    ctx["metformin"] = _num_col(feat, "ahfs_metformin").fillna(0.0)
    ctx["sglt2i"] = _num_col(feat, "ahfs_sglt2").fillna(0.0)
    npo = _num_col(feat, "order_diet_npo").fillna(0.0)
    ctx["poor_po"] = (npo > 0).astype(float)
    ctx["po_days"] = (1.5 * (npo > 0)).astype(float)
    ctx["hf"] = _num_col(feat, "ahfs_loop_diuretic").fillna(0.0)
    ctx["loop_iv"] = (_num_col(feat, "ahfs_loop_diuretic").fillna(0.0) > 0).astype(float)
    ctx["ntprobnp"] = _first_col(feat, ["lab_ntprobnp_last_8h"])
    return ctx


def _glyco_term_matrix(ctx: Dict[str, pd.Series]) -> pd.DataFrame:
    """EXACT ``_term_transforms`` from stage1_engine, computed per stay."""
    idx = ctx["glucose"].index
    glucose = ctx["glucose"]
    eag = SHR_EAG_SLOPE * ctx["hba1c_pct"] + SHR_EAG_INTERCEPT
    with np.errstate(invalid="ignore", divide="ignore"):
        shr = pd.Series(
            np.where(eag > 0, glucose / eag.replace(0, np.nan), 1.0), index=idx
        )
    egfr = ctx["egfr"]
    egfr_lt30 = (egfr < 30.0).astype(float).where(egfr.notna())
    insulin = ctx["insulin"]
    terms = {
        "admission_glucose_low": 6.0 - glucose,
        "shr_relative_hypo": 0.85 - shr,
        "egfr_low": (60.0 - egfr) / 60.0,
        "egfr_lt30": egfr_lt30,
        "insulin_x_renal": insulin * (30.0 / egfr.clip(lower=5.0)) / 25.0,
        "sulfonylurea": ctx["su"],
        "sulfonylurea_x_renal": ctx["su"] * egfr_lt30,
        "metformin_x_renal": ctx["metformin"] * egfr_lt30,
        "sglt2i_x_poor_po": ctx["sglt2i"] * ctx["poor_po"],
        "poor_po_intake": ctx["poor_po"],
        "days_poor_intake": ctx["po_days"].clip(upper=5.0) * ctx["poor_po"],
        "heart_failure_admission": ctx["hf"],
        "loop_diuretic_iv": ctx["loop_iv"],
        "ntprobnp_log": np.log(ctx["ntprobnp"].clip(lower=1.0) / 1500.0),
        "albumin_low": (38.0 - ctx["albumin"]) / 10.0,
        "age_decade": (ctx["age"] - 60.0) / 10.0,
        "hemoglobin_low": (130.0 - ctx["hemoglobin"]) / 100.0,
        "potassium_high": ctx["potassium"] - 4.2,
        "sex_female": ctx["female"],
        "sodium_low": (138.0 - ctx["sodium"]) / 10.0,
    }
    return pd.DataFrame(terms, index=idx)[list(_GLYCO_TERMS)]


def fit_glycobridge_linear(
    term_matrix: pd.DataFrame, y: np.ndarray,
    prior_lambda: float = 0.02, seed: int = SEED,
) -> Dict[str, Any]:
    """HDN-trained bounded L2 logistic fit over the exact clinical terms.

    Coefficients are bounded non-negative (every transform is written in the
    risk direction — clinically consistent signs) and gently shrunk toward the
    engine's hand-calibrated clinical prior (:data:`_GLYCO_PRIOR`).
    """
    cols = list(_GLYCO_TERMS)
    T = term_matrix[cols].apply(pd.to_numeric, errors="coerce")
    med = T.median()
    T = T.fillna(med).fillna(0.0)
    X = T.to_numpy(dtype=float)
    yv = np.asarray(y).astype(float).ravel()
    n, p = X.shape
    prior = np.array([_GLYCO_PRIOR[c] for c in cols], dtype=float)

    # Standardize-ish conditioning: terms are already O(1); keep raw scale so
    # the exported coefficients stay directly interpretable.
    def _unpack(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        return float(theta[0]), theta[1:]

    def _obj(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        b, w = _unpack(theta)
        z = np.clip(X @ w + b, -40.0, 40.0)
        pr = 1.0 / (1.0 + np.exp(-z))
        eps = 1e-9
        ll = -np.mean(yv * np.log(pr + eps) + (1.0 - yv) * np.log(1.0 - pr + eps))
        pen = prior_lambda * float(np.sum((w - prior) ** 2))
        grad_w = X.T @ (pr - yv) / max(n, 1) + 2.0 * prior_lambda * (w - prior)
        grad_b = float(np.mean(pr - yv))
        return ll + pen, np.concatenate([[grad_b], grad_w])

    from scipy.optimize import minimize

    theta0 = np.concatenate([[math.log(max(np.mean(yv), 1e-3) / max(1 - np.mean(yv), 1e-3)) - 1.5], prior.copy()])
    bounds = [(-30.0, 30.0)] + [(0.0, 30.0)] * p
    try:
        res = minimize(_obj, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 500, "ftol": 1e-10})
        theta = np.asarray(res.x, dtype=float)
        if np.isfinite(theta).all():
            b, w = _unpack(theta)
            w = np.clip(w, 0.0, 30.0)
            return {"intercept": float(b), "coefficients": {c: float(w[i]) for i, c in enumerate(cols)}}
    except Exception:
        pass
    return {
        "intercept": float(theta0[0]),
        "coefficients": {c: float(prior[i]) for i, c in enumerate(cols)},
    }


def export_glycobridge_model(
    bundle: "ChampionBundle",
    combined_cv_metrics: Dict[str, float],
    conformal_halfwidth_logit: float,
    n_combined: int,
) -> Dict[str, Any]:
    """Build the native GlycoBridge ``stage1_model.json`` artifact (zero-PHI)."""
    # Combined train + valid term matrix from the quantile-recovered SI values.
    frames: List[pd.DataFrame] = []
    ys: List[np.ndarray] = []
    for split in ("train", "valid"):
        X = getattr(bundle, f"X_{split}")
        ids = getattr(bundle, f"ids_{split}")
        if ids is None:
            ids = pd.Series(X.index.astype(str))
        feat = X.set_index(pd.Index(ids))
        si_lookup: Dict[str, pd.Series] = {}
        for c in feat.columns:
            if c.startswith("si_base_"):
                si_lookup[c[len("si_base_"):]] = feat[c]
        events = getattr(bundle, f"raw_events_{split}", None)
        if events is None:
            events = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
        ctx = _exporter_context(feat, si_lookup, events, ids)
        frames.append(_glyco_term_matrix(ctx))
        ys.append(np.asarray(getattr(bundle, f"y_{split}"), dtype=float))
    T = pd.concat(frames, ignore_index=True)
    y = np.concatenate(ys)
    fit = fit_glycobridge_linear(T, y)
    doc: Dict[str, Any] = {
        "model_type": "linear",
        "intercept": round(float(fit["intercept"]), 6),
        "coefficients": {k: round(float(v), 6) for k, v in fit["coefficients"].items()},
        "conformal_halfwidth_logit": round(float(conformal_halfwidth_logit), 4),
        "metadata": {
            "auroc": round(float(combined_cv_metrics.get("auroc", 0.0) or 0.0), 4),
            "auprc": round(float(combined_cv_metrics.get("auprc", 0.0) or 0.0), 4),
            "brier": round(float(combined_cv_metrics.get("brier", 0.0) or 0.0), 4),
            "ece": round(float(combined_cv_metrics.get("ece", 0.0) or 0.0), 4),
            "source": f"HDN GIM Stage 1 Champion v3 (n={n_combined}, 5-fold Grouped CV)",
        },
    }
    assert list(doc["coefficients"].keys()) == list(_GLYCO_TERMS)
    return doc


# ---------------------------------------------------------------------------
# Pipeline orchestration
# ---------------------------------------------------------------------------

CANDIDATE_NAMES = ("C1_super_hurdle_v3", "C2_pruned_boosted_v3", "C3_survival_spline_v3")
METRIC_COLS = ["cv_auroc", "cv_auprc", "cv_brier", "cv_ece"]
ARTIFACT_NAMES = [
    "leaderboard_v3.csv", "champion_summary.md", "champion_roc_cal.png",
    "conformal_calibration.json", "quantile_si_scalers.json", "stage1_model.json",
]


def _prepare_matrices(X_train: pd.DataFrame, X_other: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Numeric, ID-free, shared-column aligned train + other matrices."""
    Xtr = X_train.copy()
    Xot = (X_other.copy() if X_other is not None else pd.DataFrame())
    drop = [c for c in Xtr.columns if str(c) in _ID_COLUMNS or "ENCOUNTER" in str(c).upper()]
    Xtr = Xtr.drop(columns=drop, errors="ignore")
    Xot = Xot.drop(columns=[c for c in Xot.columns if str(c) in _ID_COLUMNS], errors="ignore")
    columns = list(Xtr.columns) + [c for c in Xot.columns if c not in Xtr.columns]
    Xtr = Xtr.reindex(columns=columns)
    Xot = Xot.reindex(columns=columns)
    Xtr = Xtr.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    Xot = Xot.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    keep = [c for c in Xtr.columns if Xtr[c].notna().any()]
    return Xtr.loc[:, keep], Xot.loc[:, keep]


def _run_all_candidates(
    X_df: pd.DataFrame, y: np.ndarray, aux: Dict[str, np.ndarray], floor: np.ndarray,
    splits: List[Tuple[np.ndarray, np.ndarray]],
    eval_sets: Dict[str, Tuple[pd.DataFrame, np.ndarray]], seed: int,
) -> List[Dict[str, Any]]:
    """Run C1 -> C2 -> C3, then the Platt-only C_champion blend."""
    results: List[Dict[str, Any]] = []
    c1 = run_c1_super_hurdle(X_df, y, aux, floor, splits, eval_sets, seed)
    results.append(c1)
    c2 = run_c2_pruned_boosted(X_df, y, floor, splits, eval_sets, seed)
    results.append(c2)
    c3 = run_c3_survival_spline(X_df, y, aux, floor, splits, eval_sets, seed)
    results.append(c3)
    champ = run_champion_ensemble(results, y, floor, splits, eval_sets, seed)
    results.append(champ)
    return results


def _leaderboard_rows(
    results: List[Dict[str, Any]], y: np.ndarray,
    eval_ys: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r in results:
        cv = compute_metrics(y, r["oof_prob"])
        row: Dict[str, Any] = {"model": r["name"]}
        for k in ("auroc", "auprc", "brier", "ece"):
            row[f"cv_{k}"] = cv[k]
        for key, y_eval in eval_ys.items():
            m = compute_metrics(y_eval, r["eval_probs"].get(key, np.array([])))
            for k in ("auroc", "auprc", "brier", "ece"):
                row[f"{key}_{k}"] = m[k]
        row["extra"] = json.dumps(_json_safe({k: v for k, v in r.get("extra", {}).items()
                                             if k in ("weights", "K", "calibration")}))
        rows.append(row)
    return rows


def _plot_roc_calibration(
    oof_prob: np.ndarray, y: np.ndarray, best_name: str, out_path: Path,
    valid_prob: Optional[np.ndarray] = None, y_valid: Optional[np.ndarray] = None,
) -> None:
    fig, (ax_roc, ax_cal) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, oof_prob)
        ax_roc.plot(fpr, tpr, lw=1.6, label=f"combined CV OOF")
    if valid_prob is not None and y_valid is not None and len(np.unique(y_valid)) == 2:
        fpr, tpr, _ = roc_curve(y_valid, valid_prob)
        ax_roc.plot(fpr, tpr, lw=1.4, ls="--", label="held-out valid")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title(f"ROC: {best_name}")
    ax_roc.legend(fontsize=8, loc="lower right")

    edges = np.linspace(0.0, 1.0, 11)
    idx = np.clip(np.digitize(oof_prob, edges) - 1, 0, 9)
    xs, ys_ = [], []
    for b in range(10):
        m = idx == b
        if m.any():
            xs.append(float(oof_prob[m].mean()))
            ys_.append(float(y[m].mean()))
    ax_cal.scatter(xs, ys_, s=30, color="tab:blue", zorder=3)
    ax_cal.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_cal.set_xlabel("Predicted probability")
    ax_cal.set_ylabel("Observed frequency")
    ax_cal.set_title(f"Calibration (combined CV OOF): {best_name}")
    ax_cal.set_xlim(0, 1)
    ax_cal.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_summary_md(
    rows: List[Dict[str, Any]], bundle_meta: Dict[str, Any], conformal: Dict[str, Any],
    libs: Dict[str, bool], champ_result: Dict[str, Any], out_path: Path,
) -> None:
    lib_txt = ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in libs.items())
    lines = [
        "# Stage 1 Champion v3 Summary",
        "",
        f"*Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}*",
        "",
        "Zero-PHI report: aggregate counts and model metrics only. No encounter or",
        "patient identifiers, no per-stay predictions.",
        "",
        "## Dataset",
        "",
        f"- Train stays: {bundle_meta['n_train']} (positives: {bundle_meta['n_train_pos']})",
        f"- Valid stays: {bundle_meta['n_valid']} (positives: {bundle_meta['n_valid_pos']})",
        f"- Combined train+valid: {bundle_meta['n_combined']} stays "
        f"({bundle_meta['n_combined_pos']} positives) for Mode 2 + final fit",
        f"- Deduplicated features: {bundle_meta['n_features']}; seed: {bundle_meta['seed']}",
        f"- Quantile SI mappers: {bundle_meta['n_mappers']} "
        f"({bundle_meta['n_target_mapped']}/{len(SI_TARGET_BASELINE_COLS)} target cols at 100% coverage)",
        f"- Boosting libraries: {lib_txt}",
        "",
        "## Leaderboard (Mode 1: train {}-fold Grouped CV + held-out valid)".format(
            bundle_meta.get("n_splits", "5")
        ),
        "",
        "| Model | CV AUROC | CV AUPRC | CV Brier | CV ECE | VAL AUROC | VAL AUPRC | VAL Brier | VAL ECE |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda x: -(x["cv_auroc"] if np.isfinite(x["cv_auroc"]) else -1.0)):
        lines.append(
            f"| {r['model']} | {_fmt(r['cv_auroc'])} | {_fmt(r['cv_auprc'])} | {_fmt(r['cv_brier'])} | "
            f"{_fmt(r['cv_ece'])} | {_fmt(r.get('valid_auroc'))} | {_fmt(r.get('valid_auprc'))} | "
            f"{_fmt(r.get('valid_brier'))} | {_fmt(r.get('valid_ece'))} |"
        )
    mode2 = bundle_meta.get("mode2_metrics", {})
    lines += [
        "",
        "## Mode 2 — Combined train+valid 5-fold Grouped CV (the champion estimate)",
        "",
        f"- C_champion combined CV AUROC: **{_fmt(mode2.get('auroc'))}**, "
        f"AUPRC {_fmt(mode2.get('auprc'))}, Brier {_fmt(mode2.get('brier'))}, ECE {_fmt(mode2.get('ece'))}",
        f"- Split conformal 90%: qhat (probability scale) = {_fmt(conformal.get('qhat'), 4)}, "
        f"conformal_halfwidth_logit = {_fmt(conformal.get('conformal_halfwidth_logit'), 4)}",
        f"- Calibration: Platt-only (a={_fmt(champ_result.get('calibration', {}).get('a'))}, "
        f"isotonic never used)",
        "",
        "## GlycoBridge export",
        "",
        "- `stage1_model.json` is the native linear artifact over the exact 20",
        "  `_TERM_SPEC` clinical terms; load it with",
        "  `app.backend.stage1_engine.load_exported_model()` (zero warnings).",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_champion_pipeline(
    cohort_dir: Path, raw_data_dir: Path, preproc_dir: Optional[Path],
    output_dir: Path, splits: int = 5, seed: int = SEED,
    score_test: bool = False, verbose: bool = True,
) -> Dict[str, Any]:
    """Full champion pipeline: Mode 1 + Mode 2 + exports (+ test scoring)."""

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    libs = active_boosting_libraries()
    log("[champion] boosting libs: " + ", ".join(
        f"{k}={'active' if v else 'missing (fallback)'}" for k, v in libs.items()))

    t0 = time.time()
    bundle = build_champion_bundle(cohort_dir, raw_data_dir, preproc_dir, verbose=verbose)
    log(f"[champion] bundle built in {time.time() - t0:.1f}s")

    X_train, X_valid = _prepare_matrices(bundle.X_train, bundle.X_valid)
    y_train = np.asarray(bundle.y_train).ravel()
    y_valid = np.asarray(bundle.y_valid).ravel()
    floor_train = np.asarray(bundle.glur_lt4_8h_train, dtype=bool)
    floor_valid = np.asarray(bundle.glur_lt4_8h_valid, dtype=bool)
    n_target_mapped = sum(1 for c in SI_TARGET_BASELINE_COLS if c in bundle.quantile_mappers)
    bundle_meta: Dict[str, Any] = {
        "n_train": int(len(y_train)), "n_train_pos": int(np.sum(y_train == 1)),
        "n_valid": int(len(y_valid)), "n_valid_pos": int(np.sum(y_valid == 1)),
        "n_features": int(X_train.shape[1]), "seed": int(seed),
        "n_mappers": len(bundle.quantile_mappers), "n_target_mapped": n_target_mapped,
    }

    # ---------------- Mode 1: train 5-fold CV + held-out valid ---------------
    log(f"[champion] Mode 1: {splits}-fold Grouped CV on train + held-out valid ...")
    splits_m1 = make_cv_splits(y_train, bundle.groups_train, n_splits=splits, seed=seed)
    bundle_meta["n_splits"] = len(splits_m1)
    eval_sets_m1 = {"valid": (X_valid, floor_valid)}
    results_m1 = _run_all_candidates(
        X_train, y_train, bundle.aux_train, floor_train, splits_m1, eval_sets_m1, seed
    )
    rows_m1 = _leaderboard_rows(results_m1, y_train, {"valid": y_valid})
    for r in results_m1:
        m = compute_metrics(y_train, r["oof_prob"])
        log(f"[champion]   {r['name']}: CV AUROC {_fmt(m['auroc'])} | "
            f"VAL AUROC {_fmt(compute_metrics(y_valid, r['eval_probs']['valid'])['auroc'])}")

    # ---------------- Mode 2: combined train+valid 5-fold CV ------------------
    log(f"[champion] Mode 2: combined train+valid {splits}-fold Grouped CV ...")
    X_comb = pd.concat([X_train, X_valid], ignore_index=True)
    y_comb = np.concatenate([y_train, y_valid]).astype(int)
    floor_comb = np.concatenate([floor_train, floor_valid])
    groups_comb = np.concatenate([bundle.groups_train, bundle.groups_valid]).astype(object)
    aux_comb: Dict[str, np.ndarray] = {}
    for key in set(list(bundle.aux_train) + list(bundle.aux_valid)):
        tr = bundle.aux_train.get(key)
        va = bundle.aux_valid.get(key)
        if tr is None and va is None:
            continue
        n_tr, n_va = len(y_train), len(y_valid)
        tr = tr if tr is not None else np.full(n_tr, np.nan)
        va = va if va is not None else np.full(n_va, np.nan)
        if len(tr) != n_tr:
            tr = np.full(n_tr, np.nan)
        if len(va) != n_va:
            va = np.full(n_va, np.nan)
        aux_comb[key] = np.concatenate([tr, va])
    splits_m2 = make_cv_splits(y_comb, groups_comb, n_splits=splits, seed=seed)

    # Friday --score-test: build the test feature matrix ONCE and hand it to
    # Mode 2 purely as an eval set (never as training rows).
    eval_sets_m2: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {}
    test_ids: Optional[pd.Series] = None
    if score_test:
        test_ids, X_test, floor_test = build_test_features(
            cohort_dir, raw_data_dir, preproc_dir, bundle, X_train, X_valid,
        )
        eval_sets_m2["test"] = (X_test, floor_test)
        log(f"[score-test] test stays: {len(test_ids)} | features aligned: {X_test.shape[1]}")
    results_m2 = _run_all_candidates(X_comb, y_comb, aux_comb, floor_comb, splits_m2, eval_sets_m2, seed)
    champ_m2 = next(r for r in results_m2 if r["name"] == "C_champion")
    mode2_metrics = compute_metrics(y_comb, champ_m2["oof_prob"])
    conformal = champ_m2["extra"]["conformal"]
    bundle_meta["mode2_metrics"] = mode2_metrics
    bundle_meta["n_combined"] = int(len(y_comb))
    bundle_meta["n_combined_pos"] = int(np.sum(y_comb == 1))
    log(
        f"[champion] C_champion combined CV: AUROC {_fmt(mode2_metrics['auroc'])} "
        f"AUPRC {_fmt(mode2_metrics['auprc'])} Brier {_fmt(mode2_metrics['brier'])} "
        f"ECE {_fmt(mode2_metrics['ece'])} | conformal qhat={_fmt(conformal.get('qhat'), 4)}"
    )

    # ---------------- Artifacts ----------------------------------------------
    lb = pd.DataFrame(rows_m1, columns=["model"] + METRIC_COLS + [
        f"valid_{k}" for k in ("auroc", "auprc", "brier", "ece")] + ["extra"])
    lb.to_csv(output_dir / "leaderboard_v3.csv", index=False)

    champ_m1 = next(r for r in results_m1 if r["name"] == "C_champion")
    try:
        _plot_roc_calibration(
            champ_m2["oof_prob"], y_comb, "C_champion",
            output_dir / "champion_roc_cal.png",
            valid_prob=champ_m1["eval_probs"]["valid"], y_valid=y_valid,
        )
    except Exception as exc:
        log(f"[champion] plot generation failed ({exc}); continuing")

    conformal_doc = {
        "alpha": conformal.get("alpha"),
        "qhat": conformal.get("qhat"),
        "coverage_prob": conformal.get("coverage_prob"),
        "conformal_halfwidth_logit": conformal.get("conformal_halfwidth_logit"),
        "coverage_logit": conformal.get("coverage_logit"),
        "calibration_method": "platt",
        "mode2_metrics": mode2_metrics,
        "per_model_calibration": {
            r["name"]: {
                "cv_auroc": next(x["cv_auroc"] for x in rows_m1 if x["model"] == r["name"]),
                "calibration": r.get("extra", {}).get("calibration", {}),
            }
            for r in results_m1
        },
    }
    (output_dir / "conformal_calibration.json").write_text(
        json.dumps(_json_safe(conformal_doc), indent=2), encoding="utf-8")

    # Quantile SI scalers (zero-PHI: train-fitted quantile grids only).
    (output_dir / "quantile_si_scalers.json").write_text(
        json.dumps(_json_safe(bundle.quantile_mappers), indent=2), encoding="utf-8")

    # Native GlycoBridge linear export over the exact _TERM_SPEC terms.
    model_doc = export_glycobridge_model(
        bundle, mode2_metrics,
        conformal_halfwidth_logit=float(conformal.get("conformal_halfwidth_logit") or 0.55),
        n_combined=int(len(y_comb)),
    )
    (output_dir / "stage1_model.json").write_text(
        json.dumps(_json_safe(model_doc), indent=2), encoding="utf-8")
    log("[champion] exported native GlycoBridge stage1_model.json "
        f"({len(model_doc['coefficients'])} clinical terms)")

    _write_summary_md(
        rows_m1, bundle_meta, conformal, libs, champ_m2["extra"],
        output_dir / "champion_summary.md",
    )

    # ---------------- Optional Friday --score-test mode ------------------------
    test_info: Optional[Dict[str, Any]] = None
    if score_test and test_ids is not None:
        test_info = score_test_from_mode2(output_dir, test_ids, champ_m2, log=log)

    log(f"[champion] artifacts written to {output_dir}")
    for name in ARTIFACT_NAMES:
        status = "ok" if (output_dir / name).exists() else "MISSING"
        log(f"[champion]   {name}: {status}")
    if score_test and test_info:
        log(f"[champion]   test_predictions.csv: {test_info['n_rows']} rows")
    return {
        "bundle_meta": bundle_meta,
        "mode1_rows": rows_m1,
        "mode2_metrics": mode2_metrics,
        "conformal": conformal,
        "glycobridge_model": model_doc,
        "test_info": test_info,
    }


# ---------------------------------------------------------------------------
# Friday 8:45 AM --score-test mode (STRICTLY OFF by default)
# ---------------------------------------------------------------------------


def build_test_features(
    cohort_dir: Path, raw_data_dir: Path, preproc_dir: Optional[Path],
    bundle: ChampionBundle, X_train: pd.DataFrame, X_valid: pd.DataFrame,
) -> Tuple[pd.Series, pd.DataFrame, np.ndarray]:
    """Build the exact same zero-leakage 0-8 h feature pipeline on ``test``.

    Every fitted artifact (quantile SI mappers, one-hot vocabularies, drift
    drops, window-0 order groups) comes from train (+valid); no test labels
    or test outcome tables are ever read — there are none.
    """
    cohort_dir, raw_data_dir = Path(cohort_dir), Path(raw_data_dir)
    preproc = Path(preproc_dir) if preproc_dir is not None else None

    enc_df = read_table(cohort_dir / "test" / "encounters.csv")
    if enc_df is None or enc_df.empty or "ENCOUNTER_NUM" not in enc_df.columns:
        raise SystemExit(f"[fatal] {cohort_dir / 'test' / 'encounters.csv'} is missing")
    ids_test = pd.Series(
        enc_df["ENCOUNTER_NUM"].dropna().drop_duplicates().reset_index(drop=True),
        dtype="string",
    )

    tables_test: Dict[str, pd.DataFrame] = {}
    for key, name in (("encounters", "encounters.csv"), ("demographics", "demographics.csv"),
                      ("baseline", "baseline.csv"), ("medications", "medications_window0.csv")):
        df = read_table(cohort_dir / "test" / name)
        if df is not None:
            tables_test[key] = df

    presence_test: Dict[str, Set[str]] = {}
    raw_test = load_raw_split(raw_data_dir, "test", presence_test)

    tables_by_split = {"train": {}, "valid": {}, "test": tables_test}
    for s in ("train", "valid"):
        tables_by_split[s] = load_cohort_split(cohort_dir, s)
    enc_by_split = {
        s: _load_encounters_split(preproc, raw_data_dir, cohort_dir, s)
        for s in ("train", "valid", "test")
    }
    baseline_scale = detect_baseline_scale(tables_by_split["train"].get("baseline"))
    ids_by_split = {
        "train": bundle.ids_train if bundle.ids_train is not None else pd.Series(dtype="string"),
        "valid": bundle.ids_valid if bundle.ids_valid is not None else pd.Series(dtype="string"),
        "test": ids_test,
    }
    demo_feat, _ = build_demo_features(tables_by_split, enc_by_split, ids_by_split, fit_split="train")
    drifted: Set[str] = set(FORCE_DROP_VARS)
    keep_preproc_groups = _top_preproc_order_groups(preproc, len(ids_by_split["train"]))

    feat_test, _, _ = _assemble_split_features(
        split="test", ids=ids_test, tables=tables_test, raw_tables=raw_test,
        demo_feat=demo_feat["test"], drifted=drifted,
        quantile_mappers=bundle.quantile_mappers, baseline_scale=baseline_scale,
        preproc_dir=preproc, keep_preproc_groups=keep_preproc_groups,
    )
    events_test = raw_test.get("numeric")
    if events_test is None:
        events_test = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    floor_test = _floor_flags(clean_numeric_events(events_test), ids_test)

    # Align to the train+valid combined column set (identical to X_train cols).
    _, X_test = _prepare_matrices(
        pd.concat([X_train, X_valid], ignore_index=True), feat_test
    )
    return ids_test, X_test, floor_test


def score_test_from_mode2(
    output_dir: Path, test_ids: pd.Series, champ_m2: Dict[str, Any],
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Write ``test_predictions.csv`` from the train+valid champion ensemble.

    The predictions come from ``C_champion``'s Mode-2 fold models (fit strictly
    on train+valid rows) applied to the test matrix that was passed to Mode 2
    purely as an eval set.  Verification: exact row count vs
    ``test/encounters.csv``, zero NaNs, all probabilities in ``[0, 1]``;
    prints ONLY aggregate distribution statistics — zero IDs, zero rows.
    """
    log = log or (lambda msg: print(msg, flush=True))
    prob = np.asarray(champ_m2["eval_probs"].get("test", np.array([])), dtype=float)
    n_test = len(test_ids)

    # Verification: exact row count, zero NaNs, all probabilities in [0, 1].
    assert len(prob) == n_test, f"prediction count {len(prob)} != encounters {n_test}"
    assert np.isfinite(prob).all(), "non-finite test probabilities"
    assert (prob >= 0.0).all() and (prob <= 1.0).all(), "test probabilities outside [0, 1]"

    out_path = output_dir / "test_predictions.csv"
    pd.DataFrame({
        "encounter_num": test_ids.to_numpy(),
        "predicted_probability": prob,
    }).to_csv(out_path, index=False)

    # ZERO-PHI output: aggregate distribution statistics only.
    log(
        "[score-test] test_predictions.csv distribution: "
        f"n={int(prob.size)} mean={float(np.mean(prob)):.6f} "
        f"p05={float(np.percentile(prob, 5)):.6f} "
        f"p50={float(np.percentile(prob, 50)):.6f} "
        f"p95={float(np.percentile(prob, 95)):.6f}"
    )
    return {
        "n_rows": int(n_test),
        "path": str(out_path),
        "mean": float(np.mean(prob)),
        "p05": float(np.percentile(prob, 5)),
        "p50": float(np.percentile(prob, 50)),
        "p95": float(np.percentile(prob, 95)),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 1 Champion v3 (Track 1, zero-PHI). "
        "Default mode NEVER touches test/; pass --score-test ONLY for the "
        "Friday 8:45 AM submission run."
    )
    parser.add_argument("--cohort-dir", default=str(Path.home() / "outputs" / "cohort"))
    parser.add_argument("--raw-data-dir", default=str(Path.home() / "gcs" / "raw-data"))
    parser.add_argument("--preproc-dir", default=str(Path.home() / "gcs" / "pre-processed"))
    parser.add_argument("--output-dir", default=str(Path.home() / "outputs" / "stage1_champion"))
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--score-test", action="store_true",
        help="Friday submission mode: score cohort/test/encounters.csv and write "
             "test_predictions.csv. OFF by default; the default run never opens test/.",
    )
    args = parser.parse_args(argv)

    if not args.score_test:
        print("[champion] default mode: test/ is never opened, read or listed")

    cohort_dir = Path(args.cohort_dir).expanduser().resolve()
    raw_data_dir = Path(args.raw_data_dir).expanduser().resolve()
    preproc_dir = Path(args.preproc_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    run_champion_pipeline(
        cohort_dir=cohort_dir,
        raw_data_dir=raw_data_dir,
        preproc_dir=preproc_dir if preproc_dir.exists() else None,
        output_dir=output_dir,
        splits=args.splits,
        seed=args.seed,
        score_test=bool(args.score_test),
    )
    if args.score_test:
        print(f"[champion] submission file: {output_dir / 'test_predictions.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
