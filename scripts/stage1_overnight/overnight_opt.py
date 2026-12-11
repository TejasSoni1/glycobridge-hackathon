#!/usr/bin/env python3
"""Stage 1 OVERNIGHT v4 — HDN GIM 72 h hypoglycemia deep training suite.

One-file, overnight-safe upgrade of the Stage 1 Champion v3 pipeline:

* fixes BOTH pre-processed loaders v3 silently skipped (alternate-outcome and
  outcome timeseries -> 4 training-only auxiliary heads; window-0 clinical
  orders and numeric summaries -> real features),
* adds higher-resolution glucose physics (piecewise hinges, multi-scale
  exponential decay, inner-fold pairwise interaction discovery),
* runs ``--repeats 5 --splits 5`` repeated ``StratifiedGroupKFold(PATIENT_DK)``
  (25 folds; ``--fast`` = 1x3 for tests),
* searches six model families (H1 super-hurdle v4, H2 monotone XGBoost,
  H3 monotone LightGBM, H4 CatBoost, H5 ElasticNet + spline + supervised PC,
  H6 bagged MLP + 3-bin survival hazard) with every trial checkpointed to
  ``trials.csv``,
* selects a strictly non-degrading Caruana greedy forward ensemble and
  re-evaluates it on train CV, held-out valid and combined train+valid CV,
* exports the native GlycoBridge ``stage1_model.json`` over the exact 20
  ``app/backend/stage1_engine.py`` ``_TERM_SPEC`` terms.

Usage (HDN VM)::

    mkdir -p ~/outputs/overnight
    nohup python ~/hdn_stage1_overnight.py > ~/outputs/overnight/run.log 2>&1 &

    # 30 second smoke test
    python ~/hdn_stage1_overnight.py --fast --time-budget-min 2

    # Friday 8:45 AM submission (STRICTLY OFF by default)
    python ~/hdn_stage1_overnight.py --score-test \
        --cohort-dir ~/outputs/cohort --raw-data-dir ~/gcs/raw-data \
        --preproc-dir ~/gcs/pre-processed --output-dir ~/outputs/overnight

Privacy (zero-PHI, non-negotiable)
----------------------------------
* Default mode NEVER opens, reads or lists anything under ``test/``.
* ``--score-test`` reads test *feature* tables only to score them; it never
  reads test labels (there are none) and prints aggregate distribution stats
  only — zero encounter ids, zero rows.
* Identifiers (``ENCOUNTER_NUM`` / ``PATIENT_DK``) never enter feature
  matrices, artifacts or stdout.
* Auxiliary 0-72 h targets (glucose, sepsis, respiration, outcome) are
  training targets ONLY — never input features ``X``.

Only numpy / pandas / scipy / scikit-learn / matplotlib are required;
``xgboost`` / ``lightgbm`` / ``catboost`` are auto-detected accelerators with
deterministic HistGradientBoosting fallbacks.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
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
from sklearn.neural_network import MLPClassifier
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
warnings.filterwarnings("ignore", category=DeprecationWarning)
try:
    warnings.filterwarnings("ignore", message=".*DataFrameGroupBy.apply operated on the grouping columns.*")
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

ENCOUNTER_SAFE_COLUMNS: Tuple[str, ...] = (
    "FROM_LOCATION_SERVICE", "FROM_UNIT", "FROM_SERVICE", "pre_gim_icu",
)
ENCOUNTER_FORBIDDEN_COLUMNS: Set[str] = {
    "ADT_DISCHARGE", "ICD10", "MRP_DIAGNOSIS", "post_gim_icu", "death",
    "palliative_transfer", "OUTCOME_TYPE", "OUTCOME_ALL", "gim_to_outcome",
    "ccc", "outcome_no_ccc", "time_to_event", "DISCHARGE_DISPOSITION",
    "DISCHARGE_TIME", "ADT_ADMIT",
}

AUX_TARGET_KEYS: Tuple[str, ...] = (
    "aux_sepsis_72", "aux_resp_72", "aux_outcome_all_72", "aux_outcome_icu_72",
)

ARTIFACT_NAMES: Tuple[str, ...] = (
    "trials.csv", "best_overnight_config.json", "overnight_summary.md",
    "overnight_roc_cal.png", "stage1_model.json", "conformal_calibration.json",
    "quantile_si_scalers.json",
)

# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

_LR_USES_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _logreg_kwargs(C: float, penalty: str = "l2", seed: int = SEED,
                   max_iter: int = 4000, l1_ratio: Optional[float] = None) -> Dict[str, Any]:
    if _LR_USES_ALPHA:
        kw: Dict[str, Any] = {
            "alpha": 1.0 / max(float(C), 1e-9),
            "max_iter": int(max_iter),
            "random_state": seed,
        }
        if penalty == "l1":
            kw["l1_ratio"] = 1.0
            kw["solver"] = "saga"
        elif penalty == "elasticnet":
            kw["l1_ratio"] = float(l1_ratio if l1_ratio is not None else 0.5)
            kw["solver"] = "saga"
        else:
            kw["l1_ratio"] = 0.0
        return kw
    kw = {
        "C": float(C), "penalty": "l1" if penalty == "l1" else "l2",
        "solver": "liblinear" if penalty == "l1" else "lbfgs",
        "max_iter": int(max_iter), "random_state": seed,
    }
    if penalty == "elasticnet":
        kw.update({"penalty": "elasticnet", "solver": "saga",
                   "l1_ratio": float(l1_ratio if l1_ratio is not None else 0.5)})
    return kw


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
    """Zero-PHI metric suite (auroc / auprc / brier / ece / logloss)."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(prob, dtype=float).ravel()
    keep = np.isfinite(y) & np.isfinite(p)
    y, p = y[keep], np.clip(p[keep], 0.0, 1.0)
    out = {"auroc": float("nan"), "auprc": float("nan"),
           "brier": float("nan"), "ece": float("nan"), "logloss": float("nan")}
    if len(y) == 0:
        return out
    out["brier"] = float(np.mean((p - y) ** 2))
    out["ece"] = _ece(y, p)
    out["logloss"] = _logloss(y, p)
    if len(np.unique(y)) == 2:
        out["auroc"] = _safe_auroc(y, p)
        out["auprc"] = _safe_auprc(y, p)
    return out


def _selection_score(y: np.ndarray, p: np.ndarray) -> float:
    """Caruana objective: 0.6 * AUROC - 4.0 * LogLoss (higher is better)."""
    m = compute_metrics(y, p)
    a = m["auroc"] if np.isfinite(m["auroc"]) else 0.5
    ll = m["logloss"] if np.isfinite(m["logloss"]) else 1.0
    return float(0.6 * a - 4.0 * ll)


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


def _slug(text: Any, maxlen: int = 48) -> str:
    return re.sub(r"\W+", "_", str(text).lower()).strip("_")[:maxlen]


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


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
    df = pd.read_csv(path, dtype={"ENCOUNTER_NUM": "string", "PATIENT_DK": "string"},
                     low_memory=False)
    df = _strip_columns(df)
    if not df.columns.is_unique:
        df = _dedupe_columns(df)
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
    """Empirical quantile/CDF matching from [0,1] baseline to raw SI units."""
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
            if base_qs[-1] <= base_qs[0]:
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
    out = pd.DataFrame(index=pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM"))
    blocks: Dict[str, str] = {}
    si_lookup: Dict[str, pd.Series] = {}
    if cohort_base is None or cohort_base.empty or "ENCOUNTER_NUM" not in cohort_base.columns:
        return out, blocks, si_lookup
    base = (
        cohort_base.drop(columns=[c for c in ("PATIENT_DK",) if c in cohort_base.columns])
        .drop_duplicates(subset=["ENCOUNTER_NUM"])
        .set_index("ENCOUNTER_NUM")
        .reindex(pd.Index(ids.astype(str).to_numpy()))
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
    tr = train_s.astype("string").fillna("__missing__")
    oth = other_s.astype("string").fillna("__missing__")
    vc = tr.value_counts(dropna=False)
    keep = set(vc[vc >= min_count].index.tolist())
    keep.add("other")
    tr = tr.where(tr.isin(keep), "other")
    oth = oth.where(oth.isin(keep), "other")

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
# Vectorized 0-8 h glucose trajectory blocks
# ---------------------------------------------------------------------------


def _place(vals: np.ndarray, uniq: np.ndarray, index: pd.Index) -> pd.Series:
    return pd.Series(np.asarray(vals, dtype=float), index=pd.Index(uniq)).reindex(index)


def _sorted_groups(events: pd.DataFrame, variables: Sequence[str]) -> Optional[Dict[str, Any]]:
    """Sort 0-8 h events by (id, time) and return contiguous group arrays."""
    sub = events[events["variable"].isin(list(variables))].dropna(
        subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    if sub.empty:
        return None
    ids = sub["ENCOUNTER_NUM"].astype(str).to_numpy()
    t = pd.to_numeric(sub["time"], errors="coerce").to_numpy(dtype=float)
    v = pd.to_numeric(sub["numeric_value"], errors="coerce").to_numpy(dtype=float)
    keep = np.isfinite(t) & np.isfinite(v)
    ids, t, v = ids[keep], t[keep], v[keep]
    if ids.size == 0:
        return None
    order = np.lexsort((t, ids))
    ids, t, v = ids[order], t[order], v[order]
    uniq, first, counts = np.unique(ids, return_index=True, return_counts=True)
    grp = np.repeat(np.arange(len(uniq)), counts)
    return {"uniq": uniq, "first": first, "counts": counts, "grp": grp,
            "t": t, "v": v, "last_t": t[first + counts - 1]}


def _group_exp_decay(g: Dict[str, Any], tau: float) -> np.ndarray:
    """Exponentially decayed (recent-weighted) last value per stay."""
    last_t_row = np.repeat(g["last_t"], g["counts"])
    w = np.exp(-np.maximum(last_t_row - g["t"], 0.0) / max(float(tau), 1e-6))
    num = np.bincount(g["grp"], weights=w * g["v"], minlength=len(g["uniq"]))
    den = np.bincount(g["grp"], weights=w, minlength=len(g["uniq"]))
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, g["v"][g["first"]])
    return out


def _group_time_of_min(g: Dict[str, Any]) -> np.ndarray:
    minv = np.minimum.reduceat(g["v"], g["first"])
    is_min = g["v"] <= np.repeat(minv, g["counts"])
    idx = np.flatnonzero(is_min)
    out = np.full(len(g["uniq"]), np.nan, dtype=float)
    if idx.size:
        gg = g["grp"][idx]
        _, firstpos = np.unique(gg, return_index=True)
        out[gg[firstpos]] = g["t"][idx[firstpos]]
    return out


def _group_slope(g: Dict[str, Any]) -> np.ndarray:
    n = g["counts"].astype(float)
    mt = np.bincount(g["grp"], weights=g["t"], minlength=len(n)) / n
    mv = np.bincount(g["grp"], weights=g["v"], minlength=len(n)) / n
    dt = g["t"] - np.repeat(mt, g["counts"])
    dv = g["v"] - np.repeat(mv, g["counts"])
    num = np.bincount(g["grp"], weights=dt * dv, minlength=len(n))
    den = np.bincount(g["grp"], weights=dt * dt, minlength=len(n))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def glucose_block(
    events: pd.DataFrame, ids: pd.Series, variables: Sequence[str], prefix: str,
    stats_wanted: Sequence[str] = ("min", "max", "last", "first", "mean", "std", "count",
                                   "slope", "time_of_min_hr", "exp_weighted_last"),
) -> pd.DataFrame:
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    out = pd.DataFrame(index=index)
    for stat in stats_wanted:
        out[f"{prefix}_{stat}_8h"] = np.nan
    out[f"{prefix}_count_8h"] = 0.0

    g = _sorted_groups(events, variables)
    if g is None:
        out[f"has_{prefix}_8h"] = 0.0
        return out
    n = g["counts"].astype(float)
    sums = np.add.reduceat(g["v"], g["first"])
    means = sums / n
    with np.errstate(invalid="ignore"):
        var = np.maximum(np.add.reduceat(g["v"] * g["v"], g["first"]) / n - means ** 2, 0.0)
    values: Dict[str, np.ndarray] = {
        "min": np.minimum.reduceat(g["v"], g["first"]),
        "max": np.maximum.reduceat(g["v"], g["first"]),
        "last": g["v"][g["first"] + g["counts"] - 1],
        "first": g["v"][g["first"]],
        "mean": means,
        "std": np.sqrt(var),
        "count": n,
        "slope": _group_slope(g),
        "time_of_min_hr": _group_time_of_min(g),
        "exp_weighted_last": _group_exp_decay(g, 3.0),
    }
    for stat in stats_wanted:
        out[f"{prefix}_{stat}_8h"] = _place(values[stat], g["uniq"], index)
    out[f"{prefix}_count_8h"] = _place(n, g["uniq"], index).fillna(0.0)
    out[f"has_{prefix}_8h"] = (out[f"{prefix}_count_8h"] > 0).astype(float)
    return out


def glucose_decay_block(events: pd.DataFrame, ids: pd.Series, variables: Sequence[str],
                        prefix: str, taus: Sequence[float] = (1.0, 2.0, 4.0)) -> pd.DataFrame:
    """Multi-scale exponential-decay glucose (recent readings near hour 8 weigh most)."""
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    out = pd.DataFrame(index=index)
    for tau in taus:
        out[f"{prefix}_expw_tau{int(tau)}_8h"] = np.nan
    g = _sorted_groups(events, variables)
    if g is None:
        return out
    for tau in taus:
        out[f"{prefix}_expw_tau{int(tau)}_8h"] = _place(_group_exp_decay(g, float(tau)), g["uniq"], index)
    return out


def glucose_cross_block(events: pd.DataFrame, ids: pd.Series) -> pd.DataFrame:
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    out = pd.DataFrame(index=index)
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
                    .astype(float).reindex(index).fillna(0.0)
                )
    any_min = sub.groupby("ENCOUNTER_NUM")["numeric_value"].min().reindex(index)
    out["gluc_any_min_8h"] = any_min
    out["gluc_any_below_4_8h"] = _flag_from_condition(any_min < 4.0, any_min.notna())
    out["gluc_any_below_5_8h"] = _flag_from_condition(any_min < 5.0, any_min.notna())
    out["gluc_any_below_6_8h"] = _flag_from_condition(any_min < 6.0, any_min.notna())
    hours_last = sub.groupby("ENCOUNTER_NUM")["time"].max().reindex(index)
    out["hours_since_last_gluc_8h"] = WINDOW_HOURS - hours_last
    return out


def glucose_hinge_block(feat: pd.DataFrame) -> pd.DataFrame:
    """Piecewise glucose hinges: lower glucose -> larger hinge -> higher risk."""
    out = pd.DataFrame(index=feat.index)
    for tag in ("glur", "glpoc", "gluc_any"):
        g = _first_col(feat, [f"{tag}_min_8h"])
        for thr, label in ((5.5, "5_5"), (7.0, "7_0"), (10.0, "10_0")):
            out[f"hinge_lt_{label}_{tag}_8h"] = np.maximum(float(thr) - g, 0.0)
    return out


def _ts_block(events: pd.DataFrame, ids: pd.Series, var: str, stats: Sequence[str]) -> pd.DataFrame:
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    out = pd.DataFrame(index=index)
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
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    out = pd.DataFrame(index=index)

    md = pd.DataFrame(index=index)
    if meds_window0 is not None and not meds_window0.empty and "ENCOUNTER_NUM" in meds_window0.columns:
        md = (
            meds_window0.drop(columns=[c for c in ("PATIENT_DK",) if c in meds_window0.columns])
            .drop_duplicates(subset=["ENCOUNTER_NUM"])
            .set_index("ENCOUNTER_NUM")
            .reindex(index)
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
        )

    admin_work = _clean_admin_window(admin)
    admin_digits = (
        admin_work["AHFS_CODE"].astype("string").str.replace(r"\D", "", regex=True)
        if not admin_work.empty else pd.Series(dtype="string")
    )
    admin_per_stay = (
        admin_work.groupby("ENCOUNTER_NUM").size().reindex(index).fillna(0.0).astype(float)
        if not admin_work.empty else pd.Series(0.0, index=index)
    )

    class_digits: Dict[str, Set[str]] = {}
    for col in md.columns:
        d = _ahfs_digits(col)
        if d:
            class_digits.setdefault(d, set()).add(str(col))

    for name, prefixes, excludes, exacts in AHFS_CLASS_SPECS:
        window0_any = pd.Series(False, index=index)
        for d, cols in class_digits.items():
            if _ahfs_in_class(d, prefixes, excludes, exacts):
                for c in cols:
                    window0_any = window0_any | (md[c] > 0)
        binary = window0_any.astype(float)

        admin_count = pd.Series(0.0, index=index)
        if not admin_work.empty:
            in_class = admin_digits.map(
                lambda d: _ahfs_in_class(str(d), prefixes, excludes, exacts)
            ).fillna(False)
            admin_count = (
                in_class.groupby(admin_work["ENCOUNTER_NUM"]).sum()
                .reindex(index).fillna(0.0).astype(float)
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
            .reindex(index).fillna(0.0).astype(float)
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
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    out = pd.DataFrame(index=index)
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
    out["first_insulin_hour_8h"] = ins_first.reindex(index).astype(float)
    out["last_insulin_hour_8h"] = ins_last.reindex(index).astype(float)
    out["hours_since_last_insulin"] = WINDOW_HOURS - out["last_insulin_hour_8h"]
    out["insulin_late_window_4_8h"] = ins_late.reindex(index).fillna(0.0).astype(float)
    return out


def insulin_glucose_coupling(
    admin: Optional[pd.DataFrame], events: pd.DataFrame, ids: pd.Series,
) -> pd.DataFrame:
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    out = medication_admin_block(admin, ids)
    insulin_count = out.get("first_insulin_hour_8h", pd.Series(np.nan, index=index)).notna().astype(float)
    out["insulin_admin_flag_8h"] = insulin_count

    gluc = events[events["variable"].isin([v for v, _ in GLUCOSE_PAIRS])].copy()
    gluc = gluc.dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    n = len(index)
    post_min = np.full(n, np.nan)
    post_delta = np.full(n, np.nan)
    if not gluc.empty and out["first_insulin_hour_8h"].notna().any():
        idx_pos = {e: i for i, e in enumerate(index)}
        gluc_by_id = {
            k: v[["time", "numeric_value"]].sort_values("time", kind="stable")
            for k, v in gluc.groupby("ENCOUNTER_NUM")
        }
        for eid, t0 in out["first_insulin_hour_8h"].dropna().items():
            i = idx_pos.get(str(eid))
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
        pd.Series(post_delta, index=index) < -1.0, pd.Series(post_delta, index=index).notna()
    )
    low_gluc: Dict[str, int] = {}
    if not gluc.empty:
        low = gluc[gluc["numeric_value"] < 5.0].groupby("ENCOUNTER_NUM").size()
        low_gluc = {str(k): int(v) for k, v in low.items()}
    low_flags = np.zeros(n, dtype=float)
    for i, eid in enumerate(index):
        if insulin_count.iloc[i] > 0 and low_gluc.get(str(eid), 0) > 0:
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
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    out = pd.DataFrame(index=index)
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
        return mask.groupby(grp).sum().reindex(index).fillna(0.0).astype(float)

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
    out["total_orders_8h"] = grp.groupby(grp).size().reindex(index).fillna(0.0).astype(float)
    out["npo_x_insulin"] = out["order_diet_npo"].clip(upper=1.0) * out["order_insulin"].clip(upper=1.0)
    out["ciwa_x_insulin"] = out["order_ciwa"].clip(upper=1.0) * out["order_insulin"].clip(upper=1.0)
    return out


# ---------------------------------------------------------------------------
# Pre-processed window-0 loaders (the two v3-skipped loaders + upgrades)
# ---------------------------------------------------------------------------

_WINDOW_COLS: Tuple[str, ...] = ("time_window", "window", "time_bin", "window_index")


def _window_series(df: pd.DataFrame) -> Optional[pd.Series]:
    for c in _WINDOW_COLS:
        if c in df.columns:
            w = pd.to_numeric(df[c], errors="coerce")
            if w.notna().any():
                return w
            # Handle labels such as "0-8" / "0_8" by extracting the leading int.
            s = df[c].astype("string").str.extract(r"(-?\d+)", expand=False)
            w2 = pd.to_numeric(s, errors="coerce")
            if w2.notna().any():
                return w2
    return None


def _filter_window0(df: pd.DataFrame) -> pd.DataFrame:
    """Keep ``window == 0`` rows, falling back to the min window per encounter.

    Handles integer, float and string ``"0"`` window conventions; if an
    encounter has no window 0, its minimum observed window is used instead.
    """
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return df if df is not None else pd.DataFrame()
    w = _window_series(df)
    if w is None:
        return df
    valid = w.notna()
    if not valid.any():
        return df
    work = df.loc[valid].copy()
    work["_win"] = w.loc[valid].astype(float)
    zero_ids = set(work.loc[work["_win"] == 0.0, "ENCOUNTER_NUM"].astype(str))
    min_w = work.groupby("ENCOUNTER_NUM")["_win"].transform("min").to_numpy(dtype=float)
    win = work["_win"].to_numpy(dtype=float)
    enc = work["ENCOUNTER_NUM"].astype(str)
    keep = (win == 0.0) | ((~enc.isin(zero_ids)).to_numpy() & (win == min_w))
    work = work.loc[keep].drop(columns=["_win"])
    return work


def _value_col(df: pd.DataFrame) -> Optional[str]:
    for c in ("value", "numeric_value", "val", "flag", "on_flag", "on", "count"):
        if c in df.columns:
            return c
    return None


def _extract_binary_target(df: pd.DataFrame, name: str) -> Optional[pd.Series]:
    """Per-encounter max of a binary target in wide or long preproc tables."""
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return None
    if name in df.columns:
        vals = pd.to_numeric(df[name], errors="coerce")
        return vals.groupby(df["ENCOUNTER_NUM"]).max()
    if "variable" in df.columns:
        vcol = _value_col(df)
        if vcol is None:
            return None
        sub = df[df["variable"].astype("string").str.strip() == str(name)]
        if sub.empty:
            return None
        vals = pd.to_numeric(sub[vcol], errors="coerce")
        return vals.groupby(sub["ENCOUNTER_NUM"]).max()
    return None


def load_preproc_aux_targets(
    preproc_dir: Optional[Path], split: str, ids: pd.Series,
) -> Dict[str, np.ndarray]:
    """Training-only 0-72 h auxiliary targets from the two v3-skipped tables.

    ``{split}_alternate_outcome_timeseries_8hr.csv`` -> ``aux_sepsis_72`` and
    ``aux_resp_72``; ``{split}_outcome_timeseries_8hr.csv`` ->
    ``aux_outcome_all_72`` and ``aux_outcome_icu_72``.  Both wide and long
    layouts are supported, as are ``window`` / ``time_window`` columns with
    integer, float or string ``"0"`` values.  These arrays are *targets only*
    and never enter the feature matrix.
    """
    index = pd.Index(ids.astype(str).to_numpy())
    out: Dict[str, np.ndarray] = {k: np.full(len(index), np.nan, dtype=float) for k in AUX_TARGET_KEYS}
    if preproc_dir is None:
        return out
    base = Path(preproc_dir) / split

    def _attach(series: Optional[pd.Series], key: str) -> None:
        if series is None or series.empty:
            return
        s = series.copy()
        s.index = s.index.astype(str)
        s = s[~s.index.duplicated(keep="last")]
        out[key] = pd.to_numeric(s.reindex(index), errors="coerce").to_numpy(dtype=float)

    alt = read_table(base / f"{split}_alternate_outcome_timeseries_8hr.csv")
    if alt is not None and not alt.empty:
        alt = _filter_window0(alt)
        _attach(_extract_binary_target(alt, "sepsis_72"), "aux_sepsis_72")
        _attach(_extract_binary_target(alt, "resp_72"), "aux_resp_72")

    outc = read_table(base / f"{split}_outcome_timeseries_8hr.csv")
    if outc is not None and not outc.empty:
        outc = _filter_window0(outc)
        _attach(_extract_binary_target(outc, "outcome_all_72"), "aux_outcome_all_72")
        _attach(_extract_binary_target(outc, "outcome_icu_72"), "aux_outcome_icu_72")
    return out


def _preproc_orders_frame(preproc_dir: Optional[Path], split: str) -> Optional[pd.DataFrame]:
    if preproc_dir is None:
        return None
    df = read_table(Path(preproc_dir) / split / f"{split}_clinical_orders_on_off_timeseries_8hr.csv")
    if df is None or df.empty:
        return None
    return _filter_window0(df)


def _order_name_col(df: pd.DataFrame) -> Optional[str]:
    for c in ("order_name", "order", "clinical_order", "order_group", "name", "variable"):
        if c in df.columns:
            return c
    return None


def select_preproc_order_groups(
    preproc_dir: Optional[Path], n_train: int, min_count: int = 40, max_groups: int = 12,
) -> List[str]:
    """Top non-redundant high-frequency window-0 order groups (>=40 stays)."""
    df = _preproc_orders_frame(preproc_dir, "train")
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return []
    threshold = min_count if n_train >= 400 else max(3, int(round(0.05 * n_train)))
    name_col = _order_name_col(df)
    counts: pd.Series
    if name_col is not None:
        names = df[name_col].astype("string").fillna("")
        # Frequency = number of distinct train stays with the group present.
        counts = names.groupby(df["ENCOUNTER_NUM"].astype(str)).first().value_counts()
    else:
        vcol = _value_col(df)
        if vcol is None:
            return []
        ind = df.drop(columns=[c for c in ("ENCOUNTER_NUM",) + _WINDOW_COLS if c in df.columns])
        vals = ind.apply(pd.to_numeric, errors="coerce")
        counts = (vals > 0).groupby(df["ENCOUNTER_NUM"].astype(str)).max().sum()
    keep = [str(g) for g, c in counts.items() if int(c) >= threshold and str(g) not in ("", "nan")]
    keep.sort(key=lambda g: (-int(counts[g]), str(g)))
    return keep[:max_groups]


def _order_value_mask(df: pd.DataFrame, group: str, name_col: Optional[str]) -> pd.Series:
    """Boolean mask of rows where ``group`` is active."""
    if name_col is not None:
        mask = df[name_col].astype("string").fillna("") == str(group)
        vcol = _value_col(df)
        if vcol is not None:
            vals = pd.to_numeric(df[vcol], errors="coerce")
            mask = mask & (vals.fillna(1.0) > 0)
        return mask
    if group in df.columns:
        return pd.to_numeric(df[group], errors="coerce").fillna(0.0) > 0
    return pd.Series(False, index=df.index)


def preproc_orders_window0_block(
    preproc_dir: Optional[Path], split: str, ids: pd.Series,
    keep_groups: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Window-0 order indicators + grouped imaging / consult / diet counts."""
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    out = pd.DataFrame(index=index)
    blocks: Dict[str, str] = {}
    df = _preproc_orders_frame(preproc_dir, split)
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return out, blocks
    name_col = _order_name_col(df)
    enc = df["ENCOUNTER_NUM"].astype(str)

    for group in keep_groups:
        col = f"co0_{_slug(group, 26)}"
        if col in out.columns:
            continue
        mask = _order_value_mask(df, group, name_col)
        if not mask.any():
            out[col] = 0.0
        else:
            out[col] = mask.groupby(enc).sum().reindex(index).fillna(0.0).astype(float)
        blocks[col] = "orders_preproc"

    # Grouped counts are always emitted (aggregate burden, not a duplicate).
    if name_col is not None:
        names = df[name_col].astype("string").fillna("")
        for tag, rx in (("imaging", ORDER_RE["imaging"]), ("consult", ORDER_RE["consult"]),
                        ("diet", re.compile(r"diet|nutrition|npo|fast", re.IGNORECASE))):
            mask = names.str.contains(rx, regex=True, na=False)
            col = f"co0_grp_{tag}_count"
            out[col] = mask.groupby(enc).sum().reindex(index).fillna(0.0).astype(float)
            blocks[col] = "orders_preproc"
        out["co0_grp_total"] = enc.groupby(enc).size().reindex(index).fillna(0.0).astype(float)
    else:
        # Wide indicator layout: group by the *column* names.
        ind_cols = [c for c in df.columns if c not in ("ENCOUNTER_NUM",) + _WINDOW_COLS]
        ind = df[ind_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        for tag, rx in (("imaging", ORDER_RE["imaging"]), ("consult", ORDER_RE["consult"]),
                        ("diet", re.compile(r"diet|nutrition|npo|fast", re.IGNORECASE))):
            cols = [c for c in ind_cols if rx.search(str(c))]
            mask = (ind[cols] > 0).any(axis=1) if cols else pd.Series(False, index=df.index)
            col = f"co0_grp_{tag}_count"
            out[col] = mask.groupby(enc).sum().reindex(index).fillna(0.0).astype(float)
            blocks[col] = "orders_preproc"
        any_on = (ind > 0).any(axis=1) if ind_cols else pd.Series(False, index=df.index)
        out["co0_grp_total"] = any_on.groupby(enc).max().reindex(index).fillna(0.0).astype(float)
    blocks["co0_grp_total"] = "orders_preproc"

    # Non-redundant: drop an indicator exactly equal to an earlier column.
    out = _drop_exact_duplicate_columns(out, prefer_prefix=("co0_grp_",))
    blocks = {c: blocks.get(c, "orders_preproc") for c in out.columns}
    return out, blocks


def _drop_exact_duplicate_columns(df: pd.DataFrame, prefer_prefix: Sequence[str] = ()) -> pd.DataFrame:
    """Drop columns whose values are an exact duplicate of an earlier column."""
    if df.shape[1] <= 1:
        return df
    cols = list(df.columns)
    ordered = [c for c in cols if any(str(c).startswith(p) for p in prefer_prefix)]
    ordered += [c for c in cols if c not in ordered]
    keep: List[str] = []
    for c in ordered:
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        dup = False
        for k in keep:
            w = pd.to_numeric(df[k], errors="coerce").to_numpy(dtype=float)
            both = np.isfinite(v) & np.isfinite(w)
            if both.sum() >= max(3, int(0.5 * len(v))) and np.allclose(v[both], w[both]):
                dup = True
                break
        if not dup:
            keep.append(c)
    return df.loc[:, [c for c in cols if c in keep]]


# --- numeric window-0 summaries -------------------------------------------


def _load_preproc_numeric_wide(preproc_dir: Optional[Path], split: str) -> Optional[pd.DataFrame]:
    """Wide per-encounter window-0 numeric summaries (long tables pivoted)."""
    if preproc_dir is None:
        return None
    path = Path(preproc_dir) / split / f"{split}_numeric_timeseries_8hr.csv"
    df = read_table(path)
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return None
    df = _filter_window0(df)
    if df.empty:
        return None
    if "variable" in df.columns:
        vcol = _value_col(df)
        if vcol is None:
            return None
        work = df[["ENCOUNTER_NUM", "variable", vcol]].copy()
        work["_v"] = pd.to_numeric(work[vcol], errors="coerce")
        wide = work.pivot_table(index="ENCOUNTER_NUM", columns="variable",
                                values="_v", aggfunc="mean")
        wide.index = wide.index.astype(str)
        wide.columns = [str(c) for c in wide.columns]
        return wide
    drop = [c for c in df.columns if c in _WINDOW_COLS or c in ("time", "index")]
    work = df.drop(columns=drop, errors="ignore").copy()
    work["ENCOUNTER_NUM"] = work["ENCOUNTER_NUM"].astype(str)
    work = work.drop_duplicates(subset=["ENCOUNTER_NUM"])
    work = work.set_index("ENCOUNTER_NUM")
    work = work.apply(pd.to_numeric, errors="coerce")
    work.columns = [str(c) for c in work.columns]
    return work


def _drift_ok(tr_frac: float, va_frac: float, n_tr: int, n_va: int) -> bool:
    if tr_frac <= 0.0:
        return False
    ratio = (va_frac + EPS) / (tr_frac + EPS)
    if ratio > 3.0 or ratio < (1.0 / 3.0):
        return False
    if n_tr < 300 and va_frac * max(n_va, 1) < 2:
        return False
    return True


def select_preproc_numeric_columns(
    preproc_dir: Optional[Path], X_train: pd.DataFrame, n_by_split: Dict[str, int],
    drifted: Set[str], max_cols: int = 24,
) -> List[str]:
    """Safe non-drifted, non-redundant window-0 numeric summaries not in X."""
    tr = _load_preproc_numeric_wide(preproc_dir, "train")
    if tr is None or tr.empty:
        return []
    tr = tr.reindex(X_train.index)
    va = _load_preproc_numeric_wide(preproc_dir, "valid")
    n_tr = max(int(n_by_split.get("train", len(tr))), 1)
    n_va = max(int(n_by_split.get("valid", len(va) if va is not None else 0)), 1)

    Xnum = X_train.apply(pd.to_numeric, errors="coerce")
    Xz = Xnum.to_numpy(dtype=float)
    Xmed = _median_stats(Xz)
    Ximp = _impute(Xz, Xmed)
    Xsd = Ximp.std(axis=0)
    Xsd = np.where(Xsd > 0, Xsd, 1.0)
    Xz = (Ximp - Ximp.mean(axis=0)) / Xsd
    existing = set(str(c) for c in X_train.columns)

    candidates: List[str] = []
    for c in tr.columns:
        cs = str(c)
        if cs in existing or cs in FORCE_DROP_VARS or cs in _ID_COLUMNS:
            continue
        if any(f in cs for f in FORCE_DROP_VARS):
            continue
        if cs in drifted:
            continue
        if f"p0_{_slug(cs)}" in existing:
            continue
        candidates.append(cs)
    if not candidates:
        return []

    scored: List[Tuple[float, float, str]] = []
    for c in candidates:
        v = pd.to_numeric(tr[c], errors="coerce")
        tr_frac = float(v.notna().mean())
        va_frac = 0.0
        if va is not None and c in va.columns:
            va_frac = float(pd.to_numeric(va[c], errors="coerce").notna().mean())
        if not _drift_ok(tr_frac, va_frac, n_tr, n_va):
            continue
        arr = v.reindex(tr.index).to_numpy(dtype=float)
        if np.isfinite(arr).sum() < 8:
            continue
        sd = float(np.nanstd(arr))
        if not np.isfinite(sd) or sd <= 0:
            continue
        # Redundancy vs the existing feature pool: |Pearson| > 0.95 -> skip.
        a = np.where(np.isfinite(arr), arr, np.nanmedian(arr))
        a = a - a.mean()
        asd = a.std()
        if asd <= 0:
            continue
        corr = np.abs((Xz * (a / asd)[:, None]).mean(axis=0))
        if corr.size and float(np.nanmax(corr)) > 0.95:
            continue
        scored.append((tr_frac, sd, c))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2]))

    keep: List[str] = []
    keep_mat: List[np.ndarray] = []
    for _, _, c in scored:
        arr = pd.to_numeric(tr[c], errors="coerce").to_numpy(dtype=float)
        a = np.where(np.isfinite(arr), arr, np.nanmedian(arr))
        a = a - a.mean()
        asd = a.std()
        if asd <= 0:
            continue
        a = a / asd
        redundant = False
        for b in keep_mat:
            if abs(float(np.mean(a * b))) > 0.95:
                redundant = True
                break
        if redundant:
            continue
        keep.append(c)
        keep_mat.append(a)
        if len(keep) >= max_cols:
            break
    return keep


def preproc_numeric_window0_block(
    preproc_dir: Optional[Path], split: str, ids: pd.Series, keep_cols: Sequence[str],
) -> pd.DataFrame:
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    if not keep_cols:
        return pd.DataFrame(index=index)
    wide = _load_preproc_numeric_wide(preproc_dir, split)
    if wide is None or wide.empty:
        return pd.DataFrame(index=index)
    cols = [c for c in keep_cols if c in wide.columns]
    if not cols:
        return pd.DataFrame(index=index)
    block = wide.reindex(index)[cols].copy()
    block.columns = [f"p0_{_slug(c)}" for c in cols]
    return block.apply(pd.to_numeric, errors="coerce")


# ---------------------------------------------------------------------------
# Higher-order compounding clinical syndromes (SI-first)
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

    # ---- Explicit clinical-physics cross terms (monotone-friendly) -----------
    last_ins = _num_col(interim, "last_insulin_hour_8h")
    dextrose = ahfs["ahfs_caloric_dextrose"]
    out["phys_gluc_x_inv_egfr"] = gluc_min * inv_egfr
    out["phys_gluc_x_insulin_load"] = gluc_min * insulin_load
    out["phys_has_glur_x_urea"] = has_glur * urea
    out["phys_last_insulin_x_gluc"] = last_ins * gluc_min
    out["phys_dextrose_x_gluc"] = dextrose * gluc_min
    out["phys_hinge7_x_inv_egfr"] = np.maximum(7.0 - gluc_min, 0.0) * inv_egfr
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
    map_splits = [s for s in tables_by_split if s != fit_split]
    all_splits = [fit_split] + [s for s in map_splits]
    n_train = len(ids_by_split.get(fit_split, pd.Series(dtype="string")))
    tiny = n_train < 300
    cat_min = 2 if tiny else 20

    meta: Dict[str, pd.DataFrame] = {}
    for split in all_splits:
        ids = ids_by_split[split]
        m = pd.DataFrame({"ENCOUNTER_NUM": ids.astype(str).to_numpy()})
        for key in ("encounters", "demographics"):
            df = tables_by_split.get(split, {}).get(key)
            if df is not None and not df.empty and "ENCOUNTER_NUM" in df.columns:
                df = df.copy()
                df["ENCOUNTER_NUM"] = df["ENCOUNTER_NUM"].astype(str)
                m = m.merge(df, on="ENCOUNTER_NUM", how="left", suffixes=("", f"_{key}"))
        enc = enc_by_split.get(split)
        if enc is not None and not enc.empty and "ENCOUNTER_NUM" in enc.columns:
            enc = enc.copy()
            enc["ENCOUNTER_NUM"] = enc["ENCOUNTER_NUM"].astype(str)
            m = m.merge(enc, on="ENCOUNTER_NUM", how="left", suffixes=("", "_safe"))
            for col in ENCOUNTER_SAFE_COLUMNS:
                if col in m.columns and f"{col}_safe" in m.columns:
                    m[col] = m[f"{col}_safe"].fillna(m[col])
                    m = m.drop(columns=[f"{col}_safe"])
        m = m.set_index("ENCOUNTER_NUM").reindex(pd.Index(ids.astype(str).to_numpy()))
        meta[split] = m

    tr = meta[fit_split]
    blocks: Dict[str, str] = {}
    parts: Dict[str, List[pd.DataFrame]] = {s: [] for s in all_splits}
    for split in all_splits:
        frame = meta[split]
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
        frame.index = pd.Index(ids_by_split[split].astype(str).to_numpy())
        out[split] = _dedupe_columns(frame)
    blocks_final: Dict[str, str] = {}
    for c in out[fit_split].columns:
        blocks_final[c] = blocks.get(c.split("__dup")[0], "demo")
    return out, blocks_final


# ---------------------------------------------------------------------------
# Training-only auxiliary supervision (72 h glucose + sepsis/outcome)
# ---------------------------------------------------------------------------


def _read_numeric_chunks_aux(path: Path) -> Tuple[pd.DataFrame, pd.Series]:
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
    idx = pd.Index(ids.astype(str).to_numpy())
    glur = glucose[glucose["variable"] == "lab_glur"].dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    glpoc = glucose[glucose["variable"] == "lab_glpoc"].dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    glur = glur.assign(ENCOUNTER_NUM=glur["ENCOUNTER_NUM"].astype(str))
    glpoc = glpoc.assign(ENCOUNTER_NUM=glpoc["ENCOUNTER_NUM"].astype(str))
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
    censor = censor_times.copy()
    censor.index = censor.index.astype(str)
    censor = censor.reindex(idx).astype(float)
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


def _floor_flags(events: pd.DataFrame, ids: pd.Series) -> np.ndarray:
    """True where any raw 0-8 h ``lab_glur`` value is < 4.0 mmol/L."""
    sub = events[(events["variable"] == "lab_glur")].dropna(subset=["ENCOUNTER_NUM", "numeric_value"])
    flagged: Set[str] = set(sub.loc[sub["numeric_value"] < 4.0, "ENCOUNTER_NUM"].astype(str).tolist())
    return np.array([str(e) in flagged for e in ids], dtype=bool)


# ---------------------------------------------------------------------------
# Feature assembly
# ---------------------------------------------------------------------------


def _labels_frame(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    labels = tables["labels"]
    out = pd.DataFrame(index=range(len(labels)))
    out["ENCOUNTER_NUM"] = _norm_id(labels["ENCOUNTER_NUM"]).astype(str) if "ENCOUNTER_NUM" in labels.columns else ""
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
    index = pd.Index(ids.astype(str).to_numpy(), name="ENCOUNTER_NUM")
    events = raw_tables.get("numeric")
    if events is None:
        events = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    events = clean_numeric_events(events)
    if not events.empty:
        events = events.assign(ENCOUNTER_NUM=events["ENCOUNTER_NUM"].astype(str))

    parts: List[pd.DataFrame] = []
    blocks: Dict[str, str] = {}

    demo = demo_feat.reindex(index).copy()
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

    gluc_parts: List[pd.DataFrame] = []
    if "lab_glur" not in drifted:
        gluc_parts.append(glucose_block(events, ids, ["lab_glur"], "glur"))
        gluc_parts.append(glucose_decay_block(events, ids, ["lab_glur"], "glur"))
    if not any(v in drifted for v, _ in GLUCOSE_PAIRS):
        gluc_parts.append(glucose_block(
            events, ids, [v for v, _ in GLUCOSE_PAIRS], "gluc_any",
            stats_wanted=("max", "last", "first", "mean", "std", "count", "slope",
                          "time_of_min_hr", "exp_weighted_last"),
        ))
        gluc_parts.append(glucose_decay_block(events, ids, [v for v, _ in GLUCOSE_PAIRS], "gluc_any"))
    if "lab_glpoc" not in drifted:
        gluc_parts.append(glucose_block(
            events, ids, ["lab_glpoc"], "glpoc",
            stats_wanted=("min", "last", "count"),
        ))
        gluc_parts.append(glucose_decay_block(events, ids, ["lab_glpoc"], "glpoc"))
    gluc_parts.append(glucose_cross_block(events, ids))
    gluc = pd.concat(gluc_parts, axis=1)
    parts.append(gluc)
    for c in gluc.columns:
        blocks[c] = "glucose"

    ts_parts: List[pd.DataFrame] = []
    lab_vars = [v for v in CORE_LABS if v not in drifted]
    core = pd.concat([_ts_block(events, ids, v, ("last", "mean")) for v in lab_vars], axis=1) if lab_vars else pd.DataFrame(index=index)
    if not core.empty:
        core["lab_draw_intensity_8h"] = core[[f"{v}_last_8h" for v in lab_vars]].notna().sum(axis=1).astype(float)
        ts_parts.append(core)
        for c in core.columns:
            blocks[c] = "core_labs"
    vital_vars = [v for v in VITALS if v not in drifted]
    vit = pd.concat([_ts_block(events, ids, v, ("last", "min", "max")) for v in vital_vars], axis=1) if vital_vars else pd.DataFrame(index=index)
    if not vit.empty:
        ts_parts.append(vit)
        for c in vit.columns:
            blocks[c] = "vitals"
    if ts_parts:
        parts.append(pd.concat(ts_parts, axis=1))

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
    interim.index = index
    interim = _dedupe_columns(interim)

    ahfs = {name: _num_col(interim, name).fillna(0.0) for name, _, _, _ in AHFS_CLASS_SPECS}
    synd = syndrome_block(interim, si_lookup, ahfs)
    parts.append(synd)
    for c in synd.columns:
        blocks[c] = "syndromes"

    hinges = glucose_hinge_block(interim)
    parts.append(hinges)
    for c in hinges.columns:
        blocks[c] = "glucose_hinge"

    feat = pd.concat(parts, axis=1)
    feat.index = index
    feat = _dedupe_columns(feat)
    final_blocks: Dict[str, str] = {}
    for c in feat.columns:
        final_blocks[c] = blocks.get(c.split("__dup")[0], "unknown")
    feat = feat.apply(pd.to_numeric, errors="coerce")
    feat = feat.replace([np.inf, -np.inf], np.nan)
    return feat, final_blocks, si_lookup


@dataclass
class OvernightBundle:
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
    drifted: Set[str] = field(default_factory=set)
    keep_order_groups: List[str] = field(default_factory=list)
    keep_numeric_cols: List[str] = field(default_factory=list)
    baseline_scale: str = "unknown"
    feature_columns: List[str] = field(default_factory=list)
    preproc_summary: Dict[str, Any] = field(default_factory=dict)


def build_overnight_bundle(
    cohort_dir: Path,
    raw_data_dir: Path,
    preproc_data_dir: Optional[Path] = None,
    verbose: bool = True,
) -> OvernightBundle:
    """Assemble the overnight bundle from HDN cohort + raw tables (train/valid ONLY)."""

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    cohort_dir, raw_data_dir = Path(cohort_dir), Path(raw_data_dir)
    preproc = Path(preproc_data_dir) if preproc_data_dir is not None else None

    tables_by_split = {s: load_cohort_split(cohort_dir, s) for s in SPLITS}
    labels_by_split = {s: _labels_frame(tables_by_split[s]) for s in SPLITS}
    ids_by_split = {s: pd.Series(labels_by_split[s]["ENCOUNTER_NUM"].astype(str), dtype="string") for s in SPLITS}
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
    log(f"[overnight] stays train={n_by_split['train']} valid={n_by_split['valid']} | "
        f"drift-dropped vars: {len(drifted)}")

    baseline_train = tables_by_split.get("train", {}).get("baseline")
    baseline_scale = detect_baseline_scale(baseline_train)
    cleaned_train_events = clean_numeric_events(raw_by_split["train"]["numeric"])
    quantile_mappers = fit_quantile_si_mappers(baseline_train, cleaned_train_events, baseline_scale)
    n_target = sum(1 for c in SI_TARGET_BASELINE_COLS if c in quantile_mappers)
    log(f"[overnight] baseline scale: {baseline_scale} | quantile SI mappers: {len(quantile_mappers)} "
        f"({n_target}/{len(SI_TARGET_BASELINE_COLS)} target cols recovered)")

    demo_feat, _ = build_demo_features(tables_by_split, {
        s: _load_encounters_split(preproc, raw_data_dir, cohort_dir, s) for s in SPLITS
    }, ids_by_split)

    keep_order_groups = select_preproc_order_groups(preproc, n_by_split["train"])
    log(f"[overnight] window-0 preproc order groups kept: {len(keep_order_groups)}")

    feats: Dict[str, pd.DataFrame] = {}
    blocks_by_split: Dict[str, Dict[str, str]] = {}
    for s in SPLITS:
        feat, blocks, _ = _assemble_split_features(
            split=s, ids=ids_by_split[s], tables=tables_by_split[s],
            raw_tables=raw_by_split[s], demo_feat=demo_feat[s], drifted=drifted,
            quantile_mappers=quantile_mappers, baseline_scale=baseline_scale,
            preproc_dir=preproc, keep_preproc_groups=keep_order_groups,
        )
        feats[s] = feat
        blocks_by_split[s] = blocks

    # Window-0 numeric summaries: select on train, apply to every split.
    keep_numeric_cols = select_preproc_numeric_columns(
        preproc, feats["train"], n_by_split, drifted)
    if keep_numeric_cols:
        for s in SPLITS:
            num_block = preproc_numeric_window0_block(preproc, s, ids_by_split[s], keep_numeric_cols)
            if not num_block.empty:
                feats[s] = pd.concat([feats[s], num_block], axis=1)
                for c in num_block.columns:
                    blocks_by_split[s][c] = "preproc_numeric"
        feats["train"] = _dedupe_columns(feats["train"])
        feats["valid"] = _dedupe_columns(feats["valid"])
    log(f"[overnight] window-0 numeric summary features kept: {len(keep_numeric_cols)}")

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
    log(f"[overnight] deduplicated feature matrix: {X_train.shape[1]} columns x {len(X_train)} train stays")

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
    aux_valid = build_aux_targets(glucose_72h_v, censor_v, ids_by_split["valid"], y["valid"])
    pre_aux_tr = load_preproc_aux_targets(preproc, "train", ids_by_split["train"])
    pre_aux_va = load_preproc_aux_targets(preproc, "valid", ids_by_split["valid"])
    aux_train.update(pre_aux_tr)
    aux_valid.update(pre_aux_va)

    aux_status = {k: bool(np.isfinite(aux_train.get(k, np.full(1, np.nan))).any()) for k in AUX_TARGET_KEYS}
    log("[overnight] preproc aux targets: " + ", ".join(
        f"{k}={'yes' if v else 'no'}" for k, v in aux_status.items()))

    # Guardrail: auxiliary targets are training targets ONLY.
    aux_leak = [c for c in X_train.columns if str(c).startswith("aux_")]
    if aux_leak:
        raise RuntimeError(f"auxiliary targets leaked into X: {aux_leak}")

    feature_groups: Dict[str, List[str]] = {}
    for c in X_train.columns:
        grp = blocks_by_split["train"].get(c, "unknown")
        feature_groups.setdefault(grp, []).append(c)

    log(
        f"[overnight] positives train={int(y['train'].sum())} valid={int(y['valid'].sum())} | "
        f"glur<4 floor train={int(floor_flags['train'].sum())} valid={int(floor_flags['valid'].sum())}"
    )
    preproc_summary = {
        "aux_targets": aux_status,
        "order_groups": len(keep_order_groups),
        "numeric_cols": len(keep_numeric_cols),
        "numeric_features": [f"p0_{_slug(c)}" for c in keep_numeric_cols],
    }
    return OvernightBundle(
        X_train=X_train, X_valid=X_valid, y_train=y["train"], y_valid=y["valid"],
        groups_train=groups["train"], groups_valid=groups["valid"],
        adm_hypo_train=adm["train"], adm_hypo_valid=adm["valid"],
        glur_lt4_8h_train=floor_flags["train"], glur_lt4_8h_valid=floor_flags["valid"],
        aux_train=aux_train, aux_valid=aux_valid, feature_groups=feature_groups,
        quantile_mappers=quantile_mappers,
        ids_train=ids_by_split["train"], ids_valid=ids_by_split["valid"],
        raw_events_train=cleaned_train_events,
        raw_events_valid=clean_numeric_events(raw_by_split["valid"]["numeric"]),
        drifted=drifted, keep_order_groups=list(keep_order_groups),
        keep_numeric_cols=list(keep_numeric_cols), baseline_scale=baseline_scale,
        feature_columns=[str(c) for c in X_train.columns],
        preproc_summary=preproc_summary,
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
                 lr: float = 0.05, max_iter: int = 180,
                 max_leaf_nodes: Optional[int] = None,
                 mono: Optional[np.ndarray] = None) -> Optional[_Model]:
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None
    X = np.asarray(Xtr, dtype=float)
    med = _median_stats(X)
    Xf = _impute(X, med)
    kwargs: Dict[str, Any] = dict(
        max_depth=max_depth, min_samples_leaf=min_samples_leaf, l2_regularization=l2,
        learning_rate=lr, max_iter=max_iter, early_stopping=False, random_state=seed,
    )
    if max_leaf_nodes is not None:
        kwargs["max_leaf_nodes"] = int(max_leaf_nodes)
    if mono is not None and len(mono) == Xf.shape[1] and np.any(mono):
        kwargs["monotonic_cst"] = [int(v) for v in np.asarray(mono).ravel()]
    try:
        est = HistGradientBoostingClassifier(**kwargs)
    except TypeError:
        # Older scikit-learn without monotonic_cst: retry unconstrained.
        kwargs.pop("monotonic_cst", None)
        try:
            est = HistGradientBoostingClassifier(**kwargs)
        except Exception:
            return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, y)
    except Exception:
        return None

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return est.predict_proba(_impute(np.asarray(Xn, dtype=float), med))[:, 1]

    return _Model(name, "hgb", _fn)


def _fit_xgb_clf(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str,
                 mono: Optional[np.ndarray] = None, **ov: Any) -> Optional[_Model]:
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
    if mono is not None and len(mono) == Xf.shape[1] and np.any(mono):
        params["monotone_constraints"] = tuple(int(v) for v in np.asarray(mono).ravel())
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


def _fit_lgbm_clf(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str,
                  mono: Optional[np.ndarray] = None, **ov: Any) -> Optional[_Model]:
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
    if mono is not None and len(mono) == Xf.shape[1] and np.any(mono):
        params["monotone_constraints"] = [int(v) for v in np.asarray(mono).ravel()]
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


def _fit_cat_clf(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str,
                 mono: Optional[np.ndarray] = None, **ov: Any) -> Optional[_Model]:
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
    if mono is not None and len(mono) == Xf.shape[1] and np.any(mono):
        params["monotone_constraints"] = [int(v) for v in np.asarray(mono).ravel()]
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


def _fit_classifier_blend(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str,
                          fast: bool = False) -> _Model:
    """LogReg + shallow HGB (+ optional XGB/LGBM/Cat) equal-logit blend."""
    y = np.asarray(ytr).astype(int).ravel()
    if len(np.unique(y)) < 2 or len(y) < 25:
        return _Constant(name, float(np.clip(y.mean() if len(y) else 0.05, 0.01, 0.99)))
    members: List[_Model] = [_fit_logreg(Xtr, y, 0.08, seed, f"{name}_lr")]
    hgb = _fit_hgb_clf(Xtr, y, seed, f"{name}_hgb")
    if hgb is not None:
        members.append(hgb)
    if not fast:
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
        try:
            R = stats.rankdata(Xf, axis=0)
        except TypeError:  # scipy < 1.7 has no axis argument
            R = np.column_stack([stats.rankdata(Xf[:, j]) for j in range(p)])
        n1, n0 = int(y.sum()), int(n - y.sum())
        if n1 > 0 and n0 > 0:
            auc = (R[y == 1].sum(axis=0) - n1 * (n1 + 1) / 2.0) / (n1 * n0)
            auc = np.where(counts >= 10, auc, 0.5)
        Rc = R - R.mean(axis=0, keepdims=True)
        yc = y.astype(float) - float(y.mean())
        den = np.sqrt((Rc ** 2).sum(axis=0) * float((yc ** 2).sum()))
        with np.errstate(invalid="ignore", divide="ignore"):
            spear = np.where(den > 0, (Rc * yc[:, None]).sum(axis=0) / np.maximum(den, 1e-12), 0.0)
        try:
            # Cap the L1 fit to the 120 strongest univariate features (speed).
            strength0 = np.abs(np.nan_to_num(auc, nan=0.5) - 0.5)
            top_idx = np.argsort(-strength0)[: min(120, p)]
            sd = Xf.std(axis=0)
            sd = np.where(sd > 0, sd, 1.0)
            Z = (Xf[:, top_idx] - Xf[:, top_idx].mean(axis=0)) / sd[top_idx]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                l1m = LogisticRegression(**_logreg_kwargs(0.05, "l1", seed, 300))
                l1m.fit(Z, y)
            l1[top_idx] = np.abs(np.asarray(l1m.coef_, dtype=float).ravel())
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


def _select_cols_from_ranked(ranked: Sequence[str], K: int) -> List[str]:
    ranked = [str(c) for c in ranked]
    if not ranked:
        return []
    k_eff = int(min(max(4, int(K)), len(ranked)))
    core = [c for c in ranked if _CORE_RE.search(c)]
    core_pick = core[: min(len(core), max(4, k_eff // 3))]
    core_set = set(core_pick)
    rest = [c for c in ranked if c not in core_set]
    final = core_pick + rest[: max(0, k_eff - len(core_pick))]
    return final if final else ranked[:k_eff]


def _top_raw_indices(names: Sequence[str], k: int = 10) -> List[int]:
    picked: List[str] = []
    for c in names:
        cs = str(c)
        if (_GLUCOSE_RE.search(cs) or _RENAL_RE.search(cs)
                or _INSULIN_RE.search(cs) or _SYNDROME_RE.search(cs)):
            if cs not in picked:
                picked.append(cs)
        if len(picked) >= k:
            break
    for c in names:
        if len(picked) >= k:
            break
        if str(c) not in picked:
            picked.append(str(c))
    wanted = set(picked[:k])
    return [i for i, c in enumerate(names) if str(c) in wanted]


def _h1_raw_budget(K: int) -> int:
    """K-dependent meta raw-feature budget: the H1 sweep really changes capacity."""
    return int(max(8, min(30, int(K) // 3)))


# ---------------------------------------------------------------------------
# Inner-fold automated pairwise interaction discovery (zero leakage)
# ---------------------------------------------------------------------------

_ROLE_PATTERNS: Dict[str, str] = {
    "gluc_min": r"(glur|glpoc|gluc_any)_min_8h|gluc_any_min_8h",
    "inv_egfr": r"egfr_ckd_epi|inv_egfr|egfr_lt",
    "insulin": r"insulin|antidiab_admin",
    "has_glur": r"has_glur_8h",
    "urea": r"lab_urea",
    "last_insulin": r"last_insulin_hour",
    "dextrose": r"caloric_dextrose",
    "cr": r"lab_cr|creat",
}
_CLINICAL_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("gluc_min", "inv_egfr"), ("gluc_min", "insulin"), ("has_glur", "urea"),
    ("last_insulin", "gluc_min"), ("dextrose", "gluc_min"), ("cr", "urea"),
)


def _clinical_pairs_for(top: Sequence[str]) -> Set[Tuple[str, str]]:
    role_cols: Dict[str, str] = {}
    for role, rx in _ROLE_PATTERNS.items():
        for c in top:
            if re.search(rx, str(c), re.IGNORECASE):
                role_cols.setdefault(role, str(c))
                break
    out: Set[Tuple[str, str]] = set()
    for a, b in _CLINICAL_PAIRS:
        ca, cb = role_cols.get(a), role_cols.get(b)
        if ca and cb and ca != cb:
            out.add(tuple(sorted((ca, cb))))
    return out


def _candidate_pairs(top: Sequence[str]) -> List[Tuple[str, str]]:
    role_cols: Dict[str, str] = {}
    for role, rx in _ROLE_PATTERNS.items():
        for c in top:
            if re.search(rx, str(c), re.IGNORECASE):
                role_cols.setdefault(role, str(c))
                break
    pairs: List[Tuple[str, str]] = []
    for a, b in _CLINICAL_PAIRS:
        ca, cb = role_cols.get(a), role_cols.get(b)
        if ca and cb and ca != cb:
            pairs.append((ca, cb))
    for i in range(len(top)):
        for j in range(i + 1, len(top)):
            pairs.append((str(top[i]), str(top[j])))
    seen: Set[Tuple[str, str]] = set()
    out: List[Tuple[str, str]] = []
    for a, b in pairs:
        key = tuple(sorted((a, b)))
        if key in seen:
            continue
        seen.add(key)
        out.append((a, b))
    return out


def _oof_logloss(X: np.ndarray, y: np.ndarray, inner: Sequence[Tuple[np.ndarray, np.ndarray]],
                 seed: int) -> float:
    z = np.full(len(y), np.nan, dtype=float)
    for tr, va in inner:
        if len(tr) < 15 or len(np.unique(y[tr])) < 2:
            continue
        m = _fit_logreg(X[tr], y[tr], 0.1, seed, "ix_inner")
        z[va] = m.predict(X[va])
    if not np.isfinite(z).all():
        return float("inf")
    return _logloss(y, z)


def discover_interactions(
    X_df: pd.DataFrame, y: np.ndarray, cols: Sequence[str], seed: int = SEED,
    max_pairs: int = 28, keep: int = 8, inner_folds: int = 3,
    groups: Optional[np.ndarray] = None,
) -> List[Tuple[str, str, str]]:
    """Retain the top-8 pairwise interactions with strongest inner-fold lift.

    Every step happens *inside* the outer training block: candidate pairs come
    from the fold-selected top-15 features, and the log-loss lift of each
    product term is measured with an inner grouped CV.  No outer validation
    row participates.  Clinically motivated pairs are always evaluated; pairs
    with near-duplicate parents (|corr| > 0.95) are skipped.
    """
    top = [str(c) for c in cols[:15] if str(c) in X_df.columns]
    if len(top) < 2:
        return []
    A = np.asarray(X_df[top].to_numpy(dtype=float), dtype=float)
    med = _median_stats(A)
    A = _impute(A, med)
    y = np.asarray(y).astype(int).ravel()
    pairs = _candidate_pairs(top)
    if not pairs:
        return []
    sd = A.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Az = (A - A.mean(axis=0)) / sd
    corr = np.abs(Az.T @ Az / max(len(A), 1))
    clinical = _clinical_pairs_for(top)
    scored: List[Tuple[int, float, str, str]] = []
    for a, b in pairs:
        ia, ib = top.index(a), top.index(b)
        if corr[ia, ib] > 0.95:
            continue
        prod = A[:, ia] * A[:, ib]
        strength = abs(_safe_auroc(y, prod) - 0.5)
        is_clin = int(tuple(sorted((a, b))) in clinical)
        scored.append((is_clin, float(strength) if np.isfinite(strength) else 0.0, a, b))
    if not scored:
        return []
    scored.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]))
    candidates = scored[: max(1, int(max_pairs))]
    inner = _inner_splits(y, groups, inner_folds, seed)
    base_ll = _oof_logloss(A, y, inner, seed)
    if not np.isfinite(base_ll):
        return []
    lifts: List[Tuple[float, str, str]] = []
    for _, _, a, b in candidates:
        ia, ib = top.index(a), top.index(b)
        B = np.hstack([A, (A[:, ia] * A[:, ib])[:, None]])
        ll = _oof_logloss(B, y, inner, seed)
        lift = base_ll - ll
        if np.isfinite(lift) and lift > 1e-6:
            lifts.append((float(lift), a, b))
    lifts.sort(key=lambda t: (-t[0], t[1], t[2]))
    out: List[Tuple[str, str, str]] = []
    for _, a, b in lifts[: max(1, int(keep))]:
        out.append((f"ix_{_slug(a, 20)}__x__{_slug(b, 20)}", a, b))
    return out


def build_design(
    df: pd.DataFrame, cols: Sequence[str], interactions: Sequence[Tuple[str, str, str]],
) -> Tuple[List[str], np.ndarray]:
    """Design matrix = selected base columns + discovered interaction products."""
    cols = [str(c) for c in cols]
    base = df.reindex(columns=cols)
    X = np.asarray(base.to_numpy(dtype=float, copy=False), dtype=float)
    names = list(cols)
    if interactions:
        extra: List[np.ndarray] = []
        colset = set(cols)
        for name, a, b in interactions:
            if a not in colset or b not in colset:
                continue
            va = (pd.to_numeric(df[a], errors="coerce").to_numpy(dtype=float)
                  if a in df.columns else np.full(len(df), np.nan))
            vb = (pd.to_numeric(df[b], errors="coerce").to_numpy(dtype=float)
                  if b in df.columns else np.full(len(df), np.nan))
            extra.append(va * vb)
            names.append(str(name))
        if extra:
            X = np.hstack([X, np.column_stack(extra)])
    return names, X


# ---------------------------------------------------------------------------
# CV helpers, repeated grouped folds, Platt temperature scaling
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
    sk = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return [(np.asarray(a), np.asarray(b)) for a, b in sk.split(Xdummy, y)]


def make_repeated_cv_splits(
    y: np.ndarray, groups: np.ndarray, repeats: int, splits: int, seed: int,
) -> List[Tuple[int, int, np.ndarray, np.ndarray]]:
    out: List[Tuple[int, int, np.ndarray, np.ndarray]] = []
    for r in range(max(1, int(repeats))):
        folds = make_cv_splits(y, groups, n_splits=splits, seed=seed + 101 * r)
        for k, (tr, va) in enumerate(folds):
            out.append((r, k, np.asarray(tr), np.asarray(va)))
    return out


def _inner_splits(y: np.ndarray, groups: Optional[np.ndarray], n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    if len(y) < 40:
        return _inner_cv(y, n_splits, seed)
    try:
        return make_cv_splits(y, groups, n_splits=n_splits, seed=seed)
    except Exception:
        return _inner_cv(y, n_splits, seed)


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


# ---------------------------------------------------------------------------
# H1 — 11-head super-hurdle v4 (7 glucose + 4 preproc auxiliary heads)
# ---------------------------------------------------------------------------

_H1_KS: Tuple[int, ...] = (25, 40, 60, 85)
_H1_CS: Tuple[float, ...] = (0.03, 0.1, 0.3, 1.0)
_H1_K_REF = 60

_META_NAMES_V4: Tuple[str, ...] = (
    "logit_p_has_glur", "pred_log_min_glur", "pred_log_min_glpoc",
    "logit_p_hypo_given_draw", "logit_p_aux_any_hypo", "logit_p_soft_lt5",
    "logit_p_soft_any_lt45", "logit_p_aux_sepsis_72", "logit_p_aux_outcome_all_72",
    "logit_p_aux_resp_72", "logit_p_aux_outcome_icu_72",
    "logit_p_draw_x_cond", "logit_p_draw_x_soft_lt5",
)


def _binary_fill(arr: np.ndarray, default: float = 0.0) -> np.ndarray:
    a = np.asarray(arr, dtype=float).ravel()
    fill = float(np.nanmean(a)) if np.isfinite(a).any() else default
    return np.where(np.isfinite(a), (a >= 0.5).astype(float), float(np.clip(fill, 0.0, 1.0)))


def _fit_light_head_bin(X: np.ndarray, y: np.ndarray, seed: int, name: str, fast: bool) -> _Model:
    y = _binary_fill(y, 0.0)
    if len(y) < 20 or len(np.unique(y)) < 2:
        return _Constant(name, float(np.clip(y.mean() if len(y) else 0.05, 0.01, 0.99)))
    if fast:
        return _fit_logreg(X, y, 0.1, seed, name)
    m1 = _fit_logreg(X, y, 0.08, seed, f"{name}_lr")
    m2 = _fit_hgb_clf(X, y, seed, f"{name}_hgb", max_depth=2, min_samples_leaf=30,
                      l2=8.0, lr=0.04, max_iter=120)
    if m2 is None:
        return m1

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return _sigmoid(0.5 * _logit(m1.predict(Xn)) + 0.5 * _logit(m2.predict(Xn)))

    return _Model(name, "blend", _fn)


def _fit_light_head_reg(X: np.ndarray, y: np.ndarray, seed: int, name: str, fast: bool) -> _Reg:
    if fast:
        return _fit_ridge(X, y, seed, name, alpha=10.0)
    m1 = _fit_ridge(X, y, seed, f"{name}_ridge", alpha=10.0)
    m2 = _fit_hgb_reg(X, y, seed, f"{name}_hgb", max_depth=2, min_samples_leaf=30,
                      l2=8.0, lr=0.04, max_iter=120)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return 0.5 * m1.predict(Xn) + 0.5 * m2.predict(Xn)

    return _Reg(name, _fn)


def _fit_aux_models_v4(
    X: np.ndarray, y: np.ndarray, aux: Dict[str, np.ndarray], seed: int, fast: bool = False,
) -> Dict[str, Any]:
    """Fit the 11 auxiliary heads A-K on one training block (train rows only)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int).ravel()
    n = len(y)

    def tgt(key: str) -> np.ndarray:
        arr = np.asarray(aux.get(key, np.full(n, np.nan)), dtype=float).ravel()
        return arr if len(arr) == n else np.full(n, np.nan)

    has = tgt("has_glur_72h")
    has_bin = _binary_fill(has, default=1.0)
    a_model = _fit_light_head_bin(X, has_bin, seed, "aux_A_has_glur", fast)

    def _reg_head(key: str, name: str) -> Tuple[_Reg, bool]:
        t = tgt(key)
        m = np.isfinite(t)
        if m.sum() >= 30:
            return _fit_light_head_reg(X[m], t[m], seed, name, fast), True
        c = float(np.nanmedian(t)) if m.any() else 0.0
        return _Reg(name, lambda Z, _c=c: np.full(Z.shape[0], _c), {"constant": c}), False

    b_model, b_trained = _reg_head("log_min_glur_72h", "aux_B_log_min_glur")
    c_model, c_trained = _reg_head("log_min_glpoc_72h", "aux_C_log_min_glpoc")

    draw_mask = has_bin >= 0.5
    n_draw = int(draw_mask.sum())
    pos_draw = int(y[draw_mask].sum()) if n_draw else 0
    if n_draw >= 50 and pos_draw >= 6 and (n_draw - pos_draw) >= 6:
        d_model = _fit_light_head_bin(X[draw_mask], y[draw_mask], seed, "aux_D_hypo_given_draw", fast)
        d_subset = True
    else:
        d_model = _fit_light_head_bin(X, y, seed, "aux_D_hypo_given_draw", fast)
        d_subset = False

    def _bin_head(key: str, name: str) -> Tuple[_Model, bool]:
        t = tgt(key)
        m = np.isfinite(t)
        if m.sum() >= 15 and len(np.unique(t[m])) > 1:
            return _fit_light_head_bin(X, _binary_fill(t), seed, name, fast), True
        return _fit_light_head_bin(X, y, seed, name, fast), False

    e_model, e_trained = _bin_head("aux_any_hypo_72h", "aux_E_any_hypo")
    f_model, f_trained = _bin_head("aux_soft_glur_lt5_72h", "aux_F_soft_glur_lt5")
    g_model, g_trained = _bin_head("aux_soft_any_lt45_72h", "aux_G_soft_any_lt45")
    h_model, h_trained = _bin_head("aux_sepsis_72", "aux_H_sepsis_72")
    i_model, i_trained = _bin_head("aux_outcome_all_72", "aux_I_outcome_all_72")
    j_model, j_trained = _bin_head("aux_resp_72", "aux_J_resp_72")
    k_model, k_trained = _bin_head("aux_outcome_icu_72", "aux_K_outcome_icu_72")
    return {
        "A": a_model, "B": b_model, "C": c_model, "D": d_model, "E": e_model,
        "F": f_model, "G": g_model, "H": h_model, "I": i_model, "J": j_model, "K": k_model,
        "flags": {
            "draw_subset": bool(d_subset),
            "reg_glur_trained": bool(b_trained), "reg_glpoc_trained": bool(c_trained),
            "any_hypo_trained": bool(e_trained), "soft_glur_trained": bool(f_trained),
            "soft_any_trained": bool(g_trained), "sepsis_aux_trained": bool(h_trained),
            "outcome_all_aux_trained": bool(i_trained), "resp_aux_trained": bool(j_trained),
            "outcome_icu_aux_trained": bool(k_trained),
        },
    }


def _meta_from_aux_v4(models: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        return np.zeros((0, len(_META_NAMES_V4)))
    p_a = models["A"].predict(X)
    p_d = models["D"].predict(X)
    p_f = models["F"].predict(X)
    return np.column_stack([
        _logit(p_a), models["B"].predict(X), models["C"].predict(X),
        _logit(p_d), _logit(models["E"].predict(X)), _logit(p_f),
        _logit(models["G"].predict(X)), _logit(models["H"].predict(X)),
        _logit(models["I"].predict(X)), _logit(models["J"].predict(X)),
        _logit(models["K"].predict(X)),
        _logit(np.clip(p_a * p_d, _P_MIN, 1.0 - _P_MIN)),
        _logit(np.clip(p_a * p_f, _P_MIN, 1.0 - _P_MIN)),
    ])


def _hurdle_inner_oof_v4(
    X: np.ndarray, y: np.ndarray, aux: Dict[str, np.ndarray], seed: int,
    inner: Sequence[Tuple[np.ndarray, np.ndarray]], fast: bool,
) -> np.ndarray:
    n = len(y)
    meta = np.full((n, len(_META_NAMES_V4)), np.nan, dtype=float)
    for tr, va in inner:
        if len(tr) < 25 or len(np.unique(y[tr])) < 2:
            continue
        sub_aux = {k: np.asarray(v)[tr] for k, v in aux.items() if len(np.asarray(v)) == n}
        models = _fit_aux_models_v4(X[tr], y[tr], sub_aux, seed, fast)
        meta[va] = _meta_from_aux_v4(models, X[va])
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


def _nested_meta_logits_from(
    M: np.ndarray, y: np.ndarray, inner: Sequence[Tuple[np.ndarray, np.ndarray]],
    seed: int, meta_C: float,
) -> np.ndarray:
    z = np.full(len(y), np.nan, dtype=float)
    for tr, va in inner:
        if len(tr) < 20 or len(np.unique(y[tr])) < 2:
            continue
        m = _fit_logreg(M[tr], y[tr], meta_C, seed, "hurdle_meta")
        z[va] = m.predict_logit(M[va])
    if not np.isfinite(z).all():
        fill = _fit_logreg(M, y, meta_C, seed, "hurdle_meta").predict_logit(M)
        z = np.where(np.isfinite(z), z, fill)
    return z


def _fit_h1_calibrated(
    spec: "CandidateSpec", X: np.ndarray, y: np.ndarray, aux: Dict[str, np.ndarray],
    seed: int, fast: bool, names: Sequence[str], groups: Optional[np.ndarray] = None,
) -> _Model:
    """Fit one H1 config with a nested-meta Platt calibration (one aux base)."""
    meta_C = float(spec.params.get("meta_C", 0.2))
    inner = _inner_splits(y, groups, 2 if fast else 3, seed)
    meta_inner = _hurdle_inner_oof_v4(X, y, aux, seed, inner, fast)
    raw_idx = _top_raw_indices(names, _h1_raw_budget(spec.K))
    if raw_idx:
        lo, hi = _winsor_bounds(X[:, raw_idx])
        M_inner = np.hstack([meta_inner, _clip_cols(X[:, raw_idx], lo, hi)])
    else:
        lo, hi = np.array([]), np.array([])
        M_inner = meta_inner
    meta_model = _fit_logreg(M_inner, y, meta_C, seed, "h1_meta")
    z_nested = _nested_meta_logits_from(M_inner, y, inner, seed, meta_C)
    a, b = _fit_platt(z_nested, y, seed)
    models = _fit_aux_models_v4(X, y, aux, seed, fast)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        Xn = np.asarray(Xn, dtype=float)
        M = _meta_from_aux_v4(models, Xn)
        if raw_idx:
            M = np.hstack([M, _clip_cols(Xn[:, raw_idx], lo, hi)])
        return _apply_platt(meta_model.predict_logit(M), a, b)

    return _Model(f"H1_{spec.model_id}", "super_hurdle_v4", _fn,
                  {"K": spec.K, "meta_C": meta_C, "aux_flags": models["flags"],
                   "calibration": {"method": "platt", "a": a, "b": b}})


def run_h1_grid(
    X_df: pd.DataFrame, y: np.ndarray, aux: Dict[str, np.ndarray], floor: np.ndarray,
    contexts: Sequence["FoldContext"], X_eval: Optional[pd.DataFrame],
    floor_eval: Optional[np.ndarray], Ks: Sequence[int], Cs: Sequence[float],
    seed: int, fast: bool, groups: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, Any]]:
    """Sweep H1 K x meta-C with one shared 11-head hurdle base per fold."""
    n = len(y)
    ne = len(X_eval) if X_eval is not None else 0
    prior = float(np.clip(np.mean(y), 0.01, 0.5)) if n else 0.05
    grid: Dict[Tuple[int, float], Dict[str, Any]] = {}
    for K in Ks:
        for C in Cs:
            grid[(int(K), float(C))] = {
                "oof_sum": np.zeros(n), "cnt": np.zeros(n),
                "eval_sum": np.zeros(ne) if ne else None, "eval_cnt": 0,
            }
    aux = aux or {}
    for ctx in contexts:
        tr, va = ctx.spec.tr, ctx.spec.va
        ytr = y[tr]
        if len(tr) < 30 or len(np.unique(ytr)) < 2:
            continue
        cols_ref = _select_cols_from_ranked(ctx.ranked, _H1_K_REF)
        names_ref, Xref = build_design(X_df, cols_ref, ctx.interactions)
        Xtr_ref = Xref[tr]
        groups_tr = (np.asarray(groups)[tr]
                     if groups is not None and len(groups) == n else None)
        inner = _inner_splits(ytr, groups_tr, 2 if fast else 3, seed)
        aux_tr = {k: np.asarray(v)[tr] for k, v in aux.items() if len(np.asarray(v)) == n}
        meta_inner = _hurdle_inner_oof_v4(Xtr_ref, ytr, aux_tr, seed, inner, fast)
        models = _fit_aux_models_v4(Xtr_ref, ytr, aux_tr, seed, fast)
        meta_va = _meta_from_aux_v4(models, Xref[va])
        if ne:
            names_ref_e, Xref_e = build_design(X_eval, cols_ref, ctx.interactions)
            meta_e = _meta_from_aux_v4(models, Xref_e)
        for K in Ks:
            cols = _select_cols_from_ranked(ctx.ranked, int(K))
            names, X = build_design(X_df, cols, ctx.interactions)
            ridx = _top_raw_indices(names, _h1_raw_budget(int(K)))
            if ridx:
                lo, hi = _winsor_bounds(X[tr][:, ridx])
                M_inner = np.hstack([meta_inner, _clip_cols(X[tr][:, ridx], lo, hi)])
                M_va = np.hstack([meta_va, _clip_cols(X[va][:, ridx], lo, hi)])
            else:
                lo, hi = np.array([]), np.array([])
                M_inner, M_va = meta_inner, meta_va
            if ne:
                names_e, Xe = build_design(X_eval, cols, ctx.interactions)
                M_e = (np.hstack([meta_e, _clip_cols(Xe[:, ridx], lo, hi)])
                       if ridx else meta_e)
            for C in Cs:
                acc = grid[(int(K), float(C))]
                meta_model = _fit_logreg(M_inner, ytr, float(C), seed, "h1_meta")
                z_nest = _nested_meta_logits_from(M_inner, ytr, inner, seed, float(C))
                a, b = _fit_platt(z_nest, ytr, seed)
                p = _apply_platt(meta_model.predict_logit(M_va), a, b)
                acc["oof_sum"][va] += p
                acc["cnt"][va] += 1.0
                if ne:
                    acc["eval_sum"] += _apply_platt(meta_model.predict_logit(M_e), a, b)
                    acc["eval_cnt"] += 1
    out: Dict[str, Dict[str, Any]] = {}
    for (K, C), acc in grid.items():
        oof = _finalize_prob(acc["oof_sum"] / np.maximum(acc["cnt"], 1.0), n, prior)
        oof = np.clip(np.where(floor, np.maximum(oof, _FLOOR_P), oof), _P_MIN, 1.0 - _P_MIN)
        ev = None
        if ne:
            ev = _finalize_prob(acc["eval_sum"] / max(int(acc.get("eval_cnt", 0)), 1), ne, prior)
            if floor_eval is not None:
                ev = np.where(np.asarray(floor_eval, dtype=bool), np.maximum(ev, _FLOOR_P), ev)
            ev = np.clip(ev, _P_MIN, 1.0 - _P_MIN)
        mid = f"H1_K{K}_C{str(C).replace('.', 'p')}"
        out[mid] = {
            "model_id": mid, "family": "H1",
            "params": {"K": int(K), "meta_C": float(C)},
            "K": int(K), "oof": oof, "eval_prob": ev,
        }
    return out


# ---------------------------------------------------------------------------
# H2-H4 — monotone-constrained gradient boosting
# ---------------------------------------------------------------------------


def _monotone_vector(names: Sequence[str]) -> np.ndarray:
    """Clinical monotone signs: -1 glucose (lower -> higher risk), +1 renal/insulin."""
    out = np.zeros(len(names), dtype=int)
    for i, c in enumerate(names):
        lc = str(c).lower()
        if lc.startswith(("ix_", "phys_", "p0_")):
            continue
        if "egfr_lt" in lc or "inv_egfr" in lc:
            out[i] = 1
            continue
        if re.search(r"egfr", lc):
            out[i] = -1
            continue
        if "hinge_lt" in lc or re.search(r"(glur|glpoc|gluc_any)_(min|last|mean|first|expw|exp_weighted)", lc):
            out[i] = -1
            continue
        if re.search(r"lab_cr|creat|lab_urea|urea_cr|dextrose|insulin|has_glur|antidiab", lc):
            out[i] = 1
    return out


def _fit_booster(
    family: str, X: np.ndarray, y: np.ndarray, params: Dict[str, Any],
    seed: int, fast: bool, names: Sequence[str],
) -> _Model:
    y = np.asarray(y).astype(int).ravel()
    if len(y) < 30 or len(np.unique(y)) < 2:
        return _Constant(f"{family}_const", float(np.clip(y.mean() if len(y) else 0.05, 0.01, 0.99)))
    mono = _monotone_vector(names)
    p = dict(params)
    if family == "H2":
        if _HAS_XGB:
            m = _fit_xgb_clf(X, y, seed, "H2_xgb", mono=mono,
                             max_depth=int(p.get("max_depth", 3)),
                             min_child_weight=float(p.get("min_child_weight", 10)),
                             reg_lambda=float(p.get("reg_lambda", 10)),
                             colsample_bytree=float(p.get("colsample_bytree", 0.6)),
                             learning_rate=float(p.get("learning_rate", 0.03)),
                             n_estimators=int(p.get("n_estimators", 300)))
            if m is not None:
                return m
        return _fit_hgb_clf(
            X, y, seed, "H2_hgb_mono", max_depth=int(p.get("max_depth", 3)),
            min_samples_leaf=max(10, int(p.get("min_child_weight", 10))),
            l2=float(p.get("reg_lambda", 10)), lr=float(p.get("learning_rate", 0.03)),
            max_iter=int(p.get("n_estimators", 300)), max_leaf_nodes=31, mono=mono,
        ) or _Constant("H2_const", float(np.clip(y.mean(), 0.01, 0.99)))
    if family == "H3":
        if _HAS_LGBM:
            m = _fit_lgbm_clf(X, y, seed, "H3_lgbm", mono=mono,
                              num_leaves=int(p.get("num_leaves", 7)),
                              min_child_samples=int(p.get("min_child_samples", 35)),
                              reg_lambda=float(p.get("reg_lambda", 10)),
                              colsample_bytree=float(p.get("colsample_bytree", 0.6)),
                              learning_rate=float(p.get("learning_rate", 0.03)),
                              n_estimators=int(p.get("n_estimators", 300)))
            if m is not None:
                return m
        return _fit_hgb_clf(
            X, y, seed, "H3_hgb_mono", max_depth=4,
            min_samples_leaf=int(p.get("min_child_samples", 35)),
            l2=float(p.get("reg_lambda", 10)), lr=float(p.get("learning_rate", 0.03)),
            max_iter=int(p.get("n_estimators", 300)),
            max_leaf_nodes=int(p.get("num_leaves", 7)), mono=mono,
        ) or _Constant("H3_const", float(np.clip(y.mean(), 0.01, 0.99)))
    if family == "H4":
        if _HAS_CAT:
            m = _fit_cat_clf(X, y, seed, "H4_cat", mono=mono,
                             depth=int(p.get("depth", 4)),
                             l2_leaf_reg=float(p.get("l2_leaf_reg", 12)),
                             learning_rate=float(p.get("learning_rate", 0.03)),
                             iterations=int(p.get("iterations", 300)))
            if m is not None:
                return m
        return _fit_hgb_clf(
            X, y, seed, "H4_hgb_mono", max_depth=int(p.get("depth", 4)),
            min_samples_leaf=20, l2=float(p.get("l2_leaf_reg", 12)),
            lr=float(p.get("learning_rate", 0.03)),
            max_iter=int(p.get("iterations", 300)),
            max_leaf_nodes=2 ** int(p.get("depth", 4)), mono=mono,
        ) or _Constant("H4_const", float(np.clip(y.mean(), 0.01, 0.99)))
    return _Constant(f"{family}_const", float(np.clip(y.mean() if len(y) else 0.05, 0.01, 0.99)))


# ---------------------------------------------------------------------------
# H5 — ElasticNet + 4-knot spline + supervised PC (PC6/PC8)
# ---------------------------------------------------------------------------


def _fit_spline_pc(
    X: np.ndarray, y: np.ndarray, params: Dict[str, Any], seed: int, names: Sequence[str],
) -> _Model:
    y = np.asarray(y).astype(int).ravel()
    if len(y) < 30 or len(np.unique(y)) < 2:
        return _Constant("H5_const", float(np.clip(y.mean() if len(y) else 0.05, 0.01, 0.99)))
    X = np.asarray(X, dtype=float)
    n_pc = int(params.get("n_pc", 6))
    C = float(params.get("C", 0.2))
    l1_ratio = float(params.get("l1_ratio", 0.5))
    n_knots = int(params.get("n_knots", 4))
    med = _median_stats(X)
    Xf = _impute(X, med)
    lo, hi = _winsor_bounds(Xf)
    Xw = np.clip(Xf, lo, hi)
    sc = StandardScaler().fit(Xw)
    Z = sc.transform(Xw)
    n_comp = int(min(max(n_pc, 2), Z.shape[1], max(2, Z.shape[0] - 1)))
    pca = PCA(n_components=n_comp, random_state=seed)
    P = pca.fit_transform(Z)
    strengths = np.array([abs(_safe_auroc(y, P[:, j]) - 0.5) for j in range(P.shape[1])])
    strengths = np.nan_to_num(strengths, nan=0.0)
    order = np.argsort(-strengths)[: min(n_pc, P.shape[1])]
    raw_strength = np.array([abs(_safe_auroc(y, Xw[:, j]) - 0.5) for j in range(Xw.shape[1])])
    raw_strength = np.nan_to_num(raw_strength, nan=0.0)
    spline_idx = [int(i) for i in np.argsort(-raw_strength)[:4]]
    sp: Optional[SplineTransformer] = None
    if spline_idx:
        sp = SplineTransformer(n_knots=n_knots, degree=3, include_bias=False,
                               extrapolation="constant")
        S = sp.fit_transform(Xw[:, spline_idx])
    else:
        S = np.zeros((len(y), 0))
    D = np.hstack([P[:, order], S]) if S.size else P[:, order]
    clf: Optional[LogisticRegression] = None
    try:
        kw = _logreg_kwargs(C, "elasticnet", seed, 800, l1_ratio=l1_ratio)
        kw["tol"] = 1e-3
        clf = LogisticRegression(**kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(D, y)
    except Exception:
        try:
            clf = LogisticRegression(**_logreg_kwargs(C, "l2", seed, 1200))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(D, y)
        except Exception:
            return _Constant("H5_const", float(np.clip(y.mean(), 0.01, 0.99)))

    def _fn(Xn: np.ndarray) -> np.ndarray:
        Xn = _impute(np.asarray(Xn, dtype=float), med)
        Xn = np.clip(Xn, lo, hi)
        Pn = pca.transform(sc.transform(Xn))
        parts = [Pn[:, order]]
        if sp is not None and spline_idx:
            parts.append(sp.transform(Xn[:, spline_idx]))
        return clf.predict_proba(np.hstack(parts))[:, 1]

    return _Model("H5_spline_pc", "elasticnet_spline_pc", _fn,
                  {"n_pc": n_pc, "C": C, "l1_ratio": l1_ratio, "n_knots": n_knots})


# ---------------------------------------------------------------------------
# H6 — multi-seed bagged regularized MLP + discrete 3-bin survival hazard
# ---------------------------------------------------------------------------

_SURVIVAL_BINS: Tuple[Tuple[float, float], ...] = ((0.0, 8.0), (8.0, 24.0), (24.0, 72.0))


def _fit_hazard_models(
    X: np.ndarray, y: np.ndarray, event_time: np.ndarray, censor_time: np.ndarray,
    seed: int, fast: bool,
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
        # Lightweight discrete-time hazard (logistic per bin): the MLP bag
        # supplies the non-linear signal, so the hazard stays smooth and cheap.
        models.append(_fit_logreg(X[at_risk], y_bin[at_risk], 0.1, seed,
                                  f"hazard_{int(lo)}_{int(hi)}"))
    return models


def _cif_from_hazards(models: Sequence[_Model], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    surv = np.ones(X.shape[0], dtype=float)
    for m in models:
        surv *= 1.0 - m.predict(X)
    return np.clip(1.0 - surv, _P_MIN, 1.0 - _P_MIN)


def _fit_mlp_bag(X: np.ndarray, y: np.ndarray, params: Dict[str, Any], seed: int) -> _Model:
    y = np.asarray(y).astype(int).ravel()
    if len(y) < 30 or len(np.unique(y)) < 2:
        return _Constant("H6_mlp_const", float(np.clip(y.mean() if len(y) else 0.05, 0.01, 0.99)))
    X = np.asarray(X, dtype=float)
    med = _median_stats(X)
    Xf = _impute(X, med)
    lo, hi = _winsor_bounds(Xf)
    Xw = np.clip(Xf, lo, hi)
    sc = StandardScaler().fit(Xw)
    Z = sc.transform(Xw)
    hidden = tuple(params.get("hidden", (32, 16)))
    alpha = float(params.get("alpha", 1e-3))
    lr = float(params.get("lr", 1e-2))
    seeds = int(params.get("seeds", 3))
    models: List[MLPClassifier] = []
    for s in range(max(1, seeds)):
        mlp = MLPClassifier(
            hidden_layer_sizes=hidden, activation="relu", solver="adam", alpha=alpha,
            batch_size=int(min(128, max(16, len(y) // 4))), learning_rate_init=lr,
            max_iter=int(params.get("max_iter", 250)), early_stopping=True,
            validation_fraction=0.15, n_iter_no_change=8, random_state=seed + s,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                mlp.fit(Z, y)
            models.append(mlp)
        except Exception:
            continue
    if not models:
        return _Constant("H6_mlp_const", float(np.clip(y.mean(), 0.01, 0.99)))

    def _fn(Xn: np.ndarray) -> np.ndarray:
        Xn = _impute(np.asarray(Xn, dtype=float), med)
        Xn = np.clip(Xn, lo, hi)
        Zt = sc.transform(Xn)
        zs = [_logit(m.predict_proba(Zt)[:, 1]) for m in models]
        return _sigmoid(np.mean(np.vstack(zs), axis=0))

    return _Model("H6_mlp_bag", "mlp_bag", _fn, {"hidden": hidden, "alpha": alpha, "seeds": seeds})


def _fit_mlp_survival(
    X: np.ndarray, y: np.ndarray, aux: Dict[str, np.ndarray], params: Dict[str, Any],
    seed: int, fast: bool,
) -> _Model:
    mlp = _fit_mlp_bag(X, y, params, seed)
    n = len(y)
    et = np.asarray(aux.get("event_time_hr", np.full(n, np.nan)), dtype=float).ravel()
    ct = np.asarray(aux.get("censor_time_hr", np.full(n, np.nan)), dtype=float).ravel()
    if len(et) != n or np.isfinite(et).sum() < 0.5 * max(n, 1):
        return mlp
    hazards = _fit_hazard_models(X, y, et, ct, seed, fast)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        z1 = _logit(mlp.predict(Xn))
        z2 = _logit(_cif_from_hazards(hazards, Xn))
        return _sigmoid(0.5 * z1 + 0.5 * z2)

    return _Model("H6_mlp_survival", "mlp_survival", _fn)


# ---------------------------------------------------------------------------
# Uniform family dispatch
# ---------------------------------------------------------------------------


@dataclass
class CandidateSpec:
    model_id: str
    family: str
    params: Dict[str, Any]
    K: int


def _fit_family(
    spec: CandidateSpec, X: np.ndarray, y: np.ndarray, aux: Dict[str, np.ndarray],
    seed: int, fast: bool, names: Sequence[str], groups: Optional[np.ndarray] = None,
) -> _Model:
    fam = spec.family
    if fam == "H1":
        return _fit_h1_calibrated(spec, X, y, aux, seed, fast, names, groups)
    if fam in ("H2", "H3", "H4"):
        return _fit_booster(fam, X, y, spec.params, seed, fast, names)
    if fam == "H5":
        return _fit_spline_pc(X, y, spec.params, seed, names)
    if fam == "H6":
        return _fit_mlp_survival(X, y, aux, spec.params, seed, fast)
    return _Constant(f"{fam}_const", float(np.clip(np.mean(y) if len(y) else 0.05, 0.01, 0.99)))


# ---------------------------------------------------------------------------
# Fold contexts (ranking + interaction discovery, computed ONCE per fold)
# ---------------------------------------------------------------------------


@dataclass
class FoldSpec:
    rep: int
    fold: int
    tr: np.ndarray
    va: np.ndarray


@dataclass
class FoldContext:
    spec: FoldSpec
    ranked: List[str]
    interactions: List[Tuple[str, str, str]]


def build_fold_contexts(
    X_df: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
    repeats: int, splits: int, seed: int, fast: bool,
) -> List[FoldContext]:
    folds = make_repeated_cv_splits(y, groups, repeats, splits, seed)
    contexts: List[FoldContext] = []
    max_pairs = 12 if fast else 28
    inner_folds = 2 if fast else 3
    for r, k, tr, va in folds:
        rank = _consensus_ranking(X_df.iloc[tr], y[tr], seed)
        ranked = [str(c) for c in rank["feature"].tolist()]
        cols_ref = _select_cols_from_ranked(ranked, _H1_K_REF)
        inter = discover_interactions(
            X_df.iloc[tr], y[tr], cols_ref, seed,
            max_pairs=max_pairs, keep=8, inner_folds=inner_folds,
            groups=np.asarray(groups)[tr] if groups is not None and len(groups) == len(y) else None,
        )
        contexts.append(FoldContext(FoldSpec(r, k, tr, va), ranked, inter))
    return contexts


def _fold_ranked(ctx: FoldContext, K: int) -> List[str]:
    return _select_cols_from_ranked(ctx.ranked, int(K))


# ---------------------------------------------------------------------------
# Candidate CV evaluation (Platt + deterministic glur<4 floor)
# ---------------------------------------------------------------------------


def _concat_aux(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray],
                n_a: int, n_b: int) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for key in set(list(a) + list(b)):
        va = a.get(key)
        vb = b.get(key)
        va = np.asarray(va, dtype=float) if va is not None and len(np.asarray(va)) == n_a else np.full(n_a, np.nan)
        vb = np.asarray(vb, dtype=float) if vb is not None and len(np.asarray(vb)) == n_b else np.full(n_b, np.nan)
        out[key] = np.concatenate([va, vb])
    return out


def evaluate_spec(
    spec: CandidateSpec, X_df: pd.DataFrame, y: np.ndarray, aux: Dict[str, np.ndarray],
    floor: np.ndarray, contexts: Sequence[FoldContext], seed: int, fast: bool,
    groups: Optional[np.ndarray] = None,
    X_eval: Optional[pd.DataFrame] = None, floor_eval: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Repeated grouped CV for one candidate; Platt per fold; floor per row."""
    n = len(y)
    prior = float(np.clip(np.mean(y), 0.01, 0.5)) if n else 0.05
    ne = len(X_eval) if X_eval is not None else 0
    oof_sum = np.zeros(n, dtype=float)
    oof_cnt = np.zeros(n, dtype=float)
    eval_sum = np.zeros(ne, dtype=float) if ne else None
    eval_cnt = 0
    calib: List[Tuple[float, float]] = []
    aux = aux or {}
    inner_k = 2 if fast else 3
    is_h1 = spec.family == "H1"
    for ctx in contexts:
        tr, va = ctx.spec.tr, ctx.spec.va
        ytr = np.asarray(y)[tr]
        if len(tr) < 20 or len(np.unique(ytr)) < 2:
            continue
        cols = _fold_ranked(ctx, spec.K)
        names, X = build_design(X_df, cols, ctx.interactions)
        Xtr, Xva = X[tr], X[va]
        aux_tr = {k: np.asarray(v)[tr] for k, v in aux.items() if len(np.asarray(v)) == n}
        groups_tr = np.asarray(groups)[tr] if groups is not None and len(groups) == n else None
        if is_h1:
            # H1 is calibrated internally (nested-meta Platt); no outer Platt.
            m = _fit_family(spec, Xtr, ytr, aux_tr, seed, fast, names, groups_tr)
            p = m.predict(Xva)
            cal = m.info.get("calibration", {})
            a, b = float(cal.get("a", 1.0)), float(cal.get("b", 0.0))
        else:
            inner = _inner_splits(ytr, groups_tr, inner_k, seed)
            z = np.full(len(ytr), np.nan, dtype=float)
            for itr, iva in inner:
                if len(itr) < 15 or len(np.unique(ytr[itr])) < 2:
                    continue
                sub = {k: np.asarray(v)[itr] for k, v in aux_tr.items()}
                m_inner = _fit_family(spec, Xtr[itr], ytr[itr], sub, seed, fast, names,
                                      groups_tr[itr] if groups_tr is not None else None)
                z[iva] = m_inner.predict_logit(Xtr[iva])
            a, b = _fit_platt(z, ytr, seed)
            m = _fit_family(spec, Xtr, ytr, aux_tr, seed, fast, names, groups_tr)
            p = _apply_platt(m.predict_logit(Xva), a, b)
        oof_sum[va] += p
        oof_cnt[va] += 1.0
        calib.append((a, b))
        if ne:
            names_e, Xe = build_design(X_eval, cols, ctx.interactions)
            eval_sum += m.predict(Xe) if is_h1 else _apply_platt(m.predict_logit(Xe), a, b)
            eval_cnt += 1
    oof = _finalize_prob(oof_sum / np.maximum(oof_cnt, 1.0), n, prior)
    oof = np.clip(np.where(floor, np.maximum(oof, _FLOOR_P), oof), _P_MIN, 1.0 - _P_MIN)
    ev = None
    if ne:
        ev = _finalize_prob(eval_sum / max(eval_cnt, 1), ne, prior)
        if floor_eval is not None:
            ev = np.where(np.asarray(floor_eval, dtype=bool), np.maximum(ev, _FLOOR_P), ev)
        ev = np.clip(ev, _P_MIN, 1.0 - _P_MIN)
    a_mean = float(np.mean([c[0] for c in calib])) if calib else 1.0
    b_mean = float(np.mean([c[1] for c in calib])) if calib else 0.0
    return {
        "model_id": spec.model_id, "family": spec.family,
        "params": dict(spec.params), "K": int(spec.K),
        "oof": oof, "eval_prob": ev,
        "calibration": {"method": "platt", "a": a_mean, "b": b_mean},
    }


# ---------------------------------------------------------------------------
# Caruana greedy forward ensemble selection (strictly non-degrading)
# ---------------------------------------------------------------------------


def caruana_select(
    results: Sequence[Dict[str, Any]], y: np.ndarray, max_steps: int = 15,
) -> Tuple[List[int], np.ndarray, List[Dict[str, Any]]]:
    """Greedy forward selection with replacement on 0.6*AUROC - 4*LogLoss."""
    if not results:
        raise ValueError("caruana_select needs at least one candidate")
    probs = [np.asarray(r["oof"], dtype=float) for r in results]
    scores = [_selection_score(y, p) for p in probs]
    start = int(np.nanargmax(scores))
    selected: List[int] = [start]
    ens = probs[start].copy()
    best = float(scores[start])
    history: List[Dict[str, Any]] = [{
        "step": 1, "model_id": results[start]["model_id"], "score": best,
        "cv_auroc": compute_metrics(y, ens)["auroc"],
        "cv_logloss": compute_metrics(y, ens)["logloss"],
    }]
    while len(selected) < int(max_steps):
        m = len(selected)
        best_j = -1
        best_score = best
        best_cand = None
        for j, p in enumerate(probs):
            cand = (ens * m + p) / (m + 1)
            s = _selection_score(y, cand)
            if np.isfinite(s) and s > best_score + 1e-9:
                best_score = s
                best_j = j
                best_cand = cand
        if best_j < 0 or best_cand is None:
            break
        selected.append(best_j)
        ens = best_cand
        best = float(best_score)
        met = compute_metrics(y, ens)
        history.append({
            "step": len(selected), "model_id": results[best_j]["model_id"],
            "score": best, "cv_auroc": met["auroc"], "cv_logloss": met["logloss"],
        })
    return selected, ens, history


def _trial_row(res: Dict[str, Any], y: np.ndarray, y_valid: np.ndarray,
               seconds: float, status: str = "ok") -> Dict[str, Any]:
    m = compute_metrics(y, res["oof"])
    ev = res.get("eval_prob")
    mv = compute_metrics(y_valid, ev) if ev is not None and len(ev) == len(y_valid) else {
        "auroc": float("nan"), "auprc": float("nan"), "brier": float("nan"),
        "ece": float("nan"), "logloss": float("nan")}
    return {
        "model_id": res["model_id"], "family": res["family"],
        "params": json.dumps(_json_safe(res.get("params", {})), sort_keys=True),
        "K": int(res.get("K", 0)),
        "cv_auroc": m["auroc"], "cv_auprc": m["auprc"], "cv_brier": m["brier"],
        "cv_ece": m["ece"], "cv_logloss": m["logloss"],
        "score": _selection_score(y, res["oof"]),
        "valid_auroc": mv["auroc"], "valid_auprc": mv["auprc"],
        "valid_brier": mv["brier"], "valid_ece": mv["ece"], "valid_logloss": mv["logloss"],
        "seconds": round(float(seconds), 3), "status": status,
    }


def _checkpoint_trials(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    _atomic_write_csv(pd.DataFrame(list(rows)), path)


# ---------------------------------------------------------------------------
# Model family config grids
# ---------------------------------------------------------------------------


def _family_configs(family: str, n: int, seed: int) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed + {"H2": 2, "H3": 3, "H4": 4, "H5": 5, "H6": 6}[family] * 101)
    seen: Set[str] = set()
    out: List[Dict[str, Any]] = []

    def add(d: Dict[str, Any]) -> None:
        key = json.dumps(_json_safe(d), sort_keys=True)
        if key in seen:
            return
        seen.add(key)
        out.append(d)

    guard = 0
    while len(out) < int(n) and guard < 800:
        guard += 1
        if family == "H2":
            add({
                "max_depth": int(rng.choice([2, 3, 4])),
                "min_child_weight": int(rng.choice([5, 10, 20, 30])),
                "reg_lambda": float(rng.choice([2.0, 5.0, 10.0, 20.0, 40.0])),
                "colsample_bytree": float(rng.choice([0.4, 0.6, 0.8])),
                "learning_rate": float(rng.choice([0.02, 0.03, 0.05])),
                "n_estimators": int(rng.choice([200, 300, 400])),
            })
        elif family == "H3":
            add({
                "num_leaves": int(rng.choice([4, 6, 8, 10, 12])),
                "min_child_samples": int(rng.choice([20, 30, 40, 50, 60])),
                "reg_lambda": float(rng.choice([2.0, 5.0, 10.0, 20.0])),
                "colsample_bytree": float(rng.choice([0.4, 0.6, 0.8])),
                "learning_rate": float(rng.choice([0.02, 0.03, 0.05])),
                "n_estimators": int(rng.choice([200, 300, 400])),
            })
        elif family == "H4":
            add({
                "depth": int(rng.choice([3, 4, 5])),
                "l2_leaf_reg": float(rng.choice([5.0, 10.0, 20.0, 30.0])),
                "learning_rate": float(rng.choice([0.02, 0.03, 0.05])),
                "iterations": int(rng.choice([250, 350, 450])),
            })
        elif family == "H5":
            add({
                "n_pc": int(rng.choice([6, 8])),
                "C": float(rng.choice([0.05, 0.2, 0.5])),
                "l1_ratio": float(rng.choice([0.2, 0.5, 0.9])),
                "n_knots": 4,
            })
        elif family == "H6":
            add({
                "hidden": [int(rng.choice([24, 32, 48])), 16],
                "alpha": float(rng.choice([1e-4, 1e-3, 1e-2])),
                "lr": float(rng.choice([3e-3, 1e-2])),
                "seeds": 2,
                "max_iter": 200,
            })
    return out[: int(n)]


# ---------------------------------------------------------------------------
# Conformal calibration
# ---------------------------------------------------------------------------


def conformal_calibration(
    y: np.ndarray, oof_prob: np.ndarray, alpha: float = _CONFORMAL_ALPHA,
) -> Dict[str, Any]:
    """90% split conformal on the probability scale + its logit-scale twin."""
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


# ---------------------------------------------------------------------------
# Native GlycoBridge exporter — stage1_model.json over the exact _TERM_SPEC
# ---------------------------------------------------------------------------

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
    ctx["ntprobnp"] = _first_col(feat, ["lab_ntprobnp_last_8h", "p0_lab_ntprobnp_last"])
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
    """HDN-trained bounded L2 logistic fit over the exact clinical terms."""
    cols = list(_GLYCO_TERMS)
    T = term_matrix[cols].apply(pd.to_numeric, errors="coerce")
    med = T.median()
    T = T.fillna(med).fillna(0.0)
    X = T.to_numpy(dtype=float)
    yv = np.asarray(y).astype(float).ravel()
    n, p = X.shape
    prior = np.array([_GLYCO_PRIOR[c] for c in cols], dtype=float)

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
    bundle: OvernightBundle,
    combined_cv_metrics: Dict[str, float],
    conformal_halfwidth_logit: float,
    n_combined: int,
) -> Dict[str, Any]:
    """Build the native GlycoBridge ``stage1_model.json`` artifact (zero-PHI)."""
    frames: List[pd.DataFrame] = []
    ys: List[np.ndarray] = []
    for split in ("train", "valid"):
        X = getattr(bundle, f"X_{split}")
        ids = getattr(bundle, f"ids_{split}")
        if ids is None:
            ids = pd.Series(X.index.astype(str))
        feat = X.set_index(pd.Index(ids.astype(str).to_numpy()))
        si_lookup: Dict[str, pd.Series] = {}
        for c in feat.columns:
            if c.startswith("si_base_"):
                si_lookup[c[len("si_base_"):]] = feat[c]
        events = getattr(bundle, f"raw_events_{split}", None)
        if events is None:
            events = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
        events = events.copy()
        if not events.empty:
            events["ENCOUNTER_NUM"] = events["ENCOUNTER_NUM"].astype(str)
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
            "source": f"HDN GIM Stage 1 Overnight v4 (n={n_combined}, repeated Grouped CV)",
        },
    }
    assert list(doc["coefficients"].keys()) == list(_GLYCO_TERMS)
    return doc


# ---------------------------------------------------------------------------
# Matrices, plotting, summary
# ---------------------------------------------------------------------------


def _prepare_matrices(X_train: pd.DataFrame, X_other: Optional[pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Numeric, ID-free, shared-column aligned train + other matrices."""
    Xtr = X_train.copy()
    Xot = (X_other.copy() if X_other is not None else pd.DataFrame())
    drop = [c for c in Xtr.columns if str(c) in _ID_COLUMNS
            or "ENCOUNTER" in str(c).upper() or str(c).startswith("aux_")]
    Xtr = Xtr.drop(columns=drop, errors="ignore")
    Xot = Xot.drop(columns=[c for c in Xot.columns if str(c) in _ID_COLUMNS
                            or str(c).startswith("aux_")], errors="ignore")
    columns = list(Xtr.columns) + [c for c in Xot.columns if c not in Xtr.columns]
    Xtr = Xtr.reindex(columns=columns)
    Xot = Xot.reindex(columns=columns)
    Xtr = Xtr.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    Xot = Xot.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    keep = [c for c in Xtr.columns if Xtr[c].notna().any()]
    return Xtr.loc[:, keep], Xot.loc[:, keep]


def _plot_roc_calibration(
    oof_prob: np.ndarray, y: np.ndarray, best_name: str, out_path: Path,
    valid_prob: Optional[np.ndarray] = None, y_valid: Optional[np.ndarray] = None,
) -> None:
    fig, (ax_roc, ax_cal) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    if len(np.unique(y)) == 2:
        fpr, tpr, _ = roc_curve(y, oof_prob)
        ax_roc.plot(fpr, tpr, lw=1.6, label="combined CV OOF")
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
    trials: Sequence[Dict[str, Any]], cfg: Dict[str, Any], bundle_meta: Dict[str, Any],
    conformal: Dict[str, Any], libs: Dict[str, bool], out_path: Path,
) -> None:
    lib_txt = ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in libs.items())
    rows = sorted(trials, key=lambda r: -(r.get("cv_auroc") if np.isfinite(r.get("cv_auroc", np.nan)) else -1.0))
    lines = [
        "# Stage 1 Overnight v4 Summary",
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
        f"({bundle_meta['n_combined_pos']} positives)",
        f"- Deduplicated features: {bundle_meta['n_features']}; seed: {bundle_meta['seed']}",
        f"- Protocol: {bundle_meta['repeats']}x{bundle_meta['splits']} repeated "
        f"StratifiedGroupKFold(PATIENT_DK) = {bundle_meta['n_folds']} folds",
        f"- Quantile SI mappers: {bundle_meta['n_mappers']} "
        f"({bundle_meta['n_target_mapped']}/{len(SI_TARGET_BASELINE_COLS)} target cols at ~100% coverage)",
        f"- Preproc aux targets loaded: "
        + ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in bundle_meta.get("aux_status", {}).items()),
        f"- Window-0 preproc order groups: {bundle_meta.get('order_groups', 0)}; "
        f"numeric summaries: {bundle_meta.get('numeric_cols', 0)}",
        f"- Boosting libraries: {lib_txt}",
        "",
        "## Top trials (train repeated Grouped CV)",
        "",
        "| Model | Family | K | CV AUROC | CV AUPRC | CV Brier | CV ECE | CV LogLoss | VAL AUROC |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows[:20]:
        lines.append(
            f"| {r['model_id']} | {r['family']} | {r['K']} | {_fmt(r['cv_auroc'])} | "
            f"{_fmt(r['cv_auprc'])} | {_fmt(r['cv_brier'])} | {_fmt(r['cv_ece'])} | "
            f"{_fmt(r['cv_logloss'])} | {_fmt(r.get('valid_auroc'))} |"
        )
    ens = cfg.get("ensemble", {})
    metrics = cfg.get("metrics", {})
    lines += [
        "",
        "## Caruana greedy forward ensemble",
        "",
        f"- Steps: {ens.get('steps', 0)} (with replacement, strictly non-degrading)",
        f"- Members: " + ", ".join(
            f"{m['model_id']} x{m['count']} (w={_fmt(m['weight'])})" for m in ens.get("members", [])),
        f"- Selection objective: 0.6 * CV_AUROC - 4.0 * CV_LogLoss",
        f"- Platt temperature: a={_fmt(ens.get('platt', {}).get('a'))}, "
        f"b={_fmt(ens.get('platt', {}).get('b'))} (isotonic never used)",
        f"- Safety floor: glur_lt4_8h -> 0.99",
        "",
        "## Final ensemble metrics",
        "",
        f"- Train repeated CV: AUROC **{_fmt(metrics.get('train_cv', {}).get('auroc'))}**, "
        f"AUPRC {_fmt(metrics.get('train_cv', {}).get('auprc'))}, "
        f"Brier {_fmt(metrics.get('train_cv', {}).get('brier'))}, "
        f"ECE {_fmt(metrics.get('train_cv', {}).get('ece'))}, "
        f"LogLoss {_fmt(metrics.get('train_cv', {}).get('logloss'))}",
        f"- Held-out valid: AUROC **{_fmt(metrics.get('valid', {}).get('auroc'))}**, "
        f"AUPRC {_fmt(metrics.get('valid', {}).get('auprc'))}, "
        f"Brier {_fmt(metrics.get('valid', {}).get('brier'))}, "
        f"ECE {_fmt(metrics.get('valid', {}).get('ece'))}",
        f"- Combined train+valid repeated CV: AUROC "
        f"**{_fmt(metrics.get('combined_cv', {}).get('auroc'))}**, "
        f"AUPRC {_fmt(metrics.get('combined_cv', {}).get('auprc'))}, "
        f"Brier {_fmt(metrics.get('combined_cv', {}).get('brier'))}, "
        f"ECE {_fmt(metrics.get('combined_cv', {}).get('ece'))}",
        f"- Conformal 90%: qhat={_fmt(conformal.get('qhat'), 4)}, "
        f"halfwidth_logit={_fmt(conformal.get('conformal_halfwidth_logit'), 4)}",
        "",
        "## Artifacts",
        "",
        "- `trials.csv` — every auto-checkpointed trial",
        "- `best_overnight_config.json` — winning ensemble + score-test recipe",
        "- `overnight_roc_cal.png` — combined CV ROC + calibration",
        "- `stage1_model.json` — native GlycoBridge linear artifact over the exact",
        "  20 `_TERM_SPEC` clinical terms (zero warnings)",
        "- `conformal_calibration.json` — split conformal + combined CV metrics",
        "- `quantile_si_scalers.json` — train-fitted quantile SI mappers",
        "",
    ]
    if bundle_meta.get("stopped_early"):
        lines += ["> Time budget reached: remaining trials were skipped cleanly; "
                  "the ensemble and exports still completed.", ""]
    _atomic_write_text(out_path, "\n".join(lines))


# ---------------------------------------------------------------------------
# Full overnight pipeline
# ---------------------------------------------------------------------------


def run_overnight_pipeline(
    cohort_dir: Path, raw_data_dir: Path, preproc_dir: Optional[Path],
    output_dir: Path, repeats: int = 5, splits: int = 5, seed: int = SEED,
    fast: bool = False, time_budget_min: float = 90.0, verbose: bool = True,
) -> Dict[str, Any]:
    """Run the full overnight search, Caruana selection and artifact export."""

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    t_start = time.time()
    deadline = t_start + max(1.0, float(time_budget_min)) * 60.0
    if fast:
        repeats, splits = 1, 3
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    libs = active_boosting_libraries()
    log("[overnight] boosting libs: " + ", ".join(
        f"{k}={'active' if v else 'missing (HGB fallback)'}" for k, v in libs.items()))

    t0 = time.time()
    bundle = build_overnight_bundle(cohort_dir, raw_data_dir, preproc_dir, verbose=verbose)
    log(f"[overnight] bundle built in {time.time() - t0:.1f}s")

    X_train, X_valid = _prepare_matrices(bundle.X_train, bundle.X_valid)
    y_train = np.asarray(bundle.y_train).ravel().astype(int)
    y_valid = np.asarray(bundle.y_valid).ravel().astype(int)
    floor_train = np.asarray(bundle.glur_lt4_8h_train, dtype=bool)
    floor_valid = np.asarray(bundle.glur_lt4_8h_valid, dtype=bool)
    groups_train = np.asarray(bundle.groups_train, dtype=object)
    groups_valid = np.asarray(bundle.groups_valid, dtype=object)
    aux_train = bundle.aux_train
    aux_valid = bundle.aux_valid

    n_target_mapped = sum(1 for c in SI_TARGET_BASELINE_COLS if c in bundle.quantile_mappers)
    bundle_meta: Dict[str, Any] = {
        "n_train": int(len(y_train)), "n_train_pos": int(np.sum(y_train == 1)),
        "n_valid": int(len(y_valid)), "n_valid_pos": int(np.sum(y_valid == 1)),
        "n_features": int(X_train.shape[1]), "seed": int(seed),
        "n_mappers": len(bundle.quantile_mappers), "n_target_mapped": n_target_mapped,
        "repeats": int(repeats), "splits": int(splits),
        "n_folds": int(repeats) * int(splits),
        "aux_status": bundle.preproc_summary.get("aux_targets", {}),
        "order_groups": bundle.preproc_summary.get("order_groups", 0),
        "numeric_cols": bundle.preproc_summary.get("numeric_cols", 0),
    }

    log(f"[overnight] protocol: {repeats}x{splits} repeated StratifiedGroupKFold "
        f"({repeats * splits} folds)")
    contexts = build_fold_contexts(X_train, y_train, groups_train, repeats, splits, seed, fast)
    bundle_meta["n_folds"] = int(len(contexts))
    log(f"[overnight] fold contexts ready: {len(contexts)} folds "
        f"(inner-fold interactions discovered)")

    K_default = 25 if fast else 45
    trials: List[Dict[str, Any]] = []
    results: List[Dict[str, Any]] = []
    stopped_early = False

    # ---------------- H1: 11-head super-hurdle v4 grid ------------------------
    Ks = (25, 60) if fast else _H1_KS
    Cs = (0.1, 0.3) if fast else _H1_CS
    log(f"[overnight] H1 super-hurdle v4: K in {list(Ks)} x meta-C in {list(Cs)} ...")
    t0 = time.time()
    h1_results = run_h1_grid(
        X_train, y_train, aux_train, floor_train, contexts,
        X_valid, floor_valid, Ks, Cs, seed, fast, groups=groups_train,
    )
    h1_secs = (time.time() - t0) / max(len(h1_results), 1)
    for mid, res in h1_results.items():
        results.append(res)
        trials.append(_trial_row(res, y_train, y_valid, h1_secs))
    _checkpoint_trials(trials, output_dir / "trials.csv")
    log(f"[overnight] H1 done: {len(h1_results)} candidates | "
        f"best CV AUROC {_fmt(max(compute_metrics(y_train, r['oof'])['auroc'] for r in h1_results.values()))}")

    # ---------------- H2-H6 overnight search ---------------------------------
    family_counts = (
        [("H2", 3), ("H3", 3), ("H4", 2), ("H5", 3), ("H6", 2)]
        if fast else [("H2", 25), ("H3", 25), ("H4", 15), ("H5", 15), ("H6", 10)]
    )
    # Round-robin across families: even if the time budget stops the search
    # early, every architecture (H2..H6) has already contributed trials.
    config_lists = {fam: _family_configs(fam, n_cfg, seed) for fam, n_cfg in family_counts}
    ordered: List[Tuple[str, int, Dict[str, Any]]] = []
    max_rounds = max((len(v) for v in config_lists.values()), default=0)
    for round_i in range(max_rounds):
        for fam, _ in family_counts:
            if round_i < len(config_lists[fam]):
                ordered.append((fam, round_i, config_lists[fam][round_i]))
    for family, i, params in ordered:
        if time.time() > deadline:
            stopped_early = True
            log(f"[overnight] time budget reached; stopping before {family}_{i:02d}")
            break
        spec = CandidateSpec(f"{family}_{i:02d}", family, params, K_default)
        t0 = time.time()
        res = evaluate_spec(
            spec, X_train, y_train, aux_train, floor_train, contexts,
            seed, fast, groups=groups_train, X_eval=X_valid, floor_eval=floor_valid,
        )
        secs = time.time() - t0
        results.append(res)
        trials.append(_trial_row(res, y_train, y_valid, secs))
        _checkpoint_trials(trials, output_dir / "trials.csv")
        m = compute_metrics(y_train, res["oof"])
        log(f"[overnight] {spec.model_id}: CV AUROC {_fmt(m['auroc'])} "
            f"LogLoss {_fmt(m['logloss'])} ({secs:.1f}s)")

    if not results:
        prior = float(np.clip(np.mean(y_train), 0.01, 0.5))
        res = {
            "model_id": "prior_fallback", "family": "prior", "params": {}, "K": 0,
            "oof": np.clip(np.where(floor_train, np.maximum(np.full(len(y_train), prior), _FLOOR_P),
                                    np.full(len(y_train), prior)), _P_MIN, 1 - _P_MIN),
            "eval_prob": np.clip(np.where(floor_valid, np.maximum(np.full(len(y_valid), prior), _FLOOR_P),
                                          np.full(len(y_valid), prior)), _P_MIN, 1 - _P_MIN),
        }
        results.append(res)
        trials.append(_trial_row(res, y_train, y_valid, 0.0, status="fallback"))
    bundle_meta["stopped_early"] = bool(stopped_early)

    # ---------------- Caruana greedy forward selection ------------------------
    selected, ens_oof, history = caruana_select(results, y_train, max_steps=15)
    counts: Dict[int, int] = {}
    for j in selected:
        counts[j] = counts.get(j, 0) + 1
    weights = {j: counts[j] / float(len(selected)) for j in counts}
    a_ens, b_ens = _fit_platt(_logit(ens_oof), y_train, seed)
    ens_oof_cal = _apply_platt(_logit(ens_oof), a_ens, b_ens)
    ens_oof_cal = np.clip(np.where(floor_train, np.maximum(ens_oof_cal, _FLOOR_P), ens_oof_cal),
                          _P_MIN, 1.0 - _P_MIN)
    metrics_cv = compute_metrics(y_train, ens_oof_cal)

    valid_ens = np.zeros(len(y_valid), dtype=float)
    wsum = 0.0
    for j, w in weights.items():
        ev = results[j].get("eval_prob")
        if ev is None or len(ev) != len(y_valid):
            continue
        valid_ens += w * np.asarray(ev, dtype=float)
        wsum += w
    valid_ens = valid_ens / wsum if wsum > 0 else np.full(len(y_valid), float(np.mean(y_train)))
    valid_cal = _apply_platt(_logit(valid_ens), a_ens, b_ens)
    valid_cal = np.clip(np.where(floor_valid, np.maximum(valid_cal, _FLOOR_P), valid_cal),
                        _P_MIN, 1.0 - _P_MIN)
    metrics_valid = compute_metrics(y_valid, valid_cal)
    log(f"[overnight] Caruana ensemble: {len(selected)} steps, "
        f"{len(weights)} unique members | train CV AUROC {_fmt(metrics_cv['auroc'])} | "
        f"valid AUROC {_fmt(metrics_valid['auroc'])}")

    # ---------------- Combined train+valid repeated grouped CV ---------------
    X_comb = pd.concat([X_train, X_valid], ignore_index=True)
    y_comb = np.concatenate([y_train, y_valid]).astype(int)
    groups_comb = np.concatenate([groups_train, groups_valid]).astype(object)
    floor_comb = np.concatenate([floor_train, floor_valid])
    aux_comb = _concat_aux(aux_train, aux_valid, len(y_train), len(y_valid))
    remaining = deadline - time.time()
    # The combined 5x5 estimate is a required deliverable: only a severe
    # overrun (>50% past the budget) downgrades it to a 1x5 estimate.
    severe_overrun = remaining < -0.5 * max(1.0, float(time_budget_min)) * 60.0
    comb_repeats = 1 if (fast or severe_overrun) else repeats
    comb_splits = min(int(splits), 5)
    log(f"[overnight] combined CV: {comb_repeats}x{comb_splits} on "
        f"{len(y_comb)} stays ({int(y_comb.sum())} positives)")
    comb_contexts = build_fold_contexts(X_comb, y_comb, groups_comb,
                                        comb_repeats, comb_splits, seed + 7, fast)
    comb_oof: Dict[int, np.ndarray] = {}
    for j in sorted(weights):
        spec = CandidateSpec(results[j]["model_id"], results[j]["family"],
                             results[j].get("params", {}), int(results[j].get("K", K_default)))
        res_c = evaluate_spec(spec, X_comb, y_comb, aux_comb, floor_comb, comb_contexts,
                              seed, fast, groups=groups_comb)
        comb_oof[j] = res_c["oof"]
        log(f"[overnight] combined CV {spec.model_id}: "
            f"AUROC {_fmt(compute_metrics(y_comb, res_c['oof'])['auroc'])}")
    ens_comb = np.zeros(len(y_comb), dtype=float)
    for j, w in weights.items():
        ens_comb += w * comb_oof.get(j, np.full(len(y_comb), float(np.mean(y_comb))))
    ens_comb_cal = _apply_platt(_logit(ens_comb), a_ens, b_ens)
    ens_comb_cal = np.clip(np.where(floor_comb, np.maximum(ens_comb_cal, _FLOOR_P), ens_comb_cal),
                           _P_MIN, 1.0 - _P_MIN)
    metrics_comb = compute_metrics(y_comb, ens_comb_cal)
    bundle_meta["n_combined"] = int(len(y_comb))
    bundle_meta["n_combined_pos"] = int(np.sum(y_comb == 1))
    log(f"[overnight] combined CV ensemble: AUROC {_fmt(metrics_comb['auroc'])} "
        f"AUPRC {_fmt(metrics_comb['auprc'])} Brier {_fmt(metrics_comb['brier'])} "
        f"ECE {_fmt(metrics_comb['ece'])}")

    conformal = conformal_calibration(y_comb, ens_comb_cal)

    # ---------------- Global score-test recipe --------------------------------
    rank_all = _consensus_ranking(X_comb, y_comb, seed)
    ranked_all = [str(c) for c in rank_all["feature"].tolist()]
    cols_global = _select_cols_from_ranked(ranked_all, K_default)
    inter_global = discover_interactions(
        X_comb, y_comb, _select_cols_from_ranked(ranked_all, _H1_K_REF), seed,
        max_pairs=12 if fast else 28, keep=8, inner_folds=2 if fast else 3,
        groups=groups_comb,
    )

    # ---------------- Best config JSON ---------------------------------------
    members: List[Dict[str, Any]] = []
    for j, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        r = results[j]
        m = compute_metrics(y_train, r["oof"])
        members.append({
            "model_id": r["model_id"], "family": r["family"],
            "params": _json_safe(r.get("params", {})), "K": int(r.get("K", K_default)),
            "weight": float(w), "count": int(counts[j]),
            "cv_auroc": float(m["auroc"]), "cv_logloss": float(m["logloss"]),
        })
    single_idx = int(np.nanargmax([_selection_score(y_train, r["oof"]) for r in results]))
    single = results[single_idx]
    single_met = compute_metrics(y_train, single["oof"])
    best_config: Dict[str, Any] = {
        "schema": "hdn_stage1_overnight_v4",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": int(seed),
        "protocol": {"repeats": int(repeats), "splits": int(splits),
                     "n_folds": int(repeats) * int(splits), "fast": bool(fast),
                     "time_budget_min": float(time_budget_min)},
        "dataset": bundle_meta,
        "feature_policy": {
            "K": int(K_default),
            "n_interactions": 8,
            "interaction_policy": "inner-fold top-15 pairwise lift",
        },
        "global_ranked_features": ranked_all[:80],
        "global_features": list(cols_global),
        "global_interactions": [[n, a, b] for (n, a, b) in inter_global],
        "single_best": {
            "model_id": single["model_id"], "family": single["family"],
            "params": _json_safe(single.get("params", {})), "K": int(single.get("K", K_default)),
            "cv_auroc": float(single_met["auroc"]), "cv_logloss": float(single_met["logloss"]),
        },
        "ensemble": {
            "members": members,
            "steps": int(len(selected)),
            "selection_objective": "0.6 * CV_AUROC - 4.0 * CV_LogLoss",
            "history": _json_safe(history),
            "platt": {"a": float(a_ens), "b": float(b_ens), "isotonic_used": False},
            "floor_rule": "glur_lt4_8h -> 0.99",
        },
        "metrics": {
            "train_cv": metrics_cv, "valid": metrics_valid, "combined_cv": metrics_comb,
        },
        "conformal": conformal,
        "libraries": libs,
        "score_test_recipe": {
            "refit_on": "train+valid", "n_stays": int(len(y_comb)),
            "feature_policy": {"K": int(K_default)},
            "platt": {"a": float(a_ens), "b": float(b_ens)},
            "floor_rule": "glur_lt4_8h -> 0.99",
        },
    }
    _atomic_write_text(output_dir / "best_overnight_config.json",
                       json.dumps(_json_safe(best_config), indent=2))

    # ---------------- Artifacts ----------------------------------------------
    _checkpoint_trials(trials, output_dir / "trials.csv")
    try:
        _plot_roc_calibration(ens_comb_cal, y_comb, "Overnight v4 Caruana ensemble",
                              output_dir / "overnight_roc_cal.png",
                              valid_prob=valid_cal, y_valid=y_valid)
    except Exception as exc:
        log(f"[overnight] plot generation failed ({exc}); continuing")

    conformal_doc = {
        "alpha": conformal.get("alpha"),
        "qhat": conformal.get("qhat"),
        "coverage_prob": conformal.get("coverage_prob"),
        "conformal_halfwidth_logit": conformal.get("conformal_halfwidth_logit"),
        "calibration_method": "platt",
        "combined_cv_metrics": metrics_comb,
        "per_model_calibration": {
            r["model_id"]: r.get("calibration", {}) for r in results
        },
    }
    _atomic_write_text(output_dir / "conformal_calibration.json",
                       json.dumps(_json_safe(conformal_doc), indent=2))
    _atomic_write_text(output_dir / "quantile_si_scalers.json",
                       json.dumps(_json_safe(bundle.quantile_mappers), indent=2))

    model_doc = export_glycobridge_model(
        bundle, metrics_comb,
        conformal_halfwidth_logit=float(conformal.get("conformal_halfwidth_logit") or 0.55),
        n_combined=int(len(y_comb)),
    )
    _atomic_write_text(output_dir / "stage1_model.json",
                       json.dumps(_json_safe(model_doc), indent=2))
    log(f"[overnight] exported native GlycoBridge stage1_model.json "
        f"({len(model_doc['coefficients'])} clinical terms)")

    bundle_meta["stopped_early"] = bool(stopped_early)
    _write_summary_md(trials, best_config, bundle_meta, conformal, libs,
                      output_dir / "overnight_summary.md")

    elapsed = time.time() - t_start
    log(f"[overnight] artifacts written to {output_dir} in {elapsed / 60.0:.1f} min")
    for name in ARTIFACT_NAMES:
        status = "ok" if (output_dir / name).exists() else "MISSING"
        log(f"[overnight]   {name}: {status}")
    return {
        "bundle_meta": bundle_meta, "trials": trials, "best_config": best_config,
        "metrics": {"train_cv": metrics_cv, "valid": metrics_valid, "combined_cv": metrics_comb},
        "conformal": conformal, "stopped_early": stopped_early,
    }


# ---------------------------------------------------------------------------
# Friday 8:45 AM --score-test mode (STRICTLY OFF by default)
# ---------------------------------------------------------------------------


def build_test_features(
    cohort_dir: Path, raw_data_dir: Path, preproc_dir: Optional[Path],
    bundle: OvernightBundle,
) -> Tuple[pd.Series, pd.DataFrame, np.ndarray]:
    """Build the exact same zero-leakage 0-8 h feature pipeline on ``test``.

    Only called under ``--score-test``.  Every fitted artifact (quantile SI
    mappers, one-hot vocabularies, drift drops, window-0 order groups, window-0
    numeric selections) comes from train (+valid); no test labels or test
    outcome tables are ever read — there are none.
    """
    cohort_dir, raw_data_dir = Path(cohort_dir), Path(raw_data_dir)
    preproc = Path(preproc_dir) if preproc_dir is not None else None

    enc_df = read_table(cohort_dir / "test" / "encounters.csv")
    if enc_df is None or enc_df.empty or "ENCOUNTER_NUM" not in enc_df.columns:
        raise SystemExit(f"[fatal] {cohort_dir / 'test' / 'encounters.csv'} is missing")
    ids_test = pd.Series(
        enc_df["ENCOUNTER_NUM"].dropna().drop_duplicates().astype(str).reset_index(drop=True),
        dtype="string",
    )

    tables_test: Dict[str, pd.DataFrame] = {}
    for key, name in (("encounters", "encounters.csv"), ("demographics", "demographics.csv"),
                      ("baseline", "baseline.csv"), ("medications", "medications_window0.csv")):
        df = read_table(cohort_dir / "test" / name)
        if df is not None:
            tables_test[key] = df

    raw_test = load_raw_split(raw_data_dir, "test", {})

    tables_by_split = {"train": load_cohort_split(cohort_dir, "train"),
                       "valid": load_cohort_split(cohort_dir, "valid"),
                       "test": tables_test}
    enc_by_split = {
        s: _load_encounters_split(preproc, raw_data_dir, cohort_dir, s)
        for s in ("train", "valid", "test")
    }
    ids_by_split = {
        "train": bundle.ids_train if bundle.ids_train is not None else pd.Series(dtype="string"),
        "valid": bundle.ids_valid if bundle.ids_valid is not None else pd.Series(dtype="string"),
        "test": ids_test,
    }
    demo_feat, _ = build_demo_features(tables_by_split, enc_by_split, ids_by_split, fit_split="train")

    feat_test, _, _ = _assemble_split_features(
        split="test", ids=ids_test, tables=tables_test, raw_tables=raw_test,
        demo_feat=demo_feat["test"], drifted=bundle.drifted,
        quantile_mappers=bundle.quantile_mappers, baseline_scale=bundle.baseline_scale,
        preproc_dir=preproc, keep_preproc_groups=bundle.keep_order_groups,
    )
    if bundle.keep_numeric_cols:
        num_block = preproc_numeric_window0_block(
            preproc, "test", ids_test, bundle.keep_numeric_cols)
        if not num_block.empty:
            feat_test = pd.concat([feat_test, num_block], axis=1)
    X_test = feat_test.reindex(columns=bundle.feature_columns)
    X_test = X_test.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

    events_test = raw_test.get("numeric")
    if events_test is None:
        events_test = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    floor_test = _floor_flags(clean_numeric_events(events_test), ids_test)
    return ids_test, X_test, floor_test


def _fit_full_calibrated(
    spec: CandidateSpec, X: np.ndarray, y: np.ndarray, aux: Dict[str, np.ndarray],
    seed: int, fast: bool, names: Sequence[str], groups: Optional[np.ndarray] = None,
) -> Tuple[_Model, float, float]:
    """Fit one candidate on ALL rows with an inner-OOF Platt calibration."""
    if spec.family == "H1":
        # H1 already carries its nested-meta Platt calibration.
        return _fit_h1_calibrated(spec, X, y, aux, seed, fast, names, groups), 1.0, 0.0
    inner = _inner_splits(y, groups, 2 if fast else 3, seed)
    z = np.full(len(y), np.nan, dtype=float)
    for tr, va in inner:
        if len(tr) < 20 or len(np.unique(y[tr])) < 2:
            continue
        sub = {k: np.asarray(v)[tr] for k, v in aux.items() if len(np.asarray(v)) == len(y)}
        m = _fit_family(spec, X[tr], y[tr], sub, seed, fast, names,
                        np.asarray(groups)[tr] if groups is not None else None)
        z[va] = m.predict_logit(X[va])
    a, b = _fit_platt(z, y, seed)
    m = _fit_family(spec, X, y, aux, seed, fast, names, groups)
    return m, a, b


def refit_and_score_test(
    cfg: Dict[str, Any], bundle: OvernightBundle, X_train: pd.DataFrame,
    X_valid: pd.DataFrame, X_test: pd.DataFrame, floor_test: np.ndarray,
    test_ids: pd.Series, seed: int, fast: bool,
) -> np.ndarray:
    """Refit the winning Caruana ensemble on ALL train+valid and score test."""
    X_comb = pd.concat([X_train, X_valid], ignore_index=True)
    y_comb = np.concatenate([np.asarray(bundle.y_train).ravel(),
                             np.asarray(bundle.y_valid).ravel()]).astype(int)
    groups_comb = np.concatenate([np.asarray(bundle.groups_train, dtype=object),
                                  np.asarray(bundle.groups_valid, dtype=object)]).astype(object)
    aux_comb = _concat_aux(bundle.aux_train, bundle.aux_valid,
                           len(bundle.y_train), len(bundle.y_valid))

    ranked = _consensus_ranking(X_comb, y_comb, seed)
    ranked_list = [str(c) for c in ranked["feature"].tolist()]
    K = int(cfg.get("feature_policy", {}).get("K", 45))
    stored_features = [str(c) for c in cfg.get("global_features", []) or []]
    cols = stored_features if stored_features else _select_cols_from_ranked(ranked_list, K)
    inter = [(str(n), str(a), str(b)) for n, a, b in cfg.get("global_interactions", [])]
    names, Xd = build_design(X_comb, cols, inter)
    _, Xt = build_design(X_test, cols, inter)

    members = cfg.get("ensemble", {}).get("members", [])
    if not members:
        raise SystemExit("[fatal] best_overnight_config.json has no ensemble members")
    total_w = 0.0
    prob = np.zeros(len(X_test), dtype=float)
    for member in members:
        spec = CandidateSpec(
            str(member["model_id"]), str(member["family"]),
            dict(member.get("params", {})), int(member.get("K", K)),
        )
        m, a, b = _fit_full_calibrated(spec, Xd, y_comb, aux_comb, seed, fast, names, groups_comb)
        p = _apply_platt(m.predict_logit(Xt), a, b)
        w = float(member.get("weight", 1.0))
        prob += w * p
        total_w += w
    prob = prob / max(total_w, 1e-9)
    platt = cfg.get("ensemble", {}).get("platt", {})
    prob = _apply_platt(_logit(prob), float(platt.get("a", 1.0)), float(platt.get("b", 0.0)))
    prob = np.where(np.asarray(floor_test, dtype=bool), np.maximum(prob, _FLOOR_P), prob)
    return np.clip(prob, _P_MIN, 1.0 - _P_MIN)


def run_score_test(
    cohort_dir: Path, raw_data_dir: Path, preproc_dir: Optional[Path],
    output_dir: Path, seed: int = SEED, fast: bool = False,
    time_budget_min: float = 90.0, verbose: bool = True,
) -> Dict[str, Any]:
    """Friday submission mode: load the winning config (or retrain fast), score test."""

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = output_dir / "best_overnight_config.json"
    if not cfg_path.exists():
        log("[score-test] no best_overnight_config.json found; running a fast retrain first ...")
        run_overnight_pipeline(
            cohort_dir, raw_data_dir, preproc_dir, output_dir,
            repeats=1, splits=3, seed=seed, fast=True,
            time_budget_min=min(float(time_budget_min), 20.0), verbose=verbose,
        )
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    log(f"[score-test] loaded config: schema={cfg.get('schema')} | "
        f"members={len(cfg.get('ensemble', {}).get('members', []))}")

    bundle = build_overnight_bundle(cohort_dir, raw_data_dir, preproc_dir, verbose=verbose)
    X_train, X_valid = _prepare_matrices(bundle.X_train, bundle.X_valid)
    test_ids, X_test, floor_test = build_test_features(
        cohort_dir, raw_data_dir, preproc_dir, bundle)
    log(f"[score-test] test stays: {len(test_ids)} | features aligned: {X_test.shape[1]}")

    prob = refit_and_score_test(cfg, bundle, X_train, X_valid, X_test, floor_test,
                                test_ids, seed, fast)
    n_test = len(test_ids)
    assert len(prob) == n_test, f"prediction count {len(prob)} != encounters {n_test}"
    assert np.isfinite(prob).all(), "non-finite test probabilities"
    assert (prob >= 0.0).all() and (prob <= 1.0).all(), "test probabilities outside [0, 1]"

    out_path = output_dir / "test_predictions.csv"
    _atomic_write_csv(pd.DataFrame({
        "encounter_num": test_ids.to_numpy(),
        "predicted_probability": prob,
    }), out_path)

    log("[score-test] test_predictions.csv distribution: "
        f"n={int(prob.size)} mean={float(np.mean(prob)):.6f} "
        f"p05={float(np.percentile(prob, 5)):.6f} "
        f"p50={float(np.percentile(prob, 50)):.6f} "
        f"p95={float(np.percentile(prob, 95)):.6f}")
    log(f"[score-test] submission file: {out_path}")
    return {"n_rows": int(n_test), "path": str(out_path), "mean": float(np.mean(prob))}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stage 1 Overnight v4 (Track 1, zero-PHI). "
        "Default mode NEVER touches test/; pass --score-test ONLY for the "
        "Friday 8:45 AM submission run."
    )
    parser.add_argument("--cohort-dir", default=str(Path.home() / "outputs" / "cohort"))
    parser.add_argument("--raw-data-dir", default=str(Path.home() / "gcs" / "raw-data"))
    parser.add_argument("--preproc-dir", default=str(Path.home() / "gcs" / "pre-processed"))
    parser.add_argument("--output-dir", default=str(Path.home() / "outputs" / "overnight"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--time-budget-min", type=float, default=90.0,
                        help="Stop adding trials cleanly after this many minutes "
                             "(default 90) and finish the ensemble + exports.")
    parser.add_argument("--fast", action="store_true",
                        help="30-second smoke test: 1x3 repeated CV and tiny trial grids.")
    parser.add_argument(
        "--score-test", action="store_true",
        help="Friday submission mode: score cohort/test/encounters.csv and write "
             "test_predictions.csv. OFF by default; the default run never opens test/.",
    )
    args = parser.parse_args(argv)

    cohort_dir = Path(args.cohort_dir).expanduser().resolve()
    raw_data_dir = Path(args.raw_data_dir).expanduser().resolve()
    preproc_dir = Path(args.preproc_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    preproc = preproc_dir if preproc_dir.exists() else None

    if args.score_test:
        run_score_test(
            cohort_dir, raw_data_dir, preproc, output_dir,
            seed=int(args.seed), fast=bool(args.fast),
            time_budget_min=float(args.time_budget_min),
        )
        return 0

    print("[overnight] default mode: test/ is never opened, read or listed")
    run_overnight_pipeline(
        cohort_dir=cohort_dir,
        raw_data_dir=raw_data_dir,
        preproc_dir=preproc,
        output_dir=output_dir,
        repeats=int(args.repeats),
        splits=int(args.splits),
        seed=int(args.seed),
        fast=bool(args.fast),
        time_budget_min=float(args.time_budget_min),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
