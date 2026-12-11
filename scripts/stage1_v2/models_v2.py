"""Stage 1 Arena v2 — five leakage-safe model families for Track 1.

Track 1 is *Diabetes 0-72 h hypoglycaemia* on the GIM cohort.  v1 topped out
at ``0.716`` validation AUROC; v2 pushes for ``0.80-0.85`` calibrated AUROC by
compounding clinical syndromes, full AHFS pharmacology rollups, a soft-threshold
multi-task hurdle and a fixed (Platt-only) super-ensemble.

Every runner consumes the v2 feature bundle
(:class:`scripts.stage1_v2.features_v2.DatasetBundleV2`) plus a list of
``(train_idx, valid_idx)`` CV splits over the *training* rows and returns the
arena contract::

    {"name": str, "oof_prob": np.ndarray, "valid_prob": np.ndarray,
     "notes": str, "extra": dict}

Leakage discipline (non-negotiable)
-----------------------------------
* Feature ranking / selection, imputation, winsorisation, scaling, PCA, spline
  knots, calibration and blend weights are fit **strictly inside** each outer
  training fold.
* Auxiliary 0-72 h targets are *training targets* only; they are never features.
* Inner-OOF meta features (V1) and inner-CV blend weights (V2-V4) are generated
  with nested splits that live entirely inside the outer training fold.
* The only row-level "future" signal is the deterministic ``glur_lt4_8h``
  admission floor, which depends solely on the 0-8 h window and is therefore
  known at scoring time.

Only numpy / pandas / scipy / scikit-learn are required.  ``xgboost``,
``lightgbm`` and ``catboost`` are auto-detected accelerators and degrade
gracefully to ``HistGradientBoosting*`` / ``Ridge`` / ``LogisticRegression``.
"""

from __future__ import annotations

import inspect
import math
import re
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import RobustScaler, SplineTransformer, StandardScaler

try:  # package import (``stage1_v2.models_v2``)
    from .features_v2 import DatasetBundleV2  # noqa: F401
except Exception:  # pragma: no cover - tolerate direct module import
    DatasetBundleV2 = Any  # type: ignore[assignment,misc]

# --- optional boosted libraries ------------------------------------------------
try:
    import xgboost as _xgb  # type: ignore

    _HAS_XGB = True
except Exception:  # pragma: no cover - optional dependency
    _xgb = None  # type: ignore[assignment]
    _HAS_XGB = False

try:
    import lightgbm as _lgb  # type: ignore

    _HAS_LGBM = True
except Exception:  # pragma: no cover - optional dependency
    _lgb = None  # type: ignore[assignment]
    _HAS_LGBM = False

try:
    import catboost as _cat  # type: ignore

    _HAS_CAT = True
except Exception:  # pragma: no cover - optional dependency
    _cat = None  # type: ignore[assignment]
    _HAS_CAT = False


__all__ = [
    "MODELS",
    "SUPER_ENSEMBLE",
    "run_v1_super_hurdle_multitask",
    "run_v2_boosted_syndrome_ensemble",
    "run_v3_soft_label_distilled_gbdt",
    "run_v4_survival_and_syndrome_spline",
    "run_v5_fixed_platt_super_ensemble",
    "compute_metrics",
    "active_boosting_libraries",
    "audit_syndrome_features",
    "export_portable_model",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_P_MIN = 1e-6
_FLOOR_P = 0.99
_SEED = 42
_CONFORMAL_ALPHA = 0.10

_V1_K = 45
_V1_RAW_META = 10
_V2_KS: Tuple[int, ...] = (35, 60)
_V3_K = 45
_V4_K = 45
_PORTABLE_K = 32

_SURVIVAL_BINS: Tuple[Tuple[float, float], ...] = (
    (0.0, 8.0),
    (8.0, 24.0),
    (24.0, 72.0),
)

_AUX_KEYS: Tuple[str, ...] = (
    "has_glur_72h",
    "log_min_glur_72h",
    "log_min_glpoc_72h",
    "aux_any_hypo_72h",
    "aux_soft_glur_lt5_72h",
    "aux_soft_any_lt45_72h",
    "soft_target_72h",
    "event_time_hr",
    "censor_time_hr",
)

# Glucose / renal / insulin families are always preserved by Top-K selection.
_GLUCOSE_RE = re.compile(r"glur|glpoc|glucose|gluc", re.IGNORECASE)
_RENAL_RE = re.compile(r"lab_cr|(^|_)creat|urea|egfr|bun|kdigo|aki", re.IGNORECASE)
_INSULIN_RE = re.compile(r"insulin|antidiabetic|sulf|gliclaz|sliding", re.IGNORECASE)
_CORE_RE = re.compile(
    r"glur|glpoc|glucose|gluc|lab_cr|(^|_)creat|urea|egfr|bun|"
    r"insulin|antidiabetic|syndrom|ahfs|rollup|roll_up",
    re.IGNORECASE,
)
# "Newly engineered" clinical syndromes + AHFS pharmacology rollups.
_SYNDROME_RE = re.compile(
    r"syndrom|ahfs|rollup|roll_up|pharm|drug|med_|_med|medclass|med_class|"
    r"sglt|dpp|glp1|glp_1|sulf|gliclaz|metformin|steroid|beta.?block|diuretic|"
    r"npo|fast|sepsis|septic|aki|delirium|ciwa|shock|resp|cardiac|hfn|ahf|"
    r"heart_fail|sad|sdr|sirs|qsofa|news|sofa|phenotype|cluster|score|index",
    re.IGNORECASE,
)
# Narrower filter for the "newly engineered syndrome / pharmacology" audit:
# clinical syndromes, risk scores and AHFS medication rollups — not raw vitals.
_AUDIT_RE = re.compile(
    r"syndrom|syn_|_syn|ahfs|rollup|roll_up|pharm|drug|med_|_med|medclass|med_class|"
    r"sglt|dpp|glp1|glp_1|sulf|gliclaz|metformin|steroid|beta.?block|diuretic|"
    r"npo|fast|sepsis|septic|aki|kdigo|delirium|ciwa|shock|heart_fail|hfn|ahf|"
    r"sad|sdr|sirs|qsofa|sofa|news2|phenotype|cluster",
    re.IGNORECASE,
)
_ID_COLUMNS = {
    "ENCOUNTER_NUM",
    "PATIENT_DK",
    "ENCOUNTER_NUM_x",
    "ENCOUNTER_NUM_y",
    "PATIENT_DK_x",
    "PATIENT_DK_y",
    "index",
    "Unnamed: 0",
}

# scikit-learn 1.10 replaced ``C``/``penalty`` with ``alpha``/``l1_ratio``.
_LR_USES_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters

_META_NAMES: Tuple[str, ...] = (
    "logit_p_has_glur",
    "pred_log_min_glur",
    "pred_log_min_glpoc",
    "logit_p_hypo_given_draw",
    "logit_p_aux_any_hypo",
    "logit_p_soft_lt5",
    "logit_p_soft_any_lt45",
    "logit_p_draw_x_cond",
    "logit_p_draw_x_soft_lt5",
)


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _logreg_kwargs(
    C: float,
    penalty: str = "l2",
    seed: int = _SEED,
    max_iter: int = 4000,
) -> Dict[str, Any]:
    """Version-adaptive ``LogisticRegression`` keyword arguments."""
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
        "C": float(C),
        "penalty": penalty,
        "solver": "liblinear" if penalty == "l1" else "lbfgs",
        "max_iter": int(max_iter),
        "random_state": seed,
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


def _safe_brier(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float).ravel()
    p = np.asarray(p, dtype=float).ravel()
    m = np.isfinite(y) & np.isfinite(p)
    if m.sum() == 0:
        return float("nan")
    return float(np.mean((p[m] - y[m]) ** 2))


def _calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Slope of ``y ~ logit(p)``; 1.0 is perfectly calibrated."""
    y = np.asarray(y).astype(int).ravel()
    if len(np.unique(y)) < 2:
        return float("nan")
    try:
        lr = LogisticRegression(**_logreg_kwargs(1e6, "l2", _SEED, 2000))
        lr.fit(_logit(p).reshape(-1, 1), y)
        return float(lr.coef_[0, 0])
    except Exception:  # pragma: no cover - defensive
        return float("nan")


def compute_metrics(
    y_true: Any, prob: Any, adm_hypo: Any = None
) -> Dict[str, float]:
    """Zero-PHI metric suite for one prediction vector.

    Returns ``auroc, auprc, brier, ece, incident_auroc, calibration_slope``.
    Degenerate subsets yield ``nan`` instead of raising.
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(prob, dtype=float).ravel()
    keep = np.isfinite(y) & np.isfinite(p)
    y, p = y[keep], np.clip(p[keep], 0.0, 1.0)
    out: Dict[str, float] = {
        "auroc": float("nan"),
        "auprc": float("nan"),
        "brier": _safe_brier(y, p),
        "ece": _ece(y, p),
        "incident_auroc": float("nan"),
        "calibration_slope": float("nan"),
    }
    if len(y) == 0 or len(np.unique(y)) < 2:
        return out
    out["auroc"] = _safe_auroc(y, p)
    out["auprc"] = _safe_auprc(y, p)
    out["calibration_slope"] = _calibration_slope(y, p)
    if adm_hypo is not None:
        adm = np.asarray(adm_hypo, dtype=float).ravel()
        adm = adm[keep] if adm.size == keep.size else None
        if adm is not None:
            m = adm == 0
            if m.any() and len(np.unique(y[m])) == 2:
                out["incident_auroc"] = _safe_auroc(y[m], p[m])
    return out


def _finalize_prob(p: Any, n: int, prior: float) -> np.ndarray:
    """Coerce any prediction vector into ``n`` finite probabilities."""
    if n <= 0:
        return np.array([], dtype=float)
    arr = np.asarray(p, dtype=float).ravel() if p is not None else np.array([])
    if arr.size == 0:
        return np.full(n, float(np.clip(prior, _P_MIN, 1.0 - _P_MIN)))
    if arr.size != n:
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
        else:  # pragma: no cover - defensive
            X[bad] = 0.0
    return X


def _winsor_bounds(
    X: np.ndarray, lo_q: float = 0.01, hi_q: float = 0.99
) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    if X.size == 0:
        return np.array([]), np.array([])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lo = np.nanquantile(X, lo_q, axis=0)
        hi = np.nanquantile(X, hi_q, axis=0)
    lo = np.where(np.isfinite(lo), lo, -np.inf)
    hi = np.where(np.isfinite(hi), hi, np.inf)
    return lo, hi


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


# ---------------------------------------------------------------------------
# Bundle plumbing
# ---------------------------------------------------------------------------


def _as_frame(obj: Any, prefix: str = "f") -> pd.DataFrame:
    if obj is None:
        return pd.DataFrame()
    if isinstance(obj, pd.DataFrame):
        frame = obj.copy()
    elif isinstance(obj, pd.Series):
        frame = obj.to_frame(name=f"{prefix}0")
    elif isinstance(obj, dict):
        frame = pd.DataFrame(obj)
    elif hasattr(obj, "toarray"):  # scipy sparse
        frame = pd.DataFrame(np.asarray(obj.toarray()))
    else:
        arr = np.asarray(obj)
        if arr.ndim == 0:
            return pd.DataFrame()
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        frame = pd.DataFrame(arr)
    seen: Dict[str, int] = {}
    cols: List[str] = []
    for c in frame.columns:
        name = str(c)
        if name in seen:
            seen[name] += 1
            name = f"{name}__dup{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    frame.columns = cols
    return frame.reset_index(drop=True)


def _target(bundle: Any, split: str) -> np.ndarray:
    obj = getattr(bundle, f"y_{split}", None)
    if obj is None:
        return np.array([], dtype=int)
    arr = np.asarray(obj).ravel()
    try:
        arr = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)
    except Exception:  # pragma: no cover - defensive
        return np.zeros(len(arr), dtype=int)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    return np.rint(arr).astype(int)


def _align_vector(val: Any, n: int) -> np.ndarray:
    """Coerce an auxiliary target to a positional float array of length ``n``."""
    if val is None:
        return np.full(n, np.nan)
    if isinstance(val, pd.DataFrame):
        val = val.iloc[:, 0] if val.shape[1] else pd.Series(dtype=float)
    if isinstance(val, pd.Series):
        arr = val.to_numpy()
    else:
        arr = np.asarray(val)
        if arr.ndim > 1:
            arr = arr.ravel()
    try:
        arr = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)
    except Exception:  # pragma: no cover - defensive
        return np.full(n, np.nan)
    if len(arr) != n:
        out = np.full(n, np.nan)
        k = min(n, len(arr))
        out[:k] = arr[:k]
        return out
    return np.asarray(arr, dtype=float)


def _aux_series(bundle: Any, key: str, n: int) -> np.ndarray:
    """Fetch one training-only auxiliary target (dict / DataFrame / attribute)."""
    if n <= 0:
        return np.array([], dtype=float)
    container = getattr(bundle, "aux_train", None)
    if container is None:
        return np.full(n, np.nan)
    val: Any = None
    if isinstance(container, dict):
        if key in container:
            val = container[key]
        else:
            lookup = {str(k).lower(): k for k in container}
            real = lookup.get(key.lower())
            if real is not None:
                val = container[real]
    elif isinstance(container, pd.DataFrame):
        lookup = {str(c).lower(): c for c in container.columns}
        real = lookup.get(key.lower())
        if real is not None:
            val = container[real]
    else:
        val = getattr(container, key, None)
    if val is None:
        val = getattr(bundle, f"{key}_train", None)
    return _align_vector(val, n)


def _floor_flags(bundle: Any, split: str, n: int) -> np.ndarray:
    """Deterministic 0-8 h ``lab_glur < 4.0`` admission floor flags."""
    if n <= 0:
        return np.array([], dtype=bool)
    cand = getattr(bundle, f"glur_lt4_8h_{split}", None)
    if cand is None:
        return np.zeros(n, dtype=bool)
    arr = _align_vector(cand, n)
    flags = np.zeros(n, dtype=bool)
    m = np.isfinite(arr)
    flags[m] = arr[m] >= 0.5
    return flags


def _prepare_data(bundle: Any) -> Dict[str, Any]:
    """Aligned, numeric, ID-free train/valid matrices + training-only aux."""
    Xtr = _as_frame(getattr(bundle, "X_train", None), "train")
    Xva = _as_frame(getattr(bundle, "X_valid", None), "valid")
    ytr = _target(bundle, "train")
    yva = _target(bundle, "valid")
    n_tr, n_va = len(ytr), len(yva)
    if n_tr == 0:
        raise ValueError("bundle.y_train is empty; cannot run Stage 1 v2 models")

    drop = [c for c in Xtr.columns if str(c) in _ID_COLUMNS or "ENCOUNTER" in str(c).upper()]
    Xtr = Xtr.drop(columns=drop, errors="ignore")
    Xva = Xva.drop(columns=[c for c in Xva.columns if str(c) in _ID_COLUMNS], errors="ignore")

    columns = list(Xtr.columns) + [c for c in Xva.columns if c not in Xtr.columns]
    Xtr = Xtr.reindex(columns=columns)
    Xva = Xva.reindex(columns=columns)

    Xtr = Xtr.apply(pd.to_numeric, errors="coerce")
    Xva = Xva.apply(pd.to_numeric, errors="coerce")
    Xtr = Xtr.replace([np.inf, -np.inf], np.nan)
    Xva = Xva.replace([np.inf, -np.inf], np.nan)

    keep = [c for c in Xtr.columns if Xtr[c].notna().any()]
    Xtr = Xtr.loc[:, keep]
    Xva = Xva.loc[:, keep]

    if Xtr.shape[1] == 0:  # pragma: no cover - degenerate bundle
        Xtr = pd.DataFrame({"__bias__": np.zeros(n_tr)})
        Xva = pd.DataFrame({"__bias__": np.zeros(max(n_va, 0))})

    if n_va > 0 and Xva.shape[0] != n_va:
        Xva = pd.DataFrame(np.nan, index=range(n_va), columns=Xtr.columns)

    aux = {k: _aux_series(bundle, k, n_tr) for k in _AUX_KEYS}
    prior = float(np.clip(ytr.mean(), 0.01, 0.5)) if n_tr else 0.05

    return {
        "Xtr_df": Xtr,
        "Xva_df": Xva,
        "ytr": ytr,
        "yva": yva,
        "n_tr": n_tr,
        "n_va": n_va,
        "prior": prior,
        "aux": aux,
        "floor_tr": _floor_flags(bundle, "train", n_tr),
        "floor_va": _floor_flags(bundle, "valid", n_va),
        "feature_groups": dict(getattr(bundle, "feature_groups", {}) or {}),
        "groups": np.asarray(getattr(bundle, "groups_train", np.arange(n_tr))),
        "si_scalers": dict(getattr(bundle, "si_scalers", {}) or {}),
    }


# ---------------------------------------------------------------------------
# CV helpers
# ---------------------------------------------------------------------------


def _inner_cv(y: np.ndarray, n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Small inner splitter confined to one outer training block."""
    y = np.asarray(y).astype(int).ravel()
    n = len(y)
    if n < 8:
        return [(np.arange(n), np.arange(n))]
    k = int(max(2, min(int(n_splits), max(2, n // 40))))
    counts = np.bincount(y, minlength=2) if n else np.array([0, 0])
    Xdummy = np.zeros((n, 1))
    if counts.min() >= k and n >= k * 8:
        splitter: Any = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    else:
        splitter = KFold(n_splits=k, shuffle=True, random_state=seed)
    try:
        return [(np.asarray(a), np.asarray(b)) for a, b in splitter.split(Xdummy, y)]
    except Exception:  # pragma: no cover - defensive
        return [(np.arange(n), np.arange(n))]


def _normalize_splits(splits: Any, y: np.ndarray, seed: int = _SEED) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Accept ``(train, valid)`` pairs, dicts or an sklearn splitter."""
    n = len(y)
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    if splits is not None:
        if hasattr(splits, "split") and not isinstance(splits, (list, tuple)):
            try:
                gen = splits.split(np.zeros((n, 1)), np.asarray(y))
            except TypeError:
                gen = splits.split(np.zeros((n, 1)), np.asarray(y), None)
            pairs = [(np.asarray(a), np.asarray(b)) for a, b in gen]
        else:
            for item in splits:
                if item is None:
                    continue
                if isinstance(item, dict):
                    a = item.get("train", item.get("tr", item.get("train_idx")))
                    b = item.get("valid", item.get("va", item.get("valid_idx")))
                else:
                    try:
                        a, b = item[0], item[1]
                    except Exception:
                        continue
                if a is None or b is None:
                    continue
                pairs.append((np.asarray(a), np.asarray(b)))

    clean: List[Tuple[np.ndarray, np.ndarray]] = []
    for a, b in pairs:
        a = np.asarray(a, dtype=int).ravel()
        b = np.asarray(b, dtype=int).ravel()
        a = a[(a >= 0) & (a < n)]
        b = b[(b >= 0) & (b < n)]
        if a.size == 0 or b.size == 0:
            continue
        clean.append((np.unique(a), np.unique(b)))
    if clean:
        return clean

    # Fall back to the v2 bundle's own grouped splitter.
    try:
        from .features_v2 import make_cv_splits  # local import: optional sibling

        groups = np.arange(n)
        gen = make_cv_splits(np.asarray(y), groups, n_splits=5, seed=seed)
        return [(np.asarray(a), np.asarray(b)) for a, b in gen]
    except Exception:  # pragma: no cover - fallback path
        return _inner_cv(y, 5, seed)


# ---------------------------------------------------------------------------
# Fold-local consensus feature ranking
# ---------------------------------------------------------------------------


def _consensus_ranking(X_df: pd.DataFrame, y: np.ndarray, seed: int = _SEED) -> pd.DataFrame:
    """Univariate AUC + Spearman + L1 consensus ranking on training rows only."""
    cols = [str(c) for c in X_df.columns]
    X = np.asarray(X_df.to_numpy(dtype=float, copy=False), dtype=float)
    y = np.asarray(y).astype(int).ravel()
    n, p = X.shape
    if p == 0 or n == 0:
        return pd.DataFrame(columns=["feature", "auc", "auc_strength", "spearman", "l1", "score"])

    finite = np.isfinite(X)
    counts = finite.sum(axis=0)
    med = _median_stats(X)
    Xf = _impute(X, med)

    auc = np.full(p, 0.5, dtype=float)
    spear = np.zeros(p, dtype=float)
    l1 = np.zeros(p, dtype=float)

    if len(np.unique(y)) > 1:
        R = stats.rankdata(Xf, axis=0)
        n1 = int(y.sum())
        n0 = int(n - n1)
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
        except Exception:  # pragma: no cover - defensive
            l1 = np.zeros(p)

    strength = np.abs(np.nan_to_num(auc, nan=0.5) - 0.5)
    var = np.nan_to_num(Xf.var(axis=0), nan=0.0)
    score = (
        0.45 * _rank_pct(strength)
        + 0.20 * _rank_pct(np.abs(spear))
        + 0.30 * _rank_pct(l1)
        + 0.05 * _rank_pct(var)
    )

    frame = pd.DataFrame(
        {
            "feature": cols,
            "auc": auc,
            "auc_strength": strength,
            "spearman": spear,
            "l1": l1,
            "score": score,
        }
    )
    return frame.sort_values(["score", "auc_strength"], ascending=False).reset_index(drop=True)


def _select_features(
    X_df: pd.DataFrame,
    y: np.ndarray,
    K: int,
    seed: int = _SEED,
    ranking: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Top-K fold-local selection that always keeps glucose / syndrome features."""
    rank = ranking if ranking is not None else _consensus_ranking(X_df, y, seed)
    ranked = [str(c) for c in rank["feature"].tolist()]
    if not ranked:
        return {"features": [], "ranked": [], "ranking": rank, "K": 0, "core_forced": []}

    k_eff = int(min(max(4, int(K)), len(ranked)))
    core = [c for c in ranked if _CORE_RE.search(c)]
    n_core = min(len(core), max(4, k_eff // 3))
    core_pick = core[:n_core]
    core_set = set(core_pick)
    rest = [c for c in ranked if c not in core_set]
    final = core_pick + rest[: max(0, k_eff - len(core_pick))]
    if not final:
        final = ranked[:k_eff]
    return {
        "features": final,
        "ranked": ranked,
        "ranking": rank,
        "K": len(final),
        "core_forced": core_pick,
    }


def _top_raw_meta(cols: Sequence[str], ranked: Sequence[str], k: int) -> List[str]:
    """Highest-ranked glucose / renal / syndrome columns among the selection."""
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
# Model wrappers
# ---------------------------------------------------------------------------


class _Model:
    """Uniform probability / logit interface around heterogeneous estimators."""

    __slots__ = ("name", "kind", "_fn", "info")

    def __init__(self, name: str, kind: str, fn: Callable[[np.ndarray], np.ndarray], info: Optional[Dict[str, Any]] = None):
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
    """Uniform regression interface."""

    __slots__ = ("name", "_fn", "info")

    def __init__(self, name: str, fn: Callable[[np.ndarray], np.ndarray], info: Optional[Dict[str, Any]] = None):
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


# ---------------------------------------------------------------------------
# Base learners (all winsorisation / imputation / scaling fit on the given rows)
# ---------------------------------------------------------------------------


def _fit_logreg(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    C: float,
    seed: int,
    name: str,
) -> _Model:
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

    info = {
        "C": float(C),
        "impute_medians": [float(v) for v in med],
        "scaler_center": [float(v) for v in sc.center_],
        "scaler_scale": [float(v) if np.isfinite(v) and v != 0 else 1.0 for v in sc.scale_],
        "coefficients": [float(v) for v in np.asarray(clf.coef_, dtype=float).ravel()],
        "intercept": float(np.asarray(clf.intercept_).ravel()[0]),
        "winsor_lo": [float(v) for v in lo],
        "winsor_hi": [float(v) for v in hi],
    }
    return _Model(name, "logreg", _fn, info)


def _fit_hgb_clf(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
    max_depth: int = 2,
    min_samples_leaf: int = 25,
    l2: float = 8.0,
    lr: float = 0.05,
    max_iter: int = 180,
) -> Optional[_Model]:
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None
    X = np.asarray(Xtr, dtype=float)
    med = _median_stats(X)
    Xf = _impute(X, med)
    est = HistGradientBoostingClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2,
        learning_rate=lr,
        max_iter=max_iter,
        early_stopping=False,
        random_state=seed,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, y)
    except Exception:  # pragma: no cover - defensive
        return None

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return est.predict_proba(_impute(np.asarray(Xn, dtype=float), med))[:, 1]

    return _Model(
        name,
        "hgb",
        _fn,
        {
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "l2_regularization": l2,
            "learning_rate": lr,
            "max_iter": max_iter,
        },
    )


def _fit_xgb_clf(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
    **overrides: Any,
) -> Optional[_Model]:
    if not _HAS_XGB:
        return None
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None
    med = _median_stats(Xtr)
    Xf = _impute(np.asarray(Xtr, dtype=float), med)
    params: Dict[str, Any] = dict(
        max_depth=2,
        min_child_weight=15,
        reg_lambda=12.0,
        reg_alpha=1.0,
        subsample=0.75,
        colsample_bytree=0.6,
        learning_rate=0.03,
        n_estimators=250,
        eval_metric="logloss",
        random_state=seed,
        n_jobs=2,
        tree_method="hist",
        verbosity=0,
    )
    params.update(overrides)
    try:
        est = _xgb.XGBClassifier(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, y)
    except Exception:  # pragma: no cover - optional dependency
        return None

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return est.predict_proba(_impute(np.asarray(Xn, dtype=float), med))[:, 1]

    return _Model(name, "xgboost", _fn, {"params": {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool))}})


def _fit_lgbm_clf(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
    **overrides: Any,
) -> Optional[_Model]:
    if not _HAS_LGBM:
        return None
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None
    med = _median_stats(Xtr)
    Xf = _impute(np.asarray(Xtr, dtype=float), med)
    params: Dict[str, Any] = dict(
        max_depth=3,
        num_leaves=7,
        min_child_samples=35,
        reg_lambda=10.0,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.6,
        learning_rate=0.03,
        n_estimators=250,
        verbose=-1,
        random_state=seed,
        n_jobs=2,
    )
    params.update(overrides)
    try:
        est = _lgb.LGBMClassifier(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, y)
    except Exception:  # pragma: no cover - optional dependency
        return None

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return est.predict_proba(_impute(np.asarray(Xn, dtype=float), med))[:, 1]

    return _Model(name, "lightgbm", _fn, {"params": {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool))}})


def _fit_cat_clf(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
    **overrides: Any,
) -> Optional[_Model]:
    if not _HAS_CAT:
        return None
    y = np.asarray(ytr).astype(int).ravel()
    if len(y) < 40 or len(np.unique(y)) < 2:
        return None
    med = _median_stats(Xtr)
    Xf = _impute(np.asarray(Xtr, dtype=float), med)
    params: Dict[str, Any] = dict(
        depth=4,
        l2_leaf_reg=12.0,
        learning_rate=0.03,
        iterations=300,
        verbose=0,
        random_seed=seed,
        allow_writing_files=False,
        thread_count=2,
    )
    params.update(overrides)
    try:
        est = _cat.CatBoostClassifier(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, y)
    except Exception:  # pragma: no cover - optional dependency
        return None

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return est.predict_proba(_impute(np.asarray(Xn, dtype=float), med))[:, 1]

    return _Model(name, "catboost", _fn, {"params": {k: v for k, v in params.items() if isinstance(v, (int, float, str, bool))}})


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

    return _Reg(name, _fn, {"alpha": float(alpha), "clip_lo": c_lo, "clip_hi": c_hi})


def _fit_hgb_reg(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
    max_depth: int = 2,
    min_samples_leaf: int = 25,
    l2: float = 8.0,
    lr: float = 0.05,
    max_iter: int = 180,
) -> _Reg:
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
        loss="squared_error",
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2,
        learning_rate=lr,
        max_iter=max_iter,
        early_stopping=False,
        random_state=seed,
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, yy)
    except Exception:  # pragma: no cover - defensive
        c = float(np.nanmedian(yy))
        return _Reg(name, lambda X, _c=c: np.full(X.shape[0], _c), {"constant": c})
    span = float(np.nanmax(yy) - np.nanmin(yy)) if len(yy) else 1.0
    margin = max(0.1, 0.25 * span)
    c_lo, c_hi = float(np.nanmin(yy) - margin), float(np.nanmax(yy) + margin)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return np.clip(est.predict(_impute(np.asarray(Xn, dtype=float), med)), c_lo, c_hi)

    return _Reg(
        name,
        _fn,
        {
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "l2_regularization": l2,
            "learning_rate": lr,
            "max_iter": max_iter,
            "clip_lo": c_lo,
            "clip_hi": c_hi,
        },
    )


def _fit_xgb_reg(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str, **overrides: Any) -> Optional[_Reg]:
    if not _HAS_XGB:
        return None
    y = np.asarray(ytr, dtype=float).ravel()
    m = np.isfinite(y)
    if m.sum() < 30:
        return None
    med = _median_stats(np.asarray(Xtr, dtype=float))
    Xf = _impute(np.asarray(Xtr, dtype=float)[m], med)
    yy = y[m]
    params: Dict[str, Any] = dict(
        max_depth=2,
        min_child_weight=15,
        reg_lambda=12.0,
        reg_alpha=1.0,
        subsample=0.75,
        colsample_bytree=0.6,
        learning_rate=0.03,
        n_estimators=250,
        random_state=seed,
        n_jobs=2,
        tree_method="hist",
        verbosity=0,
    )
    params.update(overrides)
    try:
        est = _xgb.XGBRegressor(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, yy)
    except Exception:  # pragma: no cover - optional dependency
        return None
    span = float(np.nanmax(yy) - np.nanmin(yy)) if len(yy) else 1.0
    margin = max(0.1, 0.25 * span)
    c_lo, c_hi = float(np.nanmin(yy) - margin), float(np.nanmax(yy) + margin)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return np.clip(est.predict(_impute(np.asarray(Xn, dtype=float), med)), c_lo, c_hi)

    return _Reg(name, _fn, {"clip_lo": c_lo, "clip_hi": c_hi})


def _fit_lgbm_reg(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str, **overrides: Any) -> Optional[_Reg]:
    if not _HAS_LGBM:
        return None
    y = np.asarray(ytr, dtype=float).ravel()
    m = np.isfinite(y)
    if m.sum() < 30:
        return None
    med = _median_stats(np.asarray(Xtr, dtype=float))
    Xf = _impute(np.asarray(Xtr, dtype=float)[m], med)
    yy = y[m]
    params: Dict[str, Any] = dict(
        max_depth=3,
        num_leaves=7,
        min_child_samples=35,
        reg_lambda=10.0,
        subsample=0.75,
        subsample_freq=1,
        colsample_bytree=0.6,
        learning_rate=0.03,
        n_estimators=250,
        verbose=-1,
        random_state=seed,
        n_jobs=2,
    )
    params.update(overrides)
    try:
        est = _lgb.LGBMRegressor(**params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(Xf, yy)
    except Exception:  # pragma: no cover - optional dependency
        return None
    span = float(np.nanmax(yy) - np.nanmin(yy)) if len(yy) else 1.0
    margin = max(0.1, 0.25 * span)
    c_lo, c_hi = float(np.nanmin(yy) - margin), float(np.nanmax(yy) + margin)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return np.clip(est.predict(_impute(np.asarray(Xn, dtype=float), med)), c_lo, c_hi)

    return _Reg(name, _fn, {"clip_lo": c_lo, "clip_hi": c_hi})


def _fit_classifier_blend(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str) -> _Model:
    """LogReg + shallow HGB (+ optional XGB/LGBM/Cat) equal-logit blend."""
    y = np.asarray(ytr).astype(int).ravel()
    if len(np.unique(y)) < 2 or len(y) < 25:
        return _Constant(name, float(np.clip(y.mean() if len(y) else 0.05, 0.01, 0.99)))
    members: List[_Model] = [_fit_logreg(Xtr, y, 0.08, seed, f"{name}_lr")]
    hgb = _fit_hgb_clf(Xtr, y, seed, f"{name}_hgb")
    if hgb is not None:
        members.append(hgb)
    for fitter, tag in (
        (_fit_xgb_clf, "xgb"),
        (_fit_lgbm_clf, "lgbm"),
        (_fit_cat_clf, "cat"),
    ):
        m = fitter(Xtr, y, seed, f"{name}_{tag}")  # type: ignore[operator]
        if m is not None:
            members.append(m)
    if len(members) == 1:
        return members[0]

    def _fn(X: np.ndarray) -> np.ndarray:
        zs = [_logit(m.predict(X)) for m in members]
        return _sigmoid(np.mean(np.vstack(zs), axis=0))

    return _Model(name, "blend", _fn, {"members": [m.name for m in members]})


def _fit_regressor_blend(Xtr: np.ndarray, ytr: np.ndarray, seed: int, name: str) -> _Reg:
    """Ridge + shallow HGB regressor (+ optional XGB/LGBM) equal average."""
    y = np.asarray(ytr, dtype=float).ravel()
    m = np.isfinite(y)
    if m.sum() < 20:
        c = float(np.nanmedian(y)) if m.any() else 0.0
        return _Reg(name, lambda X, _c=c: np.full(X.shape[0], _c), {"constant": c})
    X = np.asarray(Xtr, dtype=float)[m]
    yy = y[m]
    members: List[_Reg] = [_fit_ridge(X, yy, seed, f"{name}_ridge")]
    members.append(_fit_hgb_reg(X, yy, seed, f"{name}_hgb"))
    for fitter, tag in ((_fit_xgb_reg, "xgb"), (_fit_lgbm_reg, "lgbm")):
        r = fitter(X, yy, seed, f"{name}_{tag}")  # type: ignore[operator]
        if r is not None:
            members.append(r)

    def _fn(Xn: np.ndarray) -> np.ndarray:
        return np.mean(np.vstack([r.predict(Xn) for r in members]), axis=0)

    return _Reg(name, _fn, {"members": [r.name for r in members]})


# ---------------------------------------------------------------------------
# Auxiliary multi-task heads (A-G)
# ---------------------------------------------------------------------------


def _binary_fill(arr: np.ndarray, default: float = 0.0) -> np.ndarray:
    a = np.asarray(arr, dtype=float).ravel()
    fill = float(np.nanmean(a)) if np.isfinite(a).any() else default
    fill = float(np.clip(fill, 0.0, 1.0))
    return np.where(np.isfinite(a), (a >= 0.5).astype(float), fill)


def _fit_aux_models(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    aux: Dict[str, np.ndarray],
    seed: int,
) -> Dict[str, Any]:
    """Fit A-G on one training block; no validation rows are ever touched."""
    Xtr = np.asarray(Xtr, dtype=float)
    ytr = np.asarray(ytr).astype(int).ravel()
    n = len(ytr)

    has = np.asarray(aux.get("has_glur_72h", np.full(n, np.nan)), dtype=float)
    has_bin = _binary_fill(has, default=1.0)
    a_model = _fit_classifier_blend(Xtr, has_bin, seed, "aux_A_has_glur")

    def _reg_head(key: str, name: str) -> Tuple[_Reg, bool]:
        tgt = np.asarray(aux.get(key, np.full(n, np.nan)), dtype=float)
        m = np.isfinite(tgt)
        if m.sum() >= 40:
            return _fit_regressor_blend(Xtr[m], tgt[m], seed, name), True
        c = float(np.nanmedian(tgt)) if m.any() else 0.0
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
        tgt = np.asarray(aux.get(key, np.full(n, np.nan)), dtype=float)
        if np.isfinite(tgt).sum() >= 20 and len(np.unique(tgt[np.isfinite(tgt)])) > 1:
            return _fit_classifier_blend(Xtr, _binary_fill(tgt), seed, name), True
        return _fit_classifier_blend(Xtr, ytr, seed, name), False

    e_model, e_trained = _bin_head("aux_any_hypo_72h", "aux_E_any_hypo")
    f_model, f_trained = _bin_head("aux_soft_glur_lt5_72h", "aux_F_soft_glur_lt5")
    g_model, g_trained = _bin_head("aux_soft_any_lt45_72h", "aux_G_soft_any_lt45")

    return {
        "A": a_model,
        "B": b_model,
        "C": c_model,
        "D": d_model,
        "E": e_model,
        "F": f_model,
        "G": g_model,
        "flags": {
            "draw_subset": bool(d_subset),
            "reg_glur_trained": bool(b_trained),
            "reg_glpoc_trained": bool(c_trained),
            "any_hypo_trained": bool(e_trained),
            "soft_glur_trained": bool(f_trained),
            "soft_any_trained": bool(g_trained),
        },
    }


def _meta_from_aux(models: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Nine stacked meta columns ``[logit(A), B, C, logit(D), ...]``."""
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        return np.zeros((0, len(_META_NAMES)))
    p_a = models["A"].predict(X)
    b = models["B"].predict(X)
    c = models["C"].predict(X)
    p_d = models["D"].predict(X)
    p_e = models["E"].predict(X)
    p_f = models["F"].predict(X)
    p_g = models["G"].predict(X)
    p_ad = np.clip(p_a * p_d, _P_MIN, 1.0 - _P_MIN)
    p_af = np.clip(p_a * p_f, _P_MIN, 1.0 - _P_MIN)
    return np.column_stack(
        [
            _logit(p_a),
            b,
            c,
            _logit(p_d),
            _logit(p_e),
            _logit(p_f),
            _logit(p_g),
            _logit(p_ad),
            _logit(p_af),
        ]
    )


def _hurdle_inner_oof(
    X: np.ndarray,
    y: np.ndarray,
    aux: Dict[str, np.ndarray],
    seed: int,
    n_inner: int,
) -> np.ndarray:
    """Strictly inner-OOF A-G meta rows for the outer training block."""
    n = len(y)
    meta = np.full((n, len(_META_NAMES)), np.nan, dtype=float)
    for tr, va in _inner_cv(y, n_inner, seed):
        if len(tr) < 30:
            continue
        sub_aux = {k: np.asarray(v)[tr] for k, v in aux.items()}
        models = _fit_aux_models(X[tr], y[tr], sub_aux, seed)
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
    """L2-regularised logistic meta-learner (``C=0.2``) with internal scaling."""
    return _fit_logreg(M, y, 0.2, seed, "hurdle_meta")


def _nested_meta_logits(
    M: np.ndarray, y: np.ndarray, seed: int, n_inner: int
) -> np.ndarray:
    """Meta logits from a nested inner CV (honest Platt inputs)."""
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


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def _fit_platt(z: np.ndarray, y: np.ndarray, seed: int = _SEED) -> Tuple[float, float]:
    """Smooth 1-D Platt scaling ``P = sigmoid(a * z + b)``."""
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
    except Exception:  # pragma: no cover - defensive
        return 1.0, 0.0
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0.02:
        return 1.0, 0.0
    return a, b


def _apply_platt(z: np.ndarray, a: float, b: float) -> np.ndarray:
    return _sigmoid(float(a) * np.asarray(z, dtype=float) + float(b))


def _inverse_logloss_weights(
    logits: Dict[str, np.ndarray],
    y: np.ndarray,
    shrink: float = 0.5,
    temperature: float = 0.05,
) -> Dict[str, float]:
    """Inverse-logloss weights, shrunk toward uniform to fight tiny-positive overfit."""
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
    m_count = max(len(names), 1)
    uniform = 1.0 / m_count
    if not lls:
        return {n: uniform for n in names}
    best = min(lls.values())
    raw = {n: math.exp(-(lls[n] - best) / temperature) if n in lls else 0.0 for n in names}
    total = sum(raw.values())
    if total <= 0:
        return {n: uniform for n in names}
    w = {n: raw[n] / total for n in names}
    return {n: (1.0 - shrink) * w[n] + shrink * uniform for n in names}


def _blend_weighted(
    logits: Dict[str, np.ndarray], weights: Dict[str, float], n: int
) -> np.ndarray:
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


# ---------------------------------------------------------------------------
# V1 — upgraded super hurdle multi-task
# ---------------------------------------------------------------------------


def run_v1_super_hurdle_multitask(
    bundle: Any, splits: Any, seed: int = _SEED
) -> Dict[str, Any]:
    """V1: Top-45 + 7 auxiliary heads + inner-OOF meta-stack + Platt + floor.

    The v1 winner (0.716 VAL AUROC) upgraded with POCT nadir regression,
    soft-threshold (``<5.0`` / ``<4.5``) auxiliary heads, draw x conditional
    interactions and strict inner-OOF stacking.
    """
    data = _prepare_data(bundle)
    Xtr_df, Xva_df = data["Xtr_df"], data["Xva_df"]
    ytr, yva = data["ytr"], data["yva"]
    n_tr, n_va = data["n_tr"], data["n_va"]
    aux = data["aux"]
    prior = data["prior"]
    floor_tr, floor_va = data["floor_tr"], data["floor_va"]

    folds = _normalize_splits(splits, ytr, seed)
    oof = np.full(n_tr, np.nan, dtype=float)
    valid_parts: List[np.ndarray] = []
    fold_info: List[Dict[str, Any]] = []
    meta_weights: List[np.ndarray] = []
    calib: List[Tuple[float, float]] = []
    meta_names: List[str] = []

    for tr_idx, va_idx in folds:
        y_fold = ytr[tr_idx]
        if len(tr_idx) < 30 or len(np.unique(y_fold)) < 2:
            continue
        rank = _consensus_ranking(Xtr_df.iloc[tr_idx], y_fold, seed)
        sel = _select_features(Xtr_df.iloc[tr_idx], y_fold, _V1_K, seed, ranking=rank)
        cols = sel["features"]
        if len(cols) < 3:
            continue
        Xall = Xtr_df[cols].to_numpy(dtype=float)
        Xf_tr, Xf_va = Xall[tr_idx], Xall[va_idx]

        aux_fold = {k: np.asarray(v)[tr_idx] for k, v in aux.items()}
        raw_cols = _top_raw_meta(cols, sel["ranked"], _V1_RAW_META)
        ridx = [cols.index(c) for c in raw_cols]
        if ridx:
            lo, hi = _winsor_bounds(Xf_tr[:, ridx])
        else:  # pragma: no cover - always non-empty in practice
            lo, hi = np.array([]), np.array([])

        n_inner = 4 if len(tr_idx) >= 1200 else 3
        meta_inner = _hurdle_inner_oof(Xf_tr, y_fold, aux_fold, seed, n_inner)
        M_inner = (
            np.hstack([meta_inner, _clip_cols(Xf_tr[:, ridx], lo, hi)])
            if ridx
            else meta_inner
        )
        meta_model = _fit_meta_model(M_inner, y_fold, seed)
        z_nested = _nested_meta_logits(M_inner, y_fold, seed, n_inner)
        a, b = _fit_platt(z_nested, y_fold, seed)

        models = _fit_aux_models(Xf_tr, y_fold, aux_fold, seed)
        M_va = (
            np.hstack([_meta_from_aux(models, Xf_va), _clip_cols(Xf_va[:, ridx], lo, hi)])
            if ridx
            else _meta_from_aux(models, Xf_va)
        )
        z_va = meta_model.predict_logit(M_va)
        oof[va_idx] = _apply_platt(z_va, a, b)

        if n_va > 0:
            Xfull = Xva_df[cols].to_numpy(dtype=float)
            M_full = (
                np.hstack([_meta_from_aux(models, Xfull), _clip_cols(Xfull[:, ridx], lo, hi)])
                if ridx
                else _meta_from_aux(models, Xfull)
            )
            valid_parts.append(_apply_platt(meta_model.predict_logit(M_full), a, b))

        w = meta_model.info.get("coefficients")
        if w is not None:
            meta_weights.append(np.asarray(w, dtype=float))
        calib.append((a, b))
        meta_names = list(_META_NAMES) + list(raw_cols)
        fold_info.append(
            {
                "K": int(sel["K"]),
                "core_forced": len(sel["core_forced"]),
                "raw_meta": list(raw_cols),
                **models["flags"],
            }
        )

    oof_raw = _finalize_prob(oof, n_tr, prior)
    valid_raw = _finalize_prob(
        np.mean(np.vstack(valid_parts), axis=0) if valid_parts else np.array([]),
        n_va,
        prior,
    )
    oof_prob = np.where(floor_tr, np.maximum(oof_raw, _FLOOR_P), oof_raw)
    valid_prob = np.where(floor_va, np.maximum(valid_raw, _FLOOR_P), valid_raw)
    oof_prob = np.clip(oof_prob, _P_MIN, 1.0 - _P_MIN)
    valid_prob = np.clip(valid_prob, _P_MIN, 1.0 - _P_MIN)

    mean_w = (
        np.mean(np.vstack(meta_weights), axis=0).tolist() if meta_weights else []
    )
    a_mean = float(np.mean([c[0] for c in calib])) if calib else 1.0
    b_mean = float(np.mean([c[1] for c in calib])) if calib else 0.0
    notes = (
        f"V1 super-hurdle: Top-{_V1_K} fold-local, 7 aux heads (draw / serum nadir / "
        f"POCT nadir / conditional / any-hypo / soft<5.0 / soft<4.5), inner-OOF "
        f"meta-stack + Platt (a={a_mean:.2f}); floor glur<4 in 8h -> {_FLOOR_P}"
    )
    return {
        "name": "V1_super_hurdle_multitask",
        "oof_prob": oof_prob,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": {
            "K": _V1_K,
            "n_folds": len(fold_info),
            "meta_features": meta_names,
            "meta_weights_mean": [float(v) for v in mean_w],
            "calibration": {"method": "platt", "a": a_mean, "b": b_mean},
            "floor_rate_train": float(np.mean(floor_tr)) if n_tr else 0.0,
            "floor_rate_valid": float(np.mean(floor_va)) if n_va else 0.0,
            "aux_flags": fold_info[-1] if fold_info else {},
            "fold_info": fold_info,
        },
    }


# ---------------------------------------------------------------------------
# V2 — boosted syndrome ensemble
# ---------------------------------------------------------------------------


def _fit_boosted_members(X: np.ndarray, y: np.ndarray, seed: int) -> Dict[str, _Model]:
    """Diverse low-variance boosted + linear members for one K."""
    members: Dict[str, _Model] = {
        "lr005": _fit_logreg(X, y, 0.05, seed, "v2_lr005"),
        "lr02": _fit_logreg(X, y, 0.2, seed, "v2_lr02"),
    }
    hgb = _fit_hgb_clf(
        X, y, seed, "v2_hgb", max_depth=2, min_samples_leaf=30, l2=8.0, lr=0.03, max_iter=200
    )
    if hgb is not None:
        members["hgb"] = hgb
    xgb = _fit_xgb_clf(X, y, seed, "v2_xgb")
    if xgb is not None:
        members["xgb"] = xgb
    lgbm = _fit_lgbm_clf(X, y, seed, "v2_lgbm")
    if lgbm is not None:
        members["lgbm"] = lgbm
    cat = _fit_cat_clf(X, y, seed, "v2_cat")
    if cat is not None:
        members["cat"] = cat
    return members


def run_v2_boosted_syndrome_ensemble(
    bundle: Any, splits: Any, seed: int = _SEED
) -> Dict[str, Any]:
    """V2: inside-fold ``K in (35, 60)`` + diverse boosted/linear logit blend."""
    data = _prepare_data(bundle)
    Xtr_df, Xva_df = data["Xtr_df"], data["Xva_df"]
    ytr, yva = data["ytr"], data["yva"]
    n_tr, n_va = data["n_tr"], data["n_va"]
    prior = data["prior"]
    floor_tr, floor_va = data["floor_tr"], data["floor_va"]

    folds = _normalize_splits(splits, ytr, seed)
    oof = np.full(n_tr, np.nan, dtype=float)
    valid_parts: List[np.ndarray] = []
    fold_info: List[Dict[str, Any]] = []
    calib: List[Tuple[float, float]] = []
    weight_log: Dict[str, float] = {}

    for tr_idx, va_idx in folds:
        y_fold = ytr[tr_idx]
        if len(tr_idx) < 30 or len(np.unique(y_fold)) < 2:
            continue
        rank = _consensus_ranking(Xtr_df.iloc[tr_idx], y_fold, seed)
        n_inner = 3 if len(tr_idx) < 1500 else 4
        inner_folds = _inner_cv(y_fold, n_inner, seed)

        z_inner_parts: List[np.ndarray] = []
        z_va_parts: List[np.ndarray] = []
        z_valid_parts: List[np.ndarray] = []
        fold_members: Dict[str, Any] = {}

        for K in _V2_KS:
            sel = _select_features(Xtr_df.iloc[tr_idx], y_fold, K, seed, ranking=rank)
            cols = sel["features"]
            if len(cols) < 3:
                continue
            Xall = Xtr_df[cols].to_numpy(dtype=float)
            Xk_tr, Xk_va = Xall[tr_idx], Xall[va_idx]
            Xk_valid = Xva_df[cols].to_numpy(dtype=float) if n_va else np.zeros((0, len(cols)))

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
            for nm, w in weights.items():
                weight_log[f"K{K}:{nm}"] = float(w)

            z_inner_parts.append(_blend_weighted(logits, weights, len(tr_idx)))
            z_va_parts.append(
                _blend_weighted({nm: _logit(m.predict(Xk_va)) for nm, m in mems.items()}, weights, len(va_idx))
            )
            if n_va:
                z_valid_parts.append(
                    _blend_weighted(
                        {nm: _logit(m.predict(Xk_valid)) for nm, m in mems.items()},
                        weights,
                        n_va,
                    )
                )
            fold_members[str(K)] = list(mems)

        if not z_va_parts:
            continue
        z_inner = np.mean(np.vstack(z_inner_parts), axis=0)
        z_va = np.mean(np.vstack(z_va_parts), axis=0)
        a, b = _fit_platt(z_inner, y_fold, seed)
        oof[va_idx] = _apply_platt(z_va, a, b)
        if n_va and z_valid_parts:
            z_valid = np.mean(np.vstack(z_valid_parts), axis=0)
            valid_parts.append(_apply_platt(z_valid, a, b))
        calib.append((a, b))
        fold_info.append({"members": fold_members, "K": list(_V2_KS)})

    oof_raw = _finalize_prob(oof, n_tr, prior)
    valid_raw = _finalize_prob(
        np.mean(np.vstack(valid_parts), axis=0) if valid_parts else np.array([]),
        n_va,
        prior,
    )
    oof_prob = np.clip(np.where(floor_tr, np.maximum(oof_raw, _FLOOR_P), oof_raw), _P_MIN, 1.0 - _P_MIN)
    valid_prob = np.clip(np.where(floor_va, np.maximum(valid_raw, _FLOOR_P), valid_raw), _P_MIN, 1.0 - _P_MIN)

    a_mean = float(np.mean([c[0] for c in calib])) if calib else 1.0
    b_mean = float(np.mean([c[1] for c in calib])) if calib else 0.0
    libs = [k for k, v in active_boosting_libraries().items() if v]
    notes = (
        f"V2 boosted syndrome ensemble: K in {_V2_KS}, members="
        f"{sorted({m for fi in fold_info for ms in fi['members'].values() for m in ms})}; "
        f"inner-CV inverse-logloss weights shrunk 50% to uniform; Platt (a={a_mean:.2f})"
    )
    return {
        "name": "V2_boosted_syndrome_ensemble",
        "oof_prob": oof_prob,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": {
            "K": list(_V2_KS),
            "boosting_libraries": libs,
            "weights": {k: float(v) for k, v in weight_log.items()},
            "calibration": {"method": "platt", "a": a_mean, "b": b_mean},
            "floor_rate_train": float(np.mean(floor_tr)) if n_tr else 0.0,
            "floor_rate_valid": float(np.mean(floor_va)) if n_va else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# V3 — soft-label distilled GBDT
# ---------------------------------------------------------------------------


def _soft_target(aux: Dict[str, np.ndarray], y: np.ndarray) -> np.ndarray:
    """Prefer the bundle's ``soft_target_72h``; else rebuild the 1.0/0.30/0.0 rule."""
    n = len(y)
    soft = np.asarray(aux.get("soft_target_72h", np.full(n, np.nan)), dtype=float)
    if np.isfinite(soft).sum() >= max(20, int(0.5 * n)):
        return np.clip(np.where(np.isfinite(soft), soft, 0.0), 0.0, 1.0)

    out = np.zeros(n, dtype=float)
    out[np.asarray(y).astype(int).ravel() == 1] = 1.0
    log_glur = np.asarray(aux.get("log_min_glur_72h", np.full(n, np.nan)), dtype=float)
    log_glpoc = np.asarray(aux.get("log_min_glpoc_72h", np.full(n, np.nan)), dtype=float)
    with np.errstate(invalid="ignore"):
        min_glur = np.exp(np.clip(log_glur, -5.0, 6.0))
        min_glpoc = np.exp(np.clip(log_glpoc, -5.0, 6.0))
    near = ((min_glur >= 4.0) & (min_glur < 4.8)) | (min_glpoc < 4.0)
    out[near & (out < 1.0)] = 0.30
    return out


def _fit_soft_regressors(X: np.ndarray, soft: np.ndarray, seed: int) -> Dict[str, _Reg]:
    members: Dict[str, _Reg] = {
        "hgb": _fit_hgb_reg(
            X, soft, seed, "v3_hgb", max_depth=2, min_samples_leaf=30, l2=8.0, lr=0.03, max_iter=200
        ),
        "ridge": _fit_ridge(X, soft, seed, "v3_ridge", alpha=10.0),
    }
    xgb = _fit_xgb_reg(X, soft, seed, "v3_xgb")
    if xgb is not None:
        members["xgb"] = xgb
    lgbm = _fit_lgbm_reg(X, soft, seed, "v3_lgbm")
    if lgbm is not None:
        members["lgbm"] = lgbm
    return members


def run_v3_soft_label_distilled_gbdt(
    bundle: Any, splits: Any, seed: int = _SEED
) -> Dict[str, Any]:
    """V3: soft-target GBDT distillation + Platt to the exact ``<4.0`` label."""
    data = _prepare_data(bundle)
    Xtr_df, Xva_df = data["Xtr_df"], data["Xva_df"]
    ytr, yva = data["ytr"], data["yva"]
    n_tr, n_va = data["n_tr"], data["n_va"]
    prior = data["prior"]
    floor_tr, floor_va = data["floor_tr"], data["floor_va"]
    soft_all = _soft_target(data["aux"], ytr)

    folds = _normalize_splits(splits, ytr, seed)
    oof = np.full(n_tr, np.nan, dtype=float)
    valid_parts: List[np.ndarray] = []
    calib: List[Tuple[float, float]] = []
    fold_info: List[Dict[str, Any]] = []

    for tr_idx, va_idx in folds:
        y_fold = ytr[tr_idx]
        if len(tr_idx) < 30 or len(np.unique(y_fold)) < 2:
            continue
        sel = _select_features(Xtr_df.iloc[tr_idx], y_fold, _V3_K, seed)
        cols = sel["features"]
        if len(cols) < 3:
            continue
        Xall = Xtr_df[cols].to_numpy(dtype=float)
        Xk_tr, Xk_va = Xall[tr_idx], Xall[va_idx]
        soft_tr = soft_all[tr_idx]
        n_inner = 3 if len(tr_idx) < 1500 else 4
        inner_folds = _inner_cv(y_fold, n_inner, seed)

        inner_scores: Dict[str, np.ndarray] = {}
        for itr, iva in inner_folds:
            if len(itr) < 30:
                continue
            mems = _fit_soft_regressors(Xk_tr[itr], soft_tr[itr], seed)
            for nm, m in mems.items():
                arr = inner_scores.setdefault(nm, np.full(len(tr_idx), np.nan))
                arr[iva] = m.predict(Xk_tr[iva])

        mems = _fit_soft_regressors(Xk_tr, soft_tr, seed)
        z_inner = np.zeros(len(tr_idx), dtype=float)
        z_va = np.zeros(len(va_idx), dtype=float)
        z_valid = np.zeros(n_va, dtype=float) if n_va else np.zeros(0)
        Xk_valid = Xva_df[cols].to_numpy(dtype=float) if n_va else np.zeros((0, len(cols)))
        used = 0
        for nm, m in mems.items():
            s = inner_scores.get(nm)
            if s is None or np.isfinite(s).sum() < 20:
                continue
            mu = float(np.nanmean(s))
            sd = float(np.nanstd(s)) or 1.0
            z_inner += (s - mu) / sd
            z_va += (m.predict(Xk_va) - mu) / sd
            if n_va:
                z_valid += (m.predict(Xk_valid) - mu) / sd
            used += 1
        if used == 0:
            continue
        z_inner /= used
        z_va /= used
        if n_va:
            z_valid /= used
        # Honest Platt: inner OOF raw scores are already nested inside the fold.
        a, b = _fit_platt(z_inner, y_fold, seed)
        oof[va_idx] = _apply_platt(z_va, a, b)
        if n_va:
            valid_parts.append(_apply_platt(z_valid, a, b))
        calib.append((a, b))
        fold_info.append(
            {
                "K": int(sel["K"]),
                "members": list(mems),
                "soft_positive_rate": float(np.mean(soft_tr > 0.5)),
                "soft_near_rate": float(np.mean((soft_tr > 0.05) & (soft_tr < 0.5))),
            }
        )

    oof_raw = _finalize_prob(oof, n_tr, prior)
    valid_raw = _finalize_prob(
        np.mean(np.vstack(valid_parts), axis=0) if valid_parts else np.array([]),
        n_va,
        prior,
    )
    oof_prob = np.clip(np.where(floor_tr, np.maximum(oof_raw, _FLOOR_P), oof_raw), _P_MIN, 1.0 - _P_MIN)
    valid_prob = np.clip(np.where(floor_va, np.maximum(valid_raw, _FLOOR_P), valid_raw), _P_MIN, 1.0 - _P_MIN)

    a_mean = float(np.mean([c[0] for c in calib])) if calib else 1.0
    b_mean = float(np.mean([c[1] for c in calib])) if calib else 0.0
    notes = (
        f"V3 soft-label distillation: continuous 1.0/0.30/0.0 target on Top-{_V3_K}, "
        f"Platt to exact binary <4.0 (a={a_mean:.2f}); anti-starvation for 2.5% imbalance"
    )
    return {
        "name": "V3_soft_label_distilled_gbdt",
        "oof_prob": oof_prob,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": {
            "K": _V3_K,
            "calibration": {"method": "platt_on_soft_score", "a": a_mean, "b": b_mean},
            "floor_rate_train": float(np.mean(floor_tr)) if n_tr else 0.0,
            "floor_rate_valid": float(np.mean(floor_va)) if n_va else 0.0,
            "fold_info": fold_info,
        },
    }


# ---------------------------------------------------------------------------
# V4 — discrete-time survival + PCA/spline syndrome
# ---------------------------------------------------------------------------


def _fit_hazard_models(
    X: np.ndarray,
    y: np.ndarray,
    event_time: np.ndarray,
    censor_time: np.ndarray,
    seed: int,
) -> List[_Model]:
    """One classifier per discrete-time bin, with exact at-risk sets."""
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
        models.append(
            _fit_classifier_blend(
                X[at_risk], y_bin[at_risk], seed, f"hazard_{int(lo)}_{int(hi)}"
            )
        )
    return models


def _cif_from_hazards(models: Sequence[_Model], X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    surv = np.ones(X.shape[0], dtype=float)
    for m in models:
        surv *= 1.0 - m.predict(X)
    return np.clip(1.0 - surv, _P_MIN, 1.0 - _P_MIN)


def _fit_pca_spline_model(
    Xtr: np.ndarray, ytr: np.ndarray, seed: int, spline_idx: Sequence[int]
) -> _Model:
    """Standardise -> PCA top signal PCs -> 4-knot splines -> logistic regression."""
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
        sp = SplineTransformer(
            n_knots=4, degree=3, include_bias=False, extrapolation="constant"
        )
        S = sp.fit_transform(Xw[:, idx])
    else:  # pragma: no cover - always non-empty in practice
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

    return _Model(
        "pca_spline",
        "pca_spline",
        _fn,
        {
            "n_components": int(n_comp),
            "pc_order": [int(j) for j in order],
            "spline_cols": idx,
            "n_spline_bases": int(S.shape[1]) if S.size else 0,
        },
    )


def run_v4_survival_and_syndrome_spline(
    bundle: Any, splits: Any, seed: int = _SEED
) -> Dict[str, Any]:
    """V4: 3-bin discrete-time hazard + PCA/4-knot spline, blended in logit space."""
    data = _prepare_data(bundle)
    Xtr_df, Xva_df = data["Xtr_df"], data["Xva_df"]
    ytr, yva = data["ytr"], data["yva"]
    n_tr, n_va = data["n_tr"], data["n_va"]
    prior = data["prior"]
    floor_tr, floor_va = data["floor_tr"], data["floor_va"]
    et_all = data["aux"]["event_time_hr"]
    ct_all = data["aux"]["censor_time_hr"]
    has_survival = bool(np.isfinite(et_all).sum() >= 0.5 * n_tr)

    folds = _normalize_splits(splits, ytr, seed)
    oof = np.full(n_tr, np.nan, dtype=float)
    valid_parts: List[np.ndarray] = []
    calib: List[Tuple[float, float]] = []
    peak_bins: List[int] = []
    weight_log: Dict[str, float] = {}

    for tr_idx, va_idx in folds:
        y_fold = ytr[tr_idx]
        if len(tr_idx) < 30 or len(np.unique(y_fold)) < 2:
            continue
        rank = _consensus_ranking(Xtr_df.iloc[tr_idx], y_fold, seed)
        sel = _select_features(Xtr_df.iloc[tr_idx], y_fold, _V4_K, seed, ranking=rank)
        cols = sel["features"]
        if len(cols) < 3:
            continue
        Xall = Xtr_df[cols].to_numpy(dtype=float)
        Xk_tr, Xk_va = Xall[tr_idx], Xall[va_idx]
        Xk_valid = Xva_df[cols].to_numpy(dtype=float) if n_va else np.zeros((0, len(cols)))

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
                    Xk_tr[itr],
                    y_fold[itr],
                    np.asarray(et_all)[tr_idx][itr],
                    np.asarray(ct_all)[tr_idx][itr],
                    seed,
                )
                z_haz_inner[iva] = _logit(_cif_from_hazards(hz, Xk_tr[iva]))
            sp = _fit_pca_spline_model(Xk_tr[itr], y_fold[itr], seed, spline_idx)
            z_spl_inner[iva] = sp.predict_logit(Xk_tr[iva])

        # full-fold components
        z_haz_va = np.full(len(va_idx), np.nan)
        z_haz_valid = np.full(n_va, np.nan)
        hazard_models: List[_Model] = []
        if has_survival:
            hazard_models = _fit_hazard_models(
                Xk_tr,
                y_fold,
                np.asarray(et_all)[tr_idx],
                np.asarray(ct_all)[tr_idx],
                seed,
            )
            z_haz_va = _logit(_cif_from_hazards(hazard_models, Xk_va))
            if n_va:
                z_haz_valid = _logit(_cif_from_hazards(hazard_models, Xk_valid))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                peak = int(np.nanargmax([float(np.mean(m.predict(Xk_tr))) for m in hazard_models]))
            peak_bins.append(peak)

        spline_model = _fit_pca_spline_model(Xk_tr, y_fold, seed, spline_idx)
        z_spl_va = spline_model.predict_logit(Xk_va)
        z_spl_valid = spline_model.predict_logit(Xk_valid) if n_va else np.array([])

        # inner-CV inverse-logloss weights over the two components
        comp_logits: Dict[str, np.ndarray] = {"spline": z_spl_inner}
        if has_survival:
            comp_logits["hazard"] = z_haz_inner
        weights = _inverse_logloss_weights(comp_logits, y_fold, shrink=0.5)
        for nm, w in weights.items():
            weight_log[nm] = float(w)

        z_inner = _blend_weighted(comp_logits, weights, len(tr_idx))
        z_va_logits = {"spline": z_spl_va}
        if has_survival:
            z_va_logits["hazard"] = z_haz_va
        z_va = _blend_weighted(z_va_logits, weights, len(va_idx))

        a, b = _fit_platt(z_inner, y_fold, seed)
        oof[va_idx] = _apply_platt(z_va, a, b)
        if n_va:
            z_valid_logits = {"spline": z_spl_valid}
            if has_survival:
                z_valid_logits["hazard"] = z_haz_valid
            z_valid = _blend_weighted(z_valid_logits, weights, n_va)
            valid_parts.append(_apply_platt(z_valid, a, b))
        calib.append((a, b))

    oof_raw = _finalize_prob(oof, n_tr, prior)
    valid_raw = _finalize_prob(
        np.mean(np.vstack(valid_parts), axis=0) if valid_parts else np.array([]),
        n_va,
        prior,
    )
    oof_prob = np.clip(np.where(floor_tr, np.maximum(oof_raw, _FLOOR_P), oof_raw), _P_MIN, 1.0 - _P_MIN)
    valid_prob = np.clip(np.where(floor_va, np.maximum(valid_raw, _FLOOR_P), valid_raw), _P_MIN, 1.0 - _P_MIN)

    a_mean = float(np.mean([c[0] for c in calib])) if calib else 1.0
    b_mean = float(np.mean([c[1] for c in calib])) if calib else 0.0
    peak_label = (
        f"[{int(_SURVIVAL_BINS[peak_bins[-1]][0])},{int(_SURVIVAL_BINS[peak_bins[-1]][1])})h"
        if peak_bins
        else "n/a"
    )
    notes = (
        f"V4 survival+syndrome: 3-bin discrete hazard (peak {peak_label}) + PCA/"
        f"4-knot spline, inner-CV weights {({k: round(v, 2) for k, v in weight_log.items()})}, "
        f"Platt (a={a_mean:.2f})"
    )
    return {
        "name": "V4_survival_and_syndrome_spline",
        "oof_prob": oof_prob,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": {
            "survival_available": has_survival,
            "bins_hr": [list(b) for b in _SURVIVAL_BINS],
            "peak_bin_hr": list(_SURVIVAL_BINS[peak_bins[-1]]) if peak_bins else None,
            "component_weights": {k: float(v) for k, v in weight_log.items()},
            "calibration": {"method": "platt", "a": a_mean, "b": b_mean},
            "floor_rate_train": float(np.mean(floor_tr)) if n_tr else 0.0,
            "floor_rate_valid": float(np.mean(floor_va)) if n_va else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# V5 — fixed Platt super-ensemble (no isotonic, shrunk nested weights)
# ---------------------------------------------------------------------------


def _optimize_weights(L: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Non-negative simplex weights minimising logloss (+ small L2 to uniform)."""
    m = int(L.shape[0])
    u = np.full(m, 1.0 / max(m, 1))

    def _obj(w: np.ndarray) -> float:
        p = _sigmoid(L.T @ w)
        return _logloss(y, p) + 0.5 * float(np.sum((w - u) ** 2))

    try:
        from scipy.optimize import minimize

        res = minimize(
            _obj,
            u.copy(),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
            options={"maxiter": 250, "ftol": 1e-10},
        )
        w = np.asarray(res.x, dtype=float)
        if np.isfinite(w).all() and w.sum() > 0:
            w = np.clip(w, 0.0, None)
            return w / w.sum()
    except Exception:  # pragma: no cover - scipy always present in practice
        pass

    # Deterministic fallback: uniform + single-model + random Dirichlet search.
    rng = np.random.default_rng(seed)
    cands = [u] + [np.eye(m)[j] for j in range(m)]
    cands += [rng.dirichlet(np.ones(m)) for _ in range(200)]
    best_w, best_s = u, np.inf
    for w in cands:
        s = _obj(np.asarray(w, dtype=float))
        if np.isfinite(s) and s < best_s:
            best_s, best_w = s, np.asarray(w, dtype=float)
    return best_w


def _rank_average(probs: Sequence[np.ndarray], n: int) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=float)
    ranks = []
    for p in probs:
        arr = _finalize_prob(p, n, 0.05)
        ranks.append(stats.rankdata(arr) / float(n))
    return np.mean(np.vstack(ranks), axis=0)


def run_v5_fixed_platt_super_ensemble(
    bundle: Any,
    splits: Any,
    base_results: Sequence[Dict[str, Any]],
    seed: int = _SEED,
) -> Dict[str, Any]:
    """V5: shrunk nested-CV weights + Platt-only calibration + conformal band.

    Fixes the two v1 S5 bugs: (a) **never** isotonic — only smooth Platt
    scaling, so ranking continuity survives; (b) blend weights are shrunk
    ``w = 0.5 * w_opt + 0.5 * w_uniform`` to avoid overfitting 112 positives.
    """
    if not base_results:
        raise ValueError("V5 needs at least one base model result")

    data = _prepare_data(bundle)
    y, yv = data["ytr"], data["yva"]
    n_tr, n_va = data["n_tr"], data["n_va"]
    prior, prior_v = data["prior"], float(np.clip(yv.mean(), 0.01, 0.5)) if n_va else 0.05
    floor_tr, floor_va = data["floor_tr"], data["floor_va"]

    strong = [
        r
        for r in base_results
        if str(r.get("name", "")).startswith(("V1", "V2", "V3", "V4"))
    ]
    if len(strong) < 2:
        strong = list(base_results)
    names = [str(r.get("name", f"model{i}")) for i, r in enumerate(strong)]

    L_oof = np.vstack(
        [_logit(_finalize_prob(r["oof_prob"], n_tr, prior)) for r in strong]
    )
    L_val = np.vstack(
        [_logit(_finalize_prob(r["valid_prob"], n_va, prior_v)) for r in strong]
    )
    m = L_oof.shape[0]
    uniform = np.full(m, 1.0 / m)
    folds = _normalize_splits(splits, y, seed)

    # --- honest OOF: weights + Platt fit outside each held-out fold ---------
    oof_logits = np.full(n_tr, np.nan, dtype=float)
    for tr_idx, va_idx in folds:
        if len(tr_idx) < 30 or len(np.unique(y[tr_idx])) < 2:
            continue
        w_opt = _optimize_weights(L_oof[:, tr_idx], y[tr_idx], seed)
        w_fold = 0.5 * w_opt + 0.5 * uniform
        z_tr = L_oof[:, tr_idx].T @ w_fold
        a, b = _fit_platt(z_tr, y[tr_idx], seed)
        oof_logits[va_idx] = a * (L_oof[:, va_idx].T @ w_fold) + b

    # --- final weights on all OOF rows -------------------------------------
    w_opt = _optimize_weights(L_oof, y, seed)
    w_final = 0.5 * w_opt + 0.5 * uniform
    z_oof = L_oof.T @ w_final
    a_final, b_final = _fit_platt(z_oof, y, seed)

    if not np.isfinite(oof_logits).all():
        fallback = a_final * z_oof + b_final
        oof_logits = np.where(np.isfinite(oof_logits), oof_logits, fallback)

    z_val = L_val.T @ w_final
    oof_prob = np.clip(_sigmoid(oof_logits), _P_MIN, 1.0 - _P_MIN)
    valid_prob = np.clip(_sigmoid(a_final * z_val + b_final), _P_MIN, 1.0 - _P_MIN)
    oof_prob = np.clip(np.where(floor_tr, np.maximum(oof_prob, _FLOOR_P), oof_prob), _P_MIN, 1.0 - _P_MIN)
    valid_prob = np.clip(np.where(floor_va, np.maximum(valid_prob, _FLOOR_P), valid_prob), _P_MIN, 1.0 - _P_MIN)

    # --- split conformal 90% interval --------------------------------------
    qhat = 0.5
    coverage = float("nan")
    abstain_oof = 0.0
    abstain_valid = 0.0
    if n_tr:
        k = int(np.ceil((n_tr + 1) * (1.0 - _CONFORMAL_ALPHA)))
        resid = np.abs(oof_prob - y)
        qhat = float(np.partition(resid, min(k, n_tr) - 1)[min(k, n_tr) - 1])
        qhat = float(min(max(qhat, 0.0), 1.0))
        lo, hi = np.clip(oof_prob - qhat, 0.0, 1.0), np.clip(oof_prob + qhat, 0.0, 1.0)
        coverage = float(np.mean((y >= lo) & (y <= hi)))
        abstain_oof = float(np.mean((lo <= 0.5) & (hi >= 0.5)))
        if n_va:
            lo_v = np.clip(valid_prob - qhat, 0.0, 1.0)
            hi_v = np.clip(valid_prob + qhat, 0.0, 1.0)
            abstain_valid = float(np.mean((lo_v <= 0.5) & (hi_v >= 0.5)))

    # --- reference averages (uniform logit + rank) --------------------------
    oof_probs = [_finalize_prob(r["oof_prob"], n_tr, prior) for r in strong]
    val_probs = [_finalize_prob(r["valid_prob"], n_va, prior_v) for r in strong]
    logit_avg_oof = _sigmoid(np.mean([_logit(p) for p in oof_probs], axis=0))
    logit_avg_val = _sigmoid(np.mean([_logit(p) for p in val_probs], axis=0))
    rank_avg_oof = _rank_average(oof_probs, n_tr)
    rank_avg_val = _rank_average(val_probs, n_va)

    def _block(p: np.ndarray, yy: np.ndarray) -> Dict[str, float]:
        met = compute_metrics(yy, p, None)
        return {k: float(met[k]) for k in ("auroc", "auprc", "brier", "ece")}

    weights = {names[i]: float(w_final[i]) for i in range(m)}
    notes = (
        f"V5 fixed super-ensemble over {m} models; shrunk nested weights "
        f"(0.5*opt + 0.5*uniform), Platt-only (a={a_final:.2f}), "
        f"conformal90% qhat={qhat:.3f}, abstain={abstain_oof:.1%}"
    )
    return {
        "name": "V5_fixed_platt_super_ensemble",
        "oof_prob": oof_prob,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": {
            "base_models": names,
            "weights": weights,
            "weights_opt": {names[i]: float(w_opt[i]) for i in range(m)},
            "uniform_weight": float(1.0 / m),
            "shrinkage": 0.5,
            "calibration": {
                "method": "platt",
                "a": float(a_final),
                "b": float(b_final),
                "isotonic_used": False,
            },
            "conformal": {
                "alpha": _CONFORMAL_ALPHA,
                "qhat": qhat,
                "coverage_oof": coverage,
                "abstention_oof": abstain_oof,
                "abstention_valid": abstain_valid,
            },
            "averages": {
                "logit_average": {
                    "oof": _block(logit_avg_oof, y),
                    "valid": _block(logit_avg_val, yv) if n_va else {},
                },
                "rank_average": {
                    "oof": _block(rank_avg_oof, y),
                    "valid": _block(rank_avg_val, yv) if n_va else {},
                },
            },
            "floor_rate_train": float(np.mean(floor_tr)) if n_tr else 0.0,
            "floor_rate_valid": float(np.mean(floor_va)) if n_va else 0.0,
        },
    }


# ---------------------------------------------------------------------------
# Introspection + portable Stage 2 export
# ---------------------------------------------------------------------------


def active_boosting_libraries() -> Dict[str, bool]:
    """Which optional gradient-boosting libraries are importable right now."""
    return {"xgboost": bool(_HAS_XGB), "lightgbm": bool(_HAS_LGBM), "catboost": bool(_HAS_CAT)}


def _feature_group_map(feature_groups: Dict[str, Any]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for grp, cols in (feature_groups or {}).items():
        for c in cols or []:
            out[str(c)] = str(grp)
    return out


def audit_syndrome_features(
    bundle: Any, top_n: Optional[int] = 20, seed: int = _SEED
) -> pd.DataFrame:
    """Fold-free (train-only) univariate audit of syndrome / pharmacology features.

    Returns aggregate statistics only — never row-level data or identifiers.
    """
    data = _prepare_data(bundle)
    Xtr, Xva = data["Xtr_df"], data["Xva_df"]
    y = data["ytr"]
    n = len(y)
    rank = _consensus_ranking(Xtr, y, seed)
    group_map = _feature_group_map(data["feature_groups"])

    Xn = Xtr.to_numpy(dtype=float)
    Xvn = Xva.to_numpy(dtype=float)
    col_pos = {c: i for i, c in enumerate(Xtr.columns)}
    yb = y == 1
    rows: List[Dict[str, Any]] = []
    for _, r in rank.iterrows():
        name = str(r["feature"])
        grp = group_map.get(name, "")
        if not (_AUDIT_RE.search(name) or _AUDIT_RE.search(grp)):
            continue
        j = col_pos.get(name)
        if j is None:
            continue
        col = Xn[:, j]
        fin = np.isfinite(col)
        mean_pos = float(np.nanmean(col[yb])) if yb.any() and np.isfinite(col[yb]).any() else float("nan")
        mean_neg = float(np.nanmean(col[~yb])) if (~yb).any() and np.isfinite(col[~yb]).any() else float("nan")
        rows.append(
            {
                "feature": name,
                "group": grp,
                "auc": float(r["auc"]),
                "abs_auroc": float(abs(float(r["auc"]) - 0.5)),
                "spearman": float(r["spearman"]),
                "l1": float(r["l1"]),
                "consensus_score": float(r["score"]),
                "train_nonnull_pct": float(fin.mean()) if n else 0.0,
                "valid_nonnull_pct": float(np.isfinite(Xvn[:, j]).mean()) if len(Xvn) else 0.0,
                "mean_pos": mean_pos,
                "mean_neg": mean_neg,
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(["abs_auroc", "consensus_score"], ascending=False).reset_index(drop=True)
    return df.head(int(top_n)) if top_n else df


def export_portable_model(bundle: Any, seed: int = _SEED, K: int = _PORTABLE_K) -> Dict[str, Any]:
    """Fit a compact, fully serialisable Stage 2 linear model (zero PHI).

    The exported JSON carries impute medians, winsor bounds, scaler centre /
    scale, coefficients, Platt parameters, the deterministic floor rule and
    the top syndrome weights — everything Mrs. Gupta's admission needs.
    """
    data = _prepare_data(bundle)
    Xtr_df, Xva_df = data["Xtr_df"], data["Xva_df"]
    y, yv = data["ytr"], data["yva"]
    n_tr, n_va = data["n_tr"], data["n_va"]
    prior = data["prior"]

    rank = _consensus_ranking(Xtr_df, y, seed)
    sel = _select_features(Xtr_df, y, K, seed, ranking=rank)
    cols = sel["features"]
    if not cols:  # pragma: no cover - degenerate bundle
        return {"model_name": "portable_logreg_v2", "features": [], "note": "no features"}

    X = Xtr_df[cols].to_numpy(dtype=float)
    folds = _inner_cv(y, 5, seed)
    z_oof = np.full(n_tr, np.nan, dtype=float)
    for tr_idx, va_idx in folds:
        if len(tr_idx) < 25 or len(np.unique(y[tr_idx])) < 2:
            continue
        m = _fit_logreg(X[tr_idx], y[tr_idx], 0.08, seed, "portable_fold")
        z_oof[va_idx] = m.predict_logit(X[va_idx])
    if not np.isfinite(z_oof).all():
        full = _fit_logreg(X, y, 0.08, seed, "portable_full")
        z_oof = np.where(np.isfinite(z_oof), z_oof, full.predict_logit(X))
    a, b = _fit_platt(z_oof, y, seed)

    model = _fit_logreg(X, y, 0.08, seed, "portable_logreg_v2")
    info = model.info
    oof_prob = _apply_platt(z_oof, a, b)
    met = compute_metrics(y, oof_prob, None)

    coefs = [float(v) for v in info.get("coefficients", [])]
    syndrome = {
        c: coef
        for c, coef in zip(cols, coefs)
        if _AUDIT_RE.search(c) or _AUDIT_RE.search(_feature_group_map(data["feature_groups"]).get(c, ""))
    }
    top_syndrome = dict(
        sorted(syndrome.items(), key=lambda kv: -abs(kv[1]))[:15]
    )

    # Valid-row sanity statistics (aggregate only).
    valid_stats: Dict[str, Any] = {}
    if n_va:
        pv = _apply_platt(model.predict_logit(Xva_df[cols].to_numpy(dtype=float)), a, b)
        pv = np.clip(np.where(data["floor_va"], np.maximum(pv, _FLOOR_P), pv), _P_MIN, 1.0 - _P_MIN)
        vm = compute_metrics(yv, pv, None)
        valid_stats = {
            "auroc": float(vm["auroc"]),
            "auprc": float(vm["auprc"]),
            "brier": float(vm["brier"]),
            "ece": float(vm["ece"]),
            "mean_prob": float(np.mean(pv)),
        }

    return {
        "model_name": "portable_logreg_v2",
        "version": "stage1_v2",
        "features": list(cols),
        "n_features": len(cols),
        "impute_medians": info.get("impute_medians", []),
        "winsor_lo": info.get("winsor_lo", []),
        "winsor_hi": info.get("winsor_hi", []),
        "scaler_center": info.get("scaler_center", []),
        "scaler_scale": info.get("scaler_scale", []),
        "coefficients": coefs,
        "intercept": float(info.get("intercept", 0.0)),
        "calibration": {"method": "platt", "a": float(a), "b": float(b)},
        "floor_rule": {
            "name": "glur_lt4_8h",
            "description": "any 0-8 h serum glucose < 4.0 mmol/L",
            "min_prob": _FLOOR_P,
        },
        "prevalence_train": float(prior),
        "syndrome_weights": {str(k): float(v) for k, v in top_syndrome.items()},
        "oof_metrics": {
            "auroc": float(met["auroc"]),
            "auprc": float(met["auprc"]),
            "brier": float(met["brier"]),
            "ece": float(met["ece"]),
        },
        "valid_metrics": valid_stats,
        "si_scalers": data["si_scalers"],
    }


# ---------------------------------------------------------------------------
# Registries
# ---------------------------------------------------------------------------

MODELS: Tuple[Tuple[str, Callable[..., Dict[str, Any]]], ...] = (
    ("V1_super_hurdle_multitask", run_v1_super_hurdle_multitask),
    ("V2_boosted_syndrome_ensemble", run_v2_boosted_syndrome_ensemble),
    ("V3_soft_label_distilled_gbdt", run_v3_soft_label_distilled_gbdt),
    ("V4_survival_and_syndrome_spline", run_v4_survival_and_syndrome_spline),
)

SUPER_ENSEMBLE: Tuple[str, Callable[..., Dict[str, Any]]] = (
    "V5_fixed_platt_super_ensemble",
    run_v5_fixed_platt_super_ensemble,
)
