"""Stage 1 Modeling Arena — tabular, hurdle and discrete-time survival models.

Four self-contained, leakage-safe model runners for Track 1 (Diabetes 0-72 h
hypoglycaemia on GIM).  Every runner consumes a
:class:`~scripts.stage1.features_and_targets.DatasetBundle` plus a list of
``(train_idx, valid_idx)`` CV splits over the *training* rows and returns the
arena contract::

    {"name": str, "oof_prob": np.ndarray, "valid_prob": np.ndarray,
     "notes": str, "extra": dict}

All feature selection, imputation, scaling, winsorisation and calibration are
fit **inside** each training fold; validation labels are never touched.
Auxiliary 0-72 h targets (``has_glur_72h``, ``log_min_glur_72h``,
``aux_any_hypo_72h``, ``event_time_hr``, ``censor_time_hr``) are used only as
*training targets* for the multi-task hurdle, never as row-level features.
The single exception is the deterministic ``glur_lt4_8h`` admission floor,
which depends only on the 0-8 h window and is therefore known at scoring time.

Only stdlib + numpy + pandas + scipy + scikit-learn are required; xgboost and
lightgbm are optional accelerators that degrade gracefully when missing.
"""

from __future__ import annotations

import inspect
import math
import re
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .features_and_targets import DatasetBundle
else:  # pragma: no cover - tolerant import while sibling modules are built
    try:
        from .features_and_targets import DatasetBundle  # noqa: F401
    except Exception:  # pragma: no cover
        DatasetBundle = Any  # type: ignore[assignment,misc]

try:  # optional, not installed on every HDN kernel
    import xgboost as _xgb  # type: ignore

    _HAS_XGB = True
except Exception:  # pragma: no cover
    _xgb = None  # type: ignore[assignment]
    _HAS_XGB = False

try:  # optional
    import lightgbm as _lgb  # type: ignore

    _HAS_LGBM = True
except Exception:  # pragma: no cover
    _lgb = None  # type: ignore[assignment]
    _HAS_LGBM = False


__all__ = [
    "run_s1_factorized_hurdle_multitask",
    "run_s2_pruned_gbdt_logreg",
    "run_s3_discrete_survival_hazard",
    "run_s2b_compact_stage2_logreg",
    "MODELS",
]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_P_MIN = 1e-6
_FLOOR_P = 0.99
_SEED = 42

_HURDLE_K = 35
_PRUNED_K_CANDIDATES = (25, 40)
_SURVIVAL_K = 30
_COMPACT_MAX_FEATURES = 24

_N_RAW_META = 8
_META_NAMES: Tuple[str, ...] = (
    "logit_p_draw",
    "pred_log_min_glur",
    "logit_p_hypo_given_draw",
    "logit_p_aux_any_hypo",
    "logit_p_prod",
) + tuple(f"raw_{i}" for i in range(_N_RAW_META))

# Feature-name families that are always kept when selecting a Top-K subset.
_CORE_RE = re.compile(
    r"glur|glpoc|glucose|gluc_any|lab_cr|(^|_)creat|urea|egfr|insulin|antidiabetic",
    re.IGNORECASE,
)
_GLUCOSE_RE = re.compile(r"glur|glpoc|glucose|gluc_any", re.IGNORECASE)
_RENAL_RE = re.compile(r"lab_cr|(^|_)creat|urea|egfr|bun", re.IGNORECASE)

_SURVIVAL_BINS: Tuple[Tuple[float, float], ...] = (
    (0.0, 8.0),
    (8.0, 24.0),
    (24.0, 72.0),
)

_ID_COLUMNS = {"ENCOUNTER_NUM", "PATIENT_DK", "ENCOUNTER_NUM_x", "index"}

# scikit-learn 1.10 replaced ``C``/``penalty`` with ``alpha``/``l1_ratio``
# (``alpha = 1 / C``); older HDN kernels still use the classic signature.
_LR_USES_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _logreg_kwargs(
    C: float,
    penalty: str = "l2",
    seed: int = _SEED,
    max_iter: int = 5000,
    solver: Optional[str] = None,
) -> Dict[str, Any]:
    """Build version-adaptive ``LogisticRegression`` keyword arguments."""
    if _LR_USES_ALPHA:
        kw: Dict[str, Any] = {
            "alpha": 1.0 / max(float(C), 1e-9),
            "l1_ratio": 1.0 if penalty == "l1" else 0.0,
            "max_iter": int(max_iter),
            "random_state": seed,
        }
        if solver is not None:
            kw["solver"] = solver
        return kw
    return {
        "C": float(C),
        "penalty": penalty,
        "solver": solver or ("liblinear" if penalty == "l1" else "lbfgs"),
        "max_iter": int(max_iter),
        "random_state": seed,
    }


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    z = np.clip(z, -40.0, 40.0)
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


def _metric_block(y: np.ndarray, p: np.ndarray) -> Dict[str, Any]:
    """Discrimination + calibration summary for ``extra`` (JSON friendly)."""
    y = np.asarray(y).astype(int).ravel()
    p = np.asarray(p, dtype=float).ravel()
    n = int(len(y))
    out: Dict[str, Any] = {
        "n": n,
        "n_pos": int(y.sum()) if n else 0,
        "prevalence": float(y.mean()) if n else None,
        "auroc": None,
        "auprc": None,
        "brier": None,
        "logloss": None,
        "ece": None,
    }
    if n == 0:
        return out
    m = np.isfinite(p)
    if not m.any():
        return out
    yy = y[m]
    pp = np.clip(p[m], _P_MIN, 1.0 - _P_MIN)
    out["brier"] = float(np.mean((pp - yy) ** 2))
    out["logloss"] = _logloss(yy, pp)
    out["ece"] = _ece(yy, pp)
    if len(np.unique(yy)) > 1:
        try:
            out["auroc"] = float(roc_auc_score(yy, pp))
            out["auprc"] = float(average_precision_score(yy, pp))
        except Exception:  # pragma: no cover - defensive
            pass
    return out


def _nanmean_or(arr: np.ndarray, default: float) -> float:
    arr = np.asarray(arr, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float(default)
    return float(finite.mean())


def _json_safe(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays and non-finite floats."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _finalize_prob(p: np.ndarray, n: int, prior: float) -> np.ndarray:
    """Force shape ``(n,)``, no NaNs, and values inside ``[1e-6, 1-1e-6]``."""
    p = np.asarray(p, dtype=float).ravel()
    if len(p) != n:
        out = np.full(n, float(np.clip(prior, _P_MIN, 1.0 - _P_MIN)))
        k = min(n, len(p))
        out[:k] = p[:k]
        p = out
    p = np.where(np.isfinite(p), p, float(np.clip(prior, _P_MIN, 1.0 - _P_MIN)))
    return np.clip(p, _P_MIN, 1.0 - _P_MIN)


def _quantile_bounds(X: np.ndarray, lo_q: float = 0.005, hi_q: float = 0.995):
    """Per-column winsorisation bounds from *training* data only."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0:
        return np.array([]), np.array([])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        lo = np.nanquantile(X, lo_q, axis=0)
        hi = np.nanquantile(X, hi_q, axis=0)
    bad = ~np.isfinite(lo) | ~np.isfinite(hi) | (lo > hi)
    lo = np.where(bad, -np.inf, lo)
    hi = np.where(bad, np.inf, hi)
    return lo.astype(float), hi.astype(float)


def _clip_matrix(X: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float).copy()
    if lo.size and hi.size and lo.size == X.shape[1]:
        X = np.clip(X, lo, hi)
    X[~np.isfinite(X)] = np.nan
    return X


# ---------------------------------------------------------------------------
# Bundle plumbing
# ---------------------------------------------------------------------------


def _attr(bundle: Any, names: Sequence[str], default: Any = None) -> Any:
    for name in names:
        if hasattr(bundle, name):
            value = getattr(bundle, name)
            if value is not None:
                return value
    return default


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
    # unique, string column names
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
    return frame


def _feature_frame(bundle: Any, split: str) -> pd.DataFrame:
    obj = _attr(
        bundle,
        (
            f"X_{split}",
            f"X{split}",
            f"X_{split}_df",
            f"features_{split}",
            f"{split}_features",
        ),
    )
    return _as_frame(obj, prefix=split)


def _target(bundle: Any, split: str) -> np.ndarray:
    obj = _attr(bundle, (f"y_{split}", f"y{split}", f"labels_{split}"))
    if obj is None:
        return np.array([], dtype=int)
    arr = np.asarray(obj).ravel()
    arr = pd.to_numeric(pd.Series(arr), errors="coerce").to_numpy(dtype=float)
    if np.isfinite(arr).all():
        return arr.astype(int)
    fill = _nanmean_or(arr, 0.0)
    arr = np.where(np.isfinite(arr), arr, fill)
    return np.rint(arr).astype(int)


def _aux_container(bundle: Any, split: str) -> Any:
    return _attr(
        bundle,
        (
            f"aux_{split}",
            f"auxiliary_{split}",
            f"{split}_aux",
            f"aux_{split}_df",
        ),
    )


def _align_vector(val: Any, n: int, index: Optional[pd.Index] = None) -> np.ndarray:
    """Coerce an auxiliary target to a positional float array of length ``n``."""
    if isinstance(val, pd.DataFrame):
        val = val.iloc[:, 0] if val.shape[1] else pd.Series(dtype=float)
    if isinstance(val, pd.Series):
        if (
            index is not None
            and len(val) != n
            and val.index.is_unique
        ):
            try:
                val = val.reindex(pd.Index(index))
            except Exception:  # pragma: no cover - defensive
                pass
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


def _aux_series(
    bundle: Any,
    split: str,
    key: str,
    n: int,
    index: Optional[pd.Index] = None,
) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=float)
    container = _aux_container(bundle, split)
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
        # Some bundle builds expose targets directly, e.g. glur_lt4_8h_train.
        direct = _attr(bundle, (f"{key}_{split}", f"{key}{split}"))
        if direct is not None:
            return _align_vector(direct, n, index)
        return np.full(n, np.nan)
    return _align_vector(val, n, index)


def _aux_block(bundle: Any, split: str, n: int, index: Optional[pd.Index]) -> Dict[str, np.ndarray]:
    keys = (
        "has_glur_72h",
        "log_min_glur_72h",
        "aux_any_hypo_72h",
        "glur_lt4_8h",
        "event_time_hr",
        "censor_time_hr",
    )
    return {k: _aux_series(bundle, split, k, n, index) for k in keys}


def _floor_flags(bundle: Any, split: str, X: pd.DataFrame, n: int) -> np.ndarray:
    """Deterministic 0-8 h ``lab_glur < 4.0`` admission floor flags."""
    if n <= 0:
        return np.array([], dtype=bool)
    cand = _aux_series(bundle, split, "glur_lt4_8h", n, X.index)
    if not np.isfinite(cand).any():
        for col in (
            "glur_lt4_8h",
            "glur_below_4_8h",
            "lab_glur_below_4_8h",
            "glur_below4_8h",
        ):
            if col in X.columns:
                cand = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float)
                break
    flags = np.zeros(n, dtype=bool)
    m = np.isfinite(cand)
    flags[m] = cand[m] >= 0.5
    return flags


def _prepare_matrices(bundle: Any) -> Dict[str, Any]:
    """Aligned numeric train/valid matrices with all-NaN train columns removed."""
    Xtr = _feature_frame(bundle, "train")
    Xva = _feature_frame(bundle, "valid")
    ytr = _target(bundle, "train")
    yva = _target(bundle, "valid")
    n_tr, n_va = len(ytr), len(yva)
    if n_tr == 0:
        raise ValueError("bundle.y_train is empty; cannot run Stage 1 models")

    if Xtr.shape[0] != n_tr:
        Xtr = Xtr.reindex(range(n_tr)) if Xtr.shape[0] < n_tr else Xtr.iloc[:n_tr]
    if Xva.shape[0] != n_va:
        Xva = Xva.reindex(range(n_va)) if Xva.shape[0] < n_va else Xva.iloc[:n_va]

    drop = [c for c in Xtr.columns if c in _ID_COLUMNS]
    Xtr = Xtr.drop(columns=drop, errors="ignore")
    Xva = Xva.drop(columns=[c for c in Xva.columns if c in _ID_COLUMNS], errors="ignore")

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

    if Xtr.shape[1] == 0:
        Xtr = pd.DataFrame({"__bias__": np.zeros(n_tr)}, index=Xtr.index)
        Xva = pd.DataFrame({"__bias__": np.zeros(max(n_va, 0))}, index=Xva.index)

    if n_va > 0 and Xva.shape[0] != n_va:
        Xva = pd.DataFrame(np.nan, index=range(n_va), columns=Xtr.columns)

    return {
        "Xtr": Xtr,
        "Xva": Xva,
        "ytr": ytr,
        "yva": yva,
        "n_tr": n_tr,
        "n_va": n_va,
        "prior": float(np.clip(ytr.mean(), 0.01, 0.5)) if n_tr else 0.05,
    }


# ---------------------------------------------------------------------------
# CV splits
# ---------------------------------------------------------------------------


def _make_cv(y: np.ndarray, max_splits: int, seed: int):
    y = np.asarray(y).astype(int).ravel()
    n = len(y)
    if n < 4:
        return KFold(n_splits=2, shuffle=True, random_state=seed)
    n_splits = int(max(2, min(max_splits, max(2, n // 10))))
    if n_splits >= n:
        n_splits = max(2, n // 2)
    counts = np.bincount(y, minlength=2) if y.max(initial=0) <= 1 else np.array([0])
    counts = counts[counts > 0]
    min_count = int(counts.min()) if counts.size else 0
    if min_count >= n_splits:
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return KFold(n_splits=max(2, min(3, max(2, n // 5))), shuffle=True, random_state=seed)


def _normalize_splits(splits: Any, y: np.ndarray, seed: int = _SEED) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Accept an iterable of ``(train, valid)`` pairs or an sklearn splitter."""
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
        a = np.setdiff1d(a, b)
        if a.size >= 4 and b.size >= 2:
            clean.append((a, b))

    if not clean:
        cv = _make_cv(y, 5, seed)
        clean = [(np.asarray(tr, int), np.asarray(va, int)) for tr, va in cv.split(np.zeros((n, 1)), y)]
    return clean


# ---------------------------------------------------------------------------
# Feature ranking & selection (always fold-local)
# ---------------------------------------------------------------------------


def _consensus_ranking(X_df: pd.DataFrame, y: np.ndarray, seed: int = _SEED) -> pd.DataFrame:
    """Univariate AUC + Spearman + MI + L1 consensus ranking on training rows."""
    cols = list(X_df.columns)
    X = X_df.to_numpy(dtype=float, copy=False)
    y = np.asarray(y).astype(int).ravel()
    n, p = X.shape
    if p == 0:
        return pd.DataFrame(columns=["feature", "auc", "auc_strength", "spearman", "mi", "l1", "score"])

    auc = np.full(p, np.nan)
    for j in range(p):
        col = X[:, j]
        m = np.isfinite(col)
        if m.sum() < 10:
            continue
        yy = y[m]
        n1 = int(yy.sum())
        n0 = int(len(yy) - n1)
        if n1 == 0 or n0 == 0:
            continue
        ranks = stats.rankdata(col[m])
        auc[j] = (ranks[yy == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        med = np.nanmedian(X, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xf = np.where(np.isfinite(X), X, med)

    spear = np.full(p, np.nan)
    mi = np.zeros(p)
    l1 = np.zeros(p)
    try:
        R = stats.rankdata(Xf, axis=0)
        Rc = R - R.mean(axis=0, keepdims=True)
        yc = y.astype(float) - y.mean()
        denom = np.sqrt((Rc ** 2).sum(axis=0) * float((yc ** 2).sum()))
        num = (Rc * yc[:, None]).sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            spear = np.where(denom > 0, num / denom, np.nan)
    except Exception:  # pragma: no cover - defensive
        pass

    if n <= 6000 and p <= 800 and len(np.unique(y)) > 1:
        try:
            mi = mutual_info_classif(
                Xf, y, discrete_features=False, random_state=seed, n_neighbors=3
            )
        except Exception:  # pragma: no cover - defensive
            mi = np.zeros(p)

    if len(np.unique(y)) > 1:
        try:
            sd = Xf.std(axis=0)
            sd = np.where(sd > 0, sd, 1.0)
            Z = (Xf - Xf.mean(axis=0)) / sd
            l1m = LogisticRegression(**_logreg_kwargs(0.05, "l1", seed, 1000))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                l1m.fit(Z, y)
            l1 = np.abs(l1m.coef_[0])
        except Exception:  # pragma: no cover - defensive
            l1 = np.zeros(p)

    def _pct(v: np.ndarray) -> np.ndarray:
        filled = np.nan_to_num(np.asarray(v, float), nan=-np.inf, posinf=np.inf, neginf=-np.inf)
        if filled.size == 0:
            return filled
        return stats.rankdata(filled) / float(filled.size)

    strength = np.abs(np.nan_to_num(auc, nan=0.5) - 0.5)
    var = np.nan_to_num(Xf.var(axis=0), nan=0.0)
    score = (
        0.35 * _pct(strength)
        + 0.15 * _pct(np.abs(np.nan_to_num(spear, nan=0.0)))
        + 0.25 * _pct(mi)
        + 0.25 * _pct(l1)
        + 0.001 * _pct(var)
    )

    frame = pd.DataFrame(
        {
            "feature": cols,
            "auc": auc,
            "auc_strength": strength,
            "spearman": spear,
            "mi": mi,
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
) -> Dict[str, Any]:
    """Top-K fold-local selection that always keeps glucose/renal/insulin."""
    ranking = _consensus_ranking(X_df, y, seed=seed)
    ranked = ranking["feature"].tolist()
    if not ranked:
        return {"features": [], "ranked": [], "ranking": ranking, "K": 0, "core_forced": []}

    k_eff = int(min(max(4, K), len(ranked), max(6, len(X_df) // 20)))
    core = [c for c in ranked if _CORE_RE.search(str(c))]
    n_core = min(len(core), max(4, k_eff // 3))
    core_pick = core[:n_core]
    rest = [c for c in ranked if c not in core_pick]
    final = core_pick + rest[: max(0, k_eff - len(core_pick))]
    if not final:
        final = ranked[:k_eff]
    return {
        "features": final,
        "ranked": ranked,
        "ranking": ranking,
        "K": len(final),
        "core_forced": core_pick,
    }


def _raw_glucose_renal_indices(
    cols: Sequence[str], ranked: Sequence[str], k: int = _N_RAW_META
) -> List[int]:
    """Indices of the highest-ranked glucose/renal columns inside ``cols``."""
    gluc = [c for c in ranked if c in cols and _GLUCOSE_RE.search(str(c))]
    renal = [c for c in ranked if c in cols and _RENAL_RE.search(str(c))]
    picked: List[str] = []
    for c in gluc + renal:
        if c not in picked:
            picked.append(c)
        if len(picked) >= k:
            break
    for c in cols:
        if len(picked) >= k:
            break
        if c not in picked:
            picked.append(c)
    return [list(cols).index(c) for c in picked[:k]]


def _vote_top_features(feature_lists: Sequence[Sequence[str]], top: int = 30) -> List[str]:
    counts: Dict[str, int] = {}
    for lst in feature_lists:
        for c in lst:
            counts[c] = counts.get(c, 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return [c for c, _ in ordered[:top]]


# ---------------------------------------------------------------------------
# Model wrappers
# ---------------------------------------------------------------------------


class _FittedModel:
    """Uniform probability/logit interface around heterogeneous estimators."""

    __slots__ = ("name", "kind", "_fn", "info")

    def __init__(self, name: str, kind: str, fn, info: Optional[Dict[str, Any]] = None):
        self.name = name
        self.kind = kind
        self._fn = fn
        self.info = info or {}

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[0] == 0:
            return np.array([], dtype=float)
        p = np.asarray(self._fn(X), dtype=float).ravel()
        p = np.where(np.isfinite(p), p, 0.5)
        return np.clip(p, _P_MIN, 1.0 - _P_MIN)

    def predict_logit(self, X: np.ndarray) -> np.ndarray:
        return _logit(self.predict(X))


class _ConstantModel(_FittedModel):
    def __init__(self, name: str, p: float):
        p = float(np.clip(p, 1e-3, 1.0 - 1e-3))

        def _fn(X, _p=p):
            return np.full(X.shape[0], _p)

        super().__init__(name, "constant", _fn, {"constant_p": p})


class _BlendModel(_FittedModel):
    def __init__(self, name: str, models: Sequence[_FittedModel], weights: Optional[Sequence[float]] = None):
        models = list(models)
        if not models:
            raise ValueError("blend requires at least one model")
        if weights is None:
            w = np.full(len(models), 1.0 / len(models))
        else:
            w = np.asarray(weights, dtype=float)
            w = np.where(np.isfinite(w) & (w > 0), w, 0.0)
            if w.sum() <= 0:
                w = np.full(len(models), 1.0 / len(models))
            else:
                w = w / w.sum()

        def _fn(X, _ms=models, _w=w):
            z = np.zeros(X.shape[0], dtype=float)
            for wi, m in zip(_w, _ms):
                if wi > 0:
                    z += wi * m.predict_logit(X)
            return _sigmoid(z)

        super().__init__(
            name,
            "blend",
            _fn,
            {"members": [m.name for m in models], "weights": [float(x) for x in w]},
        )


class _FittedRegressor:
    __slots__ = ("name", "_fn", "info")

    def __init__(self, name: str, fn, info: Optional[Dict[str, Any]] = None):
        self.name = name
        self._fn = fn
        self.info = info or {}

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[0] == 0:
            return np.array([], dtype=float)
        out = np.asarray(self._fn(X), dtype=float).ravel()
        return np.where(np.isfinite(out), out, 0.0)


# ---------------------------------------------------------------------------
# Base learners
# ---------------------------------------------------------------------------


def _fit_logreg_model(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    C: float,
    seed: int,
    name: str,
    feature_names: Optional[Sequence[str]] = None,
) -> _FittedModel:
    ytr = np.asarray(ytr).astype(int).ravel()
    if len(ytr) == 0:
        return _ConstantModel(name, 0.05)
    if len(np.unique(ytr)) < 2:
        return _ConstantModel(name, float(np.clip(ytr.mean(), 1e-3, 1.0 - 1e-3)))

    lo, hi = _quantile_bounds(Xtr, 0.005, 0.995)
    Ztr = _clip_matrix(Xtr, lo, hi)
    pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(**_logreg_kwargs(C, "l2", seed, 5000)),
            ),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(Ztr, ytr)

    def _fn(X, _p=pipe, _lo=lo, _hi=hi):
        return _p.predict_proba(_clip_matrix(X, _lo, _hi))[:, 1]

    imp = pipe.named_steps["impute"]
    sc = pipe.named_steps["scale"]
    clf = pipe.named_steps["clf"]
    info = {
        "C": float(C),
        "features": list(feature_names) if feature_names is not None else None,
        "impute_medians": [float(v) if np.isfinite(v) else 0.0 for v in imp.statistics_],
        "scaler_means": [float(v) for v in sc.mean_],
        "scaler_scales": [float(v) if np.isfinite(v) and v != 0 else 1.0 for v in sc.scale_],
        "coefficients": [float(v) for v in clf.coef_[0]],
        "intercept": float(clf.intercept_[0]),
        "winsor_lo": [float(v) for v in lo],
        "winsor_hi": [float(v) for v in hi],
    }
    return _FittedModel(name, "logreg", _fn, info)


def _fit_hgb_classifier_model(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
    max_depth: int = 2,
    max_iter: Optional[int] = None,
    min_samples_leaf: Optional[int] = None,
) -> _FittedModel:
    ytr = np.asarray(ytr).astype(int).ravel()
    n = len(ytr)
    if n == 0 or len(np.unique(ytr)) < 2:
        return _ConstantModel(name, float(np.clip(ytr.mean() if n else 0.05, 1e-3, 1.0 - 1e-3)))
    if min_samples_leaf is None:
        min_samples_leaf = int(max(2, min(25, n // 20)))
    if max_iter is None:
        max_iter = 200 if n >= 500 else 80
    est = HistGradientBoostingClassifier(
        max_depth=int(max_depth),
        min_samples_leaf=int(min_samples_leaf),
        l2_regularization=5.0,
        learning_rate=0.03,
        max_iter=int(max_iter),
        early_stopping=False,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(np.asarray(Xtr, dtype=float), ytr)

    def _fn(X, _e=est):
        return _e.predict_proba(X)[:, 1]

    return _FittedModel(
        name,
        "hgb",
        _fn,
        {
            "max_depth": int(max_depth),
            "min_samples_leaf": int(min_samples_leaf),
            "max_iter": int(max_iter),
        },
    )


def _fit_hgb_regressor_model(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
) -> _FittedRegressor:
    ytr = np.asarray(ytr, dtype=float).ravel()
    n = len(ytr)
    fallback = _nanmean_or(ytr, 0.0)
    if n < 10:
        return _FittedRegressor(name, lambda X, _c=fallback: np.full(X.shape[0], _c))
    est = HistGradientBoostingRegressor(
        max_depth=2,
        min_samples_leaf=int(max(2, min(20, n // 15))),
        l2_regularization=1.0,
        learning_rate=0.05,
        max_iter=150 if n >= 400 else 60,
        early_stopping=False,
        random_state=seed,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(np.asarray(Xtr, dtype=float), ytr)

    def _fn(X, _e=est):
        return _e.predict(X)

    return _FittedRegressor(name, _fn)


def _fit_ridge_model(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
    alpha: float = 10.0,
) -> _FittedRegressor:
    ytr = np.asarray(ytr, dtype=float).ravel()
    fallback = _nanmean_or(ytr, 0.0)
    if len(ytr) < 5:
        return _FittedRegressor(name, lambda X, _c=fallback: np.full(X.shape[0], _c))
    lo, hi = _quantile_bounds(Xtr, 0.005, 0.995)
    Ztr = _clip_matrix(Xtr, lo, hi)
    pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("reg", Ridge(alpha=float(alpha), random_state=seed)),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(Ztr, ytr)

    def _fn(X, _p=pipe, _lo=lo, _hi=hi):
        return _p.predict(_clip_matrix(X, _lo, _hi))

    return _FittedRegressor(name, _fn, {"alpha": float(alpha)})


def _fit_et_calibrated_model(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
    n_inner: int = 3,
) -> Optional[_FittedModel]:
    ytr = np.asarray(ytr).astype(int).ravel()
    n = len(ytr)
    n_pos = int(ytr.sum())
    if n < 60 or n_pos < 3 or len(np.unique(ytr)) < 2:
        return None
    cv = int(max(2, min(n_inner, n_pos)))
    base = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            (
                "et",
                ExtraTreesClassifier(
                    n_estimators=300 if n >= 300 else 120,
                    max_depth=5,
                    min_samples_leaf=int(max(2, min(20, n // 20))),
                    max_features="sqrt",
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )
    est = CalibratedClassifierCV(base, method="sigmoid", cv=cv, ensemble=True)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            est.fit(np.asarray(Xtr, dtype=float), ytr)
    except Exception:  # pragma: no cover - defensive
        return None

    def _fn(X, _e=est):
        return _e.predict_proba(X)[:, 1]

    et = est.calibrated_classifiers_[0].estimator.named_steps["et"]
    info = {"feature_importances": [float(v) for v in et.feature_importances_]}
    return _FittedModel(name, "extratrees", _fn, info)


def _fit_blend_classifier(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
    C: float = 0.1,
) -> _FittedModel:
    ytr = np.asarray(ytr).astype(int).ravel()
    models: List[_FittedModel] = [_fit_logreg_model(Xtr, ytr, C, seed, f"{name}_lr")]
    n = len(ytr)
    n_pos = int(ytr.sum()) if n else 0
    if n >= 40 and n_pos >= 4 and (n - n_pos) >= 4:
        models.append(_fit_hgb_classifier_model(Xtr, ytr, seed, f"{name}_hgb"))
    if len(models) == 1:
        return models[0]
    return _BlendModel(name, models)


def _fit_blend_regressor(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    name: str,
    fallback: float,
) -> _FittedRegressor:
    ytr = np.asarray(ytr, dtype=float).ravel()
    if len(ytr) < 20:
        return _FittedRegressor(name, lambda X, _c=fallback: np.full(X.shape[0], _c))
    parts: List[_FittedRegressor] = [
        _fit_ridge_model(Xtr, ytr, seed, f"{name}_ridge"),
        _fit_hgb_regressor_model(Xtr, ytr, seed, f"{name}_hgb"),
    ]

    def _fn(X, _ms=parts):
        return np.mean([m.predict(X) for m in _ms], axis=0)

    return _FittedRegressor(name, _fn, {"members": [m.name for m in parts]})


def _fit_base_ensemble(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    feature_names: Optional[Sequence[str]] = None,
) -> Dict[str, _FittedModel]:
    """Compact low-variance ensemble used by the pruned GBDT/LogReg model."""
    ytr = np.asarray(ytr).astype(int).ravel()
    n = len(ytr)
    n_pos = int(ytr.sum())
    models: Dict[str, _FittedModel] = {}

    models["logreg_c005"] = _fit_logreg_model(
        Xtr, ytr, 0.05, seed, "logreg_c005", feature_names
    )
    models["logreg_c02"] = _fit_logreg_model(
        Xtr, ytr, 0.2, seed, "logreg_c02", feature_names
    )

    if n >= 30 and n_pos >= 3 and (n - n_pos) >= 3:
        models["hgb_shallow"] = _fit_hgb_classifier_model(
            Xtr, ytr, seed, "hgb_shallow", max_depth=2 if n < 500 else 3
        )

    et = _fit_et_calibrated_model(Xtr, ytr, seed, "extratrees_cal")
    if et is not None:
        models["extratrees_cal"] = et

    if _HAS_XGB and n >= 300 and n_pos >= 20 and (n - n_pos) >= 20:
        try:
            est = _xgb.XGBClassifier(
                n_estimators=300,
                max_depth=2,
                learning_rate=0.03,
                reg_lambda=10.0,
                subsample=0.8,
                colsample_bytree=0.7,
                min_child_weight=5.0,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=2,
                random_state=seed,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(np.asarray(Xtr, dtype=float), ytr, verbose=False)
            models["xgb_shallow"] = _FittedModel(
                "xgb_shallow", "xgb", lambda X, _e=est: _e.predict_proba(X)[:, 1]
            )
        except Exception:  # pragma: no cover - optional dependency
            pass

    if _HAS_LGBM and n >= 300 and n_pos >= 20 and (n - n_pos) >= 20:
        try:
            est = _lgb.LGBMClassifier(
                n_estimators=300,
                max_depth=2,
                num_leaves=4,
                learning_rate=0.03,
                reg_lambda=10.0,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                min_child_samples=25,
                n_jobs=2,
                random_state=seed,
                verbose=-1,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(np.asarray(Xtr, dtype=float), ytr)
            models["lgbm_shallow"] = _FittedModel(
                "lgbm_shallow", "lgbm", lambda X, _e=est: _e.predict_proba(X)[:, 1]
            )
        except Exception:  # pragma: no cover - optional dependency
            pass

    return models


# ---------------------------------------------------------------------------
# Calibration helpers
# ---------------------------------------------------------------------------


def _fit_platt(logits: np.ndarray, y: np.ndarray, seed: int = _SEED) -> Tuple[float, float]:
    """1-D Platt scaling ``P = sigmoid(a * z + b)`` fit on OOF logits."""
    z = np.asarray(logits, dtype=float).ravel()
    y = np.asarray(y).astype(int).ravel()
    m = np.isfinite(z) & np.isfinite(y)
    if m.sum() < 30 or len(np.unique(y[m])) < 2:
        return 1.0, 0.0
    zc = np.clip(z[m], -30.0, 30.0)
    try:
        lr = LogisticRegression(**_logreg_kwargs(1.0, "l2", seed, 2000))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lr.fit(zc.reshape(-1, 1), y[m])
        a = float(lr.coef_[0, 0])
        b = float(lr.intercept_[0])
    except Exception:  # pragma: no cover - defensive
        return 1.0, 0.0
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0.02:
        return 1.0, 0.0
    return a, b


def _inverse_logloss_weights(
    logits: Dict[str, np.ndarray],
    y: np.ndarray,
    temperature: float = 0.02,
) -> Dict[str, float]:
    lls: Dict[str, float] = {}
    for name, z in logits.items():
        m = np.isfinite(z)
        if m.sum() < 10:
            continue
        ll = _logloss(np.asarray(y)[m], _sigmoid(z[m]))
        if np.isfinite(ll):
            lls[name] = float(ll)
    if not lls:
        names = list(logits)
        return {n: 1.0 / max(len(names), 1) for n in names}
    best = min(lls.values())
    raw = {n: math.exp(-(ll - best) / temperature) for n, ll in lls.items()}
    for n in logits:
        raw.setdefault(n, 0.0)
    total = sum(raw.values())
    if total <= 0:
        return {n: 1.0 / max(len(raw), 1) for n in raw}
    return {n: raw[n] / total for n in raw}


def _blend_logits(
    logits: Dict[str, np.ndarray],
    weights: Dict[str, float],
    n: int,
) -> np.ndarray:
    total_w = np.zeros(n, dtype=float)
    acc = np.zeros(n, dtype=float)
    for name, z in logits.items():
        w = float(weights.get(name, 0.0))
        if w <= 0:
            continue
        m = np.isfinite(z)
        acc[m] += w * z[m]
        total_w[m] += w
    total_w = np.where(total_w > 0, total_w, 1.0)
    return acc / total_w


# ---------------------------------------------------------------------------
# Model 1 — factorised hurdle multi-task
# ---------------------------------------------------------------------------


def _fit_hurdle(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    aux: Dict[str, np.ndarray],
    seed: int,
    raw_idx: Sequence[int],
) -> Dict[str, Any]:
    """Fit submodels A-D on one training block (no validation data involved)."""
    Xtr = np.asarray(Xtr, dtype=float)
    ytr = np.asarray(ytr).astype(int).ravel()
    n = len(ytr)

    has = np.asarray(aux.get("has_glur_72h", np.full(n, np.nan)), dtype=float)
    if not np.isfinite(has).any():
        has_filled = np.ones(n, dtype=float)
        draw_fallback = True
    else:
        prior_has = _nanmean_or(has, 1.0)
        has_filled = np.where(np.isfinite(has), (has >= 0.5).astype(float), prior_has)
        draw_fallback = False
    model_a = _fit_blend_classifier(Xtr, has_filled, seed, "p_draw", C=0.1)

    ymin = np.asarray(aux.get("log_min_glur_72h", np.full(n, np.nan)), dtype=float)
    mask_b = np.isfinite(ymin)
    if mask_b.sum() >= 30:
        reg_fallback = float(np.nanmedian(ymin[mask_b]))
        model_b = _fit_blend_regressor(
            Xtr[mask_b], ymin[mask_b], seed, "pred_log_min_glur", reg_fallback
        )
        reg_trained = True
    else:
        reg_fallback = 0.0
        model_b = _FittedRegressor(
            "pred_log_min_glur", lambda X, _c=reg_fallback: np.full(X.shape[0], _c)
        )
        reg_trained = False

    mask_c = has_filled >= 0.5
    n_c = int(mask_c.sum())
    pos_c = int(ytr[mask_c].sum()) if n_c else 0
    if n_c >= 40 and pos_c >= 8 and (n_c - pos_c) >= 8:
        model_c = _fit_blend_classifier(Xtr[mask_c], ytr[mask_c], seed, "p_hypo_given_draw", C=0.2)
        cond_subset = True
    else:
        model_c = _fit_blend_classifier(Xtr, ytr, seed, "p_hypo_given_draw", C=0.2)
        cond_subset = False

    auxd = np.asarray(aux.get("aux_any_hypo_72h", np.full(n, np.nan)), dtype=float)
    if np.isfinite(auxd).sum() >= 20 and len(np.unique(auxd[np.isfinite(auxd)])) > 1:
        filled_d = np.where(np.isfinite(auxd), auxd, _nanmean_or(auxd, 0.0))
        model_d = _fit_blend_classifier(Xtr, (filled_d >= 0.5).astype(float), seed, "p_aux_any_hypo", C=0.2)
        aux_trained = True
    else:
        model_d = _fit_blend_classifier(Xtr, ytr, seed, "p_aux_any_hypo", C=0.2)
        aux_trained = False

    raw_idx = list(raw_idx)
    if raw_idx:
        lo, hi = _quantile_bounds(Xtr[:, raw_idx], 0.01, 0.99)
    else:
        lo, hi = np.array([]), np.array([])

    return {
        "A": model_a,
        "B": model_b,
        "C": model_c,
        "D": model_d,
        "raw_idx": raw_idx,
        "raw_lo": lo,
        "raw_hi": hi,
        "flags": {
            "draw_fallback": draw_fallback,
            "reg_trained": reg_trained,
            "cond_subset": cond_subset,
            "aux_trained": aux_trained,
        },
    }


def _hurdle_meta_features(
    model: Dict[str, Any], X: np.ndarray
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    X = np.asarray(X, dtype=float)
    if X.shape[0] == 0:
        return np.zeros((0, len(_META_NAMES))), {}

    p_draw = model["A"].predict(X)
    log_min = model["B"].predict(X)
    p_cond = model["C"].predict(X)
    p_aux = model["D"].predict(X)
    p_prod = np.clip(p_draw * p_cond, 1e-6, 1.0 - 1e-6)

    raw = np.zeros((X.shape[0], _N_RAW_META), dtype=float)
    idx = model["raw_idx"]
    if idx:
        sub = np.clip(X[:, idx], model["raw_lo"], model["raw_hi"])
        raw[:, : sub.shape[1]] = sub

    meta = np.column_stack(
        [
            _logit(p_draw),
            log_min,
            _logit(p_cond),
            _logit(p_aux),
            _logit(p_prod),
            raw,
        ]
    )
    components = {
        "p_draw": p_draw,
        "pred_log_min_glur": log_min,
        "p_hypo_given_draw": p_cond,
        "p_aux_any_hypo": p_aux,
        "p_prod": p_prod,
    }
    return meta, components


def _fit_meta_model(meta: np.ndarray, y: np.ndarray, seed: int) -> _FittedModel:
    y = np.asarray(y).astype(int).ravel()
    if len(y) < 20 or len(np.unique(y)) < 2:
        return _ConstantModel("meta", float(np.clip(y.mean() if len(y) else 0.05, 0.01, 0.5)))
    lo, hi = _quantile_bounds(meta, 0.01, 0.99)
    Z = _clip_matrix(meta, lo, hi)
    pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(**_logreg_kwargs(0.5, "l2", seed, 5000)),
            ),
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe.fit(Z, y)

    def _fn(M, _p=pipe, _lo=lo, _hi=hi):
        return _p.predict_proba(_clip_matrix(M, _lo, _hi))[:, 1]

    clf = pipe.named_steps["clf"]
    info = {
        "meta_weights": [float(v) for v in clf.coef_[0]],
        "meta_intercept": float(clf.intercept_[0]),
    }
    return _FittedModel("meta", "logreg", _fn, info)


def _hurdle_inner_oof(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    aux: Dict[str, np.ndarray],
    seed: int,
    raw_idx: Sequence[int],
    n_inner: int,
) -> np.ndarray:
    n = len(ytr)
    cv = _make_cv(ytr, n_inner, seed)
    meta = np.full((n, len(_META_NAMES)), np.nan)
    mask = np.zeros(n, dtype=bool)
    for tr, va in cv.split(Xtr, ytr):
        if len(tr) < 10:
            continue
        sub_aux = {k: np.asarray(v)[tr] for k, v in aux.items()}
        model = _fit_hurdle(Xtr[tr], ytr[tr], sub_aux, seed, raw_idx)
        m_va, _ = _hurdle_meta_features(model, Xtr[va])
        meta[va] = m_va
        mask[va] = True
    if not mask.all():
        if mask.any():
            med = np.nanmedian(meta[mask], axis=0)
        else:
            med = np.zeros(len(_META_NAMES))
        med = np.where(np.isfinite(med), med, 0.0)
        meta[~mask] = med
    return meta


def run_s1_factorized_hurdle_multitask(bundle, splits, seed: int = 42) -> Dict[str, Any]:
    """Factorised hurdle: P(draw) x P(hypo | draw) + aux-any-hypo meta-stack."""
    data = _prepare_matrices(bundle)
    Xtr_df, Xva_df = data["Xtr"], data["Xva"]
    ytr, yva = data["ytr"], data["yva"]
    n_tr, n_va = data["n_tr"], data["n_va"]
    prior = data["prior"]

    aux_tr = _aux_block(bundle, "train", n_tr, Xtr_df.index)
    aux_va = _aux_block(bundle, "valid", n_va, Xva_df.index)
    floor_tr = _floor_flags(bundle, "train", Xtr_df, n_tr)
    floor_va = _floor_flags(bundle, "valid", Xva_df, n_va)

    folds = _normalize_splits(splits, ytr, seed)
    oof = np.full(n_tr, np.nan)
    oof_mask = np.zeros(n_tr, dtype=bool)
    oof_parts = {
        "p_draw": np.full(n_tr, np.nan),
        "p_hypo_given_draw": np.full(n_tr, np.nan),
        "p_aux_any_hypo": np.full(n_tr, np.nan),
        "pred_log_min_glur": np.full(n_tr, np.nan),
    }
    valid_logits: List[np.ndarray] = []
    fold_meta_weights: List[np.ndarray] = []
    fold_features: List[List[str]] = []
    fold_info: List[Dict[str, Any]] = []

    for tr_idx, va_idx in folds:
        y_fold = ytr[tr_idx]
        sel = _select_features(Xtr_df.iloc[tr_idx], y_fold, K=_HURDLE_K, seed=seed)
        cols = sel["features"]
        if not cols:
            continue
        raw_idx = _raw_glucose_renal_indices(cols, sel["ranked"], k=_N_RAW_META)

        Xf_tr = Xtr_df.iloc[tr_idx][cols].to_numpy(dtype=float)
        Xf_va = Xtr_df.iloc[va_idx][cols].to_numpy(dtype=float)
        aux_fold = {k: np.asarray(v)[tr_idx] for k, v in aux_tr.items()}

        model = _fit_hurdle(Xf_tr, y_fold, aux_fold, seed, raw_idx)
        n_inner = 4 if len(y_fold) >= 600 else 3
        meta_inner = _hurdle_inner_oof(Xf_tr, y_fold, aux_fold, seed, raw_idx, n_inner)
        meta_model = _fit_meta_model(meta_inner, y_fold, seed)

        meta_va, comp_va = _hurdle_meta_features(model, Xf_va)
        oof[va_idx] = _sigmoid(meta_model.predict_logit(meta_va))
        oof_mask[va_idx] = True
        for key in oof_parts:
            oof_parts[key][va_idx] = comp_va[key]

        if n_va:
            Xf_valid = Xva_df[cols].to_numpy(dtype=float)
            meta_valid, _ = _hurdle_meta_features(model, Xf_valid)
            valid_logits.append(meta_model.predict_logit(meta_valid))

        w = meta_model.info.get("meta_weights")
        if w is not None:
            fold_meta_weights.append(np.asarray(w, dtype=float))
        fold_features.append(cols)
        fold_info.append(
            {"K": int(sel["K"]), "core_forced": list(sel["core_forced"]), **model["flags"]}
        )

    valid_logit = (
        np.mean(np.vstack(valid_logits), axis=0) if valid_logits else np.array([])
    )
    valid_raw = _sigmoid(valid_logit) if n_va else np.array([])

    oof_raw = _finalize_prob(oof, n_tr, prior)
    valid_raw = _finalize_prob(valid_raw, n_va, prior)

    oof_prob = np.where(floor_tr, np.maximum(oof_raw, _FLOOR_P), oof_raw)
    valid_prob = np.where(floor_va, np.maximum(valid_raw, _FLOOR_P), valid_raw)
    oof_prob = np.clip(oof_prob, _P_MIN, 1.0 - _P_MIN)
    valid_prob = np.clip(valid_prob, _P_MIN, 1.0 - _P_MIN)

    meta_w = np.vstack(fold_meta_weights) if fold_meta_weights else np.zeros((0, len(_META_NAMES)))
    extra: Dict[str, Any] = {
        "meta_feature_names": list(_META_NAMES),
        "meta_weights_mean": (
            [float(v) for v in meta_w.mean(axis=0)] if len(meta_w) else None
        ),
        "meta_weights_std": (
            [float(v) for v in meta_w.std(axis=0)] if len(meta_w) else None
        ),
        "fold_K": [f["K"] for f in fold_info],
        "fold_flags": fold_info,
        "selected_features": _vote_top_features(fold_features, top=_HURDLE_K),
        "core_forced_last_fold": fold_info[-1]["core_forced"] if fold_info else [],
        "aux_prevalence": {
            "has_glur_72h": _nanmean_or(aux_tr["has_glur_72h"], float("nan")),
            "aux_any_hypo_72h": _nanmean_or(aux_tr["aux_any_hypo_72h"], float("nan")),
            "y_train": float(ytr.mean()) if n_tr else None,
        },
        "submodel_oof_auroc": {
            "p_draw_vs_has_glur_72h": _metric_block(
                np.nan_to_num(aux_tr["has_glur_72h"], nan=0.0).astype(int),
                oof_parts["p_draw"],
            )["auroc"],
            "p_hypo_given_draw": _metric_block(ytr, oof_parts["p_hypo_given_draw"])["auroc"],
            "p_aux_any_hypo": _metric_block(ytr, oof_parts["p_aux_any_hypo"])["auroc"],
        },
        "floor": {
            "rule": "glur_lt4_8h == 1 -> max(p, 0.99)",
            "n_flagged_oof": int(floor_tr.sum()),
            "n_flagged_valid": int(floor_va.sum()),
        },
        "metrics": {
            "oof_raw": _metric_block(ytr, oof_raw),
            "oof_floored": _metric_block(ytr, oof_prob),
            "valid_raw": _metric_block(yva, valid_raw),
            "valid_floored": _metric_block(yva, valid_prob),
        },
        "oof_coverage": float(oof_mask.mean()) if n_tr else 0.0,
    }
    extra = _json_safe(extra)

    notes = (
        "Factorised hurdle: P(72h glucose draw) x P(hypo | draw) x aux-any-hypo, "
        f"nested inner-OOF logit meta-combiner on {_HURDLE_K} fold-selected features; "
        "deterministic 0-8h glur<4 floor (0.99)."
    )
    return {
        "name": "s1_factorized_hurdle_multitask",
        "oof_prob": oof_prob,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": extra,
    }


# ---------------------------------------------------------------------------
# Model 2 — pruned GBDT + LogReg
# ---------------------------------------------------------------------------


def _inner_ensemble_oof(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    n_inner: int,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    n = len(ytr)
    cv = _make_cv(ytr, n_inner, seed)
    store: Dict[str, np.ndarray] = {}
    mask = np.zeros(n, dtype=bool)
    for tr, va in cv.split(Xtr, ytr):
        if len(tr) < 15:
            continue
        models = _fit_base_ensemble(Xtr[tr], ytr[tr], seed)
        for name, model in models.items():
            if name not in store:
                store[name] = np.full(n, np.nan)
            store[name][va] = model.predict_logit(Xtr[va])
        mask[va] = True
    for name in list(store):
        if not np.isfinite(store[name][mask]).any():
            store.pop(name)
    return store, mask


def run_s2_pruned_gbdt_logreg(bundle, splits, seed: int = 42) -> Dict[str, Any]:
    """Consensus-pruned compact ensemble (375 features vs 112 positives)."""
    data = _prepare_matrices(bundle)
    Xtr_df, Xva_df = data["Xtr"], data["Xva"]
    ytr, yva = data["ytr"], data["yva"]
    n_tr, n_va = data["n_tr"], data["n_va"]
    prior = data["prior"]

    floor_tr = _floor_flags(bundle, "train", Xtr_df, n_tr)
    floor_va = _floor_flags(bundle, "valid", Xva_df, n_va)

    folds = _normalize_splits(splits, ytr, seed)
    oof_logit = np.full(n_tr, np.nan)
    oof_mask = np.zeros(n_tr, dtype=bool)
    valid_cal_logits: List[np.ndarray] = []
    fold_features: List[List[str]] = []
    fold_K: List[int] = []
    fold_weights: List[Dict[str, float]] = []
    fold_inner_ll: List[Dict[str, float]] = []
    last_linear: Optional[Dict[str, Any]] = None
    last_tree: Optional[List[float]] = None
    last_cols: List[str] = []

    for tr_idx, va_idx in folds:
        y_fold = ytr[tr_idx]
        sel = _select_features(
            Xtr_df.iloc[tr_idx], y_fold, K=max(_PRUNED_K_CANDIDATES), seed=seed
        )
        ranked = sel["ranked"]
        if not ranked:
            continue

        best: Optional[Dict[str, Any]] = None
        for K in _PRUNED_K_CANDIDATES:
            cols = ranked[: min(K, len(ranked))]
            Xf_tr = Xtr_df.iloc[tr_idx][cols].to_numpy(dtype=float)
            store, mask = _inner_ensemble_oof(Xf_tr, y_fold, seed, n_inner=3)
            if not store:
                continue
            weights = _inverse_logloss_weights(store, y_fold)
            blended = _blend_logits(store, weights, len(y_fold))
            ll = _logloss(y_fold[mask], _sigmoid(blended[mask])) if mask.any() else float("inf")
            if best is None or ll < best["ll"]:
                best = {
                    "K": int(K),
                    "cols": list(cols),
                    "ll": float(ll),
                    "weights": weights,
                    "blended": blended,
                    "store": store,
                    "mask": mask,
                }
        if best is None:
            continue

        cols = best["cols"]
        Xf_tr = Xtr_df.iloc[tr_idx][cols].to_numpy(dtype=float)
        Xf_va = Xtr_df.iloc[va_idx][cols].to_numpy(dtype=float)
        models = _fit_base_ensemble(Xf_tr, y_fold, seed, feature_names=cols)
        weights = _inverse_logloss_weights(
            {k: v for k, v in best["store"].items() if k in models}, y_fold
        )
        for name in models:
            weights.setdefault(name, 0.0)

        a, b = _fit_platt(best["blended"], y_fold, seed)

        va_logits: Dict[str, np.ndarray] = {}
        for name, model in models.items():
            if weights.get(name, 0.0) > 0:
                va_logits[name] = model.predict_logit(Xf_va)
        blended_va = _blend_logits(va_logits, weights, len(va_idx))
        oof_logit[va_idx] = float(a) * blended_va + float(b)
        oof_mask[va_idx] = True

        if n_va:
            Xf_valid = Xva_df[cols].to_numpy(dtype=float)
            valid_parts: Dict[str, np.ndarray] = {}
            for name, model in models.items():
                if weights.get(name, 0.0) > 0:
                    valid_parts[name] = model.predict_logit(Xf_valid)
            blended_valid = _blend_logits(valid_parts, weights, n_va)
            valid_cal_logits.append(float(a) * blended_valid + float(b))

        fold_features.append(cols[:30])
        fold_K.append(int(best["K"]))
        fold_weights.append({k: float(v) for k, v in weights.items()})
        fold_inner_ll.append(
            {
                k: float(_logloss(y_fold[best["mask"]], _sigmoid(v[best["mask"]])))
                for k, v in best["store"].items()
                if best["mask"].any()
            }
        )

        lr_name = min(
            (n for n in ("logreg_c005", "logreg_c02") if n in models),
            key=lambda n: fold_inner_ll[-1].get(n, float("inf")),
            default=None,
        )
        if lr_name is not None and models[lr_name].info.get("coefficients"):
            last_linear = dict(models[lr_name].info)
            last_linear["features"] = list(cols)
        if "extratrees_cal" in models:
            imp = models["extratrees_cal"].info.get("feature_importances")
            if imp:
                last_tree = list(imp)
                last_cols = list(cols)

    valid_logit = (
        np.mean(np.vstack(valid_cal_logits), axis=0) if valid_cal_logits else np.array([])
    )
    valid_raw = _sigmoid(valid_logit) if n_va else np.array([])
    oof_raw = _sigmoid(oof_logit)
    oof_raw = _finalize_prob(oof_raw, n_tr, prior)
    valid_raw = _finalize_prob(valid_raw, n_va, prior)

    oof_prob = np.where(floor_tr, np.maximum(oof_raw, _FLOOR_P), oof_raw)
    valid_prob = np.where(floor_va, np.maximum(valid_raw, _FLOOR_P), valid_raw)
    oof_prob = np.clip(oof_prob, _P_MIN, 1.0 - _P_MIN)
    valid_prob = np.clip(valid_prob, _P_MIN, 1.0 - _P_MIN)

    avg_weights: Dict[str, float] = {}
    for w in fold_weights:
        for k, v in w.items():
            avg_weights[k] = avg_weights.get(k, 0.0) + v / max(len(fold_weights), 1)

    extra: Dict[str, Any] = {
        "selected_K": fold_K,
        "K_candidates": list(_PRUNED_K_CANDIDATES),
        "selected_features_top30": _vote_top_features(fold_features, top=30),
        "blend_weights_mean": avg_weights,
        "inner_logloss_last_fold": fold_inner_ll[-1] if fold_inner_ll else {},
        "linear_weights": last_linear,
        "tree_importances": (
            {"features": last_cols, "importances": last_tree} if last_tree else None
        ),
        "optional_boosters": {"xgboost": _HAS_XGB, "lightgbm": _HAS_LGBM},
        "floor": {
            "rule": "glur_lt4_8h == 1 -> max(p, 0.99)",
            "n_flagged_oof": int(floor_tr.sum()),
            "n_flagged_valid": int(floor_va.sum()),
        },
        "metrics": {
            "oof_raw": _metric_block(ytr, oof_raw),
            "oof_floored": _metric_block(ytr, oof_prob),
            "valid_raw": _metric_block(yva, valid_raw),
            "valid_floored": _metric_block(yva, valid_prob),
        },
        "oof_coverage": float(oof_mask.mean()) if n_tr else 0.0,
    }
    extra = _json_safe(extra)

    notes = (
        "Consensus-pruned compact ensemble (LR C=0.05/0.2 + shallow HGB + calibrated "
        "ExtraTrees, optional XGB/LGBM) over inner-CV-selected K in {25,40}; "
        "logit-space inverse-logloss blend + Platt + 0-8h glur<4 floor."
    )
    return {
        "name": "s2_pruned_gbdt_logreg",
        "oof_prob": oof_prob,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": extra,
    }


# ---------------------------------------------------------------------------
# Model 3 — discrete-time survival hazard
# ---------------------------------------------------------------------------


def _followup(
    aux: Dict[str, np.ndarray], y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Build (event, follow-up time) for the discrete-time hazard model.

    The event of interest is the *target* (``hypo_72h``), not merely "a glucose
    was drawn": ``has_glur_72h`` is a 43%-positive measurement-availability
    flag and would turn the hazard into a phlebotomy model.  ``event_time_hr``
    gives the event time for positives; negatives are right-censored at
    ``censor_time_hr`` (last observation / discharge).
    """
    y = np.asarray(y).astype(int).ravel()
    n = len(y)
    has = np.asarray(aux.get("has_glur_72h", np.full(n, np.nan)), dtype=float)
    ev_time = np.asarray(aux.get("event_time_hr", np.full(n, np.nan)), dtype=float)
    cens = np.asarray(aux.get("censor_time_hr", np.full(n, np.nan)), dtype=float)

    event = y.copy()
    source = "target_y"

    # Degenerate training label (all zeros): fall back to draw availability so
    # the hazard still has something to learn from instead of collapsing.
    if int(event.sum()) < 5 and np.isfinite(has).any() and float(np.nansum(has)) >= 5:
        event = (has >= 0.5).astype(int)
        source = "has_glur_72h_fallback"

    time = np.where(event == 1, ev_time, cens)
    # Positive rows without a recorded event time are placed at the end of the
    # window (they *did* have an event somewhere in 0-72 h); negatives without
    # a censor time are assumed fully observed.
    time = np.where((event == 1) & ~np.isfinite(time), 72.0, time)
    time = np.where(~np.isfinite(time), 72.0, time)

    time = np.clip(time, 0.0, 72.0)
    return event.astype(int), time.astype(float), source


def _fit_hazard_bin(
    Xtr: np.ndarray,
    target: np.ndarray,
    at_risk: np.ndarray,
    seed: int,
    name: str,
) -> Tuple[_FittedModel, Dict[str, Any]]:
    target = np.asarray(target).astype(int).ravel()
    at_risk = np.asarray(at_risk).astype(bool).ravel()
    Xa = np.asarray(Xtr, dtype=float)[at_risk]
    ya = target[at_risk]
    n_a = int(len(ya))
    pos = int(ya.sum()) if n_a else 0

    if n_a < 25 or pos < 3 or (n_a - pos) < 3:
        rate = (pos + 0.5) / (n_a + 1.0) if n_a else 0.01
        return _ConstantModel(name, rate), {
            "at_risk": n_a,
            "events": pos,
            "fallback": True,
            "rate": float(rate),
        }

    model = _BlendModel(
        name,
        [
            _fit_logreg_model(Xa, ya, 0.2, seed, f"{name}_lr"),
            _fit_hgb_classifier_model(Xa, ya, seed, f"{name}_hgb", max_depth=2),
        ],
    )
    return model, {"at_risk": n_a, "events": pos, "fallback": False, "rate": float(ya.mean())}


def _fit_hazards(
    X: np.ndarray,
    ev: np.ndarray,
    tm: np.ndarray,
    seed: int,
) -> Tuple[List[_FittedModel], List[Dict[str, Any]]]:
    """Fit one hazard model per clinical window on a training block."""
    hazards: List[_FittedModel] = []
    stats: List[Dict[str, Any]] = []
    for b, (t0, t1) in enumerate(_SURVIVAL_BINS):
        at_risk = tm >= t0
        if b == len(_SURVIVAL_BINS) - 1:
            in_bin = (ev == 1) & (tm >= t0) & (tm <= t1)
        else:
            in_bin = (ev == 1) & (tm >= t0) & (tm < t1)
        model, info = _fit_hazard_bin(X, in_bin.astype(int), at_risk, seed, f"h{b}")
        hazards.append(model)
        stats.append({**info, "bin": [float(t0), float(t1)]})
    return hazards, stats


def _cif_from_hazards(hazards: Sequence[_FittedModel], X: np.ndarray) -> np.ndarray:
    if X.shape[0] == 0:
        return np.array([], dtype=float)
    h = np.column_stack([m.predict(X) for m in hazards])
    return np.clip(1.0 - np.prod(1.0 - h, axis=1), 1e-5, 1.0 - 1e-5)


def _hazard_inner_oof(
    X: np.ndarray,
    ev: np.ndarray,
    tm: np.ndarray,
    y: np.ndarray,
    seed: int,
    n_inner: int = 3,
) -> np.ndarray:
    """Inner-OOF CIF logits used to fit a fold-local Platt calibration."""
    n = len(y)
    cv = _make_cv(np.asarray(y), n_inner, seed)
    logits = np.full(n, np.nan)
    for tr, va in cv.split(X, np.asarray(y)):
        if len(tr) < 20:
            continue
        hazards, _ = _fit_hazards(X[tr], ev[tr], tm[tr], seed)
        logits[va] = _logit(_cif_from_hazards(hazards, X[va]))
    return logits


def run_s3_discrete_survival_hazard(bundle, splits, seed: int = 42) -> Dict[str, Any]:
    """Discrete-time hazard over [0,8), [8,24), [24,72] h with right censoring."""
    data = _prepare_matrices(bundle)
    Xtr_df, Xva_df = data["Xtr"], data["Xva"]
    ytr, yva = data["ytr"], data["yva"]
    n_tr, n_va = data["n_tr"], data["n_va"]
    prior = data["prior"]

    aux_tr = _aux_block(bundle, "train", n_tr, Xtr_df.index)
    aux_va = _aux_block(bundle, "valid", n_va, Xva_df.index)
    event_tr, time_tr, source_tr = _followup(aux_tr, ytr)
    event_va, time_va, _ = _followup(aux_va, yva)

    floor_tr = _floor_flags(bundle, "train", Xtr_df, n_tr)
    floor_va = _floor_flags(bundle, "valid", Xva_df, n_va)

    folds = _normalize_splits(splits, ytr, seed)
    oof_logit = np.full(n_tr, np.nan)
    oof_mask = np.zeros(n_tr, dtype=bool)
    valid_logits: List[np.ndarray] = []
    valid_hazards: List[np.ndarray] = []
    fold_features: List[List[str]] = []
    bin_stats_last: List[Dict[str, Any]] = []
    bin_rates: List[float] = []
    platt_per_fold: List[Dict[str, float]] = []

    for tr_idx, va_idx in folds:
        y_fold = ytr[tr_idx]
        sel = _select_features(Xtr_df.iloc[tr_idx], y_fold, K=_SURVIVAL_K, seed=seed)
        cols = sel["features"]
        if not cols:
            continue

        Xf_tr = Xtr_df.iloc[tr_idx][cols].to_numpy(dtype=float)
        Xf_va = Xtr_df.iloc[va_idx][cols].to_numpy(dtype=float)

        ev = event_tr[tr_idx]
        tm = time_tr[tr_idx]

        # Fold-local Platt on inner-OOF CIF logits (no row sees its own label).
        inner = _hazard_inner_oof(Xf_tr, ev, tm, y_fold, seed, n_inner=3)
        a, b = _fit_platt(inner, y_fold, seed)

        hazards, stats_fold = _fit_hazards(Xf_tr, ev, tm, seed)
        cif_va = _cif_from_hazards(hazards, Xf_va)
        oof_logit[va_idx] = float(a) * _logit(cif_va) + float(b)
        oof_mask[va_idx] = True

        if n_va:
            Xf_valid = Xva_df[cols].to_numpy(dtype=float)
            h_v = np.column_stack([m.predict(Xf_valid) for m in hazards])
            cif_v = np.clip(1.0 - np.prod(1.0 - h_v, axis=1), 1e-5, 1.0 - 1e-5)
            valid_logits.append(float(a) * _logit(cif_v) + float(b))
            valid_hazards.append(h_v)

        fold_features.append(cols)
        bin_stats_last = stats_fold
        bin_rates = [float(s["rate"]) for s in stats_fold]
        platt_per_fold.append({"a": float(a), "b": float(b)})

    oof_raw = _finalize_prob(_sigmoid(oof_logit), n_tr, prior)

    if n_va and valid_logits:
        valid_raw = _sigmoid(np.mean(np.vstack(valid_logits), axis=0))
    else:
        valid_raw = np.full(n_va, prior)
    valid_raw = _finalize_prob(valid_raw, n_va, prior)

    oof_prob = np.where(floor_tr, np.maximum(oof_raw, _FLOOR_P), oof_raw)
    valid_prob = np.where(floor_va, np.maximum(valid_raw, _FLOOR_P), valid_raw)
    oof_prob = np.clip(oof_prob, _P_MIN, 1.0 - _P_MIN)
    valid_prob = np.clip(valid_prob, _P_MIN, 1.0 - _P_MIN)

    if valid_hazards:
        h_valid = np.mean(np.stack(valid_hazards), axis=0)
    else:
        h_valid = np.zeros((n_va, len(_SURVIVAL_BINS)))
    peak = np.argmax(h_valid, axis=1) if n_va else np.array([], dtype=int)

    platt_a = [p["a"] for p in platt_per_fold]
    platt_b = [p["b"] for p in platt_per_fold]

    extra: Dict[str, Any] = {
        "bin_edges_hr": [[float(t0), float(t1)] for t0, t1 in _SURVIVAL_BINS],
        "bin_event_rates": bin_rates,
        "bin_stats_last_fold": bin_stats_last,
        "hazards_valid": {
            "h0": [float(v) for v in h_valid[:, 0]] if n_va else [],
            "h1": [float(v) for v in h_valid[:, 1]] if n_va else [],
            "h2": [float(v) for v in h_valid[:, 2]] if n_va else [],
        },
        "peak_bin_valid": [int(v) for v in peak],
        "platt": {
            "per_fold": platt_per_fold,
            "mean_a": float(np.mean(platt_a)) if platt_a else 1.0,
            "mean_b": float(np.mean(platt_b)) if platt_b else 0.0,
        },
        "time_source": source_tr,
        "valid_event_count": int(np.asarray(event_va).sum()) if n_va else 0,
        "valid_censored_count": int(n_va - np.asarray(event_va).sum()) if n_va else 0,
        "valid_median_followup_hr": (
            float(np.median(time_va)) if n_va else None
        ),
        "selected_features": _vote_top_features(fold_features, top=_SURVIVAL_K),
        "floor": {
            "rule": "glur_lt4_8h == 1 -> max(p, 0.99)",
            "n_flagged_oof": int(floor_tr.sum()),
            "n_flagged_valid": int(floor_va.sum()),
        },
        "metrics": {
            "oof_raw": _metric_block(ytr, oof_raw),
            "oof_floored": _metric_block(ytr, oof_prob),
            "valid_raw": _metric_block(yva, valid_raw),
            "valid_floored": _metric_block(yva, valid_prob),
        },
        "oof_coverage": float(oof_mask.mean()) if n_tr else 0.0,
    }
    extra = _json_safe(extra)

    notes = (
        "Discrete-time survival hazard over [0,8)/[8,24)/[24,72] h with exact "
        "at-risk sets from event/censor times; per-bin LR+HGB hazards, "
        "CIF = 1 - prod(1 - h_b), Platt on OOF logits, 0-8h glur<4 floor."
    )
    return {
        "name": "s3_discrete_survival_hazard",
        "oof_prob": oof_prob,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": extra,
    }


# ---------------------------------------------------------------------------
# Model 4 — compact Stage-2-export-ready LogReg
# ---------------------------------------------------------------------------

_COMPACT_SPECS: Tuple[Tuple[str, Tuple[str, ...], int], ...] = (
    ("glucose_min", (r"glur_min_8h", r"glpoc_min_8h", r"gluc_any_min_8h", r"glucose.*min"), 1),
    ("glucose_last", (r"glur_last_8h", r"glpoc_last_8h", r"gluc_any_last_8h", r"glucose.*last"), 1),
    ("glucose_count", (r"glur_count_8h", r"glpoc_count_8h", r"gluc_any_count_8h", r"glucose.*count"), 1),
    ("glucose_any_min", (r"gluc_any_min_8h",), 1),
    ("baseline_glucose", (r"baser_.*gluc", r"basep_.*gluc", r"baseline.*gluc"), 1),
    ("urea", (r"lab_urea_last_8h", r"lab_urea", r"(^|_)urea($|_)"), 1),
    ("creatinine", (r"lab_cr_last_8h", r"lab_cr_", r"(^|_)creat"), 1),
    ("egfr", (r"egfr_ckd_epi", r"egfr"), 1),
    ("albumin", (r"lab_alb_last_8h", r"lab_alb", r"albumin"), 1),
    ("calcium", (r"lab_ca_last_8h", r"lab_ca_", r"(^|_)calcium"), 1),
    ("ck", (r"lab_ck_last_8h", r"lab_ck_", r"(^|_)ck($|_)", r"creatine_kinase"), 1),
    ("insulin_count", (r"insulin_admin_count_8h", r"insulin.*count"), 1),
    ("last_insulin_hour", (r"last_insulin_hour",), 1),
    ("diet_npo", (r"npo", r"diet"), 1),
    ("age", (r"^demo_age$", r"^age$", r"(^|_)age($|_)"), 1),
    ("sex", (r"^demo_sex$", r"(^|_)sex($|_)"), 1),
    ("pulse", (r"vital_spulse_last_8h", r"(^|_)pulse($|_)"), 1),
    ("spo2", (r"vital_so2saturation_last_8h", r"so2", r"spo2"), 1),
)


def _resolve_compact_features(
    columns: Sequence[str],
) -> Tuple[List[str], Dict[str, List[str]], List[str]]:
    lower = {c: str(c).lower() for c in columns}
    chosen: List[str] = []
    groups: Dict[str, List[str]] = {}
    dropped: List[str] = []
    used: set = set()
    for group, patterns, max_cols in _COMPACT_SPECS:
        found: List[str] = []
        for pat in patterns:
            try:
                rx = re.compile(pat)
            except re.error:  # pragma: no cover - defensive
                continue
            for c in columns:
                if c in used or c in found:
                    continue
                if rx.search(lower[c]):
                    found.append(c)
                    if len(found) >= max_cols:
                        break
            if len(found) >= max_cols:
                break
        if found:
            groups[group] = found
            chosen.extend(found)
            used.update(found)
        else:
            dropped.append(group)
    if len(chosen) > _COMPACT_MAX_FEATURES:
        chosen = chosen[:_COMPACT_MAX_FEATURES]
        groups = {g: [c for c in cs if c in chosen] for g, cs in groups.items()}
        groups = {g: cs for g, cs in groups.items() if cs}
    return chosen, groups, dropped


def _logreg_inner_oof(
    X: np.ndarray,
    y: np.ndarray,
    C: float,
    seed: int,
    n_inner: int = 3,
) -> np.ndarray:
    """Inner-OOF logits for a single LogReg configuration (fold-local)."""
    y = np.asarray(y).astype(int).ravel()
    n = len(y)
    logits = np.full(n, np.nan)
    if n < 20 or len(np.unique(y)) < 2:
        return logits
    cv = _make_cv(y, n_inner, seed)
    for tr, va in cv.split(X, y):
        if len(tr) < 10 or len(np.unique(y[tr])) < 2:
            continue
        model = _fit_logreg_model(X[tr], y[tr], C, seed, "inner_logreg")
        logits[va] = model.predict_logit(X[va])
    return logits


def _tune_C(
    Xtr: np.ndarray,
    ytr: np.ndarray,
    seed: int,
    candidates: Sequence[float] = (0.05, 0.2, 1.0),
) -> Tuple[float, Dict[str, float]]:
    ytr = np.asarray(ytr).astype(int).ravel()
    scores: Dict[str, float] = {}
    if len(ytr) < 30 or len(np.unique(ytr)) < 2:
        return float(candidates[0]), scores
    cv = _make_cv(ytr, 3, seed)
    best_C = float(candidates[0])
    best_ll = float("inf")
    for C in candidates:
        oof = np.full(len(ytr), np.nan)
        for tr, va in cv.split(Xtr, ytr):
            if len(tr) < 10 or len(np.unique(ytr[tr])) < 2:
                continue
            model = _fit_logreg_model(Xtr[tr], ytr[tr], C, seed, f"C{C}")
            oof[va] = model.predict(Xtr[va])
        m = np.isfinite(oof)
        if m.sum() < 10:
            continue
        ll = _logloss(ytr[m], oof[m])
        scores[str(C)] = float(ll)
        if np.isfinite(ll) and ll < best_ll:
            best_ll = ll
            best_C = float(C)
    return best_C, scores


def run_s2b_compact_stage2_logreg(bundle, splits, seed: int = 42) -> Dict[str, Any]:
    """Ultra-interpretable calibrated L2 LogReg + portable Stage-2 JSON artifact."""
    data = _prepare_matrices(bundle)
    Xtr_df, Xva_df = data["Xtr"], data["Xva"]
    ytr, yva = data["ytr"], data["yva"]
    n_tr, n_va = data["n_tr"], data["n_va"]
    prior = data["prior"]

    floor_tr = _floor_flags(bundle, "train", Xtr_df, n_tr)
    floor_va = _floor_flags(bundle, "valid", Xva_df, n_va)

    cols, groups, dropped = _resolve_compact_features(list(Xtr_df.columns))
    fallback_used = False
    if len(cols) < 5:
        sel = _select_features(Xtr_df, ytr, K=15, seed=seed)
        cols = sel["features"]
        groups = {"fallback": list(cols)}
        fallback_used = True

    folds = _normalize_splits(splits, ytr, seed)
    oof_logit = np.full(n_tr, np.nan)
    oof_logit_cal = np.full(n_tr, np.nan)
    oof_mask = np.zeros(n_tr, dtype=bool)
    valid_logits: List[np.ndarray] = []
    fold_C: List[float] = []
    fold_scores: List[Dict[str, float]] = []
    platt_per_fold: List[Dict[str, float]] = []

    for tr_idx, va_idx in folds:
        y_fold = ytr[tr_idx]
        Xf_tr = Xtr_df.iloc[tr_idx][cols].to_numpy(dtype=float)
        Xf_va = Xtr_df.iloc[va_idx][cols].to_numpy(dtype=float)
        C, scores = _tune_C(Xf_tr, y_fold, seed)

        # Fold-local Platt on inner-OOF logits (strictly nested).
        inner = _logreg_inner_oof(Xf_tr, y_fold, C, seed, n_inner=3)
        a_f, b_f = _fit_platt(inner, y_fold, seed)

        model = _fit_logreg_model(
            Xf_tr, y_fold, C, seed, "compact_logreg", feature_names=cols
        )
        z_va = model.predict_logit(Xf_va)
        oof_logit[va_idx] = z_va
        oof_logit_cal[va_idx] = float(a_f) * z_va + float(b_f)
        oof_mask[va_idx] = True
        if n_va:
            z_v = model.predict_logit(Xva_df[cols].to_numpy(dtype=float))
            valid_logits.append(float(a_f) * z_v + float(b_f))
        fold_C.append(float(C))
        fold_scores.append(scores)
        platt_per_fold.append({"a": float(a_f), "b": float(b_f)})

    # Deployment calibration: fit once on all OOF logits (no row's own label
    # was used to produce its OOF logit, so this is not self-calibration).
    a, b = _fit_platt(oof_logit, ytr, seed)
    oof_raw = _finalize_prob(_sigmoid(oof_logit_cal), n_tr, prior)

    if n_va and valid_logits:
        valid_raw = _sigmoid(np.mean(np.vstack(valid_logits), axis=0))
    else:
        valid_raw = np.full(n_va, prior)
    valid_raw = _finalize_prob(valid_raw, n_va, prior)

    oof_prob = np.where(floor_tr, np.maximum(oof_raw, _FLOOR_P), oof_raw)
    valid_prob = np.where(floor_va, np.maximum(valid_raw, _FLOOR_P), valid_raw)
    oof_prob = np.clip(oof_prob, _P_MIN, 1.0 - _P_MIN)
    valid_prob = np.clip(valid_prob, _P_MIN, 1.0 - _P_MIN)

    # --- Deployable full-train artifact -------------------------------
    Xfull = Xtr_df[cols].to_numpy(dtype=float)
    C_full, full_scores = _tune_C(Xfull, ytr, seed)
    final = _fit_logreg_model(Xfull, ytr, C_full, seed, "compact_logreg_final", feature_names=cols)
    info = final.info

    threshold = 0.5
    y_arr = np.asarray(ytr).astype(int)
    # The floor already forces flagged rows positive, so choosing the operating
    # point on those rows would collapse to "only floor cases are positive".
    eval_mask = ~floor_tr if bool(np.asarray(floor_tr).any()) else np.ones(n_tr, dtype=bool)
    if eval_mask.sum() >= 30 and len(np.unique(y_arr[eval_mask])) > 1:
        yy = y_arr[eval_mask]
        pp = np.asarray(oof_prob, dtype=float)[eval_mask]
        min_pos = max(3, int(0.01 * len(pp)))
        best_j = -1.0
        for t in np.unique(np.round(pp, 3)):
            if t < 0.02 or t > 0.98:
                continue
            pred = pp >= t
            if int(pred.sum()) < min_pos:
                continue
            tp = float((pred & (yy == 1)).sum())
            fn = float((~pred & (yy == 1)).sum())
            tn = float((~pred & (yy == 0)).sum())
            fp = float((pred & (yy == 0)).sum())
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            j = sens + spec - 1.0
            if j > best_j:
                best_j = j
                threshold = float(t)

    artifact = {
        "model_type": "calibrated_l2_logistic_regression",
        "target": "hypo_72h",
        "units": "Canadian SI (mmol/L, umol/L, g/L, %, mmHg, bpm)",
        "features": list(cols),
        "impute_medians": info["impute_medians"],
        "scaler_means": info["scaler_means"],
        "scaler_scales": info["scaler_scales"],
        "coefficients": info["coefficients"],
        "intercept": info["intercept"],
        "threshold": float(threshold),
        "platt": {"a": float(a), "b": float(b)},
        "winsor_bounds": [
            [float(lo), float(hi)]
            for lo, hi in zip(info["winsor_lo"], info["winsor_hi"])
        ],
        "preprocessing_order": [
            "clip_to_winsor_bounds",
            "impute_with_medians",
            "standardize_with_means_scales",
            "linear_logit",
            "sigmoid",
            "platt_scale",
            "floor_if_glur_lt4_8h",
        ],
        "floor": {"rule": "glur_lt4_8h == 1 -> max(p, 0.99)"},
        "C": float(C_full),
        "feature_groups": groups,
    }

    extra: Dict[str, Any] = {
        "n_features": len(cols),
        "feature_groups": groups,
        "dropped_groups": dropped,
        "fallback_features_used": fallback_used,
        "fold_C": fold_C,
        "full_train_C": float(C_full),
        "inner_C_scores": fold_scores,
        "full_train_C_scores": full_scores,
        "portable_json_artifact": artifact,
        "platt": {
            "per_fold": platt_per_fold,
            "global": {"a": float(a), "b": float(b)},
        },
        "floor": {
            "rule": "glur_lt4_8h == 1 -> max(p, 0.99)",
            "n_flagged_oof": int(floor_tr.sum()),
            "n_flagged_valid": int(floor_va.sum()),
        },
        "metrics": {
            "oof_raw": _metric_block(ytr, oof_raw),
            "oof_floored": _metric_block(ytr, oof_prob),
            "valid_raw": _metric_block(yva, valid_raw),
            "valid_floored": _metric_block(yva, valid_prob),
        },
        "oof_coverage": float(oof_mask.mean()) if n_tr else 0.0,
    }
    extra = _json_safe(extra)

    notes = (
        f"Stage-2-ready compact L2 LogReg on {len(cols)} clinically interpretable "
        "SI features (winsorize -> median impute -> standardize -> Platt); "
        "exports a portable JSON weight artifact."
    )
    return {
        "name": "s2b_compact_stage2_logreg",
        "oof_prob": oof_prob,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": extra,
    }


# ---------------------------------------------------------------------------
# Registry for the arena runner
# ---------------------------------------------------------------------------

MODELS: Dict[str, Any] = {
    "s1_factorized_hurdle_multitask": run_s1_factorized_hurdle_multitask,
    "s2_pruned_gbdt_logreg": run_s2_pruned_gbdt_logreg,
    "s3_discrete_survival_hazard": run_s3_discrete_survival_hazard,
    "s2b_compact_stage2_logreg": run_s2b_compact_stage2_logreg,
}
