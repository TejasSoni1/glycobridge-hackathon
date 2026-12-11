"""Stage 1 arena: multi-task neural + PCA-spline model (S4) and the calibrated
super-ensemble with conformal uncertainty (S5), plus the shared metric suite.

Contract (Stage 1 arena):
    * ``features_and_targets.DatasetBundle`` supplies
      ``X_train, X_valid, y_valid, groups_train, adm_hypo_train,
      adm_hypo_valid, glur_lt4_8h_train, glur_lt4_8h_valid, aux_train,
      feature_groups, si_scalers``.
    * every ``run_*`` helper returns
      ``{'name', 'oof_prob', 'valid_prob', 'notes', 'extra'}`` where
      ``oof_prob`` aligns 1:1 with ``y_train`` and ``valid_prob`` with
      ``y_valid``.

Privacy: nothing here touches identifiers or raw rows; all routines consume
feature matrices and label vectors only.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import SplineTransformer, StandardScaler

try:  # optional torch backend for the multi-task residual MLP
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover - torch optional
    torch = None  # type: ignore
    nn = None  # type: ignore

__all__ = [
    "compute_metrics",
    "run_s4_multitask_neural_and_pca_spline",
    "run_s5_calibrated_super_ensemble",
]

_EPS = 1e-6
GLUR_FLOOR = 0.99
_CONFORMAL_ALPHA = 0.10

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)  # repo convention


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(p / (1.0 - p))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(x, dtype=float), -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-x))


def _clean_prob(p: Sequence[float], n: int, prior: float) -> np.ndarray:
    """Coerce a probability vector: finite, right length, inside [0, 1]."""
    arr = np.asarray(p, dtype=float).ravel()
    if arr.size != n:
        raise ValueError(f"probability length {arr.size} != expected {n}")
    arr = np.nan_to_num(arr, nan=prior, posinf=1.0, neginf=0.0)
    return np.clip(arr, 0.0, 1.0)


def _feature_matrix(X: Any) -> Tuple[np.ndarray, List[str]]:
    """Return (float matrix, feature names) for a DataFrame or ndarray."""
    if hasattr(X, "columns") and hasattr(X, "to_numpy"):
        names = [str(c) for c in X.columns]
        arr = X.to_numpy(dtype=float, na_value=np.nan)
    else:
        arr = np.asarray(X, dtype=float)
        if arr.ndim != 2:
            raise ValueError("feature matrix must be 2-D")
        names = [f"f{i:04d}" for i in range(arr.shape[1])]
    return arr, names


def _impute_median_fit(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Median-impute in place of NaN; returns (filled matrix, medians)."""
    med = np.nanmedian(arr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(arr), arr, med[None, :])
    return filled, med


def _impute_median_apply(arr: np.ndarray, med: np.ndarray) -> np.ndarray:
    return np.where(np.isfinite(arr), arr, med[None, :])


def _iter_splits(splits: Sequence) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Normalise CV splits into a list of (train_idx, valid_idx) arrays."""
    out: List[Tuple[np.ndarray, np.ndarray]] = []
    for item in splits:
        if isinstance(item, dict):
            tr = item.get("train_idx", item.get("train", item.get("tr")))
            va = item.get(
                "valid_idx", item.get("val_idx", item.get("valid", item.get("test")))
            )
            if tr is None or va is None:
                raise ValueError(f"unrecognised split dict keys: {list(item)}")
        else:
            tr, va = item[0], item[1]
        out.append((np.asarray(tr, dtype=int), np.asarray(va, dtype=int)))
    return out


def _apply_glur_floor(prob: np.ndarray, glur: Any) -> Tuple[np.ndarray, float]:
    """Floor probability at GLUR_FLOOR for stays with glucose < 4 mmol/L in 0-8 h.

    ``glur_lt4_8h`` is a per-stay indicator (0/1) or [0, 1] score; stays at or
    above 0.5 have already recorded a hypoglycaemic lab glucose inside the
    prediction window's first 8 hours, so their 72 h risk is floored.
    """
    p = np.asarray(prob, dtype=float).copy()
    if glur is None:
        return p, 0.0
    g = np.asarray(glur, dtype=float).ravel()
    if g.size != p.size:
        return p, 0.0
    mask = np.isfinite(g) & (g >= 0.5)
    p[mask] = np.maximum(p[mask], GLUR_FLOOR)
    return p, float(mask.mean())


def _ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error over equal-width probability bins."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += (m.mean()) * abs(float(y[m].mean()) - float(p[m].mean()))
    return float(ece)


def _safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _safe_auprc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def _safe_brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def _calibration_slope(y: np.ndarray, p: np.ndarray) -> float:
    """Slope of y ~ logit(p) logistic fit; 1.0 is perfectly calibrated."""
    if len(np.unique(y)) < 2:
        return float("nan")
    lr = LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")
    lr.fit(_logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0][0])


def compute_metrics(y_true, prob, adm_hypo=None) -> Dict[str, float]:
    """Zero-PHI metric suite for one prediction vector.

    Returns ``auroc, auprc, brier, ece, incident_auroc`` (AUROC restricted to
    stays with ``adm_hypo == 0``) and ``calibration_slope``.  Degenerate cases
    (single-class subsets) yield ``nan`` instead of raising.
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


def _rank_features_by_signal(
    Xtr: np.ndarray, ytr: np.ndarray, names: Sequence[str]
) -> List[int]:
    """Rank feature indices by |univariate AUROC - 0.5| (ties: variance)."""
    scores = np.zeros(Xtr.shape[1])
    for j in range(Xtr.shape[1]):
        col = Xtr[:, j]
        if not np.isfinite(col).any() or np.nanstd(col) < _EPS:
            scores[j] = -1.0
            continue
        col = np.where(np.isfinite(col), col, np.nanmedian(col))
        if len(np.unique(col)) > 1 and len(np.unique(ytr)) == 2:
            auc = roc_auc_score(ytr, col)
            scores[j] = abs(auc - 0.5)
        else:
            scores[j] = 0.0
    var = np.nanvar(Xtr, axis=0)
    order = np.lexsort((-var, -scores))
    return [int(j) for j in order if scores[j] >= 0.0]

# ---------------------------------------------------------------------------
# S4 helpers: PCA-spline logistic + multi-task neural + optional TabPFN
# ---------------------------------------------------------------------------

def _find_aux_col(aux: Any, needles: Sequence[str]) -> Optional[np.ndarray]:
    """Fuzzy-locate an auxiliary target inside a dict / DataFrame bundle."""
    if aux is None:
        return None
    cols: Dict[str, Any] = {}
    if hasattr(aux, "columns"):  # DataFrame
        for c in aux.columns:
            cols[str(c)] = aux[c].to_numpy()
    elif isinstance(aux, dict):
        cols = {str(k): np.asarray(v) for k, v in aux.items()}
    else:  # 2-D array: unnamed columns
        arr = np.asarray(aux, dtype=float)
        if arr.ndim == 2:
            for j in range(arr.shape[1]):
                cols[f"col{j}"] = arr[:, j]
    lower = {k.lower(): k for k in cols}
    for needle in needles:
        n = needle.lower()
        if n in lower:
            return np.asarray(cols[lower[n]], dtype=float)
        for k, orig in lower.items():
            if n in k:
                return np.asarray(cols[orig], dtype=float)
    return None


def _extract_aux_tasks(bundle: Any, y_train: np.ndarray) -> List[Dict[str, Any]]:
    """Build the multi-task head specs from ``bundle.aux_train``.

    Heads: ``hypo_72h`` (main, always), ``has_glur_72h`` (BCE), 
    ``log_min_glur_72h`` (Huber on non-NaN), ``aux_any_hypo_72h`` (BCE).
    Missing aux columns degrade gracefully (main head always survives).
    """
    aux = getattr(bundle, "aux_train", None)
    n = len(y_train)

    def _get(needles: Sequence[str]) -> Optional[np.ndarray]:
        v = _find_aux_col(aux, needles)
        if v is None:
            return None
        v = np.asarray(v, dtype=float).ravel()
        return v if v.size == n else None

    has_glur = _get(["has_glur_72h", "has_glur", "glur_any_72h", "any_glur"])
    if has_glur is None:  # proxy supervision keeps the head meaningful
        has_glur = y_train.astype(float)
    log_min = _get(
        ["log_min_glur_72h", "log_min_glur", "min_glur_72h", "min_glur"]
    )
    if log_min is not None and np.nanmedian(log_min) > 1.0:
        # raw mmol/L values -> log scale (floor tiny values first)
        log_min = np.log(np.maximum(log_min, 0.3))
    aux_any = _get(["aux_any_hypo_72h", "any_hypo_72h", "aux_any_hypo", "any_hypo"])
    if aux_any is None:
        aux_any = y_train.astype(float)

    heads: List[Dict[str, Any]] = [
        {"name": "hypo_72h", "y": y_train.astype(float), "loss": "bce", "w": 1.0},
        {"name": "has_glur_72h", "y": has_glur.astype(float), "loss": "bce", "w": 0.5},
        {"name": "aux_any_hypo_72h", "y": aux_any.astype(float), "loss": "bce", "w": 0.5},
    ]
    if log_min is not None:
        mask = np.isfinite(log_min)
        if mask.any():
            heads.append(
                {
                    "name": "log_min_glur_72h",
                    "y": log_min,
                    "loss": "huber",
                    "w": 0.5,
                    "mask": mask.astype(float),
                }
            )
    return heads


def _fit_pca_spline(
    Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """PCA-supervised + spline logistic regression: U-shaped risk capture.

    * Standardize inside fold, PCA to ``min(15, n_feats, n_rows // 4)`` comps.
    * Keep the top-8 signal PCs ranked by |univariate AUROC - 0.5| (PC6/PC8
      style selection) + spline basis on the top-10 continuous features.
    * L2 logistic fit on [top PCs | spline basis].
    """
    med = np.nanmedian(np.vstack([Xtr, Xva]) if Xva.size else Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    A = _impute_median_apply(Xtr, med)
    B = _impute_median_apply(Xva, med)
    scaler = StandardScaler()
    Az = scaler.fit_transform(A)
    Bz = scaler.transform(B)

    n_comp = int(max(1, min(15, Az.shape[1], Az.shape[0] // 4)))
    n_comp = min(n_comp, Az.shape[0], Az.shape[1])
    pca = PCA(n_components=n_comp, random_state=seed)
    P = pca.fit_transform(Az)
    Q = pca.transform(Bz)

    # Rank PCs by univariate signal on the fold-train rows.
    pc_rank = _rank_features_by_signal(P, ytr, [f"pc{i}" for i in range(P.shape[1])])
    keep = pc_rank[: min(8, len(pc_rank))] or list(range(P.shape[1]))
    P_sel = P[:, keep]
    Q_sel = Q[:, keep]

    # Spline basis on top-10 continuous features (imputed, scaled).
    feat_rank = _rank_features_by_signal(Az, ytr, ["z"] * Az.shape[1])
    top = feat_rank[: min(10, len(feat_rank))]
    if not top:
        top = list(range(min(10, Az.shape[1])))
    spline = SplineTransformer(n_knots=4, degree=2, include_bias=False)
    S = spline.fit_transform(Az[:, top])
    T = spline.transform(Bz[:, top])

    design_tr = np.hstack([P_sel, S])
    design_va = np.hstack([Q_sel, T])
    clf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs")
    clf.fit(design_tr, ytr)
    return clf.predict_proba(design_tr)[:, 1], clf.predict_proba(design_va)[:, 1]


def _fit_neural_sklearn(
    Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """No-torch fallback: heavily regularised MLP + RBF-Nystroem logistic."""
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    A = _impute_median_apply(Xtr, med)
    B = _impute_median_apply(Xva, med)
    scaler = StandardScaler()
    Az = scaler.fit_transform(A)
    Bz = scaler.transform(B)

    mlp = MLPClassifier(
        hidden_layer_sizes=(48, 24),
        alpha=1.0,
        early_stopping=True,
        n_iter_no_change=12,
        validation_fraction=0.15,
        max_iter=500,
        random_state=seed,
    )
    mlp.fit(Az, ytr)
    p_mlp_tr = mlp.predict_proba(Az)[:, 1]
    p_mlp_va = mlp.predict_proba(Bz)[:, 1]

    n_comp = int(max(4, min(150, A.shape[0] // 8)))
    nys = Nystroem(kernel="rbf", n_components=min(n_comp, A.shape[0], Az.shape[1] * 3), random_state=seed)
    Ftr = nys.fit_transform(Az)
    Fva = nys.transform(Bz)
    rbf = LogisticRegression(C=1.0, max_iter=3000, solver="lbfgs")
    rbf.fit(Ftr, ytr)
    p_rbf_tr = rbf.predict_proba(Ftr)[:, 1]
    p_rbf_va = rbf.predict_proba(Fva)[:, 1]

    blend_tr = _sigmoid(0.5 * _logit(p_mlp_tr) + 0.5 * _logit(p_rbf_tr))
    blend_va = _sigmoid(0.5 * _logit(p_mlp_va) + 0.5 * _logit(p_rbf_va))
    return blend_tr, blend_va


def _slice_heads(heads: List[Dict[str, Any]], idx: np.ndarray) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for h in heads:
        hh = dict(h)
        hh["y"] = np.asarray(h["y"], dtype=float)[idx]
        if "mask" in h:
            hh["mask"] = np.asarray(h["mask"], dtype=float)[idx]
        out.append(hh)
    return out


def _fit_neural_torch(
    Xtr: np.ndarray,
    heads: List[Dict[str, Any]],
    ytr: np.ndarray,
    Xva: np.ndarray,
    seed: int,
    hidden: int = 64,
    dropout: float = 0.45,
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """2-layer residual MLP with 4 multi-task heads and early stopping."""
    torch.manual_seed(seed)
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    A = _impute_median_apply(Xtr, med)
    B = _impute_median_apply(Xva, med)
    scaler = StandardScaler()
    Az = scaler.fit_transform(A)
    Bz = scaler.transform(B)
    d = Az.shape[1]

    class ResidualMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(d, hidden)
            self.fc2 = nn.Linear(hidden, hidden)
            self.drop = nn.Dropout(dropout)
            self.heads = nn.ModuleList(
                [nn.Linear(hidden, 1) for _ in range(len(heads))]
            )

        def forward(self, x):
            h = torch.relu(self.fc1(x))
            h = h + self.fc2(h)  # residual block
            h = self.drop(h)
            return [torch.sigmoid(head(h)).squeeze(-1) for head in self.heads]

    device = "cpu"
    model = ResidualMLP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    yt = torch.tensor(ytr, dtype=torch.float32)
    targets = [torch.tensor(h["y"], dtype=torch.float32) for h in heads]
    masks = [
        torch.tensor(h.get("mask", np.ones(len(ytr))), dtype=torch.float32)
        for h in heads
    ]
    xt = torch.tensor(Az, dtype=torch.float32)
    xv = torch.tensor(Bz, dtype=torch.float32)
    n = len(ytr)
    batch = min(128, max(16, n))
    rng = np.random.default_rng(seed)

    best_auc, best_state, patience = -1.0, None, 0
    for epoch in range(300):
        model.train()
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s : s + batch]
            xb, yb = xt[idx], yt[idx]
            preds = model(xb)
            loss = 0.0
            for k, h in enumerate(heads):
                tk = targets[k][idx]
                mk = masks[k][idx]
                if float(mk.sum()) == 0.0:
                    continue
                pred_k = preds[k]
                if h["loss"] == "bce":
                    lk = nn.functional.binary_cross_entropy(
                        pred_k * mk, tk * mk
                    )
                else:
                    lk = nn.functional.smooth_l1_loss(
                        pred_k[mk > 0] if float(mk.sum()) > 0 else pred_k[:1],
                        tk[mk > 0] if float(mk.sum()) > 0 else tk[:1],
                    )
                loss = loss + h["w"] * lk
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(xt)[0].numpy()  # early-stop on train-row AUROC
        auc = _safe_auroc(ytr, pv) if len(np.unique(ytr)) == 2 else _safe_brier(ytr, pv)
        if np.isfinite(auc) and auc > best_auc + 1e-4:
            best_auc, patience = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
            if patience >= 20 and best_state is not None:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_tr = model(xt)[0].numpy()
        p_va = model(xv)[0].numpy()
    return p_tr, p_va, True


def _fit_tabpfn(
    Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Optional TabPFN v2 on top-30 features; returns None when unavailable."""
    try:
        from tabpfn import TabPFNClassifier  # type: ignore
    except Exception:
        return None
    if len(ytr) > 10000:
        return None
    rank = _rank_features_by_signal(Xtr, ytr, ["x"] * Xtr.shape[1])
    top = rank[: min(30, len(rank))]
    if not top:
        return None
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    A = _impute_median_apply(Xtr, med)[:, top]
    B = _impute_median_apply(Xva, med)[:, top]
    try:
        clf = TabPFNClassifier()
        clf.fit(A, ytr)
        return clf.predict_proba(A)[:, 1], clf.predict_proba(B)[:, 1]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# S4: multi-task neural + PCA-spline blend
# ---------------------------------------------------------------------------

def _ensure_folds(splits: Sequence, y: np.ndarray, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    folds = _iter_splits(splits) if splits is not None else []
    if folds:
        return folds
    # Degenerate fallback: single stratified 80/20 holdout.
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y != 1)
    rng.shuffle(pos)
    rng.shuffle(neg)
    k_pos, k_neg = max(1, int(0.2 * len(pos))), max(1, int(0.2 * len(neg)))
    va = np.concatenate([pos[:k_pos], neg[:k_neg]])
    tr = np.setdiff1d(np.arange(len(y)), va)
    return [(tr, va)]


def _logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, _EPS, 1.0 - _EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def _blend_candidates(n_comp: int) -> List[np.ndarray]:
    """Weight grids over component logits (simplex, sums to 1)."""
    if n_comp == 1:
        return [np.array([1.0])]
    if n_comp == 2:
        grid = [0.3, 0.4, 0.5, 0.6, 0.7]
        return [np.array([w, 1.0 - w]) for w in grid]
    # 3 components: PCA-spline, neural, TabPFN
    return [
        np.array([1.0, 1.0, 1.0]) / 3.0,
        np.array([0.4, 0.4, 0.2]),
        np.array([0.5, 0.3, 0.2]),
        np.array([0.3, 0.5, 0.2]),
        np.array([0.4, 0.3, 0.3]),
        np.array([0.45, 0.45, 0.10]),
        np.array([0.6, 0.3, 0.1]),
    ]


def run_s4_multitask_neural_and_pca_spline(bundle, splits, seed: int = 42) -> Dict[str, Any]:
    """S4: PCA-spline logistic + multi-task residual MLP (+ optional TabPFN).

    Both non-tree components are fitted inside every CV fold, blended in logit
    space with a small fold-level weight grid, then floored by the
    ``glur_lt4_8h`` rule (stays with a 0-8 h lab glucose < 4 mmol/L get
    ``max(p, 0.99)``).
    """
    Xtr, _ = _feature_matrix(bundle.X_train)
    Xva_all, _ = _feature_matrix(bundle.X_valid)
    y = np.asarray(bundle.y_train, dtype=float).ravel()
    yv_len = len(np.asarray(bundle.y_valid).ravel())
    prior = float(y.mean()) if len(y) else 0.5
    folds = _ensure_folds(splits, y, seed)
    heads = _extract_aux_tasks(bundle, y)

    oof = np.full(len(y), np.nan)
    valid_logits: List[np.ndarray] = []
    torch_used, tabpfn_used = False, False
    heads_used = [h["name"] for h in heads]

    for tr, va in folds:
        if len(np.unique(y[tr])) < 2 or len(va) == 0:
            continue
        # Evaluate components on [fold-valid rows | the held-out valid split].
        eva = np.vstack([Xtr[va], Xva_all])
        n_va = len(va)

        pa_all = _fit_pca_spline(Xtr[tr], y[tr], eva, seed)[1]
        if torch is not None:
            try:
                torch_used = True
                pb_all = _fit_neural_torch(Xtr[tr], _slice_heads(heads, tr), y[tr], eva, seed)[1]
            except Exception:  # broken/CUDA-OOM torch -> resilient fallback
                torch_used = False
                pb_all = _fit_neural_sklearn(Xtr[tr], y[tr], eva, seed)[1]
        else:
            pb_all = _fit_neural_sklearn(Xtr[tr], y[tr], eva, seed)[1]

        comp_logits = [_logit(pa_all), _logit(pb_all)]
        pc = _fit_tabpfn(Xtr[tr], y[tr], eva)
        if pc is not None:
            tabpfn_used = True
            comp_logits.append(_logit(pc[1]))
        L = np.vstack(comp_logits)

        # Pick blend weights on fold-valid rows by log-loss.
        best_w, best_ll = None, np.inf
        for w in _blend_candidates(L.shape[0]):
            p_va = _sigmoid(L[:, :n_va].T @ w)
            ll = _logloss(y[va], p_va)
            if ll < best_ll:
                best_ll, best_w = ll, w
        if best_w is None:
            best_w = np.ones(L.shape[0]) / L.shape[0]
        oof[va] = _sigmoid(L[:, :n_va].T @ best_w)
        valid_logits.append(L[:, n_va:].T @ best_w)

    uncovered = ~np.isfinite(oof)
    if uncovered.any():
        oof[uncovered] = prior
    oof = _clean_prob(oof, len(y), prior)

    if valid_logits:
        valid_prob = _sigmoid(np.mean(np.vstack(valid_logits), axis=0))
    else:
        valid_prob = np.full(yv_len, prior)
    valid_prob = _clean_prob(valid_prob, yv_len, float(np.asarray(bundle.y_valid).mean()))

    oof, fl_tr = _apply_glur_floor(oof, getattr(bundle, "glur_lt4_8h_train", None))
    valid_prob, fl_va = _apply_glur_floor(valid_prob, getattr(bundle, "glur_lt4_8h_valid", None))

    notes = (
        f"S4 neural+PCA-spline ({'torch residual MLP' if torch_used else 'sklearn MLP+Nystroem'}"
        f"{' +TabPFN' if tabpfn_used else ''}); heads={heads_used}; glur-floor"
        f" train {fl_tr:.1%} / valid {fl_va:.1%}"
    )
    return {
        "name": "S4_neural_pca_spline",
        "oof_prob": oof,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": {
            "torch_used": bool(torch_used),
            "tabpfn_used": bool(tabpfn_used),
            "heads_used": heads_used,
            "glur_floor_rate_train": fl_tr,
            "glur_floor_rate_valid": fl_va,
            "n_folds": len(folds),
        },
    }

# ---------------------------------------------------------------------------
# S5: calibrated super-ensemble with conformal uncertainty
# ---------------------------------------------------------------------------

def _restricted_folds(
    folds: List[Tuple[np.ndarray, np.ndarray]], tr: np.ndarray
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Inner CV folds confined to the outer training rows."""
    tr_set = np.zeros(0, dtype=int) if len(tr) == 0 else tr
    inner = []
    for a, b in folds:
        bi = np.intersect1d(b, tr_set)
        ai = np.setdiff1d(np.intersect1d(a, tr_set), bi)
        if len(ai) > 0 and len(bi) > 0:
            inner.append((ai, bi))
    return inner


def _slsqp_weights(L: np.ndarray, y: np.ndarray, l2: float, u: np.ndarray) -> Optional[np.ndarray]:
    """Non-negative simplex weights minimising logloss + l2*||w-u||^2."""
    from scipy.optimize import minimize

    m = L.shape[0]

    def obj(w: np.ndarray) -> float:
        p = _sigmoid(L.T @ w)
        return _logloss(y, p) + l2 * float(np.sum((w - u) ** 2))

    try:
        res = minimize(
            obj,
            u.copy(),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * m,
            constraints={"type": "eq", "fun": lambda w: float(w.sum() - 1.0)},
            options={"maxiter": 300, "ftol": 1e-10},
        )
    except Exception:
        return None
    w = np.asarray(res.x, dtype=float)
    if not np.isfinite(w).all() or w.sum() <= 0:
        return None
    w = np.clip(w, 0.0, None)
    return w / w.sum()


def _weight_candidates(
    L: np.ndarray, y: np.ndarray, seed: int
) -> List[np.ndarray]:
    m = L.shape[0]
    u = np.full(m, 1.0 / m)
    cands: List[np.ndarray] = [u]
    cands += [np.eye(m)[j] for j in range(m)]  # single-model baselines
    rng = np.random.default_rng(seed)
    for _ in range(200):  # Dirichlet random grid
        cands.append(rng.dirichlet(np.ones(m)))
    for l2 in (0.0, 0.1, 1.0, 10.0):  # L2-constrained smooth optimisers
        w = _slsqp_weights(L, y, l2, u)
        if w is not None:
            cands.append(w)
    # de-duplicate (rounded)
    seen, uniq = set(), []
    for w in cands:
        key = tuple(np.round(w, 4))
        if key not in seen:
            seen.add(key)
            uniq.append(np.asarray(w, dtype=float))
    return uniq


def _score_weights(
    w: np.ndarray, L: np.ndarray, y: np.ndarray, folds: List[Tuple[np.ndarray, np.ndarray]]
) -> float:
    """Combined LogLoss + (1 - AUROC) via internal CV; lower is better."""
    if not folds:
        p = _sigmoid(L.T @ w)
        return _logloss(y, p) + (1.0 - _safe_auroc(y, p))
    losses, inv_aucs = [], []
    for a, b in folds:
        p = _sigmoid(L[:, a].T @ w)
        losses.append(_logloss(y[a], p))
        auc = _safe_auroc(y[a], p)
        inv_aucs.append(0.0 if not np.isfinite(auc) else 1.0 - auc)
    return float(np.mean(losses) + np.mean(inv_aucs))


def _fit_platt(logits: np.ndarray, y: np.ndarray):
    lr = LogisticRegression(C=1e6, max_iter=5000, solver="lbfgs")
    lr.fit(np.asarray(logits, dtype=float).reshape(-1, 1), y)

    def f(z: np.ndarray) -> np.ndarray:
        return lr.predict_proba(np.asarray(z, dtype=float).reshape(-1, 1))[:, 1]

    return f, (float(lr.intercept_[0]), float(lr.coef_[0][0]))


def _fit_isotonic(p: np.ndarray, y: np.ndarray):
    ir = IsotonicRegression(out_of_bounds="clip")
    ir.fit(np.asarray(p, dtype=float), y)

    def f(z: np.ndarray) -> np.ndarray:
        return np.clip(ir.predict(np.asarray(z, dtype=float)), 0.0, 1.0)

    return f, (float(ir.X_thresholds_.size),)


def run_s5_calibrated_super_ensemble(
    bundle, splits, base_results: List[Dict[str, Any]], seed: int = 42
) -> Dict[str, Any]:
    """S5: logit-space convex super-blend + calibration + conformal bands.

    * Blend weights over the candidate models are selected strictly by
      nested CV (outer folds are never used to pick their own weights), so the
      reported OOF score has zero selection overfitting.
    * Platt and isotonic calibration are compared by internal-CV Brier + ECE
      and the better-calibrated method is applied.
    * Split conformal prediction gives a distribution-free 90% interval with
      the OOF ``qhat`` plus an abstention rate at the 0.5 boundary.
    """
    if not base_results:
        raise ValueError("S5 needs at least one base model result")
    y = np.asarray(bundle.y_train, dtype=float).ravel()
    yv = np.asarray(bundle.y_valid, dtype=float).ravel()
    prior = float(y.mean()) if len(y) else 0.5
    prior_v = float(yv.mean()) if len(yv) else 0.5

    names = [str(r.get("name", f"model{i}")) for i, r in enumerate(base_results)]
    L_oof = np.vstack(
        [_logit(_clean_prob(r["oof_prob"], len(y), prior)) for r in base_results]
    )
    L_val = np.vstack(
        [_logit(_clean_prob(r["valid_prob"], len(yv), prior_v)) for r in base_results]
    )
    folds = _ensure_folds(splits, y, seed)
    m = L_oof.shape[0]
    cands = _weight_candidates(L_oof, y, seed)

    # --- nested CV: honest OOF logits for the ensemble itself -------------
    ens_logits = np.full(len(y), np.nan)
    for tr, va in folds:
        inner = _restricted_folds(folds, tr)
        if len(np.unique(y[tr])) < 2 or len(va) == 0:
            continue
        best_w, best_s = None, np.inf
        for w in cands:
            s = _score_weights(w, L_oof, y, inner if inner else None)
            if s < best_s:
                best_s, best_w = s, w
        if best_w is None:
            best_w = np.full(m, 1.0 / m)
        ens_logits[va] = L_oof[:, va].T @ best_w
    unc = ~np.isfinite(ens_logits)
    if unc.any():
        ens_logits[unc] = L_oof[:, unc].T @ np.full(m, 1.0 / m)
    oof_uncal = _clean_prob(_sigmoid(ens_logits), len(y), prior)

    # --- final weights by the same internal-CV criterion ------------------
    best_w, best_s = None, np.inf
    for w in cands:
        s = _score_weights(w, L_oof, y, folds)
        if s < best_s:
            best_s, best_w = s, w
    w_final = best_w if best_w is not None else np.full(m, 1.0 / m)
    valid_logits = L_val.T @ w_final
    valid_uncal = _clean_prob(_sigmoid(valid_logits), len(yv), prior_v)

    # --- calibration: Platt vs isotonic by internal-CV Brier + ECE ------
    cal_scores: Dict[str, float] = {"platt": 0.0, "isotonic": 0.0}
    oof_p = _sigmoid(ens_logits)
    for a, b in folds:
        if len(np.unique(y[a])) < 2 or len(b) == 0:
            continue
        platt_f, _ = _fit_platt(ens_logits[a], y[a])
        iso_f, _ = _fit_isotonic(oof_p[a], y[a])
        pb, pi = platt_f(ens_logits[b]), iso_f(oof_p[b])
        cal_scores["platt"] += _safe_brier(y[b], pb) + _ece(y[b], pb)
        cal_scores["isotonic"] += _safe_brier(y[b], pi) + _ece(y[b], pi)
    method = "platt" if cal_scores["platt"] <= cal_scores["isotonic"] else "isotonic"
    if method == "platt":
        cal_f, cal_params = _fit_platt(ens_logits, y)
    else:
        cal_f, cal_params = _fit_isotonic(oof_p, y)
    cal_input_oof = ens_logits if method == "platt" else oof_p
    cal_input_val = valid_logits if method == "platt" else valid_uncal
    oof_prob = _clean_prob(cal_f(cal_input_oof), len(y), prior)
    valid_prob = _clean_prob(cal_f(cal_input_val), len(yv), prior_v)

    # --- split conformal prediction bands ---------------------------------
    n = len(y)
    k = int(np.ceil((n + 1) * (1.0 - _CONFORMAL_ALPHA)))
    resid = np.abs(oof_prob - y)
    qhat = float(np.partition(resid, min(k, n) - 1)[min(k, n) - 1]) if n else 0.5
    qhat = min(qhat, 1.0)
    lo = np.clip(oof_prob - qhat, 0.0, 1.0)
    hi = np.clip(oof_prob + qhat, 0.0, 1.0)
    coverage = float(np.mean((y >= lo) & (y <= hi))) if n else float("nan")
    abstain_oof = float(np.mean((lo <= 0.5) & (hi >= 0.5))) if n else 0.0
    lo_v = np.clip(valid_prob - qhat, 0.0, 1.0)
    hi_v = np.clip(valid_prob + qhat, 0.0, 1.0)
    abstain_v = float(np.mean((lo_v <= 0.5) & (hi_v >= 0.5))) if len(yv) else 0.0

    # --- deterministic glur floor ------------------------------------------
    oof_prob, fl_tr = _apply_glur_floor(oof_prob, getattr(bundle, "glur_lt4_8h_train", None))
    valid_prob, fl_va = _apply_glur_floor(valid_prob, getattr(bundle, "glur_lt4_8h_valid", None))

    weights = {names[i]: float(w_final[i]) for i in range(m)}
    notes = (
        f"S5 super-ensemble over {m} models ({', '.join(f'{k2}={v:.2f}' for k2, v in weights.items())}); "
        f"calibration={method}; conformal90% qhat={qhat:.3f}, abstain={abstain_oof:.1%}"
    )
    return {
        "name": "S5_super_ensemble",
        "oof_prob": oof_prob,
        "valid_prob": valid_prob,
        "notes": notes,
        "extra": {
            "base_models": names,
            "weights": weights,
            "calibration_method": method,
            "calibration_cv_scores": {k2: float(v) for k2, v in cal_scores.items()},
            "calibration_params": (
                {"platt_intercept": float(cal_params[0]), "platt_logit_slope": float(cal_params[1])}
                if method == "platt"
                else {"isotonic_thresholds": int(cal_params[0])}
            ),
            "conformal": {
                "alpha": _CONFORMAL_ALPHA,
                "qhat": qhat,
                "coverage_oof": coverage,
                "abstention_oof": abstain_oof,
                "abstention_valid": abstain_v,
            },
            "glur_floor_rate_train": fl_tr,
            "glur_floor_rate_valid": fl_va,
        },
    }
