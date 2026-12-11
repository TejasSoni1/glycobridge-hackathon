"""Stage 1 Modeling Arena — feature engineering and target assembly (Track 1).

Builds the leakage-safe :class:`DatasetBundle` consumed by every Stage 1
candidate model (S1 hurdle, S2 pruned ensemble, S2b compact LogReg, S3
discrete-time survival, S4 neural, S5 super-ensemble) from the HDN cohort
tables (``cohort/{train,valid}``) and raw GCS tables
(``raw-data/{train,valid}``).

Privacy (zero-PHI)
------------------
* Never reads ``test/``.
* Never prints ``ENCOUNTER_NUM``, ``PATIENT_DK``, raw rows, or
  single-patient min/max values — only aggregate counts.
* Identifiers never enter the feature matrices.

Leakage safety
--------------
* Every ``X`` feature is computed strictly inside ``0 <= time < 8.0`` h
  (medication admins ``0 <= admin_time < 8.0``, orders ``start_time < 8.0``).
* Only the *training* split exposes 0-72 h auxiliary supervision
  (``aux_train``); validation rows never see beyond 8 h.
* Drift variables are dropped automatically (forced set + train/valid
  presence-ratio audit), and Canadian SI hard bounds clean impossible
  artifacts to NaN without dropping stays.

Only stdlib + numpy + pandas + scipy + scikit-learn are required.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

try:  # scikit-learn >= 1.0
    from sklearn.model_selection import StratifiedGroupKFold as SGKF  # type: ignore
except Exception:  # pragma: no cover - very old sklearn
    SGKF = None  # type: ignore[assignment]

__all__ = ["DatasetBundle", "make_cv_splits", "load_stage1_bundle"]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

WINDOW_HOURS = 8.0
AUX_WINDOW_HOURS = 72.0
EPS = 1e-9

GLUCOSE_VARS: Tuple[str, ...] = ("lab_glpoc", "lab_glur")

CORE_LABS: Tuple[str, ...] = (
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

VITALS: Tuple[str, ...] = (
    "vital_spulse",
    "vital_sbpsystolic",
    "vital_sbpdiastolic",
    "vital_srespirations",
    "vital_so2saturation",
    "vital_stemperature",
)

# Clinically grounded hard bounds for Canadian SI units; impossible artifacts
# become NaN, never a dropped stay (verified pattern from
# hdn_diabetes_analysis.py).
SI_HARD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "lab_glpoc": (0.10, 50.0),
    "lab_glur": (0.10, 80.0),
    "lab_cr": (10.0, 2500.0),
    "lab_na": (90.0, 200.0),
    "lab_k": (1.0, 10.0),
    "lab_cl": (50.0, 150.0),
    "lab_co2": (2.0, 60.0),
    "lab_agap": (0.0, 80.0),
    "lab_urea": (0.30, 150.0),
    "lab_alb": (5.0, 70.0),
    "lab_hgb": (20.0, 250.0),
    "lab_hct": (0.05, 0.75),
    "lab_plt": (1.0, 2000.0),
    "lab_iwbcr": (0.01, 30.0),
    "lab_rdw": (5.0, 50.0),
    "lab_hba1": (0.01, 0.30),
    "lab_tni": (0.0, 100.0),
    "lab_mg": (0.10, 10.0),
    "lab_ca": (0.30, 5.0),
    "lab_po4": (0.05, 10.0),
    "lab_ast": (0.0, 50000.0),
    "lab_alt": (0.0, 50000.0),
    "lab_tbil": (0.0, 2000.0),
    "lab_alp": (0.0, 10000.0),
    "lab_vlact": (0.10, 40.0),
    "vital_spulse": (10.0, 300.0),
    "vital_sbpsystolic": (20.0, 300.0),
    "vital_sbpdiastolic": (5.0, 200.0),
    "vital_srespirations": (1.0, 80.0),
    "vital_so2saturation": (20.0, 100.0),
    "vital_stemperature": (20.0, 45.0),
}

# Raw variables that must never enter the model.  ``diabetic_spocglucresult``
# exists in train but not valid (pure drift); ``lab_hba1`` / ``lab_igab`` are
# known-drifting baseline assays.
FORCE_DROP_VARS: Set[str] = {
    "diabetic_spocglucresult",
    "lab_hba1",
    "lab_igab",
}

_ID_COLUMNS: Set[str] = {"ENCOUNTER_NUM", "PATIENT_DK", "ENCOUNTER_NUM_x", "index"}

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
try:
    warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)
except Exception:  # pragma: no cover - older pandas
    pass
# ---------------------------------------------------------------------------
# Small utilities (verified patterns from hdn_diabetes_analysis.py)
# ---------------------------------------------------------------------------


def log(msg: str = "") -> None:
    print(msg, flush=True)


def _norm_id(series: pd.Series) -> pd.Series:
    """Normalise encounter/patient identifiers to strings without .0 suffixes."""
    s = series.astype("string").str.strip()
    s = s.str.replace(r"\.0+$", "", regex=True)
    return s.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA})


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lstrip("\ufeff") for c in df.columns]
    return df


def read_table(path: Path) -> Optional[pd.DataFrame]:
    """Read a cohort CSV safely, normalising IDs and column names."""
    if not Path(path).exists():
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


def _sex_to_numeric(s: pd.Series) -> pd.Series:
    """Map sex to 0/1 with 1=male, 0=female.  Numeric input is preserved."""
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().mean() >= 0.8:
        return num
    txt = s.astype("string").str.strip().str.upper()
    return txt.map({"M": 1.0, "MALE": 1.0, "1": 1.0, "F": 0.0, "FEMALE": 0.0, "0": 0.0})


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


# ---------------------------------------------------------------------------
# Chunked 0-8 h numeric reader (streamed, presence-aware)
# ---------------------------------------------------------------------------


def _read_numeric_chunks(
    path: Path,
    wanted_vars: Set[str],
    presence: Dict[str, Set[str]],
) -> Optional[pd.DataFrame]:
    """Stream a long numeric table in 500k-row chunks, keeping 0-8 h rows.

    Presence sets are accumulated for *all* variables so the train/valid
    drift audit can compare unique-stay coverage; only ``wanted_vars`` rows
    are kept in memory for feature engineering.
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
            & (chunk["time"] >= 0.0)
            & (chunk["time"] < WINDOW_HOURS)
        ]
        if chunk.empty:
            continue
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
        return pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    return pd.concat(kept, ignore_index=True)


# ---------------------------------------------------------------------------
# SI outlier cleaning (hard bounds; artifacts -> NaN, never drop stays)
# ---------------------------------------------------------------------------


def clean_numeric_events(
    events: Optional[pd.DataFrame],
    source: str,
) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
    """Apply hard SI bounds and SBP<=DBP checks to long 0-8 h events."""
    empty = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    if events is None or events.empty:
        return empty, []

    df = events.copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df["numeric_value"] = pd.to_numeric(df["numeric_value"], errors="coerce")
    df = df[
        df["time"].notna()
        & (df["time"] >= 0.0)
        & (df["time"] < WINDOW_HOURS)
        & df["numeric_value"].notna()
    ].copy()

    # HbA1c may arrive as a percentage (e.g. 7.2) instead of a proportion.
    hba_mask = (df["variable"] == "lab_hba1") & (df["numeric_value"] > 1.0)
    df.loc[hba_mask, "numeric_value"] = df.loc[hba_mask, "numeric_value"] / 100.0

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
        audit.append(
            {
                "split": source.split(":")[0],
                "source": source,
                "variable": var,
                "rule": f"hard_bounds[{lo:g},{hi:g}]",
                "n_total": n_total,
                "n_removed": int((m & bad).sum()),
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
                df["ENCOUNTER_NUM"].astype(str) + "|" + df["time"].round(6).astype(str)
            )
            mask = (df["variable"] == "vital_sbpsystolic") & df["_key"].isin(bad_keys)
            df.loc[mask, "numeric_value"] = np.nan
            df = df.drop(columns=["_key"])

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
                v = v.where(~rescale, v / 100.0)
            bad = v.notna() & ((v < lo) | (v > hi))
            if int(v.notna().sum()) > 0:
                audit.append(
                    {
                        "split": source.split(":")[0],
                        "source": source,
                        "variable": c,
                        "rule": f"hard_bounds[{lo:g},{hi:g}]",
                        "n_total": int(v.notna().sum()),
                        "n_removed": int(bad.sum()),
                    }
                )
            out[c] = v.where(~bad, np.nan)

        # Wide SBP <= DBP check.
        if "vital_sbpsystolic" in out.columns and "vital_sbpdiastolic" in out.columns:
            sbp = pd.to_numeric(out["vital_sbpsystolic"], errors="coerce")
            dbp = pd.to_numeric(out["vital_sbpdiastolic"], errors="coerce")
            looks_si = (
                sbp.dropna().empty
                or dbp.dropna().empty
                or (sbp.max() > 1.0 and dbp.max() > 1.0)
            )
            bad = looks_si & sbp.notna() & dbp.notna() & (sbp <= dbp)
            if int(bad.sum()):
                out.loc[bad, "vital_sbpsystolic"] = np.nan
    return out, audit
# ---------------------------------------------------------------------------
# Cohort / raw table loading
# ---------------------------------------------------------------------------

SPLITS: Tuple[str, ...] = ("train", "valid")
COHORT_TABLES: Tuple[str, ...] = (
    "labels",
    "encounters",
    "demographics",
    "baseline",
    "medications",
)


def load_cohort_split(cohort_dir: Path, split: str) -> Dict[str, pd.DataFrame]:
    """Read one cohort split's CSV tables (train/valid only, never test/)."""
    base = Path(cohort_dir) / split
    files = {
        "labels": "labels.csv",
        "encounters": "encounters.csv",
        "demographics": "demographics.csv",
        "baseline": "baseline.csv",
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


def _wanted_vars() -> Set[str]:
    """Raw numeric variables worth keeping in memory for 0-8 h features."""
    return (
        set(GLUCOSE_VARS)
        | set(CORE_LABS)
        | set(VITALS)
        | set(SI_HARD_BOUNDS)
        | {"lab_neut", "lab_lymph", "lab_wbc", "lab_alb"}
    )


def load_raw_split(
    raw_dir: Path,
    split: str,
    presence: Dict[str, Set[str]],
) -> Dict[str, Optional[pd.DataFrame]]:
    """Load one raw split (0-8 h events only) + wide raw tables."""
    base = Path(raw_dir) / split
    wanted = _wanted_vars()
    return {
        "numeric": _read_numeric_chunks(
            base / f"{split}_numeric_variables.csv", wanted, presence
        ),
        "baseline_values": read_table(base / f"{split}_baseline_values.csv"),
        "medication_admin": read_table(base / f"{split}_medication_admin.csv"),
        "clinical_orders": read_table(base / f"{split}_clinical_orders.csv"),
    }


# ---------------------------------------------------------------------------
# Presence drift audit
# ---------------------------------------------------------------------------


def _baseline_presence(
    tables_by_split: Dict[str, Dict[str, pd.DataFrame]],
    key: str,
    presence: Dict[str, Dict[str, int]],
    n_by_split: Dict[str, int],
) -> None:
    """Count non-null baseline columns per split (namespaced by table)."""
    for split in SPLITS:
        df = tables_by_split.get(split, {}).get(key)
        if df is None or df.empty:
            continue
        for c in df.columns:
            if c in ("ENCOUNTER_NUM", "PATIENT_DK"):
                continue
            cnt = int(pd.to_numeric(df[c], errors="coerce").notna().sum())
            presence[split][f"{key}:{c}"] = cnt
    _ = n_by_split


def compute_drift_drops(
    presence_by_split: Dict[str, Dict[str, Any]],
    n_by_split: Dict[str, int],
) -> Set[str]:
    """Variables to drop: forced drift vars + train/valid presence drift.

    A raw variable is dropped when its valid/train presence ratio exceeds 3x
    or falls below 1/3, or when valid support collapses below a minimum count
    while train support is real (``>= 20`` stays).  The minimum valid count
    scales down on tiny synthetic fixtures (train < 300 stays) so miniature
    test cohorts are not over-pruned.
    """
    drops: Set[str] = set(FORCE_DROP_VARS)
    n_train = max(int(n_by_split.get("train", 0)), 1)
    n_valid = max(int(n_by_split.get("valid", 0)), 1)
    tiny = n_train < 300
    min_valid = 5 if not tiny else max(2, int(round(0.05 * n_valid)))
    min_train_support = 20

    train_p = presence_by_split.get("train", {})
    valid_p = presence_by_split.get("valid", {})
    all_vars = set(train_p) | set(valid_p)
    for var in all_vars:
        tr = int(train_p.get(var, 0))
        va = int(valid_p.get(var, 0))
        if tr == 0 and va == 0:
            continue
        if tr >= min_train_support:
            tr_rate = tr / n_train
            va_rate = va / n_valid
            ratio = (va_rate + EPS) / (tr_rate + EPS)
            if ratio > 3.0 or ratio < (1.0 / 3.0) or va < min_valid:
                drops.add(var)
        elif va >= min_train_support and tr < min_valid:
            # Barely in train but common in valid: same drift, mirrored.
            drops.add(var)
    return drops


# ---------------------------------------------------------------------------
# Baseline scale detection (adapted, verified pattern)
# ---------------------------------------------------------------------------


def detect_baseline_scale(df: Optional[pd.DataFrame]) -> str:
    """Decide whether a baseline table is SI units or already [0, 1] scaled."""
    if df is None or df.empty:
        return "unknown"
    cols = [c for c in df.columns if c not in {"ENCOUNTER_NUM", "PATIENT_DK"}]
    if not cols:
        return "unknown"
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
        return "unknown"
    flat = np.concatenate(flat_parts)
    frac_0_1 = float(np.mean((flat >= 0) & (flat <= 1)))
    frac_cols = n_p99_le_1 / n_cols
    if frac_cols >= 0.90 or frac_0_1 >= 0.98:
        return "normalized"
    return "si"
# ---------------------------------------------------------------------------
# 0-8 h trajectory blocks (glucose / labs / vitals)
# ---------------------------------------------------------------------------

GLUCOSE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("lab_glur", "glur"),
    ("lab_glpoc", "glpoc"),
)

# Stats emitted per glucose series (prefix -> prefix_<stat>_8h).
_GLUCOSE_STATS = (
    "min", "max", "last", "first", "mean", "std", "gap", "cv", "slope",
    "exp_weighted_last", "time_of_min_hr", "count",
)


def _exp_weighted_last(times: np.ndarray, vals: np.ndarray) -> float:
    """Exponentially weighted last value (half-life ~ 3 h), NaN if empty."""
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


def glucose_block(
    events: pd.DataFrame,
    ids: pd.Series,
    variables: Sequence[str],
    prefix: str,
) -> pd.DataFrame:
    """Rich 0-8 h trajectory summary for one glucose variable set."""
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    for stat in _GLUCOSE_STATS:
        out[f"{prefix}_{stat}_8h"] = np.nan

    sub = events[events["variable"].isin(list(variables))].copy()
    sub = sub.dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])
    sub = sub.sort_values(["ENCOUNTER_NUM", "time"], kind="stable")

    if sub.empty:
        out[f"{prefix}_count_8h"] = 0.0
        out[f"has_{prefix}_8h"] = 0.0
        return out

    g = sub.groupby("ENCOUNTER_NUM", sort=False)
    out[f"{prefix}_min_8h"] = g["numeric_value"].min()
    out[f"{prefix}_max_8h"] = g["numeric_value"].max()
    out[f"{prefix}_last_8h"] = g["numeric_value"].last()
    out[f"{prefix}_first_8h"] = g["numeric_value"].first()
    out[f"{prefix}_mean_8h"] = g["numeric_value"].mean()
    out[f"{prefix}_std_8h"] = g["numeric_value"].std()
    out[f"{prefix}_count_8h"] = g["numeric_value"].count()
    out[f"{prefix}_gap_8h"] = out[f"{prefix}_max_8h"] - out[f"{prefix}_min_8h"]
    out[f"{prefix}_cv_8h"] = _safe_div(
        out[f"{prefix}_std_8h"], out[f"{prefix}_mean_8h"]
    )
    out[f"{prefix}_delta_last_minus_first_8h"] = (
        out[f"{prefix}_last_8h"] - out[f"{prefix}_first_8h"]
    )

    # Vectorised per-stay OLS slope of value on time.
    with np.errstate(invalid="ignore", divide="ignore"):
        mt = g["time"].mean()
        mv = g["numeric_value"].mean()
        sub["_dt"] = sub["time"] - sub["ENCOUNTER_NUM"].map(mt)
        sub["_dv"] = sub["numeric_value"] - sub["ENCOUNTER_NUM"].map(mv)
        num = (sub["_dt"] * sub["_dv"]).groupby(sub["ENCOUNTER_NUM"]).sum()
        den = (sub["_dt"] ** 2).groupby(sub["ENCOUNTER_NUM"]).sum()
        out[f"{prefix}_slope_8h"] = num / den.replace(0, np.nan)

    # Exponentially weighted last value + hour of the in-window minimum.
    out[f"{prefix}_exp_weighted_last_8h"] = g.apply(
        lambda d: _exp_weighted_last(d["time"].to_numpy(), d["numeric_value"].to_numpy())
    )
    out[f"{prefix}_time_of_min_hr_8h"] = g.apply(
        lambda d: float(d.loc[d["numeric_value"].idxmin(), "time"])
    )

    out[f"{prefix}_count_8h"] = out[f"{prefix}_count_8h"].fillna(0.0)
    out[f"has_{prefix}_8h"] = (out[f"{prefix}_count_8h"] > 0).astype(float)
    return out


def glucose_cross_block(
    events: pd.DataFrame, ids: pd.Series
) -> pd.DataFrame:
    """Threshold flags + combined-series stats that cross glur/glpoc."""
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
                    (vsub["numeric_value"] < thr)
                    .groupby(vsub["ENCOUNTER_NUM"])
                    .max()
                    .astype(float)
                    .reindex(ids)
                    .fillna(0.0)
                )

    any_min = sub.groupby("ENCOUNTER_NUM")["numeric_value"].min().reindex(ids)
    out["gluc_any_below_4_8h"] = _flag_from_condition(any_min < 4.0, any_min.notna())
    out["gluc_any_below_5_8h"] = _flag_from_condition(any_min < 5.0, any_min.notna())
    out["gluc_any_below_6_8h"] = _flag_from_condition(any_min < 6.0, any_min.notna())

    hours_last = sub.groupby("ENCOUNTER_NUM")["time"].max().reindex(ids)
    out["hours_since_last_gluc_8h"] = WINDOW_HOURS - hours_last
    return out


def _ts_block(
    events: pd.DataFrame,
    ids: pd.Series,
    var: str,
    stats: Sequence[str],
) -> pd.DataFrame:
    """Generic per-stay 0-8 h summary for one raw variable."""
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    for stat in stats:
        out[f"{var}_{stat}_8h"] = np.nan
    out[f"{var}_count_8h"] = 0.0
    sub = events[events["variable"] == var].dropna(
        subset=["ENCOUNTER_NUM", "time", "numeric_value"]
    )
    sub = sub.sort_values(["ENCOUNTER_NUM", "time"], kind="stable")
    if not sub.empty:
        g = sub.groupby("ENCOUNTER_NUM", sort=False)
        for stat in stats:
            out[f"{var}_{stat}_8h"] = getattr(g["numeric_value"], stat)()
        out[f"{var}_count_8h"] = g["numeric_value"].count()
    out[f"{var}_missing_8h"] = (out[f"{var}_count_8h"] == 0).astype(float)
    return out


def lab_block(events: pd.DataFrame, ids: pd.Series, var: str) -> pd.DataFrame:
    return _ts_block(events, ids, var, ("last", "min", "max", "mean", "std"))


def vital_block(events: pd.DataFrame, ids: pd.Series, var: str) -> pd.DataFrame:
    return _ts_block(events, ids, var, ("last", "min", "max", "std"))
# ---------------------------------------------------------------------------
# Medication administration (insulin <-> glucose temporal coupling)
# ---------------------------------------------------------------------------


def medication_admin_block(
    df: Optional[pd.DataFrame], ids: pd.Series
) -> pd.DataFrame:
    """0-8 h insulin/antidiabetic admins + glucose-coupling features.

    AHFS codes are digit-stripped (``68:20.08`` -> ``682008``); ``682008``
    is insulin and ``6820`` the antidiabetic class.  All glucose pairings use
    the same cleaned 0-8 h event table, so they are known at scoring time.
    """
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    out["insulin_admin_count_8h"] = 0.0
    out["antidiab_admin_count_8h"] = 0.0
    out["first_insulin_hour_8h"] = np.nan
    out["last_insulin_hour_8h"] = np.nan
    out["hours_since_last_insulin"] = np.nan
    out["insulin_late_window_4_8h"] = 0.0
    out["min_gluc_after_first_insulin"] = np.nan
    out["last_gluc_after_insulin"] = np.nan
    out["delta_gluc_post_insulin"] = np.nan
    out["gluc_drop_after_insulin_flag"] = np.nan
    out["low_gluc_with_insulin_flag"] = np.nan
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return out
    if "admin_time" not in df.columns or "AHFS_CODE" not in df.columns:
        return out

    work = df.copy()
    work["admin_time"] = pd.to_numeric(work["admin_time"], errors="coerce")
    work = work[
        work["admin_time"].notna()
        & (work["admin_time"] >= 0.0)
        & (work["admin_time"] < WINDOW_HOURS)
    ].copy()
    if work.empty:
        return out

    digits = work["AHFS_CODE"].astype("string").str.replace(r"\D", "", regex=True)
    is_insulin = digits.str.startswith("682008", na=False)
    is_antidiab = digits.str.startswith("6820", na=False)

    ins_count = is_insulin.groupby(work["ENCOUNTER_NUM"]).sum()
    ad_count = is_antidiab.groupby(work["ENCOUNTER_NUM"]).sum()
    ins_first = (
        work.loc[is_insulin].groupby("ENCOUNTER_NUM")["admin_time"].min()
    )
    ins_last = work.loc[is_insulin].groupby("ENCOUNTER_NUM")["admin_time"].max()
    ins_late = (
        work.loc[is_insulin & (work["admin_time"] >= 4.0)]
        .groupby("ENCOUNTER_NUM")
        .size()
    )

    out["insulin_admin_count_8h"] = ins_count.reindex(ids).fillna(0.0).astype(float)
    out["antidiab_admin_count_8h"] = ad_count.reindex(ids).fillna(0.0).astype(float)
    out["first_insulin_hour_8h"] = ins_first.reindex(ids).astype(float)
    out["last_insulin_hour_8h"] = ins_last.reindex(ids).astype(float)
    out["hours_since_last_insulin"] = WINDOW_HOURS - out["last_insulin_hour_8h"]
    out["insulin_late_window_4_8h"] = ins_late.reindex(ids).fillna(0.0).astype(float)
    return out


def insulin_glucose_coupling(
    admin: Optional[pd.DataFrame],
    events: pd.DataFrame,
    ids: pd.Series,
) -> pd.DataFrame:
    """Pair the 0-8 h insulin admins with the 0-8 h glucose series."""
    admin_stats = medication_admin_block(admin, ids)

    gluc = events[events["variable"].isin([v for v, _ in GLUCOSE_PAIRS])].copy()
    gluc = gluc.dropna(subset=["ENCOUNTER_NUM", "time", "numeric_value"])

    n = len(ids)
    out = admin_stats.copy()
    post_min = np.full(n, np.nan)
    post_last = np.full(n, np.nan)
    post_delta = np.full(n, np.nan)

    first_map = out["first_insulin_hour_8h"]
    if not gluc.empty and first_map.notna().any():
        # Vectorised post-insulin masks per row are tricky; stay-level loop is
        # fine because glucose rows per stay are small.
        idx_pos = {e: i for i, e in enumerate(ids)}
        glur_by_id = {
            k: v[["time", "numeric_value"]].sort_values("time", kind="stable")
            for k, v in gluc.groupby("ENCOUNTER_NUM")
        }
        firsts = first_map[first_map.notna()]
        for eid, t0 in firsts.items():
            i = idx_pos.get(eid)
            if i is None:
                continue
            g = glur_by_id.get(eid)
            if g is None or g.empty:
                continue
            post = g[g["time"] >= float(t0)]["numeric_value"]
            if post.empty:
                continue
            pre = g[g["time"] < float(t0)]["numeric_value"]
            post_min[i] = float(post.min())
            post_last[i] = float(post.iloc[-1])
            if not pre.empty:
                post_delta[i] = float(post.iloc[-1]) - float(pre.iloc[-1])
    out["min_gluc_after_first_insulin"] = post_min
    out["last_gluc_after_insulin"] = post_last
    out["delta_gluc_post_insulin"] = post_delta
    out["gluc_drop_after_insulin_flag"] = _flag_from_condition(
        pd.Series(post_delta, index=ids) < -1.0,
        pd.Series(post_delta, index=ids).notna(),
    )

    # Any 0-8 h glucose < 5 while insulin was administered (risk signature).
    low_gluc = {}
    if not gluc.empty:
        low = gluc[gluc["numeric_value"] < 5.0].groupby("ENCOUNTER_NUM").size()
        low_gluc = low.to_dict()
    low_flags = np.zeros(n, dtype=float)
    counts = out["insulin_admin_count_8h"].to_numpy()
    for i, eid in enumerate(ids):
        if counts[i] > 0 and low_gluc.get(eid, 0) > 0:
            low_flags[i] = 1.0
    out["low_gluc_with_insulin_flag"] = low_flags
    return out


# ---------------------------------------------------------------------------
# Clinical orders
# ---------------------------------------------------------------------------

ORDER_RE: Dict[str, re.Pattern] = {
    "npo": re.compile(
        r"\bnpo\b|nil per os|nothing by mouth|\bfast(?:ing|ed)?\b|"
        r"no food|no oral intake",
        re.IGNORECASE,
    ),
    "diet_diabetic": re.compile(
        r"diabetic\s*diet|\bdiet\b|nutrition|enteral|parenteral",
        re.IGNORECASE,
    ),
    "diet_oral": re.compile(
        r"oral|clear liquid|full liquid|soft diet|advance diet",
        re.IGNORECASE,
    ),
    "ciwa": re.compile(r"\bciwa\b", re.IGNORECASE),
    "cardio_echo": re.compile(r"echo\w*\s*cardiogram|\becho\b|cardiac ultrasound", re.IGNORECASE),
    "cardio_ecg": re.compile(r"\becg\b|electrocardiogram|\bekg\b", re.IGNORECASE),
    "insulin": re.compile(
        r"\binsulin\b|sliding scale|humalog|novolin|novorapid|glargine|aspart|"
        r"lispro|detemir|degludec|lantus|basaglar|toujeo",
        re.IGNORECASE,
    ),
}


def orders_block(df: Optional[pd.DataFrame], ids: pd.Series) -> pd.DataFrame:
    """0-8 h clinical order flags (``start_time < 8.0`` per HDN schema)."""
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    cols = [
        "order_diet_npo",
        "order_diet_diabetic",
        "order_diet_oral",
        "order_ciwa",
        "order_cardio_echo",
        "order_cardio_ecg",
        "order_insulin",
        "total_orders_8h",
    ]
    for c in cols:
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
    work = work[work["start_time"].notna() & (work["start_time"] < WINDOW_HOURS)].copy()
    if not work.empty:
        name = work["order_name"].astype("string").fillna("").str.lower()
        grp = work["ENCOUNTER_NUM"]
        matches: Dict[str, pd.Series] = {}
        for key, rx in ORDER_RE.items():
            matches[key] = name.str.contains(rx, regex=True, na=False)
        out["order_diet_npo"] = matches["npo"].groupby(grp).sum().reindex(ids).fillna(0.0)
        out["order_diet_diabetic"] = (
            (matches["diet_diabetic"] & ~matches["npo"]).groupby(grp).sum().reindex(ids).fillna(0.0)
        )
        out["order_diet_oral"] = (
            (matches["diet_oral"] & ~matches["npo"]).groupby(grp).sum().reindex(ids).fillna(0.0)
        )
        out["order_ciwa"] = matches["ciwa"].groupby(grp).sum().reindex(ids).fillna(0.0)
        out["order_cardio_echo"] = matches["cardio_echo"].groupby(grp).sum().reindex(ids).fillna(0.0)
        out["order_cardio_ecg"] = matches["cardio_ecg"].groupby(grp).sum().reindex(ids).fillna(0.0)
        out["order_insulin"] = matches["insulin"].groupby(grp).sum().reindex(ids).fillna(0.0)
        out["total_orders_8h"] = grp.groupby(grp).size().reindex(ids).fillna(0.0)

    out["npo_x_insulin"] = out["order_diet_npo"] * out["order_insulin"].clip(upper=1.0)
    out["ciwa_x_insulin"] = out["order_ciwa"] * out["order_insulin"].clip(upper=1.0)
    return out


# ---------------------------------------------------------------------------
# Derived clinical ratios
# ---------------------------------------------------------------------------


def ratio_block(feat: pd.DataFrame, si_baseline: Dict[str, pd.Series]) -> pd.DataFrame:
    """CKD-EPI 2021 eGFR + hemodynamic / renal / inflammatory ratios."""
    out = pd.DataFrame(index=feat.index)
    out.index.name = "ENCOUNTER_NUM"

    age = _num_col(feat, "demo_age")
    sex = _num_col(feat, "demo_sex")
    female = (sex == 0).astype(float)
    female[sex.isna()] = np.nan

    cr = _num_col(feat, "lab_cr_last_8h")
    base_cr = si_baseline.get("lab_cr")
    if base_cr is not None and base_cr.dropna().median() > 10.0:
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
    out["egfr_lt_30"] = _flag_from_condition(egfr < 30.0, egfr.notna())
    out["egfr_lt_60"] = _flag_from_condition(egfr < 60.0, egfr.notna())

    urea = _num_col(feat, "lab_urea_last_8h")
    out["urea_cr_ratio"] = _safe_div(urea, cr)

    insulin_count = _num_col(feat, "insulin_admin_count_8h").fillna(0.0)
    inv_egfr = 60.0 / np.clip(egfr, 10.0, 120.0)
    out["insulin_x_inv_egfr"] = insulin_count * inv_egfr
    out.loc[insulin_count == 0, "insulin_x_inv_egfr"] = 0.0

    neut = _num_col(feat, "lab_neut_last_8h")
    lymph = _num_col(feat, "lab_lymph_last_8h")
    out["nlr"] = _safe_div(neut, lymph)

    pulse = _num_col(feat, "vital_spulse_last_8h")
    sbp = _num_col(feat, "vital_sbpsystolic_last_8h")
    dbp = _num_col(feat, "vital_sbpdiastolic_last_8h")
    out["shock_index"] = _safe_div(pulse, sbp.where(sbp > 0))
    out["pulse_pressure"] = sbp - dbp
    return out


# ---------------------------------------------------------------------------
# SI scaler recovery (normalized [0,1] baseline <-> raw SI baseline)
# ---------------------------------------------------------------------------

_R2_MIN = 0.90
_MIN_PAIRS = 10


def recover_si_scalers(
    norm_base: Optional[pd.DataFrame],
    si_base: Optional[pd.DataFrame],
) -> Dict[str, Dict[str, float]]:
    """Per-column linear recovery ``si = min_si + norm * (max_si - min_si)``.

    Pairs the pre-processed (possibly [0,1]-scaled) cohort baseline with the
    raw SI baseline on ``ENCOUNTER_NUM``.  ``r2`` records the linear-fit
    quality so downstream code can decide whether the mapping is trustworthy.
    """
    scalers: Dict[str, Dict[str, float]] = {}
    if norm_base is None or si_base is None:
        return scalers
    if norm_base.empty or si_base.empty:
        return scalers
    if "ENCOUNTER_NUM" not in norm_base.columns or "ENCOUNTER_NUM" not in si_base.columns:
        return scalers
    joined = norm_base.merge(si_base, on="ENCOUNTER_NUM", suffixes=("_n", "_s"))
    if joined.empty:
        return scalers
    shared = [
        c
        for c in norm_base.columns
        if c != "ENCOUNTER_NUM" and f"{c}_n" in joined.columns and f"{c}_s" in joined.columns
    ]
    for col in shared:
        x = pd.to_numeric(joined[f"{col}_n"], errors="coerce")
        y = pd.to_numeric(joined[f"{col}_s"], errors="coerce")
        m = x.notna() & y.notna()
        n = int(m.sum())
        if n < 3:
            continue
        xv = x[m].to_numpy(dtype=float)
        yv = y[m].to_numpy(dtype=float)
        if np.ptp(xv) <= 0.0 or np.ptp(yv) <= 0.0:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            slope, intercept = np.polyfit(xv, yv, 1)
        r = float(np.corrcoef(xv, yv)[0, 1]) if n >= 3 else float("nan")
        r2 = float(r * r) if np.isfinite(r) else 0.0
        scalers[col] = {
            "min_si": float(intercept),
            "max_si": float(intercept + slope),
            "r2": r2,
            "n": n,
        }
    return scalers


def _reliable(scaler: Optional[Dict[str, float]]) -> bool:
    if not scaler:
        return False
    return float(scaler.get("r2", 0.0)) >= _R2_MIN and int(scaler.get("n", 0)) >= _MIN_PAIRS
# ---------------------------------------------------------------------------
# Per-split feature assembly
# ---------------------------------------------------------------------------

_LAB_STATS = ("last", "min", "max", "mean", "std")
_VITAL_STATS = ("last", "min", "max", "std")


def build_demo_features(
    tables_by_split: Dict[str, Dict[str, pd.DataFrame]],
    ids_by_split: Dict[str, pd.Series],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Aligned demographics + encounter features for train and valid."""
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

    for split, frame in (("train", tr), ("valid", va)):
        num = pd.DataFrame(index=frame.index)
        num["demo_age"] = pd.to_numeric(frame.get("age"), errors="coerce")
        num["demo_sex"] = _sex_to_numeric(frame.get("sex", pd.Series(index=frame.index)))
        if "pre_gim_icu" in frame.columns:
            num["enc_pre_gim_icu"] = pd.to_numeric(frame["pre_gim_icu"], errors="coerce")
        else:
            num["enc_pre_gim_icu"] = np.nan
        if "no_housing" in frame.columns:
            nh = pd.to_numeric(frame["no_housing"], errors="coerce")
            if nh.notna().mean() >= 0.8:
                num["demo_no_housing"] = nh
        parts[split].append(num)
    for c in ("demo_age", "demo_sex", "enc_pre_gim_icu", "demo_no_housing"):
        blocks[c] = "demo"

    cat_specs = [
        ("marital", "demo_marital"),
        ("province", "demo_province"),
        ("language", "demo_language"),
        ("religion", "demo_religion"),
        ("FROM_SERVICE", "enc_service"),
    ]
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
    blocks_final: Dict[str, str] = {}
    for c in out["train"].columns:
        base = c.split("__dup")[0]
        blocks_final[c] = blocks.get(base, "demo")
    return out, blocks_final


def _baseline_features(
    split: str,
    ids: pd.Series,
    cohort_base: Optional[pd.DataFrame],
    raw_base: Optional[pd.DataFrame],
    si_scalers: Dict[str, Dict[str, float]],
    drifted: Set[str],
    scale: str,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, pd.Series]]:
    """SI baseline features + the per-column SI lookup used by ratios."""
    parts: pd.DataFrame = pd.DataFrame(index=ids)
    parts.index.name = "ENCOUNTER_NUM"
    blocks: Dict[str, str] = {}
    si_lookup: Dict[str, pd.Series] = {}

    raw = pd.DataFrame(index=ids)
    if raw_base is not None and not raw_base.empty and "ENCOUNTER_NUM" in raw_base.columns:
        cleaned, _ = clean_baseline_wide(raw_base, f"{split}:baseline_raw", apply_bounds=True)
        if cleaned is not None and not cleaned.empty:
            br = cleaned.drop(columns=[c for c in ("PATIENT_DK",) if c in cleaned.columns])
            br = (
                br.drop_duplicates(subset=["ENCOUNTER_NUM"])
                .set_index("ENCOUNTER_NUM")
                .reindex(ids)
                .apply(pd.to_numeric, errors="coerce")
            )
            br = br.drop(columns=[c for c in br.columns if c in drifted], errors="ignore")
            raw = br

    norm = pd.DataFrame(index=ids)
    if cohort_base is not None and not cohort_base.empty and "ENCOUNTER_NUM" in cohort_base.columns:
        cb = (
            cohort_base.drop(
                columns=[c for c in ("PATIENT_DK",) if c in cohort_base.columns]
            )
            .drop_duplicates(subset=["ENCOUNTER_NUM"])
            .set_index("ENCOUNTER_NUM")
            .reindex(ids)
            .apply(pd.to_numeric, errors="coerce")
        )
        norm = cb

    baser: Dict[str, pd.Series] = {}
    basep: Dict[str, pd.Series] = {}
    for col in norm.columns:
        if col in drifted or col in baser:
            continue
        raw_col = raw[col] if col in raw.columns else None
        if raw_col is not None and raw_col.notna().any():
            baser[col] = raw_col
        elif scale == "normalized" and _reliable(si_scalers.get(col)):
            sc = si_scalers[col]
            baser[col] = _num_col(norm, col) * (sc["max_si"] - sc["min_si"]) + sc["min_si"]
        else:
            basep[col] = _num_col(norm, col)
    for col in raw.columns:
        if col in drifted or col in baser or col in norm.columns:
            continue
        if raw[col].notna().any():
            baser[col] = raw[col]

    if baser:
        frame = pd.DataFrame(baser, index=ids).add_prefix("baser_")
        parts = pd.concat([parts, frame], axis=1)
        for c in frame.columns:
            blocks[c] = "baseline"
        for col, s in baser.items():
            si_lookup[col] = s.copy()
    if basep:
        frame = pd.DataFrame(basep, index=ids).add_prefix("basep_")
        parts = pd.concat([parts, frame], axis=1)
        for c in frame.columns:
            blocks[c] = "baseline_pre"

    return parts, blocks, si_lookup


def _glucose_features(
    events: pd.DataFrame,
    ids: pd.Series,
    drifted: Set[str],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    parts: List[pd.DataFrame] = []
    blocks: Dict[str, str] = {}
    for var, prefix in GLUCOSE_PAIRS:
        if var in drifted:
            continue
        parts.append(glucose_block(events, ids, [var], prefix))
    if not any(v in drifted for v, _ in GLUCOSE_PAIRS):
        parts.append(glucose_block(events, ids, [v for v, _ in GLUCOSE_PAIRS], "gluc_any"))
    parts.append(glucose_cross_block(events, ids))

    out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"

    glur_min = out["glur_min_8h"] if "glur_min_8h" in out.columns else pd.Series(np.nan, index=ids)
    any_min = out["gluc_any_min_8h"] if "gluc_any_min_8h" in out.columns else pd.Series(np.nan, index=ids)
    out["log_glur_min_8h"] = np.log(glur_min.clip(lower=0.3))
    out["log_gluc_any_min_8h"] = np.log(any_min.clip(lower=0.3))
    for c in out.columns:
        blocks[c] = "glucose"
    return out, blocks


def _ts_features(
    events: pd.DataFrame,
    ids: pd.Series,
    drifted: Set[str],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    parts: List[pd.DataFrame] = []
    blocks: Dict[str, str] = {}
    used_labs: List[str] = []
    used_vitals: List[str] = []

    for var in CORE_LABS:
        if var in drifted:
            continue
        used_labs.append(var)
        parts.append(lab_block(events, ids, var))
    for var in (v for v in ("lab_neut", "lab_lymph", "lab_wbc", "lab_hct", "lab_ast", "lab_alt", "lab_tbil") if v not in drifted):
        used_labs.append(var)
        parts.append(lab_block(events, ids, var))
    if used_labs:
        core = pd.concat(parts[: len(used_labs)], axis=1)
        core["lab_draw_intensity_8h"] = core[
            [f"{v}_count_8h" for v in used_labs]
        ].sum(axis=1)
        parts = parts[len(used_labs):]
        parts.insert(0, core)
        for c in core.columns:
            blocks[c] = "core_labs"

    vital_parts: List[pd.DataFrame] = []
    for var in VITALS:
        if var in drifted:
            continue
        used_vitals.append(var)
        vital_parts.append(vital_block(events, ids, var))
    if vital_parts:
        vit = pd.concat(vital_parts, axis=1)
        vit["vital_intensity_8h"] = vit[
            [f"{v}_count_8h" for v in used_vitals]
        ].sum(axis=1)
        parts.append(vit)
        for c in vit.columns:
            blocks[c] = "vitals"

    out = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    return out, blocks


def _medication_features(
    meds_table: Optional[pd.DataFrame],
    ids: pd.Series,
    keep_cols: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    blocks: Dict[str, str] = {}
    if meds_table is not None and not meds_table.empty and "ENCOUNTER_NUM" in meds_table.columns:
        md = (
            meds_table.drop_duplicates(subset=["ENCOUNTER_NUM"])
            .set_index("ENCOUNTER_NUM")
            .reindex(ids)
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
        )
        md = md.reindex(columns=list(keep_cols), fill_value=0.0)
        out = pd.concat([out, md], axis=1)
        for c in md.columns:
            blocks[c] = "meds"
        diabetes_cols = [c for c in md.columns if str(c).startswith("med_68_20")]
        if diabetes_cols:
            out["n_diabetes_med_classes_8h"] = (md[diabetes_cols] > 0).sum(axis=1).astype(float)
        else:
            out["n_diabetes_med_classes_8h"] = 0.0
        blocks["n_diabetes_med_classes_8h"] = "meds"
    else:
        out["n_diabetes_med_classes_8h"] = 0.0
        blocks["n_diabetes_med_classes_8h"] = "meds"
    return out, blocks


def _assemble_split_features(
    split: str,
    ids: pd.Series,
    tables: Dict[str, pd.DataFrame],
    raw_tables: Dict[str, Optional[pd.DataFrame]],
    demo_feat: pd.DataFrame,
    keep_med_cols: Sequence[str],
    drifted: Set[str],
    si_scalers: Dict[str, Dict[str, float]],
    baseline_scale: str,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, pd.Series]]:
    """Build one split's full feature frame (all inputs strictly 0-8 h)."""
    events = raw_tables["numeric"]
    if events is None:
        events = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    events, _ = clean_numeric_events(events, f"{split}:numeric_8h")

    parts: List[pd.DataFrame] = []
    blocks: Dict[str, str] = {}

    demo = demo_feat.reindex(ids).copy()
    parts.append(demo)
    for c in demo.columns:
        blocks[c] = "demo"

    baseline_feat, baseline_blocks, si_lookup = _baseline_features(
        split, ids, tables.get("baseline"), raw_tables.get("baseline_values"),
        si_scalers, drifted, baseline_scale,
    )
    parts.append(baseline_feat)
    blocks.update(baseline_blocks)

    med_feat, med_blocks = _medication_features(
        tables.get("medications"), ids, keep_med_cols
    )
    parts.append(med_feat)
    blocks.update(med_blocks)

    gluc_feat, gluc_blocks = _glucose_features(events, ids, drifted)
    parts.append(gluc_feat)
    blocks.update(gluc_blocks)

    ts_feat, ts_blocks = _ts_features(events, ids, drifted)
    parts.append(ts_feat)
    blocks.update(ts_blocks)

    insul = insulin_glucose_coupling(raw_tables.get("medication_admin"), events, ids)
    parts.append(insul)
    for c in insul.columns:
        blocks[c] = "insulin_admin"

    orders = orders_block(raw_tables.get("clinical_orders"), ids)
    parts.append(orders)
    for c in orders.columns:
        blocks[c] = "orders"

    interim = pd.concat(parts, axis=1)
    interim.index = ids
    ratios = ratio_block(interim, si_lookup)
    parts.append(ratios)
    for c in ratios.columns:
        blocks[c] = "ratios"

    base_gluc = pd.Series(np.nan, index=ids)
    for col in ("lab_glpoc", "lab_glur"):
        s = si_lookup.get(col)
        if s is not None:
            base_gluc = base_gluc.fillna(s)
    extra = pd.DataFrame(index=ids)
    extra["baseline_glucose"] = base_gluc
    mean_any = (
        interim["gluc_any_mean_8h"]
        if "gluc_any_mean_8h" in interim.columns
        else pd.Series(np.nan, index=ids)
    )
    extra["gluc_drop_vs_baseline"] = base_gluc - mean_any
    parts.append(extra)
    for c in extra.columns:
        blocks[c] = "ratios"

    feat = pd.concat(parts, axis=1)
    feat.index = ids
    feat = _dedupe_columns(feat)
    final_blocks: Dict[str, str] = {}
    for c in feat.columns:
        final_blocks[c] = blocks.get(c.split("__dup")[0], "unknown")
    feat = feat.apply(pd.to_numeric, errors="coerce")
    feat = feat.replace([np.inf, -np.inf], np.nan)
    return feat, final_blocks, si_lookup
# ---------------------------------------------------------------------------
# Group-aware CV splits
# ---------------------------------------------------------------------------


def _coerce_groups(groups: Any, n: int) -> np.ndarray:
    if groups is None:
        return np.array([f"stay_{i}" for i in range(n)], dtype=object)
    g = np.asarray(groups).ravel()
    if len(g) != n:
        return np.array([f"stay_{i}" for i in range(n)], dtype=object)
    return np.array([str(x) for x in g], dtype=object)


def make_cv_splits(
    y: Any,
    groups: Any,
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Leakage-safe ``(train_idx, valid_idx)`` splits over the training rows.

    Uses ``StratifiedGroupKFold`` so no ``PATIENT_DK`` spans both sides of a
    split; degrades gracefully on tiny / single-class / group-free inputs.
    """
    y = np.asarray(y).ravel()
    y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    y = np.nan_to_num(y, nan=0.0).astype(int)
    n = len(y)
    if n < 4:
        idx = np.arange(n)
        return [(idx, idx.copy())]
    groups_arr = _coerce_groups(groups, n)

    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    k = int(max(2, min(int(n_splits), n // 4)))
    k = min(k, max(2, min(n_pos, n_neg)) if min(n_pos, n_neg) >= 2 else max(2, n // 4))
    k = max(2, min(k, n - 1))

    X_dummy = np.zeros((n, 1))
    if SGKF is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sg = SGKF(n_splits=k, shuffle=True, random_state=seed)
                out = [
                    (np.asarray(a), np.asarray(b))
                    for a, b in sg.split(X_dummy, y, groups_arr)
                ]
            if out:
                return out
        except Exception:
            pass
    try:
        from sklearn.model_selection import GroupKFold

        gk = GroupKFold(n_splits=k)
        return [
            (np.asarray(a), np.asarray(b))
            for a, b in gk.split(X_dummy, y, groups_arr)
        ]
    except Exception:
        pass
    if min(n_pos, n_neg) >= k:
        from sklearn.model_selection import StratifiedKFold

        sk = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        return [(np.asarray(a), np.asarray(b)) for a, b in sk.split(X_dummy, y)]
    from sklearn.model_selection import KFold

    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    return [(np.asarray(a), np.asarray(b)) for a, b in kf.split(X_dummy, y)]


# ---------------------------------------------------------------------------
# Train-only 0-72 h auxiliary supervision
# ---------------------------------------------------------------------------


def _read_numeric_chunks_aux(
    path: Path,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Stream the train numeric table in [0, 72] h keeping glucose rows.

    Also accumulates the per-stay maximum observation time (any variable)
    for censoring.  Only ever called on the *train* split.
    Returns ``(glucose_rows, censor_times)``.
    """
    empty = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    if not path.exists():
        return empty, pd.Series(dtype=float)
    head = _strip_columns(pd.read_csv(path, nrows=0))
    required = ["ENCOUNTER_NUM", "variable", "time", "numeric_value"]
    if not all(c in head.columns for c in required):
        return empty, pd.Series(dtype=float)

    kept: List[pd.DataFrame] = []
    max_time: Dict[str, float] = {}
    reader = pd.read_csv(
        path,
        usecols=required,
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
            & (chunk["time"] >= 0.0)
            & (chunk["time"] <= 72.0)
        ]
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

    glucose = (
        pd.concat(kept, ignore_index=True) if kept else empty
    )
    censor = pd.Series(max_time, dtype=float)
    censor.index.name = "ENCOUNTER_NUM"
    return glucose, censor


def build_aux_targets(
    glucose: pd.DataFrame,
    censor_times: pd.Series,
    ids: pd.Series,
) -> Dict[str, np.ndarray]:
    """Training-only 0-72 h supervision: draw / min / hypo / survival times."""
    n = len(ids)
    idx = pd.Index(ids)

    glur = glucose[glucose["variable"] == "lab_glur"].dropna(
        subset=["ENCOUNTER_NUM", "time", "numeric_value"]
    )
    glpoc = glucose[glucose["variable"] == "lab_glpoc"].dropna(
        subset=["ENCOUNTER_NUM", "time", "numeric_value"]
    )

    has_glur = (
        (glur.groupby("ENCOUNTER_NUM").size() > 0)
        .reindex(idx)
        .fillna(False)
        .astype(float)
    )
    min_glur = glur.groupby("ENCOUNTER_NUM")["numeric_value"].min().reindex(idx)
    log_min = np.log(min_glur.clip(lower=0.3))

    hypo_glur = glur[glur["numeric_value"] < 4.0]
    hypo_glpoc = glpoc[glpoc["numeric_value"] < 4.0]
    any_hypo_ids = set(hypo_glur["ENCOUNTER_NUM"]) | set(hypo_glpoc["ENCOUNTER_NUM"])
    aux_any = pd.Series(0.0, index=idx)
    aux_any.loc[aux_any.loc[aux_any.index.isin(any_hypo_ids)].index] = 1.0

    first_hypo = (
        hypo_glur.sort_values("time", kind="stable")
        .groupby("ENCOUNTER_NUM")["time"]
        .first()
        .reindex(idx)
    )
    censor = censor_times.reindex(idx).astype(float)
    censor = censor.clip(lower=0.5, upper=72.0)
    event_time = first_hypo.fillna(censor).astype(float)
    event_time = event_time.clip(lower=0.5, upper=72.0)

    return {
        "has_glur_72h": has_glur.to_numpy(dtype=float),
        "log_min_glur_72h": log_min.to_numpy(dtype=float),
        "aux_any_hypo_72h": aux_any.to_numpy(dtype=float),
        "event_time_hr": event_time.to_numpy(dtype=float),
        "censor_time_hr": censor.to_numpy(dtype=float),
    }


def _floor_flags(events: pd.DataFrame, ids: pd.Series) -> np.ndarray:
    """True where any raw 0-8 h ``lab_glur`` value is < 4.0 mmol/L."""
    sub = events[(events["variable"] == "lab_glur")].dropna(
        subset=["ENCOUNTER_NUM", "numeric_value"]
    )
    flagged: Set[str] = set(sub.loc[sub["numeric_value"] < 4.0, "ENCOUNTER_NUM"].tolist())
    return np.array([e in flagged for e in ids], dtype=bool)
# ---------------------------------------------------------------------------
# Dataset bundle
# ---------------------------------------------------------------------------


@dataclass
class DatasetBundle:
    """Leakage-safe Stage 1 modelling bundle (zero identifiers, zero PHI).

    ``X_train`` / ``X_valid`` are numeric-only 0-8 h feature frames with
    identical columns; ``aux_train`` carries *training-only* 0-72 h
    supervision for multi-task heads and is never exposed for validation
    rows.  ``glur_lt4_8h_*`` are deterministic 0-8 h admission floor flags.
    """

    X_train: pd.DataFrame
    X_valid: pd.DataFrame
    y_train: np.ndarray
    y_valid: np.ndarray
    groups_train: np.ndarray
    adm_hypo_train: np.ndarray
    adm_hypo_valid: np.ndarray
    glur_lt4_8h_train: np.ndarray
    glur_lt4_8h_valid: np.ndarray
    aux_train: Dict[str, np.ndarray]
    feature_groups: Dict[str, List[str]]
    si_scalers: Dict[str, Dict[str, float]]


def _labels_frame(tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    labels = tables["labels"]
    out = pd.DataFrame(index=range(len(labels)))
    out["ENCOUNTER_NUM"] = _norm_id(labels["ENCOUNTER_NUM"]) if "ENCOUNTER_NUM" in labels.columns else ""
    for col in ("hypo_72h", "hypo_at_admission"):
        if col in labels.columns:
            out[col] = pd.to_numeric(labels[col], errors="coerce")
        else:
            out[col] = np.nan
    if "PATIENT_DK" in labels.columns:
        out["PATIENT_DK"] = _norm_id(labels["PATIENT_DK"])
    elif (
        "PATIENT_DK" in tables.get("encounters", pd.DataFrame()).columns
    ):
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


def _med_columns_to_keep(
    tables_by_split: Dict[str, Dict[str, pd.DataFrame]],
    n_train: int,
) -> List[str]:
    """Prune ``medications_window0`` columns by train stay support."""
    meds = tables_by_split.get("train", {}).get("medications")
    if meds is None or meds.empty or "ENCOUNTER_NUM" not in meds.columns:
        return []
    threshold = 3 if n_train < 400 else 20
    keep: List[str] = []
    for c in meds.columns:
        if c in ("ENCOUNTER_NUM", "PATIENT_DK"):
            continue
        s = pd.to_numeric(meds[c], errors="coerce")
        cnt = int((s.fillna(0.0) > 0).sum())
        if cnt >= threshold:
            keep.append(str(c))
    return keep


def load_stage1_bundle(
    cohort_dir: Path,
    raw_data_dir: Path,
    verbose: bool = True,
) -> DatasetBundle:
    """Build the Stage 1 modelling bundle from cohort + raw HDN tables.

    Privacy: reads only ``train``/``valid`` (never ``test/``), never prints
    identifiers, and keeps every ``X`` feature inside the 0-8 h window.
    """
    cohort_dir = Path(cohort_dir)
    raw_data_dir = Path(raw_data_dir)

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    # --- cohort tables -------------------------------------------------
    tables_by_split = {s: load_cohort_split(cohort_dir, s) for s in SPLITS}
    labels_by_split = {s: _labels_frame(tables_by_split[s]) for s in SPLITS}
    ids_by_split = {s: pd.Series(labels_by_split[s]["ENCOUNTER_NUM"], dtype="string") for s in SPLITS}
    n_by_split = {s: len(labels_by_split[s]) for s in SPLITS}

    y = {
        s: np.nan_to_num(
            pd.to_numeric(labels_by_split[s]["hypo_72h"], errors="coerce").to_numpy(dtype=float),
            nan=0.0,
        ).astype(np.int64)
        for s in SPLITS
    }
    adm = {
        s: np.nan_to_num(
            pd.to_numeric(labels_by_split[s]["hypo_at_admission"], errors="coerce").to_numpy(dtype=float),
            nan=0.0,
        ).astype(np.int64)
        for s in SPLITS
    }
    groups_train = np.asarray(
        labels_by_split["train"]["PATIENT_DK"].fillna("unknown").astype(str),
        dtype=object,
    )

    # --- raw tables (0-8 h) + presence ---------------------------------
    presence: Dict[str, Dict[str, Any]] = {s: {} for s in SPLITS}
    raw_by_split: Dict[str, Dict[str, Optional[pd.DataFrame]]] = {}
    for s in SPLITS:
        raw_by_split[s] = load_raw_split(raw_data_dir, s, presence[s])

    # Baseline column presence for the drift audit (cohort + raw tables).
    _baseline_presence(tables_by_split, "baseline", presence, n_by_split)
    raw_baseline_tables = {
        s: {"baseline": raw_by_split[s]["baseline_values"]}
        if raw_by_split[s]["baseline_values"] is not None
        else {}
        for s in SPLITS
    }
    for s in SPLITS:
        _baseline_presence(raw_baseline_tables[s], "baseline", presence, n_by_split)

    # --- train-only 0-72 h auxiliary pass -------------------------------
    aux_numeric_path = raw_data_dir / "train" / "train_numeric_variables.csv"
    glucose_72h, censor_times = _read_numeric_chunks_aux(aux_numeric_path)

    # --- drift pruning ---------------------------------------------------
    presence_counts: Dict[str, Dict[str, int]] = {
        s: {
            var: (len(val) if isinstance(val, set) else int(val))
            for var, val in presence[s].items()
        }
        for s in SPLITS
    }
    dropped_raw = compute_drift_drops(presence_counts, n_by_split)
    drifted: Set[str] = {
        d.split(":", 1)[1] if ":" in d else d for d in dropped_raw
    }
    log(
        f"[bundle] stays train={n_by_split['train']} valid={n_by_split['valid']} | "
        f"drift-dropped variables: {len(drifted)}"
    )

    # --- baseline scale + SI scaler recovery (train-fitted) --------------
    cohort_base_train = tables_by_split.get("train", {}).get("baseline")
    baseline_scale = detect_baseline_scale(cohort_base_train)
    si_scalers = recover_si_scalers(
        cohort_base_train, raw_by_split["train"]["baseline_values"]
    )
    n_rel = sum(1 for v in si_scalers.values() if _reliable(v))
    log(
        f"[bundle] cohort baseline scale: {baseline_scale} | "
        f"SI scalers recovered: {len(si_scalers)} (reliable: {n_rel})"
    )

    # --- demographics (train-fitted one-hot) ------------------------------
    demo_feat, _ = build_demo_features(tables_by_split, ids_by_split)

    # --- medications pruning (train counts only) --------------------------
    keep_med_cols = _med_columns_to_keep(tables_by_split, n_by_split["train"])
    log(f"[bundle] medication columns kept: {len(keep_med_cols)}")

    # --- per-split feature assembly ---------------------------------------
    feats: Dict[str, pd.DataFrame] = {}
    blocks_by_split: Dict[str, Dict[str, str]] = {}
    for s in SPLITS:
        feat, blocks, _ = _assemble_split_features(
            split=s,
            ids=ids_by_split[s],
            tables=tables_by_split[s],
            raw_tables=raw_by_split[s],
            demo_feat=demo_feat[s],
            keep_med_cols=keep_med_cols,
            drifted=drifted,
            si_scalers=si_scalers,
            baseline_scale=baseline_scale,
        )
        feats[s] = feat
        blocks_by_split[s] = blocks

    # --- align valid to train columns; drop IDs / all-NaN -----------------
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
    log(f"[bundle] feature matrix: {X_train.shape[1]} columns x {len(X_train)} train stays")

    # --- deterministic 0-8 h admission floor flags -------------------------
    floor_flags = {}
    for s in SPLITS:
        events = raw_by_split[s]["numeric"]
        if events is None:
            events = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
        cleaned, _ = clean_numeric_events(events, f"{s}:numeric_8h")
        floor_flags[s] = _floor_flags(cleaned, ids_by_split[s])

    # --- train-only auxiliary targets (0-72 h) -----------------------------
    aux_train = build_aux_targets(glucose_72h, censor_times, ids_by_split["train"])
    aux_train["glur_lt4_8h"] = floor_flags["train"].astype(float)

    # --- feature groups -----------------------------------------------------
    feature_groups: Dict[str, List[str]] = {}
    for c in X_train.columns:
        grp = blocks_by_split["train"].get(c, "unknown")
        feature_groups.setdefault(grp, []).append(c)

    log(
        f"[bundle] positives train={int(y['train'].sum())} valid={int(y['valid'].sum())} | "
        f"glur<4 floor train={int(floor_flags['train'].sum())} "
        f"valid={int(floor_flags['valid'].sum())}"
    )

    return DatasetBundle(
        X_train=X_train,
        X_valid=X_valid,
        y_train=y["train"],
        y_valid=y["valid"],
        groups_train=groups_train,
        adm_hypo_train=adm["train"],
        adm_hypo_valid=adm["valid"],
        glur_lt4_8h_train=floor_flags["train"],
        glur_lt4_8h_valid=floor_flags["valid"],
        aux_train=aux_train,
        feature_groups=feature_groups,
        si_scalers=si_scalers,
    )
