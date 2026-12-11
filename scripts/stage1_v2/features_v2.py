"""Stage 1 Arena v2 — feature engineering & target assembly (Track 1).

Builds the leakage-safe :class:`DatasetBundleV2` consumed by the v2 candidate
models (Worker 2) from the HDN cohort tables (``cohort/{train,valid}``) and
raw GCS tables (``raw-data/{train,valid}``), optionally the pre-processed
encounters table (``pre-processed/{split}/{split}_encounters.csv``).

v2 upgrades over ``scripts/stage1/features_and_targets.py``
----------------------------------------------------------
* Safe admission-time encounter features (``FROM_LOCATION_SERVICE``,
  ``FROM_UNIT``, ``FROM_SERVICE``, ``pre_gim_icu``) — strict column
  whitelist so discharge/outcome columns can never leak.
* Full 232-medication AHFS pharmacology rollups: every ``med_*`` window-0
  column is digit-stripped into hypoglycemia-relevant drug classes (rescuing
  the 161 sparse columns pruned in v1), plus exact ``< 8 h`` administration
  counts from ``{split}_medication_admin.csv``.
* Expanded ``< 8 h`` clinical orders (diets, consults, CIWA, oxygen, PRBC,
  goals-of-care, echo/ECG, wound care, imaging/consult counts).
* Higher-order compounding clinical syndromes (sepsis burden, hyperkalemia x
  CKD x insulin trap, hepatic glycogen depletion / starvation, acute
  hemodynamic acuity/bleed, relative hypoglycemia) computed on SI-recovered
  baseline + cleaned 0-8 h SI labs/vitals.
* ``si_base_*`` features: per-column SI scalers regressed against the raw
  0-8 h SI numeric events, giving ~100% coverage in Canadian SI units.
* Richer training-only 0-72 h auxiliary supervision (soft thresholds +
  log-min POC glucose) for Worker 2's multi-task heads.

Privacy (zero-PHI)
------------------
* Never reads ``test/``.
* Never prints ``ENCOUNTER_NUM``, ``PATIENT_DK``, raw rows, or
  single-patient values — only aggregate counts.
* Identifiers never enter the feature matrices.

Leakage safety
--------------
* Every ``X`` feature is computed strictly inside ``0 <= time < 8.0`` h
  (medication admins ``0 <= admin_time < 8.0``, orders ``start_time < 8.0``)
  or at admission (``t = 0``: demographics, encounter origin, window-0 meds).
* Only the *training* split exposes 0-72 h auxiliary supervision
  (``aux_train``); validation rows never see beyond 8 h.
* Drift variables are dropped (forced set + train/valid presence audit) and
  Canadian SI hard bounds clean impossible artifacts to NaN without
  dropping stays.

Only stdlib + numpy + pandas + scikit-learn are required.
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

__all__ = ["DatasetBundleV2", "make_cv_splits", "load_stage1_bundle_v2"]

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

# Extra 0-8 h labs kept for syndrome engineering.
EXTRA_LABS: Tuple[str, ...] = (
    "lab_neut",
    "lab_lymph",
    "lab_wbc",
    "lab_hct",
    "lab_ast",
    "lab_alt",
    "lab_tbil",
    "lab_rinr",
)

# Clinically grounded hard bounds for Canadian SI units; impossible
# artifacts become NaN, never a dropped stay.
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
    "lab_wbc": (0.05, 500.0),
    "lab_neut": (0.0, 1000.0),
    "lab_lymph": (0.0, 1000.0),
    "lab_rinr": (0.2, 20.0),
    "vital_spulse": (10.0, 300.0),
    "vital_sbpsystolic": (20.0, 300.0),
    "vital_sbpdiastolic": (5.0, 200.0),
    "vital_srespirations": (1.0, 80.0),
    "vital_so2saturation": (20.0, 100.0),
    "vital_stemperature": (20.0, 45.0),
}

# Raw variables that must never enter the model.  ``diabetic_spocglucresult``
# exists in train but not valid (pure drift); ``lab_hba1`` / ``lab_igab`` are
# known-drifting assays.
FORCE_DROP_VARS: Set[str] = {
    "diabetic_spocglucresult",
    "lab_hba1",
    "lab_igab",
}

_ID_COLUMNS: Set[str] = {"ENCOUNTER_NUM", "PATIENT_DK", "ENCOUNTER_NUM_x", "index"}

# ---------------------------------------------------------------------------
# Safe admission-time encounter columns (strict whitelist)
# ---------------------------------------------------------------------------

# ONLY admission-time provenance may enter X.  Everything else in the
# encounters table (discharge timing, diagnoses, outcomes, transfers) is
# post-admission and therefore forbidden here.
ENCOUNTER_SAFE_COLUMNS: Tuple[str, ...] = (
    "FROM_LOCATION_SERVICE",
    "FROM_UNIT",
    "FROM_SERVICE",
    "pre_gim_icu",
)

# Belt-and-braces blacklist — even if a future caller relaxes the whitelist,
# these discharge/outcome columns can never reach the feature matrix.
ENCOUNTER_FORBIDDEN_COLUMNS: Set[str] = {
    "ADT_DISCHARGE",
    "ICD10",
    "MRP_DIAGNOSIS",
    "post_gim_icu",
    "death",
    "palliative_transfer",
    "OUTCOME_TYPE",
    "OUTCOME_ALL",
    "gim_to_outcome",
    "ccc",
    "outcome_no_ccc",
    "time_to_event",
    "DISCHARGE_DISPOSITION",
    "DISCHARGE_TIME",
    "ADT_ADMIT",
}

# ---------------------------------------------------------------------------
# AHFS pharmacology class specs (digit-stripped code matching)
# ---------------------------------------------------------------------------
# Each spec: (feature_name, prefix_codes, excluded_prefixes, exact_codes).
# A medication with digit string ``d`` belongs to the class when
# ``d in exact_codes`` or (``d`` starts with any prefix and no exclude).

AHFS_CLASS_SPECS: Tuple[Tuple[str, Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]], ...] = (
    # Diabetes classes (AHFS 68:20.*)
    ("ahfs_insulin", ("682008",), (), ()),
    ("ahfs_metformin", ("682004",), (), ()),
    ("ahfs_dpp4", ("682005",), (), ()),
    ("ahfs_sulfonylurea", ("682020",), (), ("6820",)),  # incl. gliclazide col `med_68_20_`
    ("ahfs_sglt2", ("682018",), (), ()),
    ("ahfs_glp1", ("682006",), (), ()),
    ("ahfs_meglitinide", ("682016",), (), ()),
    # Non-diabetes hypoglycemia-inducing / masking / proxy classes
    ("ahfs_caloric_dextrose", ("4020",), (), ()),      # IV dextrose / D50W / TPN
    ("ahfs_fluoroquinolone", ("081218",), (), ()),     # triggers insulin release
    ("ahfs_sulfonamide", ("081220", "0824"), (), ()),  # sulfonylurea-like in CKD
    ("ahfs_broad_abx", ("0812",), ("081218",), ()),    # sepsis/infection burden
    ("ahfs_any_abx", ("0812", "0814", "0822", "0824", "0836"), (), ()),
    ("ahfs_beta_blocker", ("2424",), (), ()),          # masks symptoms
    ("ahfs_ace_arb", ("243204", "243208"), (), ()),
    ("ahfs_loop_diuretic", ("402808",), (), ()),
    ("ahfs_steroid", ("6804",), (), ()),
    ("ahfs_thiamine_vitb", ("8808",), (), ()),         # alcoholism / malnutrition
    ("ahfs_opioid", ("280808",), (), ()),
    ("ahfs_sedative_psych", ("2816", "2824"), (), ()),
    ("ahfs_electrolyte_iv", ("4012",), (), ()),
    ("ahfs_k_binder_ammonia", ("4010",), (), ()),
    ("ahfs_anticoag", ("201204",), (), ()),
    ("ahfs_antiemetic_gi", ("5622", "5628", "5632"), (), ()),
)

AHFS_DIABETES_CLASSES: Tuple[str, ...] = (
    "ahfs_insulin",
    "ahfs_metformin",
    "ahfs_dpp4",
    "ahfs_sulfonylurea",
    "ahfs_sglt2",
    "ahfs_glp1",
    "ahfs_meglitinide",
)

# Classes used for the non-diabetes hypoglycemia-inducing drug burden count.
AHFS_NON_DIAB_HYPO_CLASSES: Tuple[str, ...] = (
    "ahfs_fluoroquinolone",
    "ahfs_sulfonamide",
    "ahfs_beta_blocker",
    "ahfs_ace_arb",
    "ahfs_opioid",
)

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


def _first_col(feat: pd.DataFrame, names: Sequence[str]) -> pd.Series:
    """First present, non-empty column from ``names`` (else all-NaN)."""
    for nm in names:
        if nm in feat.columns:
            s = feat[nm]
            if s.notna().any():
                return s
    return pd.Series(np.nan, index=feat.index, dtype=float)


def _ahfs_digits(code: Any) -> str:
    """Digit-stripped AHFS code: ``68:20.08`` -> ``682008``."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return ""
    return re.sub(r"\D", "", str(code))


def _ahfs_in_class(
    digits: str,
    prefixes: Sequence[str],
    excludes: Sequence[str],
    exacts: Sequence[str],
) -> bool:
    if not digits:
        return False
    if digits in set(exacts):
        return True
    if any(digits.startswith(e) for e in excludes):
        return False
    return any(digits.startswith(c) for c in prefixes)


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

    lo_map = {k: v[0] for k, v in SI_HARD_BOUNDS.items()}
    hi_map = {k: v[1] for k, v in SI_HARD_BOUNDS.items()}
    df["_lo"] = df["variable"].map(lo_map)
    df["_hi"] = df["variable"].map(hi_map)
    has_bound = df["_lo"].notna() & df["_hi"].notna()
    bad = has_bound & (
        (df["numeric_value"] < df["_lo"]) | (df["numeric_value"] > df["_hi"])
    )
    _ = source  # audit rows are intentionally not emitted here (kept minimal)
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
    return df, []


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
    _ = source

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
                        "split": str(source).split(":")[0],
                        "source": str(source),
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
# Cohort / raw / pre-processed table loading
# ---------------------------------------------------------------------------

SPLITS: Tuple[str, ...] = ("train", "valid")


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


def _load_encounters_split(
    preproc_data_dir: Optional[Path],
    raw_data_dir: Path,
    cohort_dir: Path,
    split: str,
) -> Optional[pd.DataFrame]:
    """Load the richest *safe* admission-time encounters table available.

    Tries, in order: ``preproc_data_dir/{split}/{split}_encounters.csv``,
    ``raw_data_dir/{split}/{split}_encounters.csv``, then the cohort's own
    ``encounters.csv``.  Only ``ENCOUNTER_NUM``/``PATIENT_DK`` plus the
    whitelisted admission-time columns are kept; every discharge/outcome
    column is dropped before anything else touches the frame.
    """
    candidates: List[Path] = []
    if preproc_data_dir is not None:
        candidates.append(Path(preproc_data_dir) / split / f"{split}_encounters.csv")
    candidates.append(Path(raw_data_dir) / split / f"{split}_encounters.csv")
    candidates.append(Path(cohort_dir) / split / "encounters.csv")

    keep = ["ENCOUNTER_NUM"]
    for col in ENCOUNTER_SAFE_COLUMNS:
        keep.append(col)

    for path in candidates:
        df = read_table(path)
        if df is None or df.empty:
            continue
        present = [c for c in keep if c in df.columns]
        present += [c for c in ("PATIENT_DK",) if c in df.columns and c not in present]
        out = df[present].copy()
        # Belt-and-braces: forbidden columns were excluded by the projection
        # above; assert once more in case of future edits.
        out = out.drop(
            columns=[c for c in out.columns if c in ENCOUNTER_FORBIDDEN_COLUMNS],
            errors="ignore",
        )
        return out
    return None


def _wanted_vars() -> Set[str]:
    """Raw numeric variables worth keeping in memory for 0-8 h features."""
    return (
        set(GLUCOSE_VARS)
        | set(CORE_LABS)
        | set(VITALS)
        | set(EXTRA_LABS)
        | set(SI_HARD_BOUNDS)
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
# Baseline scale detection + SI scaler recovery (train-fitted)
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


_R2_MIN = 0.90
_MIN_PAIRS = 10


def _fit_linear(xv: np.ndarray, yv: np.ndarray) -> Optional[Dict[str, float]]:
    if xv.size < 3:
        return None
    if np.ptp(xv) <= 0.0 or np.ptp(yv) <= 0.0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        slope, intercept = np.polyfit(xv, yv, 1)
    r = float(np.corrcoef(xv, yv)[0, 1]) if xv.size >= 3 else float("nan")
    r2 = float(r * r) if np.isfinite(r) else 0.0
    return {
        "min_si": float(intercept),
        "max_si": float(intercept + slope),
        "r2": r2,
        "n": int(xv.size),
    }


def recover_si_scalers_from_events(
    cohort_base_train: Optional[pd.DataFrame],
    events_train: Optional[pd.DataFrame],
) -> Dict[str, Dict[str, float]]:
    """Recover per-column SI scalers from raw 0-8 h SI numeric events.

    For every shared column the (possibly [0,1]-scaled) cohort baseline is
    regressed against the per-stay raw SI values observed in the 0-8 h
    window.  Both the *first* and *mean* per-stay statistic are tried and
    the better linear fit wins, so ``si = min_si + norm * (max_si - min_si)``
    becomes trustworthy in real Canadian SI units.  Train split only.
    """
    scalers: Dict[str, Dict[str, float]] = {}
    if cohort_base_train is None or cohort_base_train.empty:
        return scalers
    if events_train is None or events_train.empty:
        return scalers
    if "ENCOUNTER_NUM" not in cohort_base_train.columns:
        return scalers

    base = (
        cohort_base_train.drop(columns=[c for c in ("PATIENT_DK",) if c in cohort_base_train.columns])
        .drop_duplicates(subset=["ENCOUNTER_NUM"])
        .set_index("ENCOUNTER_NUM")
        .apply(pd.to_numeric, errors="coerce")
    )
    ev = events_train.dropna(subset=["ENCOUNTER_NUM", "numeric_value"]).copy()

    for col in base.columns:
        if col in _ID_COLUMNS or col in FORCE_DROP_VARS:
            continue
        sub = ev[ev["variable"] == col]
        if sub.empty:
            continue
        x = base[col]
        got: Optional[Dict[str, float]] = None
        for stat in ("mean", "first"):
            if stat == "mean":
                y = sub.groupby("ENCOUNTER_NUM")["numeric_value"].mean()
            else:
                s = sub.sort_values(["ENCOUNTER_NUM", "time"], kind="stable")
                y = s.groupby("ENCOUNTER_NUM")["numeric_value"].first()
            joined = pd.concat([x.rename("norm"), y.rename("si")], axis=1, join="inner").dropna()
            if len(joined) < _MIN_PAIRS:
                continue
            fit = _fit_linear(
                joined["norm"].to_numpy(dtype=float),
                joined["si"].to_numpy(dtype=float),
            )
            if fit is not None and (got is None or fit["r2"] > got["r2"]):
                got = fit
        if got is not None:
            scalers[col] = got
    return scalers


def recover_si_scalers(
    norm_base: Optional[pd.DataFrame],
    si_base: Optional[pd.DataFrame],
) -> Dict[str, Dict[str, float]]:
    """Per-column linear recovery ``si = min_si + norm * (max_si - min_si)``.

    Secondary path: pairs two *baseline* tables (used when raw events are not
    available for a column).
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
        fit = _fit_linear(x[m].to_numpy(dtype=float), y[m].to_numpy(dtype=float))
        if fit is not None:
            scalers[col] = fit
    return scalers


def _reliable(scaler: Optional[Dict[str, float]]) -> bool:
    if not scaler:
        return False
    return float(scaler.get("r2", 0.0)) >= _R2_MIN and int(scaler.get("n", 0)) >= _MIN_PAIRS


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


def _clean_admin_window(df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """Keep medication admin rows with ``0 <= admin_time < 8``."""
    if df is None or df.empty or "ENCOUNTER_NUM" not in df.columns:
        return pd.DataFrame(columns=["ENCOUNTER_NUM", "AHFS_CODE", "admin_time"])
    if "admin_time" not in df.columns or "AHFS_CODE" not in df.columns:
        return pd.DataFrame(columns=["ENCOUNTER_NUM", "AHFS_CODE", "admin_time"])
    work = df.copy()
    work["admin_time"] = pd.to_numeric(work["admin_time"], errors="coerce")
    work = work[
        work["admin_time"].notna()
        & (work["admin_time"] >= 0.0)
        & (work["admin_time"] < WINDOW_HOURS)
    ].copy()
    if work.empty:
        return pd.DataFrame(columns=["ENCOUNTER_NUM", "AHFS_CODE", "admin_time"])
    return work


def medication_admin_block(
    df: Optional[pd.DataFrame], ids: pd.Series
) -> pd.DataFrame:
    """0-8 h insulin/antidiabetic admins + timing features.

    AHFS codes are digit-stripped (``68:20.08`` -> ``682008``); ``682008``
    is insulin and ``6820`` the antidiabetic class.  All glucose pairings
    use the same cleaned 0-8 h event table, so they are known at scoring time.
    """
    out = pd.DataFrame(index=ids)
    out.index.name = "ENCOUNTER_NUM"
    out["insulin_admin_count_8h"] = 0.0
    out["antidiab_admin_count_8h"] = 0.0
    out["first_insulin_hour_8h"] = np.nan
    out["last_insulin_hour_8h"] = np.nan
    out["hours_since_last_insulin"] = np.nan
    out["insulin_late_window_4_8h"] = 0.0

    work = _clean_admin_window(df)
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
# Full AHFS pharmacology rollup (window-0 wide table + <8h admin counts)
# ---------------------------------------------------------------------------


def ahfs_rollup_block(
    meds_window0: Optional[pd.DataFrame],
    admin: Optional[pd.DataFrame],
    ids: pd.Series,
    keep_med_cols: Sequence[str],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Roll ALL ``med_*`` window-0 columns into hypoglycemia-relevant classes.

    Every medication column is digit-stripped (``med_68_20_08`` ->
    ``682008``), rescuing the ~161 sparse columns pruned in v1 into clinically
    meaningful AHFS classes.  Each class emits a binary flag (window-0 med
    present OR ``< 8 h`` administration) and, where available, an exact
    ``< 8 h`` admin count.  Plus the top individual ``med_*`` columns and
    drug-burden aggregates.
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
        if not admin_work.empty
        else pd.Series(dtype="string")
    )

    # Per-stay admin counts per AHFS digit code (for unique-class burden).
    admin_code_counts: Dict[str, pd.Series] = {}
    if not admin_work.empty:
        grp_key = admin_work.assign(_d=admin_digits).groupby("ENCOUNTER_NUM")["_d"]
        admin_code_counts = {str(k): v for k, v in grp_key.size().items()}
    admin_per_stay = (
        admin_work.groupby("ENCOUNTER_NUM").size().reindex(ids).fillna(0.0).astype(float)
        if not admin_work.empty
        else pd.Series(0.0, index=ids)
    )

    blocks: Dict[str, str] = {}

    # ---- class binaries + admin counts ------------------------------------
    class_digits: Dict[str, Set[str]] = {}
    for col in md.columns:
        d = _ahfs_digits(col)
        if d:
            class_digits.setdefault(d, set()).add(str(col))

    class_binary: Dict[str, pd.Series] = {}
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
            cnt = (
                in_class.groupby(admin_work["ENCOUNTER_NUM"]).sum()
                .reindex(ids)
                .fillna(0.0)
                .astype(float)
            )
            admin_count = cnt
            # An exact <8h administration also proves the class is on board.
            binary = pd.concat(
                [binary, (admin_count > 0).astype(float)], axis=1
            ).max(axis=1)

        out[name] = binary.astype(float)
        out[f"{name}_admin_8h"] = admin_count.astype(float)
        blocks[name] = "pharm"
        blocks[f"{name}_admin_8h"] = "pharm"
        class_binary[name] = out[name]

    # ---- drug burden aggregates ---------------------------------------------
    if AHFS_DIABETES_CLASSES[0] in out.columns:
        out["n_diab_med_classes_8h"] = out[list(AHFS_DIABETES_CLASSES)].sum(axis=1)
    else:
        out["n_diab_med_classes_8h"] = 0.0
    out["non_diab_hypo_drug_count_8h"] = (
        out[list(AHFS_NON_DIAB_HYPO_CLASSES)].sum(axis=1)
        if AHFS_NON_DIAB_HYPO_CLASSES[0] in out.columns
        else 0.0
    )
    # Distinct window-0 medication classes on board at admission.
    present_cols = [
        c
        for c in md.columns
        if str(c) not in ("ENCOUNTER_NUM", "PATIENT_DK") and md[c].sum() > 0
    ]
    if present_cols:
        out["total_unique_med_classes_8h"] = (md[present_cols] > 0).sum(axis=1).astype(float)
    else:
        out["total_unique_med_classes_8h"] = 0.0
    out["total_med_admins_8h"] = admin_per_stay
    out["polypharmacy_gt5_8h"] = (out["total_unique_med_classes_8h"] > 5).astype(float)
    for c in (
        "n_diab_med_classes_8h",
        "non_diab_hypo_drug_count_8h",
        "total_unique_med_classes_8h",
        "total_med_admins_8h",
        "polypharmacy_gt5_8h",
    ):
        blocks[c] = "pharm"

    # ---- top individual med columns (fine-grained signal) ------------------
    if keep_med_cols:
        kept = md.reindex(columns=list(keep_med_cols), fill_value=0.0)
        out = pd.concat([out, kept], axis=1)
        for c in kept.columns:
            blocks[str(c)] = "meds"
    return out, blocks


# ---------------------------------------------------------------------------
# Clinical orders (expanded, strictly start_time < 8.0)
# ---------------------------------------------------------------------------

ORDER_RE: Dict[str, "re.Pattern[str]"] = {
    "npo": re.compile(
        r"\bnpo\b|nil per os|nothing by mouth|\bfast(?:ing|ed)?\b|"
        r"no food|no oral intake",
        re.IGNORECASE,
    ),
    "diet_diabetic": re.compile(r"diabetic", re.IGNORECASE),
    "diet_oral": re.compile(
        r"\boral\b|clear liquid|full liquid|soft diet|advance diet",
        re.IGNORECASE,
    ),
    "diet_regular": re.compile(r"diet_regular|regular\s*diet", re.IGNORECASE),
    "consult_dietitian": re.compile(
        r"consult.*diet|dietitian|dietician|nutrition", re.IGNORECASE
    ),
    "consult_speech": re.compile(
        r"consult.*speech|\bspeech\b|swallow(?:ing)?\s*(?:assessment|study|eval)?",
        re.IGNORECASE,
    ),
    "ciwa": re.compile(r"opcociwacare|\bciwa\b", re.IGNORECASE),
    "resp_oxygen": re.compile(
        r"oxygen|\bo2\b|nasal cannula|\bcpap\b|\bbipap\b|hypoxia", re.IGNORECASE
    ),
    "trans_prbc": re.compile(
        r"transfuse|transfusion|packed red blood|\bprbc\b|cross.?match|type and screen",
        re.IGNORECASE,
    ),
    "code_gmc": re.compile(
        r"opcogmc|\bgmc\b|goals? of (?:medical )?care|comfort care|palliative",
        re.IGNORECASE,
    ),
    "code_full": re.compile(r"code_full|full code|opcocodefull|resuscitat", re.IGNORECASE),
    "cardio_echo": re.compile(
        r"echo\w*\s*cardiogram|\becho\b|cardiac ultrasound", re.IGNORECASE
    ),
    "cardio_ecg": re.compile(r"\becg\b|electrocardiogram|\bekg\b", re.IGNORECASE),
    "wound_care": re.compile(
        r"wound|dressing|negative pressure|vac therapy", re.IGNORECASE
    ),
    "imaging": re.compile(
        r"^img_|_img_|\bimg\b|x-?ray|computed tomography|\bmri\b|ultrasound|\bct\b",
        re.IGNORECASE,
    ),
    "consult": re.compile(r"^consult_|_consult|\bconsult\b", re.IGNORECASE),
    "insulin": re.compile(
        r"\binsulin\b|sliding scale|humalog|novolin|novorapid|glargine|aspart|"
        r"lispro|detemir|degludec|lantus|basaglar|toujeo",
        re.IGNORECASE,
    ),
}

_ORDER_OUT_COLS = [
    "order_diet_npo",
    "order_diet_diabetic",
    "order_diet_oral",
    "order_diet_regular",
    "order_consult_dietitian",
    "order_consult_speech",
    "order_ciwa",
    "order_resp_oxygen",
    "order_trans_prbc",
    "order_code_gmc",
    "order_code_full",
    "order_cardio_echo",
    "order_cardio_ecg",
    "order_wound_care",
    "order_imaging_count_8h",
    "order_consult_count_8h",
    "order_insulin",
    "total_orders_8h",
]


def orders_block_v2(df: Optional[pd.DataFrame], ids: pd.Series) -> pd.DataFrame:
    """Expanded 0-8 h clinical order flags (``start_time < 8.0`` per HDN)."""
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
    work = work[
        work["start_time"].notna()
        & (work["start_time"] >= 0.0)
        & (work["start_time"] < WINDOW_HOURS)
    ].copy()
    if work.empty:
        out["npo_x_insulin"] = 0.0
        out["ciwa_x_insulin"] = 0.0
        return out

    name = work["order_name"].astype("string").fillna("").str.lower()
    otype = (
        work["type"].astype("string").fillna("").str.lower()
        if "type" in work.columns
        else pd.Series("", index=work.index)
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


# ---------------------------------------------------------------------------
# SI-recovered baseline features (si_base_*), train-fitted scalers
# ---------------------------------------------------------------------------


def si_base_block(
    cohort_base: Optional[pd.DataFrame],
    si_scalers: Dict[str, Dict[str, float]],
    ids: pd.Series,
    drifted: Set[str],
    baseline_scale: str,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, pd.Series]]:
    """Clean SI-unit baseline features for every cohort baseline column.

    When the cohort baseline is ``[0,1]``-normalized, the train-recovered
    per-column scalers convert it back to Canadian SI units
    (``si = min_si + norm * (max_si - min_si)``); SI hard bounds then clean
    impossible artifacts.  Because the cohort baseline is pre-imputed
    (~0% missingness), ``si_base_*`` columns give near-100% coverage.
    """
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
        elif _reliable(si_scalers.get(col)):
            sc = si_scalers[col]
            si = v * (sc["max_si"] - sc["min_si"]) + sc["min_si"]
        else:
            # No trustworthy SI recovery: keep the normalized value as-is
            # under a clearly-named passthrough column.
            out[f"basep_{col}"] = v
            blocks[f"basep_{col}"] = "baseline_pre"
            continue
        if col in SI_HARD_BOUNDS:
            lo, hi = SI_HARD_BOUNDS[col]
            si = si.where(si.notna() & (si >= lo) & (si <= hi), np.nan)
        out[f"si_base_{col}"] = si
        blocks[f"si_base_{col}"] = "baseline_si"
        si_lookup[col] = si.copy()
    return out, blocks, si_lookup


def _lookup_series(
    si_lookup: Dict[str, pd.Series],
    names: Sequence[str],
    index: pd.Index,
) -> pd.Series:
    for nm in names:
        s = si_lookup.get(nm)
        if s is not None and s.notna().any():
            return s
    return pd.Series(np.nan, index=index, dtype=float)


def _weighted_flag_score(
    components: Sequence[Tuple[Optional[pd.Series], float]],
    index: pd.Index,
) -> pd.Series:
    """Weighted NaN-aware sum of 0/1 flags; NaN when nothing is measured."""
    total = pd.Series(0.0, index=index)
    measured = pd.Series(False, index=index)
    for flag, weight in components:
        if flag is None:
            continue
        f = flag.reindex(index) if isinstance(flag, pd.Series) else flag
        total = total + weight * f.fillna(0.0)
        measured = measured | f.notna()
    return total.where(measured, np.nan)


# ---------------------------------------------------------------------------
# Higher-order compounding clinical syndromes
# ---------------------------------------------------------------------------


def syndrome_block(
    interim: pd.DataFrame,
    si_lookup: Dict[str, pd.Series],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Five compounding syndromes on SI-recovered baseline + cleaned 0-8 h data.

    1. Sepsis / infection burden (SIRS + qSOFA + antibiotics + lactate).
    2. Hyperkalemia x CKD x IV-insulin trap (CKD-EPI 2021 eGFR).
    3. Hepatic glycogen depletion / alcohol / malnutrition (R-ritis, NPO).
    4. Acute hemodynamic acuity / hypoxia / bleed (shock index, PRBC).
    5. Relative hypoglycemia & insulin-glucose temporal coupling.
    """
    idx = interim.index
    out = pd.DataFrame(index=idx)
    out.index.name = "ENCOUNTER_NUM"
    blocks: Dict[str, str] = {}

    def flag(cond: pd.Series) -> pd.Series:
        return _flag_from_condition(cond, cond.notna())

    age = _num_col(interim, "demo_age")
    ahfs = {name: _num_col(interim, name).fillna(0.0) for name in
            [s[0] for s in AHFS_CLASS_SPECS]}
    insulin_admin = _num_col(interim, "insulin_admin_count_8h").fillna(0.0)
    oflags = {
        c: _num_col(interim, c).clip(upper=1.0)
        for c in (
            "order_diet_npo",
            "order_consult_dietitian",
            "order_consult_speech",
            "order_ciwa",
            "order_resp_oxygen",
            "order_trans_prbc",
            "order_code_gmc",
        )
        if c in interim.columns
    }

    def oflag(name: str) -> pd.Series:
        if name in oflags:
            return oflags[name].fillna(0.0)
        return pd.Series(0.0, index=idx)

    # ---- Syndrome 1: sepsis / infection burden -----------------------------
    temp_hi = _first_col(interim, ["vital_stemperature_max_8h", "vital_stemperature_last_8h"])
    temp_lo = _first_col(interim, ["vital_stemperature_min_8h", "vital_stemperature_last_8h"])
    sirs_temp = flag((temp_hi > 38.0) | (temp_lo < 36.0))
    pulse_hi = _first_col(interim, ["vital_spulse_max_8h", "vital_spulse_last_8h"])
    sirs_hr = flag(pulse_hi > 90.0)
    rr_hi = _first_col(interim, ["vital_srespirations_max_8h", "vital_srespirations_last_8h"])
    sirs_rr = flag(rr_hi > 20.0)
    wbc_hi = _first_col(interim, ["lab_wbc_max_8h", "lab_wbc_last_8h"])
    wbc_lo = _first_col(interim, ["lab_wbc_min_8h", "lab_wbc_last_8h"])
    if wbc_hi.isna().all():
        wbc_hi = _lookup_series(si_lookup, ["lab_wbc"], idx)
    if wbc_lo.isna().all():
        wbc_lo = wbc_hi
    sirs_wbc = flag((wbc_hi > 12.0) | (wbc_lo < 4.0))
    out["sepsis_sirs_score"] = _weighted_flag_score(
        [(sirs_temp, 1.0), (sirs_hr, 1.0), (sirs_rr, 1.0), (sirs_wbc, 1.0)], idx
    )
    sbp_lo = _first_col(interim, ["vital_sbpsystolic_min_8h", "vital_sbpsystolic_last_8h"])
    out["qsofa_score"] = _weighted_flag_score(
        [(flag(rr_hi >= 22.0), 1.0), (flag(sbp_lo <= 100.0), 1.0)], idx
    )
    lactate = _first_col(interim, ["lab_vlact_max_8h", "lab_vlact_last_8h"])
    out["lactate_high"] = flag(lactate > 2.0)
    out["sepsis_composite"] = _weighted_flag_score(
        [
            (out["sepsis_sirs_score"], 1.0),
            (out["qsofa_score"], 1.0),
            (out["lactate_high"], 2.0),
            (ahfs.get("ahfs_any_abx"), 2.0),
        ],
        idx,
    )
    out["sepsis_x_insulin"] = out["sepsis_composite"] * (
        ahfs["ahfs_insulin"] + 0.5 * ahfs["ahfs_sulfonylurea"]
    )
    neut = _first_col(interim, ["lab_neut_last_8h", "lab_neut_mean_8h"])
    if neut.isna().all():
        neut = _lookup_series(si_lookup, ["lab_aneut", "lab_neut"], idx)
    lymph = _first_col(interim, ["lab_lymph_last_8h", "lab_lymph_mean_8h"])
    if lymph.isna().all():
        lymph = _lookup_series(si_lookup, ["lab_alymp", "lab_lymph"], idx)
    out["nlr"] = neut / (lymph + 0.1)
    out["log_nlr"] = np.log1p(out["nlr"].clip(lower=0.0))

    # ---- Syndrome 2: hyperkalemia x CKD x IV insulin trap ------------------
    cr = _first_col(interim, ["lab_cr_last_8h", "lab_cr_mean_8h"])
    if cr.isna().all():
        cr = _lookup_series(si_lookup, ["lab_cr"], idx)
    sex = _num_col(interim, "demo_sex")
    female = (sex == 0).astype(float)
    female[sex.isna()] = np.nan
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
    egfr = pd.Series(egfr, index=idx)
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
    out["egfr_lt_30"] = flag(egfr < 30.0)
    out["egfr_lt_60"] = flag(egfr < 60.0)
    urea = _first_col(interim, ["lab_urea_last_8h", "lab_urea_mean_8h"])
    if urea.isna().all():
        urea = _lookup_series(si_lookup, ["lab_urea"], idx)
    out["urea_cr_ratio"] = urea / (cr / 88.4)

    k = _first_col(interim, ["lab_k_last_8h", "lab_k_mean_8h"])
    if k.isna().all():
        k = _lookup_series(si_lookup, ["lab_k"], idx)
    inv_egfr = 60.0 / egfr.clip(lower=10.0, upper=120.0)
    hyperk_flag = flag(k >= 5.2)
    drug_sum = (
        ahfs["ahfs_insulin"] + ahfs["ahfs_caloric_dextrose"] + ahfs["ahfs_k_binder_ammonia"]
    )
    out["hyperk_insulin_ckd_trap"] = hyperk_flag * flag(egfr < 45.0) * drug_sum
    out["k_x_inv_egfr_x_insulin"] = (k - 4.0).clip(lower=0.0) * inv_egfr * (
        ahfs["ahfs_insulin"] + 0.5 * insulin_admin
    )
    out["renal_insulin_load"] = (
        ahfs["ahfs_insulin"] + 0.5 * insulin_admin + ahfs["ahfs_sulfonylurea"]
    ) * inv_egfr

    # ---- Syndrome 3: glycogen depletion / alcohol / malnutrition -----------
    ast = _first_col(interim, ["lab_ast_last_8h", "lab_ast_max_8h"])
    if ast.isna().all():
        ast = _lookup_series(si_lookup, ["lab_ast"], idx)
    alt = _first_col(interim, ["lab_alt_last_8h", "lab_alt_max_8h"])
    if alt.isna().all():
        alt = _lookup_series(si_lookup, ["lab_alt"], idx)
    out["de_ritis_ast_alt"] = ast / (alt + 1.0)
    tbil = _first_col(interim, ["lab_tbil_last_8h", "lab_tbil_max_8h"])
    if tbil.isna().all():
        tbil = _lookup_series(si_lookup, ["lab_tbil"], idx)
    rinr = _first_col(interim, ["lab_rinr_last_8h", "lab_rinr_max_8h"])
    if rinr.isna().all():
        rinr = _lookup_series(si_lookup, ["lab_rinr", "lab_inr", "lab_ptinr", "lab_pt"], idx)
    alb = _first_col(interim, ["lab_alb_last_8h", "lab_alb_mean_8h"])
    if alb.isna().all():
        alb = _lookup_series(si_lookup, ["lab_alb"], idx)
    ca = _first_col(interim, ["lab_ca_last_8h", "lab_ca_mean_8h"])
    if ca.isna().all():
        ca = _lookup_series(si_lookup, ["lab_ca"], idx)
    out["glycogen_depletion_score"] = _weighted_flag_score(
        [
            (flag(tbil > 20.0), 1.0),
            (flag(rinr > 1.3), 1.0),
            (flag(alb < 32.0), 1.0),
            (flag(out["de_ritis_ast_alt"] > 2.0), 1.0),
            (oflag("order_ciwa"), 1.0),
            (ahfs["ahfs_thiamine_vitb"], 1.0),
        ],
        idx,
    )
    out["starvation_npo_score"] = _weighted_flag_score(
        [
            (oflag("order_diet_npo"), 2.0),
            (oflag("order_consult_dietitian"), 1.0),
            (oflag("order_consult_speech"), 1.0),
            (oflag("order_ciwa"), 1.0),
            (ahfs["ahfs_thiamine_vitb"], 1.0),
            (flag(alb < 32.0), 1.0),
            (flag(ca < 2.10), 1.0),
            (ahfs["ahfs_antiemetic_gi"], 1.0),
        ],
        idx,
    )
    out["starvation_x_insulin"] = out["starvation_npo_score"] * (
        ahfs["ahfs_insulin"] + 0.5 * ahfs["ahfs_sulfonylurea"]
    )

    # ---- Syndrome 4: acute hemodynamic acuity / hypoxia / bleed ------------
    pulse = _first_col(interim, ["vital_spulse_last_8h", "vital_spulse_max_8h"])
    sbp = _first_col(interim, ["vital_sbpsystolic_last_8h", "vital_sbpsystolic_min_8h"])
    dbp = _first_col(interim, ["vital_sbpdiastolic_last_8h"])
    out["shock_index"] = pulse / sbp.where(sbp > 0)
    out["age_shock_index"] = age * out["shock_index"]
    out["pulse_pressure"] = sbp - dbp
    hgb = _first_col(interim, ["lab_hgb_last_8h", "lab_hgb_min_8h"])
    if hgb.isna().all():
        hgb = _lookup_series(si_lookup, ["lab_hgb"], idx)
    out["acuity_bleed_score"] = _weighted_flag_score(
        [
            (_num_col(interim, "enc_pre_gim_icu").fillna(0.0), 1.0),
            (_num_col(interim, "from_ed_major").fillna(0.0), 1.0),
            (oflag("order_resp_oxygen"), 1.0),
            (oflag("order_trans_prbc"), 1.0),
            (flag(hgb < 90.0), 1.0),
            (flag(out["shock_index"] > 0.9), 1.0),
            (oflag("order_code_gmc"), 1.0),
        ],
        idx,
    )

    # ---- Syndrome 5: relative hypoglycemia & insulin-glucose coupling ------
    gluc_min = _first_col(
        interim, ["gluc_any_min_8h", "glur_min_8h", "glpoc_min_8h"]
    )
    base_gluc = _lookup_series(si_lookup, ["lab_glur", "lab_glpoc"], idx)
    if base_gluc.isna().all():
        # Fallback: normalized baseline glucose passthrough (still a
        # monotone relative-drop signal when SI recovery is unavailable).
        base_gluc = _first_col(
            interim, ["si_base_lab_glur", "si_base_lab_glpoc", "basep_lab_glur", "basep_lab_glpoc"]
        )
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

    for c in out.columns:
        blocks[c] = "syndromes"
    return out, blocks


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
            & (chunk["time"] <= AUX_WINDOW_HOURS)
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


def build_aux_targets_v2(
    glucose: pd.DataFrame,
    censor_times: pd.Series,
    ids: pd.Series,
    y: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Training-only 0-72 h supervision (hard + soft-threshold multitask).

    Keys (all ``float64`` arrays aligned to ``ids``):

    * ``has_glur_72h``          0/1 — any lab_glur drawn in 0-72 h.
    * ``log_min_glur_72h``      ``log1p(min_glur_72h)`` (NaN if unmeasured).
    * ``log_min_glpoc_72h``     ``log1p(min_glpoc_72h)`` (NaN if unmeasured).
    * ``aux_any_hypo_72h``      0/1 — min(glur or glpoc) < 4.0.
    * ``aux_soft_glur_lt5_72h`` 0/1 — min(glur) < 5.0.
    * ``aux_soft_any_lt45_72h`` 0/1 — min(glur or glpoc) < 4.5.
    * ``soft_target_72h``      1.0 if y==1; 0.30 if y==0 and
      (min_glur < 4.8 or min_glpoc < 4.0); else 0.0.
    * ``event_time_hr``        first hypo (glur/glpoc < 4.0) time, else censor.
    * ``censor_time_hr``        last observation time in [0.5, 72].
    """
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
    min_glpoc = glpoc.groupby("ENCOUNTER_NUM")["numeric_value"].min().reindex(idx)
    log_min_glur = np.log1p(min_glur)
    log_min_glpoc = np.log1p(min_glpoc)

    aux_any_hypo = pd.Series(0.0, index=idx)
    soft_glur = pd.Series(0.0, index=idx)
    soft_any45 = pd.Series(0.0, index=idx)
    any_min = pd.concat([min_glur, min_glpoc], axis=1).min(axis=1)
    for series, flag in (
        (any_min, "any"),
        (min_glur, "glur"),
    ):
        if flag == "any":
            aux_any_hypo[series < 4.0] = 1.0
            soft_any45[series < 4.5] = 1.0
        else:
            soft_glur[series < 5.0] = 1.0

    y_series = pd.Series(np.asarray(y, dtype=float).ravel(), index=idx)
    soft_target = y_series.copy()  # 1.0 for positives, 0.0 for negatives
    soft_neg = (y_series == 0) & ((min_glur < 4.8) | (min_glpoc < 4.0))
    soft_target[soft_neg] = 0.30

    hypo = pd.concat(
        [
            glur[glur["numeric_value"] < 4.0][["ENCOUNTER_NUM", "time"]],
            glpoc[glpoc["numeric_value"] < 4.0][["ENCOUNTER_NUM", "time"]],
        ],
        ignore_index=True,
    )
    first_hypo = (
        hypo.sort_values("time", kind="stable")
        .groupby("ENCOUNTER_NUM")["time"]
        .first()
        .reindex(idx)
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
class DatasetBundleV2:
    """Leakage-safe Stage 1 v2 modelling bundle (zero identifiers, zero PHI).

    ``X_train`` / ``X_valid`` are numeric-only 0-8 h + admission feature
    frames with identical columns; ``aux_train`` carries *training-only*
    0-72 h supervision for multi-task heads and is never exposed for
    validation rows.  ``glur_lt4_8h_*`` are deterministic 0-8 h admission
    floor flags.  ``syndrome_feature_names`` lists the high-order compounding
    syndrome + pharmacology features.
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
    syndrome_feature_names: List[str]


# ---------------------------------------------------------------------------
# Labels / medication pruning
# ---------------------------------------------------------------------------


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
    max_keep: int = 35,
) -> List[str]:
    """Top individual ``med_*`` columns by train support (>= 40 stays)."""
    meds = tables_by_split.get("train", {}).get("medications")
    if meds is None or meds.empty or "ENCOUNTER_NUM" not in meds.columns:
        return []
    threshold = 40 if n_train >= 400 else 3
    ranked: List[Tuple[int, str]] = []
    for c in meds.columns:
        if c in ("ENCOUNTER_NUM", "PATIENT_DK"):
            continue
        s = pd.to_numeric(meds[c], errors="coerce")
        cnt = int((s.fillna(0.0) > 0).sum())
        if cnt >= threshold:
            ranked.append((cnt, str(c)))
    ranked.sort(key=lambda t: (-t[0], t[1]))
    return [c for _, c in ranked[:max_keep]]


# ---------------------------------------------------------------------------
# Demographics + safe admission-time encounter features
# ---------------------------------------------------------------------------


def build_demo_features_v2(
    tables_by_split: Dict[str, Dict[str, pd.DataFrame]],
    enc_by_split: Dict[str, Optional[pd.DataFrame]],
    ids_by_split: Dict[str, pd.Series],
) -> Tuple[Dict[str, pd.DataFrame], Dict[str, str]]:
    """Aligned demographics + leakage-safe admission-time encounter features.

    ``FROM_LOCATION_SERVICE`` -> deterministic ED/ICU/surgery flags plus a
    train-fitted one-hot; ``FROM_UNIT`` -> top-8 units one-hot fit on train;
    ``FROM_SERVICE`` -> train-fitted one-hot; ``pre_gim_icu`` -> numeric.
    Discharge/outcome columns are never touched (whitelist projection in
    :func:`_load_encounters_split`).
    """
    n_train = len(ids_by_split.get("train", pd.Series(dtype="string")))
    tiny = n_train < 300
    cat_min = 2 if tiny else 20

    meta: Dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        ids = ids_by_split[split]
        m = pd.DataFrame({"ENCOUNTER_NUM": ids})
        for key in ("encounters", "demographics"):
            df = tables_by_split.get(split, {}).get(key)
            if df is not None and not df.empty and "ENCOUNTER_NUM" in df.columns:
                m = m.merge(df, on="ENCOUNTER_NUM", how="left", suffixes=("", f"_{key}"))
        enc = enc_by_split.get(split)
        if enc is not None and not enc.empty and "ENCOUNTER_NUM" in enc.columns:
            m = m.merge(enc, on="ENCOUNTER_NUM", how="left", suffixes=("", "_safe"))
            # Prefer the richer preproc/raw admission-time values.
            for col in ENCOUNTER_SAFE_COLUMNS:
                if col in m.columns and f"{col}_safe" in m.columns:
                    m[col] = m[f"{col}_safe"].fillna(m[col])
                    m = m.drop(columns=[f"{col}_safe"])
        m = m.set_index("ENCOUNTER_NUM").reindex(ids)
        meta[split] = m

    tr = meta["train"]
    va = meta["valid"]

    blocks: Dict[str, str] = {}
    parts: Dict[str, List[pd.DataFrame]] = {"train": [], "valid": []}
    for split, frame in (("train", tr), ("valid", va)):
        num = pd.DataFrame(index=frame.index)
        num["demo_age"] = pd.to_numeric(frame.get("age"), errors="coerce")
        num["demo_sex"] = _sex_to_numeric(frame.get("sex", pd.Series(index=frame.index)))
        # pre_gim_icu may come from the cohort encounters or the safe table.
        pic = (
            pd.to_numeric(frame["pre_gim_icu"], errors="coerce")
            if "pre_gim_icu" in frame.columns
            else pd.Series(np.nan, index=frame.index)
        )
        num["enc_pre_gim_icu"] = pic.fillna(0.0)
        if "no_housing" in frame.columns:
            nh = pd.to_numeric(frame["no_housing"], errors="coerce")
            if nh.notna().mean() >= 0.8:
                num["demo_no_housing"] = nh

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
        "from_ed_major", "from_ed_minor", "from_ed_intermediate", "from_icu", "from_surgery",
    ):
        blocks[c] = "demo"

    cat_specs = [
        ("marital", "demo_marital"),
        ("province", "demo_province"),
        ("language", "demo_language"),
        ("religion", "demo_religion"),
        ("FROM_SERVICE", "enc_service"),
        ("FROM_LOCATION_SERVICE", "from_loc"),
    ]
    for col, prefix in cat_specs:
        if col not in tr.columns:
            continue
        tr_d, va_d = _one_hot_pair(
            tr[col], va.get(col, pd.Series(index=va.index)), prefix=prefix, min_count=cat_min
        )
        parts["train"].append(tr_d)
        parts["valid"].append(va_d)
        for c in tr_d.columns:
            blocks[c] = "demo"

    # FROM_UNIT: top-8 units one-hot, fit on train.
    if "FROM_UNIT" in tr.columns:
        tr_u = tr["FROM_UNIT"].astype("string").fillna("__missing__")
        va_u = va["FROM_UNIT"].astype("string").fillna("__missing__") if "FROM_UNIT" in va.columns else pd.Series("__missing__", index=va.index)
        top_units = tr_u.value_counts().head(8).index.tolist()
        tr_u = tr_u.where(tr_u.isin(top_units), "other")
        va_u = va_u.where(va_u.isin(top_units), "other")
        for cat in top_units + ["other"]:
            safe = re.sub(r"\W+", "_", str(cat))[:24]
            name = f"from_unit_{safe}"
            parts["train"].append(pd.DataFrame({name: (tr_u == cat).astype(float)}, index=tr.index))
            parts["valid"].append(pd.DataFrame({name: (va_u == cat).astype(float)}, index=va.index))
            blocks[name] = "demo"

    out: Dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        frame = pd.concat(parts[split], axis=1)
        frame.index = ids_by_split[split]
        out[split] = _dedupe_columns(frame)
    blocks_final: Dict[str, str] = {}
    for c in out["train"].columns:
        base = c.split("__dup")[0]
        blocks_final[c] = blocks.get(base, "demo")
    return out, blocks_final


# ---------------------------------------------------------------------------
# 0-8 h glucose / lab / vital feature blocks (v1 proven summaries)
# ---------------------------------------------------------------------------


def _glucose_features(
    events: pd.DataFrame,
    ids: pd.Series,
    drifted: Set[str],
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    parts: List[pd.DataFrame] = []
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
    if "gluc_any_exp_weighted_last_8h" in out.columns:
        out["exp_weighted_last_gluc"] = out["gluc_any_exp_weighted_last_8h"]
    blocks: Dict[str, str] = {c: "glucose" for c in out.columns}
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
    for var in (v for v in EXTRA_LABS if v not in drifted):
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


# ---------------------------------------------------------------------------
# Per-split feature assembly
# ---------------------------------------------------------------------------


def _assemble_split_features_v2(
    split: str,
    ids: pd.Series,
    tables: Dict[str, pd.DataFrame],
    raw_tables: Dict[str, Optional[pd.DataFrame]],
    demo_feat: pd.DataFrame,
    keep_med_cols: Sequence[str],
    drifted: Set[str],
    si_scalers: Dict[str, Dict[str, float]],
    baseline_scale: str,
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, pd.Series], List[str]]:
    """Build one split's full feature frame (all inputs strictly 0-8 h / t=0)."""
    events = raw_tables.get("numeric")
    if events is None:
        events = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
    events, _ = clean_numeric_events(events, f"{split}:numeric_8h")

    parts: List[pd.DataFrame] = []
    blocks: Dict[str, str] = {}

    demo = demo_feat.reindex(ids).copy()
    parts.append(demo)
    for c in demo.columns:
        blocks[c] = "demo"

    si_feat, si_blocks, si_lookup = si_base_block(
        tables.get("baseline"), si_scalers, ids, drifted, baseline_scale
    )
    parts.append(si_feat)
    blocks.update(si_blocks)

    pharm, pharm_blocks = ahfs_rollup_block(
        tables.get("medications"), raw_tables.get("medication_admin"), ids, keep_med_cols
    )
    parts.append(pharm)
    blocks.update(pharm_blocks)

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

    orders = orders_block_v2(raw_tables.get("clinical_orders"), ids)
    parts.append(orders)
    for c in orders.columns:
        blocks[c] = "orders"

    interim = pd.concat(parts, axis=1)
    interim.index = ids
    interim = _dedupe_columns(interim)

    synd, synd_blocks = syndrome_block(interim, si_lookup)
    parts.append(synd)
    blocks.update(synd_blocks)

    feat = pd.concat(parts, axis=1)
    feat.index = ids
    feat = _dedupe_columns(feat)
    final_blocks: Dict[str, str] = {}
    for c in feat.columns:
        final_blocks[c] = blocks.get(c.split("__dup")[0], "unknown")
    feat = feat.apply(pd.to_numeric, errors="coerce")
    feat = feat.replace([np.inf, -np.inf], np.nan)

    pharm_and_syndrome = list(pharm.columns) + list(synd.columns)
    return feat, final_blocks, si_lookup, pharm_and_syndrome


# Names of the v1-proven trajectory features grouped under the syndrome
# umbrella per the v2 spec (relative hypoglycemia & temporal coupling).
_SYNDROME_UMBRELLA_NAMES: Tuple[str, ...] = (
    "gluc_drop_vs_base",
    "gluc_ratio_vs_base",
    "dextrose_x_low_gluc",
    "low_gluc_x_insulin",
    "insulin_on_borderline_gluc",
    "delta_gluc_post_insulin",
    "exp_weighted_last_gluc",
    "gluc_any_min_8h",
    "glur_min_8h",
    "glpoc_min_8h",
    "has_glur_8h",
    "glur_count_8h",
    "gluc_any_cv_8h",
    "gluc_any_slope_8h",
    "last_insulin_hour_8h",
    "insulin_late_window_4_8h",
    "lab_draw_intensity_8h",
    "npo_x_insulin",
    "ciwa_x_insulin",
)


# ---------------------------------------------------------------------------
# Main bundle loader
# ---------------------------------------------------------------------------


def load_stage1_bundle_v2(
    cohort_dir: Path,
    raw_data_dir: Path,
    preproc_data_dir: Optional[Path] = None,
    verbose: bool = True,
) -> DatasetBundleV2:
    """Build the Stage 1 v2 modelling bundle from HDN cohort + raw tables.

    Privacy: reads only ``train``/``valid`` (never ``test/``), never prints
    identifiers, and keeps every ``X`` feature inside the 0-8 h window or at
    admission time (``t = 0``).
    """
    cohort_dir = Path(cohort_dir)
    raw_data_dir = Path(raw_data_dir)
    preproc = Path(preproc_data_dir) if preproc_data_dir is not None else None

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    # --- cohort tables -------------------------------------------------------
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

    # --- raw tables (0-8 h) + presence ----------------------------------------
    presence: Dict[str, Dict[str, Any]] = {s: {} for s in SPLITS}
    raw_by_split: Dict[str, Dict[str, Optional[pd.DataFrame]]] = {}
    for s in SPLITS:
        raw_by_split[s] = load_raw_split(raw_data_dir, s, presence[s])

    # --- safe admission-time encounters (preproc > raw > cohort) --------------
    enc_by_split = {
        s: _load_encounters_split(preproc, raw_data_dir, cohort_dir, s) for s in SPLITS
    }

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

    # --- train-only 0-72 h auxiliary pass --------------------------------------
    aux_numeric_path = raw_data_dir / "train" / "train_numeric_variables.csv"
    glucose_72h, censor_times = _read_numeric_chunks_aux(aux_numeric_path)

    # --- drift pruning ----------------------------------------------------------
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
        f"[bundle-v2] stays train={n_by_split['train']} valid={n_by_split['valid']} | "
        f"drift-dropped variables: {len(drifted)}"
    )

    # --- SI scaler recovery (train-fitted, against raw 0-8 h SI events) --------
    cohort_base_train = tables_by_split.get("train", {}).get("baseline")
    baseline_scale = detect_baseline_scale(cohort_base_train)
    cleaned_train_events, _ = clean_numeric_events(
        raw_by_split["train"]["numeric"], "train:numeric_8h"
    )
    si_scalers = recover_si_scalers_from_events(cohort_base_train, cleaned_train_events)

    # Secondary pairing (cohort normalized x raw *SI* baseline) only when the
    # raw baseline table is genuinely in SI units; on HDN the raw baseline is
    # [0,1]-normalized and this path must NOT be trusted.
    raw_base_scale = detect_baseline_scale(raw_by_split["train"]["baseline_values"])
    if raw_base_scale == "si":
        pair_scalers = recover_si_scalers(
            cohort_base_train, raw_by_split["train"]["baseline_values"]
        )
        for col, sc in pair_scalers.items():
            si_scalers.setdefault(col, sc)
    n_rel = sum(1 for v in si_scalers.values() if _reliable(v))
    log(
        f"[bundle-v2] cohort baseline scale: {baseline_scale} (raw: {raw_base_scale}) | "
        f"SI scalers recovered: {len(si_scalers)} (reliable: {n_rel})"
    )

    # --- demographics + safe encounter features (train-fitted one-hot) ---------
    demo_feat, _ = build_demo_features_v2(tables_by_split, enc_by_split, ids_by_split)

    # --- medications pruning (train counts only) --------------------------------
    keep_med_cols = _med_columns_to_keep(tables_by_split, n_by_split["train"])
    log(f"[bundle-v2] top medication columns kept: {len(keep_med_cols)}")

    # --- per-split feature assembly ---------------------------------------------
    feats: Dict[str, pd.DataFrame] = {}
    blocks_by_split: Dict[str, Dict[str, str]] = {}
    pharm_syndrome_names: List[str] = []
    for s in SPLITS:
        feat, blocks, _, ps = _assemble_split_features_v2(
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
        if s == "train":
            pharm_syndrome_names = ps

    # --- align valid to train columns; drop IDs / all-NaN -----------------------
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
    log(
        f"[bundle-v2] feature matrix: {X_train.shape[1]} columns x {len(X_train)} train stays"
    )

    # --- deterministic 0-8 h admission floor flags ------------------------------
    floor_flags = {}
    for s in SPLITS:
        events = raw_by_split[s]["numeric"]
        if events is None:
            events = pd.DataFrame(columns=["ENCOUNTER_NUM", "variable", "time", "numeric_value"])
        cleaned, _ = clean_numeric_events(events, f"{s}:numeric_8h")
        floor_flags[s] = _floor_flags(cleaned, ids_by_split[s])

    # --- train-only auxiliary targets (0-72 h) ------------------------------------
    aux_train = build_aux_targets_v2(glucose_72h, censor_times, ids_by_split["train"], y["train"])

    # --- feature groups ------------------------------------------------------------
    feature_groups: Dict[str, List[str]] = {}
    for c in X_train.columns:
        grp = blocks_by_split["train"].get(c, "unknown")
        feature_groups.setdefault(grp, []).append(c)

    # --- syndrome + pharmacology feature names --------------------------------------
    final_cols = set(X_train.columns)
    syndrome_names: List[str] = []
    seen: Set[str] = set()
    for name in pharm_syndrome_names + list(_SYNDROME_UMBRELLA_NAMES):
        if name in final_cols and name not in seen:
            syndrome_names.append(name)
            seen.add(name)
    log(f"[bundle-v2] syndrome + pharmacology features: {len(syndrome_names)}")

    log(
        f"[bundle-v2] positives train={int(y['train'].sum())} valid={int(y['valid'].sum())} | "
        f"glur<4 floor train={int(floor_flags['train'].sum())} "
        f"valid={int(floor_flags['valid'].sum())}"
    )

    return DatasetBundleV2(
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
        syndrome_feature_names=syndrome_names,
    )
