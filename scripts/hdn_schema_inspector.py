"""Zero-PHI Schema & Structure Inspector for HDN GIM (Diabetes Track).

Paste or run this inside your HDN Jupyter workspace (~/gcs/).
STRICT PRIVACY DESIGN:
- Inspects ONLY `raw-data/train/` and `pre-processed/` (NEVER `test/`).
- NEVER prints patient IDs, raw rows, or single-patient min/max values.
- Prints ONLY: filenames, column names, dtypes, aggregate row/encounter counts,
  missingness %, p01/p50/p99 quantiles (to detect SI units vs [0,1] scaling),
  and high-frequency (>20 rows) categorical/variable dictionary names.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
import pandas as pd

BASE = Path.home() / "gcs"
TRAIN_DIR = BASE / "raw-data" / "train"
PREPROC_DIR = BASE / "pre-processed"


def inspect_table(path: Path) -> None:
    print("=" * 80)
    print(f"FILE: {path.relative_to(BASE)}")
    if path.suffix == ".csv":
        df = pd.read_csv(path, low_memory=False)
    elif path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        print("  (skipped non-tabular file)")
        return

    id_col = df.columns[0]
    n_rows = len(df)
    n_ids = df[id_col].nunique(dropna=True)
    rows_per_id = n_rows / max(n_ids, 1)
    print(f"SHAPE: {n_rows:,} rows x {df.shape[1]} cols | unique `{id_col}`: {n_ids:,} | avg rows/ID: {rows_per_id:.2f}")
    print("\nCOLUMNS:")
    for col in df.columns:
        s = df[col]
        miss = s.isna().mean() * 100
        dtype = str(s.dtype)
        extra = ""
        if col == id_col:
            extra = "[ID column - values suppressed]"
        elif pd.api.types.is_numeric_dtype(s):
            valid = s.dropna()
            if len(valid) >= 20:
                q01, q50, q99 = valid.quantile([0.01, 0.50, 0.99])
                n_neg = int((valid < 0).sum())
                extra = f"p01={q01:.4g}, p50={q50:.4g}, p99={q99:.4g}, n_neg={n_neg}"
            else:
                extra = "(<20 non-null values - suppressed)"
        else:
            nunique = s.nunique(dropna=True)
            vc = s.value_counts(dropna=True)
            safe_vc = vc[vc >= 20]
            if nunique <= 40:
                extra = f"nunique={nunique} | common(>=20): {list(safe_vc.index[:25])}"
            else:
                extra = f"nunique={nunique} | top20(>=20): {list(safe_vc.index[:20])}"
        print(f"  - {col} ({dtype}) | miss={miss:.1f}% | {extra}")


def main() -> None:
    print("PRE-PROCESSED FILES:")
    if PREPROC_DIR.exists():
        for p in sorted(PREPROC_DIR.rglob("*")):
            if p.is_file():
                print(f"  - {p.relative_to(BASE)} ({p.stat().st_size / 1e6:.2f} MB)")
    else:
        print("  (none)")

    print("\n--- RAW TRAIN TABLES ---")
    for p in sorted(TRAIN_DIR.glob("*.csv")):
        inspect_table(p)

    # Also inspect schema (columns + p01/p50/p99) of train files in pre-processed if any
    if PREPROC_DIR.exists():
        pre_train = [
            p for p in sorted(PREPROC_DIR.rglob("*"))
            if p.is_file()
            and p.suffix in {".csv", ".parquet"}
            and "test" not in p.name.lower()
            and "train" in str(p.relative_to(PREPROC_DIR)).lower()
        ]
        if pre_train:
            print("\n--- PRE-PROCESSED TRAIN TABLES ---")
            for p in pre_train[:6]:
                inspect_table(p)


if __name__ == "__main__":
    main()
