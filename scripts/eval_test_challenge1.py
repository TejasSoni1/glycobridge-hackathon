#!/usr/bin/env python3
"""Zero-PHI Test Set Evaluator for Track 1 (Diabetes 0-72h Hypoglycemia).

Evaluates Stage 1 test predictions (`test_predictions.csv`) against the official
released test labels (`test_labels_challenge1.csv`, 272 rows x 2 cols:
`encounter_num`, `label`).

PRIVACY (ZERO-PHI, NON-NEGOTIABLE):
- NEVER prints, logs, or saves any `encounter_num`, `PATIENT_DK`, or per-row
  predictions/labels.
- Outputs ONLY aggregate statistical metrics (AUROC, AUPRC, Brier, ECE, O/E,
  confusion counts, calibration bins, bootstrap 95% CIs).

Usage on HDN VM:
    # Step 1: Generate test predictions if not already done
    python ~/hdn_stage1_champion.py --score-test

    # Step 2: Evaluate against released test_labels_challenge1.csv
    python ~/eval_test_challenge1.py \
        --labels ~/path/to/test_labels_challenge1.csv \
        --preds ~/outputs/stage1_champion/test_predictions.csv

    # Or let the script auto-discover test_labels_challenge1.csv under ~ and ~/gcs:
    python ~/eval_test_challenge1.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
    roc_curve,
)


def _norm_id(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    return s.str.replace(r"\.0$", "", regex=True)


def _parse_bool_label(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int).to_numpy()
    if pd.api.types.is_numeric_dtype(series):
        vals = pd.to_numeric(series, errors="coerce")
        if vals.isna().any():
            raise ValueError("Label column contains NaN numeric values.")
        uniq = set(vals.unique().tolist())
        if not uniq.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(f"Unexpected numeric label values: {sorted(uniq)}")
        return vals.astype(int).to_numpy()
    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0, "yes": 1, "no": 0})
    )
    if mapped.isna().any():
        bad = series[mapped.isna()].astype(str).unique()[:5].tolist()
        raise ValueError(f"Unparseable boolean labels (sample values): {bad}")
    return mapped.astype(int).to_numpy()


def _find_col(columns: List[str], candidates: Tuple[str, ...]) -> Optional[str]:
    lower_map = {c.strip().lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def discover_labels_file() -> Optional[Path]:
    home = Path.home()
    candidates = [
        home / "test_labels_challenge1.csv",
        home / "gcs" / "test_labels_challenge1.csv",
        home / "gcs" / "raw-data" / "test" / "test_labels_challenge1.csv",
        home / "gcs" / "pre-processed" / "test" / "test_labels_challenge1.csv",
        home / "outputs" / "cohort" / "test" / "test_labels_challenge1.csv",
    ]
    for p in candidates:
        if p.is_file():
            return p
    for root in (home, home / "gcs"):
        if root.exists():
            matches = sorted(root.rglob("*test_labels_challenge1*"))
            for m in matches:
                if m.is_file() and m.suffix.lower() in (".csv", ".tsv", ".parquet"):
                    return m
    return None


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(path, sep=sep, dtype=str, low_memory=False)


def compute_ece(y: np.ndarray, p: np.ndarray, n_bins: int = 5) -> Tuple[float, List[Dict[str, Any]]]:
    """Quantile-binned Expected Calibration Error (safe for small n=272)."""
    edges = np.quantile(p, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        obs = float(np.mean(y))
        pred = float(np.mean(p))
        return abs(obs - pred), [{"bin": 1, "n": int(len(y)), "n_pos": int(y.sum()), "mean_pred": pred, "obs_rate": obs}]

    bin_ids = np.digitize(p, edges[1:-1], right=True)
    ece = 0.0
    bins_out: List[Dict[str, Any]] = []
    n_total = float(len(y))
    for b in range(len(edges) - 1):
        mask = bin_ids == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mean_p = float(p[mask].mean())
        obs_r = float(y[mask].mean())
        ece += (cnt / n_total) * abs(obs_r - mean_p)
        bins_out.append({
            "bin": b + 1,
            "n": cnt,
            "n_pos": int(y[mask].sum()),
            "p_min": float(p[mask].min()),
            "p_max": float(p[mask].max()),
            "mean_pred": mean_p,
            "obs_rate": obs_r,
        })
    return float(ece), bins_out


def stratified_bootstrap_ci(
    y: np.ndarray,
    p: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return {"auroc_ci95": (float("nan"), float("nan")), "auprc_ci95": (float("nan"), float("nan"))}

    aurocs = np.empty(n_boot, dtype=float)
    auprcs = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = np.concatenate([
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
        ])
        yb = y[idx]
        pb = p[idx]
        aurocs[i] = roc_auc_score(yb, pb)
        auprcs[i] = average_precision_score(yb, pb)
    return {
        "auroc_ci95": (float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))),
        "auprc_ci95": (float(np.percentile(auprcs, 2.5)), float(np.percentile(auprcs, 97.5))),
    }


def threshold_row(y: np.ndarray, p: np.ndarray, thr: float, name: str) -> Dict[str, Any]:
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    nns = (tp + fp) / tp if tp > 0 else float("inf")
    return {
        "name": name,
        "threshold": float(thr),
        "alert_rate": float((tp + fp) / len(y)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "nns": None if not np.isfinite(nns) else float(nns),
    }


def evaluate_one(labels_df: pd.DataFrame, preds_path: Path, n_boot: int, seed: int) -> Dict[str, Any]:
    pred_df = load_table(preds_path)
    id_col = _find_col(list(pred_df.columns), ("encounter_num", "stay_id", "id"))
    prob_col = _find_col(
        list(pred_df.columns),
        ("predicted_probability", "prob", "probability", "y_pred", "score", "prediction", "pred"),
    )
    if id_col is None or prob_col is None:
        raise ValueError(
            f"Could not locate ID/probability columns in {preds_path.name}. "
            f"Found columns: {list(pred_df.columns)}"
        )

    p_clean = pd.DataFrame({
        "_id": _norm_id(pred_df[id_col]),
        "_p": pd.to_numeric(pred_df[prob_col], errors="coerce"),
    })
    if p_clean["_id"].duplicated().any():
        raise ValueError(f"Duplicate encounter_num rows found in {preds_path.name}")
    if p_clean["_p"].isna().any():
        raise ValueError(f"Non-numeric/NaN probabilities found in {preds_path.name}")

    merged = labels_df.merge(p_clean, on="_id", how="inner")
    n_labels = len(labels_df)
    n_preds = len(p_clean)
    n_matched = len(merged)
    if n_matched != n_labels:
        raise ValueError(
            f"Alignment mismatch for {preds_path.name}: labels={n_labels}, preds={n_preds}, matched={n_matched}."
        )

    y = merged["_y"].to_numpy(dtype=int)
    p = np.clip(merged["_p"].to_numpy(dtype=float), 0.0, 1.0)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    prev = float(n_pos / len(y))

    auroc = float(roc_auc_score(y, p)) if 0 < n_pos < len(y) else float("nan")
    auprc = float(average_precision_score(y, p)) if n_pos > 0 else float("nan")
    auprc_lift = float(auprc / prev) if prev > 0 and np.isfinite(auprc) else float("nan")
    brier = float(brier_score_loss(y, p))
    brier_null = float(prev * (1.0 - prev))
    bss = float(1.0 - brier / brier_null) if brier_null > 0 else float("nan")
    ll = float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
    ece5, bins5 = compute_ece(y, p, n_bins=5)
    ece10, _ = compute_ece(y, p, n_bins=10)
    expected_events = float(p.sum())
    oe_ratio = float(n_pos / expected_events) if expected_events > 0 else float("nan")

    boot = stratified_bootstrap_ci(y, p, n_boot=n_boot, seed=seed)

    # Mann-Whitney U test on class separation
    mwu_p = float("nan")
    if n_pos > 0 and n_neg > 0:
        mwu_p = float(mannwhitneyu(p[y == 1], p[y == 0], alternative="greater").pvalue)

    # Operating points
    ops: List[Dict[str, Any]] = []
    for thr in (0.02, 0.03, 0.05, 0.10, 0.15):
        ops.append(threshold_row(y, p, thr, f"p >= {thr:.2f}"))

    # Top-K% capture
    for pct in (10, 20, 30):
        thr = float(np.quantile(p, 1.0 - pct / 100.0))
        ops.append(threshold_row(y, p, thr, f"Top {pct}% risk"))

    # Youden-J optimal (descriptive only — never tune on test!)
    if 0 < n_pos < len(y):
        fpr, tpr, thrs = roc_curve(y, p)
        j_idx = int(np.argmax(tpr - fpr))
        ops.append(threshold_row(y, p, float(thrs[j_idx]), "Youden-J (post-hoc)"))

    # Rank capture of positives (aggregate quantiles of percentile rank, zero IDs)
    ranks = pd.Series(p).rank(pct=True).to_numpy()
    pos_pct_ranks = np.sort(ranks[y == 1])[::-1].tolist() if n_pos > 0 else []

    return {
        "model_file": preds_path.name,
        "n_eval": int(len(y)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": prev,
        "auroc": auroc,
        "auroc_ci95": list(boot["auroc_ci95"]),
        "auprc": auprc,
        "auprc_ci95": list(boot["auprc_ci95"]),
        "auprc_lift_over_prevalence": auprc_lift,
        "brier": brier,
        "brier_null": brier_null,
        "brier_skill_score": bss,
        "log_loss": ll,
        "ece_5bin": ece5,
        "ece_10bin": ece10,
        "observed_events": n_pos,
        "expected_events": expected_events,
        "oe_ratio": oe_ratio,
        "mann_whitney_p_one_sided": mwu_p,
        "pred_dist_all": {
            "mean": float(p.mean()),
            "p05": float(np.percentile(p, 5)),
            "p50": float(np.percentile(p, 50)),
            "p95": float(np.percentile(p, 95)),
        },
        "pred_dist_pos": {
            "mean": float(p[y == 1].mean()) if n_pos > 0 else None,
            "p25": float(np.percentile(p[y == 1], 25)) if n_pos > 0 else None,
            "p50": float(np.percentile(p[y == 1], 50)) if n_pos > 0 else None,
            "p75": float(np.percentile(p[y == 1], 75)) if n_pos > 0 else None,
        },
        "pred_dist_neg": {
            "mean": float(p[y == 0].mean()) if n_neg > 0 else None,
            "p25": float(np.percentile(p[y == 0], 25)) if n_neg > 0 else None,
            "p50": float(np.percentile(p[y == 0], 50)) if n_neg > 0 else None,
            "p75": float(np.percentile(p[y == 0], 75)) if n_neg > 0 else None,
        },
        "positive_percentile_ranks_desc": [round(float(x), 4) for x in pos_pct_ranks],
        "calibration_bins_5": bins5,
        "operating_points": ops,
    }


def print_report(res: Dict[str, Any]) -> None:
    print("=" * 86)
    print(f"TRACK 1 TEST EVALUATION (ZERO-PHI AGGREGATE ONLY) — {res['model_file']}")
    print("=" * 86)
    print(
        f"Cohort      : n={res['n_eval']} | positives={res['n_pos']} ({res['prevalence']*100:.2f}%) | "
        f"negatives={res['n_neg']}"
    )
    ci_r = res["auroc_ci95"]
    ci_p = res["auprc_ci95"]
    print(f"AUROC       : {res['auroc']:.4f}  (95% bootstrap CI: [{ci_r[0]:.4f}, {ci_r[1]:.4f}])")
    print(
        f"AUPRC       : {res['auprc']:.4f}  (95% bootstrap CI: [{ci_p[0]:.4f}, {ci_p[1]:.4f}]) | "
        f"lift vs prevalence: {res['auprc_lift_over_prevalence']:.2f}x"
    )
    print(
        f"Brier Score : {res['brier']:.5f}  (null={res['brier_null']:.5f}, skill={res['brier_skill_score']:+.3f}) | "
        f"LogLoss={res['log_loss']:.4f}"
    )
    print(
        f"Calibration : ECE(5-bin)={res['ece_5bin']:.4f} | ECE(10-bin)={res['ece_10bin']:.4f} | "
        f"O/E={res['oe_ratio']:.2f} ({res['observed_events']} obs vs {res['expected_events']:.2f} exp)"
    )
    print(f"Separation  : one-sided Mann-Whitney U p = {res['mann_whitney_p_one_sided']:.4g}")

    dp = res["pred_dist_pos"]
    dn = res["pred_dist_neg"]
    if dp["mean"] is not None:
        print(
            f"Preds (Pos) : mean={dp['mean']:.4f} | p25/p50/p75={dp['p25']:.4f} / {dp['p50']:.4f} / {dp['p75']:.4f}"
        )
    if dn["mean"] is not None:
        print(
            f"Preds (Neg) : mean={dn['mean']:.4f} | p25/p50/p75={dn['p25']:.4f} / {dn['p50']:.4f} / {dn['p75']:.4f}"
        )
    if res["positive_percentile_ranks_desc"]:
        ranks_str = ", ".join(f"{r*100:.1f}%" for r in res["positive_percentile_ranks_desc"])
        print(f"Pos Ranks   : [{ranks_str}]  (100% = highest predicted risk)")

    print("\n--- Operating Points ---")
    print(f"{'Rule':<22} {'Thr':>7} {'Alert%':>7} {'TP':>4} {'FP':>4} {'FN':>4} {'TN':>4} {'Sens':>7} {'Spec':>7} {'PPV':>7} {'NNS':>6}")
    for row in res["operating_points"]:
        nns_s = f"{row['nns']:6.1f}" if row["nns"] is not None else "   inf"
        print(
            f"{row['name']:<22} {row['threshold']:7.4f} {row['alert_rate']*100:6.1f}% "
            f"{row['tp']:4d} {row['fp']:4d} {row['fn']:4d} {row['tn']:4d} "
            f"{row['sensitivity']*100:6.1f}% {row['specificity']*100:6.1f}% {row['ppv']*100:6.1f}% {nns_s}"
        )

    print("\n--- Calibration Quintiles (5 bins) ---")
    print(f"{'Bin':>3} {'N':>5} {'Pos':>5} {'Pred Range':>18} {'Mean Pred':>10} {'Obs Rate':>10}")
    for b in res["calibration_bins_5"]:
        rng_s = f"[{b['p_min']:.4f}, {b['p_max']:.4f}]"
        print(f"{b['bin']:3d} {b['n']:5d} {b['n_pos']:5d} {rng_s:>18} {b['mean_pred']*100:9.2f}% {b['obs_rate']*100:9.2f}%")


def check_cohort_concordance(labels_df: pd.DataFrame, cohort_labels_path: Path) -> None:
    if not cohort_labels_path.is_file():
        return
    cdf = load_table(cohort_labels_path)
    id_col = _find_col(list(cdf.columns), ("encounter_num",))
    tgt_col = _find_col(list(cdf.columns), ("hypo_72h", "label"))
    if not id_col or not tgt_col:
        return
    c_clean = pd.DataFrame({
        "_id": _norm_id(cdf[id_col]),
        "_cy": _parse_bool_label(cdf[tgt_col]),
    })
    m = labels_df.merge(c_clean, on="_id", how="inner")
    if len(m) == 0:
        return
    agree = int((m["_y"] == m["_cy"]).sum())
    print(
        f"\n[concordance vs cohort.py test/labels.csv] matched={len(m)}/{len(labels_df)} | "
        f"exact agreement={agree}/{len(m)} ({agree/len(m)*100:.2f}%) | "
        f"official_pos={int(m['_y'].sum())} vs cohort_pos={int(m['_cy'].sum())}"
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-PHI evaluator for Track 1 test_labels_challenge1.")
    parser.add_argument("--labels", type=str, default=None, help="Path to test_labels_challenge1.csv")
    parser.add_argument(
        "--preds",
        type=str,
        nargs="+",
        default=[str(Path.home() / "outputs" / "stage1_champion" / "test_predictions.csv")],
        help="One or more prediction CSV files (columns: encounter_num, predicted_probability)",
    )
    parser.add_argument(
        "--cohort-labels",
        type=str,
        default=str(Path.home() / "outputs" / "cohort" / "test" / "labels.csv"),
        help="Optional cohort.py test labels path for aggregate concordance check",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=str(Path.home() / "outputs" / "stage1_champion" / "test_eval_metrics.json"),
        help="Path to write aggregate zero-PHI JSON metrics",
    )
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap resamples for 95% CIs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args(argv)

    labels_path = Path(args.labels).expanduser() if args.labels else discover_labels_file()
    if labels_path is None or not labels_path.is_file():
        print(
            "[error] Could not find test_labels_challenge1.csv automatically.\n"
            "Pass it explicitly, e.g.:\n"
            "  python ~/eval_test_challenge1.py --labels ~/gcs/test_labels_challenge1.csv",
            file=sys.stderr,
        )
        return 2

    raw_labels = load_table(labels_path)
    id_col = _find_col(list(raw_labels.columns), ("encounter_num", "stay_id", "id"))
    lbl_col = _find_col(list(raw_labels.columns), ("label", "hypo_72h", "y_true", "target"))
    if id_col is None or lbl_col is None:
        print(f"[error] Expected (encounter_num, label) in {labels_path}, found {list(raw_labels.columns)}", file=sys.stderr)
        return 2

    labels_df = pd.DataFrame({
        "_id": _norm_id(raw_labels[id_col]),
        "_y": _parse_bool_label(raw_labels[lbl_col]),
    })
    if labels_df["_id"].duplicated().any():
        print("[error] Duplicate encounter_num entries in labels file.", file=sys.stderr)
        return 2

    print(f"[eval] labels file : {labels_path} ({len(labels_df)} rows, {int(labels_df['_y'].sum())} positives)")
    check_cohort_concordance(labels_df, Path(args.cohort_labels).expanduser())

    results: List[Dict[str, Any]] = []
    for pred_str in args.preds:
        pred_path = Path(pred_str).expanduser()
        if not pred_path.is_file():
            print(f"[warn] predictions file not found: {pred_path} (run `python ~/hdn_stage1_champion.py --score-test` first)")
            continue
        res = evaluate_one(labels_df, pred_path, n_boot=args.n_boot, seed=args.seed)
        print_report(res)
        results.append(res)

    if not results:
        return 1

    out_json = Path(args.output_json).expanduser()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"results": results}, indent=2))
    print(f"\n[eval] zero-PHI metrics saved to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
