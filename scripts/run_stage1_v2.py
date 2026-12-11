#!/usr/bin/env python3
"""Stage 1 Arena v2 runner — Track 1 (Diabetes 0-72 h hypoglycaemia).

Runs the five v2 model families (V1 super-hurdle, V2 boosted syndrome
ensemble, V3 soft-label distillation, V4 survival + spline, V5 fixed Platt
super-ensemble) on the GIM cohort and writes a zero-PHI leaderboard plus the
portable Stage 2 hand-off.

Usage (HDN VM or laptop)::

    python scripts/run_stage1_v2.py \
        --cohort-dir ~/outputs/cohort \
        --raw-data-dir ~/gcs/raw-data \
        --preproc-data-dir ~/gcs/pre-processed \
        --output-dir ~/outputs/stage1_arena_v2 \
        --splits 5 --seed 42

Privacy
-------
* Reads only ``train``/``valid``; ``test/`` is never touched.
* Never prints ``ENCOUNTER_NUM``, ``PATIENT_DK`` or any raw row.
* Artifacts carry aggregate metrics, feature names and model weights only —
  no per-stay predictions, no identifiers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import warnings  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    from stage1_v2.features_v2 import load_stage1_bundle_v2, make_cv_splits
except Exception as exc:  # pragma: no cover - contract module missing
    raise SystemExit(
        f"[fatal] stage1_v2/features_v2.py is required: {exc}. "
        "It must sit next to this runner inside scripts/stage1_v2/."
    )

from stage1_v2.models_v2 import (  # noqa: E402
    MODELS,
    SUPER_ENSEMBLE,
    active_boosting_libraries,
    audit_syndrome_features,
    compute_metrics,
    export_portable_model,
)

METRIC_COLS = [
    "cv_auroc",
    "cv_auprc",
    "cv_brier",
    "cv_ece",
    "cv_incident_auroc",
    "val_auroc",
    "val_auprc",
    "val_brier",
    "val_ece",
    "val_incident_auroc",
]

ARTIFACT_NAMES = [
    "leaderboard_v2.csv",
    "oof_summary_v2.json",
    "syndrome_feature_audit.csv",
    "arena_v2_summary.md",
    "arena_v2_roc_cal.png",
    "si_scalers.json",
    "conformal_calibration.json",
    "stage2_portable_model.json",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _json_safe(obj: Any, max_list: int = 400) -> Any:
    """Recursively convert numpy / sklearn objects into JSON-safe values."""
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
    if isinstance(obj, (datetime,)):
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


def _prob_stats(p: Any) -> Dict[str, Any]:
    arr = np.asarray(p, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0, "min": None, "max": None, "mean": None, "std": None, "p50": None}
    return {
        "n": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p50": float(np.median(arr)),
    }


def _leaderboard_row(result: Dict[str, Any], bundle: Any) -> Dict[str, Any]:
    y_tr = np.asarray(bundle.y_train).ravel()
    y_va = np.asarray(bundle.y_valid).ravel()
    cv = compute_metrics(y_tr, result["oof_prob"], getattr(bundle, "adm_hypo_train", None))
    va = compute_metrics(y_va, result["valid_prob"], getattr(bundle, "adm_hypo_valid", None))
    row: Dict[str, Any] = {"model": result["name"]}
    for key in ("auroc", "auprc", "brier", "ece", "incident_auroc"):
        row[f"cv_{key}"] = cv.get(key, float("nan"))
        row[f"val_{key}"] = va.get(key, float("nan"))
    row["cv_calibration_slope"] = cv.get("calibration_slope", float("nan"))
    row["val_calibration_slope"] = va.get("calibration_slope", float("nan"))
    row["runtime_s"] = result.get("extra", {}).get("runtime_s")
    return row


def _print_leaderboard(rows: List[Dict[str, Any]]) -> None:
    header = (
        f"{'Model':<36}{'CV AUROC':>9}{'CV AUPRC':>9}{'CV Brier':>9}{'CV ECE':>8}"
        f"{'CV Inc':>8}{'VAL AUROC':>10}{'VAL AUPRC':>10}{'VAL Brier':>10}"
        f"{'VAL ECE':>8}{'VAL Inc':>8}"
    )
    print("\n" + "=" * len(header))
    print("STAGE 1 ARENA v2 LEADERBOARD (zero-PHI: aggregate metrics only)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for r in sorted(
        rows, key=lambda x: -(x["cv_auroc"] if np.isfinite(x["cv_auroc"]) else -1.0)
    ):
        print(
            f"{r['model']:<36}"
            f"{_fmt(r['cv_auroc']):>9}{_fmt(r['cv_auprc']):>9}{_fmt(r['cv_brier']):>9}"
            f"{_fmt(r['cv_ece']):>8}{_fmt(r['cv_incident_auroc']):>8}"
            f"{_fmt(r['val_auroc']):>10}{_fmt(r['val_auprc']):>10}"
            f"{_fmt(r['val_brier']):>10}{_fmt(r['val_ece']):>8}"
            f"{_fmt(r['val_incident_auroc']):>8}"
        )
    print("=" * len(header) + "\n")


def _print_syndrome_audit(audit: pd.DataFrame, top_n: int = 20) -> None:
    print("\n" + "=" * 96)
    print("TOP SYNDROME & PHARMACOLOGY FEATURES — TRAIN UNIVARIATE AUROC (zero-PHI)")
    print("=" * 96)
    if audit is None or audit.empty:
        print("(no syndrome / pharmacology-named features detected in this bundle)")
        print("=" * 96 + "\n")
        return
    print(
        f"{'Feature':<52}{'Group':<16}{'AUROC':>8}{'TrCov':>8}{'VaCov':>8}"
        f"{'MeanPos':>10}{'MeanNeg':>10}"
    )
    print("-" * 96)
    for _, r in audit.head(top_n).iterrows():
        print(
            f"{str(r['feature'])[:50]:<52}{str(r.get('group', ''))[:14]:<16}"
            f"{_fmt(r['auc']):>8}{float(r.get('train_nonnull_pct', 0)):>8.0%}"
            f"{float(r.get('valid_nonnull_pct', 0)):>8.0%}"
            f"{_fmt(r.get('mean_pos')):>10}{_fmt(r.get('mean_neg')):>10}"
        )
    print("=" * 96 + "\n")


def _plot_roc_calibration(
    results: List[Dict[str, Any]], bundle: Any, best_name: str, out_path: Path
) -> None:
    from sklearn.metrics import roc_curve

    fig, (ax_roc, ax_cal) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    y = np.asarray(bundle.y_train).ravel()
    for r in results:
        p = np.asarray(r["oof_prob"], dtype=float)
        if len(np.unique(y)) == 2:
            fpr, tpr, _ = roc_curve(y, p)
            ax_roc.plot(fpr, tpr, lw=1.4, label=r["name"])
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("ROC (CV out-of-fold)")
    ax_roc.legend(fontsize=7, loc="lower right")

    best = next((r for r in results if r["name"] == best_name), None)
    if best is not None:
        p = np.asarray(best["oof_prob"], dtype=float)
        edges = np.linspace(0.0, 1.0, 11)
        idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
        xs, ys = [], []
        for b in range(10):
            m = idx == b
            if m.any():
                xs.append(float(p[m].mean()))
                ys.append(float(y[m].mean()))
        ax_cal.scatter(xs, ys, s=30, color="tab:blue", zorder=3)
        ax_cal.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax_cal.set_xlabel("Predicted probability")
        ax_cal.set_ylabel("Observed frequency")
        ax_cal.set_title(f"Calibration (CV OOF): {best_name}")
        ax_cal.set_xlim(0, 1)
        ax_cal.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _write_summary_md(
    rows: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
    bundle_meta: Dict[str, Any],
    audit: pd.DataFrame,
    conformal: Dict[str, Any],
    portable: Dict[str, Any],
    libs: Dict[str, bool],
    best_name: str,
    out_path: Path,
) -> None:
    lib_txt = ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in libs.items())
    lines = [
        "# Stage 1 Arena v2 Summary",
        "",
        f"*Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}*",
        "",
        "Zero-PHI report: aggregate counts and model metrics only. No encounter "
        "or patient identifiers, no per-stay predictions.",
        "",
        "## Dataset",
        "",
        f"- Train stays: {bundle_meta['n_train']} (positives: {bundle_meta['n_train_pos']}, "
        f"prevalence {bundle_meta['train_prev']:.1%})",
        f"- Valid stays: {bundle_meta['n_valid']} (positives: {bundle_meta['n_valid_pos']}, "
        f"prevalence {bundle_meta['valid_prev']:.1%})",
        f"- Features: {bundle_meta['n_features']}; CV splits: {bundle_meta['n_splits']}; "
        f"seed: {bundle_meta['seed']}",
        f"- Boosting libraries: {lib_txt}",
        "",
        "## Leaderboard",
        "",
        "| Model | CV AUROC | CV AUPRC | CV Brier | CV ECE | CV Inc | VAL AUROC | VAL AUPRC | VAL Brier | VAL ECE | VAL Inc |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(
        rows, key=lambda x: -(x["cv_auroc"] if np.isfinite(x["cv_auroc"]) else -1.0)
    ):
        lines.append(
            f"| {r['model']} | {_fmt(r['cv_auroc'])} | {_fmt(r['cv_auprc'])} | "
            f"{_fmt(r['cv_brier'])} | {_fmt(r['cv_ece'])} | {_fmt(r['cv_incident_auroc'])} | "
            f"{_fmt(r['val_auroc'])} | {_fmt(r['val_auprc'])} | {_fmt(r['val_brier'])} | "
            f"{_fmt(r['val_ece'])} | {_fmt(r['val_incident_auroc'])} |"
        )

    lines += ["", "## Syndrome & pharmacology signal", ""]
    if audit is not None and not audit.empty:
        lines += [
            "| Feature | Group | Train AUROC | Train cov | Valid cov | Mean (pos) | Mean (neg) |",
            "|---|---|---|---|---|---|---|",
        ]
        for _, r in audit.head(15).iterrows():
            lines.append(
                f"| {r['feature']} | {r.get('group', '')} | {_fmt(r['auc'])} | "
                f"{float(r.get('train_nonnull_pct', 0)):.0%} | "
                f"{float(r.get('valid_nonnull_pct', 0)):.0%} | "
                f"{_fmt(r.get('mean_pos'))} | {_fmt(r.get('mean_neg'))} |"
            )
    else:
        lines.append("_No syndrome / pharmacology-named features detected._")

    lines += ["", "## Model notes", ""]
    for r in results:
        lines.append(f"- **{r['name']}** — {r.get('notes', '')}")

    lines += [
        "",
        "## Conformal uncertainty (V5, 90%)",
        "",
        f"- alpha = {conformal.get('alpha')}",
        f"- qhat = {_fmt(conformal.get('qhat'), 4)}",
        f"- OOF empirical coverage = {_fmt(conformal.get('coverage_oof'), 4)}",
        f"- Abstention at 0.5: OOF {_fmt(conformal.get('abstention_oof'), 4)}, "
        f"valid {_fmt(conformal.get('abstention_valid'), 4)}",
        f"- Calibration method: {conformal.get('calibration_method')} (isotonic never used)",
        "",
        "## Portable Stage 2 hand-off",
        "",
        f"- Model: `{portable.get('model_name')}` with {portable.get('n_features')} features",
        f"- OOF AUROC {_fmt(portable.get('oof_metrics', {}).get('auroc'))}, "
        f"Brier {_fmt(portable.get('oof_metrics', {}).get('brier'))}, "
        f"ECE {_fmt(portable.get('oof_metrics', {}).get('ece'))}",
        f"- Platt a={_fmt(portable.get('calibration', {}).get('a'), 3)}, "
        f"b={_fmt(portable.get('calibration', {}).get('b'), 3)}; "
        f"floor `{portable.get('floor_rule', {}).get('name')}` -> "
        f"{portable.get('floor_rule', {}).get('min_prob')}",
        "",
        f"Best model by CV AUROC: **{best_name}**",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 Arena v2 (zero-PHI)")
    parser.add_argument("--cohort-dir", default=str(Path.home() / "outputs" / "cohort"))
    parser.add_argument("--raw-data-dir", default=str(Path.home() / "gcs" / "raw-data"))
    parser.add_argument(
        "--preproc-data-dir", default=str(Path.home() / "gcs" / "pre-processed")
    )
    parser.add_argument(
        "--output-dir", default=str(Path.home() / "outputs" / "stage1_arena_v2")
    )
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cohort_dir = Path(args.cohort_dir).expanduser().resolve()
    raw_data_dir = Path(args.raw_data_dir).expanduser().resolve()
    preproc_dir = Path(args.preproc_data_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[arena-v2] cohort:     {cohort_dir}")
    print(f"[arena-v2] raw data:   {raw_data_dir}")
    print(f"[arena-v2] preproc:    {preproc_dir}")
    print(f"[arena-v2] output:     {output_dir}")
    libs = active_boosting_libraries()
    print(
        "[arena-v2] boosting libs: "
        + ", ".join(f"{k}={'active' if v else 'missing (fallback)'}" for k, v in libs.items())
    )

    t_load = time.time()
    bundle = load_stage1_bundle_v2(
        cohort_dir,
        raw_data_dir,
        preproc_data_dir=preproc_dir if preproc_dir.exists() else None,
        verbose=True,
    )
    print(f"[arena-v2] bundle loaded in {time.time() - t_load:.1f}s")

    y_tr = np.asarray(bundle.y_train).ravel()
    y_va = np.asarray(bundle.y_valid).ravel()
    groups = np.asarray(getattr(bundle, "groups_train", np.arange(len(y_tr))))
    try:
        splits = list(make_cv_splits(y_tr, groups, n_splits=args.splits, seed=args.seed))
    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"[arena-v2] make_cv_splits failed ({exc}); using stratified fallback")
        from sklearn.model_selection import StratifiedKFold

        splits = list(
            StratifiedKFold(n_splits=args.splits, shuffle=True, random_state=args.seed).split(
                np.zeros((len(y_tr), 1)), y_tr
            )
        )

    n_features = int(np.asarray(getattr(bundle, "X_train")).shape[1])
    bundle_meta = {
        "n_train": int(len(y_tr)),
        "n_train_pos": int(np.sum(y_tr == 1)),
        "train_prev": float(np.mean(y_tr)) if len(y_tr) else 0.0,
        "n_valid": int(len(y_va)),
        "n_valid_pos": int(np.sum(y_va == 1)),
        "valid_prev": float(np.mean(y_va)) if len(y_va) else 0.0,
        "n_features": n_features,
        "n_splits": len(splits),
        "seed": int(args.seed),
    }
    print(
        f"[arena-v2] train={bundle_meta['n_train']} pos={bundle_meta['n_train_pos']} | "
        f"valid={bundle_meta['n_valid']} pos={bundle_meta['n_valid_pos']} | "
        f"features={n_features} | splits={len(splits)}"
    )

    # --- syndrome / pharmacology audit ------------------------------------
    try:
        audit = audit_syndrome_features(bundle, top_n=None, seed=args.seed)
    except Exception:
        traceback.print_exc(limit=2)
        audit = pd.DataFrame()
    if audit.empty:
        print(
            "[arena-v2] no syndrome/pharmacology-named features detected; "
            "showing the overall top-20 consensus features instead"
        )
        try:
            from stage1_v2.models_v2 import _consensus_ranking, _prepare_data

            data = _prepare_data(bundle)
            overall = _consensus_ranking(data["Xtr_df"], data["ytr"], args.seed).head(20)
            audit = pd.DataFrame(
                {
                    "feature": overall["feature"],
                    "group": "overall",
                    "auc": overall["auc"],
                    "abs_auroc": overall["auc_strength"],
                    "spearman": overall["spearman"],
                    "l1": overall["l1"],
                    "consensus_score": overall["score"],
                    "train_nonnull_pct": 0.0,
                    "valid_nonnull_pct": 0.0,
                    "mean_pos": np.nan,
                    "mean_neg": np.nan,
                }
            )
        except Exception:
            audit = pd.DataFrame()
    _print_syndrome_audit(audit, top_n=20)
    try:
        audit.to_csv(output_dir / "syndrome_feature_audit.csv", index=False)
    except Exception:
        print("[arena-v2] failed to write syndrome_feature_audit.csv (continuing)")

    # --- run V1..V4 --------------------------------------------------------
    results: List[Dict[str, Any]] = []
    failures: Dict[str, str] = {}
    for name, fn in MODELS:
        t0 = time.time()
        print(f"[arena-v2] running {name} ...")
        try:
            res = fn(bundle, splits, seed=args.seed)
            res["name"] = name
            res.setdefault("notes", "")
            res.setdefault("extra", {})
            res["extra"]["runtime_s"] = round(time.time() - t0, 1)
            results.append(res)
            print(f"[arena-v2]   {name} done in {time.time() - t0:.1f}s")
        except Exception:
            failures[name] = traceback.format_exc(limit=4)
            last = failures[name].strip().splitlines()[-1] if failures[name].strip() else "?"
            print(f"[arena-v2]   {name} FAILED ({last})")

    if not results:
        raise SystemExit("[fatal] every Stage 1 v2 base model failed; nothing to ensemble")

    # --- V5 super-ensemble -------------------------------------------------
    v5_name, v5_fn = SUPER_ENSEMBLE
    t0 = time.time()
    print(f"[arena-v2] running {v5_name} ...")
    try:
        res = v5_fn(bundle, splits, results, seed=args.seed)
        res["name"] = v5_name
        res.setdefault("notes", "")
        res.setdefault("extra", {})
        res["extra"]["runtime_s"] = round(time.time() - t0, 1)
        results.append(res)
        print(f"[arena-v2]   {v5_name} done in {time.time() - t0:.1f}s")
    except Exception:
        failures[v5_name] = traceback.format_exc(limit=4)
        last = failures[v5_name].strip().splitlines()[-1] if failures[v5_name].strip() else "?"
        print(f"[arena-v2]   {v5_name} FAILED ({last})")

    # --- leaderboard -------------------------------------------------------
    rows = [_leaderboard_row(r, bundle) for r in results]
    _print_leaderboard(rows)

    lb_cols = ["model"] + METRIC_COLS + ["cv_calibration_slope", "val_calibration_slope", "runtime_s"]
    lb = pd.DataFrame(rows, columns=lb_cols)
    lb.to_csv(output_dir / "leaderboard_v2.csv", index=False)

    def _best_key(r: Dict[str, Any]) -> tuple:
        auc = r["cv_auroc"] if np.isfinite(r["cv_auroc"]) else -1.0
        brier = r["cv_brier"] if np.isfinite(r["cv_brier"]) else 1.0
        return (auc, -brier)

    best_row = max(rows, key=_best_key)
    best_name = best_row["model"]

    # --- V5 diagnostics ----------------------------------------------------
    v5 = next((r for r in results if r["name"] == v5_name), None)
    v5_extra = (v5 or {}).get("extra", {})
    conformal = dict(v5_extra.get("conformal", {}) or {})
    conformal.setdefault("alpha", 0.10)
    conformal["calibration_method"] = (v5_extra.get("calibration", {}) or {}).get("method", "platt")
    conformal["calibration_params"] = {
        k: v for k, v in (v5_extra.get("calibration", {}) or {}).items() if k in ("a", "b")
    }
    conformal["blend_weights"] = v5_extra.get("weights", {})
    conformal["weights_opt"] = v5_extra.get("weights_opt", {})
    conformal["uniform_weight"] = v5_extra.get("uniform_weight")
    conformal["base_models"] = v5_extra.get("base_models", [])
    conformal["reference_averages"] = v5_extra.get("averages", {})
    conformal["per_model_calibration"] = {
        r["name"]: {
            "cv_brier": next(x for x in rows if x["model"] == r["name"])["cv_brier"],
            "cv_ece": next(x for x in rows if x["model"] == r["name"])["cv_ece"],
            "cv_calibration_slope": next(x for x in rows if x["model"] == r["name"])[
                "cv_calibration_slope"
            ],
            "calibration": r.get("extra", {}).get("calibration", {}),
        }
        for r in results
    }
    (output_dir / "conformal_calibration.json").write_text(
        json.dumps(_json_safe(conformal), indent=2), encoding="utf-8"
    )

    # --- portable Stage 2 model -------------------------------------------
    try:
        portable = export_portable_model(bundle, seed=args.seed)
    except Exception:
        traceback.print_exc(limit=3)
        portable = {"model_name": "portable_logreg_v2", "note": "export failed"}
    portable["refit_command"] = (
        f"python {Path(__file__).name} --cohort-dir {cohort_dir} "
        f"--raw-data-dir {raw_data_dir} --preproc-data-dir {preproc_dir} "
        f"--output-dir {output_dir} --splits {args.splits} --seed {args.seed}"
    )
    portable["generated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (output_dir / "stage2_portable_model.json").write_text(
        json.dumps(_json_safe(portable), indent=2), encoding="utf-8"
    )

    # --- remaining artifacts ----------------------------------------------
    (output_dir / "si_scalers.json").write_text(
        json.dumps(_json_safe(getattr(bundle, "si_scalers", {}) or {}), indent=2),
        encoding="utf-8",
    )

    oof_summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": bundle_meta,
        "boosting_libraries": libs,
        "models": {
            r["name"]: {
                "metrics": next(x for x in rows if x["model"] == r["name"]),
                "oof_prob_stats": _prob_stats(r["oof_prob"]),
                "valid_prob_stats": _prob_stats(r["valid_prob"]),
                "notes": r.get("notes", ""),
                "extra": _json_safe(r.get("extra", {})),
            }
            for r in results
        },
        "failures": {k: v.strip().splitlines()[-1] if v.strip() else "" for k, v in failures.items()},
    }
    (output_dir / "oof_summary_v2.json").write_text(
        json.dumps(_json_safe(oof_summary), indent=2), encoding="utf-8"
    )

    try:
        _plot_roc_calibration(results, bundle, best_name, output_dir / "arena_v2_roc_cal.png")
    except Exception:
        print("[arena-v2] plot generation failed (continuing)")

    _write_summary_md(
        rows,
        results,
        bundle_meta,
        audit,
        conformal,
        portable,
        libs,
        best_name,
        output_dir / "arena_v2_summary.md",
    )

    print(f"[arena-v2] artifacts written to {output_dir}")
    for name in ARTIFACT_NAMES:
        status = "ok" if (output_dir / name).exists() else "MISSING"
        print(f"[arena-v2]   {name}: {status}")
    print(f"[arena-v2] best model by CV AUROC: {best_name}")
    if failures:
        print(f"[arena-v2] failures: {', '.join(sorted(failures))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
