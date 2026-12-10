#!/usr/bin/env python3
"""Stage 1 arena benchmark runner (Track 1: Diabetes 0-72 h hypoglycemia).

Runs every Stage 1 candidate model (S1, S2, S2b, S3, S4) on the GIM cohort,
blends + calibrates them through the S5 super-ensemble, and prints a zero-PHI
leaderboard.

Usage (HDN VM or laptop):

    python scripts/run_stage1_benchmark.py \
        --cohort-dir ~/outputs/cohort \
        --raw-data-dir ~/gcs/raw-data \
        --output-dir ~/outputs/stage1_arena \
        --splits 5 --seed 42

Privacy
-------
* Never reads ``test/`` splits and never prints ``ENCOUNTER_NUM``,
  ``PATIENT_DK``, or any raw row.  Only aggregate counts and metrics appear.
* No per-stay prediction file is written; ``oof_summary.json`` carries
  aggregate probability statistics only.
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
warnings.filterwarnings("ignore", category=FutureWarning)  # repo convention

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from stage1.models_neural_and_ensemble import (  # noqa: E402
    compute_metrics,
    run_s4_multitask_neural_and_pca_spline,
    run_s5_calibrated_super_ensemble,
)

try:
    from stage1.features_and_targets import load_stage1_bundle, make_cv_splits
except ImportError as exc:  # pragma: no cover - contract module missing
    raise SystemExit(
        f"[fatal] features_and_targets.py is required: {exc}. "
        "It must sit in scripts/stage1/ next to this runner."
    )

MODEL_ORDER = [
    "S1_factorized_hurdle",
    "S2_pruned_gbdt_logreg",
    "S2b_compact_stage2_logreg",
    "S3_discrete_survival",
    "S4_neural_pca_spline",
    "S5_super_ensemble",
]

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


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _json_safe(obj: Any, max_list: int = 200) -> Any:
    """Recursively convert numpy / sklearn objects into JSON-safe values."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.ndarray):
        return [float(v) if isinstance(v, (np.floating, float)) else _json_safe(v) for v in obj.ravel()[:max_list]]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v, max_list) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v, max_list) for v in list(obj)[:max_list]]
    if isinstance(obj, (datetime,)):
        return obj.isoformat()
    # sklearn estimators / scalers: serialise their fitted numeric attributes.
    attrs = {}
    for attr in ("mean_", "scale_", "var_", "center_", "n_samples_seen_", "data_min_", "data_max_"):
        if hasattr(obj, attr):
            attrs[attr] = _json_safe(getattr(obj, attr), max_list)
    if attrs:
        return {"__type__": type(obj).__name__, **attrs}
    if hasattr(obj, "get_params"):
        try:
            return {"__type__": type(obj).__name__, "params": _json_safe(obj.get_params(), max_list)}
        except Exception:
            pass
    return str(obj)


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None:
        return "    -"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(f):
        return "    -"
    return f"{f:.{nd}f}"


def _prob_stats(p: np.ndarray) -> Dict[str, float]:
    p = np.asarray(p, dtype=float)
    return {
        "n": int(p.size),
        "min": float(np.min(p)) if p.size else None,
        "max": float(np.max(p)) if p.size else None,
        "mean": float(np.mean(p)) if p.size else None,
    }


def _tabular_registry() -> List[tuple]:
    """(name, callable) entries from the Worker-2 tabular/survival module."""
    try:
        from stage1.models_tabular_survival import (
            run_s1_factorized_hurdle_multitask,
            run_s2_pruned_gbdt_logreg,
            run_s2b_compact_stage2_logreg,
            run_s3_discrete_survival_hazard,
        )
    except ImportError:
        return []
    return [
        ("S1_factorized_hurdle", run_s1_factorized_hurdle_multitask),
        ("S2_pruned_gbdt_logreg", run_s2_pruned_gbdt_logreg),
        ("S2b_compact_stage2_logreg", run_s2b_compact_stage2_logreg),
        ("S3_discrete_survival", run_s3_discrete_survival_hazard),
    ]


def _run_model(name: str, fn, bundle, splits, seed: int) -> Dict[str, Any]:
    t0 = time.time()
    result = fn(bundle, splits, seed=seed)
    result["name"] = name  # canonical leaderboard name
    result.setdefault("notes", "")
    result.setdefault("extra", {})
    result["extra"]["runtime_s"] = round(time.time() - t0, 1)
    return result


def _leaderboard_row(result: Dict[str, Any], bundle) -> Dict[str, Any]:
    cv = compute_metrics(bundle.y_train, result["oof_prob"], getattr(bundle, "adm_hypo_train", None))
    va = compute_metrics(bundle.y_valid, result["valid_prob"], getattr(bundle, "adm_hypo_valid", None))
    row = {
        "model": result["name"],
        "cv_auroc": cv["auroc"],
        "cv_auprc": cv["auprc"],
        "cv_brier": cv["brier"],
        "cv_ece": cv["ece"],
        "cv_incident_auroc": cv["incident_auroc"],
        "cv_calibration_slope": cv["calibration_slope"],
        "val_auroc": va["auroc"],
        "val_auprc": va["auprc"],
        "val_brier": va["brier"],
        "val_ece": va["ece"],
        "val_incident_auroc": va["incident_auroc"],
        "val_calibration_slope": va["calibration_slope"],
    }
    return row


def _print_leaderboard(rows: List[Dict[str, Any]]) -> None:
    header = (
        f"{'Model':<28}{'CV AUROC':>9}{'CV AUPRC':>10}{'CV Brier':>10}"
        f"{'CV ECE':>8}{'CV IncAUC':>10}{'VAL AUROC':>10}{'VAL AUPRC':>11}"
        f"{'VAL Brier':>11}{'VAL ECE':>9}{'VAL IncAUC':>11}"
    )
    print("\n" + "=" * len(header))
    print("STAGE 1 ARENA LEADERBOARD (zero-PHI: aggregate metrics only)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for r in sorted(rows, key=lambda x: -(x["cv_auroc"] if np.isfinite(x["cv_auroc"]) else -1)):
        print(
            f"{r['model']:<28}"
            f"{_fmt(r['cv_auroc']):>9}{_fmt(r['cv_auprc']):>10}{_fmt(r['cv_brier']):>10}"
            f"{_fmt(r['cv_ece']):>8}{_fmt(r['cv_incident_auroc']):>10}"
            f"{_fmt(r['val_auroc']):>10}{_fmt(r['val_auprc']):>11}{_fmt(r['val_brier']):>11}"
            f"{_fmt(r['val_ece']):>9}{_fmt(r['val_incident_auroc']):>11}"
        )
    print("=" * len(header) + "\n")

# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------

def _plot_roc_calibration(
    results: List[Dict[str, Any]], bundle, best_name: str, out_path: Path
) -> None:
    from sklearn.metrics import roc_curve

    fig, (ax_roc, ax_cal) = plt.subplots(1, 2, figsize=(11, 4.5))
    y = np.asarray(bundle.y_train).ravel()
    for r in results:
        p = np.asarray(r["oof_prob"], dtype=float)
        if len(np.unique(y)) == 2:
            fpr, tpr, _ = roc_curve(y, p)
            ax_roc.plot(fpr, tpr, lw=1.4, label=f"{r['name']}")
    ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.set_title("ROC (CV out-of-fold)")
    ax_roc.legend(fontsize=7, loc="lower right")

    best = next((r for r in results if r["name"] == best_name), None)
    if best is not None:
        p = np.asarray(best["oof_prob"], dtype=float)
        n_bins = 10
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            m = idx == b
            if m.any():
                xs.append(float(p[m].mean()))
                ys.append(float(y[m].mean()))
        ax_cal.scatter(xs, ys, s=28, color="tab:blue", zorder=3)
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
    best_name: str,
    conformal: Optional[Dict[str, Any]],
    out_path: Path,
) -> None:
    lines = [
        "# Stage 1 Arena Summary",
        "",
        f"*Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}*",
        "",
        "Zero-PHI report: aggregate counts and model metrics only. No "
        "encounter or patient identifiers, no per-stay predictions.",
        "",
        "## Dataset",
        "",
        f"- Train stays: {bundle_meta['n_train']} (positives: {bundle_meta['n_train_pos']}, "
        f"prevalence {bundle_meta['train_prev']:.1%})",
        f"- Valid stays: {bundle_meta['n_valid']} (positives: {bundle_meta['n_valid_pos']}, "
        f"prevalence {bundle_meta['valid_prev']:.1%})",
        f"- Features: {bundle_meta['n_features']}; CV splits: {bundle_meta['n_splits']}; seed: {bundle_meta['seed']}",
        "",
        "## Leaderboard",
        "",
        "| Model | CV AUROC | CV AUPRC | CV Brier | CV ECE | CV Inc | VAL AUROC | VAL AUPRC | VAL Brier | VAL ECE | VAL Inc |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(rows, key=lambda x: -(x["cv_auroc"] if np.isfinite(x["cv_auroc"]) else -1)):
        lines.append(
            f"| {r['model']} | {_fmt(r['cv_auroc'])} | {_fmt(r['cv_auprc'])} | "
            f"{_fmt(r['cv_brier'])} | {_fmt(r['cv_ece'])} | {_fmt(r['cv_incident_auroc'])} | "
            f"{_fmt(r['val_auroc'])} | {_fmt(r['val_auprc'])} | {_fmt(r['val_brier'])} | "
            f"{_fmt(r['val_ece'])} | {_fmt(r['val_incident_auroc'])} |"
        )
    lines += ["", "## Model notes", ""]
    for r in results:
        lines.append(f"- **{r['name']}** — {r.get('notes', '')}")
    if conformal:
        lines += [
            "",
            "## Conformal uncertainty (S5)",
            "",
            f"- alpha = {conformal.get('alpha')} (90% split-conformal interval)",
            f"- qhat = {conformal.get('qhat'):.4f}",
            f"- OOF empirical coverage = {conformal.get('coverage_oof'):.1%}",
            f"- Abstention at the 0.5 boundary: OOF {conformal.get('abstention_oof'):.1%}, "
            f"valid {conformal.get('abstention_valid'):.1%}",
        ]
    lines += ["", f"Best model by CV AUROC: **{best_name}**", ""]
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 1 arena benchmark (zero-PHI)")
    parser.add_argument("--cohort-dir", default=str(Path.home() / "outputs" / "cohort"))
    parser.add_argument("--raw-data-dir", default=str(Path.home() / "gcs" / "raw-data"))
    parser.add_argument("--output-dir", default=str(Path.home() / "outputs" / "stage1_arena"))
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cohort_dir = Path(args.cohort_dir).expanduser().resolve()
    raw_data_dir = Path(args.raw_data_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[arena] cohort:    {cohort_dir}")
    print(f"[arena] raw data: {raw_data_dir}")
    print(f"[arena] output:   {output_dir}")

    bundle = load_stage1_bundle(cohort_dir, raw_data_dir, verbose=True)
    splits = make_cv_splits(bundle.y_train, bundle.groups_train, n_splits=args.splits, seed=args.seed)

    n_train_pos = int(np.sum(np.asarray(bundle.y_train) == 1))
    n_valid_pos = int(np.sum(np.asarray(bundle.y_valid) == 1))
    bundle_meta = {
        "n_train": int(len(np.asarray(bundle.y_train))),
        "n_train_pos": n_train_pos,
        "train_prev": n_train_pos / max(1, len(np.asarray(bundle.y_train))),
        "n_valid": int(len(np.asarray(bundle.y_valid))),
        "n_valid_pos": n_valid_pos,
        "valid_prev": n_valid_pos / max(1, len(np.asarray(bundle.y_valid))),
        "n_features": int(np.asarray(getattr(bundle, "X_train")).shape[1])
        if hasattr(np.asarray(getattr(bundle, "X_train")), "shape")
        else None,
        "n_splits": len(splits),
        "seed": args.seed,
    }
    print(f"[arena] train={bundle_meta['n_train']} pos={n_train_pos} | "
          f"valid={bundle_meta['n_valid']} pos={n_valid_pos} | splits={len(splits)}")

    results: List[Dict[str, Any]] = []
    failures: Dict[str, str] = {}
    registry = _tabular_registry() + [
        ("S4_neural_pca_spline", run_s4_multitask_neural_and_pca_spline)
    ]
    if not registry:
        raise SystemExit("[fatal] no candidate models available")

    for name, fn in registry:
        try:
            print(f"[arena] running {name} ...")
            results.append(_run_model(name, fn, bundle, splits, args.seed))
        except Exception:
            failures[name] = traceback.format_exc(limit=3)
            print(f"[arena] {name} FAILED ({failures[name].strip().splitlines()[-1]})")

    if not results:
        raise SystemExit("[fatal] every candidate model failed; nothing to ensemble")

    try:
        print("[arena] running S5_super_ensemble ...")
        results.append(run_s5_with_bases(bundle, splits, results, args.seed))
    except Exception:
        failures["S5_super_ensemble"] = traceback.format_exc(limit=3)
        print("[arena] S5_super_ensemble FAILED")

    rows = [_leaderboard_row(r, bundle) for r in results]
    _print_leaderboard(rows)

    lb = pd.DataFrame(rows, columns=["model"] + METRIC_COLS + ["cv_calibration_slope", "val_calibration_slope"])
    lb.to_csv(output_dir / "leaderboard.csv", index=False)

    def _best_key(r: Dict[str, Any]) -> tuple:
        auc = r["cv_auroc"] if np.isfinite(r["cv_auroc"]) else -1.0
        br = r["cv_brier"] if np.isfinite(r["cv_brier"]) else 1.0
        return (auc, -br)

    best_row = max(rows, key=_best_key)
    best_name = best_row["model"]
    best = next(r for r in results if r["name"] == best_name)

    oof_summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": bundle_meta,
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
        "failures": {k: v for k, v in failures.items()},
    }
    (output_dir / "oof_summary.json").write_text(
        json.dumps(_json_safe(oof_summary), indent=2), encoding="utf-8"
    )

    best_model = {
        "name": best_name,
        "metrics": best_row,
        "notes": best.get("notes", ""),
        "extra": _json_safe(best.get("extra", {})),
        "si_scalers_file": "si_scalers.json",
        "conformal_file": "conformal_calibration.json",
        "refit_command": (
            f"python {Path(__file__).name} --cohort-dir {cohort_dir} "
            f"--raw-data-dir {raw_data_dir} --output-dir {output_dir} "
            f"--splits {args.splits} --seed {args.seed}"
        ),
    }
    (output_dir / "best_stage1_model.json").write_text(
        json.dumps(_json_safe(best_model), indent=2), encoding="utf-8"
    )

    si_scalers = _json_safe(getattr(bundle, "si_scalers", {}) or {})
    (output_dir / "si_scalers.json").write_text(
        json.dumps(si_scalers, indent=2), encoding="utf-8"
    )

    conformal_doc: Dict[str, Any] = {"alpha": 0.10}
    s5 = next((r for r in results if r["name"] == "S5_super_ensemble"), None)
    if s5 is not None:
        ex = s5.get("extra", {})
        conformal_doc = {
            "alpha": ex.get("conformal", {}).get("alpha", 0.10),
            "qhat": ex.get("conformal", {}).get("qhat"),
            "coverage_oof": ex.get("conformal", {}).get("coverage_oof"),
            "abstention_oof": ex.get("conformal", {}).get("abstention_oof"),
            "abstention_valid": ex.get("conformal", {}).get("abstention_valid"),
            "calibration_method": ex.get("calibration_method"),
            "calibration_params": ex.get("calibration_params"),
            "blend_weights": ex.get("weights"),
            "base_models": ex.get("base_models"),
        }
    conformal_doc["per_model_calibration"] = {
        r["name"]: {
            "cv_brier": next(x for x in rows if x["model"] == r["name"])["cv_brier"],
            "cv_ece": next(x for x in rows if x["model"] == r["name"])["cv_ece"],
            "cv_calibration_slope": next(x for x in rows if x["model"] == r["name"])["cv_calibration_slope"],
        }
        for r in results
    }
    (output_dir / "conformal_calibration.json").write_text(
        json.dumps(_json_safe(conformal_doc), indent=2), encoding="utf-8"
    )

    try:
        _plot_roc_calibration(results, bundle, best_name, output_dir / "arena_roc_calibration.png")
    except Exception:
        print("[arena] plot generation failed (continuing)")

    _write_summary_md(
        rows, results, bundle_meta, best_name,
        conformal_doc if s5 is not None else None,
        output_dir / "arena_summary.md",
    )
    print(f"[arena] artifacts written to {output_dir}")
    print(f"[arena] best model by CV AUROC: {best_name}")
    return 0


def run_s5_with_bases(bundle, splits, results: List[Dict[str, Any]], seed: int) -> Dict[str, Any]:
    """Run S5 over the candidate results, timing it like the other models."""
    t0 = time.time()
    s5 = run_s5_calibrated_super_ensemble(bundle, splits, results, seed=seed)
    s5["extra"]["runtime_s"] = round(time.time() - t0, 1)
    return s5


if __name__ == "__main__":
    raise SystemExit(main())
