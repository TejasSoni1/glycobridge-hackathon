"""GlucoGuard scorer: P(serum glucose < 4.0 mmol/L within 0-72h of admission) for diabetic GIM stays.

Single file, standard library only. Loads glucoguard_model.json (format glucoguard-ensemble-v1)
and reproduces the feature building of train_v2.py for one patient at a time:

    from glucoguard_scorer import predict
    predict({"age": 72, "sex": "F", "egfr": 19, "glucose_mmol_l": 4.3,
             "meds": ["metformin", "glargine", "empagliflozin", "linagliptin"]})

Scoring (bundle how_to_score):
    p_xgb = Platt(XGBoost booster probability)     missing inputs stay NaN (tree default direction)
    p_lr  = Platt(logistic regression probability)  missing inputs -> training median + missing indicator
    probability = (p_xgb + p_lr) / 2

Input dict (every key optional, SI units, values for the first 8 hours after admission):
    age                 years
    sex | female        "F"/"M"/"female"/"male", or female = 1/0/True/False
    lab_* / vital_*     schema names, e.g. lab_cr (umol/L), lab_k (mmol/L), vital_spulse (beats/min).
                        Any other lab_* key (e.g. lab_tni) only counts toward n_labs_measured.
    egfr                mL/min/1.73m2. The model computes eGFR from lab_cr (CKD-EPI 2021); when only egfr
                        is given, creatinine is back-calculated from it so both features are populated.
    glucose_readings    [{"mmol_l": 4.3, "source": "serum" | "poc", "hours": 0.5}, ...]; hours since
                        admission, readings outside [0, 8) are ignored; order defines "last".
    glucose_mmol_l      shortcut for one serum reading at admission.
    meds                drug or class names given in hours 0-8, e.g. ["glargine", "metformin"].
    other_med_classes   number of distinct non-antidiabetic AHFS drug classes given in hours 0-8.
    n_meds_window0      override; default = antidiabetic classes in meds + other_med_classes.
    n_labs_measured     override; default = count of lab_* values supplied.
    pre_gim_icu         1/0, ICU stay before the GIM admission (default 0).
    from_service        referring service; one of schema.from_service_levels, anything else = none.
    Precomputed glucose summaries (glur_min_8h, gluc_any_count_8h, ...) override derived ones.

Output: probability (calibrated ensemble), risk_band (low < 2.5% base rate <= moderate < 8% <= high),
xgb / lr (each calibrated), relative_to_base_rate, observed_hypo_0_8h, top_drivers (approximate
per-feature log-odds: Saabas paths for XGBoost, coef * z for LR, each times its Platt slope, averaged),
missing_features, notes.
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

NAN = float("nan")
BASE_RATE = 0.025
RISK_BANDS = ((0.025, "low"), (0.08, "moderate"), (1.01, "high"))
DEFAULT_BUNDLE = Path(os.environ.get("GLUCOGUARD_MODEL_PATH", Path(__file__).with_name("glucoguard_model.json")))

GLUCOSE_PLAUSIBLE = (0.5, 60.0)
ADMISSION_WINDOW_HOURS = 8.0
OTHER_6820 = "gliclazide_or_alfacalcidol"

# In this dataset gliclazide sits in the unlabelled AHFS 68:20 column, not 68:20.20 (sulfonylureas).
DRUG_CLASS = {
    **dict.fromkeys(
        ["insulin", "glargine", "lantus", "basaglar", "toujeo", "detemir", "levemir", "degludec", "tresiba",
         "nph", "humulin", "novolin", "aspart", "novorapid", "fiasp", "lispro", "humalog", "admelog",
         "glulisine", "apidra", "regular insulin"], "insulin"),
    **dict.fromkeys(["metformin", "glucophage", "glumetza"], "metformin"),
    **dict.fromkeys(["dpp4", "sitagliptin", "linagliptin", "saxagliptin", "alogliptin", "januvia",
                     "trajenta", "onglyza", "nesina"], "dpp4"),
    **dict.fromkeys(["sulfonylurea", "glyburide", "glibenclamide", "glimepiride", "glipizide",
                     "amaryl", "diabeta"], "sulfonylurea"),
    **dict.fromkeys([OTHER_6820, "gliclazide", "diamicron", "alfacalcidol"], OTHER_6820),
    **dict.fromkeys(["acarbose", "glucobay"], "acarbose"),
    **dict.fromkeys(["meglitinide", "repaglinide", "nateglinide", "gluconorm"], "meglitinide"),
    **dict.fromkeys(["sglt2", "empagliflozin", "dapagliflozin", "canagliflozin", "ertugliflozin",
                     "jardiance", "forxiga", "invokana", "steglatro"], "sglt2"),
    **dict.fromkeys(["tzd", "pioglitazone", "rosiglitazone", "actos", "avandia"], "tzd"),
    **dict.fromkeys(["glp1", "semaglutide", "liraglutide", "dulaglutide", "exenatide", "lixisenatide",
                     "tirzepatide", "ozempic", "rybelsus", "victoza", "trulicity", "mounjaro"], "glp1"),
}

LABELS = {
    "age": "Age", "female": "Female sex", "egfr": "eGFR (CKD-EPI 2021)",
    "lab_glur": "Admission serum glucose", "lab_cr": "Creatinine", "lab_urea": "Urea", "lab_na": "Sodium",
    "lab_k": "Potassium", "lab_co2": "Bicarbonate", "lab_alb": "Albumin", "lab_hgb": "Hemoglobin",
    "lab_plt": "Platelets", "lab_iwbcr": "WBC", "lab_ca": "Calcium", "lab_mg": "Magnesium",
    "lab_alt": "ALT", "lab_tbil": "Total bilirubin", "vital_spulse": "Heart rate",
    "vital_sbpsystolic": "Systolic BP", "vital_sbpdiastolic": "Diastolic BP",
    "vital_srespirations": "Respiratory rate", "vital_so2saturation": "SpO2", "vital_stemperature": "Temperature",
    "n_labs_measured": "Number of labs drawn 0-8h", "glucose_measured": "Serum glucose drawn 0-8h",
    "n_antidiabetic_classes": "Number of antidiabetic classes", "n_meds_window0": "Number of drug classes 0-8h",
    "pre_gim_icu": "ICU before GIM", f"med_{OTHER_6820}": "Gliclazide / alfacalcidol",
}
for _src, _name in (("glur", "serum glucose"), ("glpoc", "POC glucose"), ("gluc_any", "any glucose")):
    for _stat in ("count", "min", "mean", "last", "std"):
        LABELS[f"{_src}_{_stat}_8h"] = f"{_stat.capitalize()} {_name} 0-8h"


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _platt(p: float, params: dict) -> float:
    return _sigmoid(params["slope"] * _logit(p) + params["intercept"])


def _num(value) -> float:
    if value is None:
        return NAN
    try:
        out = float(value)
    except (TypeError, ValueError):
        return NAN
    return out if math.isfinite(out) else NAN


def _isnan(x: float) -> bool:
    return x != x


def _f32(x: float) -> float:
    """XGBoost compares inputs and thresholds as float32."""
    return x if _isnan(x) else struct.unpack("f", struct.pack("f", x))[0]


def _female(patient: dict) -> float:
    if "female" in patient and patient["female"] is not None:
        value = patient["female"]
        if isinstance(value, str):
            return {"1": 1.0, "0": 0.0, "true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0}.get(value.strip().lower(), NAN)
        return _num(value)
    # Training encoded a missing text sex as 0 (str(NaN) = "nan"), so missing never reaches the models as NaN.
    sex = patient.get("sex", patient.get("gender"))
    return 1.0 if str(sex).strip().lower().startswith("f") else 0.0


def ckd_epi_2021(cr_umol: float, age: float, female: float) -> float:
    scr = cr_umol / 88.4
    kappa, alpha = (0.7, -0.241) if female == 1 else (0.9, -0.302)
    ratio = scr / kappa
    egfr = 142 * min(ratio, 1) ** alpha * max(ratio, 1) ** -1.2 * 0.9938 ** age
    return egfr * (1.012 if female == 1 else 1.0)


def creatinine_from_egfr(egfr: float, age: float, female: float) -> float:
    lo, hi = 1.0, 3000.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if ckd_epi_2021(mid, age, female) > egfr:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _summarize(values: list[float], prefix: str, with_std: bool = False) -> dict:
    n = len(values)
    out = {
        f"{prefix}_count_8h": float(n),
        f"{prefix}_min_8h": min(values) if n else NAN,
        f"{prefix}_mean_8h": sum(values) / n if n else NAN,
        f"{prefix}_last_8h": values[-1] if n else NAN,
    }
    if with_std:
        mean = out[f"{prefix}_mean_8h"]
        out[f"{prefix}_std_8h"] = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else NAN
    return out


class GlucoGuard:
    def __init__(self, bundle_path: str | Path = DEFAULT_BUNDLE):
        bundle = json.loads(Path(bundle_path).read_text())
        if bundle.get("format") != "glucoguard-ensemble-v1":
            raise ValueError(f"unsupported bundle format: {bundle.get('format')!r}")
        self.schema = bundle["schema"]
        self.features: list[str] = self.schema["features"]
        self.index = {name: i for i, name in enumerate(self.features)}
        self.service_levels: list[str] = self.schema.get("from_service_levels", [])
        self.plausible = {k: tuple(v) for k, v in self.schema.get("plausible_ranges", {}).items()}
        self.med_classes = [f[len("med_"):] for f in self.features if f.startswith("med_")]

        learner = bundle["xgb"]["booster"]["learner"]
        if learner["feature_names"] != self.features:
            raise ValueError("booster feature order differs from schema.features")
        if learner["objective"]["name"] != "binary:logistic":
            raise ValueError("expected a binary:logistic booster")
        base_score = float(learner["learner_model_param"]["base_score"].strip("[]"))
        self.xgb_base_margin = _logit(base_score)
        self.trees = [self._prepare_tree(t) for t in learner["gradient_booster"]["model"]["trees"]]
        self.xgb_platt = bundle["xgb"]["platt"]

        lr = bundle["lr"]["model"]
        if lr["features"] != self.features:
            raise ValueError("LR feature order differs from schema.features")
        self.lr_median = [NAN if v is None else float(v) for v in lr["median"]]
        self.lr_indicators: list[int] = lr["indicator_features"]
        self.lr_mean, self.lr_scale = lr["scaler_mean"], lr["scaler_scale"]
        self.lr_coef, self.lr_intercept = lr["coef"], float(lr["intercept"])
        self.lr_platt = bundle["lr"]["platt"]

    @staticmethod
    def _prepare_tree(tree: dict) -> dict:
        left, right = tree["left_children"], tree["right_children"]
        hess, leaf_value = tree["sum_hessian"], tree["split_conditions"]
        if any(tree.get("split_type", [])) or tree.get("categories"):
            raise ValueError("categorical splits are not supported")
        mean = [0.0] * len(left)

        def fill(node: int) -> float:
            if left[node] == -1:
                mean[node] = leaf_value[node]
            else:
                l, r = left[node], right[node]
                mean[node] = (fill(l) * hess[l] + fill(r) * hess[r]) / (hess[l] + hess[r])
            return mean[node]

        fill(0)
        return {
            "left": left, "right": right, "feature": tree["split_indices"],
            "threshold": [_f32(v) for v in leaf_value], "leaf": leaf_value,
            "default_left": tree["default_left"], "mean": mean,
        }

    def _walk(self, tree: dict, x: list[float], contrib: list[float] | None = None) -> float:
        node = 0
        left, right = tree["left"], tree["right"]
        while left[node] != -1:
            value = x[tree["feature"][node]]
            if _isnan(value):
                child = left[node] if tree["default_left"][node] else right[node]
            else:
                child = left[node] if value < tree["threshold"][node] else right[node]
            if contrib is not None:
                contrib[tree["feature"][node]] += tree["mean"][child] - tree["mean"][node]
            node = child
        return tree["leaf"][node]

    def build_features(self, patient: dict) -> tuple[list[float], list[str]]:
        """Feature vector in schema.features order (NaN = missing) plus human-readable notes."""
        notes: list[str] = []
        f: dict[str, float] = {name: NAN for name in self.features}

        f["age"] = _num(patient.get("age"))
        f["female"] = _female(patient)
        if _isnan(f["female"]):
            f["female"] = 0.0
        if patient.get("sex", patient.get("gender")) is None and patient.get("female") is None:
            notes.append("sex not given: encoded as female=0, as in training")

        supplied_labs = {k: _num(v) for k, v in patient.items()
                         if k.startswith("lab_") and k != "lab_glpoc" and not _isnan(_num(v))}

        readings = list(patient.get("glucose_readings") or [])
        if patient.get("glucose_mmol_l") is not None:
            readings.append({"mmol_l": patient["glucose_mmol_l"], "source": "serum", "hours": 0.0})
        if "lab_glur" in supplied_labs and not any(str(r.get("source", "serum")).lower() == "serum" for r in readings):
            readings.append({"mmol_l": supplied_labs["lab_glur"], "source": "serum", "hours": 0.0})
        timed = []
        for order, r in enumerate(readings):
            value, hours = _num(r.get("mmol_l", r.get("value"))), _num(r.get("hours", 0.0))
            hours = 0.0 if _isnan(hours) else hours
            if _isnan(value) or not 0.0 <= hours < ADMISSION_WINDOW_HOURS:
                continue
            source = "poc" if str(r.get("source", "serum")).lower() in ("poc", "glpoc", "lab_glpoc", "point_of_care") else "serum"
            timed.append((hours, order, source, value))
        timed.sort()
        serum_all = [v for _, _, s, v in timed if s == "serum"]
        if "lab_glur" not in supplied_labs and serum_all:
            supplied_labs["lab_glur"] = serum_all[0]

        lo_g, hi_g = GLUCOSE_PLAUSIBLE
        plausible = [(s, v) for _, _, s, v in timed if lo_g <= v <= hi_g]
        glucose = {
            **_summarize([v for s, v in plausible if s == "serum"], "glur"),
            **_summarize([v for s, v in plausible if s == "poc"], "glpoc"),
            **_summarize([v for _, v in plausible], "gluc_any", with_std=True),
        }

        egfr_given = _num(patient.get("egfr"))
        if "lab_cr" not in supplied_labs and not _isnan(egfr_given):
            if _isnan(f["age"]):
                notes.append("egfr given without age: cannot back-calculate creatinine, eGFR treated as missing")
            else:
                cr = creatinine_from_egfr(egfr_given, f["age"], 0.0 if _isnan(f["female"]) else f["female"])
                supplied_labs["lab_cr"] = round(cr, 1)
                notes.append(f"lab_cr back-calculated from egfr={egfr_given:g}: {cr:.0f} umol/L")

        for name in self.features:
            if name.startswith(("lab_", "vital_")):
                value = supplied_labs.get(name, NAN) if name.startswith("lab_") else _num(patient.get(name))
                if name in self.plausible and not _isnan(value):
                    lo, hi = self.plausible[name]
                    if not lo <= value <= hi:
                        notes.append(f"{name}={value:g} outside plausible range [{lo:g}, {hi:g}], treated as missing")
                        value = NAN
                f[name] = value

        for name, value in glucose.items():
            if name in f:
                f[name] = value
        for name in glucose:
            if name in patient:
                f[name] = _num(patient[name])

        if not _isnan(f["lab_cr"]):
            female = 0.0 if _isnan(f["female"]) else f["female"]
            f["egfr"] = ckd_epi_2021(f["lab_cr"], f["age"], female) if not _isnan(f["age"]) else NAN

        f["n_labs_measured"] = _num(patient["n_labs_measured"]) if patient.get("n_labs_measured") is not None else float(len(supplied_labs))
        f["glucose_measured"] = 0.0 if _isnan(f["lab_glur"]) else 1.0

        given = set()
        for med in patient.get("meds") or []:
            cls = DRUG_CLASS.get(str(med).strip().lower())
            if cls is None:
                notes.append(f"medication {med!r} is not a known antidiabetic: ignored; count it in other_med_classes")
            elif cls not in self.med_classes:
                notes.append(f"medication class {cls!r} not in this model; ignored")
            else:
                given.add(cls)
        for cls in self.med_classes:
            f[f"med_{cls}"] = 1.0 if cls in given else 0.0
        f["n_antidiabetic_classes"] = float(len(given - {OTHER_6820}))
        other = _num(patient.get("other_med_classes"))
        other = 0.0 if _isnan(other) else other
        f["n_meds_window0"] = (_num(patient["n_meds_window0"]) if patient.get("n_meds_window0") is not None
                               else float(len(given)) + other)

        icu = patient.get("pre_gim_icu", 0)
        f["pre_gim_icu"] = 1.0 if str(icu).strip().lower() in ("1", "1.0", "true", "yes") else 0.0

        service = patient.get("from_service")
        if service is not None and str(service) not in self.service_levels:
            notes.append(f"from_service {service!r} is not a modelled level; all service flags 0")
        for level in self.service_levels:
            f[f"from_service={level}"] = 1.0 if str(service) == level else 0.0

        return [f[name] for name in self.features], notes

    def _xgb(self, x: list[float], contrib: list[float] | None = None) -> float:
        x = [_f32(v) for v in x]
        margin = self.xgb_base_margin + sum(self._walk(t, x, contrib) for t in self.trees)
        return _sigmoid(margin)

    def _lr(self, x: list[float], contrib: list[float] | None = None) -> float:
        filled = [self.lr_median[i] if _isnan(v) else v for i, v in enumerate(x)]
        vec = filled + [1.0 if _isnan(x[i]) else 0.0 for i in self.lr_indicators]
        terms = [c * (v - m) / s for c, v, m, s in zip(self.lr_coef, vec, self.lr_mean, self.lr_scale)]
        if contrib is not None:
            for i, t in enumerate(terms[: len(x)]):
                contrib[i] += t
            for j, i in enumerate(self.lr_indicators):
                contrib[i] += terms[len(x) + j]
        return _sigmoid(sum(terms) + self.lr_intercept)

    def predict(self, patient: dict, n_drivers: int = 5) -> dict:
        x, notes = self.build_features(patient)
        xgb_contrib, lr_contrib = [0.0] * len(x), [0.0] * len(x)
        p_xgb = _platt(self._xgb(x, xgb_contrib), self.xgb_platt)
        p_lr = _platt(self._lr(x, lr_contrib), self.lr_platt)
        probability = (p_xgb + p_lr) / 2

        drivers = []
        for i, name in enumerate(self.features):
            xc = xgb_contrib[i] * self.xgb_platt["slope"]
            lc = lr_contrib[i] * self.lr_platt["slope"]
            combined = (xc + lc) / 2
            if abs(combined) < 1e-9:
                continue
            missing = _isnan(x[i])
            label = LABELS.get(name, name.replace("med_", "On ").replace("_", " "))
            drivers.append({
                "feature": name,
                "label": f"{label} (not measured)" if missing else label,
                "value": None if missing else round(x[i], 3),
                "missing": missing,
                "unit": self.schema.get("units", {}).get(name),
                "direction": "raises" if combined > 0 else "lowers",
                "log_odds": round(combined, 4),
                "xgb_log_odds": round(xc, 4),
                "lr_log_odds": round(lc, 4),
            })
        drivers.sort(key=lambda d: abs(d["log_odds"]), reverse=True)

        # The label counts serum glucose < 4.0 from hour 0, so a low in hours 0-8 means the event already happened.
        glur_min = x[self.index["glur_min_8h"]]
        observed = not _isnan(glur_min) and glur_min < 4.0
        if observed:
            notes.append("serum glucose < 4.0 mmol/L already observed in hours 0-8: outcome has occurred")

        return {
            "probability": probability,
            "risk_band": next(name for upper, name in RISK_BANDS if probability < upper),
            "xgb": p_xgb,
            "lr": p_lr,
            "relative_to_base_rate": probability / BASE_RATE,
            "observed_hypo_0_8h": observed,
            "top_drivers": drivers[:n_drivers],
            "missing_features": [n for n, v in zip(self.features, x) if _isnan(v)],
            "notes": notes,
        }


_default: GlucoGuard | None = None


def get_model() -> GlucoGuard:
    global _default
    if _default is None:
        _default = GlucoGuard()
    return _default


def predict(patient: dict, n_drivers: int = 5) -> dict:
    return get_model().predict(patient, n_drivers=n_drivers)


if __name__ == "__main__":
    import sys

    payload = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else json.load(sys.stdin)
    print(json.dumps(predict(payload), indent=2))
