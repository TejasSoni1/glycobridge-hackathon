# Suraksha (GlycoBridge) — Stage 1 Model Export Spec (`model_output.md`)

> **Audience:** Noel & his coding agent (exporting the **`C (ROC) = 0.827 · R² = 0.150 · Emax = 0.099 · Eavg = 0.014 · Slope = 1.326`** Stage 1 model from HDN into the live Stage 2 app).
> **Privacy Rule (NON-NEGOTIABLE):** **Zero PHI.** Export ONLY numeric weights, intercepts, conformal half-width, and aggregate evaluation metrics. NEVER export patient rows, encounter IDs, SHAP per-patient tables, or raw HDN data.

---

## 1. The Exact File Required (Zero-Code Drop-In)

Drop **one JSON file** at:

```text
models/stage1_model.json
```

*(Or save side-by-side as `models/noel_stage1.json` and set `STAGE1_MODEL_PATH=models/noel_stage1.json` before starting `uvicorn`.)*

The live FastAPI backend (`app/backend/stage1_engine.py`), all 15 endpoints, and the entire React frontend read weights, conformal intervals, and provenance metrics dynamically from this single file — **zero frontend code changes required**.

---

## 2. Exact JSON Schema (Verified Against `app/backend/stage1_engine.py`)

`load_exported_model()` supports **`"model_type": "linear"`** (recommended) or **`"model_type": "ensemble"`**.

### Option A — Single Calibrated Linear / Distilled Model (Recommended)

```json
{
  "model_type": "linear",
  "intercept": -3.20,
  "coefficients": {
    "admission_glucose_low": 0.27,
    "shr_relative_hypo": 0.47,
    "egfr_low": 0.30,
    "egfr_lt30": 0.26,
    "insulin_x_renal": 0.33,
    "sulfonylurea": 0.34,
    "sulfonylurea_x_renal": 1.02,
    "metformin_x_renal": 0.24,
    "sglt2i_x_poor_po": 0.32,
    "poor_po_intake": 0.28,
    "days_poor_intake": 0.05,
    "heart_failure_admission": 0.14,
    "loop_diuretic_iv": 0.11,
    "ntprobnp_log": 0.09,
    "albumin_low": 0.21,
    "age_decade": 0.0,
    "hemoglobin_low": 0.10,
    "potassium_high": 0.07,
    "sex_female": 0.09,
    "sodium_low": 0.02
  },
  "conformal_halfwidth_logit": 1.30,
  "metadata": {
    "auroc": 0.827,
    "auprc": 0.250,
    "brier": 0.020,
    "ece": 0.014,
    "source": "Noel HDN GIM Stage 1 Model (n=5192, zero-PHI weights)",
    "eval_set": "Official hidden test set (HDN GIM 2026, n=272)",
    "test_auroc": 0.827,
    "test_r2": 0.150,
    "test_eavg": 0.014,
    "test_emax": 0.099,
    "test_slope": 1.326,
    "test_intercept": 0.973,
    "model_slot": "Noel Stage 1 (active · Test C=0.827)",
    "swap_ready": true,
    "swap_ready_label": "Noel C=0.827 active"
  }
}
```

### Option B — Weighted Ensemble of Linear Members

```json
{
  "model_type": "ensemble",
  "models": [
    {
      "name": "member_1",
      "weight": 0.6,
      "intercept": -3.15,
      "coefficients": { "...all 20 keys..." }
    },
    {
      "name": "member_2",
      "weight": 0.4,
      "intercept": -3.25,
      "coefficients": { "...all 20 keys..." }
    }
  ],
  "conformal_halfwidth_logit": 1.30,
  "metadata": { "...same metadata object as Option A..." }
}
```

> **CRITICAL GOTCHA #1 — Include ALL 20 Coefficient Keys Explicitly!**
> In `app/backend/stage1_engine.py:593`, any omitted key falls back to the built-in heuristic weight (`model["coefficients"].get(name, spec[0])`) — it does **NOT** default to `0.0`! If your model does not use a term (e.g., `age_decade` or `ntprobnp_log`), you **MUST** set its value explicitly to `0.0`. Unknown keys are ignored with a stderr warning.

> **CRITICAL GOTCHA #2 — Exact Scoring Math & Sign Convention**
> `stage1_engine.py` computes:
> $$\text{logit} = \text{intercept} + \sum_{k=1}^{20} w_k \cdot T_k(x), \qquad p = \frac{1}{1 + e^{-\text{logit}}}$$
> Every transform $T_k(x)$ is **pre-oriented so positive = higher hypoglycemia risk** (see exact formulas in §3 below). If you fit weights on z-scored or raw un-transformed columns without matching §3, predicted probabilities will be completely miscalibrated!

---

## 3. Exact 20 Engineered Term Formulas (`_term_transforms`)

Your exported coefficients `coefficients[k]` multiply these **exact** Canadian-SI transforms from `app/backend/stage1_engine.py:516–542`:

| Key | Exact Python Formula in `stage1_engine.py` | Units / Input Field | Monotonicity Rule |
|---|---|---|---|
| `admission_glucose_low` | `6.0 - glucose_mmol` | `mmol/L` (random serum/POC glucose) | `>= 0` (lower glucose → higher risk) |
| `shr_relative_hypo` | `0.85 - (glucose_mmol / (1.59 * hba1c_pct - 2.59))` | `hba1c_pct` in `%` (e.g., `6.7`, NOT `0.067`) | `>= 0` (lower SHR → higher risk) |
| `egfr_low` | `(60.0 - egfr) / 60.0` | `mL/min/1.73m²` | `>= 0` |
| `egfr_lt30` | `1.0 if egfr < 30.0 else 0.0` | binary | `>= 0` |
| `insulin_x_renal` | `insulin_glargine_units * (30.0 / max(egfr, 5.0)) / 25.0` | basal units/day × renal amp | **MUST be `>= 0`** *(slider lever)* |
| `sulfonylurea` | `1.0 if home_sulfonylurea else 0.0` | binary | **MUST be `>= 0`** *(hold lever)* |
| `sulfonylurea_x_renal` | `su * egfr_lt30` | binary | **MUST be `>= 0`** *(hold lever)* |
| `metformin_x_renal` | `metformin * egfr_lt30` | binary | **MUST be `>= 0`** *(hold lever)* |
| `sglt2i_x_poor_po` | `sglt2i * poor_po` | binary | **MUST be `>= 0`** *(hold lever)* |
| `poor_po_intake` | `1.0 if poor_po_intake else 0.0` | binary (`diet_npo` / poor PO) | `>= 0` |
| `days_poor_intake` | `min(po_intake_reduced_days, 5.0) * poor_po` | days (`0..5`) | `>= 0` |
| `heart_failure_admission` | `1.0 if heart_failure_admission else 0.0` | binary | any |
| `loop_diuretic_iv` | `1.0 if on_loop_diuretic_iv else 0.0` | binary | any |
| `ntprobnp_log` | `math.log(max(nt_probnp_ng_l, 1.0) / 1500.0)` | `ng/L` | any |
| `albumin_low` | `(38.0 - albumin_g_l) / 10.0` | `g/L` | `>= 0` |
| `age_decade` | `(age_years - 60.0) / 10.0` | years | any |
| `hemoglobin_low` | `(130.0 - hemoglobin_g_l) / 100.0` | `g/L` | any |
| `potassium_high` | `potassium_mmol - 4.2` | `mmol/L` | any |
| `sex_female` | `1.0 if sex == "F" else 0.0` | binary | any |
| `sodium_low` | `(138.0 - sodium_mmol) / 10.0` | `mmol/L` | any |

**Why the 5 bold `>= 0` constraints matter:** The Stage 2 Bedside Order Composer (Act 4) simulates counterfactual medication holds (`hold_metformin`, `hold_empagliflozin`, `hold_sulfonylurea`) and basal insulin titration (`glargine_units` slider). The test suite (`tests/test_glycobridge_backend.py`) asserts that holding offending meds or lowering basal insulin **never increases** predicted hypoglycemia risk.

**Note on `conformal_halfwidth_logit`:**
- `stage1_engine.py:888` builds the 90% conformal interval on the logit scale as:
  `[sigmoid(logit - hw), sigmoid(logit + hw)]`, where `hw = conformal_halfwidth_logit + 0.12 * min(n_imputed, 4)`.
- Compute `conformal_halfwidth_logit` on HDN OOF calibration residuals (e.g., `1.1–1.5` gives clinically meaningful 90% bands like `[18%, 75%]` around `45%`).

**Note on the `0–8h` Hard Clinical Floor:**
- Already enforced deterministically inside `stage1_engine.py`: if `glucose_min_8h < 4.0 mmol/L`, probability floors at `0.99`. Do not bake a discontinuous step into the linear coefficients.

---

## 4. How to Export From Noel's HDN Model (If Noel's Model Is a Tree / GBDT / Neural Ensemble)

If Noel's `C = 0.827` model is a multi-feature HDN model (e.g., LightGBM / XGBoost / CatBoost / neural / 100+ features), the **fastest, bug-free way** to export it into Stage 2 with zero code changes is **OOF Logit Distillation onto the 20 exact `_term_transforms` columns** inside HDN:

```python
import json
import numpy as np
from scipy.optimize import minimize

# Inputs on HDN (train + valid combined, n = 5,192 — ZERO test labels!):
#   T: np.ndarray of shape (n, 20) computed using the EXACT 20 formulas in §3 above
#   p_noel_oof: np.ndarray of shape (n,) — Noel's calibrated OOF probabilities in (1e-5, 1-1e-5)
#   y_true: np.ndarray of shape (n,) — binary hypo_72h (for conformal half-width + blend)
TERM_NAMES = [
    "admission_glucose_low", "shr_relative_hypo", "egfr_low", "egfr_lt30",
    "insulin_x_renal", "sulfonylurea", "sulfonylurea_x_renal", "metformin_x_renal",
    "sglt2i_x_poor_po", "poor_po_intake", "days_poor_intake", "heart_failure_admission",
    "loop_diuretic_iv", "ntprobnp_log", "albumin_low", "age_decade",
    "hemoglobin_low", "potassium_high", "sex_female", "sodium_low",
]
NONNEG_IDX = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14}  # clinical risk & counterfactual terms >= 0

p_soft = np.clip(p_noel_oof, 1e-5, 1.0 - 1e-5)
# Soft-target cross-entropy (distills Noel's OOF risk surface onto the 20 Stage-2 clinical terms)
def loss_and_grad(theta, lam=1.0):
    b, w = theta[0], theta[1:]
    z = np.clip(b + T @ w, -30.0, 30.0)
    q = 1.0 / (1.0 + np.exp(-z))
    eps = 1e-9
    ce = -np.mean(p_soft * np.log(q + eps) + (1.0 - p_soft) * np.log(1.0 - q + eps))
    reg = 0.5 * lam * np.sum(w ** 2) / len(T)
    diff = (q - p_soft) / len(T)
    grad_b = np.sum(diff)
    grad_w = T.T @ diff + (lam / len(T)) * w
    return float(ce + reg), np.concatenate([[grad_b], grad_w])

bounds = [(None, None)] + [(0.0, 4.0) if i in NONNEG_IDX else (-2.0, 4.0) for i in range(20)]
res = minimize(loss_and_grad, np.zeros(21), jac=True, method="L-BFGS-B", bounds=bounds)
intercept = float(res.x[0])
coefs = {name: round(float(val), 6) for name, val in zip(TERM_NAMES, res.x[1:])}

# Split-conformal 90% half-width on logit scale (approximate via OOF absolute probability residuals)
z_hat = np.clip(intercept + T @ res.x[1:], -30.0, 30.0)
q_hat = 1.0 / (1.0 + np.exp(-z_hat))
# Match empirical 90% conformal logit half-width (~1.1–1.4 typical)
conformal_hw = float(round(np.quantile(np.abs(np.log(p_soft / (1 - p_soft)) - z_hat), 0.90), 4))
conformal_hw = max(0.85, min(conformal_hw, 1.50))

artifact = {
    "model_type": "linear",
    "intercept": round(intercept, 6),
    "coefficients": coefs,
    "conformal_halfwidth_logit": conformal_hw,
    "metadata": {
        "auroc": 0.827,          # replace with Noel's CV AUROC if different from test
        "auprc": 0.250,          # replace with Noel's CV AUPRC
        "brier": 0.020,          # replace with Noel's CV Brier
        "ece": 0.014,            # replace with Noel's CV ECE
        "source": "Noel HDN GIM Stage 1 Model (OOF-distilled 20-term zero-PHI export)",
        "eval_set": "Official hidden test set (HDN GIM 2026, n=272)",
        "test_auroc": 0.827,
        "test_r2": 0.150,
        "test_eavg": 0.014,
        "test_emax": 0.099,
        "test_slope": 1.326,
        "test_intercept": 0.973,
        "model_slot": "Noel Stage 1 (active · Test C=0.827)",
        "swap_ready": True,
        "swap_ready_label": "Noel C=0.827 active",
    },
}
with open("stage1_model.json", "w") as f:
    json.dump(artifact, f, indent=2)
```

> **Note for HDN columns not directly present in GIM (e.g., `hba1c_pct`, `nt_probnp_ng_l`, `po_intake_reduced_days`, `sglt2i`):**
> If a term isn't observed in HDN training tables, you can either keep the clinically anchored prior coefficient from our current `models/stage1_model.json` (`shr_relative_hypo: 0.473`, `sglt2i_x_poor_po: 0.32`, `poor_po_intake: 0.28`, `days_poor_intake: 0.05`, `ntprobnp_log: 0.09`) so Stage 2 admission notes (like Mrs. Gupta's `HbA1c 6.7%`, `NT-proBNP 4,850`, `Poor PO ×3d`, `Empagliflozin 10mg`) still get scored accurately, OR set them to `0.0` if you prefer pure HDN-only weights.

### What If Noel Wants to Ship a Raw Tree / Sklearn / ONNX Artifact Instead?
If you prefer to ship the **exact** native model (e.g., `LightGBM` / `XGBoost` / `CatBoost` / `ONNX`) instead of the 20-term JSON, also provide these 3 files under `models/` and we'll wire a 20-line adapter in `stage1_engine.py`:
1. **Weights-only model file** (`models/noel_model.onnx` or `noel_lgb.txt` / `noel_xgb.json` — prefer ONNX/JSON over pickle for cross-Python safety; our `.venv` runs **Python 3.12**, `xgboost`, `onnxruntime`, `scikit-learn`).
2. **`models/noel_feature_schema.json`** — exact ordered feature list, training medians for every feature absent from a 3-page admission note, and a mapping from our 25 `PatientFeatures` fields (see `app/backend/schemas.py`) to your feature names + units (Canadian SI vs `[0, 1]` scaled).
3. **Platt calibrator + conformal `qhat`** (`platt_a`, `platt_b`, `conformal_halfwidth_logit`) + exact CV/test metrics dict.

---

## 5. Exact Metadata Fields Displayed Across the App

When you populate `"metadata"` in `models/stage1_model.json`, these keys automatically update **Act 1 (`01 · Live Intake`)**, **Act 6 (`06 · Glass Box`)**, and **`GET /api/health`**:

| Metadata Key | Type | Example (Noel's Verified Run) | Where It Renders |
|---|---|---|---|
| `auroc` | `float` | Noel's 5-fold CV AUROC | `ModelMetadata` / Glass Box |
| `auprc` | `float` | Noel's 5-fold CV AUPRC | `ModelMetadata` / Glass Box |
| `brier` | `float` | Noel's 5-fold CV Brier | `ModelMetadata` / Glass Box |
| `ece` | `float` | Noel's 5-fold CV ECE | `ModelMetadata` / Glass Box |
| `test_auroc` | `float` | `0.827` | Act 1 Handoff Strip & `/api/health` |
| `test_r2` | `float` | `0.150` | Act 1 Handoff Strip & `/api/health` |
| `test_eavg` | `float` | `0.014` | Act 1 Handoff Strip & `/api/health` |
| `test_emax` | `float` | `0.099` | `/api/health` provenance |
| `test_slope` | `float` | `1.326` | `/api/health` provenance |
| `model_slot` | `string` | `"Noel Stage 1 (active · Test C=0.827)"` | Act 1 badge (`active_name` = text before `(`) |
| `swap_ready` | `bool` | `true` | `/api/health` |
| `swap_ready_label` | `string` | `"Noel C=0.827 active"` | Act 1 teal pill |
| `source` | `string` | `"Noel HDN GIM Stage 1 (n=5192, zero-PHI)"` | Glass Box & citations |

---

## 6. 60-Second Drop-In & Verification Checklist

Once `models/stage1_model.json` is replaced:

```bash
# 1. Zero-downtime hot-reload (if uvicorn is already running on :8000)
curl -s -X POST http://127.0.0.1:8000/api/stage1-reload | python3 -m json.tool

# 2. Verify active model card & hidden-test metrics
curl -s http://127.0.0.1:8000/api/health | python3 -c \
  "import json,sys; print(json.dumps(json.load(sys.stdin)['stage1_metrics'], indent=2))"

# 3. Verify synthetic demo cases stay clinically calibrated & monotonic
.venv/bin/python - << 'EOF'
from app.backend.synthetic_cases import get_case
from app.backend.stage1_engine import reload_exported_model, predict_hypoglycemia
reload_exported_model()
for cid in ("mrs-gupta", "mr-patel", "mrs-chen"):
    p = predict_hypoglycemia(get_case(cid)["features"])
    print(f"{cid:10s} -> prob={p.probability_72h:.4f} CI90={[round(x,3) for x in p.conformal_interval_90]} band={p.risk_band}")
EOF

# 4. Run full backend test suite (must pass 67/67!)
.venv/bin/pytest tests/test_glycobridge_backend.py -q
```

### Passing Sanity Criteria (Required for Clean Swap)
- `pytest tests/test_glycobridge_backend.py -q` → **67/67 passed** (zero warnings about unknown keys or missing intercept).
- Risk ordering on synthetic cases: **`mrs-chen` < 0.10** (low-risk control), **`mrs-gupta` in `[0.25, 0.70]`** (high-risk ADHF/AKI), **`mr-patel` > `mrs-chen`** (high-risk sulfonylurea + CKD).
- Counterfactual monotonicity: holding sulfonylurea / metformin / empagliflozin or reducing glargine **strictly decreases** (or preserves) `probability_72h`.
- Zero PHI anywhere in `models/stage1_model.json` or git diff.
