# GlucoGuard → GlycoBridge hookup

GlucoGuard is our Step 1 model. It predicts **P(any serum glucose < 4.0 mmol/L in hours 0–72 after admission)** for diabetic GIM stays, using data from the first 8 hours. It averages two calibrated models, XGBoost and logistic regression, each run through its own Platt calibrator. This folder is a drop-in scorer for the FastAPI backend.

| File | What it is |
|---|---|
| `glucoguard_model.json` | The trained bundle (format `glucoguard-ensemble-v1`, 160 KB, no patient data) |
| `glucoguard_scorer.py` | Single-file loader plus `predict(patient) -> dict`. **Standard library only**: a pure-Python tree walker replaces xgboost/numpy. |
| `risk_route.py` | `APIRouter` with `POST /api/risk` (Pydantic v2 request and response models) |
| `test_glucoguard.py` | pytest checks for the sanity numbers below |
| `examples/*.json` | Requests for Mrs. Gupta, a sulfonylurea variant of her case, and a minimal no-glucose case, plus two saved responses |

## 1. Install

The scorer has **no pip dependencies** and runs on Python ≥ 3.9. The route needs only `fastapi` and `pydantic>=2`, which the backend already has. You don't need xgboost, numpy or sklearn. The tree walker was checked against xgboost 3.4.1 on 2,000 random vectors with missing values: probability and contributions match to within 4e-7.

## 2. Drop in

```bash
cp glucoguard_model.json glucoguard_scorer.py risk_route.py  app/backend/
cp test_glucoguard.py tests/
```

In `app/backend/main.py`:

```python
from app.backend.risk_route import router as risk_router
app.include_router(risk_router)
```

The bundle is loaded once at import, from the file next to `glucoguard_scorer.py`. To load it from somewhere else, set `GLUCOGUARD_MODEL_PATH`. To use the model inside `stage1_engine.py` instead of the route, call `from app.backend.glucoguard_scorer import predict`.

## 3. Call it

```bash
curl -s localhost:8000/api/risk -H 'Content-Type: application/json' \
  -d @examples/mrs_gupta.json | python3 -m json.tool
```

```python
from app.backend.glucoguard_scorer import predict
predict({"age": 72, "sex": "F", "egfr": 19, "glucose_mmol_l": 4.3,
         "meds": ["metformin", "glargine", "empagliflozin", "linagliptin"], "other_med_classes": 2})
```

## 4. Request fields

Every field is optional, in SI units, and describes **hours 0–8 after admission**. If you omit a field, it is handled exactly as missing data was handled in training: XGBoost sees NaN and follows the tree's default branch, and LR fills the training median and sets a missing indicator. Don't send zeros for values that weren't measured.

| Key | Meaning |
|---|---|
| `age` | years |
| `sex` | `"F"` / `"M"`. Missing is encoded as female = 0, as in training. |
| `egfr` | mL/min/1.73m², CKD-EPI 2021. The model derives eGFR from creatinine, so if you send only `egfr`, `lab_cr` is back-calculated (eGFR 19 for a 72-year-old woman gives 230 µmol/L). If you send `lab_cr`, `egfr` is ignored. |
| `glucose_mmol_l` | Shortcut for one **serum** glucose reading at admission |
| `glucose_readings` | `[{"mmol_l": 5.1, "source": "serum"\|"poc", "hours": 1.5}]`. Readings outside 0–8 h are dropped, and so are values outside 0.5–60 for the summaries. The first serum reading becomes `lab_glur`. |
| `lab_*`, `vital_*` | Schema names from the table below, e.g. `lab_k`, `vital_spulse`. Extra labs such as `lab_tni` only count toward `n_labs_measured`. |
| `meds` | Drug or class names given in 0–8 h, e.g. `glargine`, `metformin`, `empagliflozin`, `linagliptin`, `glyburide`, `gliclazide`, `semaglutide`. Unknown names are ignored and reported in `notes`. |
| `other_med_classes` | Number of distinct **non-antidiabetic** drug classes given in 0–8 h, e.g. a loop diuretic or heparin. Default 0. |
| `pre_gim_icu` | true if the patient was in the ICU before the GIM admission |
| `from_service` | Referring service. Only `INTENSIVE CARE MEDICAL` and `TMA`/`TMB`/`TMC`/`TMD`/`TME GENERAL MEDICINE` are modelled; any other value (including ED) sets all service flags to 0. |
| Overrides | `n_meds_window0`, `n_labs_measured`, and any `glur_*/glpoc_*/gluc_any_*` summary, if you've already computed them |

### The 57 model features, in `schema.features` order

The scorer builds these itself. The median and missing indicator columns show the LR imputation from training.

| Feature | Meaning | Unit | LR median | Missing indicator | Plausible range (outside = missing) |
|---|---|---|---|---|---|
| `age` | Age | years | 70 | no | |
| `female` | Female sex | 1=female | 0 | no | |
| `lab_glur` | Admission (first) serum glucose | mmol/L | 9.1 | yes | 0.5-60 |
| `lab_cr` | Creatinine | µmol/L | 99 | yes | |
| `lab_urea` | Urea | mmol/L | 9.7 | yes | |
| `lab_na` | Sodium | mmol/L | 136 | yes | |
| `lab_k` | Potassium | mmol/L | 4.2 | yes | |
| `lab_co2` | Bicarbonate | mmol/L | 25 | yes | |
| `lab_alb` | Albumin | g/L | 33 | yes | |
| `lab_hgb` | Hemoglobin | g/L | 105 | yes | |
| `lab_plt` | Platelets | 10^9/L | 219 | yes | |
| `lab_iwbcr` | WBC | 10^9/L | 8.49 | yes | |
| `lab_ca` | Calcium | mmol/L | 2.18 | yes | |
| `lab_mg` | Magnesium | mmol/L | 0.77 | yes | |
| `lab_alt` | ALT | U/L | 17 | yes | |
| `lab_tbil` | Total bilirubin | µmol/L | 11 | yes | |
| `vital_spulse` | Heart rate | beats/min | 82 | yes | 20-250 |
| `vital_sbpsystolic` | Systolic BP | mmHg | 134 | yes | 50-280 |
| `vital_sbpdiastolic` | Diastolic BP | mmHg | 72 | yes | 20-180 |
| `vital_srespirations` | Respiratory rate | breaths/min | 20 | yes | 4-70 |
| `vital_so2saturation` | SpO2 | % | 97 | yes | 50-100 |
| `vital_stemperature` | Temperature | °C | 36.3 | yes | 30-43 |
| `glur_{count,min,mean,last}_8h` | Serum glucose summaries, 0–8 h | mmol/L (count: n) | 0 / 9.0 / 9.1 / 9.1 | count no, others yes | 0.5-60 |
| `glpoc_{count,min,mean,last}_8h` | Point-of-care glucose summaries (`lab_glpoc`) | mmol/L | 1 / 9.4 / 10 / 9.9 | count no, others yes | 0.5-60 |
| `gluc_any_{count,min,mean,last,std}_8h` | Serum + POC combined (std needs ≥ 2 readings) | mmol/L | 1 / 9.2 / 9.85 / 9.8 / 1.48 | count no, others yes | 0.5-60 |
| `egfr` | eGFR from `lab_cr`, age and sex | mL/min/1.73m² | 62.9 | yes | |
| `n_labs_measured` | Number of baseline labs drawn | count | 0 | no | |
| `glucose_measured` | Serum glucose drawn (1/0) | flag | 0 | no | |
| `med_{gliclazide_or_alfacalcidol, acarbose, metformin, dpp4, glp1, insulin, meglitinide, sglt2, sulfonylurea, tzd}` | Antidiabetic class given, 0–8 h | flag | 0 | no | |
| `n_antidiabetic_classes` | Number of the classes above, excluding gliclazide/alfacalcidol | count | 0 | no | |
| `n_meds_window0` | Distinct drug classes (AHFS columns) given, 0–8 h | count | 3 | no | |
| `pre_gim_icu` | ICU before GIM | flag | 0 | no | |
| `from_service=<level>` × 6 | Referring service one-hot | flag | 0 | no | |

In this dataset, **gliclazide sits in the unlabelled AHFS 68:20 column, not under sulfonylureas**. The scorer maps it to `med_gliclazide_or_alfacalcidol`, which follows the data but is clinically odd. Glyburide, glimepiride and glipizide map to `med_sulfonylurea`.

## 5. Response

```jsonc
{
  "probability": 0.1694,            // calibrated ensemble = (xgb + lr) / 2
  "risk_band": "high",              // low < 2.5% (base rate) <= moderate < 8% <= high
  "xgb": 0.3242, "lr": 0.0146,      // each Platt-calibrated
  "relative_to_base_rate": 6.78,
  "observed_hypo_0_8h": false,      // true if serum glucose < 4.0 was already seen in hours 0-8
  "top_drivers": [{"feature": "lab_glur", "label": "Admission serum glucose", "value": 4.3,
                   "missing": false, "unit": "mmol/L", "direction": "raises",
                   "log_odds": 0.994, "xgb_log_odds": 1.436, "lr_log_odds": 0.552}, "..."],
  "missing_features": ["lab_urea", "..."],
  "notes": ["lab_cr back-calculated from egfr=19: 230 umol/L"]
}
```

`top_drivers` are approximate per-feature log-odds attributions: Saabas path contributions for XGBoost, coef × z for LR (including the missing indicator), each multiplied by its Platt slope, then averaged. They show direction and rough size, not exact SHAP values. Drivers with `missing: true` come from an input that wasn't measured. Either filter them out of the UI or label them "not measured".

The band cut points are a UI convention: 2.5% is the cohort base rate, and 8% matches the team's existing 0.08 threshold. They are not validated clinical thresholds. To change them, edit `RISK_BANDS` in the scorer.

## 6. Sanity numbers

`pytest tests/test_glucoguard.py` checks these:

| Request | probability | xgb | lr | band |
|---|---|---|---|---|
| `examples/mrs_gupta.json` (72F, eGFR 19, serum glucose 4.3, metformin + glargine + empagliflozin + linagliptin, 2 other classes) | **0.1694** | 0.3242 | 0.0146 | high |
| `examples/mrs_gupta_sulfonylurea.json` (same case, but glargine + glyburide) | 0.2466 | 0.3569 | 0.1364 | high |
| `examples/minimal_no_glucose.json` (65M, metformin) | 0.0112 | 0.0115 | 0.0110 | low |
| `{}` (nothing) | 0.0146 | | | low |

For Mrs. Gupta, admission glucose dominates: no glucose gives 0.8%, 12 mmol/L gives 1.8%, 5.5 gives 4.5%, 4.3 gives 16.9%, and 3.8 gives 25%. Adding typical ADHF vitals (HR 88, RR 22, BP 128/70, SpO2 93, T 36.6) raises her from 16.9% to 19.7%.

## 7. Caveats

- **The output is a calibrated probability**, not a score. The cohort base rate is about 2.5%, so 17% means roughly 7× baseline. Show it as a percentage and don't rescale it. Don't let the LLM produce or change this number.
- **XGBoost and LR can disagree a lot**, as for Mrs. Gupta (32% vs 1.5%). The LR has a low intercept and gives rare drug classes (SGLT2 and DPP-4 inhibitors) large negative weights. Reporting both is honest; the ensemble is the headline number.
- **Missing vitals and labs carry signal in LR.** In training, unmeasured values correlated with lower risk (missing heart rate alone is about −1.26 log-odds for LR). Always send whatever vitals and labs you have.
- **A low already observed in hours 0–8 counts as the outcome.** The label includes hours 0–8, so serum glucose < 4.0 means the event has already happened, yet the model may report only 25–50%. When `observed_hypo_0_8h` is true, the UI should say "hypoglycemia already observed" rather than show a forecast.
- **Units are SI only.** Convert mg/dL to mmol/L (× 0.0555) at the parser boundary, before calling the scorer.
- Trained on one hospital's diabetic GIM stays (Health Data Nexus GIM v1.0.1). **Research demo only, not for clinical use.**
- **Zero PHI.** The bundle holds model weights and aggregate medians only. Send synthetic cases only and don't log real identifiers.
