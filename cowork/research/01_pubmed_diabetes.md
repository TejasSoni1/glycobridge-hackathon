# 01 — PubMed Research: Inpatient Hypoglycemia Prediction (Track 1 — Diabetes)

> [!info] Scope
> PubMed search (2023–2026) for high-impact, recent evidence on **predicting inpatient hypoglycemia (< 4.0 mmol/L within 72 h of admission)** using only **routine GIM admission data**: labs, vitals, demographics, 0–8 h medications. Every claim below is grounded in an actually-fetched abstract; PMIDs/URLs verified via the official PubMed wrapper (`pubmed_api.py`). Raw JSON pinned in `/tmp/nc_res_pubmed_diab/`.
>
> **Searches run** (`search_pubmed`, `--max_results 8`, recent-date filter `2023/01/01:2026/12/31[dp]`):
> 1. Inpatient hypoglycemia ML prediction + biomarkers → `s1_hypoglycemia_ml.json`
> 2. Stress hyperglycemia ratio / glycemic gap / relative hypoglycemia → `s2_shr.json`
> 3. AKI / CKD renal insulin clearance + inpatient hypoglycemia → `s3_aki_ckd.json`
> 4. SGLT2i sick-day / euglycemic DKA / in-hospital safety → `s4_sglt2.json`
> 5. Albumin, anemia, glycemic variability, HbA1c as hypoglycemia features → `s5_features.json`

---

## 🎯 Demo Case Check — Mrs. Gupta (72 F, ADHF + AKI-on-CKD)

| Marker | Value | Why it matters here |
|---|---|---|
| Glucose (adm) | **4.3 mmol/L** | Already borderline-low vs. outcome threshold 4.0 |
| HbA1c | 6.7 % | → estimated average glucose ≈ **8.06 mmol/L** (1.59·6.7 − 2.59) |
| **SHR** | **4.3 / 8.06 ≈ 0.53** | Profound *relative hypoglycemia* vs chronic glycemia |
| eGFR | **19** | Insulin clearance ↓↓ → exogenous insulin accumulates |
| Creatinine | 234 µmol/L | Confirms AKI-on-CKD (dose-adjust triggers) |
| Intake | Poor PO | Nutritional/fasting risk amplifier |
| Meds | Glargine, Metformin, Empagliflozin, Linagliptin | Glargine renal accumulation; metformin contraindicated eGFR < 30; SGLT2i sick-day hold |

Every feature below is computable from exactly this data class.

---

## 🥇 Top 7 Low-Hanging Fruit Opportunities

### 1. Early Glycemic Variability Features — minimum glucose, BG CV, BG gap (max − min)
- **Clinical/Biology Insight:** The single strongest, cheapest predictor of imminent inpatient hypoglycemia is the patient's own very-early glucose trajectory. A large multi-year EHR study (n = 21 052 insulin orders) found the **lowest blood glucose in the preceding 24 h** was the dominant predictor, ahead of insulin-dose features (AUC 0.81, logistic regression) ([PMID 36047538](https://pubmed.ncbi.nlm.nih.gov/36047538/)). A 2025 non-ICU study (n = 16 593) showed **BG coefficient of variation > 31 %** and **BG gap (max − min) > 10 mmol/L** on Days 0–2 independently predicted hypoglycemia ≤ 3.9 mmol/L on Days 3–6 ([PMID 41382148](https://pubmed.ncbi.nlm.nih.gov/41382148/)).
- **Exact Formula/Feature (GIM markers, 0–8 h window):**
  - `gluc_min_8h = min(POCT glucose, 0–8 h)` — Mrs. Gupta: **4.3**
  - `gluc_gap_8h = max(gluc) − min(gluc)` (mmol/L); binary flag `gluc_gap_8h > 10`
  - `gluc_cv_8h = SD(gluc)/mean(gluc)`; binary flag `> 0.31`
  - `gluc_slope_8h = (gluc_t8 − gluc_t0)/8` (mmol/L/h, downward slope = risk)
  - `hypo_borderline = 1 if gluc_min_8h < 5.0 mmol/L` (borderline band above the 4.0 outcome)
- **ML/AI Integration:**
  - *Stage 1:* numeric features straight into XGBoost/LR; both papers show **LR ≈ XGBoost/ANN** (AUC 0.762 vs 0.763; recall 0.44–0.49) → simple, interpretable baseline is competitive and demo-safe ([PMID 36047538](https://pubmed.ncbi.nlm.nih.gov/36047538/), [PMID 41382148](https://pubmed.ncbi.nlm.nih.gov/41382148/)).
  - *Stage 2:* the synthetic note's "glucose trend" sentences teach the text model the same signal (e.g., "glucose trended 5.2 → 4.3 mmol/L overnight on glargine").
- **Mrs. Gupta:** Admission 4.3 mmol/L flags `gluc_min < 5.0` immediately; if any downward slope or widening gap appears in 0–8 h POCT, risk score climbs without any new data.

### 2. Stress Hyperglycemia Ratio (SHR) / Glycemic Gap vs HbA1c-derived eAG — the "relative hypoglycemia" engine
- **Clinical/Biology Insight:** Absolute admission glucose misleads because it ignores the patient's chronic baseline. The **SHR = admission glucose ÷ HbA1c-derived estimated average glucose** shows robust **U/J-shaped** mortality/morbidity associations across critical illness, sepsis, HF and CKM-syndrome cohorts — both *high* and *low* SHR predict harm; **low SHR captures patients acutely below their usual glycemia** ([PMID 40317019](https://pubmed.ncbi.nlm.nih.gov/40317019/), [PMID 40128747](https://pubmed.ncbi.nlm.nih.gov/40128747/), [PMID 38725059](https://pubmed.ncbi.nlm.nih.gov/38725059/)). Combining SHR with glycemic variability adds independent predictive value in ML models with SHAP explainability ([PMID 40346649](https://pubmed.ncbi.nlm.nih.gov/40346649/)).
- **Exact Formula/Feature (SI units):**
  - `eAG_mmol = 1.59 × HbA1c(%) − 2.59` (validated in [PMID 40128747](https://pubmed.ncbi.nlm.nih.gov/40128747/))
  - `SHR = gluc_admission / eAG_mmol`
  - `glycemic_gap = gluc_admission − eAG_mmol` (negative gap = relative hypoglycemia)
  - Tertile/bin features per established U-shape; interaction `SHR × DM_status` ([PMID 40346649](https://pubmed.ncbi.nlm.nih.gov/40346649/))
- **ML/AI Integration:**
  - *Stage 1:* two continuous features + spline/bin encoding; SHAP-friendly (Boruta/SHAP validated in sepsis, [PMID 38725059](https://pubmed.ncbi.nlm.nih.gov/38725059/)).
  - *Stage 2:* note phrasing like "glucose 4.3 mmol/L well below estimated average glycemia ~8.1 mmol/L from HbA1c 6.7 %" grounds the narrative in the derived quantity.
- **Mrs. Gupta:** eAG = 1.59×6.7−2.59 ≈ **8.06 mmol/L**; SHR = 4.3/8.06 ≈ **0.53** → extreme low tail of the U-curve → the model should see strong hypoglycemia risk *even though* 4.3 mmol/L looks "normal" in isolation.

### 3. Renal Insulin-Clearance Features — eGFR / Creatinine / BUN gating of insulin exposure
- **Clinical/Biology Insight:** The kidney clears endogenous and exogenous insulin; in AKI/CKD the same insulin dose produces deeper, longer hypoglycemia. Contemporary inpatient insulin reviews explicitly flag **renal function (with weight, age, insulin-naïvety and nutritional status)** as a core dosing/titration determinant ([PMID 42036155](https://pubmed.ncbi.nlm.nih.gov/42036155/)). **Blood urea nitrogen** and **serum potassium** appeared as independent hypoglycemia predictors in the n = 16 593 model ([PMID 41382148](https://pubmed.ncbi.nlm.nih.gov/41382148/)); **renal dysfunction** and **albumin** were LASSO-selected in the n = 1 167 ML study ([PMID 41275263](https://pubmed.ncbi.nlm.nih.gov/41275263/)). KDIGO 2024 reinforces eGFR-based drug dosing and sick-day medication management to prevent AKI-era harms ([PMID 40197825](https://pubmed.ncbi.nlm.nih.gov/40197825/)).
- **Exact Formula/Feature:**
  - `egfr_band`: <15 / 15–29 / 30–44 / 45–59 / ≥60 (categorical dose-risk exposure)
  - `insulin_renal_load = total_insulin_units_0_8h / eGFR` (units per mL/min/1.73 m²)
  - `aki_flag` = Cr rise from prior value (or Cr ≥ 200 µmol/L proxy when no baseline)
  - `BUN` and `K+` as continuous features; `bun_creatinine_ratio`
  - `glargine_low_gfr = insulin_glargine × (eGFR < 30)` interaction
- **ML/AI Integration:**
  - *Stage 1:* interaction features let a tree model learn the clinical rule "halve basal insulin when eGFR < 30" as a split; calibrated logistic model keeps the demo explainable.
  - *Stage 2:* narrative template "AKI on CKD (eGFR 19) with reduced insulin clearance" encodes the mechanism for the text model.
- **Mrs. Gupta:** eGFR 19 + scheduled glargine = the textbook high-risk interaction; `insulin_renal_load` saturates the renal-frailty region of the feature space.

### 4. Nutritional / Fasting Risk Features — albumin, sex, insulin use, poor intake
- **Clinical/Biology Insight:** Low intake is a direct substrate for hypoglycemia once basal insulin is aboard. A 2026 multi-centre model (liquid neural net, n = 719, AUC 0.851) for hospitalized patients found **albumin, nutritional risk, fasting duration, insulin use, diabetes history, sex** were the LASSO-selected predictors of periprocedural hypoglycemia ([PMID 42548525](https://pubmed.ncbi.nlm.nih.gov/42548525/)); **albumin** also LASSO-selected in the inpatient T2DM ML model ([PMID 41275263](https://pubmed.ncbi.nlm.nih.gov/41275263/)). Enteral-nutrition cohorts show **lower average glycemia** independently tracks hypoglycemia (OR 0.387 per mmol/L higher mean glucose) ([PMID 38827166](https://pubmed.ncbi.nlm.nih.gov/38827166/)).
- **Exact Formula/Feature:**
  - `albumin` continuous (g/L) + `hypoalbuminemia = albumin < 35 g/L`
  - `poor_intake_flag` (0–8 h order/diet text → structured), `fasting_hours`
  - `intake_x_insulin = poor_intake_flag × total_insulin_0_8h` (interaction)
  - `nrs2002`-style nutrition screen proxy from albumin + BMI + intake
- **ML/AI Integration:**
  - *Stage 1:* interaction term lets the model learn "insulin without food is dangerous."
  - *Stage 2:* the phrase "poor PO intake since admission" in synthetic notes is a human-legible version of the same feature — Stage 2 can learn to *extract* it for Stage 1.
- **Mrs. Gupta:** poor PO intake + glargine/eGFR 19 stack multiplicatively — this interaction is the highest-leverage demo feature.

### 5. Sick-Day Medication Safety Features — SGLT2i hold, metformin eGFR gate, euglycemic-DKA guard
- **Clinical/Biology Insight:** In-hospital diabetes safety is as much about *what to stop* as what to predict. Multidisciplinary peri-operative/critical-care consensus: **withhold SGLT2 inhibitors the day before and day of acute illness/surgery** (carbohydrate shortage + SGLT2i → **euglycemic DKA**) ([PMID 39781571](https://pubmed.ncbi.nlm.nih.gov/39781571/)); euDKA incidence is rising with SGLT2i use and needs **fixed insulin infusion + titrated dextrose** protocols because standard glucose-triggered protocols fail ([PMID 40900206](https://pubmed.ncbi.nlm.nih.gov/40900206/)). In **heart failure** the balance differs — withholding SGLT2i may worsen CV status, so continuation is often defended ([PMID 38834489](https://pubmed.ncbi.nlm.nih.gov/38834489/), GDMT pillar [PMID 37254024](https://pubmed.ncbi.nlm.nih.gov/37254024/)); KDIGO 2024 formalizes sick-day holds incl. **metformin when eGFR < 30** ([PMID 40197825](https://pubmed.ncbi.nlm.nih.gov/40197825/)). Combined SGLT2i+GLP-1RA meta-analysis shows hypoglycemia remains a monitored harm endpoint ([PMID 42442791](https://pubmed.ncbi.nlm.nih.gov/42442791/)).
- **Exact Formula/Feature:**
  - `sglt2i_active = on Empagliflozin/Dapagliflozin/Canagliflozin at admission`
  - `sglt2i_sickday_risk = sglt2i_active × (poor_intake ∨ vomiting ∨ AKI ∨ infection)`
  - `euDKA_flags` = `sglt2i_active × (glucose < 14 mmol/L) × (anion_gap > 12 ∨ ketoacidosis)` — glucose *normal* but anion gap high is the euglycemic signature
  - `metformin_contraindicated = metformin × (eGFR < 30)`
  - `anion_gap = Na − Cl − HCO3` (routine electrolytes only)
- **ML/AI Integration:**
  - *Stage 1:* rule-flavored binary features + anion-gap continuous input; a guardrail rule can veto/alert regardless of model score (safety demo).
  - *Stage 2:* medication-reconciliation narrative; the text model learns "hold empagliflozin in acute illness; check anion gap" and can surface it as an actionable suggestion.
- **Mrs. Gupta:** empagliflozin + poor intake + AKI ⇒ sick-day hold + AG/ketone check; metformin is formally contraindicated at eGFR 19 — a clean, defensible safety flag to demo alongside the hypoglycemia risk score.

### 6. Lab-Based Outcome Labeling (avoid diagnosis-code label leakage)
- **Clinical/Biology Insight:** A 3-institution study showed **diagnosis-code labels for hypoglycemia (and AKI, hyperK, etc.) vary wildly vs lab-based ground truth**; models trained on codes inherit institutional coding bias ([PMID 38355486](https://pubmed.ncbi.nlm.nih.gov/38355486/)). For a credible hackathon pipeline, the 72 h outcome must be **lab/POCT-defined** (glucose < 4.0 mmol/L), not ICD-defined.
- **Exact Formula/Feature:** label `Y = 1` iff any glucose **< 4.0 mmol/L** in admission-hours (8 h, 72 h]; severity strata: < 3.9 (Level 1, matches [PMID 41382148](https://pubmed.ncbi.nlm.nih.gov/41382148/) ≤ 3.9 mmol/L convention, and the < 70 mg/dL convention of [PMID 36047538](https://pubmed.ncbi.nlm.nih.gov/36047538/)) / < 3.0 (Level 2).
- **ML/AI Integration:**
  - *Stage 1:* deterministic label builder in the data pipeline; report prevalence ~10–19 % consistent with literature event rates ([PMID 36047538](https://pubmed.ncbi.nlm.nih.gov/36047538/) 9 % within 24 h of insulin order; [PMID 41275263](https://pubmed.ncbi.nlm.nih.gov/41275263/) 18.85 %).
  - *Stage 2:* never leak the label into synthetic note text for training notes — notes describe *trajectory*, pipeline computes *label*.
- **Mrs. Gupta:** if her 8–72 h glucose dips below 4.0 (plausible from 4.3 on glargine + eGFR 19), she is a positive case — exactly the patient the system exists to catch.

### 7. Simple-Model-First + SHAP Explainability (methodology breakthrough)
- **Clinical/Biology Insight:** Across recent inpatient hypoglycemia papers, **logistic regression matched or beat neural nets** (LR AUC 0.763 vs ANN 0.762, [PMID 41382148](https://pubmed.ncbi.nlm.nih.gov/41382148/); LR recall 0.44 > XGBoost 0.32 at fixed precision, [PMID 36047538](https://pubmed.ncbi.nlm.nih.gov/36047538/)) and **XGBoost/RF + LASSO + SHAP** is the accepted high-accuracy regime ([PMID 41275263](https://pubmed.ncbi.nlm.nih.gov/41275263/), [PMID 42548525](https://pubmed.ncbi.nlm.nih.gov/42548525/), [PMID 40346649](https://pubmed.ncbi.nlm.nih.gov/40346649/)). Meanwhile, the NEJM-era evidence shows aggressive glucose targets mainly **triple severe-hypoglycemia risk (RR 3.38)** without mortality benefit ([PMID 38864749](https://pubmed.ncbi.nlm.nih.gov/38864749/), [PMID 37754283](https://pubmed.ncbi.nlm.nih.gov/37754283/)) — i.e., *predict-then-protect* beats *intensify-control*.
- **Exact Formula/Feature:** pipeline = LASSO/variance filter → LR baseline → XGBoost; SHAP beeswarm; report recall at fixed precision (per-insulin-order setting used precision 0.30, [PMID 36047538](https://pubmed.ncbi.nlm.nih.gov/36047538/)).
- **ML/AI Integration:**
  - *Stage 1:* keep the numeric model inside the Stage-1 tool (per workspace rule — all ML math in Canadian SI units, inside the model tool).
  - *Stage 2:* SHAP top-3 reasons printed into the clinician-facing explanation string — the LLM narrates, never computes.
- **Mrs. Gupta:** demo-ready explanation: "Highest risk drivers: glucose 4.3 close to threshold, SHR 0.53 (relative hypoglycemia), eGFR 19 with active glargine, poor intake."

---

## 📚 Full Verified Reference List (from actual `fetch_article_abstracts` output)

| # | PMID | Title | Year | URL |
|---|---|---|---|---|
| 1 | 41382148 | Comparison of logistic regression and artificial neural network models for predicting hypoglycemia in non-ICU inpatients with diabetes | 2025 | https://pubmed.ncbi.nlm.nih.gov/41382148/ |
| 2 | 41275263 | Construction and validation of a hypoglycemia risk prediction model for hospitalized type 2 diabetes patients based on machine learning | 2025 | https://pubmed.ncbi.nlm.nih.gov/41275263/ |
| 3 | 42548525 | Development of an interpretable machine learning model and web application for peri-colonoscopy hypoglycemia risk in hospitalized patients undergoing colonoscopy | 2026 | https://pubmed.ncbi.nlm.nih.gov/42548525/ |
| 4 | 36047538 | Development and Validation of Inpatient Hypoglycemia Models Centered Around the Insulin Ordering Process | 2024 | https://pubmed.ncbi.nlm.nih.gov/36047538/ |
| 5 | 40128747 | The prognostic significance of stress hyperglycemia ratio in evaluating all-cause and cardiovascular mortality risk among individuals across stages 0-3 of cardiovascular-kidney-metabolic syndrome: evidence from two cohort studies | 2025 | https://pubmed.ncbi.nlm.nih.gov/40128747/ |
| 6 | 38725059 | Association between the stress hyperglycemia ratio and 28-day all-cause mortality in critically ill patients with sepsis: a retrospective cohort study and predictive model establishment based on machine learning | 2024 | https://pubmed.ncbi.nlm.nih.gov/38725059/ |
| 7 | 40317019 | Relationship between stress hyperglycaemic ratio (SHR) and critical illness: a systematic review | 2025 | https://pubmed.ncbi.nlm.nih.gov/40317019/ |
| 8 | 40346649 | Combined assessment of stress hyperglycemia ratio and glycemic variability to predict all-cause mortality in critically ill patients with atherosclerotic cardiovascular diseases across different glucose metabolic states: an observational cohort study with machine learning | 2025 | https://pubmed.ncbi.nlm.nih.gov/40346649/ |
| 9 | 40517244 | Stress hyperglycemia ratio and the risk of new-onset chronic diseases: results of a national prospective longitudinal study | 2025 | https://pubmed.ncbi.nlm.nih.gov/40517244/ |
| 10 | 42036155 | Insulin Therapy (Medical Clinics of North America review) | 2026 | https://pubmed.ncbi.nlm.nih.gov/42036155/ |
| 11 | 38864749 | A Patient-Level Meta-Analysis of Intensive Glucose Control in Critically Ill Adults (NEJM Evidence) | 2024 | https://pubmed.ncbi.nlm.nih.gov/38864749/ |
| 12 | 37754283 | Tight Blood-Glucose Control without Early Parenteral Nutrition in the ICU (NEJM) | 2023 | https://pubmed.ncbi.nlm.nih.gov/37754283/ |
| 13 | 38827166 | Nomogram for Predicting Hypoglycemia in Type 2 Diabetes Mellitus Patients Treated with Insulin Pump During Enteral Nutrition | 2024 | https://pubmed.ncbi.nlm.nih.gov/38827166/ |
| 14 | 39781571 | Elective peri-operative management of adults taking GLP-1ra, GIP agonists and sodium-glucose cotransporter-2 inhibitors: a multidisciplinary consensus statement | 2025 | https://pubmed.ncbi.nlm.nih.gov/39781571/ |
| 15 | 38834489 | Risk of perioperative discontinuation of SGLT2 inhibitors | 2024 | https://pubmed.ncbi.nlm.nih.gov/38834489/ |
| 16 | 40900206 | Developing a Protocol for Management of Euglycemic Diabetic Ketoacidosis | 2025 | https://pubmed.ncbi.nlm.nih.gov/40900206/ |
| 17 | 40197825 | KDIGO 2024 clinical practice guideline on evaluation and management of chronic kidney disease: A primer on what pharmacists need to know | 2025 | https://pubmed.ncbi.nlm.nih.gov/40197825/ |
| 18 | 37254024 | Guideline-Directed Medical Therapy for the Treatment of Heart Failure with Reduced Ejection Fraction | 2023 | https://pubmed.ncbi.nlm.nih.gov/37254024/ |
| 19 | 42442791 | Cardiovascular and renal outcomes of combined SGLT2 inhibitors and GLP-1 receptor agonists versus monotherapy in patients with type 2 diabetes mellitus: a network meta-analysis (CMAJ) | 2026 | https://pubmed.ncbi.nlm.nih.gov/42442791/ |
| 20 | 38355486 | Characterizing the limitations of using diagnosis codes in the context of machine learning for healthcare | 2024 | https://pubmed.ncbi.nlm.nih.gov/38355486/ |
| 21 | 37922214 | Diabetes mellitus and blood glucose variability increases the 30-day readmission rate after kidney transplantation | 2024 | https://pubmed.ncbi.nlm.nih.gov/37922214/ |

> [!note] Excluded as off-topic after abstract inspection
> Fetched but not cited as evidence (neonatal/veterinary/transplant/urology/monitoring-hardware contexts): PMIDs 38533291, 39061708, 37645370, 38947417, 39451871, 38285598, 38425037, 38954371, 41024539.

---

## 🔧 Feature Engineering Cheat-Sheet (all SI units, GIM-admission-compatible)

```
gluc_min_8h            = min glucose (mmol/L) in 0–8 h          [dominant predictor]
gluc_gap_8h            = max − min glucose; flag > 10 mmol/L
gluc_cv_8h             = SD/mean; flag > 0.31
eAG_mmol               = 1.59 × HbA1c(%) − 2.59
SHR                    = gluc_adm / eAG_mmol        (Mrs. Gupta ≈ 0.53 — extreme low)
glycemic_gap           = gluc_adm − eAG_mmol        (negative = relative hypoglycemia)
egfr_band              = <15 / 15–29 / 30–44 / 45–59 / ≥60
insulin_renal_load     = insulin_units_0_8h / eGFR
aki_flag, BUN, K+      = routine renal panel
albumin, hypoalb<35    = nutrition/severity
poor_intake_flag × insulin = interaction (the "insulin without food" feature)
sglt2i_sickday_risk    = SGLT2i × (poor intake ∨ AKI ∨ infection)
metformin_contra       = metformin × (eGFR < 30)
anion_gap              = Na − Cl − HCO3  (euDKA guard when SGLT2i aboard)
Y (label)              = glucose < 4.0 mmol/L in (8 h, 72 h] — lab-based, never ICD
```

## ▶️ Reproduce this research

```bash
# From workspace root
cd /Users/tejas/dev/Hackathon/c-i-ai
mkdir -p /tmp/nc_res_pubmed_diab
# example search (one per file; script refuses to overwrite):
uv run /Users/tejas/.gemini/config/plugins/scientific-literature/skills/pubmed_database/scripts/pubmed_api.py \
  /tmp/nc_res_pubmed_diab/s2_shr.json search_pubmed \
  --query '"stress hyperglycemia ratio"[tiab] ... AND "2023/01/01"[dp] : "2026/12/31"[dp]' \
  --max_results 8 --sort_by relevance
# abstract batch:
uv run .../pubmed_api.py /tmp/nc_res_pubmed_diab/abs_batch1.json fetch_article_abstracts \
  --pmids "41382148,42548525"
```

Related notes: [[02_pubmed_ami]] (Track 2 sibling) • [[cowork]] (workspace log)
