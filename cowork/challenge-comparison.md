---
title: Challenge Comparison — Diabetes vs. Heart Attack
tags:
  - hackathon
  - challenges
  - clinical-ai
updated: 2026-12-10
---

# Challenge Comparison: Track 1 vs. Track 2

Back to [[cowork]].

---

## Side-by-Side Overview

| Dimension | Challenge 1: Diabetes Treatment in Hospital | Challenge 2: Predicting Heart Attacks (AMI) |
| :--- | :--- | :--- |
| **HDN Dataset** | `GIM` (*General Internal Medicine ward v1.0.1*) | `GEMINI-Vital Heart Attack` (*Synthetic Dataset for Early Identification of AMI v1.0.0*) |
| **Cohort Filter** | Provided preprocessing script: $\ge 1$ antidiabetic med (AHFS `68:20*`) OR ICD-10 diabetes (`E10`, `E11`, `E13`, `E14`). Exclude non-diabetic patients. | General ED population across different medical conditions presenting to hospital. |
| **Target Label (`0/1`)** | `1` if raw serum blood glucose $< 4.0\text{ mmol/L}$ at least once within **hours 0–72** of admission. | `1` if patient had an acute myocardial infarction (AMI) within **first 6 hours** of presentation. |
| **Recommended Predictors** | `Encounters`, `Demographic Variables`, `Baseline Values`, and `Medication Administration` (**STRICTLY first 8 hours only** to prevent temporal confounding!). AHFS classes: Insulin (`68:20.08`), Metformin (`68:20.04`), DPP-4i (`68:20.05`), Sulfonylureas (`68:20.`, `68:20.20`), SGLT2i (`68:20.18`), GLP-1 (`68:20.06`), etc. | Any data tables: demographics, chronic comorbidities, initial labs (notably **troponin**), initial vitals. |
| **Held-Out Test Eval** | **Fri Dec 11 @ 8:45 AM**: generate `encounter_num, predicted_probability` CSV $\rightarrow$ run eval script $\rightarrow$ upload `<LastNames>_diabetes.PNG` | **Fri Dec 11 @ 8:45 AM**: generate `encounter_num, predicted_probability` CSV $\rightarrow$ run eval script $\rightarrow$ upload `<LastNames>_mi.PNG` |
| **Clinical Guidelines** | **Diabetes Canada**: Hypoglycemia in Adults; In-Hospital Management of Diabetes; Type 1 Glycemic Management; Type 2 Pharmacologic Update (2024) | **Canadian Cardiovascular Society (CCS)**: 2019 STEMI Reperfusion; CCS-AMI Classification; 2023 Antiplatelet Focused Update; CCS Secondary Prevention Pathway |
| **Standardized Demo Case** | **Mrs. Gupta** (72F, ADHF + AKI on CKD) | **Mr. Shah** (64M, silent/atypical NSTEMI presentation) |

---

## Clinical Deep Dive on the Demo Cases

### Challenge 1 Demo Case: **Mrs. Gupta** (72F)
> [!warning] Classic High-Risk Hypoglycemia Trap!
> Look closely at Mrs. Gupta's admission note — this is a **textbook severe hypoglycemia + medication safety crisis**:
> - **Presentation:** 72F admitted for acute decompensated heart failure (ADHF) + **AKI on CKD** ($\text{Cr} = 234\,\mu\text{mol/L}$, **$\text{eGFR} = 19\text{ mL/min/1.73m}^2$**).
> - **Oral intake reduced for 3 days**, yet she continued ALL home diabetes medications!
> - **Random blood glucose is ALREADY borderline low:** **$4.3\text{ mmol/L}$** (just $0.3\text{ mmol/L}$ above the $4.0\text{ mmol/L}$ hypoglycemia threshold!), with tight baseline **$\text{HbA1c} = 6.7\%$** (`0.067`).
> - **Medication Hazards in Hospital:**
>   1. **Insulin Glargine 16 U SC daily** $\rightarrow$ impaired renal insulin clearance ($\text{eGFR } 19$) + poor PO intake = massive hypoglycemia risk! Needs basal dose reduction (e.g., 20–50% reduction / close POC glucose monitoring).
>   2. **Metformin 500 mg BID** $\rightarrow$ **CONTRAINDICATED** at $\text{eGFR} < 30$ (lactic acidosis risk in AKI + ADHF — must HOLD!).
>   3. **Empagliflozin 10 mg daily** $\rightarrow$ SGLT2i with reduced oral intake + acute illness/dehydration = **euglycemic DKA risk** (sick-day SADMANS rule — must HOLD acutely, though SGLT2i is chronic HF therapy once stabilized!).
>   4. **Ramipril + HCTZ** $\rightarrow$ also SADMANS drugs in AKI!
>   5. **Linagliptin 5 mg daily** $\rightarrow$ low hypoglycemia risk, hepatically cleared (no renal dose adjustment needed, often safest oral agent if continued or held per inpatient insulin protocol).

### Challenge 2 Demo Case: **Mr. Shah** (64M)
> [!warning] Classic Atypical ("Silent") Diabetic NSTEMI!
> Look closely at Mr. Shah's presentation — designed to catch missed MIs:
> - **Presentation:** 64M with **NO chest pain** — only acute dyspnea, profuse diaphoresis, nausea, lightheadedness (classic anginal equivalent in 15-year Type 2 diabetes!).
> - **Heavy CV risk stack:** 15y T2DM, CKD G3b ($\text{eGFR } 34$), HTN, dyslipidemia, PAD (diminished pedal pulses), obesity ($\text{BMI } 32.5$), OSA, 30-pack-year former smoker, father died of MI at 58.
> - **Biomarkers & ECG:**
>   - Initial **hs-Troponin I = $185\text{ ng/L}$** $\rightarrow$ **3-hour repeat = $342\text{ ng/L}$** (dynamic rising delta = acute myocardial injury, NOT just chronic CKD elevation!).
>   - **ECG:** T-wave inversions + pathological Q waves, **NO ST-elevation** $\rightarrow$ points strongly to **NSTEMI** (high-risk ACS).
>   - **CXR + exam:** Mild pulmonary vascular congestion + bibasilar crackles + $\text{NT-proBNP } 1{,}240\text{ ng/L}$ (early ischemic HF / Killip class II).
> - **Clinical Actions Needed:** Immediate ACS protocol, antiplatelet loading (CCS 2023 guidelines; note he is already on ASA 81 mg), anticoagulation, urgent cardiology consult / early invasive strategy (GRACE score high), monitor renal function ($\text{eGFR } 34$) for contrast nephropathy, hold Metformin/SGLT2i periprocedurally.

---

## Strategic Recommendation for Team Selection

Both challenges are awesome, and our architecture works for either! Here is how they compare for **winning the 20-point rubric**:

1. **Challenge 1 (Diabetes Hypoglycemia) Pros:**
   - **Actionable "What-If" Counterfactual Simulation!** Because medications administered in the first 8 hours are direct model features, our Stage 2 UI can include an interactive **Medication Titration Simulator**: *"What happens to Mrs. Gupta's 72h hypoglycemia probability if we hold Metformin/Empagliflozin and reduce/hold Insulin Glargine?"* — judges LOVE interactive clinical decision support tied directly to the ML model!
   - Rich medication safety + Diabetes Canada SADMANS sick-day rules + dual Clinician/Patient views (even translating discharge/inpatient guidance into Hindi/Punjabi/French using `north-small-translate-1.0`!).
   - Slight caveat: Dataset requires careful cohort filtering and strict 8-hour medication windowing to avoid leakage.

2. **Challenge 2 (Heart Attack / AMI) Pros:**
   - **Time-critical triage framing** (missed atypical MI in ED — huge clinical urgency!).
   - Clean, direct prediction target (AMI within 6 hours) with strong physiological signal (troponin, vitals, comorbidities).
   - Cool Stage 2 features: **Serial Troponin Trajectory & Delta Analyzer** (0h vs 3h), **Missing Workup Flagger** (e.g., flag if serial ECG or repeat troponin is missing), **Automated CCS-AMI Risk Stratification + Antiplatelet Pathway** with grounded citations!
   - Slight caveat: `GEMINI-Vital Heart Attack` is synthetic and troponin can dominate the ML feature importance, so you need smart feature engineering + calibration to stand out on Criterion 2 ("Substantially exceeds benchmark").

---

## High-Impact "Score 5/5" Ideas (Works for Either Track)

1. **Stage 1 ML Excellence (Criterion 2):**
   - Compare Logistic Regression (L2), LightGBM/XGBoost, and a calibrated stacking ensemble via Stratified K-Fold CV.
   - Check both **AUROC** and **Calibration Curve / Brier Score / ECE**; apply Platt/isotonic calibration if tree models are overconfident.
   - Export **portable JSON weights or XGBoost JSON + feature metadata + exact median/IQR stats + SHAP/linear feature contributions** (100% auditable zero-PHI).
2. **Cohesive Cohere Multi-Feature Agent (Criterion 3):**
   - **Structured Extraction:** `command-a-plus-05-2026` with Pydantic `response_format` extracts validated SI-unit covariates + flags **missing labs/vitals** from raw clinical notes.
   - **Deterministic ML Tool Call:** Invokes local Stage 1 model $\rightarrow$ returns calibrated probability, confidence/imputed-field caveats, and per-feature risk drivers.
   - **Hybrid Clinical RAG:** Pre-indexed Canadian Guidelines (`embed-v5.0-pro` persisted in ChromaDB $\rightarrow$ `rerank-v5.0-pro` top-3) + optional bounded Exa search (`diabetes.ca`, `ccs.ca`, `canada.ca`).
   - **Native Grounded Citations:** `command-a-plus-05-2026` with `documents=` so every clinical recommendation links directly to the exact Canadian guideline passage!
   - **Canada-India Signature Features (Criterion 4!):**
     - **Dual-Audience View:** *Physician Order-Set & Risk Brief* + *Patient/Family Plain-Language Explainer* translated cleanly into **Hindi / Gujarati / Punjabi / French** via Cohere's exclusive `north-small-translate-1.0`!
     - **Voice Clinical Handoff:** Optional dictation input powered by `cohere-transcribe-03-2026`!
     - **Counterfactual "What-If" Simulator:** Sliders/toggles to see how holding a medication or receiving a new lab result shifts the Stage 1 model's predicted risk in real time.
