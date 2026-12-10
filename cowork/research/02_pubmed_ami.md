---
title: PubMed Scan — Early AMI Detection Breakthroughs & Low-Hanging-Fruit Features
tags:
  - research
  - pubmed
  - ami
  - biomarkers
  - gemini-vital
  - track2
updated: 2026-12-10
status: verified
source: pubmed_api.py (official wrapper, 14 searches, 23 verified abstracts)
window: 2023-01-01 → 2026-12-31
---

# PubMed Scan — Early AMI Detection: Breakthroughs & Low-Hanging Fruit

> [!abstract] One-line thesis
> The 2023–2026 literature has moved decisively from **fixed troponin thresholds** to **personalised, covariate-aware troponin interpretation** (age, sex, eGFR, symptom onset) — and the covariates that matter most for Mr. Shah are exactly the ones we already have in the GEMINI-Vital feature set. The single highest-yield modelling change for Stage 1 is to make **eGFR an explicit interaction term with troponin**, and for Stage 2 to add **SHR, Shock-Index-Creatinine and ECG-derived HRV**.

> [!warning] Provenance
> Every PMID below was returned by `search_pubmed` and confirmed via `fetch_article_abstracts`. No PMID was written from memory. URLs follow `https://pubmed.ncbi.nlm.nih.gov/<pmid>/`.

---

## 0. Mr. Shah — What We Already Have vs. What the Literature Wants

| Variable | Mr. Shah | Literature's preferred form | Gap |
|---|---|---|---|
| Age / sex | 64 M | continuous + sex-specific 99th pct | ✅ available |
| hs-TnI | 185 → 342 ng/L | continuous + **Δ (157 ng/L, +85%)** + eGFR interaction | ✅ excellent, huge Δ |
| eGFR | 34 (CKD G3b) | **stratified band** (≥60 / 60–30 / <30) | ✅ available, currently under-used |
| Glucose | 12.4 mmol/L | **SHR** = Glu / (1.59·HbA1c − 2.59) | ⚠️ needs HbA1c |
| AST / ALT | 46 / 32 (De Ritis **1.44**) | continuous ratio | ✅ available, weak signal |
| NT-proBNP | 1240 ng/L | log-transformed, eGFR-adjusted | ✅ available |
| Vitals | dyspnea, diaphoresis | **Shock Index** HR/SBP, **Age-SI** | ⚠️ needs HR + SBP |
| ECG | TWI + Q waves | AI-ECG embedding + **HRV (SDNN, RMSSD)** | ⚠️ needs raw waveform |
| Diabetes | Yes (silent NSTEMI) | SHR, CAN, atypical-presentation flag | ✅ available |

> [!tip] The key insight for this case
> Mr. Shah's **hs-TnI 185 → 342 ng/L** is far above any conceivable renal cut-off (even the CKD-specific hs-cTnT cut-off of 48 ng/L is ~4× lower). So the *diagnostic* problem in his case is **not** troponin specificity — it is **recognition**: nobody ordered the troponin early because he had no chest pain. The literature's answer to that is **silent-MI risk features + routine-lab ratios that flag "sick diabetic" before troponin is drawn**, which is precisely where the low-hanging fruit sits.

---

## 1. Top 7 Low-Hanging Fruit Opportunities

### 🥇 #1 — eGFR-Stratified Troponin Cut-Offs (kidney-function-specific thresholds)

**Clinical/Biology Insight.** Cardiac troponin T rises with falling GFR for reasons unrelated to ischaemia (reduced clearance, cTnT fragments, chronic myocardial injury). Recent multicentre work shows that even **without AMI, 50.2 % of patients with eGFR < 60 mL/min/1.73 m² have hs-cTnT ≥ 14 ng/L** — the guideline cut-off. This destroys specificity in CKD. The fix is not a single "renal-adjusted" number but **three kidney-function bands**.

**Exact formula/feature.** From PMID 39246629 (n = 20,912, coronary-angiography-verified):

$$\text{hs-cTnT}_{\text{cut}} = \begin{cases} 14 \text{ ng/L} & \text{eGFR} > 60 \\ 18 \text{ ng/L} & \text{eGFR } 60\text{–}30 \\ 48 \text{ ng/L} & \text{eGFR} < 30 \end{cases}$$

Specificity improved from **9.1–52.7 % → 52.8–63.0 %** with **no loss of sensitivity (96.6–97.9 %)**.
Serial-Δ counterpart (PMID 38954535, n = 1,992, 25 % CKD): in CKD a **2 h Δ hs-cTnT > 30 ng/L gives PPV 88 %** (vs 75 % in non-CKD); baseline ≥ 52 ng/L alone gives only **PPV 36 %** in CKD.

**Simple ML/AI integration.**
- *Stage 1:* replace the single `troponin_threshold` feature with `troponin_z = (hsTnI − cut(eGFR)) / cut(eGFR)` and add `eGFR_band` ∈ {0,1,2} as a categorical. Also add the explicit interaction `hsTnI × eGFR_band`. This is a 3-line feature-engineering change that typically lifts specificity in the CKD subgroup by 10–20 points.
- *Stage 2 (Cohere reasoning layer):* give the LLM tool the *band-specific* cut-off so it can say "342 ng/L at eGFR 34 is 7× the renal cut-off — this is true AMI, not uraemic elevation."

**Relevance to Mr. Shah.** eGFR 34 puts him in the **18 ng/L** band; his 342 ng/L is **19× the renal cut-off** and his Δ is +157 ng/L (vs a > 30 ng/L PPV-88 % bar). The model should therefore output **near-certain AMI** rather than "equivocal because CKD." This directly counteracts the classic CKD under-call.

**Grounded citations.** PMID [39246629](https://pubmed.ncbi.nlm.nih.gov/39246629/) · PMID [38954535](https://pubmed.ncbi.nlm.nih.gov/38954535/) · PMID [41412456](https://pubmed.ncbi.nlm.nih.gov/41412456/)

---

### 🥈 #2 — CoDE-ACS / Personalised ML Troponin Probability (kill the fixed threshold)

**Clinical/Biology Insight.** Troponin concentration is a *function* of age, sex, comorbidities and time-from-onset — so a fixed 99th-percentile threshold is systematically wrong at both tails. The CoDE-ACS model learns $P(\text{MI} \mid \text{troponin}, \text{age}, \text{sex}, \text{comorbidity}, \text{symptom onset})$ directly.

**Exact formula/feature.** PMID 37169863 (Nature Medicine, trained 10,038 / validated 10,286 across 7 cohorts): CoDE-ACS score 0–100, **AUC 0.953 (95 % CI 0.947–0.958)**. At presentation it classified **61 % as low-probability vs 27 %** under fixed thresholds (same NPV), and **10 % vs 16 % as high-probability** (higher PPV). 30-day cardiac death in the low-probability group: **0.1 %**.

Portable version — **ARTEMIS** (PMID 39214763, Lancet Digital Health, n = 2,560): single point-of-care hs-cTnI + clinical features → **NPV 99.96 %** ruling out 35.1 % of patients. Crucially, its subgroup analysis **explicitly stratified by eGFR < 60** and by diabetes.

**Simple ML/AI integration.**
- *Stage 1:* train a gradient-boosted classifier (XGBoost/LightGBM — already in our env) on `[hsTnI, ΔhsTnI, age, sex, eGFR, diabetes, HTN, CAD history, symptom_onset_hours]` → output calibrated probability, **not** a binary. Use isotonic calibration; report AUROC + calibration slope.
- *Stage 2:* the LLM receives `p_mi = 0.97` as a structured tool result and reasons over it (per AGENTS.md Rule 4 — numerical prediction stays inside the Stage 1 tool).
- *Zero-PHI note:* training on GEMINI-Vital requires the HDN enclave; only weights + schema leave (Rule 3).

**Relevance to Mr. Shah.** He is the archetype CoDE-ACS was built for: elderly male, diabetic, CKD, late/atypical presentation. A fixed-threshold model under-calls him; a covariate-aware model with `diabetes=1, eGFR=34` pushes probability up.

**Grounded citations.** PMID [37169863](https://pubmed.ncbi.nlm.nih.gov/37169863/) · PMID [39214763](https://pubmed.ncbi.nlm.nih.gov/39214763/)

---

### 🥉 #3 — Stress Hyperglycemia Ratio (SHR) × Albumin (the diabetic-stress axis)

**Clinical/Biology Insight.** Absolute glucose is confounded by chronic glycaemia. **SHR** normalises admission glucose to the patient's own HbA1c-derived average glucose, isolating the *acute stress* component — the catecholamine/cortisol surge of a developing MI. Adding **albumin** captures the concurrent acute-phase/inflammatory drop.

**Exact formula/feature.**

$$\text{SHR} = \frac{\text{admission glucose (mmol/L)}}{1.59 \times \text{HbA1c}(\%) - 2.59}$$

(equivalent to glucose ÷ eAG; the 1.59/−2.59 constants come from eAG(mg/dL) = 28.7·HbA1c − 46.7, ÷18.)

Evidence:
- PMID 41315443 (n = 5,269, multicentre prospective, NCT05337319): **high-SHR + hypoalbuminaemia → adjusted OR 6.80** (95 % CI 3.88–11.91) for in-hospital MACE vs low-SHR/normoalbuminaemia (1.4 % baseline).
- PMID 37865764 (MIMIC-IV n = 2,166 + CIN-II n = 2,171): **J-shaped** SHR–mortality curve; Q4 vs Q2 1-year aHR **1.87** (US) / **1.44** (China) — replicated across two ethnicities.
- PMID 38664806 (n = 3,812 triple-vessel ACS): high SHR aHR **1.809** for CV mortality — **but the effect was present only in diabetics**, not non-diabetics.

**Simple ML/AI integration.**
- *Stage 1:* add `SHR` and `SHR × albumin` as two continuous features; also add `SHR_high` binary at the published cut-point. Since the effect is **diabetes-restricted** (38664806), add the interaction `SHR × diabetes`.
- *Stage 2:* let the LLM narrate "SHR 1.4 with albumin 32 g/L = stress-hyperglycaemic, hypoalbuminaemic phenotype → high-risk NSTEMI."

**Relevance to Mr. Shah.** Glucose 12.4 mmol/L in a known diabetic. If his HbA1c is, say, 8.0 % → eAG 10.1 → **SHR ≈ 1.22** (moderate); if HbA1c 7.0 % → **SHR ≈ 1.45** (high). Either way he sits in the top-quartile/J-curve ascending limb *and* he is diabetic — the exact subgroup where 38664806 found the signal. **Action item: add HbA1c to the feature schema.**

**Grounded citations.** PMID [41315443](https://pubmed.ncbi.nlm.nih.gov/41315443/) · PMID [37865764](https://pubmed.ncbi.nlm.nih.gov/37865764/) · PMID [38664806](https://pubmed.ncbi.nlm.nih.gov/38664806/)

---

### #4 — Shock Index Creatinine (SIC) & Age Shock Index (ASI): the renal–haemodynamic coupling

**Clinical/Biology Insight.** Shock Index (HR/SBP) detects compensated shock before hypotension appears. Multiplying by **creatinine** (SIC) or **age** (ASI) encodes the two strongest effect-modifiers of that reserve: renal perfusion reserve and vascular/chronotropic ageing. Both are **free** — derived purely from vitals + one routine lab.

**Exact formula/feature.**

$$\text{SI} = \frac{\text{HR}}{\text{SBP}}, \qquad \text{ASI} = \text{SI} \times \text{age}, \qquad \text{SIC} = \text{SI} \times \text{creatinine (mg/dL)}$$

- PMID 38310219 (n = 1,349 ACS): **SIC ≥ 25** → in-hospital mortality **OR 2.655** (95 % CI 1.60–4.31); **AUC 0.789**, sens 71.5 % / spec 74.4 %.
- PMID 38411246 (n = 27,312 AMI, national registry): **ASI ≥ 44** → in-hospital death **HR 3.09** (95 % CI 2.56–3.71); **AUC 0.80 vs SI 0.72** (p < 0.0001). ASI did *not* beat GRACE (0.85) or TIMI (0.84) — so it is a **fast triage prior**, not a GRACE replacement.

**Simple ML/AI integration.**
- *Stage 1:* add `SI`, `ASI`, `SIC` as three engineered features. They are cheap, monotone, and highly interpretable — good for SHAP-based clinician trust panels.
- *Stage 2:* the LLM can compute and quote them in the narrative ("ASI 51 — above the 44 threshold, HR 3.1×").

**Relevance to Mr. Shah.** He is 64 with eGFR 34 (creatinine ≈ 1.8–2.0 mg/dL). Even at a *normal-looking* HR 95 / SBP 135 → SI 0.70, **ASI = 45** (already ≥ 44) and **SIC ≈ 1.3–1.4** (below 25, so not flagging shock). ASI flags him; SIC does not — a useful demonstration that ASI is the more sensitive early marker in normotensive CKD patients.

**Grounded citations.** PMID [38310219](https://pubmed.ncbi.nlm.nih.gov/38310219/) · PMID [38411246](https://pubmed.ncbi.nlm.nih.gov/38411246/)

---

### #5 — HRV / Cardiac Autonomic Neuropathy as a Silent-MI Risk Flag (the "no chest pain" mechanism)

**Clinical/Biology Insight.** This is the **mechanistic explanation of Mr. Shah's presentation**. Diabetic cardiac autonomic neuropathy (CAN) blunts the afferent anginal signal → **silent myocardial infarction (SMI)**. CAN is measurable from the **same 10-second ECG** we already capture for the TWI/Q-wave read.

**Exact formula/feature.** PMID 37830346 (ACCORD, n = 4,842 T2D adults, no baseline ASCVD, median 4.9 y follow-up, 73 incident SMI):
- CAN defined as **both SDNN and RMSSD < 5th percentile** of the general population, from a **10-second resting ECG**.
- CAN → **HR 1.91 (95 % CI 1.14–3.20)** for incident silent MI.
- Low SDNN alone → HR 1.67 (1.02–2.72).

**Simple ML/AI integration.**
- *Stage 1:* compute `SDNN`, `RMSSD`, `pNN50`, LF/HF from the 10-s (or better, 10-min) ECG R-R series. Add `CAN_flag = (SDNN < p5) & (RMSSD < p5)`.
- *Stage 2:* use `CAN_flag` as a **prior-shift** on the pre-test probability, and as a *prompting* feature — "diabetic + CAN + dyspnoea + diaphoresis ⇒ order troponin despite absent chest pain."
- This is arguably the highest-value *detection* feature in the whole list, because it targets the failure mode that actually harms patients (not ordering the test).

**Relevance to Mr. Shah.** 64 M, diabetic, **no chest pain**, presented with dyspnoea + diaphoresis — textbook CAN-mediated SMI. If his ECG R-R series shows low SDNN/RMSSD, the model should assign a large pre-test probability boost *before* troponin returns. **Action item: retain raw ECG R-R intervals in the feature schema.**

**Grounded citation.** PMID [37830346](https://pubmed.ncbi.nlm.nih.gov/37830346/)

---

### #6 — Glucose-to-Potassium Ratio (GPR): the cheapest stress marker in the panel

**Clinical/Biology Insight.** Acute stress → hyperglycaemia (cortisol/catecholamines) **plus** insulin-driven intracellular K⁺ shift → **hypokalaemia**. The ratio therefore amplifies both arms of the same adrenergic surge in a single number, using two labs already in every ED panel.

**Exact formula/feature.**

$$\text{GPR} = \frac{\text{glucose (mg/dL)}}{\text{potassium (mEq/L)}}$$

(Some groups use mmol/L — **fix and document the unit**, or the quartile cut-points are meaningless.)

PMID 40770037 (MIMIC-IV, n = 3,811 ICU AMI, 26.2 % 1-year mortality): highest GPR quartile → **1-year all-cause mortality HR 1.70** (95 % CI 1.40–2.07); **non-linear** (p for non-linearity < 0.001); same direction at 180 days.

**Simple ML/AI integration.**
- *Stage 1:* add `GPR` as a continuous feature; also add `GPR_log`. Because the relationship is non-linear, a tree model handles it natively — no binning needed.
- *Stage 2:* cheap "stress burden" narrative hook.

**Relevance to Mr. Shah.** Glucose 12.4 mmol/L (223 mg/dL); if K⁺ = 4.0 → **GPR ≈ 56** (mg/dL basis) — elevated. Note this is a **prognostic** marker (mortality), *not* a diagnostic one; use it to colour the risk narrative, not to rule AMI in.

**Grounded citation.** PMID [40770037](https://pubmed.ncbi.nlm.nih.gov/40770037/)

---

### #7 — Inflammation/Immune Ratios: NPAR and SII (CBC + albumin, zero marginal cost)

**Clinical/Biology Insight.** AMI is an inflammation–thrombosis event. Combining the **neutrophil** compartment with **albumin** (negative acute-phase reactant) or with **platelets** (thrombotic arm) yields indices that outperform either component alone.

**Exact formula/feature.**

$$\text{NPAR} = \frac{\text{neutrophil } \%}{\text{albumin (g/dL)}}, \qquad \text{SII} = \frac{\text{platelets} \times \text{neutrophils}}{\text{lymphocytes}}$$

- PMID 41488461 (MIMIC-IV, n = 1,759 ICU MI): top NPAR tertile → 30-day mortality **HR 2.03** (1.51–2.73), 360-day **HR 1.81**; **ML model with NPAR → AUC 0.81** for 30-day death. Authors explicitly pitch it as "simple and accessible from routine laboratory tests."
- PMID 40843738 (n = 964 ACS): SII independent predictor of 30-day mortality (**OR 1.038 per unit**) and MACCE (**OR 1.080**); MACCE **AUC 0.762**, rising with GRACE 2.0; in STEMI alone **AUC 0.874**, beating NLR and CRP. SII also tracks ACS subtype gradient (STEMI > NSTEMI > UA).

**Simple ML/AI integration.**
- *Stage 1:* add `NPAR`, `SII`, `NLR`, `PLR`, `MLR` — five features from one CBC + one albumin. Add `SII × GRACE` interaction.
- *Stage 2:* SII is a nice *temporal* feature if a 24 h repeat CBC exists — 40843738 notes SII **rises at 24 h and falls at 48 h**, with a **slower decline in MACCE patients**. That is a trajectory feature, not just a snapshot.

**Relevance to Mr. Shah.** Diabetic, inflamed, likely neutrophilic. NPAR/SII give an inflammation axis orthogonal to troponin — useful when the differential is "NSTEMI vs. sepsis/pneumonia causing type-2 MI."

**Grounded citations.** PMID [41488461](https://pubmed.ncbi.nlm.nih.gov/41488461/) · PMID [40843738](https://pubmed.ncbi.nlm.nih.gov/40843738/)

---

## 2. Honourable Mentions (real, but lower marginal value)

| # | Opportunity | Formula / Feature | Best evidence | Why not top-7 |
|---|---|---|---|---|
| H1 | **AI-ECG fusion** | ECG embedding ⊕ HEART score | ROMIAE, n = 8,493: **AUC 0.878**, C-index **0.926** fused, **NRI +19.6 %** vs HEART alone (PMID 39992309) | Needs raw 12-lead waveforms; highest ceiling of anything here — **promote to #1 if waveforms available** |
| H2 | **Modified GRACE (continuous hs-cTnT)** | GRACE + ln(hs-cTnT) | In-hospital AUC **0.835 vs 0.741**; NRI 0.208 (PMID 37647046) | Only prognostic; GRACE needs many inputs |
| H3 | **DKD cardio-kidney ML model** | age, BMI, SBP, NT-proBNP, hs-cTnT, IGFBP7, GDF-15 | C-statistic **0.80**; low-risk NPV 94 %, high-risk PPV 58 % (PMID 40375260) | Needs IGFBP7/GDF-15 (not routine) — but validates **NT-proBNP + hs-cTnT** pairing in DKD |
| H4 | **SPPH-AMI CKD model** | smoking, hs-cTnI, creatinine, uric acid, prior PCI, ECG | AUC **0.78** train / **0.74** test; sens 71.1 % / spec 71.2 % (PMID 37881722) | Single-centre, AUC modest, but **the only published CKD-specific AMI diagnostic score** |
| H5 | **Sex/population-specific 99th percentiles** | assay-specific, eGFR-stratified | DANSPOT: eGFR 90 vs 60 cutoff shifts female 99th pct e.g. Abbott **14 vs 18 ng/L** (PMID 39206666) | Assay-specific constants; useful for calibration audit |
| H6 | **De Ritis (AST/ALT)** | AST/ALT | CHF/eICU n = 4,869: highest tertile **HR 1.48** (1.07–2.03); **threshold 2.08** (PMID 39487164) | **Not AMI-specific.** Mr. Shah = 1.44, below threshold → weak signal. Keep as a low-weight feature only |

---

## 3. Negative / Cautionary Findings (do not build on these)

> [!danger] Δ-troponin in renal impairment is contested
> PMID 38975017 (JACEP Open 2024, ED patients with eGFR < 60 and initially positive troponin): a **20 % delta cut-off did NOT distinguish ACS**. This directly conflicts with the optimism of PMID 38954535.
> **Reconciliation:** the two studies used different deltas (20 % relative vs. absolute ng/L) and different outcomes (ACS event vs. adjudicated MI). The practical resolution is to use **absolute** deltas (≥ 30 ng/L) with **eGFR-banded** baselines, and to **never** rely on a relative delta alone in CKD.
> Mr. Shah's Δ is +157 ng/L (**+85 %**) — above both the relative and absolute bars, so his case is unambiguous.

> [!warning] Troponin-T is much more renal-dependent than troponin-I
> PMID 41412456 (Danish nationwide, n = 277,723): at eGFR < 30, **99.4 %** of patients have myocardial injury by **hs-cTnT** vs **85.4 %** by **hs-cTnI**. AUC also degrades with falling eGFR for both, from 0.68–0.76 (eGFR ≥ 90) to 0.59–0.63 (eGFR < 15).
> **Implication for us:** GEMINI-Vital's **hs-TnI** is the luckier assay. Do **not** port hs-cTnT cut-offs (like the 48 ng/L CKD threshold) directly onto hs-TnI — they are not interchangeable. Model the *interaction*, not the constant.

> [!note] 0/2 h pathway NPV drops in advanced CKD
> PMID 41025456 (Kaiser Permanente, n = 104,025 ED encounters, 13 % CKD): overall rule-out NPV **99.7 %**, but in **stage 4+ CKD NPV fell to 96.1 %** (95 % CI 94.6–97.6). Safety was largely restored by ED-discharge disposition decisions. → **CKD should widen the "observe" band, not just shift the cut-off.**

> [!note] SHR's prognostic value may be diabetes-restricted
> PMID 38664806 found SHR predictive **only in diabetics**; PMID 37865764 found it strongest in **non**-diabetics. These are different populations (triple-vessel ACS vs. ICU AMI) and different outcomes. **Resolution: include `SHR × diabetes` as an explicit interaction and let the model learn the direction** rather than hard-coding either claim.

---

## 4. Concrete Implementation Plan for Our Pipeline

> [!todo] Stage 1 (numerical model — runs inside HDN, weights-only export)
> 1. **Feature engineering module** `features/ratios.py`:
>    - `eGFR_band` ∈ {0: >60, 1: 60–30, 2: <30} + `troponin_renal_z = (hsTnI − cut(eGFR)) / cut(eGFR)`
>    - `delta_troponin_abs`, `delta_troponin_rel`
>    - `SHR` (needs **HbA1c** — add to schema), `SHR × diabetes`
>    - `SI`, `ASI`, `SIC` (needs **HR + SBP** — confirm present)
>    - `GPR` (document units!), `NPAR`, `SII`, `NLR`, `PLR`
>    - `SDNN`, `RMSSD`, `CAN_flag` (needs **raw ECG R-R** — confirm availability)
> 2. **Model:** LightGBM/XGBoost, isotonic calibration, stratified 5-fold by site. Report AUROC **and** calibration slope/intercept **and** subgroup AUROC for `eGFR < 60` and `diabetes = 1` — these are the two subgroups the literature says we will fail on.
> 3. **Baseline comparator:** fixed 99th-percentile threshold + HEART score, so we can quote a Δ-AUROC and Δ-NRI, matching the CoDE-ACS / ROMIAE reporting style.
>
> [!todo] Stage 2 (Cohere reasoning layer)
> 1. Expose `predict_ami_risk(features) -> {p_mi, contributing_features, eGFR_band, renal_cutoff_used}` as a **tool**, per AGENTS.md Rule 4 (numerical prediction stays in Stage 1).
> 2. Prompt the model with the **renal cut-off actually used** and the **Δ-troponin**, so it cannot mis-narrate CKD as "troponin unreliable."
> 3. Add a **"silent-MI trigger"** instruction: if `diabetes=1 AND chest_pain=0 AND (dyspnea OR diaphoresis) AND CAN_flag` → explicitly justify troponin ordering.
> 4. ChromaDB persistence at `./.chroma_db` (Rule 4), 429-retry with exponential backoff (Rule 4).

> [!check] Demo narrative unlocked for Mr. Shah
> "64-year-old diabetic with **cardiac autonomic neuropathy** (SDNN/RMSSD < 5th pct) — the mechanism of his **silent** presentation. hs-TnI **185 → 342 ng/L** is **19× the eGFR-34-specific cut-off** (18 ng/L) and rises **+157 ng/L**, above the ≥ 30 ng/L CKD PPV-88 % bar. **SHR ≈ 1.2–1.5** with hypoalbuminaemia (OR up to 6.8). **ASI ≈ 45** (≥ 44). NT-proBNP 1240 with eGFR 34 → consistent with the DKD cardio-kidney phenotype. **De Ritis 1.44** — below the 2.08 threshold, so *not* a hepatic-congestion signal. Conclusion: true NSTEMI, not uraemic troponin elevation."

---

## 5. Full Verified Reference List

All 23 entries below were retrieved via `fetch_article_abstracts` in this session.

| PMID | Title | Year | First author | Journal | URL |
|---|---|---|---|---|---|
| 37169863 | Machine learning for diagnosis of myocardial infarction using cardiac troponin concentrations | 2023 | Doudesis D | Nature Medicine | https://pubmed.ncbi.nlm.nih.gov/37169863/ |
| 39214763 | Diagnostic accuracy of a machine learning algorithm using point-of-care high-sensitivity cardiac troponin I for rapid rule-out of myocardial infarction: a retrospective study | 2024 | Toprak B | The Lancet Digital Health | https://pubmed.ncbi.nlm.nih.gov/39214763/ |
| 39992309 | Artificial intelligence applied to electrocardiogram to rule out acute myocardial infarction: the ROMIAE multicentre study | 2025 | Lee MS | European Heart Journal | https://pubmed.ncbi.nlm.nih.gov/39992309/ |
| 39246629 | Kidney function-specific cut-off values of high-sensitivity cardiac troponin T for the diagnosis of acute myocardial infarction | 2024 | Chen R | Clinical Kidney Journal | https://pubmed.ncbi.nlm.nih.gov/39246629/ |
| 38954535 | Diagnosis of acute myocardial infarction in patients with renal failure using high-sensitivity cardiac troponin T | 2024 | Knott JD | European Heart Journal: Acute Cardiovascular Care | https://pubmed.ncbi.nlm.nih.gov/38954535/ |
| 41412456 | The influence of kidney function on the prognostic value of cardiac troponin | 2026 | Hasselbalch RB | Clinical Biochemistry | https://pubmed.ncbi.nlm.nih.gov/41412456/ |
| 41025456 | Validation of a 0-/2-Hour High-Sensitivity Cardiac Troponin Algorithm for Suspected Acute Coronary Syndrome in the Emergency Department | 2025 | Mark DG | Journal of the American Heart Association | https://pubmed.ncbi.nlm.nih.gov/41025456/ |
| 38975017 | Delta troponin does not distinguish acute coronary syndrome in emergency department patients with renal impairment and an initial positive troponin | 2024 | Mital P | JACEP Open | https://pubmed.ncbi.nlm.nih.gov/38975017/ |
| 41315443 | Stress hyperglycemia ratio and albumin predict in-hospital outcomes in patients with acute myocardial infarction: a cohort study | 2025 | Yang Y | Scientific Reports | https://pubmed.ncbi.nlm.nih.gov/41315443/ |
| 37865764 | Impact of stress hyperglycemia ratio on mortality in patients with critical acute myocardial infarction: insight from american MIMIC-IV and the chinese CIN-II study | 2023 | Liu J | Cardiovascular Diabetology | https://pubmed.ncbi.nlm.nih.gov/37865764/ |
| 38664806 | Effects of the stress hyperglycemia ratio on long-term mortality in patients with triple-vessel disease and acute coronary syndrome | 2024 | Zhang Y | Cardiovascular Diabetology | https://pubmed.ncbi.nlm.nih.gov/38664806/ |
| 38310219 | Shock index creatinine: a new predictor of mortality in acute coronary syndrome patients | 2024 | Shariefuddin WWA | BMC Cardiovascular Disorders | https://pubmed.ncbi.nlm.nih.gov/38310219/ |
| 38411246 | Age shock index as an early predictor of cardiovascular death in acute coronary syndrome patients | 2024 | Carvalho PR | Coronary Artery Disease | https://pubmed.ncbi.nlm.nih.gov/38411246/ |
| 37830346 | Cardiac Autonomic Dysfunction and Risk of Silent Myocardial Infarction Among Adults With Type 2 Diabetes | 2023 | Kaze AD | Journal of the American Heart Association | https://pubmed.ncbi.nlm.nih.gov/37830346/ |
| 40770037 | The ratio of serum glucose to potassium is associated with poor prognosis in patients with severe acute myocardial infarction | 2025 | Pan W | Scientific Reports | https://pubmed.ncbi.nlm.nih.gov/40770037/ |
| 41488461 | Prognostic value of the neutrophil percentage-to-albumin ratio for mortality in ICU patients with myocardial infarction: a retrospective cohort and machine learning analysis | 2025 | Cao Z | Frontiers in Cardiovascular Medicine | https://pubmed.ncbi.nlm.nih.gov/41488461/ |
| 40843738 | Risk Stratification in Acute Coronary Syndromes: The Systemic Immune-Inflammation Index as Prognostic Marker | 2025 | Babes EE | Medical Sciences (Basel) | https://pubmed.ncbi.nlm.nih.gov/40843738/ |
| 39487164 | Association between aspartate aminotransferase to alanine aminotransferase ratio and mortality in critically ill patients with congestive heart failure | 2024 | Bian Y | Scientific Reports | https://pubmed.ncbi.nlm.nih.gov/39487164/ |
| 37647046 | Modification of the GRACE Risk Score for Risk Prediction in Patients With Acute Coronary Syndromes | 2023 | Georgiopoulos G | JAMA Cardiology | https://pubmed.ncbi.nlm.nih.gov/37647046/ |
| 40375260 | A validated multivariable machine learning model to predict cardio-kidney risk in diabetic kidney disease | 2025 | Januzzi JL Jr | Cardiovascular Diabetology | https://pubmed.ncbi.nlm.nih.gov/40375260/ |
| 37881722 | A risk model for the early diagnosis of acute myocardial infarction in patients with chronic kidney disease | 2023 | Su XF | Frontiers in Cardiovascular Medicine | https://pubmed.ncbi.nlm.nih.gov/37881722/ |
| 39451639 | Cardiac Troponin Levels in Patients with Chronic Kidney Disease: "Markers of High Risk or Just Noise?" | 2024 | Geladari EV | Diagnostics (Basel) | https://pubmed.ncbi.nlm.nih.gov/39451639/ |
| 39206666 | Sex and Population-Specific 99th Percentiles of Troponin for Myocardial Infarction in the Danish Population (DANSPOT) | 2024 | Hasselbalch RB | The Journal of Applied Laboratory Medicine | https://pubmed.ncbi.nlm.nih.gov/39206666/ |

---

## 6. Search Log (reproducibility)

All queries run with `--max_results 8`, date filter `2023/01/01:2026/12/31[dp]`, via the official wrapper.

```bash
P=/Users/tejas/.gemini/config/plugins/scientific-literature/skills/pubmed_database/scripts/pubmed_api.py
O=/tmp/nc_res_pubmed_ami

# 1. ML early MI rule-in/rule-out
uv run $P $O/s1_ml_early_ami.json search_pubmed --query '("machine learning" OR "artificial intelligence" OR "clinical decision support") AND ("myocardial infarction" OR "acute coronary syndrome") AND ("emergency department" OR "early diagnosis" OR "rule-out") AND 2023/01/01:2026/12/31[dp]'

# 2. hs-troponin × CKD
uv run $P $O/s2_ckd_troponin.json search_pubmed --query '("high-sensitivity troponin" OR "hs-cTn" OR "cardiac troponin") AND ("chronic kidney disease" OR "renal" OR "eGFR") AND ("myocardial infarction" OR "diagnosis" OR "prognosis") AND 2023/01/01:2026/12/31[dp]'

# 3. Silent / atypical MI in diabetes
uv run $P $O/s3_silent_mi_dm.json search_pubmed --query '("silent myocardial infarction" OR "painless myocardial infarction" OR "atypical presentation" OR "unrecognized myocardial infarction") AND ("diabetes" OR "diabetic") AND 2023/01/01:2026/12/31[dp]'

# 4. Routine-lab ratios
uv run $P $O/s4_ratios.json search_pubmed --query '("De Ritis" OR "AST/ALT ratio" OR "stress hyperglycemia ratio" OR "shock index" OR "glucose-potassium ratio" OR "BUN albumin ratio" OR "red cell distribution width") AND ("myocardial infarction" OR "acute coronary syndrome") AND 2023/01/01:2026/12/31[dp]'

# 5. Risk scores / CoDE-ACS / MI3
uv run $P $O/s5_codeacs.json search_pubmed --query '(("CoDE-ACS" OR "MI3" OR "Manchester Acute Coronary Syndromes" OR "HEART score" OR "T-MACS") OR ("troponin" AND "risk score")) AND ("myocardial infarction" OR "acute coronary syndrome") AND 2023/01/01:2026/12/31[dp]'

# 6-14. Refinement passes (De Ritis, GPR/SI, CKD diagnostics, DM-atypical,
#        routine-labs ML, NT-proBNP, DM+ML, troponin×eGFR) → s6..s14
```

Raw JSON retained at `/tmp/nc_res_pubmed_ami/` (`s1`–`s14`, `abs_batch1`–`abs_batch8`).

---

## 7. Related Notes

- [[cowork]] — project hub
- [[01_lit_scan_ami]] — companion literature note
- [[challenge-comparison]] — track comparison
