---
title: "00 · Executive Playbook — Track Selection & 2-Day Build"
tags:
  - research
  - executive
  - hackathon
  - track1
  - track2
updated: 2026-12-10
status: verified
source: synthesis of dossiers 01–04; all URLs copied verbatim
---

# 00 · Executive Playbook — Right Before Team Formation

> [!abstract] Decision in 30 seconds
> **Pick Track 1 (Diabetes / Mrs. Gupta)** unless a teammate owns cardiology domain depth. Track 1 has four *modifiable* biology axes — glycemia trajectory, renal insulin clearance, nutrition, sick-day medications — that convert directly into interactive Stage 2 UX (Rubric ④) and a real safety story (Rubric ①). Track 2 is the faster baseline, but troponin dominates the signal, so "substantially exceeds benchmark" (Rubric ②) is harder to prove and the demo is more static.
>
> **Architecture is fixed:** calibrated Stage 1 inside HDN → export weights + schema only → Cohere `ClientV2` Stage 2 on synthetic notes only. Zero PHI leaves the enclave.
>
> **Key milestone:** Fri **2026-12-11 08:45** — held-out test labels & evaluation script unlock; generate `encounter_num, predicted_probability` CSV → run eval script → upload PNG before Friday afternoon demos.

**Rubric lens** (1–5 each, /20): ① Clinical Impact · ② Prediction Task (discrimination + calibration, zero leakage) · ③ Use of Cohere (tool use + Embed/Rerank RAG + native citations + structured outputs) · ④ Creativity, Originality & Ambition (non-obvious features + clinical UX).

---

## 🩸 Track 1 — Diabetes / Mrs. Gupta: Top 5 Plays

> [!tip] Why these five
> Each is a *biology mechanism* computable from 0–8 h routine GIM data, backed by 2023–2026 evidence, and convertible into a visible Stage 2 moment. Together they cover the risk arc: relative hypoglycemia → trajectory → clearance → substrate → iatrogenic harm.

### T1-1 · SHR — the relative-hypoglycemia engine
**Biology.** Absolute glucose hides the patient's chronic set-point. Normalising admission glucose to HbA1c-derived average glucose exposes patients *acutely below their own baseline*; SHR has a U/J-shaped harm curve, and the low tail is the under-recognised inpatient risk.
**Formula.** $$\text{eAG}_{\text{mmol/L}} = 1.59 \times \text{HbA1c}(\%) - 2.59, \qquad \text{SHR} = \frac{G_{\text{adm}}}{\text{eAG}}, \qquad \Delta G = G_{\text{adm}} - \text{eAG}$$
**Stage 1.** `eAG`, `SHR`, `glycemic_gap`, `SHR_tertile`, `SHR × diabetes`; spline or 5-bin encoding. Mrs. Gupta: eAG **8.06**, SHR **0.53** — extreme low tail despite a "normal" 4.3 mmol/L.
**Stage 2.** Tool returns `{shr, eag, gap}`; `command-a-plus-05-2026` narrates "4.3 mmol/L is 47% below her own estimated average — relative hypoglycemia, not euglycemia," with a native citation to the Diabetes Canada hypoglycemia node.
**Verified.** [PMID 40128747](https://pubmed.ncbi.nlm.nih.gov/40128747/) · [PMID 40317019](https://pubmed.ncbi.nlm.nih.gov/40317019/) · [PMID 40346649](https://pubmed.ncbi.nlm.nih.gov/40346649/)

### T1-2 · Early glucose dynamics — min, gap, CV, slope, autocorrelation
**Biology.** The patient's own first-8 h trajectory is the strongest cheap predictor: the lowest preceding glucose dominates insulin-dose features (AUC 0.81), while CV > 31% or a max−min gap > 10 mmol/L on days 0–2 independently predicts later hypoglycemia. A 2026 13-cohort study found three interpretable features — mean, SD, **autocorrelation** — still match CGM foundation models.
**Formula.** $$G_{\min}^{0\text{–}8},\quad \Delta G^{0\text{–}8}=G_{\max}-G_{\min},\quad CV_G=\frac{\sigma_G}{\mu_G},\quad \text{slope}=\frac{G_8-G_0}{8},\quad \rho_1=\frac{\sum_{t=1}^{n-1}(G_t-\bar G)(G_{t+1}-\bar G)}{\sum_{t=1}^{n}(G_t-\bar G)^2}$$
**Stage 1.** `gluc_min_8h`, `gluc_gap_8h` (+ flag >10), `gluc_cv_8h` (+ flag >0.31), `gluc_slope_8h`, `gluc_acf1`, `hypo_borderline = 1[gluc_min < 5.0]`.
**Stage 2.** The agent plots the 0–8 h sparkline, says "CV 34% and falling slope — trajectory unstable," and requests a repeat POCT glucose through the active-ordering tool.
**Verified.** [PMID 36047538](https://pubmed.ncbi.nlm.nih.gov/36047538/) · [PMID 41382148](https://pubmed.ncbi.nlm.nih.gov/41382148/) · [medRxiv 26369190](https://www.medrxiv.org/content/10.64898/2026.11.28.26369190)

### T1-3 · Renal insulin clearance — dose per unit eGFR
**Biology.** The kidney clears insulin; in AKI-on-CKD the same basal dose produces deeper, longer hypoglycemia. Renal function is a core titration determinant, and BUN, potassium, renal dysfunction and albumin are repeatedly LASSO-selected. KDIGO 2024 formalises eGFR-based dosing and sick-day holds.
**Formula.** $$L_{\text{renal}}=\frac{\sum_{0}^{8\text{h}} U_{\text{insulin}}\,[\text{U}]}{\text{eGFR}\,[\text{mL/min/1.73m}^2]},\qquad R_{\text{glargine}}=\mathbb{1}[\text{glargine}]\cdot\mathbb{1}[\text{eGFR}<30]$$
**Stage 1.** `egfr_band` (<15 / 15–29 / 30–44 / 45–59 / ≥60), `insulin_renal_load`, `aki_flag`, `BUN`, `K+`, `bun_creatinine_ratio`, `glargine_low_gfr`.
**Stage 2.** The narrative names the mechanism — "eGFR 19 with 16 U glargine = reduced clearance; basal dose should fall 20–50% with q6h POCT" — and the counterfactual slider shows risk dropping as the dose drops.
**Verified.** [PMID 42036155](https://pubmed.ncbi.nlm.nih.gov/42036155/) · [PMID 41275263](https://pubmed.ncbi.nlm.nih.gov/41275263/) · [PMID 40197825](https://pubmed.ncbi.nlm.nih.gov/40197825/)

### T1-4 · Nutrition × insulin — the "insulin without food" interaction
**Biology.** Poor intake removes the substrate basal insulin is meant to cover. Albumin, nutritional risk, fasting duration, insulin use, diabetes history and sex were the LASSO-selected predictors in a 2026 multicentre model (AUC 0.851); lower mean glucose independently tracks hypoglycemia in enteral-nutrition cohorts.
**Formula.** $$I_{\text{fast}}=\mathbb{1}[\text{poor intake}]\cdot\sum_{0}^{8\text{h}}U_{\text{insulin}},\qquad A_{\text{low}}=\mathbb{1}[\text{albumin}<35\ \text{g/L}]$$
**Stage 1.** `albumin`, `hypoalbuminemia`, `poor_intake_flag`, `fasting_hours`, `intake_x_insulin`, `nrs2002_proxy`.
**Stage 2.** The agent extracts "poor PO intake × 3 days" from the note, multiplies it by active insulin, and recommends "reduce basal or add dextrose coverage; dietitian review" — with the guideline citation.
**Verified.** [PMID 42548525](https://pubmed.ncbi.nlm.nih.gov/42548525/) · [PMID 41275263](https://pubmed.ncbi.nlm.nih.gov/41275263/) · [PMID 38827166](https://pubmed.ncbi.nlm.nih.gov/38827166/)

### T1-5 · Sick-day medication guardrail — SGLT2i, metformin, anion gap
**Biology.** In-hospital diabetes safety is as much about *what to stop* as what to predict. SGLT2i should be withheld during acute illness (carbohydrate shortage → euglycemic DKA), metformin is contraindicated at eGFR < 30, and euDKA needs fixed insulin + titrated dextrose because glucose-triggered protocols fail.
**Formula.** $$\text{SGLT2i}_{\text{sick}}=\mathbb{1}[\text{SGLT2i}]\cdot\mathbb{1}[\text{poor intake}\lor\text{AKI}\lor\text{infection}]$$
$$\text{AG}=[\text{Na}^+]-[\text{Cl}^-]-[\text{HCO}_3^-],\qquad \text{euDKA}=\mathbb{1}[\text{SGLT2i}]\cdot\mathbb{1}[G<14]\cdot\mathbb{1}[AG>12],\qquad \text{Met}_{\text{contra}}=\mathbb{1}[\text{metformin}]\cdot\mathbb{1}[\text{eGFR}<30]$$
**Stage 1.** Binary rule features + `anion_gap`; a deterministic guardrail can veto a "low risk" score and force a safety alert.
**Stage 2.** The agent emits a medication-reconciliation card — "HOLD empagliflozin (sick day), HOLD metformin (eGFR 19), check ketones/AG" — each line linked to a guideline citation, plus a patient-facing translation.
**Verified.** [PMID 39781571](https://pubmed.ncbi.nlm.nih.gov/39781571/) · [PMID 40900206](https://pubmed.ncbi.nlm.nih.gov/40900206/) · [PMID 40197825](https://pubmed.ncbi.nlm.nih.gov/40197825/) · [PMID 38834489](https://pubmed.ncbi.nlm.nih.gov/38834489/)

> [!quote] Track 1 headline for judges
> "We predict the *relative* hypoglycemia that a normal glucose misses, then show the exact medication to hold."

---

## 🫀 Track 2 — Heart Attack / Mr. Shah: Top 5 Plays

> [!tip] Why these five
> Each exploits a place where the standard pathway is *structurally* blind: CKD troponin thresholds, fixed 99th percentiles, chronic glycemia confounding, compensated shock, and diabetic autonomic neuropathy. All are computable from GEMINI-Vital's first-6 h data.

### T2-1 · eGFR-banded troponin — kill the single renal threshold
**Biology.** Troponin rises with falling GFR for non-ischaemic reasons; without AMI, ~50% of patients with eGFR < 60 have hs-cTnT above the guideline cut-off. Three kidney-function bands restore specificity without losing sensitivity. In CKD, an absolute 2 h Δ > 30 ng/L gives PPV 88%, while a baseline ≥ 52 ng/L alone gives only 36%.
**Formula.** $$\tau_{\text{hs-cTnT}}(\text{eGFR})=\begin{cases}14\ \text{ng/L} & \text{eGFR}>60\\18\ \text{ng/L} & 30\le\text{eGFR}\le60\\48\ \text{ng/L} & \text{eGFR}<30\end{cases},\qquad \text{TnZ}=\frac{\text{hsTnI}-\tau(\text{eGFR})}{\tau(\text{eGFR})}$$
**Stage 1.** `eGFR_band`, `log_hsTnI`, `delta_troponin_abs`, `delta_troponin_rel`, `eGFR_band × log_hsTnI`, band-specific z-score. **Do not port the constants:** these are hs-cTnT cut-offs and GEMINI-Vital uses hs-TnI; use the band *structure* and derive hs-TnI z-scores from your own cohort.
**Stage 2.** The tool returns `renal_cutoff_used`; the agent says "342 ng/L at eGFR 34 is 19× the renal cut-off and rose +157 ng/L — true AMI, not uraemic elevation," pre-empting the classic CKD under-call.
**Verified.** [PMID 39246629](https://pubmed.ncbi.nlm.nih.gov/39246629/) · [PMID 38954535](https://pubmed.ncbi.nlm.nih.gov/38954535/) · [PMID 41412456](https://pubmed.ncbi.nlm.nih.gov/41412456/) · [PMID 38975017](https://pubmed.ncbi.nlm.nih.gov/38975017/)

### T2-2 · Personalised troponin probability — CoDE-ACS / ARTEMIS pattern
**Biology.** Troponin concentration is a function of age, sex, comorbidity and time from onset, so a fixed 99th-percentile threshold is systematically wrong at both tails. A covariate-aware model reclassifies far more patients into low- and high-probability bands at the same NPV/PPV.
**Formula.** $$p_{\text{AMI}}=f_{\text{ML}}\big(\ln\text{hsTnI},\ \Delta\text{hsTnI},\ \text{age},\ \text{sex},\ \text{eGFR}_{\text{band}},\ \mathbb{1}[\text{DM}],\ t_{\text{onset}}\big)$$
**Stage 1.** LightGBM/XGBoost on those 8–10 features; isotonic calibration; report AUROC, calibration slope, and subgroup AUROC for eGFR < 60 and diabetes = 1. CoDE-ACS reached **AUC 0.953**; ARTEMIS reached **NPV 99.96%**.
**Stage 2.** The agent receives `p_ami` as a structured tool result, then reasons over it — "p = 0.97, no ST elevation; this is NSTEMI, activate ACS pathway" — never recomputing the number itself.
**Verified.** [PMID 37169863](https://pubmed.ncbi.nlm.nih.gov/37169863/) · [PMID 39214763](https://pubmed.ncbi.nlm.nih.gov/39214763/) · [medRxiv 26368299](https://www.medrxiv.org/content/10.64898/2026.12.01.26368299)

### T2-3 · SHR × albumin — the diabetic-stress axis
**Biology.** Admission glucose is confounded by chronic glycemia; SHR isolates the acute catecholamine/cortisol surge of a developing MI, and albumin captures the concurrent acute-phase drop. High SHR + hypoalbuminemia carried an adjusted **OR 6.80** for in-hospital MACE; the SHR–mortality curve is J-shaped and replicated across US and Chinese cohorts.
**Formula.** $$\text{SHR}=\frac{G_{\text{adm}}}{1.59\,\text{HbA1c}(\%)-2.59},\qquad X_{\text{stress}}=\text{SHR}\cdot\mathbb{1}[\text{albumin}<35\ \text{g/L}]$$
**Stage 1.** `SHR`, `SHR × albumin`, `SHR_high`, `SHR × diabetes`. Add HbA1c to the schema — Mr. Shah's 12.4 mmol/L gives SHR ≈ 1.2–1.5 depending on HbA1c, i.e. the ascending limb.
**Stage 2.** The agent narrates the phenotype — "stress-hyperglycemic, hypoalbuminemic, diabetic NSTEMI" — and links it to the CCS risk-stratification node.
**Verified.** [PMID 41315443](https://pubmed.ncbi.nlm.nih.gov/41315443/) · [PMID 37865764](https://pubmed.ncbi.nlm.nih.gov/37865764/) · [PMID 38664806](https://pubmed.ncbi.nlm.nih.gov/38664806/)

### T2-4 · Shock-index family — free haemodynamic reserve
**Biology.** Shock Index detects compensated shock before hypotension; multiplying by age or creatinine encodes the two strongest effect-modifiers — vascular/chronotropic ageing and renal perfusion reserve. Both are free from vitals + one routine lab.
**Formula.** $$SI=\frac{HR}{SBP},\qquad ASI=SI\times\text{age},\qquad SIC=SI\times Cr\,[\text{mg/dL}]$$
**Stage 1.** `SI`, `ASI`, `SIC` as three monotone, SHAP-friendly features. Thresholds: ASI ≥ 44 → in-hospital death HR 3.09 (AUC 0.80 vs SI 0.72); SIC ≥ 25 → mortality OR 2.655 (AUC 0.789). Mr. Shah: ASI ≈ 45 even at HR 95/SBP 135 — flags him while SIC stays low.
**Stage 2.** The agent quotes the number against the threshold ("ASI 45 ≥ 44 — 3.1× mortality hazard") and folds it into the triage narrative; do **not** present it as a GRACE replacement.
**Verified.** [PMID 38310219](https://pubmed.ncbi.nlm.nih.gov/38310219/) · [PMID 38411246](https://pubmed.ncbi.nlm.nih.gov/38411246/) · [medRxiv 26369345](https://www.medrxiv.org/content/10.64898/2026.11.30.26369345)

### T2-5 · CAN / HRV — the mechanism of the silent MI
**Biology.** Diabetic cardiac autonomic neuropathy blunts the afferent anginal signal, producing silent MI. CAN is measurable from the same 10-second ECG: both SDNN and RMSSD below the 5th percentile carried **HR 1.91** for incident silent MI in ACCORD (n = 4,842).
**Formula.** $$SDNN=\sqrt{\frac{1}{N-1}\sum_{i=1}^{N}(RR_i-\overline{RR})^2},\qquad RMSSD=\sqrt{\frac{1}{N-1}\sum_{i=1}^{N-1}(RR_{i+1}-RR_i)^2},\qquad CAN=\mathbb{1}[SDNN<p_5]\cdot\mathbb{1}[RMSSD<p_5]$$
**Stage 1.** `SDNN`, `RMSSD`, `pNN50`, `LF/HF`, `CAN_flag` from raw R-R intervals; retain raw ECG R-R in the schema. Use `CAN_flag` as a pre-test probability shift.
**Stage 2.** The killer line: "diabetic + CAN + dyspnea + diaphoresis + no chest pain ⇒ order troponin now." The agent turns the mechanism into an action, not just a risk number.
**Verified.** [PMID 37830346](https://pubmed.ncbi.nlm.nih.gov/37830346/) · [PMID 39992309](https://pubmed.ncbi.nlm.nih.gov/39992309/) · [medRxiv 26368299](https://www.medrxiv.org/content/10.64898/2026.12.01.26368299)

**Bench (only if the core ships):** all are one-line pandas features with 2023–2026 support.

| Feature | Formula | Signal | Verified |
|---|---|---|---|
| GPR | $\text{GPR}=G\,[\text{mg/dL}]/K^+\,[\text{mEq/L}]$ | top quartile → 1-yr mortality HR 1.70 | [PMID 40770037](https://pubmed.ncbi.nlm.nih.gov/40770037/) |
| NPAR | $\text{NPAR}=\text{neutrophil}\%/\text{albumin}\,[\text{g/dL}]$ | top tertile → 30-day mortality HR 2.03; ML AUC 0.81 | [PMID 41488461](https://pubmed.ncbi.nlm.nih.gov/41488461/) |
| SII | $\text{SII}=P\times N/L$ | MACCE AUC 0.762; STEMI 0.874 | [PMID 40843738](https://pubmed.ncbi.nlm.nih.gov/40843738/) |
| SAPA | $z$-mean of SBP, LDL/HDL, TG, HbA1c, BMI, CRP | shared adverse axis; 7-yr stroke 2.56% vs 9.35% | [medRxiv 26366994](https://www.medrxiv.org/content/10.64898/2026.11.20.26366994) |
| De Ritis | $\text{AST}/\text{ALT}$ | HR 1.48 top tertile, threshold 2.08; **not AMI-specific** | [PMID 39487164](https://pubmed.ncbi.nlm.nih.gov/39487164/) |

---

## ⚙️ Universal AI Upgrades — Map to Rubric ①–④

> [!tip] Build order
> U2 (1 h) → U1 (2 h) → U5-MUG (0.5 h) → U3 (2 h) → U4 (2.5 h) → U5-graph (stretch). Each is independently demoable; none blocks the CSV submission.

### U1 · Conformal prediction + abstention
**What.** Split-conformal interval around the calibrated probability; abstain when the interval spans the decision threshold.
**Formula.** $$\hat q=\text{Quantile}\Big(\{|p_i-y_i|\}_{i=1}^{n},\ \frac{\lceil(n+1)(1-\alpha)\rceil}{n}\Big),\qquad C(x)=[\max(0,\hat p-\hat q),\ \min(1,\hat p+\hat q)],\qquad \text{abstain if }\hat p-\hat q<\tau<\hat p+\hat q$$
**Rubric.** ② primary (guaranteed coverage, not just AUROC) · ③ secondary (the agent turns abstention into "too uncertain — recheck in 2 h") · ① safety.
**Verified.** [arXiv 2605.20468v3](https://arxiv.org/abs/2605.20468v3) · [arXiv 2611.23344v1](https://arxiv.org/abs/2611.23344v1)

### U2 · TabPFN v2 ensemble
**What.** Add a zero-training tabular foundation model beside LR + XGBoost; rank-average or 50/50 blend, then recalibrate.
**Formula.** $$\hat p_{\text{ens}}=\tfrac{1}{2}\hat p_{\text{XGB}}^{\text{iso}}+\tfrac{1}{2}\hat p_{\text{TabPFN}}$$
**Rubric.** ② primary (cheapest AUROC/Brier lift on small clinical data) · ④ secondary (2026-current stack judges won't expect).
**Verified.** [arXiv 2612.13471v2](https://arxiv.org/abs/2612.13471v2) · [arXiv 2612.08752v1](https://arxiv.org/abs/2612.08752v1) · [medRxiv 26368797](https://www.medrxiv.org/content/10.64898/2026.11.23.26368797)

### U3 · Active lab ordering
**What.** When a decision-changing lab is missing, the Cohere agent picks the single highest-value next observation and calls `order_lab` / `ask_patient`; re-score and repeat (max 3).
**Formula.** $$a^\star=\arg\max_{a\in\mathcal{A}_{\text{missing}}}\mathbb{E}_{y_a}\big[H(\hat p)-H(\hat p\mid x_a=y_a)\big]$$
**Rubric.** ③ primary (tool-use loop is literally "useful agentic processes") · ④ secondary (visible interval tightening) · ② input quality.
**Verified.** [arXiv 2606.18933v2](https://arxiv.org/abs/2606.18933v2) · [arXiv 2509.22121v1](https://arxiv.org/abs/2509.22121v1) · [arXiv 2510.03844v1](https://arxiv.org/abs/2510.03844v1)

### U4 · Counterfactual recourse
**What.** Search only the modifiable features for the minimal change that crosses below threshold, subject to a safety constraint.
**Formula.** $$x^\star=\arg\min_{x'\in\mathcal{A}(x)}c(x,x')\quad\text{s.t.}\quad f(x')<\tau,\ \ g_{\text{safe}}(x')>4.0\ \text{mmol/L}$$
**Rubric.** ④ primary (the "closest safe version of this patient" demo) · ① actionability · ② depends on calibration · ③ the agent cites the guideline for each step.
**Verified.** [arXiv 2508.17207v1](https://arxiv.org/abs/2508.17207v1) · [arXiv 2605.31272v2](https://arxiv.org/abs/2605.31272v2) · [arXiv 2609.30838v2](https://arxiv.org/abs/2609.30838v2) · [medRxiv 26359073](https://www.medrxiv.org/content/10.64898/2026.07.27.26359073)

### U5 · Guideline RAG + rerank (+ MUG gate)
**What.** `embed-v5.0-pro` → ChromaDB → `rerank-v5.0-pro` top-3; admit a chunk only if it changes the answer (MUG); optional executable guideline graph for zero-hallucination citations.
**Formula.** $$\text{ctx}^\star=\text{Rerank}_{k=3}\big(\text{Embed}(q),\mathcal{D}_{\text{guideline}}\big),\qquad \text{keep only if }\Delta\text{answer}\neq0$$
**Rubric.** ③ primary (every Cohere primitive in one cohesive flow + native citations) · ④ secondary (a deterministic executor cannot hallucinate a guideline step).
**Verified.** [arXiv 2612.14857v1](https://arxiv.org/abs/2612.14857v1) · [arXiv 2612.11687v2](https://arxiv.org/abs/2612.11687v2) · [arXiv 2612.09200v1](https://arxiv.org/abs/2612.09200v1)

| Upgrade | ① Impact | ② Prediction | ③ Cohere | ④ Ambition | Hours |
|---|:---:|:---:|:---:|:---:|---:|
| U2 TabPFN ensemble | ○ | ● | ○ | ● | 1 |
| U1 Conformal + abstain | ● | ● | ● | ○ | 2 |
| U5-MUG gate | ○ | ○ | ● | ○ | 0.5 |
| U3 Active lab ordering | ● | ● | ● | ● | 2 |
| U4 Counterfactual recourse | ● | ● | ● | ● | 2.5 |
| U5-Graph (stretch) | ○ | ○ | ● | ● | 2.5 |

---

## 🗓️ 2-Day Execution Checklist

> [!warning] Friday Timing
> Held-out test labels & evaluation script unlock **Fri 2026-12-11 at 08:45 AM**; all 10 teams demo Friday afternoon. Finish Stage 1 modeling & Stage 2 skeleton on Day 1 so Friday morning is clean scoring, PNG upload, Stage 2 polish, and rehearsal.

### Day 1 — Thu 2026-12-10 · must-ship
- [ ] **09:00 Cohort + label.** Apply the provided filter (≥1 antidiabetic med or E10–E14); label `Y=1` iff any glucose < 4.0 mmol/L in `(8 h, 72 h]`; assert no label leakage into 0–8 h features.
- [ ] **10:00 Leakage firewall.** Whitelist only 0–8 h demographics, baseline labs/vitals, and first-8 h medications; drop discharge/outcome fields; unit-test the window.
- [ ] **11:00 Feature module v1.** 16–18 features: SHR/eAG/gap, glucose min/gap/CV/slope/ACF1, eGFR band, insulin_renal_load, glargine_low_gfr, albumin, poor_intake × insulin, SGLT2i sick-day, metformin_contra, anion_gap.
- [ ] **13:00 Models.** LR (L2) + XGBoost + TabPFN; stratified 5-fold; isotonic calibration; report AUROC, AUPRC, Brier, calibration slope, and subgroup AUROC.
- [ ] **15:00 Conformal wrapper.** 90% interval + abstention rule; persist `qhat`, threshold, and coverage on the calibration fold.
- [ ] **16:00 Export.** `models/stage1_model.json` + `feature_schema.json` + medians/IQR + SHAP top-k. No patient rows.
- [ ] **17:00 Stage 2 skeleton.** `cohere.ClientV2` extraction → Pydantic SI features → Stage 1 tool → ChromaDB RAG → native citations.
- [ ] **20:00 Demo dry run.** Mrs. Gupta end-to-end; time it; fix the one thing that breaks.

### Day 2 — Fri 2026-12-11 · score, submit & polish
- [ ] **08:45 Labels unlock.** Pull held-out test labels & eval script in HDN.
- [ ] **09:00 CSV.** Generate `encounter_num, predicted_probability` for the held-out set; verify row count, ID match, range [0,1], no NaN.
- [ ] **09:30 Eval & Upload.** Run the provided script; capture `<LastNames>_diabetes.PNG` (or `_mi.PNG`) and upload to the shared Drive folder.
- [ ] **10:00–12:30 Stage 2 Polish.** Wire stretch UX (active lab ordering / counterfactual slider / multilingual patient view) and lock demo state.
- [ ] **Afternoon Rehearse & Demo.** 3-minute story: problem → Stage 1 number + conformal interval → Stage 2 action → grounded Canadian guideline citation.

### Stretch (only after the PNG is uploaded)
- [ ] U3 active lab ordering · U4 counterfactual slider · U5 guideline graph · HEART-EB band swap · `north-small-translate-1.0` patient view · fairness slice · second-look ranking.
- [ ] **Cut line if behind:** drop the graph, keep MUG; drop active ordering, keep recourse; never drop calibration or the CSV.

---

## 📚 Key Verified Citations

> [!success] Provenance
> Every ID and URL below is copied verbatim from [[01_pubmed_diabetes]], [[02_pubmed_ami]], [[03_arxiv_clinical_ai]], or [[04_medrxiv_recent]]. No new or guessed identifiers.

| # | Track | Source | ID | One-line finding | URL |
|---|---|---|---|---|---|
| 1 | T1 | PubMed | 36047538 | Lowest preceding glucose dominates; LR ≈ XGBoost | https://pubmed.ncbi.nlm.nih.gov/36047538/ |
| 2 | T1 | PubMed | 41382148 | CV > 31%, gap > 10 mmol/L predict later hypoglycemia | https://pubmed.ncbi.nlm.nih.gov/41382148/ |
| 3 | T1 | PubMed | 40128747 | SHR U/J-shaped across CKM stages | https://pubmed.ncbi.nlm.nih.gov/40128747/ |
| 4 | T1 | PubMed | 40346649 | SHR + glycemic variability + SHAP | https://pubmed.ncbi.nlm.nih.gov/40346649/ |
| 5 | T1 | PubMed | 41275263 | LASSO picks renal dysfunction + albumin; 18.85% prevalence | https://pubmed.ncbi.nlm.nih.gov/41275263/ |
| 6 | T1 | PubMed | 42548525 | Albumin, nutrition, fasting, insulin → AUC 0.851 | https://pubmed.ncbi.nlm.nih.gov/42548525/ |
| 7 | T1 | PubMed | 40197825 | KDIGO 2024: metformin hold at eGFR < 30 | https://pubmed.ncbi.nlm.nih.gov/40197825/ |
| 8 | T1 | PubMed | 39781571 | Withhold SGLT2i before/day of acute illness | https://pubmed.ncbi.nlm.nih.gov/39781571/ |
| 9 | T1 | medRxiv | 26369190 | 3 interpretable CGM features match foundation models | https://www.medrxiv.org/content/10.64898/2026.11.28.26369190 |
| 10 | T2 | PubMed | 39246629 | eGFR-banded hs-cTnT cut-offs: 14/18/48 ng/L | https://pubmed.ncbi.nlm.nih.gov/39246629/ |
| 11 | T2 | PubMed | 38954535 | CKD: 2 h Δ > 30 ng/L → PPV 88% | https://pubmed.ncbi.nlm.nih.gov/38954535/ |
| 12 | T2 | PubMed | 37169863 | CoDE-ACS AUC 0.953 across 7 cohorts | https://pubmed.ncbi.nlm.nih.gov/37169863/ |
| 13 | T2 | PubMed | 39214763 | ARTEMIS point-of-care hs-cTnI NPV 99.96% | https://pubmed.ncbi.nlm.nih.gov/39214763/ |
| 14 | T2 | PubMed | 41315443 | High SHR + hypoalbuminemia → MACE OR 6.80 | https://pubmed.ncbi.nlm.nih.gov/41315443/ |
| 15 | T2 | PubMed | 38310219 | SIC ≥ 25 → mortality OR 2.655; AUC 0.789 | https://pubmed.ncbi.nlm.nih.gov/38310219/ |
| 16 | T2 | PubMed | 38411246 | ASI ≥ 44 → in-hospital death HR 3.09 | https://pubmed.ncbi.nlm.nih.gov/38411246/ |
| 17 | T2 | PubMed | 37830346 | CAN → silent MI HR 1.91 (ACCORD) | https://pubmed.ncbi.nlm.nih.gov/37830346/ |
| 18 | T2 | medRxiv | 26369345 | AI-ECG catches 88.6–90.2% vs 58.0% physician | https://www.medrxiv.org/content/10.64898/2026.11.30.26369345 |
| 19 | T2 | medRxiv | 26368299 | ECG-FM NSTEMI AUROC only 0.670 | https://www.medrxiv.org/content/10.64898/2026.12.01.26368299 |
| 20 | Both | arXiv | 2605.20468v3 | CASCADE conformal two-stage clinical DSS | https://arxiv.org/abs/2605.20468v3 |
| 21 | Both | arXiv | 2611.23344v1 | UQ benchmark: conformal + selective prediction | https://arxiv.org/abs/2611.23344v1 |
| 22 | Both | arXiv | 2612.13471v2 | Lightweight TabPFN family, ONNX-deployable | https://arxiv.org/abs/2612.13471v2 |
| 23 | Both | arXiv | 2606.18933v2 | Zero-shot active feature acquisition via LLM | https://arxiv.org/abs/2606.18933v2 |
| 24 | Both | arXiv | 2508.17207v1 | Counterfactual reasoning for medication selection | https://arxiv.org/abs/2508.17207v1 |
| 25 | Both | arXiv | 2612.14857v1 | IE-RAG for risk-calculator input determination | https://arxiv.org/abs/2612.14857v1 |
| 26 | Both | arXiv | 2612.11687v2 | MedNav executable guideline graphs | https://arxiv.org/abs/2612.11687v2 |
| 27 | Both | medRxiv | 26368797 | TabFM benchmark: calibration + fairness metrics | https://www.medrxiv.org/content/10.64898/2026.11.23.26368797 |

---

## ✅ Confirmation
- Created only `00_executive_opportunities.md`; `cowork.md` and dossiers 01–04 untouched.
- Both tracks have 5 plays with exact LaTeX, Stage 1 features, and Stage 2 Cohere hooks.
- All 27 citation URLs were copied verbatim from 01–04; zero new or guessed IDs.
- Next action: pick the track at team formation, then freeze the Stage 1 schema.
