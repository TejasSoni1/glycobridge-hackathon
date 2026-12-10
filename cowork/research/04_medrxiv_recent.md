---
title: "medRxiv bleeding-edge scan: biomarkers, risk models & clinical AI for Tracks 1–2"
tags:
  - research
  - medrxiv
  - preprints
  - hypoglycemia
  - ami
  - clinical-llm
created: 2026-12-10
related: "[[cowork]]", "[[challenge-comparison]]", "[[02_pubmed_ami]]", "[[03_arxiv_clinical_ai]]"
---

# 04 · medRxiv Recent Scan — Bleeding-Edge Clinical Biomarkers, Risk Models & AI (window 2026-11-19 → 2026-12-10)

> [!info] Method & verification
> Run **2026-12-10** with the official wrapper `search_by_dates.py` (Google scientific-literature plugin, `polite_http` at 1 qps). **One 21-day window** per call (`--start_date 2026-11-19 --end_date 2026-12-10`, `--server medrxiv`), always with `--category` + `--match_logic OR` + `--include_abstracts`, stdout → `/tmp/nc_res_medrxiv/*.json`. Server window verified live: **1,344 medRxiv papers** in range. Category hits: endocrinology **26 → 22** after keyword filter; cardiovascular_medicine **69 → 11**; emergency_medicine **11 → 5**; health_informatics **98 → 76**. **Every DOI/title below is copied verbatim from the JSON output** — nothing fabricated. No zero-result fallback window was needed.

## Where the discoveries slot into our architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1 · HDN (calibrated ML)"]
        F1["Glucose-variability features\n(autocorrelation, CV, hypo-episode counts)"]
        F2["SAPA-style z-composite of routine labs"]
        F3["Subgroup FP/FN fairness slice"]
        F1 --> M["Calibrated Stage 1 model"]
        F2 --> M
        F3 --> M
    end
    M -- "P(hypo < 4.0 mmol/L) / P(AMI ≤ 6h)" --> B2
    subgraph S2["Stage 2 · Cohere ClientV2 agent"]
        B2["HEART-EB / GRACE-EB band-swap\n(into existing ED pathways)"]
        R1["Hypo-guarded recourse slider\n('keeps predicted BG above 4.0')"]
        R2["Review-capacity ranking\n('who gets a second look')"]
        E["embed-v5.0-pro similarity\nvs high-risk note archetypes"]
    end
    G["Guideline ChromaDB\n+ 3 fresh medRxiv evidence chunks"] --> S2
```

---

## 🏆 Top 8 discoveries (ranked by hackathon payoff)

| # | Discovery (one line) | Ref | Feeds |
|---|---|---|---|
| 1 | **CGM foundation models do NOT beat 3 interpretable features** (mean, SD, **autocorrelation**) across 13 cohorts / 5 countries — validated simplicity + one new feature idea | [10.64898/2026.11.28.26369190](https://www.medrxiv.org/content/10.64898/2026.11.28.26369190) | Track 1 Stage 1 |
| 2 | **AI-ECG chest-pain pathway** (occlusion triage + post-troponin discharge + early-invasive in ONE framework), counterfactually evaluated on 10,745 ED patients; AI occlusion screen ~88.6–90.2% STEMI/equivalent catch vs 58.0% physician / 29.1% computerized | [10.64898/2026.11.30.26369345](https://www.medrxiv.org/content/10.64898/2026.11.30.26369345) | Track 2 UX + Stage 2 narrative |
| 3 | **ECG-FM OMI benchmark shows NSTEMI discrimination is the open hole** (ST-MEM AUROC 0.670 in NSTEMI vs 0.920 overall) → troponin+EHR models (our Stage 1) fill exactly this gap | [10.64898/2026.12.01.26368299](https://www.medrxiv.org/content/10.64898/2026.12.01.26368299) | Track 2 pitch |
| 4 | **Continually-pretrained open-weight LLM (VEX-EHR) beats GBT & CEHR-BERT** on 3 EHR prediction tasks (+0.031–0.053 AUROC from continued pretraining; works with 10% of labels) | [10.64898/2026.11.20.26368580](https://www.medrxiv.org/content/10.64898/2026.11.20.26368580) | LLM×EHR-ML pitch |
| 5 | **Tabular-foundation-model healthcare benchmark** scores TFMs vs LR/XGBoost on 20 metrics incl. calibration + fairness — the exact eval matrix we should publish for Stage 1 | [10.64898/2026.11.23.26368797](https://www.medrxiv.org/content/10.64898/2026.11.23.26368797) | Stage 1 eval design |
| 6 | **Deprivation bias + imputation-amplified bias** in a deployed T2D comorbidity AI (worse FP **and** FN in most-deprived; imputation made it worse) | [10.64898/2026.12.04.26369667](https://www.medrxiv.org/content/10.64898/2026.12.04.26369667) | Stage 1 fairness slice |
| 7 | **Insulin-pump calibration + mealtime LP scheduler explicitly constrained to keep predicted BG above a hypoglycemia threshold** (20 T1D patients, MGH/Harvard) | [10.64898/2026.07.27.26359073](https://www.medrxiv.org/content/10.64898/2026.07.27.26359073) | Track 1 recourse phrasing |
| 8 | **Model-validated non-invasive glucose**: mid-infrared optoacoustic sensing (MiROS) MAE **11.9 mg/dL / 10%** vs blood — *beats* concurrent CGM (15.7 mg/dL / 12%) with no 10-min lag | [10.64898/2026.11.24.26368846](https://www.medrxiv.org/content/10.64898/2026.11.24.26368846) | Track 1 outlook |

---

## 🩸 Track 1 — Inpatient diabetes / hypoglycemia

### 1. Interpretable CGM features hold the line against foundation models — and autocorrelation is the sleeper feature
[10.64898/2026.11.28.26369190](https://www.medrxiv.org/content/10.64898/2026.11.28.26369190) (Sugimoto, Univ. Tsukuba; 2026-12-01). Froze representations from **six CGM foundation models** and benchmarked them against a model using just **mean, SD, autocorrelation** for dysglycemia, insulin resistance and insulin secretion across **13 cohorts in 5 countries**. Foundation representations did **not consistently outperform** the 3-feature baseline; adding them gave **no statistically supported gain**. Autocorrelation was the feature FMs decoded *worst* yet the one adding nominal gains in several settings.
**Hackathon takeaway:** keep Stage 1 simple and calibrated, and if per-patient glucose series are available in the first-8h window, engineer **glucose autocorrelation / CV / hypo-episode counts**. This preprint is a ready-made justification quote for Rubric 2 ("sound technical approach").
**Related (same window):** a "law of human glucose homeostasis" inferring regulatory capacity from CGM time series ([10.1101/2025.09.30.25337012](https://www.medrxiv.org/content/10.1101/2025.09.30.25337012)) and the dawn-phenomenon map in >6,000 non-diabetic adults ([10.64898/2026.11.30.26369250](https://www.medrxiv.org/content/10.64898/2026.11.30.26369250)) — both enrich the glucose-dynamics narrative.

### 2. Hypoglycemia-threshold-constrained insulin dosing optimization
[10.64898/2026.07.27.26359073](https://www.medrxiv.org/content/10.64898/2026.07.27.26359073) (Aganj & Fischl, MGH/Harvard; v2, 2026-12-08). Individualized pump calibration from pre/post-carbohydrate BG measures, then **insulin scheduling as a convex linear program** that minimizes postprandial highs **while keeping predicted BG above a hypoglycemia threshold**; tested in 20 T1D patients.
**Hackathon takeaway:** our Stage 2 counterfactual "what-if titration" slider should be *narrated* in exactly this framing — every suggestion automatically checked against "predicted glucose stays >4.0 mmol/L". It converts a UI gimmick into a safety argument.

### 3. Reusing a validated risk model as a phenotyper at the point of diagnosis
[10.64898/2026.11.20.26368556](https://www.medrxiv.org/content/10.64898/2026.11.20.26368556) (Dennis, Exeter; 2026-11-23). Applied **QDiabetes** (routine-feature onset-risk model) at T2D diagnosis in **276,117** CPRD patients; the lowest-risk 11.0% looked phenotypically "atypical" (younger, leaner) with different 10-year complication risks.
**Hackathon takeaway:** Stage 1's probability can double as a **trajectory/subtype stratifier** at admission ("low-baseline-risk but inpatient triggers" vs "high-baseline-risk"), which is a distinctive clinical-UX story for the diabetes track.

### 4. Non-invasive glucose sensing finally beats needle CGM lag
[10.64898/2026.11.24.26368846](https://www.medrxiv.org/content/10.64898/2026.11.24.26368846) (Ntziachristos; 2026-11-25). Mid-infrared optoacoustic (MiROS) pilot in 30 OGTT participants: **MAE 11.9 mg/dL, MAPE 10%**, >99.9% of pairs in Clarke zones A/B — better than concurrent CGM (MAE 15.7 mg/dL / 12%) and with **no 10.5-min interstitial lag**.
**Hackathon takeaway:** cite in the innovation slide as where glucose measurement is heading; motivates why *model-side* glucose dynamics (sleep, meals, autocorrelation) matter more than raw point values.

### 5. LMIC longitudinal diabetes EHR you could actually name-check (India↔Canada relevance)
[10.64898/2026.11.24.26368871](https://www.medrxiv.org/content/10.64898/2026.11.24.26368871) (Álvarez-Aguilar; 2026-11-26). **DiabetIA**: 136,674 IMSS Mexico adults, **3.2M visits** in 414,770 two-year windows (2005–2020), with next-year T2D labels; free download.
**Hackathon takeaway:** evidence for the "Canada–India generalization" angle — models must transfer across health systems; mention as the type of open LMIC EHR resource our Stage 1 schema (SI units, complete-case flags) is designed to port into.

### 6. Deployed T2D AI hides deprivation bias; imputation makes it worse
[10.64898/2026.12.04.26369667](https://www.medrxiv.org/content/10.64898/2026.12.04.26369667) (Ryan, York; 2026-12-07). An apparently well-performing T2D comorbidity tool showed **higher FP and FN rates in the most-deprive IMD group**; the imputation-heavy variant showed **greater bias**.
**Hackathon takeaway:** add a 30-minute **subgroup error audit** to Stage 1 (FP/FN by sex, age band) and have Stage 2 *narrate* imputed fields explicitly — we already surface `imputed_fields`; this preprint is the clinical justification.

---

## 🫀 Track 2 — Early ED heart attack / AMI

### 7. One AI-ECG framework for all three ED chest-pain decisions — evaluated counterfactually
[10.64898/2026.11.30.26369345](https://www.medrxiv.org/content/10.64898/2026.11.30.26369345) (Kwon, Seoul National University Hospital; 2026-12-02). The "Buddy Pathway" supports **triage occlusion screening**, **post-first-troponin discharge**, and **early invasive decisions** with three AI ECG scores, applied counterfactually to **10,745** chest-pain ED visits. The occlusion screen identified ~**88.6–90.2%** of STEMI/STEMI-equivalent cases vs **58.0%** physician and **29.1%** computerized readings; it also produced **HEART-EB** (EKG component swapped for the AI ACS band) and **GRACE-EB** (GRACE ECG term → AI critical band).
**Hackathon takeaway (highest value in this scan):** the **band-swap pattern** — don't replace the clinician's score, *upgrade one component* of a score they already trust (HEART/GRACE), then narrate the delta. That is precisely Stage 2 Cohere's job with Stage 1 probability as the swapped term. Also model the counterfactual "what would have changed" table judges love.

### 8. ECG foundation models are powerful but NSTEMI is their blind spot
[10.64898/2026.12.01.26368299](https://www.medrxiv.org/content/10.64898/2026.12.01.26368299) (Ho, Griffith Univ.; 2026-12-01 → category emergency_medicine). Benchmarked **17 ECG foundation models + 4 task-specific models** on **17,958 angiography-confirmed ECGs / 17,016 patients**. Fine-tuned **ST-MEM** reached mean CV AUROC **0.920** (0.912–0.927); 8 FMs beat the best TSM; but at a 95%-sensitivity threshold → **292 false positives per 1,000 ECGs**; subgroup AUROC only **0.633 (STEMI) / 0.670 (NSTEMI)**; LAD-localization 0.89; worst fairness in **men ≥65**.
**Hackathon takeaway:** this is our Track-2 positioning slide — ECG-only AI over-detects (FP burden) and under-detects NSTEMI; a **troponin-kinetics + EHR-vitals Stage 1** model is exactly the complement. The 2-3 fresh citations fight for "exceeds benchmark" framing in Rubric 2.

### 9. AI-ECG as a longitudinal, treatment-responsive biomarker (SPRINT + ACCORD-BP)
[10.64898/2026.12.05.26369604](https://www.medrxiv.org/content/10.64898/2026.12.05.26369604) (Oikonomou, Yale; 2026-12-08). Secondary analysis of **9,320 (SPRINT) + 4,676 (ACCORD-BP)** participants; an AI ECG structural-heart-disease score derived by **cosine similarity to pretrained ECG embeddings** was prognostic, treatment-responsive, and treatment-predictive under intensive BP control.
**Hackathon takeaway:** the *method* is 3 lines — pretrained embedding + cosine similarity. We can port the trick to Stage 2: **embed-v5.0-pro** embeddings of synthetic admission notes scored against high-risk-control archetypes (e.g., earlier confirmed hypo-trajectory notes), as an extra "narrative similarity" feature the LLM agent surfaces. ~1.5 h, very Cohere-native.

### 10. A single adverse axis across 8 routine labs (SAPA)
[10.64898/2026.11.20.26366994](https://www.medrxiv.org/content/10.64898/2026.11.20.26366994) (Zhou; 2026-11-23). SBP/DBP, LDL/HDL, triglycerides, **HbA1c**, BMI and CRP cluster on one "shared adverse physiological axis"; its genetic direction retains **71.8–91.1%** of the markers' linear genetic information for MI and stroke; a fixed score separated 7-year stroke net probabilities **2.56% vs 9.35%**.
**Hackathon takeaway:** cheap engineered Stage 1 feature — z-score average of those routine markers available at triage (we already standardized to SI units). One line of pandas; cite this preprint for why it's not ad hoc.

### 11. Two troponin-complement biomarker stories
- **cfDNA-CM** [10.64898/2026.10.12.26365358](https://www.medrxiv.org/content/10.64898/2026.10.12.26365358) (Masri, OHSU; 2026-11-26): cardiomyocyte-derived cell-free DNA (methylation deconvolution) measurable in stable HCM (0–6.4% of total cfDNA), validated with **AMI positive controls**, and *uncorrelated* with NT-proBNP/hs-cTnI — i.e., troponin is not the whole injury story.
- **Epigenetic age** [10.64898/2026.12.06.26369796](https://www.medrxiv.org/content/10.64898/2026.12.06.26369796) (Min; 2026-12-08): per 1-SD GrimAge2/PhenoAge/DunedinPoAm acceleration → **+13.9%/+12.0%/+9.5% NT-proBNP** in CV-disease-free adults (NHANES 1954 participants).
**Hackathon takeaway:** use as the "biomarker panel rationale" citation for why Stage 1 shouldn't rely on a single marker — support with our comorbid/renal-stratified hs-troponin features from [[02_pubmed_ami]].

---

## 🤖 Cross-cutting — Clinical LLM × EHR-ML integration

### 12. Continual pretraining of an open-weight LLM beats traditional ML on EHR prediction
[10.64898/2026.11.20.26368580](https://www.medrxiv.org/content/10.64898/2026.11.20.26368580) (You Chen, Vanderbilt; 2026-11-23). **VEX-EHR**: 12B open-weight LLM + 17,601 clinical/audit codes, continued pretraining on 4.7B tokens / 170,483 patients; AUROCs **0.917** (next-24h discharge) / **0.715** (30-day readmission) / **0.847** (ICU AKI) vs GBT **0.868/0.677/0.828** and CEHR-BERT **0.848/0.650/0.791**; continued pretraining added **+0.031–0.053** AUROC on every task; with **10% of labels** it still beat both baselines on 2 of 3 tasks.
**Hackathon takeaway:** cite as the "trajectory of the field" slide (LLMs entering the numeric-prediction layer) while our 2-day build deliberately pairs a *calibrated small model* (Stage 1) with an LLM *narrator/extractor* (Stage 2) — and note the label-efficiency result if judges ask why we don't retrain the LLM.

### 13. A healthcare tabular-FM benchmark that includes calibration + fairness metrics
[10.64898/2026.11.23.26368797](https://www.medrxiv.org/content/10.64898/2026.11.23.26368797) (Hasan, BRAC University; 2026-11-24). TabFM / TabPFN / TabDPT / TabICL vs Logistic Regression / XGBoost across **10 WHO-aligned datasets**, 20 metrics spanning discrimination, sex-based fairness, **probability calibration**, and robustness under feature perturbation.
**Hackathon takeaway:** ours Stage 1 eval matrix is standard practice — mirror it (AUROC+AUPRC, Brier, calibration slope, subgroup FP/FN, noise robustness). Also supports the TabPFN v2 pick from [[03_arxiv_clinical_ai]] with healthcare-specific evidence.

### 14. Five frontier LLMs on ED vignettes — models get the diagnosis, triage quality differs
[10.64898/2026.10.21.26366076](https://www.medrxiv.org/content/10.64898/2026.10.21.26366076) (Johal, UBC/SFU; v2, 2026-11-25). 17 synthetic ED vignettes → 5 consumer LLMs (Claude Fable 5, GPT-5.6 Sol, Grok 4.5, Gemini 3.6 Flash, **Kimi K3**), blinded scoring by two emergency physicians. **Every model named the reference diagnosis 17/17**; CTAS exact agreement 14–15/17; 9/85 responses flagged for potential harm (0 for Kimi K3; 4 for Grok 4.5).
**Hackathon takeaway:** ① diagnosis-naming is *not* differentiating — structured triage numbers and workflow actions are (supports our tool-use architecture over chat-only demos); ② copy the **blinded synthetic-vignette eval protocol** for our Stage 2 consistency tests; ③ fun line for judges: the top-scoring model in this ED benchmark is also our swarm's deep-reasoning worker.

### 15. Deployment-realism pair: EWS trial concerns + feedback loops degrade your model
- [10.64898/2026.11.23.26368768](https://www.medrxiv.org/content/10.64898/2026.11.23.26368768) (Mann, RAND; 2026-11-24): the CONCERN-EWS cluster-randomized **36% mortality reduction (HR 0.64)** may be inflated by ICU-bed spillover, higher-risk exclusions in intervention units, and pre-trial cluster imbalance.
- [10.64898/2026.11.23.26368745](https://www.medrxiv.org/content/10.64898/2026.11.23.26368745) (Pacynko, Manchester; 2026-11-24): simulations (CVD-flavored) show prediction models that **guide treatment** then get **updated on post-intervention data** drift **miscalibrated** — including treatment as a predictor mitigates it.
**Hackathon takeaway:** preempt judges' "will this still work after deployment?" questions: we never claim mortality reduction beyond a counterfactual plausibility check, and for Track 1 we keep *first-8h medication variables* explicit rather than silently absorbing treatment effects into glucose features. Also relevant to the warning in [[02_pubmed_ami]] about BP-treatment feedback.

### 16. Synthetic-data quality control for our zero-PHI testing strategy
[10.64898/2026.08.05.26359803](https://www.medrxiv.org/content/10.64898/2026.08.05.26359803) (Bukhari, St John's; 2026-11-22, **SynTrustBench**): evaluates fidelity/utility/privacy claims about synthetic clinical data with false-positive rates calibrated against a real-vs-real null (95th-percentile thresholds); companion critique of TabGraphSyn evaluation practices in the same window ([10.64898/2025.12.28.25342851](https://www.medrxiv.org/content/10.64898/2025.12.28.25342851), 2026-11-22).
**Hackathon takeaway:** our zero-PHI guardrail (train on real HDN → export weights → test Stage 2 only on Mrs. Gupta/Mr. Shah synthetic notes) now has citable methodological support; a "benchmark-the-benchmark" slide one-liner for Rubric 2/4.

### 17. Quick mentions (same window, one line each)
- **STREAM** — event-stream Transformer, 167,078 surgical episodes, AUROC 0.942 with *more consistent calibration over time* than Time-series-Transformer/GRU-D ([10.64898/2026.11.21.26368665](https://www.medrxiv.org/content/10.64898/2026.11.21.26368665)) — the "update risk as labs arrive" template for both tracks.
- **ITE-Transformer** — longitudinal EHR representations + doubly robust causal ML for individualized treatment effects ([10.64898/2026.11.19.26368479](https://www.medrxiv.org/content/10.64898/2026.11.19.26368479)).
- **Overnight smart-ring PPG** adds incremental value over demographics for cardiometabolic blood markers ([10.64898/2026.12.04.26369673](https://www.medrxiv.org/content/10.64898/2026.12.04.26369673)).
- **"Clinicians vibe-code their own T1D monitoring tools"** — clinician-built AI coding-agent tools for a patient panel ([10.64898/2026.12.06.26369507](https://www.medrxiv.org/content/10.64898/2026.12.06.26369507)) — culturally the closest preprint to our whole demo.
- **OnEdge-Net** — pre-deployment quantization-triage safety audit for low-resource edge pneumonia screening ([10.64898/2026.12.07.26369821](https://www.medrxiv.org/content/10.64898/2026.12.07.26369821), 2026-12-08).
- **"From the computer lab to the clinic"** — lifecycle packaging for AI CDS tools ([10.64898/2026.12.07.26369834](https://www.medrxiv.org/content/10.64898/2026.12.07.26369834)).

---

## 🍒 Low-hanging fruit (concrete next actions)

| Fruiteness | Action | Track | Where it goes | Est. effort | Backing preprint |
|---|---|---|---|---|---|
| 🟢 Easy | Engineer **glucose-variability features** from the first-8h glucose series: autocorrelation, CV, hypo-episode count | 1 | Stage 1 feature schema | ~2 h | [26369190](https://www.medrxiv.org/content/10.64898/2026.11.28.26369190) |
| 🟢 Easy | **SAPA-composite** z-score of routine labs (HbA1c, BMI, SBP, LDL/HDL, TG, CRP present-schema) | 2 (+1) | Stage 1 feature schema | ~1 h | [26366994](https://www.medrxiv.org/content/10.64898/2026.11.20.26366994) |
| 🟢 Easy | **Subgroup FP/FN audit** (sex × age band) added to Stage 1 eval PNG + narrated via `imputed_fields` | 1 | Stage 1 eval + Stage 2 narration | ~1.5 h | [26369667](https://www.medrxiv.org/content/10.64898/2026.12.04.26369667) |
| 🟢 Easy | Narrative-embedding "similarity-to-high-risk-archetype" via `embed-v5.0-pro` cosine trick | 2 | Stage 2 agent tool | ~1.5 h | [26369604](https://www.medrxiv.org/content/10.64898/2026.12.05.26369604) |
| 🟡 Medium | **HEART-EB / GRACE-EB band-swap UX**: show judge-side "score without vs with Stage 1 swap" delta table | 2 | Stage 2 + UI | ~2.5 h | [26369345](https://www.medrxiv.org/content/10.64898/2026.11.30.26369345) |
| 🟡 Medium | Counterfactual "second look" ranking: who returns for review, capacity-aware | 2 | Stage 2 agent plan | ~2 h | [26368460](https://www.medrxiv.org/content/10.64898/2026.11.18.26368460) |
| 🟡 Medium | Recourse slider narrated as hypoglycemia-threshold-constrained ("keeps predicted BG > 4.0 mmol/L") | 1 | Stage 2 + UI | ~2 h | [26359073](https://www.medrxiv.org/content/10.64898/2026.07.27.26359073) |
| 🔴 Stretch | Publish the full healthcare-style eval matrix (discrimination + calibration + fairness + robustness, TabFM-benchmark style) as the demo's reliability page | both | Stage 1 eval page | ~3 h | [26368797](https://www.medrxiv.org/content/10.64898/2026.11.23.26368797) |

**Pitch-line bank (citation-verified):**
- "ECG-only AI catches occlusion but misses NSTEMI (AUROC 0.670) and fires 292 false alarms per 1,000 ECGs — our troponin-kinetics + EHR model is designed to be exactly that complement." → [26368299]
- "Six CGM foundation models still don't beat mean, SD and autocorrelation — so we built the *interpretable* model on purpose." → [26369190]
- "Continually pretrained LLMs now beat GBT on EHR prediction — our architecture already pairs LLM fluency with calibrated rigor, and cites the ceiling." → [26368580]
- "We evaluated deployment honesty the literature now demands: spillover, exclusion and feedback-loop caveats are in our limitations slide." → [26368768, 26368745]


---

## 📚 Full verified reference lists (verbatim from JSON)
### A. Endocrinology — 22/26 keyword hits (Track 1)

| # | Title (verbatim) | Date | DOI / URL |
|---|---|---|---|
| 1 | MAGNITUDE OF METABOLIC SYNDROME AND ITS ASSOCIATED FACTORS AMONG PATIENTS WITH TYPE 2 DIABETES MELLITUS WHO ARE ON FOLLOW-UP AT ASELLA REFERRAL AND TEACHING HOSPITAL DIABETIC CLINIC, ASELLA, OROMIA, ETHIOPIA IN 2022. | 2026-11-20 | [10.64898/2026.11.18.26367698](https://www.medrxiv.org/content/10.64898/2026.11.18.26367698) |
| 2 | A model-based approach to identifying atypical type 2 diabetes: UK population-based study | 2026-11-23 | [10.64898/2026.11.20.26368556](https://www.medrxiv.org/content/10.64898/2026.11.20.26368556) |
| 3 | Initiation of SGLT2 inhibitors among adults with type 2 diabetes and cardiorenal disease in the All of Us Research Program, 2019-2023 | 2026-11-23 | [10.64898/2026.11.19.26368468](https://www.medrxiv.org/content/10.64898/2026.11.19.26368468) |
| 4 | Impaired Skeletal Muscle Glucose Handling in Patients with Advanced Stage Lung Cancer Is Improved by Exercise Training Despite Blunted Molecular Plasticity | 2026-11-23 | [10.64898/2026.11.19.26368511](https://www.medrxiv.org/content/10.64898/2026.11.19.26368511) |
| 5 | Glucocorticoid-Induced Diabetes Mellitus in Tunisia: Incidence and Risk Factors in a Retrospective Cohort Study | 2026-11-23 | [10.64898/2026.11.21.26368219](https://www.medrxiv.org/content/10.64898/2026.11.21.26368219) |
| 6 | Association of Mid-Infrared Optoacoustic Sensing with Glucose Dynamics in Humans | 2026-11-25 | [10.64898/2026.11.24.26368846](https://www.medrxiv.org/content/10.64898/2026.11.24.26368846) |
| 7 | Short-Lived Hyperglycaemia Contributes to Continuous Glucose Monitoring Metrics Used for Therapeutic Decision-Making | 2026-11-26 | [10.64898/2026.10.28.26365991](https://www.medrxiv.org/content/10.64898/2026.10.28.26365991) |
| 8 | A law of human glucose homeostasis for inferring glucose regulatory capacity from glucose time series | 2026-11-27 | [10.1101/2025.09.30.25337012](https://www.medrxiv.org/content/10.1101/2025.09.30.25337012) |
| 9 | Smart ring and continuous glucose monitoring during initiation of GLP-1-based therapy: a prospective clinical pilot and a retrospective matched analysis of 7,545 ring users | 2026-11-30 | [10.64898/2026.11.25.26368941](https://www.medrxiv.org/content/10.64898/2026.11.25.26368941) |
| 10 | Multi-omic signatures of genetic mechanisms inform on type 2 diabetes biology and patient heterogeneity | 2026-12-01 | [10.64898/2026.04.17.26351136](https://www.medrxiv.org/content/10.64898/2026.04.17.26351136) |
| 11 | Glucose and Insulin-Related Traits, Type 2 Diabetes and Risk of Osteoporosis: A Mendelian Randomization Study | 2026-12-01 | [10.64898/2026.11.30.26369258](https://www.medrxiv.org/content/10.64898/2026.11.30.26369258) |
| 12 | Mapping the Dawn Phenomenon in Over 6,000 Adults Without Diabetes: A Continuous Glucose Monitoring Study | 2026-12-01 | [10.64898/2026.11.30.26369250](https://www.medrxiv.org/content/10.64898/2026.11.30.26369250) |
| 13 | Foundation model representations for continuous glucose monitoring do not yet consistently outperform three interpretable features | 2026-12-01 | [10.64898/2026.11.28.26369190](https://www.medrxiv.org/content/10.64898/2026.11.28.26369190) |
| 14 | Evaluating the causal role of statin LDL-C lowering in statin-induced new-onset diabetes: a Mendelian randomization study | 2026-12-03 | [10.64898/2026.12.01.26369412](https://www.medrxiv.org/content/10.64898/2026.12.01.26369412) |
| 15 | Buried in the notes: a qualitative analysis of microvascular complication screening and clinical documentation gaps in diabetic care across Kisumu County, Kenya | 2026-12-03 | [10.64898/2026.12.02.26369547](https://www.medrxiv.org/content/10.64898/2026.12.02.26369547) |
| 16 | Sleep physiology and glucose dynamics across thousands of nights | 2026-12-05 | [10.64898/2026.12.02.26369521](https://www.medrxiv.org/content/10.64898/2026.12.02.26369521) |
| 17 | Individuals with Prader-Willi Syndrome Experience Weight Loss and Moderate Side Effects with Semaglutide | 2026-12-05 | [10.64898/2026.12.03.26369589](https://www.medrxiv.org/content/10.64898/2026.12.03.26369589) |
| 18 | Results of a three-arm pragmatic randomised controlled trial on continuous glucose monitoring in people with type 1 diabetes in South Africa | 2026-12-05 | [10.64898/2026.12.03.26369588](https://www.medrxiv.org/content/10.64898/2026.12.03.26369588) |
| 19 | Clinicians Vibe Coding Their Own Tools to Monitor Patients with Type 1 Diabetes | 2026-12-08 | [10.64898/2026.12.06.26369507](https://www.medrxiv.org/content/10.64898/2026.12.06.26369507) |
| 20 | Individualized Model-based Insulin-Pump Calibration and Mealtime Insulin Scheduling | 2026-12-08 | [10.64898/2026.07.27.26359073](https://www.medrxiv.org/content/10.64898/2026.07.27.26359073) |
| 21 | Increased plasma acyl ghrelin/LEAP2 ratio with low-calorie diet without/with Endobarrier device insertion in obesity/diabetes predicts weight regain | 2026-12-08 | [10.64898/2026.12.07.26368752](https://www.medrxiv.org/content/10.64898/2026.12.07.26368752) |
| 22 | Mapping the Tissue-Specific Regulatory and Chromatin Landscape of Diabetes Risk Variants at Single-Cell Resolution | 2026-12-09 | [10.64898/2026.12.07.26369902](https://www.medrxiv.org/content/10.64898/2026.12.07.26369902) |

### B. Cardiovascular medicine — 11/69 keyword hits (Track 2)

| # | Title (verbatim) | Date | DOI / URL |
|---|---|---|---|
| 1 | Shared genetic architecture between digestive infectious diseases and cardiovascular diseases: a genome-wide cross-trait analysis | 2026-11-19 | [10.64898/2026.11.17.26368334](https://www.medrxiv.org/content/10.64898/2026.11.17.26368334) |
| 2 | The ACROSSS-study. The role of sleep characteristics before and after a cardiovascular event. Rationale and study design. | 2026-11-20 | [10.64898/2026.11.18.26368283](https://www.medrxiv.org/content/10.64898/2026.11.18.26368283) |
| 3 | Renin, Major Adverse Cardiovascular Outcomes, and the Use of Mineralocorticoid Receptor Antagonists in Hypertension | 2026-11-22 | [10.64898/2026.05.11.26352940](https://www.medrxiv.org/content/10.64898/2026.05.11.26352940) |
| 4 | A shared cardiovascular and cerebrovascular risk marker phenotype: physiological context and prognosis | 2026-11-23 | [10.64898/2026.11.20.26366994](https://www.medrxiv.org/content/10.64898/2026.11.20.26366994) |
| 5 | The Role of Tumor Necrosis Factor Signaling in Atherosclerosis and Stroke | 2026-11-25 | [10.64898/2026.04.29.26352088](https://www.medrxiv.org/content/10.64898/2026.04.29.26352088) |
| 6 | Cardiomyocyte-Derived Cell-Free DNA in Hypertrophic Cardiomyopathy | 2026-11-26 | [10.64898/2026.10.12.26365358](https://www.medrxiv.org/content/10.64898/2026.10.12.26365358) |
| 7 | Pre-dialysis Systolic Blood Pressure Time in Target Range and Risk of Stroke and Cardiovascular Events in Hemodialysis | 2026-11-29 | [10.64898/2026.11.25.26369014](https://www.medrxiv.org/content/10.64898/2026.11.25.26369014) |
| 8 | Troponin Elevations as Predictors of CMR-Detected Myocardial Remodeling in Patients with Muscular Dystrophies: Unveiling Sex Differences | 2026-12-02 | [10.64898/2026.12.02.26367983](https://www.medrxiv.org/content/10.64898/2026.12.02.26367983) |
| 9 | Longitudinal AI-ECG for Monitoring Response to Intensive Blood Pressure Control: a Secondary Analysis of Two Randomized Clinical Trials | 2026-12-08 | [10.64898/2026.12.05.26369604](https://www.medrxiv.org/content/10.64898/2026.12.05.26369604) |
| 10 | Clinical Outcomes Across CTO Management Trajectories: Insights from the K-CTO Nationwide Registry 2.0 | 2026-12-08 | [10.64898/2026.12.06.26369803](https://www.medrxiv.org/content/10.64898/2026.12.06.26369803) |
| 11 | Epigenetic Aging and Biomarkers of Cardiac Stress and Myocardial Injury in US Adults Without Cardiovascular Disease | 2026-12-08 | [10.64898/2026.12.06.26369796](https://www.medrxiv.org/content/10.64898/2026.12.06.26369796) |

### C. Emergency medicine — 5/11 keyword hits (Track 2 + cross)

| # | Title (verbatim) | Date | DOI / URL |
|---|---|---|---|
| 1 | Recorded Time and Risk-Based Selection for a Second Look Before Emergency Department Discharge | 2026-11-20 | [10.64898/2026.11.18.26368460](https://www.medrxiv.org/content/10.64898/2026.11.18.26368460) |
| 2 | Diagnosis, triage and response quality of five large language models on emergency medicine vignettes: a blinded comparison | 2026-11-25 | [10.64898/2026.10.21.26366076](https://www.medrxiv.org/content/10.64898/2026.10.21.26366076) |
| 3 | Development of a knowledge distillation-based rapid prediction model for 7-day adverse prognosis in emergency patients with acute upper gastrointestinal bleeding | 2026-11-27 | [10.64898/2026.11.24.26368922](https://www.medrxiv.org/content/10.64898/2026.11.24.26368922) |
| 4 | Benchmarking electrocardiogram foundation and task-specific models for occlusive myocardial infarction detection and culprit vessel localisation | 2026-12-02 | [10.64898/2026.12.01.26368299](https://www.medrxiv.org/content/10.64898/2026.12.01.26368299) |
| 5 | An ECG-AI-based chest pain pathway for triage, discharge, and early invasive decisions: a counterfactual evaluation in the emergency department | 2026-12-02 | [10.64898/2026.11.30.26369345](https://www.medrxiv.org/content/10.64898/2026.11.30.26369345) |

### D. Health informatics — 76/98 keyword hits (LLM × EHR-ML)

| # | Title (verbatim) | Date | DOI / URL |
|---|---|---|---|
| 1 | WakeSentry: real-time awakening detection from single-channel EEG across sleep cohorts and forehead headbands | 2026-11-19 | [10.64898/2026.11.17.26368304](https://www.medrxiv.org/content/10.64898/2026.11.17.26368304) |
| 2 | An LLM-assisted Pipeline for Identifying ClinicalTrials.gov Registry Changes and Their Association with Primary Endpoint Positivity | 2026-11-19 | [10.64898/2026.11.17.26368319](https://www.medrxiv.org/content/10.64898/2026.11.17.26368319) |
| 3 | Prospective prediction of clinical trial outcomes from public evidence | 2026-11-19 | [10.64898/2026.11.17.26368242](https://www.medrxiv.org/content/10.64898/2026.11.17.26368242) |
| 4 | ADSMoE: A mixture-of-experts-based transformer autoencoder for discovering multimodal Alzheimer's disease subtypes | 2026-11-19 | [10.64898/2026.11.16.26368224](https://www.medrxiv.org/content/10.64898/2026.11.16.26368224) |
| 5 | Using a large language model as the primary coder in health content analysis: a verification framework, per-variable reliability and proposed reporting items. | 2026-11-19 | [10.64898/2026.11.16.26368259](https://www.medrxiv.org/content/10.64898/2026.11.16.26368259) |
| 6 | Patient-Expressed Needs, Burdens and Barriers in Taiwanese Online Health Discussions: A Taiwan-Contextualized Friction Framework Applied With Large Language Model-Based Social Listening | 2026-11-19 | [10.64898/2026.11.17.26365957](https://www.medrxiv.org/content/10.64898/2026.11.17.26365957) |
| 7 | Patient- and Family-Expressed Needs and Burdens in Kidney-Related Online Discussions in Taiwan: Large Language Model-Based Analysis Across Clinical Contexts | 2026-11-19 | [10.64898/2026.11.17.26365963](https://www.medrxiv.org/content/10.64898/2026.11.17.26365963) |
| 8 | ClinDataBench: Benchmarking Large Language Model Agents in Clinical Trial Analysis Dataset Construction | 2026-11-19 | [10.64898/2026.11.17.26368316](https://www.medrxiv.org/content/10.64898/2026.11.17.26368316) |
| 9 | Simulation and temporal validation of ICU trajectories after stroke: patient condition, transfer readiness and actual ICU exit | 2026-11-19 | [10.64898/2026.11.17.26368348](https://www.medrxiv.org/content/10.64898/2026.11.17.26368348) |
| 10 | Building an Auditable Reference Standard for Clinical Information Extraction from Transesophageal Echocardiography Reports | 2026-11-20 | [10.64898/2026.11.19.26368500](https://www.medrxiv.org/content/10.64898/2026.11.19.26368500) |
| 11 | A Blockchain-Enabled Federated Ensemble Framework for Privacy-Preserving Mortality Prediction Across Heterogeneous Healthcare Systems | 2026-11-20 | [10.64898/2026.11.19.26368466](https://www.medrxiv.org/content/10.64898/2026.11.19.26368466) |
| 12 | The ITE-Transformer: A pre-trained foundation model for predicting individualized treatment effects from electronic health records | 2026-11-20 | [10.64898/2026.11.19.26368479](https://www.medrxiv.org/content/10.64898/2026.11.19.26368479) |
| 13 | REMI: A Free Tool for Truncated Proximity Searching in PubMed | 2026-11-20 | [10.64898/2026.11.19.26368485](https://www.medrxiv.org/content/10.64898/2026.11.19.26368485) |
| 14 | Revisiting TabGraphSyn: training boundaries and record-level conditioning in synthetic clinical data evaluation | 2026-11-22 | [10.64898/2025.12.28.25342851](https://www.medrxiv.org/content/10.64898/2025.12.28.25342851) |
| 15 | AI chatbots abandon sleep apnoea referral when simulated patients minimise symptoms | 2026-11-22 | [10.64898/2026.10.09.26365165](https://www.medrxiv.org/content/10.64898/2026.10.09.26365165) |
| 16 | FHIRTrustBench: An Open Benchmark for Evaluating FHIR-Integrated Clinical AI | 2026-11-22 | [10.64898/2026.07.08.26357574](https://www.medrxiv.org/content/10.64898/2026.07.08.26357574) |
| 17 | SynTrustBench: Benchmarking Synthetic Clinical Data with Calibrated False-Positive Rates and Certified Limits of Detection | 2026-11-22 | [10.64898/2026.08.05.26359803](https://www.medrxiv.org/content/10.64898/2026.08.05.26359803) |
| 18 | Systematic Review and External Validation of Clinical Prediction Models for Adverse Pregnancy Outcomes Using Routinely Collected Pre-Conception and Early Pregnancy Data | 2026-11-23 | [10.64898/2026.09.21.26363564](https://www.medrxiv.org/content/10.64898/2026.09.21.26363564) |
| 19 | Unified Machine Learning Model for Early Detection of Mild Cognitive Impairment, Frailty, and Fall Risk Using Multimodal Motor-Function Data | 2026-11-23 | [10.64898/2026.11.19.26368462](https://www.medrxiv.org/content/10.64898/2026.11.19.26368462) |
| 20 | Interpretable competing-risk prediction of hepatocellular carcinoma in cirrhosis from region-wide routine health data | 2026-11-23 | [10.64898/2026.11.19.26368516](https://www.medrxiv.org/content/10.64898/2026.11.19.26368516) |
| 21 | What Does an Agent-Run Clinic Cost? Protocol for a Prospective Observational Study of the Compute Cost of Completed Work in a Clinical Agent Fleet | 2026-11-23 | [10.64898/2026.11.19.26368538](https://www.medrxiv.org/content/10.64898/2026.11.19.26368538) |
| 22 | Task-specific fine-tuning versus frontier large language models for RoB 2 risk of bias assessment: development and external benchmark evaluation of RoB-BERT | 2026-11-23 | [10.64898/2026.11.19.26368519](https://www.medrxiv.org/content/10.64898/2026.11.19.26368519) |
| 23 | The unedited acceptance rate: a review-fidelity metric for human-in-the-loop clinical AI | 2026-11-23 | [10.64898/2026.11.19.26368546](https://www.medrxiv.org/content/10.64898/2026.11.19.26368546) |
| 24 | PortalEvent: An Event-Based Ontology for Patient-Initiated Portal Communication | 2026-11-23 | [10.64898/2026.06.01.26354623](https://www.medrxiv.org/content/10.64898/2026.06.01.26354623) |
| 25 | rendehR: a cohort-first, provenance-aware, agentic-ready pipeline for harmonizing multi-source electronic health records | 2026-11-23 | [10.64898/2026.11.19.26367722](https://www.medrxiv.org/content/10.64898/2026.11.19.26367722) |
| 26 | Continually pretrained open-weight language models can outperform traditional machine learning in EHR-based clinical prediction | 2026-11-23 | [10.64898/2026.11.20.26368580](https://www.medrxiv.org/content/10.64898/2026.11.20.26368580) |
| 27 | STREAM: Sequential Transformer for Risk Estimation from Asynchronous Medical Events for Dynamic Postoperative AKI Prediction | 2026-11-23 | [10.64898/2026.11.21.26368665](https://www.medrxiv.org/content/10.64898/2026.11.21.26368665) |
| 28 | Cohort Versus Nested Case-Control Designs for Predicting Early-Onset Gastrointestinal Cancer Using Electronic Health Records | 2026-11-24 | [10.64898/2026.10.16.26365758](https://www.medrxiv.org/content/10.64898/2026.10.16.26365758) |
| 29 | Effect of a feedback loop on clinical prediction model performance | 2026-11-24 | [10.64898/2026.11.23.26368745](https://www.medrxiv.org/content/10.64898/2026.11.23.26368745) |
| 30 | Concerns over spillover, exclusions, and hospital unit differences in an AI early warning system trial (CONCERN-EWS) | 2026-11-24 | [10.64898/2026.11.23.26368768](https://www.medrxiv.org/content/10.64898/2026.11.23.26368768) |
| 31 | What Does an Agent-Run Clinic Cost? Protocol for a Prospective Observational Study of the Compute Cost of Completed Work in a Clinical Agent Fleet | 2026-11-24 | [10.64898/2026.11.19.26368538](https://www.medrxiv.org/content/10.64898/2026.11.19.26368538) |
| 32 | The unedited acceptance rate: a review-fidelity metric for human-in-the-loop clinical AI | 2026-11-24 | [10.64898/2026.11.19.26368546](https://www.medrxiv.org/content/10.64898/2026.11.19.26368546) |
| 33 | Optimizing Sepsis Treatment via Latent Protocol Inference | 2026-11-24 | [10.64898/2026.11.23.26368780](https://www.medrxiv.org/content/10.64898/2026.11.23.26368780) |
| 34 | Community pharmacy responses to online reviews: a national cross-sectional study | 2026-11-24 | [10.64898/2026.11.21.26368650](https://www.medrxiv.org/content/10.64898/2026.11.21.26368650) |
| 35 | Evaluating Prominent Machine Translation Models for Kinyarwanda to English for Patient-Provider Conversations | 2026-11-24 | [10.64898/2026.11.23.26368798](https://www.medrxiv.org/content/10.64898/2026.11.23.26368798) |
| 36 | Leveraging HCUP Data to Predict Preventable Admissions in Patients with Chronic Kidney Diseases | 2026-11-24 | [10.64898/2026.11.23.26368662](https://www.medrxiv.org/content/10.64898/2026.11.23.26368662) |
| 37 | Tabular Foundation AI Models in Healthcare: A WHO-Inspired Benchmark for Responsible AI and Trustworthiness | 2026-11-24 | [10.64898/2026.11.23.26368797](https://www.medrxiv.org/content/10.64898/2026.11.23.26368797) |
| 38 | Development and Validation of an Automated Image-Based Method for Prognostic Stratification in Lung Adenocarcinoma using Immunohistochemical Markers | 2026-11-25 | [10.64898/2026.10.22.26366204](https://www.medrxiv.org/content/10.64898/2026.10.22.26366204) |
| 39 | Distinguishing Social Isolation, Social Support, and Contextual False Positives in Clinical Notes Using Fine-Tuned Language Models: Multisite Validation Study | 2026-11-25 | [10.64898/2026.07.05.26357334](https://www.medrxiv.org/content/10.64898/2026.07.05.26357334) |
| 40 | An Explainable Analytics Framework for Identifying Process Deviations in Emergency Care for Patients with Multiple Long-Term Conditions | 2026-11-25 | [10.64898/2026.11.24.26368861](https://www.medrxiv.org/content/10.64898/2026.11.24.26368861) |
| 41 | Community pharmacy responses to online reviews: a national cross-sectional study | 2026-11-26 | [10.64898/2026.11.21.26368650](https://www.medrxiv.org/content/10.64898/2026.11.21.26368650) |
| 42 | Adapting Clinical Event Annotation to Dutch Primary Care: An Event Annotation Framework for Post-Acute Infection Syndromes | 2026-11-26 | [10.64898/2026.08.19.26360841](https://www.medrxiv.org/content/10.64898/2026.08.19.26360841) |
| 43 | LifeLine.ai: A SigLIP-MedGemma Multimodal Framework with KTO Alignment for Open-Vocabulary 12-Lead ECG Report Generation | 2026-11-26 | [10.64898/2026.11.25.26368934](https://www.medrxiv.org/content/10.64898/2026.11.25.26368934) |
| 44 | DiabetIA: A Longitudinal Electronic Health Record Dataset for Diabetes Research from Mexico | 2026-11-26 | [10.64898/2026.11.24.26368871](https://www.medrxiv.org/content/10.64898/2026.11.24.26368871) |
| 45 | How many large language models does title-abstract screening need? Theory, two replications and an evaluation at real prevalence | 2026-11-27 | [10.64898/2026.11.25.26369001](https://www.medrxiv.org/content/10.64898/2026.11.25.26369001) |
| 46 | MedDx, a training-free AI phenotyping model, identifies alcohol use disorder in cirrhosis with hepatologist-level agreement | 2026-11-27 | [10.64898/2026.11.25.26368618](https://www.medrxiv.org/content/10.64898/2026.11.25.26368618) |
| 47 | Automating postmarketing pharmacovigilance with large language model agents | 2026-11-28 | [10.64898/2026.11.10.26367711](https://www.medrxiv.org/content/10.64898/2026.11.10.26367711) |
| 48 | Event-Proximity Organ Clocks in Humans Link Multi-organ Biology to Disease and Mortality | 2026-11-29 | [10.64898/2026.11.25.26369010](https://www.medrxiv.org/content/10.64898/2026.11.25.26369010) |
| 49 | Simulated state-based federated learning for predicting zero-dose vaccination status in Nigeria: a temporal validation study | 2026-11-30 | [10.64898/2026.11.30.26369106](https://www.medrxiv.org/content/10.64898/2026.11.30.26369106) |
| 50 | Multiple instance visual bottlenecking for colonoscopy image-sequence vision-language diagnosis | 2026-11-30 | [10.64898/2026.11.29.26369229](https://www.medrxiv.org/content/10.64898/2026.11.29.26369229) |
| 51 | Can a Large Language Model Replace Human Reviewers in Grading Online Patient Education? A Validation Study Using GI Procedure Webpages | 2026-11-30 | [10.64898/2026.11.27.26369159](https://www.medrxiv.org/content/10.64898/2026.11.27.26369159) |
| 52 | LUMEN: Longitudinal Unified Multimodal Foundation Learning with Explainable Integration across Imaging, Wearables, and Genomics | 2026-11-30 | [10.64898/2026.11.28.26368093](https://www.medrxiv.org/content/10.64898/2026.11.28.26368093) |
| 53 | Real questions, real answers: expert evaluation of a retrieval-augmented medical AI agent on randomly sampled general practice questions in France (ASIMOV-Pilot) | 2026-11-30 | [10.64898/2026.11.30.26369044](https://www.medrxiv.org/content/10.64898/2026.11.30.26369044) |
| 54 | RESCUE: An end-to-end multi-agent LLM system for proactive rare-disease patient screening in the EHR | 2026-12-01 | [10.64898/2026.06.24.26356357](https://www.medrxiv.org/content/10.64898/2026.06.24.26356357) |
| 55 | Structural, Functional and Cognitive Validation of a Deep-Learning MCI-to-AD Conversion Model in OASIS-3 | 2026-12-02 | [10.64898/2026.09.05.26362318](https://www.medrxiv.org/content/10.64898/2026.09.05.26362318) |
| 56 | Alcohol Use Disorder Prediction from Incomplete Survey Data: Deterministic andUncertainty-Aware Modeling | 2026-12-02 | [10.64898/2026.11.30.26368540](https://www.medrxiv.org/content/10.64898/2026.11.30.26368540) |
| 57 | Whose Voice Is the History? Ambient AI Scribes and the Framing of Emergency Department Histories | 2026-12-02 | [10.64898/2026.11.30.26369324](https://www.medrxiv.org/content/10.64898/2026.11.30.26369324) |
| 58 | Hard to Halt: Automation Bias in Agent-Driven Sequencing Prior Authorization Workflows | 2026-12-02 | [10.64898/2026.06.16.26355782](https://www.medrxiv.org/content/10.64898/2026.06.16.26355782) |
| 59 | Retrieval-Augmented Large Language Models for Automated Classification of Clinical Narratives | 2026-12-02 | [10.64898/2026.11.30.26369304](https://www.medrxiv.org/content/10.64898/2026.11.30.26369304) |
| 60 | Leveraging HCUP Data to Predict Preventable Admissions in Patients with Chronic Kidney Diseases | 2026-12-02 | [10.64898/2026.11.23.26368662](https://www.medrxiv.org/content/10.64898/2026.11.23.26368662) |
| 61 | Open-weight language models for patient-level identification of neurological diseases from clinical notes across a multi-hospital data warehouse: a development, validation and population-scale study | 2026-12-03 | [10.64898/2026.12.03.26369365](https://www.medrxiv.org/content/10.64898/2026.12.03.26369365) |
| 62 | Single-Call versus Multi-Agent Large Language Models for Differential Diagnosis Across Clinical Input Types: An Offline Diagnostic Evaluation | 2026-12-04 | [10.64898/2026.09.24.26363897](https://www.medrxiv.org/content/10.64898/2026.09.24.26363897) |
| 63 | Augmented Clinical Reasoning with a Graph-Based Systems Model of Health | 2026-12-05 | [10.64898/2026.12.03.26369578](https://www.medrxiv.org/content/10.64898/2026.12.03.26369578) |
| 64 | Automating Gastric Cancer Registry Construction Using a Structured Large Language Model Pipeline: A Study of Korean-English Code-Mixed Pathology Reports | 2026-12-05 | [10.64898/2026.12.03.26369629](https://www.medrxiv.org/content/10.64898/2026.12.03.26369629) |
| 65 | A Federated Question Answering System for Harnessing Distributed Telehealth Case Data | 2026-12-05 | [10.64898/2026.12.03.26369460](https://www.medrxiv.org/content/10.64898/2026.12.03.26369460) |
| 66 | Incremental Value of Overnight Smart Ring Photoplethysmography Over Demographics for Cardiometabolic Blood Markers: Development and Evaluation Study | 2026-12-06 | [10.64898/2026.12.04.26369673](https://www.medrxiv.org/content/10.64898/2026.12.04.26369673) |
| 67 | Generative Large Language Models for Automated Pathology Report Error Detection | 2026-12-07 | [10.64898/2026.12.04.26369682](https://www.medrxiv.org/content/10.64898/2026.12.04.26369682) |
| 68 | Measurement of performance bias in an AI based Type II Diabetes co-morbidity decision support tool | 2026-12-07 | [10.64898/2026.12.04.26369667](https://www.medrxiv.org/content/10.64898/2026.12.04.26369667) |
| 69 | Identifying and representing the Age-Friendly 4Ms in nursing home care-team messages with agentic ontology engineering and self-trained entity recognition | 2026-12-07 | [10.64898/2026.12.04.26369704](https://www.medrxiv.org/content/10.64898/2026.12.04.26369704) |
| 70 | Development of a proposed day-surgery pathway framework for benign breast masses incorporating internet-enabled physician-nurse collaboration: a Delphi study | 2026-12-07 | [10.64898/2026.12.04.26369713](https://www.medrxiv.org/content/10.64898/2026.12.04.26369713) |
| 71 | A Modular Multiagent AI Explanation Framework and Causal Association Study for Risk Analysis of Alzheimer's Disease | 2026-12-08 | [10.64898/2026.12.05.26369743](https://www.medrxiv.org/content/10.64898/2026.12.05.26369743) |
| 72 | From the computer lab to the clinic: a packaging approach for lifecycle management of AI clinical decision support tools | 2026-12-08 | [10.64898/2026.12.07.26369834](https://www.medrxiv.org/content/10.64898/2026.12.07.26369834) |
| 73 | A scalable pipeline for extracting structured phenotype metadata using large language models with few-shot prompting | 2026-12-08 | [10.64898/2026.11.05.26367376](https://www.medrxiv.org/content/10.64898/2026.11.05.26367376) |
| 74 | OnEdge-Net: A Pre-Deployment Quantization-Triage Safety Audit and Feasibility Study for Edge Pneumonia Screening in Low-Resource Clinical Settings | 2026-12-08 | [10.64898/2026.12.07.26369821](https://www.medrxiv.org/content/10.64898/2026.12.07.26369821) |
| 75 | A Multimuscle Surface EMG Study Relating Perceived Fatigue and Clinician-Rated Muscle Tightness During Isometric Contraction | 2026-12-09 | [10.64898/2026.12.09.26368929](https://www.medrxiv.org/content/10.64898/2026.12.09.26368929) |
| 76 | Comparative Evaluation of Trust-Graded eXplorer for Prioritizing Exploratory Associations in Synthetic and Semisynthetic Data | 2026-12-09 | [10.64898/2026.12.08.26369928](https://www.medrxiv.org/content/10.64898/2026.12.08.26369928) |

---

## ♻️ Reproducibility

```bash
# Window: 2026-11-19 → 2026-12-10 (21 days, ≤3-week rule respected; 1 qps polite client)
# Script: /Users/tejas/.gemini/config/plugins/scientific-literature/skills/literature_search_biorxiv/scripts/search_by_dates.py
for spec in \
  "endocrinology hypoglycemia diabetes inpatient insulin glucose endo" \
  "cardiovascular_medicine 'myocardial infarction' troponin 'acute coronary' NSTEMI cardio" \
  "emergency_medicine troponin 'myocardial infarction' hypoglycemia triage emergency" \
  "health_informatics clinical LLM tabular calibration risk prediction EHR healthinfo" ; do ...; done
# Each call follows this pattern (stdout → JSON):
uv run search_by_dates.py --server medrxiv --start_date 2026-11-19 --end_date 2026-12-10 \
  --category <cat> --keywords <kws> --match_logic OR --include_abstracts \
  > /tmp/nc_res_medrxiv/<tag>_2026-11-19_2026-12-10.json
```

Run totals: 4 API-scoped calls, 45 pages × 30 papers fetched per call (server window shared), category-filtered then keyword-filtered as reported in the callout above. Raw JSONs retained at `/tmp/nc_res_medrxiv/` (`endo | cardio | emergency | healthinfo` prefixed files).
