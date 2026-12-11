# Hot-Swap Guide: Noel's Stage 1 Weights (C=0.827, R²=0.150, Emax=0.099)

Noel's model drops into the live backend with **zero frontend changes** — the
UI reads provenance from `GET /api/health` (`stage1_metrics`) and
`POST /api/intake-admission-pdf` (`stage1_model`), never hardcodes weights.

## 0. TL;DR — 2 commands

```bash
cp /path/to/noel_stage1_model.json models/stage1_model.json   # 1. swap the file
.venv/bin/uvicorn app.backend.main:app --reload --port 8000    # 2. restart
```

No frontend rebuild, no code change, no test change. Prefer no restart?
`curl -X POST http://127.0.0.1:8000/api/stage1-reload` re-reads the file live.

## 1. Export a weights-only JSON (zero-PHI — never patient rows)

```json
{
  "model_type": "linear",
  "intercept": -3.20,
  "coefficients": {"admission_glucose_low": 0.27, "shr_relative_hypo": 0.47},
  "conformal_halfwidth_logit": 1.30,
  "metadata": {
    "auroc": 0.827, "test_auroc": 0.827, "test_r2": 0.150,
    "test_eavg": 0.099, "test_slope": 1.0,
    "source": "Noel Stage 1 (weights-only export, zero-PHI)",
    "model_slot": "Noel C=0.827 (active)",
    "swap_ready": true, "swap_ready_label": "Noel C=0.827 active"
  }
}
```

- `coefficients` keys must be this repo's engineered term names — copy the key
  set from `models/stage1_model.json`; unknown keys are ignored with a warning.
- `test_auroc`/`test_r2`/`test_eavg`/`test_slope` carry Noel's hidden-test
  C-statistic 0.827, Nagelkerke R² 0.150, calibration error (Emax 0.099), and
  calibration slope. Ensemble models use `"model_type": "ensemble"` with a
  `models: [{name, intercept, coefficients, weight}]` list instead.

## 2. Activate — pick ONE

- **In place:** overwrite `models/stage1_model.json` (the git-tracked default).
- **Side-by-side:** save as `models/noel_stage1.json`, then launch uvicorn with
  `STAGE1_MODEL_PATH=models/noel_stage1.json`
  (precedence: `STAGE1_MODEL_PATH` > `EXPORTED_MODEL_PATH` > the default).

## 3. Reload

- Zero-downtime: `curl -X POST http://127.0.0.1:8000/api/stage1-reload`
  (re-reads the artifact from disk; no restart, no frontend rebuild).
- Or restart uvicorn: `.venv/bin/uvicorn app.backend.main:app --reload`.
  A missing/malformed file never crashes the backend: it logs a warning and
  falls back to the built-in calibrated model.

## 4. Verify

```bash
curl -s http://127.0.0.1:8000/api/health | python3 -c \
"import json,sys; m=json.load(sys.stdin)['stage1_metrics']; \
print(m['active_name'], m['test_auroc'], m['swap_ready'])"
```

Expect `test_auroc == 0.827` and `swap_ready is True`; the same card surfaces in
Act 0 (`stage1_model.test_auroc`) with no frontend changes.
