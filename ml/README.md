# HUMAN.EXE — Machine Learning Pipeline (Phase 1)

**Tagline:** One Human. One Model. One Digital Self.

This repository contains the Phase 1 reproducible machine learning pipeline for **HUMAN.EXE** (`ml/`), focused on aggregate risky-choice prediction on **Choices13K**, plus foundational architecture for future individual personalization, personality profiling, and the HBD-1 behavioural dataset.

## Architecture

- `ml/configs/` — YAML configuration for data, features, training, and Optuna search spaces.
- `ml/src/data/` — Pinned-commit Choices13K ingestion, schema/alignment validation, preprocessing, and order-invariant group splitting.
- `ml/src/features/` — Discrete distribution feature engineering (`risk_features.py`), individual preference dimension encoding (`preference_features.py`), and sklearn preprocessing pipelines.
- `ml/src/models/` — Baselines (`mean_baseline`, `ev_heuristic`, `ridge`, `fractional_logit`), tree/GBDT/MLP regressors, `PersonalizedChoiceModel`, and `AdaptiveChoiceEngine`.
- `ml/src/training/` — 5-fold `GroupKFold` CV benchmarking, persistent Optuna optimization, model selection, bootstrap CIs, subgroup metrics, and serialization.
- `ml/src/explainability/` — SHAP `TreeExplainer` analysis with permutation importance fallback.
- `ml/src/inference/` — Pydantic validation schemas and `RiskChoicePredictor`.
- `ml/src/profiling/` — Deterministic IPIP Big Five scoring framework and game event validation.
- `ml/api/` — Localhost FastAPI inference service.
- `ml/tests/` — Automated `pytest` test suite.

## Environment Setup (Windows PowerShell)

```powershell
cd ml
.\scripts\setup.ps1
```

Creates an isolated `.venv` using `uv` (Python 3.12) or falls back to `python -m venv` + `pip`. Exact dependency versions are pinned in `ml/requirements-lock.txt`.

## Dataset Sources

- **Choices13K**: `https://github.com/jcpeterson/choices13k` (pinned commit `821ae7e88386b508ebb46fae76fac63cb62ec876`, branch `main`).
- **Licensing Status**: `RESEARCH_INTERNAL_PROTOTYPE_PENDING_VERIFICATION`. Raw data is excluded from version control via `.gitignore` and must not be redistributed.
- See [ml/DATASET_REGISTRY.md](DATASET_REGISTRY.md) for secondary and reference-only resources.

## Training Pipeline

```powershell
cd ml
.\.venv\Scripts\python.exe run_pipeline.py --all
```

Individual stages support `--download`, `--validate`, `--preprocess`, `--train`, `--tune`, `--evaluate`, and `--resume`.

## Feature Engineering

`ml/src/features/risk_features.py` consolidates duplicate payoffs and computes 90 features across both gambles (expected value, variance, standard deviation, min/max/range, gain/loss/zero probabilities, expected positive/negative payoffs, distinct outcome count, Shannon entropy, skewness, kurtosis, downside risk, upside potential, determinism and domain indicators), pairwise differences, exact first-order stochastic dominance (`b_fosd_a`, `a_fosd_b`), and experimental context interactions (`Feedback`, `Amb`, `Block`, `LotNumB`, `LotShapeB`, `Corr`). Leakage columns (`bRate`, `bRate_std`, `Problem`, `csv_row_index`, `n`) are excluded. See [ml/FEATURE_DICTIONARY.md](FEATURE_DICTIONARY.md).

## Evaluation Results

Split using symmetric scenario-pair grouping (`A/B == B/A`): `11,666` training rows (`10,393` groups) and `2,902` untouched test rows (`2,599` groups), with `0` group overlap.

| Model | 5-Fold GroupKFold CV RMSE | Notes |
|---|---|---|
| `catboost` (tuned) | **`0.09448`** | Selected final model |
| `xgboost` (tuned) | `0.09484` | Optuna-tuned |
| `lightgbm` (tuned) | `0.09492` | Optuna-tuned |
| `hist_gbr` | `0.09616` | Default |
| `extra_trees` | `0.09892` | Default |
| `random_forest` | `0.10036` | Default |
| `mlp` | `0.10920` | Default |
| `fractional_logit` | `0.11414` | Soft-label L2 logistic |
| `ridge` | `0.11495` | Linear baseline |
| `mean_baseline` | `0.22205` | Training mean |
| `ev_heuristic` | `0.40512` | Hard EV rule |

**Untouched Holdout Test Metrics (`catboost`):**
- RMSE: `0.09456` (95% grouped bootstrap CI: `[0.09220, 0.09701]`)
- MAE: `0.07482` (95% CI: `[0.07288, 0.07685]`)
- R²: `0.81687` (95% CI: `[0.80444, 0.82914]`)
- Pearson r: `0.90382`, Spearman r: `0.89681`, Fractional CE: `0.60585`

See [ml/MODEL_CARD.md](MODEL_CARD.md) and [ml/FINAL_REPORT.md](FINAL_REPORT.md) for subgroup metrics and SHAP analysis.

## Inference Usage

```powershell
cd ml
.\.venv\Scripts\python.exe predict.py --example
```

## API Endpoints (Localhost Only)

```powershell
cd ml
.\.venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8000
```

- `GET /health`
- `GET /v1/models`
- `GET /v1/models/risk-choice/metadata`
- `POST /v1/predict/risk-choice`
- `POST /v1/predict/personalized-choice`
- `POST /v1/profile/personality`

## Testing Instructions

```powershell
cd ml
.\.venv\Scripts\python.exe -m pytest
```

Latest result: `21 passed, 0 failed`.

## Current Limitations

- Aggregate risky-choice predictions (`bRate`) estimate group proportions on experimental lotteries and must not be presented as validated individual career, financial, or life decision predictions.
- `PersonalizedChoiceModel` is implemented and tested on synthetic fixtures only (`AWAITING_CONSENTED_USER_DATA`).
- IPIP Big Five item keying requires official verification (`PENDING_OFFICIAL_KEY_VERIFICATION`).
- Choices13K commercial licensing status must be verified prior to production deployment or redistribution.
- Trained binary model artifacts (`*.joblib`, `*.cbm`), raw datasets, and Optuna SQLite databases are intentionally excluded from Git.
