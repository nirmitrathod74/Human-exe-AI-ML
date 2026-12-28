# Model Card — HUMAN.EXE Aggregate Risky Choice Model (`risk_choice_model_v1`)

## Overview
- **Model Name**: `catboost` (single tuned model; `CatBoostRegressor` wrapped in sklearn `Pipeline`)
- **Model Version**: `1.0.0`
- **Artifact**: `artifacts/models/risk_choice_model_v1.joblib` (SHA-256: `d32f2c724c2855a87cf8aab28aca6d470739c3fab7813d2d8f48b79ef13890ae`, size: `1,947,956` bytes)
- **Native Format**: `artifacts/models/catboost_model.cbm`
- **Trained UTC**: `2026-12-28T12:13:15Z`

## Intended Purpose
Predict the **aggregate choice proportion** (`bRate` in `[0, 1]`) with which experimental participants choose Gamble B over Gamble A given their discrete payoff/probability distributions and experimental context (`Feedback`, `Amb`, `Block`, `LotNumB`, `LotShapeB`, `Corr`).

## Out-of-Domain Restrictions
- **NOT** an individual human decision predictor.
- **NOT** validated for career, financial advisory, healthcare, legal, or real-world life decisions.
- **NOT** used to initialize individual weights in `PersonalizedChoiceModel`.

## Training Dataset
- **Dataset**: Choices13K (`jcpeterson/choices13k`, commit `821ae7e88386b508ebb46fae76fac63cb62ec876`)
- **Size**: `14,568` valid rows (`0` rejected) covering `13,006` unique problems across feedback conditions.
- **Licensing Status**: `RESEARCH_INTERNAL_PROTOTYPE_PENDING_VERIFICATION`. Commercial use/redistribution requires explicit license verification.

## Evaluation Methodology
- **Splitting**: Deterministic symmetric scenario-pair fingerprinting (`A/B == B/A`) with `GroupShuffleSplit` (~80/20):
  - Train: `11,666` rows (`10,393` unique groups)
  - Untouched Test: `2,902` rows (`2,599` unique groups)
  - Train/test group overlap: **`0`**
- **Cross-Validation**: 5-fold `GroupKFold` strictly inside the training split.
- **Primary Metric**: RMSE on continuous bounded target `bRate`.

## Measured Performance

| Split / Metric | Value | 95% Grouped Bootstrap CI |
|---|---|---|
| Mean Baseline CV RMSE | `0.22205` | — |
| EV Heuristic CV RMSE | `0.40512` | — |
| Final Model CV RMSE (CatBoost tuned) | **`0.09448`** | — |
| **Untouched Test RMSE** | **`0.09456`** | `[0.09220, 0.09701]` |
| **Untouched Test MAE** | **`0.07482`** | `[0.07288, 0.07685]` |
| **Untouched Test R²** | **`0.81687`** | `[0.80444, 0.82914]` |
| Test Median AE | `0.06294` | — |
| Test Pearson r | `0.90382` | — |
| Test Spearman r | `0.89681` | — |
| Test Fractional Cross-Entropy | `0.60585` | — |
| Test Mean Signed Error | `+0.00114` | — |
| Inference Latency | `0.00353 ms/row` | — |

## Known Limitations
- Trained on controlled lottery gambles with small-to-moderate monetary stakes.
- Aggregate `bRate` hides individual heterogeneity across participants.
- Slightly higher error on `no_feedback` (`RMSE=0.10243`, `n=470`) and `pure_losses` (`RMSE=0.10253`, `n=84`).
- Deployment readiness: **Internal Research Prototype Only** (pending commercial license verification and real-world domain validation).
