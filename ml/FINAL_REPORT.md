# HUMAN.EXE ML Pipeline — Final Execution Report

## 1. Tasks Completed
- Environment inspection (`uv`, Python 3.12.16 `.venv`, 16 CPU threads, 16 GB RAM, RTX 5050 detected; CPU training used appropriately for tabular data with 2+ CPU threads reserved).
- Installed and locked 63 compatible dependencies (`requirements.txt`, `requirements-lock.txt`).
- Pinned-commit download, SHA-256 checksum manifest, and automated validation of **Choices13K**.
- Group-aware, order-invariant splitting (`A/B == B/A`) with verified zero group leakage.
- Engineered **90 features** (objective + participant-visible ambiguous-masked variants) and train-only EDA (7 plots + `EDA_REPORT.md`).
- Benchmarked **11 models** across 5-fold `GroupKFold` CV (both objective and visible variants).
- Resumable **Optuna** hyperparameter optimization (persistent SQLite storage) across top 3 families (**CatBoost, LightGBM, XGBoost**).
- Single untouched holdout test evaluation with subgroup metrics, calibration bins, and 95% grouped bootstrap CIs.
- **SHAP TreeExplainer** global summary, top-20 importance chart, and local contribution examples.
- Saved and reloaded model bundle (`risk_choice_model_v1.joblib`) + native `catboost_model.cbm` with verified numerical consistency.
- Implemented separate **personalized choice infrastructure** (`AWAITING_CONSENTED_USER_DATA`), **HBD-1 schemas/templates**, **deterministic Big Five scoring engine**, **local FastAPI server**, **PowerShell scripts**, and **21 passing pytest tests**.

## 2. Tasks Pending (Future / External Dependencies)
- Collecting real, consented first-party **HBD-1** user decision data to train/calibrate `PersonalizedChoiceModel`.
- Verifying exact official 50-item IPIP-FFM item keys (`PENDING_OFFICIAL_KEY_VERIFICATION`).
- Verifying explicit commercial licensing terms for Choices13K prior to any commercial deployment or redistribution.

## 3. Downloaded Dataset Details
- **Source**: `https://github.com/jcpeterson/choices13k`
- **Branch / Pinned Commit**: `main` @ `821ae7e88386b508ebb46fae76fac63cb62ec876`
- **Dimensions**: `14,568` rows × `16` columns (CSV) aligned 1:1 with `14,568` JSON entries (covering `13,006` unique problems).
- **Licensing Status**: `RESEARCH_INTERNAL_PROTOTYPE_PENDING_VERIFICATION`

## 4. Data Quality Findings
- `14,568 / 14,568` valid rows (`0` rejected, `0` exact duplicates, `0` missing expected columns, `0` infinite values).
- `3,124` rows share `Problem` IDs across feedback conditions (confirming necessity of group-aware splits).
- Legitimate negative payouts retained (`Ha`: 2,180; `La`: 5,496; `Hb`: 876; `Lb`: 8,126).
- Leakage column `bRate_std` (extra column discovered in actual CSV) and `n` explicitly excluded from all features.

## 5. Model Comparison (5-Fold GroupKFold CV — Objective Features)

| Rank | Model | CV RMSE (Mean ± Std) | CV MAE | CV R² | Time (s) |
|---|---|---|---|---|---|
| 1 | `catboost` | `0.09479 ± 0.00095` | `0.07522` | `0.8175` | 16.2 |
| 2 | `lightgbm` | `0.09558 ± 0.00048` | `0.07582` | `0.8145` | 5.0 |
| 3 | `xgboost` | `0.09576 ± 0.00067` | `0.07602` | `0.8138` | 10.5 |
| 4 | `hist_gbr` | `0.09616 ± 0.00041` | `0.07612` | `0.8122` | 7.1 |
| 5 | `extra_trees` | `0.09892 ± 0.00105` | `0.07845` | `0.8013` | 18.9 |
| 6 | `random_forest` | `0.10036 ± 0.00130` | `0.07945` | `0.7955` | 39.3 |
| 7 | `mlp` | `0.10920 ± 0.00145` | `0.08638` | `0.7578` | 37.0 |
| 8 | `fractional_logit` | `0.11414 ± 0.00188` | `0.09133` | `0.7353` | 1.7 |
| 9 | `ridge` | `0.11495 ± 0.00129` | `0.09180` | `0.7316` | 0.7 |
| 10 | `mean_baseline` | `0.22205 ± 0.00129` | `0.18414` | `-0.0013` | 0.1 |
| 11 | `ev_heuristic` | `0.40512 ± 0.00309` | `0.36024` | `-2.3332` | 0.1 |

## 6. Optuna Hyperparameter Optimization Results (82 Total Trials)

| Family | Trials (Total / Complete) | Best CV RMSE | Improvement vs Default | Duration |
|---|---|---|---|---|
| `catboost` | `12 / 9` | **`0.09448`** | `-0.00031` | 481.4 s |
| `xgboost` | `35 / 28` | `0.09484` | `-0.00093` | 492.3 s |
| `lightgbm` | `35 / 25` | `0.09492` | `-0.00066` | 164.4 s |

An OOF-weighted ensemble scored `0.09405` CV RMSE (`-0.00043` vs single CatBoost), below the `0.0005` complexity threshold; therefore the simpler, single tuned **CatBoost** model was retained.

## 7. Final Holdout Test Results (2,902 Rows, 2,599 Unseen Groups)
- **Test RMSE**: **`0.09456`** (95% CI: `[0.09220, 0.09701]`) — gap vs CV RMSE `0.09448` is `+0.00008`.
- **Test MAE**: **`0.07482`** (95% CI: `[0.07288, 0.07685]`)
- **Test R²**: **`0.81687`** (95% CI: `[0.80444, 0.82914]`)
- **Test Pearson r**: `0.90382` | **Spearman r**: `0.89681` | **Fractional CE**: `0.60585`
- **Baseline Improvement**: **-57.4% RMSE** vs `mean_baseline` (`0.22205` → `0.09456`) and **-76.7% RMSE** vs `ev_heuristic` (`0.40512` → `0.09456`).

## 8. Top SHAP Features (Non-Causal Statistical Contributions)
1. `risk_return_tradeoff` (`0.02313`)
2. `ev_diff_norm` (`0.02177`)
3. `ev_diff` (`0.01849`)
4. `ev_diff_symlog` (`0.01520`)
5. `p_gain_diff` (`0.01283`)
6. `b_fosd_a` (`0.01149`)
7. `min_diff` (`0.01133`)

## 9. Generated Artifacts & Verification
- Model bundle: `artifacts/models/risk_choice_model_v1.joblib` (`1,947,956` bytes, SHA-256 verified)
- Native CatBoost: `artifacts/models/catboost_model.cbm`
- Metadata: `artifacts/metadata/{model_metadata,feature_schema,training_config,best_params,dataset_manifest,environment}.json`
- Reports: `reports/metrics/{model_comparison,cross_validation_results,optimization_trials,test_predictions,test_subgroup_metrics,feature_importance}.csv` + `test_metrics.json` + `explainability_summary.json`
- Plots: `reports/figures/*.png` (7 EDA plots + 4 evaluation plots + SHAP summary + top-20 importance)
- Automated tests: **`21 passed, 0 failed`** in `2.57s`.

## 10. Issues Encountered & Automatically Resolved
- **Actual CSV schema mismatch**: `c13k_selections.csv` uses capitalized `Problem`/`Feedback` and includes `bRate_std` (16 columns, 14,568 rows). Fixed `configs/data.yaml`, `configs/features.yaml`, `src/data/validate.py`, and `src/data/preprocess.py` automatically, and explicitly excluded `bRate_std` as a target-derived leakage column.
- **No git repository**: Workspace is not initialized as Git; skipped git commands without modifying history.

## 11. Next Development Steps
1. Verify commercial licensing of Choices13K before production deployment.
2. Verify official 50-item IPIP-FFM keying from `ipip.ori.org` and populate `personality_scoring.py`.
3. Begin collecting consented first-party **HBD-1** user choices and game events to activate `PersonalizedChoiceModel`.
4. Optionally run a longer resume of `catboost` Optuna tuning (`python run_pipeline.py --resume`) to complete remaining trials beyond the 480s cap.
