# HUMAN.EXE ML Phase 2 — Final Report

## 1. Champion (v1) vs Challenger (v2) Summary

| Model | Features | CV / OOF RMSE | Hist. Test RMSE | Hist. Test MAE | Hist. Test R² | Pearson r | Spearman r | Size (MB) |
|---|---|---|---|---|---|---|---|---|
| `v1_catboost_champion` (preserved) | `F0` (90) | `0.094482` | `0.094562` | `0.074819` | `0.816869` | `0.903824` | `0.896814` | `1.858` |
| **`v2_catboost_single`** (**best candidate**) | **`F4` (173)** | **`0.093440`** | **`0.094011`** | **`0.074274`** | **`0.819000`** | **`0.905008`** | **`0.897875`** | **`1.771`** |
| `v2_ridge_stacking_nested_cf` | `F4` (173) | **`0.093382`** | — | — | — | — | — | — |
| `v2_ensemble_candidate` (equal-weight SLSQP note*) | `F4` (173) | `0.094142` | `0.094377` | `0.074594` | `0.817587` | `0.904251` | `0.896972` | `86.755` |

> *Note: SLSQP stopped at uniform `[0.25]*4` due to small MSE gradient scale. `risk_choice_catboost_v2_candidate.joblib` is the recommended v2 candidate (faster, 49× smaller, better OOF and historical test RMSE). Original v1 remains **active and untouched** in `ml/artifacts/models/` and `ml/backups/v1/`.

## 2. Paired Grouped Bootstrap (2,000 Repetitions: `v2_catboost_single` vs `v1`)
- **ΔRMSE (`v2 - v1`)**: **`-0.000552`** (**-0.58%** relative error reduction over v1; **-57.66%** vs mean baseline `0.222055`)
- **95% CI on ΔRMSE**: `[-0.001349, +0.000219]`
- **95% CI on v2 Test RMSE**: `[0.091435, 0.096518]`
- **Empirical `P(RMSE_v2 < RMSE_v1)`**: **`91.55%`**

## 3. Dataset & Expansion Status
- **Primary dataset**: Choices13K (`14,568` rows, `11,666` train / `2,902` historical test, `0` group overlap, `0` problem overlap, `0` probability deviations > `1e-6`).
- **Additional datasets merged**: **None** (CPC18 documented as CC BY 4.0 external OOD benchmark candidate; CPC15 excluded as duplicate subset of CPC18). See [reports/phase2/DATASET_EXPANSION_REPORT.md](reports/phase2/DATASET_EXPANSION_REPORT.md).

## 4. Feature Ablation (5-Fold GroupKFold OOF, Default CatBoost)
- `F0` (90 v1 feats): `0.094797`
- `F1` (135 feats, + quantiles/ES/excess kurtosis/`H_norm`/MAD/certainty): `0.094563`
- `F2` (157 feats, + exact CPT & CARA utility): `0.094374`
- `F3` (162 feats, + Wasserstein-1/overlap/SOSD): `0.094218`
- **`F4` (173 feats, + context/domain interactions)**: **`0.094113`**
- `F4_visible_amb_masked` (173 feats, explicit uniform prior on `Amb==1`): `0.094632`

## 5. Optuna v2 Tuning Trials (Fingerprinted SQLite `experiments/phase2/optuna_v2.db`)

| Model | Device | Total | Complete | Pruned | Failed | Best OOF RMSE |
|---|---|---|---|---|---|---|
| `catboost` | CPU (8.4× faster than GPU) | `13` | `10` | `3` | `0` | **`0.093440`** |
| `lightgbm` | CPU (GPU build unavailable) | `25` | `14` | `11` | `0` | `0.095177` |
| `xgboost` | CUDA (RTX 5050 Laptop GPU) | `25` | `15` | `10` | `0` | `0.095224` |

## 6. Calibration Comparison (Cross-Fitted)
- `none`: RMSE `0.093382`, ECE `0.003108` (**retained**)
- `linear_recalibration`: RMSE `0.093428`, ECE `0.003088`
- `logistic_recalibration`: RMSE `0.093430`, ECE `0.002961`
- `isotonic_regression`: RMSE `0.093620`, ECE `0.001010`

## 7. Inference Latency Benchmarks
- `v2` single-request feature generation: P50 **`0.372 ms`**, P95 **`0.500 ms`**, P99 **`0.592 ms`**
- `v1_catboost` warm single request: P50 **`3.366 ms`**, P95 **`3.706 ms`**, P99 **`4.469 ms`**, cold load `19.85 ms`
- `v2_ensemble_candidate` warm single request: P50 `87.063 ms`, cold load `1177.72 ms`, size `86.755 MB`

## 8. Personalization, Persistence, API & Tests
- Fixed **all 7 audit bugs** (`A6–A12`): `decision_id` idempotency, superseding corrections, consistent rollback (restoring both `active_version` and active evidence set), side-effect-free prediction endpoint, fail-closed auth dependency (`401`), SQLAlchemy 12-table ORM + repository.
- Generated **120 unlabelled original HBD-1 scenarios** (`data/scenarios/hbd1_scenario_bank_120.json`, `NEEDS_HUMAN_REVIEW`).
- Implemented **9 roadmap capability contracts** (`src/models/roadmap_models.py`) including MAD-based `compute_robust_z_score`.
- Personality scoring v2 adds `normalized_0_100` and strict item ID validation (`PENDING_OFFICIAL_KEY_VERIFICATION`).
- PostgreSQL 18 Windows service detected running; live DB migration is `PENDING_LIVE_DB_CREDENTIALS` (isolated SQLite persistence tests pass).
- Automated tests: **`28 passed, 0 failed, 1 warning`** (`4.14s`; `StarletteDeprecationWarning` on `httpx`/`starlette.testclient`).

## 9. Exact Artifacts & Commands
- **v1 Champion (preserved)**: `ml/artifacts/models/risk_choice_model_v1.joblib` (backup: `ml/backups/v1/`)
- **v2 Best Single Candidate**: `ml/artifacts/candidates/v2/risk_choice_catboost_v2_candidate.joblib` (`1.771 MB`, SHA-256 `efef9346732fe0812ec3f180713908b72b1fe2ee734f74f3c8eb269ab417a87`)
- **Resume Phase 2**: `Set-Location ml; .\.venv\Scripts\python.exe run_phase2.py --resume`
- **Inference CLI**: `Set-Location ml; .\.venv\Scripts\python.exe predict.py --example`
- **Personalization Readiness**: `Set-Location ml; .\.venv\Scripts\python.exe train_personalized.py --check-readiness`
- **Git Push**: **NOT pushed** (per strict Phase 2 instructions).
