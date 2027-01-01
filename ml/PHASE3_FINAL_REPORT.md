# HUMAN.EXE ML Phase 3 — Final Report

## 1. Benchmark Progression (Identical Rows, Zero Leakage)

| Model | Features | Nested/CV OOF RMSE | Hist. Test RMSE | Hist. Test MAE | Hist. Test R² | CPC18 Zero-Shot OOD RMSE | Size (MB) | Status |
|---|---|---|---|---|---|---|---|---|
| `mean_baseline` | — | `0.222055` | — | — | — | — | — | Baseline |
| `v1_catboost` (preserved) | `F0` (90) | `0.094482` | `0.094562` | `0.074819` | `0.816869` | `0.124988` (`R² 0.7831`) | `1.858` | `TRAINED_AND_VERIFIED` |
| `v2_catboost` (preserved) | `F4` (173) | `0.093440` | `0.094011` | `0.074274` | `0.819000` | `0.124119` (`R² 0.7861`) | `1.771` | `TRAINED_AND_VERIFIED` |
| **`v3_slsqp_nested`** (**new best**) | **`F4` (173)** | **`0.093349`** | **`0.093899`** | **`0.074158`** | **`0.819429`** | **`0.123900` (`R² 0.7869`)** | **`5.288`** | **`TRAINED_AND_VERIFIED`** |

- **Fixed SLSQP weights** (converged `5/5` nested outer folds): `catboost_v2=0.8056`, `lightgbm_v2=0.0786`, `hist_gbr=0.0613`, `xgboost_v2=0.0545`.
- **v3 Historical Test Pearson / Spearman**: `0.905244` / `0.898027` | **Fractional CE**: `0.605491`
- **v3 CPC18 External OOD Pearson / Spearman**: `0.90665` / `0.87755` | **Fractional CE**: `0.56567`

## 2. Corrected 5,000-Rep Paired Grouped Bootstrap (`BOOTSTRAP_COMPARISON.csv`)

| Comparison | Rows / Groups | ΔRMSE (`cand - ref`) | 95% CI | Emp. Freq (`cand < ref`) | Interpretation |
|---|---|---|---|---|---|
| `hist_test: v1_cb vs v2_cb` | `2,902 / 2,599` | `-0.000552` | `[-0.001348, +0.000250]` | `0.9094` | `UNCERTAIN (CI includes 0)` |
| `hist_test: v1_cb vs v2_ens` | `2,902 / 2,599` | `-0.000186` | `[-0.000946, +0.000608]` | `0.6730` | `UNCERTAIN (CI includes 0)` |
| **`hist_test: v1_cb vs v3_slsqp`** | `2,902 / 2,599` | **`-0.000663`** | `[-0.001442, +0.000104]` | **`0.9534`** | `UNCERTAIN (CI includes 0)` |
| `hist_test: v2_cb vs v3_slsqp` | `2,902 / 2,599` | `-0.000112` | `[-0.000262, +0.000037]` | `0.9286` | `UNCERTAIN (CI includes 0)` |
| `cpc18_ood: v1_cb vs v2_cb` | `1,160 / 232` | `-0.000869` | `[-0.003439, +0.001806]` | `0.7320` | `UNCERTAIN (CI includes 0)` |
| **`cpc18_ood: v1_cb vs v3_slsqp`** | `1,160 / 232` | **`-0.001087`** | `[-0.003646, +0.001576]` | **`0.7820`** | `UNCERTAIN (CI includes 0)` |
| `cpc18_ood: v2_cb vs v3_slsqp` | `1,160 / 232` | `-0.000219` | `[-0.000645, +0.000189]` | `0.8408` | `UNCERTAIN (CI includes 0)` |

> Every improvement directionally favours `v3_slsqp` > `v2_cb` > `v1_cb` on **both** internal and completely external human datasets, though individual 95% CIs include `0` and are reported honestly as uncertain.

## 3. Mandatory Phase 3 Defects Fixed
1. **`train_personalized.py`**: Fixed `fit_shared_global_model([])` bug and file-size readiness check; now runs complete 15-step validation, deduplication, training, versioned artifact save/reload, and evaluation.
2. **Database Persistence**: Added `PersistentPersonalizationService` + `alembic.ini` + `alembic/env.py` verified across engine restarts (`test_persistent_service_survives_session_restart_and_rollback`). Live PostgreSQL remains pending credentials + `psycopg` driver.
3. **300-Scenario Bank**: Replaced 6-template 120-scenario bank with **300 genuinely distinct scenarios** across 12 domains (`0` exact dups, `0` near-dups `>= 0.80`, max TF-IDF cosine sim `0.2595`, `NEEDS_HUMAN_REVIEW`).
4. **Official IPIP-50 Scoring Key**: Downloaded & verified all **50 items verbatim** from `https://ipip.ori.org/newBigFive5broadKey.htm` (`configs/ipip_50_verified_key.json`, `VERIFIED_OFFICIAL_IPIP_ORI_ORG`), mathematically tested (0/50/100 + missing threshold).
5. **SLSQP & Strict Nested 5×3 Stacking**: Fixed unscaled objective with analytical gradient (`ftol=1e-12, maxiter=2000`, `5/5` folds converged) and true outer/inner group-aware nesting.
6. **External Dataset Expansion**: Downloaded full **CPC18** (`694,500` choices, `926` humans, `CC BY 4.0`), deduplicated `2` exact overlaps with Choices13K, and ran zero-shot external OOD evaluation.

## 4. Key Experimental Findings
- **Preprocessing (`PREPROCESSING_COMPARISON.csv`)**: `QuantileTransformer(output_distribution='normal')` reduced Ridge OOF RMSE from `0.10987` → **`0.10758`**.
- **Feature Selection (`FEATURE_SELECTION_RESULTS.csv`)**: Top-20 `0.11659` → Top-40 `0.11050` → Top-60 `0.10685` → Top-90 `0.09650` → Top-120 `0.09607` → **All 173 `0.09521`**.
- **Learning Curve (`LEARNING_CURVE.csv`, fixed Fold 0)**: 10% (`~935` rows) `0.10413` → 40% `0.09602` → 60% `0.09396` → 80% `0.09299` → **100% (`9,332` rows) `0.09227` (`R² 0.8286`)**.
- **Algorithm Comparison (`MODEL_COMPARISON_V3.csv`)**: `catboost_v2 0.09344`, `lightgbm_v2 0.09518`, `xgboost_v2 0.09522`, `hist_gbr 0.09526`, `extra_trees 0.09895`, `mlp_compact 0.10666`, `elastic_net 0.10811`, `svr_rbf_sub4k 0.10835`, `knn_k15 0.10979`.

## 5. Exact Artifacts & Test Results
- **Tests**: **`33 passed, 0 failed, 1 warning`** (`2.37s`; `StarletteDeprecationWarning` on `httpx`/`starlette.testclient`).
- **Best v3 Candidate**: `ml/artifacts/candidates/v3/risk_choice_v3_slsqp_ensemble.joblib` (`5.288 MB`, SHA-256 `ee1a5136046a11a39a261f8fcd150a88249259f7ff778e4a1c63ade8a0296bd3`).
- **Preserved v1 & v2**: Untouched in `ml/artifacts/models/` & `ml/artifacts/candidates/v2/` & `ml/backups/v1/`.
- **Git Push**: **None performed** (per Phase 3 instructions).
