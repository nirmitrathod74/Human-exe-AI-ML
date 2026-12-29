# HUMAN.EXE — ML Issue 06: Model Architecture, Optimization and Evaluation Audit

**Status**: `AUDIT_COMPLETE_ZERO_TRAINING_EXECUTED`  
**Scope**: Static source analysis, saved-prediction metric recalculation, OOF residual analysis, feature diagnostics, leakage review, SLSQP math verification, hardware efficiency review, and design-only architectures for CPC18 and GoEmotions.  
**Strict Compliance**: No model training, no retraining, no estimator fitting, no Optuna trials, no `scipy.optimize.minimize` execution, no scaler/encoder/imputer/PCA fitting, no artifact modifications, no live PostgreSQL operations, no Git commits/pushes.

---

## 1. Verified Benchmark Metrics (Recalculated from Saved Predictions)

All metrics were independently recomputed from persisted prediction CSVs with exact row alignment verified (`0` duplicates, `0` NaN/inf, exact `y_true` match across all 4 historical test files).

### Historical Test Split (`Choices13K`, `2,902` rows, `2,599` scenario groups)

| Model | Artifact Size | Features | RMSE | MAE | MSE | R² | Bias | FCE | Pred Range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `v1_catboost` | `1.858 MB` | `90` (F0) | `0.094562` | `0.074819` | `0.008942` | `0.816869` | `+0.001140` | `0.605853` | `[0.023085, 0.956343]` |
| `v2_catboost` | `1.771 MB` | `173` (F4) | `0.094011` | `0.074274` | `0.008838` | `0.819000` | `+0.001397` | `0.605578` | `[0.033235, 0.968495]` |
| `v2_ensemble` (deprecated equal `[0.25]*4`) | `86.755 MB` | `173` (F4) | `0.094377` | `0.074594` | `0.008907` | `0.817587` | `+0.001145` | `0.605652` | `[0.035075, 0.959879]` |
| `v3_slsqp` (`0.8056 CB + 0.0786 LGB + 0.0613 HistGBR + 0.0545 XGB`) | `5.288 MB` | `173` (F4) | **`0.093899`** | **`0.074158`** | **`0.008817`** | **`0.819429`** | `+0.001314` | **`0.605491`** | `[0.036496, 0.968032]` |

### External Zero-Shot OOD Benchmark (`CPC18`, `1,160` rows, `232` games, `CC-BY-4.0`, 2 exact Choices13K overlaps removed)

| Model | RMSE | MAE | MSE | R² | Bias | FCE |
|---|---:|---:|---:|---:|---:|---:|
| `v1_catboost` | `0.124988` | `0.103861` | `0.015622` | `0.783091` | `+0.017162` | `0.566369` |
| `v2_catboost` | `0.124119` | `0.103492` | `0.015406` | `0.786096` | `+0.015983` | `0.565791` |
| `v3_slsqp` | **`0.123900`** | **`0.103322`** | **`0.015351`** | **`0.786849`** | `+0.016131` | **`0.565673`** |

### Saved Artifact Integrity Check
- `artifacts/models/risk_choice_model_v1.joblib`: `1.858 MB` (SHA-256 `d32f2c724c2855a87cf8aab28aca6d470739c3fab7813d2d8f48b79ef13890ae`)
- `artifacts/models/catboost_model.cbm`: `5.831 MB`
- `artifacts/candidates/v2/risk_choice_catboost_v2_candidate.joblib`: `1.771 MB` (SHA-256 `efef9346732fe0812ec3f180713908b72b1fe2ee734f74f3c8eb269ab417a87`)
- `artifacts/candidates/v2/risk_choice_model_v2_candidate.joblib`: `86.755 MB`
- `artifacts/candidates/v3/risk_choice_v3_slsqp_ensemble.joblib`: `5.288 MB` (SHA-256 `ee1a5136046a11a39a261f8fcd150a88249259f7ff778e4a1c63ade8a0296bd3`)

---

## 2. Key Audit Findings

### Feature Diagnostics (`F4`, `173` features on `11,666` dev rows)
- `0` constant features, `0` NaN/inf, `0` features with `max_abs > 1e6`.
- **4 exact duplicate feature pairs identified** (preserved intact to avoid breaking saved v2/v3 schemas; scheduled for removal in future v4: `173 -> 169`):
  1. `A_p_loss == A_p_neg`
  2. `B_p_loss == B_p_neg`
  3. `A_is_deterministic == A_moments_undefined`
  4. `B_is_deterministic == B_moments_undefined`

### Leakage & Nestedness Disclosure
- **PASS**: Symmetric train/test scenario separation (`0` overlaps), target leakage exclusion (`bRate`, `bRate_std`, `n`), per-fold pipeline fitting, Fix 01 personalized user-holdout evaluation, and Issue 05.1 CPC18 post-decision feature eligibility.
- **PARTIAL / DISCLOSED**: `run_phase3.py` reused `best_params_v2.json` (tuned in Phase 2 Optuna on the same 5-fold GroupKFold dev split). Phase 3's `5×3` stacking is therefore nested for **meta-learner / SLSQP weights only**, NOT for base-learner hyperparameter tuning. F0→F4 group choice also used global 5-fold OOF comparisons.
- **WARNING**: CPC18 aggregate OOD shares participants with the CPC18 individual `70/15/15` split (`605` overlapping participants). It is independent for Choices13K models, **not** for any future model trained on CPC18 individual trials.

### OOF Error Analysis (`11,666` dev rows, `oof_catboost_v2.npz`)
- Overall: `RMSE=0.093440`, `MAE=0.073996`, `R²=0.822854`, `bias=-0.000068`, `FCE=0.604771`.
- Hardest subgroups: `small_ev_gap_Q1` (`n=3,004, RMSE=0.100112, R²=0.660242`), `high_risk_gap_Q4` (`n=2,917, RMSE=0.097643, R²=0.626836`), `no_feedback_0` (`n=1,910, RMSE=0.097401, R²=0.794826`), `ambiguous_1` (`n=2,251, RMSE=0.094705`), `complex_gt2` (`n=5,328, RMSE=0.094699`).
- Easiest subgroups: `large_ev_gap_Q4` (`n=2,923, RMSE=0.088314, R²=0.892632`), `low_risk_gap_Q1` (`n=2,919, RMSE=0.089038, R²=0.902027`).

### Ensemble & Calibration Verdict
- SLSQP gradient formula $\nabla_w L = \frac{2}{N} X^T(Xw - y)$ verified mathematically (without executing `scipy.optimize.minimize`).
- `v3_slsqp` improves over single `v2_catboost` by `-0.000112` RMSE (hist test) and `-0.000219` RMSE (CPC18 OOD) at `5.288 MB`, while deprecated `v2_ensemble` (including ExtraTrees) is `86.755 MB` and worse by `+0.000366`.
- Uncalibrated predictions remain optimal on Choices13K (`ECE=0.003108`). The `+0.016131` CPC18 bias reflects MTurk-vs-lab domain shift.

### Hardware & Efficiency
- Windows host: `16` logical CPU threads (reserve 2), `16.76 GB` RAM (~`5.4 GB` free under load), NVIDIA GeForce RTX 5050 Laptop GPU (`8 GB` VRAM, CUDA 13.3).
- Keep `CatBoost` on CPU for `< 50k` rows (`1.23s` CPU vs `10.34s` GPU measured earlier); use `float32` Parquet and test CUDA for `CPC18` (`694,500` rows) and `GoEmotions` (`fp16` Transformer fine-tuning).

---

## 3. Recommended First Model & Remaining Blockers

- **First Model to Train (when authorized)**: **CPC18 Individual Risky-Choice Prototype** (`694,500` trials, `926` users × `750` trials, `CC-BY-4.0`, `70/15/15` participant split ready, zero missing core fields).
- **Blockers**: Real consented HBD-1 user decisions (`AWAITING_CONSENTED_USER_DATA`), live PostgreSQL credentials (`HUMAN_EXE_DATABASE_URL`), Choices13K commercial licence verification, and GoEmotions Reddit data redistribution verification.

---

## 4. Complete Issue 06 Deliverables

1. [`ml/reports/optimization/MODEL_INVENTORY.csv`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/optimization/MODEL_INVENTORY.csv)
2. [`ml/reports/optimization/FEATURE_AUDIT.csv`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/optimization/FEATURE_AUDIT.csv)
3. [`ml/reports/optimization/ERROR_ANALYSIS.csv`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/optimization/ERROR_ANALYSIS.csv)
4. [`ml/reports/optimization/LEAKAGE_AUDIT.md`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/optimization/LEAKAGE_AUDIT.md)
5. [`ml/reports/optimization/ENSEMBLE_AUDIT.md`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/optimization/ENSEMBLE_AUDIT.md)
6. [`ml/reports/optimization/HARDWARE_EFFICIENCY.md`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/optimization/HARDWARE_EFFICIENCY.md)
7. [`ml/reports/optimization/CPC18_MODEL_DESIGN.md`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/optimization/CPC18_MODEL_DESIGN.md)
8. [`ml/reports/optimization/GOEMOTIONS_MODEL_DESIGN.md`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/optimization/GOEMOTIONS_MODEL_DESIGN.md)
9. [`ml/reports/optimization/FUTURE_TRAINING_PLAN.md`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/optimization/FUTURE_TRAINING_PLAN.md)
10. [`ml/reports/optimization/REMAINING_ISSUES.md`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/optimization/REMAINING_ISSUES.md)
11. [`ml/reports/fixes/FIX_06_MODEL_AUDIT.md`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/fixes/FIX_06_MODEL_AUDIT.md) (this file)
12. [`ml/tests/test_model_optimization_audit.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/tests/test_model_optimization_audit.py)
