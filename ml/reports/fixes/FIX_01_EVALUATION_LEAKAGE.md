# ML BUG FIX 01 — Personalized Model Evaluation Data Leakage

## Original Issue
In `ml/train_personalized.py`, `evaluate_global_model()` loaded previously trained full-dataset global weights from `personalized_global_model_v3.joblib` and scored them directly against all eligible records. When the training and evaluation files were identical, this caused severe in-sample evaluation leakage and inflated metrics.

## Root Cause
1. Evaluation loaded pre-fitted full-dataset parameters instead of performing out-of-fold cross-validation.
2. Records were not grouped or split by `pseudonymous_user_id`.
3. There were no checks for zero user overlap, exact single OOF coverage per record, optimizer convergence per fold, or single-class training folds.

## Files Modified / Created
- **Modified**: `ml/train_personalized.py`
  - Added deterministic ordering in `load_and_validate_decisions()` (`(pseudonymous_user_id, choice_timestamp, decision_id)`).
  - Added `_compute_binary_metrics()` implementing exact Accuracy, Precision, Recall, F1, Brier score, and binary Log Loss.
  - Replaced `evaluate_global_model()` with leak-free `GroupKFold` (`n_splits = min(5, n_unique_users)`) grouped strictly by `pseudonymous_user_id`.
- **Created**: `ml/tests/test_user_holdout.py` (6 focused regression tests using synthetic fixtures only).
- **Created**: `ml/reports/fixes/FIX_01_EVALUATION_LEAKAGE.md`.

No other source modules, risk prediction models, API routes, DB schemas, frontend, or game files were modified.

## Implemented Solution
- **Never loads saved full-dataset artifacts**: `artifact_dir` is ignored during CV; `loaded_saved_artifact` is explicitly `False` (verified with `monkeypatch` blocking `joblib.load`).
- **Fresh model per fold**: Calls `PersonalizedChoiceEngineV2.fit_shared_global_model()` inside each fold using training-fold users only.
- **Explicit zero-overlap check**: Verifies `train_user_ids.intersection(val_user_ids)` is empty per fold and raises `RuntimeError` otherwise.
- **Exact OOF coverage check**: Asserts every eligible record receives exactly one finite OOF prediction.
- **Safe insufficient-data handling**:
  - Returns `AWAITING_REAL_DATA` if `0` eligible records or `< 2` unique eligible users exist.
  - Explicitly detects single-class training folds and returns status `EVALUATED_WITH_SINGLE_CLASS_FOLDS`.
- **Rich metrics**: Pooled OOF, fold-wise metrics, fold mean/std, and per-user macro averages for Accuracy, Precision, Recall, F1, Brier Score, and Log Loss.
- **Artifact safety**: Full-dataset training (`--train-global`) remains completely separate from CV evaluation (`--evaluate`).

## Verification & Test Results
- `python -m pytest tests/test_user_holdout.py -v`: **`6 passed`** (`1.33s`)
  - `test_zero_user_overlap_and_exact_oof_coverage` — PASSED (`user_overlap_count = 0` across all 5 folds)
  - `test_fresh_model_trained_per_fold_and_no_artifact_loaded` — PASSED (`joblib.load` never called; 5 fresh fits verified)
  - `test_single_user_and_empty_datasets_return_awaiting_real_data` — PASSED
  - `test_single_class_training_fold_handled_explicitly` — PASSED
  - `test_duplicates_consent_and_assisted_excluded_before_cv` — PASSED
  - `test_deterministic_evaluation_and_no_artifact_overwrite` — PASSED
- `python -m pytest -v`: **`39 passed, 0 failed`** (`3.55s`, 1 pre-existing Starlette deprecation warning)
- `python train_personalized.py --check-readiness`: `software_readiness = IMPLEMENTED_AND_TESTED`, `data_readiness = AWAITING_REAL_DATA` (`0` eligible real records)
- `python train_personalized.py --evaluate`: `status = AWAITING_REAL_DATA`, `evaluated = false`, `total_user_overlap_count = 0`

## User Overlap Count
- **`0`** across every fold in automated tests and CLI evaluation (`total_user_overlap_count = 0`).

## Remaining Limitations
- Real-world cross-validated performance metrics cannot be reported until real consented multi-user HBD-1 decision records are collected (`AWAITING_REAL_DATA`).
- Within-user chronological personalization evaluation (early vs later choices per user) is a separate future evaluation mode from cross-user global-model `GroupKFold`.
