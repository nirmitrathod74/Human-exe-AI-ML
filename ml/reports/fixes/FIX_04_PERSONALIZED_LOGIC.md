# ML BUG FIX 04 — Personalized Learning Logic Audit and Correction

## Architecture & Actual Production Execution Path
- **Production API path**: `ml/api/main.py` → `get_personalization_service()` → `PersistentPersonalizationService` (`ml/src/db/persistent_engine.py`) → `MLRepository` (`ml/src/db/repository.py`) → PostgreSQL.
- **Shared global model trainer path**: `ml/train_personalized.py` → `PersonalizedChoiceEngineV2.fit_shared_global_model()` (`ml/src/models/personalized_choice_v2.py`).
- **Legacy v1 classes (preserved, not in production API path)**: `PersonalizedChoiceModel` (`ml/src/models/personalized_choice.py`) and `AdaptiveChoiceEngine` (`ml/src/models/adaptive_learning.py`).

## Mathematical Formulas Verified
- `x = m ⊙ (features_B - features_A)` (`m_j = 1` iff both observed; missing distinct from `0`)
- `effective_weights = global_weights + delta`
- `z = effective_weights^T x`
- `P(B) = sigmoid(z) = 1 / (1 + exp(-z))`, `P(A) = 1 - P(B)`
- Symmetry verified: `P(B | A, B) = 1 - P(B | B, A)`; identical options produce `0.5 / 0.5`.
- **Prior-anchored regularization**:
  $$L(\delta) = \sum_i w_i [\text{logaddexp}(0, z_i) - y_i z_i] + \frac{\lambda}{2} \|\delta - \delta_{\text{prior}}\|^2$$
  where $\delta_{\text{prior}} = w_{\text{prior}} - w_{\text{global}}$ when a questionnaire prior exists (else `0`). This prevents both abrupt erasure after 1 choice **and** double-counting `blend * prior + delta`.
- **Exponential recency weighting**: `weight = exp(-ln(2) * age_days / half_life_days)` (age `0` → `1.0`, `1` half-life → `0.5`, `2` half-lives → `0.25`).

## Issues Discovered & Corrections Implemented

| ID | File | Issue | Severity | Fix |
|---|---|---|---|---|
| 4A | `src/models/personalized_choice_v2.py` | `_age_days()` silently clamped future timestamps (negative age) to `0.0` and swallowed invalid/naive timestamps; `half_life_days <= 0` not rejected. | **HIGH** | Added `parse_timezone_aware_iso()` and `compute_recency_weight()` strictly rejecting naive/invalid timestamps, negative ages, and non-positive/non-finite/bool `half_life_days`. |
| 4B | `src/models/personalized_choice_v2.py` & `src/db/persistent_engine.py` | Double-counting bug: `predict()` added `blend_prior * prior + delta` while fitting shrunk `delta` toward `0` ignoring `prior`. | **HIGH** | Switched fitting objective to shrink `delta` toward `prior_adj = prior - global_weights`, and simplified `predict()` to `global_weights + delta` (zero double-counting, smooth transition). |
| 4C | `src/features/preference_features.py` | `normalize_dimension_value()` accepted Python `bool` as numeric `0.0/1.0`; lacked explicit schema version & attribute-direction metadata for the 12 dimensions. | **HIGH** | Rejected `bool` values explicitly; added `FEATURE_SCHEMA_VERSION = "hbd1_v1"` and `DIMENSION_METADATA` separating option attributes (e.g. `risk` uncertainty cost, `time_commitment` time cost) from user preference sign. |
| 4D | `src/db/persistent_engine.py` | `_active_params()` validated `feature_names` but did not reject incompatible `feature_schema_version`. | **MEDIUM** | Added explicit `feature_schema_version` compatibility check raising `ValueError` on mismatch. |
| 4E | `src/models/personalized_choice_v2.py` | `submit_decision()` accepted invalid `actual_choice` strings into `_decisions` and skipped timestamp validation. | **MEDIUM** | Added upfront validation for `actual_choice in ("A", "B", "SKIPPED")` and `parse_timezone_aware_iso(rec.choice_timestamp)`. |

## Modified / Created Files
- Modified: `ml/src/features/preference_features.py`
- Modified: `ml/src/models/personalized_choice_v2.py`
- Modified: `ml/src/db/persistent_engine.py`
- Created: `ml/tests/test_personalized_logic_audit.py`
- Created: `ml/reports/fixes/FIX_04_PERSONALIZED_LOGIC.md`

No training, optimization, live PostgreSQL verification, model artifact modification, or Git commit/push was performed. Fixes 01, 02, 03, and 03.1 remain untouched.

## Verification & Test Results (Strictly Mocked — Zero Fitting)
- `python -m pytest tests/test_personalized_logic_audit.py -v`: **`8 passed, 0 failed`** (`0.39s`).
- `autouse` fixture hard-failed if `scipy.optimize.minimize` ever executed unmocked — **zero real optimizer calls occurred**.
- All 20 requested checks verified via hand-calculated values, fixed weights, and mocks.

## Mathematical Correctness vs Empirical Accuracy
- **Verified**: mathematical formulas, symmetry, bounds, prior-anchoring without double-counting, recency weighting, schema/timezone validation, isolation, consent, idempotency, rollback, and prediction-before-update ordering.
- **NOT claimed**: empirical real-world personalized prediction accuracy (`AWAITING_CONSENTED_USER_DATA`).

## Remaining Limitations & Future Authorized Training
- Real consented first-party HBD-1 user decisions are required to empirically validate personalization, cold-start thresholds, and whether recency decay improves chronological performance.
- `PersistentPersonalizationService` currently does not apply recency weighting by default; enable/tune `half_life_days` only during authorized training on chronological real data.
