# HUMAN.EXE — ML Issue 06.1: Pipeline Corrections (Zero Training)

**Status**: `PIPELINE_CORRECTIONS_COMPLETE_ZERO_TRAINING_EXECUTED`  
**Strict Compliance**: No model training, no retraining, no estimator fitting, no optimizer execution (`scipy.optimize.minimize` hard-blocked in all 4 new test suites), no Optuna trials, no trained artifact modifications, no live PostgreSQL operations, no TF-IDF/tokenizer fitting, no pretrained model downloads, no Git commits/pushes.

---

## 1. Corrected Issues & New Modules

| Area | File Created | Purpose | Existing Artifacts / Schemas Modified? |
|---|---|---|---|
| Feature Schema V4 | [`ml/src/features/schema_v4.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/features/schema_v4.py) | Deduplicated versioned `169`-feature schema with SHA-256 checksum & compatibility guards | **No** (V1/V2/V3/F0–F4 untouched; `active_for_production=False`) |
| Strict Nested GroupKFold | [`ml/src/training/nested_cv.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/training/nested_cv.py) | Complete `5×3` nested group-aware evaluation orchestrator forbidding global HP reuse | **No** (architecture only; zero fitting) |
| CPC18 Temporal Pipeline | [`ml/src/features/cpc18_temporal.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/features/cpc18_temporal.py) | Condition-aware chronology + shift-before-roll within-game & across-game history (`48` default features) | **No** (preserves `70/15/15` manifest) |
| GoEmotions Data Loader | [`ml/src/data/goemotions_loader.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/data/goemotions_loader.py) | Deterministic `28`-dim multi-hot loader, NFC normalization, dup/neutral flags, train-only stats | **No** (official TSVs untouched) |

---

## 2. Feature Schema V4 (`173 -> 169`)

- **Version**: `risk_features_v4.0.0` (parent: frozen `F4`, `173` features)
- **Canonical SHA-256 Checksum**: `0e2e3f8b8471a237aa95637286a49e48c773a39dbea846f29b0b9a7e61de026a`
- **Active for Production**: `False` (existing V1/V2/V3 artifacts remain untouched and are explicitly rejected against V4 via `check_artifact_schema_compatibility()`).
- **Removed Mathematically Identical Features (4)** (verified on all `11,666` saved `F4` dev rows + edge-case gambles including deterministic, zero, duplicate-outcome, extreme-magnitude, and tiny-mass distributions):
  1. `A_p_loss` dropped (`== A_p_neg` by definition in `risk_features.py`: both assign `p_neg`)
  2. `B_p_loss` dropped (`== B_p_neg` by definition)
  3. `A_moments_undefined` dropped (`== A_is_deterministic`: `len(x)==1` renormalizes `p=[1.0]` ⇒ `std=0.0 ≤ zero_tol`, so both equal `1.0` iff `std ≤ zero_tol`)
  4. `B_moments_undefined` dropped (`== B_is_deterministic`)
- **Enforced Safeguards**: Deterministic ordering, unique column validation, numeric finiteness check, categorical check (`LotShapeB`), training/inference parity via `compute_pair_features_v4()`, and explicit rejection of incompatible artifact versions, counts, orderings, or checksums.

---

## 3. Strict Nested GroupKFold Architecture (`5×3`, seed `42`)

Implemented in [`ml/src/training/nested_cv.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/training/nested_cv.py) to eliminate the partial-nestedness caveat disclosed in Issue 06:
1. Isolate outer validation groups (`0` group overlap asserted).
2. Select preprocessing exclusively within outer training rows.
3. Select features exclusively inside each inner training fold.
4. Select hyperparameters exclusively via inner CV (`global_hyperparams` raises `NestedCVAuditError` when `forbid_global_hyperparams=True`).
5. Generate inner OOF predictions (strictly outer-train rows).
6. Select non-negative simplex-constrained ensemble weights using inner OOF predictions only.
7. Fit calibration strictly on eligible inner OOF data.
8. Refit selected configuration on outer training data.
9. Predict isolated outer validation groups.
10. Store complete outer OOF predictions plus step-by-step audit trail (`OuterFoldAuditRecord`).

Tested exclusively with deterministic mocks — no estimators fitted.

---

## 4. CPC18 Temporal Feature Pipeline (`48` Default Features)

### Official Condition-Aware Chronology Verified
Cross-checked against [`cpc18_dictionary.pdf`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/data/external/cpc18/cpc18_dictionary.pdf), raw data (`0` duplicate keys across `694,500` rows), and the Erev, Ert, & Plonsky CPC15/CPC18 protocol:
- **`ByProb`** (`524,250` rows, Sets 1–9): All `25` trials of game `Order = k` completed consecutively (`Trial 1..5` no-FB, `6..25` FB). Chronology key: `(SubjID, chrono_phase=0, Order, Trial)`.
- **`ByFB`** (`170,250` rows, Sets 1–5): All `30` games' no-feedback trials (`Feedback == 0`, `Trial 1..5`, `150` trials) completed **before** all `30` games' full-feedback trials (`Feedback == 1`, `Trial 6..25`, `600` trials). Chronology key: `(SubjID, chrono_phase=Feedback, Order, Trial)`. Sorting naively by `(Order, Trial)` would have leaked feedback trials into earlier no-feedback trials.

### Feature Inventory (`6` positional + `21` within-game + `21` across-game = `48`)
- **Pre-decision positional (`6`)**: `trial_position`, `game_order`, `experimental_block`, `feedback_available`, `chrono_phase`, `chrono_step`.
- **Per scope (`game` = `(SubjID, GameID)`, `subj` = `(SubjID)`, resetting at every participant boundary)**:
  - `prior_trial_count_{scope}`, `prev_choice_b_{scope}`, `prev_feedback_{scope}`
  - `prev_displayed_payoff_{scope}`, `prev_displayed_forgone_{scope}`, `prev_displayed_loss_{scope}` (outcomes from `Feedback == 0` trials masked to `NaN` **before** shifting)
  - Expanding shifted averages: `hist_choice_b_rate_{scope}`, `hist_displayed_payoff_mean_{scope}`, `hist_choice_switch_rate_{scope}` (`choice(t-1) != choice(t-2)`)
  - Rolling shifted windows **`3, 5, 10, 20`**: `roll{w}_choice_b_rate_{scope}`, `roll{w}_displayed_payoff_mean_{scope}`, `roll{w}_choice_switch_rate_{scope}`
- **Excluded from predictive matrix**: `B`, `Button`, `Payoff`, `Forgone`, `RT`, `Apay`, `Bpay`, `SubjID`, `GameID`, `Set` (identifiers returned separately in `audit_metadata`).
- **Partition helper**: `filter_by_partition()` enforces zero overlap across `648` train / `139` val / `139` test participants.

---

## 5. GoEmotions Deterministic Multi-Label Loader

Verified on official TSV splits (preserved untouched; zero TF-IDF / tokenizer / pretrained downloads):

| Split | Rows | Multi-Label Rows | `neutral` + Other Emotion | Empty Texts | Cross-Split Norm Duplicates | Clean-Eval Rows |
|---|---:|---:|---:|---:|---:|---:|
| `train.tsv` | `43,410` | `7,102` | `1,396` | `0` | `0` | `43,410` |
| `dev.tsv` | `5,426` | `878` | `174` | `0` | `113` | `5,313` |
| `test.tsv` | `5,427` | `837` | `181` | `0` | `114` | `5,313` |

- Note on minor count delta vs Issue 05.1 `goemotions_clean_eval_manifest.json` (`5,311` / `5,312`): `goemotions_loader.py` applies Unicode `NFC` normalization + punctuation stripping prior to lowercase comparison (`1–2` additional matches normalized identically); official TSV splits remain untouched.
- **Training-only class distribution extremes** (`compute_train_label_frequencies()` rejects non-`train` splits):
  - Most frequent: `neutral` (`14,219`, `32.76%`), `admiration` (`4,130`, `9.51%`), `approval` (`2,939`, `6.77%`), `gratitude` (`2,662`, `6.13%`), `annoyance` (`2,470`, `5.69%`).
  - Rarest: `grief` (`77`, `0.18%`), `pride` (`111`, `0.26%`), `relief` (`153`, `0.35%`), `nervousness` (`164`, `0.38%`), `embarrassment` (`303`, `0.70%`).

---

## 6. Automated Test Results (4 Non-Training Suites Only)

Command executed:
```powershell
Set-Location ml; .\.venv\Scripts\python.exe -m pytest tests/test_feature_schema_v4.py tests/test_nested_evaluation_structure.py tests/test_cpc18_temporal_features.py tests/test_goemotions_loader.py -v
```
Result: **`17 passed in 2.14s`** (`scipy.optimize.minimize` hard-blocked via `autouse` fixture in all four files):
- `tests/test_feature_schema_v4.py`: `5 passed`
- `tests/test_nested_evaluation_structure.py`: `4 passed`
- `tests/test_cpc18_temporal_features.py`: `5 passed`
- `tests/test_goemotions_loader.py`: `3 passed`

---

## 7. Remaining Limitations & Future Training Requirements

- **No performance claims**: Because zero training or evaluation fitting occurred, V4, nested `5×3` CV, CPC18 temporal features, and GoEmotions have **no** new accuracy metrics yet.
- **CPC18 aggregate OOD caveat**: Any future model trained on CPC18 individual trials shares participants with the CPC18 aggregate OOD benchmark; evaluate strictly on the held-out `139`-participant test split.
- **GoEmotions scope**: English Reddit text only; verify dataset-specific redistribution terms before commercial deployment.
- **Training prerequisites**: Explicit authorization to train (starting with the `CC-BY-4.0` CPC18 individual prototype per Issue 06), Choices13K commercial licence verification for aggregate `v4`, live PostgreSQL URL (`HUMAN_EXE_DATABASE_URL`), and real consented `HBD-1` user decisions.
