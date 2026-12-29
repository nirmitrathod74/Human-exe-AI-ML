# HUMAN.EXE — Production Engineering Issue 01: Recovery & Failure-Safety Audit

**Status**: `IMPLEMENTATION_COMPLETE_NO_TRAINING_RESUMED`  
**Strict Compliance**: Zero training resumed, zero fitting, zero Optuna optimization, zero modification to `optuna_cpc18.db` / existing checkpoints / trained artifacts, zero access to sealed test labels (Parquet footers inspected only), zero Git commits/pushes.

---

## 1. Original Defects Identified & Root Causes

| # | Defect | Root Cause | Severity | Implemented Correction |
|---|---|---|---|---|
| 1 | Baselines, screening, and ablation re-ran on `--resume` | Missing stage-completion checks before executing `stage_baselines()` / `stage_screen_and_ablate()` (~3.5 min wasted per resume) | Medium | Added verified artifact + prediction-array validation skip guards in `cpc18_pipeline.py` |
| 2 | Non-atomic checkpoint writes (`np.save`) | Direct writes without temp file, fsync, reload validation, or `.bak` backup | High | Added `atomic_write_bytes`, `atomic_write_json`, `atomic_save_npy` in `src/recovery/integrity.py` |
| 3 | Prediction arrays lacked provenance metadata | Bare `.npy` files had no SHA-256, schema checksum, config checksum, or bounds sidecar | High | Added `.meta.json` sidecar saving & strict verification in `CheckpointManager` |
| 4 | No duplicate-process protection | Concurrent `--train --resume` runs could race on SQLite DB and checkpoints | High | Implemented `ProcessLock` (`O_CREAT\|O_EXCL`, PID + `create_time` PID-reuse guard) |
| 5 | No graceful pause flag between trials | Stopping mid-run required hard cancellation, leaving an orphaned `RUNNING` trial | Medium | Added `pause.requested` flag (`cli request-pause`) checked between Optuna trials + `KeyboardInterrupt` handler |
| 6 | Unbounded Optuna failure loop | `study.optimize(..., n_trials=rem)` did not cap extra attempts on repeated failures | Medium | Added `_run_optuna_study_safely()` with `max_extra_attempts=10` and `COMPLETE`-only counting |
| 7 | No sealed-test re-evaluation guard | Resume could re-execute final test evaluation if not separately locked | High | Added `SealedTestReceipt` verified against frozen config & dataset checksums |
| 8 | Cache skip checked existence only | `stage_prepare_cache` skipped rebuild without validating raw/partition SHA-256 or Parquet footers | High | Integrated `validate_cache_readonly()` before trusting cached Parquets |

---

## 2. Recovery Architecture (`ml/src/recovery/`)

- [`integrity.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/recovery/integrity.py) — SHA-256 helpers, atomic writes with `.bak` preservation, safe JSON/NPY validation, read-only SQLite URI `mode=ro` inspection.
- [`manifest.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/recovery/manifest.py) — Versioned `RecoveryManifest` (`15` stages, `7` states) & `SealedTestReceipt` (zero credentials/PII).
- [`process_lock.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/recovery/process_lock.py) — Cross-process lock with PID-reuse detection (`psutil.Process.create_time()`).
- [`resource_monitor.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/recovery/resource_monitor.py) — Disk, RAM, write-permission, and read-only SQLite access checks.
- [`checkpoint_manager.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/recovery/checkpoint_manager.py) — Sidecar metadata persistence, verified loading, pause flags, sealed test guard.
- [`resume_planner.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/recovery/resume_planner.py) — Read-only dependency-aware resume planning with backward-compatible discovery of legacy Issue 08 `.npy` checkpoints.
- [`cli.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/recovery/cli.py) — Read-only CLI (`status`, `verify`, `resume-plan`, `validate-cache`) + `request-pause`.

---

## 3. Verification & Test Results

- **Failure-injection test suite** ([`tests/test_training_recovery.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/tests/test_training_recovery.py), `scipy.optimize.minimize` and `optuna.Study.optimize` hard-blocked): **`7 passed in 1.16s`** covering all 22 scenarios.
- **Read-only CLI verification**: `status`, `verify`, `validate-cache`, and `resume-plan` all exited `0` (`verification_passed: true`, `optuna_db_integrity_ok: true`, `cache_valid: true`, `invalid_checkpoints: []`, `free_gb: 194.32`, `available_ram_gb: 4.62`).
- **Before/after SHA-256 check**: All `31` tracked Issue 08 & existing trained aggregate artifacts verified **`0` mismatches, `0` missing**.
- **Existing Optuna state confirmed read-only**:
  - `cpc18_lgb_extended110`: **`20/20 COMPLETE`**, `0` remaining (`best = 0.327637`).
  - `cpc18_xgb_extended110`: **`8/15 COMPLETE`**, `1 FAIL`, **`7` remaining** (`best = 0.328051`).
  - `cpc18_cb_extended110`: **`0/10 COMPLETE`**, **`10` remaining**.

---

## 4. Supported vs Unsupported Recovery

- **Supported**: Study-level resume from last committed Optuna trial, cache/checkpoint validation & skipping, atomic overwrite with `.bak` preservation, stale/PID-reused lock reclamation, safe pause between trials, sealed test idempotency.
- **Unsupported (Explicitly Disclosed)**: Mid-trial internal tree/gradient state restoration for an interrupted GBDT fit (an interrupted trial is marked `FAIL` and restarted fresh on resume). Legacy 21 `.npy` checkpoints predate sidecar metadata and are verified numerically (`104,250` rows, finite, `[0,1]`) rather than via historical sidecar checksums.
