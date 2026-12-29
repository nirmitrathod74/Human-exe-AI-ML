# HUMAN.EXE — Checkpoint Recovery & Safe Resume Runbook

All inspection commands run from `ml/` using `.venv\Scripts\python.exe` and are **strictly read-only**.

## 1. Inspect Current State (Read-Only, Zero Training)
```powershell
Set-Location "c:\Users\NIrmit\Desktop\Human.exe AI ml\ml"
.\.venv\Scripts\python.exe -m src.recovery.cli status
.\.venv\Scripts\python.exe -m src.recovery.cli verify
.\.venv\Scripts\python.exe -m src.recovery.cli validate-cache
.\.venv\Scripts\python.exe -m src.recovery.cli resume-plan
```

## 2. Gracefully Pause an Active Run
Creates `experiments/issue08/pause.requested`. The running pipeline completes the current trial, saves committed Optuna state, releases `run.lock`, records `PAUSED_SAFELY`, and exits cleanly:
```powershell
.\.venv\Scripts\python.exe -m src.recovery.cli request-pause
```

## 3. Exact Future Resume Command (DO NOT RUN UNTIL AUTHORIZED)
```powershell
Set-Location "c:\Users\NIrmit\Desktop\Human.exe AI ml\ml"
.\.venv\Scripts\python.exe -m training.train_cpc18 --train --resume
```
Expected remaining work from current paused state:
- Skips `DATA_VALIDATION`, `FEATURE_GENERATION`, `CACHE_CREATION` (verified Parquet cache + SHA-256).
- Skips `BASELINES`, `MODEL_SCREENING`, `FEATURE_ABLATION` (verified CSVs + 21 valid prediction arrays).
- Skips `LIGHTGBM_TUNING` (`20/20 COMPLETE`, `0` remaining).
- Resumes `XGBOOST_TUNING` (`8/15 COMPLETE`, `1 FAIL`, **`7` remaining**).
- Runs `CATBOOST_TUNING` (`0/10 COMPLETE`, **`10` remaining**).
- Completes `FINAL_REFIT`, `ENSEMBLE_SELECTION`, `CALIBRATION`, single sealed `FINAL_TEST`, `ARTIFACT_EXPORT`, and `REPORT_GENERATION`.

## 4. Troubleshooting
- **`ProcessLockError`**: Check `experiments/issue08/run.lock` PID before removing anything — the lock automatically reclaims dead or PID-reused locks.
- **`cache_valid: false`**: Do not manually edit `.parquet` files; remove the invalid file and run with `--force` to regenerate cleanly.
- **`optuna_db_integrity_ok: false`**: Inspect a **copy** of `optuna_cpc18.db` before modifying anything. Never edit SQLite tables directly during active runs.
