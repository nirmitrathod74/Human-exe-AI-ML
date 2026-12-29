# HUMAN.EXE — Production Engineering Issue 02: Code Quality & Architecture Audit (Consolidated)

**Status**: `AUDIT_AND_SAFE_FIXES_COMPLETE_NO_TRAINING_EXECUTED`  
**Scope**: `104` Python modules (`18,553` lines, `589` functions, `75` classes) across `api/`, `src/`, `training/`, `tests/`, `alembic/`, and root ML scripts.  
**Machine-Readable Companions**: [`02_TECHNICAL_DEBT.csv`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/production/02_TECHNICAL_DEBT.csv), [`02_COMPLEXITY_REPORT.csv`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/production/02_COMPLEXITY_REPORT.csv).

---

## 1. Before vs After Code Quality Metrics

| Metric | Before | After | Delta | Notes |
|---|---:|---:|---:|---|
| Ruff total (`E,F,W,B,I`) | `127` | `107` | **`-20`** | Zero blind `--fix` or reformatting |
| `F821` undefined-name | `1` | **`0`** | `-1` | Fixed `Path` import in `src/training/train.py` |
| `B904` raise-without-from | `1` | **`0`** | `-1` | Added `from None` in `src/recovery/process_lock.py` |
| `F841` unused-variable | `5` | **`0`** | `-5` | Cleaned `explain.py`, `cpc18_pipeline.py`, 2 tests |
| `E731` lambda-assignment | `4` | **`0`** | `-4` | Replaced with typed `def predict_fn()` |
| `B007` unused-loop-variable | `1` | **`0`** | `-1` | Renamed `attempt` → `_attempt` |
| `F401` unused-import | `42` | `34` | **`-8`** | Cleaned active `cpc18_pipeline.py`; rest in frozen/test files |
| `B023` function-uses-loop-variable | `15` | (TD-05 fixed in 02.1) | **improved** | `src/db/persistent_engine.py` now `0` `B023` findings |
| `B008` FastAPI `Depends()` defaults | `12` | `12` | `0` | Framework false positives |
| Bare `except:` / `except Exception: pass` | `0` | **`0`** | `0` | Clean |
| Mutable defaults / circular imports / heavy API imports | `0` | **`0`** | `0` | Clean |
| `%20` in Python source code | `0` | **`0`** | `0` | Prior incident was URL-encoded tool-call arg, not code |
| Dev dependencies separated | No | **Yes** | `+1` | Added `ml/requirements-dev.txt` |

---

## 2. Active vs Legacy / Reproducibility File Map

| File | Role | Status | Action |
|---|---|---|---|
| `src/models/personalized_choice_v2.py` | Production personalization math (prior-anchored L2 logistic, recency) | **ACTIVE** | Keep |
| `src/models/personalized_choice.py` | Legacy v1 in-memory engine (used by `adaptive_learning.py` & legacy tests) | **LEGACY_COMPAT** | Deprecate later; preserve compatibility |
| `src/models/adaptive_learning.py` | Thin wrapper around v1 `PersonalizedChoiceModel` | **LEGACY_COMPAT** | Keep until v2 wrapper migration |
| `src/db/persistent_engine.py` | Production PostgreSQL personalization service (`TD-05` fixed in Issue 02.1) | **ACTIVE** | Keep |
| `src/models/roadmap_models.py` | MAD baseline + contracts for capabilities `08–15` | **ACTIVE_CONTRACT** | Keep |
| `src/features/risk_features.py` / `risk_features_v2.py` | Frozen Choices13K F0 (`90`) / F4 (`173`) schemas | **FROZEN_ACTIVE** | Preserve for v1/v2/v3 artifacts |
| `src/features/schema_v4.py` | Versioned deduplicated V4 (`169`) schema | **READY_INACTIVE** | Activate only on authorized v4 retrain |
| `train_personalized.py` / `training/train_personalized.py` | Fix 01 root CLI + Issue 07 unified CLI wrapper | **ACTIVE** | Keep |
| `run_pipeline.py` / `run_phase2.py` / `run_phase3.py` | Historical Phases 1–3 training scripts | **REPRODUCIBILITY** | Keep frozen |
| `training/cpc18_pipeline.py` | Active Issue 08 resumable pipeline (paused safely) | **ACTIVE_PAUSED** | Split after Issue 08 finishes |
| `api/main.py` | Modularized in Issue 03 (`442` → `145` lines; routers extracted) | **ACTIVE** | Keep |

---

## 3. Remaining Code / Architecture Risks
1. **Oversized active module (`MEDIUM`)**: `training/cpc18_pipeline.py` (`1,461` lines) — split after paused Issue 08 finishes.
2. **Structured logging & observability (`MEDIUM`)**: Currently stdlib logging / status markdown (future issue).
3. **Legacy v1 personalization coexistence (`LOW`)**: `personalized_choice.py` & `adaptive_learning.py` retained for backward compatibility.
4. **No `mypy`/`pyright` strict pass yet (`LOW`)**: Add strict typing pass on `api/` and `src/db/` before commercial launch.
5. **Product / launch blockers (unchanged)**: Paused CPC18 Issue 08 run (`7` XGB + `10` CB trials left), dev DB migration & non-superuser role, real consented `HBD-1` user decisions, production `AuthProvider`/Redis rate limiter, Choices13K/GoEmotions licences.
