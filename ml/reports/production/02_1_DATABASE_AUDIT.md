# HUMAN.EXE — Production Engineering Issue 02.1: Live PostgreSQL Audit (Consolidated)

**Status**: `LIVE_POSTGRESQL_VERIFIED_DEV_DB_MIGRATION_PENDING`  
**Strict Compliance**: Zero credentials printed, zero modifications to developer DB (`human_exe_ml` remains untouched), zero training resumed, zero fitting/Optuna calls (optimizer mocked), zero artifact/checkpoint edits, zero Git commits/pushes.  
**Machine-Readable Companion**: [`02_1_DATABASE_TEST_MATRIX.csv`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/production/02_1_DATABASE_TEST_MATRIX.csv).

---

## 1. Environment Configuration (Redacted)
- `ml/.env` exists: **`True`**
- Git tracking: **NOT tracked** — ignored by `ml/.gitignore:11:.env`
- `HUMAN_EXE_DATABASE_URL`: present & non-empty in `.env`, dialect/driver **`postgresql+psycopg`**, local host port `5432`, database **`human_exe_ml`**, username & password present (`override=False` preserves OS env precedence over `.env`).

## 2. Live PostgreSQL Connectivity (via Actual `DatabaseManager`)
- `DatabaseManager.health_check()`: **`True` (`connected:postgresql`)**
- `SELECT 1`: **`1`**
- Server version: **`PostgreSQL 18.4 on x86_64-windows`**
- `DatabaseManager.dispose()`: **`OK`**
- **Role privilege finding (`HIGH` for production)**: Current dev role has `CREATEDB=True` and **`SUPERUSER=True`**. Production deployments MUST use a least-privilege non-superuser application role.

## 3. Alembic Migration & Schema Status
- Expected Alembic head: **`0001_initial_ml_schema (head)`**
- Actual `human_exe_ml` developer DB: **EMPTY (`0` tables, `alembic_version` table missing)** — all **`12`** ORM tables are pending migration (developer DB intentionally **not** modified).
- Isolated disposable PostgreSQL DB (`human_exe_ml_test_disposable_*`): `alembic upgrade head` succeeded cleanly, verified **100% parity** with `Base.metadata` (all `12` tables, columns, nullability, and `row_version`), then dropped cleanly (`Leftover disposable DBs: []`).

## 4. Database Hardening Changes Implemented
1. **PostgreSQL connection timeout** ([`src/db/session.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/db/session.py)): Added configurable `connect_timeout` (`HUMAN_EXE_DB_CONNECT_TIMEOUT`, default `10s`) for PostgreSQL/`psycopg` connections.
2. **Credential-safe `__repr__`** ([`src/db/session.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/db/session.py)): Returns only `backend` and `configured` status — never URLs, hosts, usernames, or passwords.
3. **Resolved `TD-05` (`B023` closure)** ([`src/db/persistent_engine.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/db/persistent_engine.py)): Extracted pure top-level `_build_personal_objective(X, y, global_weights, prior_adjustment, l2_penalty)` preserving the exact prior-anchored regularized logistic objective, gradient, feature order, transaction semantics, optimistic concurrency (`row_version`), and predict-before-update ordering (`ruff check src/db/persistent_engine.py --select B023` → `All checks passed!`, gradient vs central FD `atol=1e-7`).
4. **Real PostgreSQL integration suite** ([`tests/test_postgresql_hardening.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/tests/test_postgresql_hardening.py)): Provisions and tears down an isolated disposable PostgreSQL DB and leaves zero stray DBs.
5. **Tech debt tracker updated**: Marked `TD-05` as **`FIXED`** in [`02_TECHNICAL_DEBT.csv`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/reports/production/02_TECHNICAL_DEBT.csv).

## 5. Real PostgreSQL vs SQLite Test Distinction
- **Real PostgreSQL 18.4 (disposable DB, optimizer mocked)**: **`4/4` passed** (`alembic_schema_parity`, `full_lifecycle_isolation_and_restart`, `rollback_and_pool_exhaustion`, `concurrent_submissions`).
- **Pure math / redaction (no DB)**: **`2/2` passed** (`td05_pure_objective_math_and_gradient_equivalence`, `redaction_and_pool_settings`).
- **SQLite / API regression**: **`13/13` passed** (`test_api_security.py` `5/5`, `test_postgres_api_integration.py` `8/8` non-live; `live_postgresql` deselected during batch to keep developer DB untouched).

## 6. Remaining Database Blockers
1. **Developer DB (`human_exe_ml`) not yet migrated**: Currently `0` tables, no `alembic_version` — requires authorized `alembic upgrade head`.
2. **PostgreSQL role is `SUPERUSER` in local dev (`HIGH` for production)**: Provision a least-privilege application role (no `SUPERUSER`, no `CREATEDB`).
3. **Production DB connection TLS**: Enforce `sslmode=require` (or `verify-full`) for non-local PostgreSQL connections.
4. **Alembic `path_separator` deprecation warning**: Minor non-blocking warning in `alembic.ini`.
5. **Unchanged global blockers**: Paused CPC18 Issue 08 training (`7` XGBoost + `10` CatBoost remaining), real consented `HBD-1` user decisions (`0` rows), production `AuthProvider`/Redis rate limiter, Choices13K/GoEmotions data licences.
