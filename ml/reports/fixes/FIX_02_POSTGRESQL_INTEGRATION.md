# ML BUG FIX 02 — PostgreSQL API Integration and Persistent Personalization

**Status**: **`IMPLEMENTATION_COMPLETE_LIVE_DB_VERIFICATION_PENDING`**

## Original Issue
`ml/api/main.py` initialized `_STATE["personalized_engine"] = PersonalizedChoiceEngineV2()`, storing all consent, preferences, decisions, revisions, model parameters, and versions in process-local Python dictionaries instead of the SQLAlchemy persistent layer (`PersistentPersonalizationService` -> `MLRepository` -> PostgreSQL).

## Root Cause
1. No shared `DatabaseManager`, connection pool, or FastAPI `get_db()` dependency existed in `api/main.py`.
2. Personalized FastAPI endpoints routed directly to in-memory dictionaries.
3. Missing `psycopg[binary]` driver, `python-dotenv`, initial Alembic revision, and `qualname` fields in `alembic.ini`.
4. Decision training checked request-body consent flags instead of enforcing current database consent.

## Files Modified / Created
- **Modified**: `ml/api/main.py` — removed ALL in-memory personalization engine usage; added `create_app(database_url=...)`, shared `DatabaseManager` lifespan + graceful `dispose()`, `get_db()`, `get_personalization_service()`, controlled HTTP `503` on DB unavailable (zero silent in-memory fallback), and ownership checks (`401`/`403`) on all 11 personal routes.
- **Modified**: `ml/api/schemas.py` — added `database_status` field to `HealthResponse`.
- **Modified**: `ml/src/db/models.py` — added `row_version` optimistic concurrency token on `MLUserProfile`, unique constraints on `(uid, version)` for preferences/models/parameters, and `feature_names` / `feature_schema_version` / `global_model_version` / `evidence_count` metadata on `MLPersonalParameter`.
- **Modified**: `ml/src/db/session.py` — added `DatabaseManager`, dialect-aware pooling (`pool_pre_ping=True`, `pool_size=5`, `max_overflow=10`, `pool_timeout=30`, `pool_recycle=1800` for PostgreSQL), `.env` loading via `python-dotenv`, `SELECT 1` health check, and `DatabaseUnavailableError`.
- **Modified**: `ml/src/db/repository.py` — added `IntegrityError` handling for concurrent duplicates/profile creation, `ConcurrencyConflictError`, `record_prediction_event()`, `get_latest_consent()`, `get_model_versions()`, and complete user deletion propagation (`MLPredictionEvent` + `MLFeedback` included).
- **Modified**: `ml/src/db/persistent_engine.py` — full transactional workflow checking current DB consent before reading evidence AND immediately before committing, parameter dimension/finiteness validation, lock-free optimization, optimistic concurrency retries, and prequential prediction event logging.
- **Modified**: `ml/alembic.ini` — fixed missing `qualname` in `[logger_sqlalchemy]` and `[logger_alembic]`.
- **Created**: `ml/alembic/versions/0001_initial_ml_schema.py` — full 12-table initial migration.
- **Modified**: `ml/requirements.txt`, `ml/requirements-lock.txt`, `ml/.env.example`.
- **Modified**: `ml/tests/test_api.py`, `ml/tests/test_phase2.py` (wired isolated temp SQLite test DBs without weakening assertions).
- **Created**: `ml/tests/test_postgres_api_integration.py`.

No changes were made to Issue 01 (`train_personalized.py` / `test_user_holdout.py`), aggregate risk models, AI Agents, frontend, or games.

## API Routes Migrated (All DB-Backed, Zero In-Memory Engine)
- `POST /v1/predict/personalized-choice` (auth + `403` ownership check + pure read)
- `PUT /v1/profile/preferences`
- `GET /v1/consent`
- `PUT /v1/consent`
- `POST /v1/decisions` (idempotent `409`, DB consent enforced)
- `PATCH /v1/decisions/{decision_id}`
- `GET /v1/decisions/history`
- `GET /v1/models/personal/status`
- `GET /v1/models/personal/versions`
- `POST /v1/models/personal/rollback`
- `DELETE /v1/models/personal/data`

Aggregate routes (`/health`, `/v1/models`, `/v1/models/risk-choice/metadata`, `/v1/predict/risk-choice`, `/v1/profile/personality`) remain available even when PostgreSQL is unconfigured/down.

## Environment & Dependencies Installed (`ml/.venv`)
- `sqlalchemy==2.1.10`
- `alembic==1.20.1`
- `psycopg==3.3.11` / `psycopg-binary==3.3.11`
- `python-dotenv==1.2.5`

## Database & Migration Status
- **PostgreSQL Service**: `postgresql-x64-18` is **Running (Automatic)** locally.
- **Credentials / `.env`**: `ml/.env` does **not** exist and `HUMAN_EXE_DATABASE_URL` is **not set** (no passwords guessed or hardcoded).
- **Alembic Verification (Temp SQLite)**:
  - `alembic heads` -> `0001_initial_ml_schema (head)`
  - `alembic upgrade head` -> **PASSED**
  - `alembic current` -> `0001_initial_ml_schema (head)`
- **Live PostgreSQL Validation**: **PENDING** (awaiting developer-configured `HUMAN_EXE_DATABASE_URL` for a dedicated `human_exe_ml` database).

## Automated Test Results
- `python -m pytest tests/test_postgres_api_integration.py -v`: **`8 passed, 1 skipped, 0 failed`** (`2.94s`)
  - Restart recovery across independent app instances: **PASSED**
  - Multi-instance consistency: **PASSED**
  - Concurrent duplicate submission safety (`4` threads -> `1x 200`, `3x 409`): **PASSED**
  - Duplicate, correction, rollback, deletion, isolation, consent revocation, `503` no-fallback, tx rollback: **PASSED**
  - `test_live_postgresql_connectivity_and_health`: **SKIPPED** (no live `HUMAN_EXE_DATABASE_URL`)
- `python -m pytest -v` (full suite incl. Issue 01): **`47 passed, 1 skipped, 0 failed`** (`4.41s`, 1 pre-existing Starlette deprecation warning)

## Remaining Blocker & Developer Action Required
1. Copy `ml/.env.example` to `ml/.env` (gitignored).
2. Create dedicated PostgreSQL database `human_exe_ml` via pgAdmin or `createdb`.
3. Set `HUMAN_EXE_DATABASE_URL=postgresql+psycopg://USERNAME:PASSWORD@localhost:5432/human_exe_ml`.
4. Run `alembic upgrade head` inside `ml/`.
5. Run `python -m pytest tests/test_postgres_api_integration.py -v` to execute `test_live_postgresql_connectivity_and_health` against live PostgreSQL.
