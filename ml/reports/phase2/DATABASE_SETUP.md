# HUMAN.EXE ML — PostgreSQL Persistence Setup

## Detected Environment
- Windows service `postgresql-x64-18` is **Running**.
- No database credentials were provided or hardcoded, so live PostgreSQL table creation was **not** executed against an unknown database.
- Full SQLAlchemy ORM schema, transactional repository layer, and idempotency/consent/deletion logic were verified via isolated SQLite integration tests (`test_sqlalchemy_sqlite_persistence_and_restart_survival`).

## Schema Tables (`src/db/models.py`)
1. `ml_user_profiles` — pseudonymous user profile + active model version pointer + cold-start state
2. `ml_preference_versions` — versioned questionnaire preference priors
3. `ml_consent_records` — append-only consent history (4 independent flags)
4. `ml_decisions` — unique `(pseudonymous_user_id, decision_id)` idempotency constraint
5. `ml_decision_revisions` — correction audit trail
6. `ml_prediction_events` — prediction-before-update records
7. `ml_model_versions` — immutable personal model snapshots with `active_decision_ids`
8. `ml_personal_parameters` — serialized per-user `delta_weights`
9. `ml_training_runs` — personal/shared training run logs
10. `ml_training_evidence` — evidence membership per training run
11. `ml_feedback` — optional post-decision satisfaction/regret ratings
12. `ml_audit_events` — privacy/consent/deletion audit trail

## Activation Instructions
1. Copy `ml/.env.example` to `ml/.env` (gitignored).
2. Set `HUMAN_EXE_DATABASE_URL=postgresql+psycopg://USER:PASSWORD@localhost:5432/human_exe_ml`.
3. Create the dedicated database `human_exe_ml` (never run destructive migrations against unrelated production DBs).
4. Run:
   ```powershell
   .\.venv\Scripts\python.exe -c "from src.db.session import get_database_url, build_engine_and_session, init_schema; e, _ = build_engine_and_session(get_database_url()); init_schema(e); print('Schema initialized')"
   ```
5. Validation status against live PostgreSQL: **PENDING_LIVE_DB_CREDENTIALS**.
