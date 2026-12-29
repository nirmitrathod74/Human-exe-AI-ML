# HUMAN.EXE Database Integration Report (Phase 3)

## Implemented Persistence Components
- **ORM Schema**: `ml/src/db/models.py` (12 tables: `ml_user_profiles`, `ml_preference_versions`, `ml_consent_records`, `ml_decisions`, `ml_decision_revisions`, `ml_prediction_events`, `ml_model_versions`, `ml_personal_parameters`, `ml_training_runs`, `ml_training_evidence`, `ml_feedback`, `ml_audit_events`).
- **Repository**: `ml/src/db/repository.py` (UUID keys, unique `(pseudonymous_user_id, decision_id)` idempotency constraint, audit events, user deletion).
- **Persistent Service Adapter**: `ml/src/db/persistent_engine.py` (`PersistentPersonalizationService`) — replaces in-memory dictionaries as the persistent source of truth for consent, preferences, decisions, revisions, parameters, model versions, and rollbacks.
- **Alembic Config**: `ml/alembic.ini` + `ml/alembic/env.py` reading `HUMAN_EXE_DATABASE_URL` strictly from environment.

## Verification Status
- **Isolated SQLite Restart & Multi-Worker Test**: **PASSED** (`test_persistent_service_survives_session_restart_and_rollback` — verified state survives engine recreation, duplicates blocked, rollback restores active evidence set, cross-user isolation enforced).
- **Live PostgreSQL 18 Validation**: **`PENDING_LIVE_DB_CREDENTIALS`** (`postgresql-x64-18` service is running locally, and `psycopg`/`psycopg2` driver is not yet installed in `.venv`). We did NOT connect to or modify any unrelated existing database.
