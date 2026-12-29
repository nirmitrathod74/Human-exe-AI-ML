# HUMAN.EXE Phase 3 — Remaining Blockers

| # | Blocker | Status | Required Action |
|---|---|---|---|
| 1 | No real consented first-party HBD-1 decisions | `AWAITING_REAL_DATA` | Human-review `hbd1_scenario_bank_300.json` and begin consented participant collection |
| 2 | Live PostgreSQL credentials & `psycopg` driver | `BLOCKED_BY_PERMISSION` | Install `psycopg[binary]` in `.venv`, set `HUMAN_EXE_DATABASE_URL`, run Alembic/init_schema on dedicated `human_exe_ml` DB |
| 3 | Choices13K explicit commercial license | `BLOCKED_BY_LICENCE` | Verify commercial permission with Choices13K authors before commercial deployment |
| 4 | Statistical significance at α=0.05 on single improvements | Honest uncertainty | CIs narrowly include 0 (`v3_slsqp` vs `v1_cb`: `[-0.001442, +0.000104]`, emp. freq `95.34%`); collect larger independent external benchmark if higher power is needed |
