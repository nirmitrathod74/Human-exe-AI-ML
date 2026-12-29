# HUMAN.EXE Personalization & Model Readiness Report (Phase 3)

## Software Fixes Completed
- `train_personalized.py` no longer calls `fit_shared_global_model([])`; it now loads real JSONL/CSV files, validates schema/consent/user/dimensions/timestamps, excludes assisted & skipped records, resolves revisions/duplicates, checks genuine readiness counts (rejects header-only CSVs), trains shared global weights, saves & reloads `.joblib` artifacts, and evaluates binary metrics (`Accuracy, Precision, Recall, F1, Brier, LogLoss`).
- `PersistentPersonalizationService` wires SQLAlchemy persistence directly into decision submission, corrections, rollbacks, consent, preferences, and prediction.
- `hbd1_scenario_bank_300.json`: **300 genuinely distinct original scenarios** across 12 domains (`0` exact duplicates, `0` near-duplicates `>= 0.80`, max TF-IDF cosine similarity `0.2595`, `0` fabricated human labels, `NEEDS_HUMAN_REVIEW`).

## Model Inventory & Status

| Model / Capability | Status | Notes |
|---|---|---|
| Aggregate Risky Choice `v1` (`catboost`, 90 feats) | `TRAINED_AND_VERIFIED` | Preserved champion (`0.094562` hist test RMSE, `0.12499` CPC18 OOD RMSE) |
| Aggregate Risky Choice `v2` (`catboost`, 173 feats) | `TRAINED_AND_VERIFIED` | Challenger (`0.094011` hist test RMSE, `0.12412` CPC18 OOD RMSE) |
| Aggregate Risky Choice `v3` (strict nested SLSQP ensemble) | `RUNNING_OR_PENDING` | Updated after `run_phase3.py --all` finishes |
| IPIP-50 Big Five Scoring (`configs/ipip_50_verified_key.json`) | `IMPLEMENTED_AND_TESTED` | Officially verified from `ipip.ori.org/newBigFive5broadKey.htm` (`VERIFIED_OFFICIAL_IPIP_ORI_ORG`) |
| Personalized Choice Engine v2 + `train_personalized.py` | `AWAITING_REAL_DATA` | Software `IMPLEMENTED_AND_TESTED`; no real consented HBD-1 user decisions yet |
| PostgreSQL Live Migration | `BLOCKED_BY_PERMISSION` | Awaiting `HUMAN_EXE_DATABASE_URL` + `psycopg` driver |
| Memory Ranking / Task Completion / Goal / Productivity / Recommendation / Satisfaction / Regret / Next Action | `AWAITING_REAL_DATA` | Contracts & readiness checks implemented |
| Behavioural Anomaly Detection (MAD robust Z-score) | `IMPLEMENTED_AND_TESTED` | Descriptive baseline ready (`ZERO_MAD` safe) |
