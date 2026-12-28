# HUMAN.EXE ML Pipeline Training Status

| Timestamp (UTC) | Stage | Status | Details |
|---|---|---|---|
| 2026-12-28T11:47:47.878952+00:00 | `preprocess_features_split` | **DONE** | rows=14568, features=90, train=11666, test=2902, overlap=0 |
| 2026-12-28T11:50:04.870080+00:00 | `train_comparison` | **DONE** | best_default=catboost, cv_rmse=0.09479 |
| 2026-12-28T11:52:00.786281+00:00 | `train_visible_variant` | **DONE** | best=catboost, cv_rmse=0.09500 |
| 2026-12-28T12:12:55.546472+00:00 | `optuna_tuning` | **DONE** | families=['catboost', 'lightgbm', 'xgboost'], total_trials=82 |
| 2026-12-28T12:13:21.586708+00:00 | `final_eval_and_save` | **DONE** | model=catboost, cv_rmse=0.09448, test_rmse=0.09456, test_r2=0.8169 |
