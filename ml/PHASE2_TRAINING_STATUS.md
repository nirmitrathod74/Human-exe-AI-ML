# HUMAN.EXE ML Phase 2 Training Status

| Timestamp (UTC) | Stage | Status | Details |
|---|---|---|---|
| 2026-12-28T13:05:24.642507+00:00 | `verify_data` | **COMPLETED** | rows=14568, group_overlap=0, prob_dev>1e-3=0 |
| 2026-12-28T13:07:56.745632+00:00 | `features_ablation` | **COMPLETED** | best_level=F4 (173 feats), cb_oof_rmse=0.09411 |
| 2026-12-28T13:31:51.141414+00:00 | `optuna_v2` | **COMPLETED** | cb=0.09344, xgb=0.09522, lgb=0.09518 |
| 2026-12-28T13:31:51.269817+00:00 | `ensemble_calibration` | **COMPLETED** | best=ridge_stacking_nested_cf, oof_rmse=0.09338 |
| 2026-12-28T13:32:59.833900+00:00 | `evaluate_v2` | **COMPLETED** | v1_rmse=0.09456 -> v2_ens_rmse=0.09438 (delta=-0.00019, P(v2<v1)=0.663) |
| 2026-12-28T13:33:10.497987+00:00 | `benchmark` | **COMPLETED** | v1_p50=3.366ms |
