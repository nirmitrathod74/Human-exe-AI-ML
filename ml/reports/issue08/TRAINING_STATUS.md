# HUMAN.EXE — Issue 08 CPC18 Training Status

| Timestamp (UTC) | Stage | Status | Details |
|---|---|---|---|
| 2026-12-28T16:56:32+00:00 | `pipeline` | **START** | threads=12, ram_avail=3.94GB |
| 2026-12-28T16:56:34+00:00 | `prepare_cache` | **RUNNING** | building context + temporal + extended features |
| 2026-12-28T16:57:02+00:00 | `pipeline` | **START** | threads=12, ram_avail=3.91GB |
| 2026-12-28T16:57:04+00:00 | `prepare_cache` | **RUNNING** | building context + temporal + extended features |
| 2026-12-28T16:57:19+00:00 | `prepare_cache` | **COMPLETED** | 694500 rows cached in 17.34s; context=41, hist=52, ext=17 |
| 2026-12-28T16:57:20+00:00 | `baselines` | **COMPLETED** | best=b5a_smoothed_hist_game_a1b1 macro_ll=0.44390 |
| 2026-12-28T16:57:38+00:00 | `screen` | **DONE** | logreg_l2_C0.01: macro_ll=0.40857, acc=0.8154, auc=0.8972 (9.8s) |
| 2026-12-28T16:58:00+00:00 | `screen` | **DONE** | logreg_l2_C1.0: macro_ll=0.40859, acc=0.8153, auc=0.8972 (11.3s) |
| 2026-12-28T16:58:14+00:00 | `screen` | **DONE** | logreg_l2_C10.0: macro_ll=0.40859, acc=0.8153, auc=0.8972 (12.9s) |
| 2026-12-28T16:58:17+00:00 | `screen` | **DONE** | logreg_l2_context41: macro_ll=0.57289, acc=0.6874, auc=0.7610 (3.0s) |
| 2026-12-28T16:58:21+00:00 | `screen` | **DONE** | logreg_l2_history52: macro_ll=0.42740, acc=0.8026, auc=0.8902 (4.1s) |
| 2026-12-28T16:58:35+00:00 | `screen` | **DONE** | hierarchical_logreg_seq: macro_ll=0.76923, acc=0.7883, auc=0.8420 (13.9s) |
| 2026-12-28T16:59:25+00:00 | `screen` | **DONE** | catboost_init_core93: macro_ll=0.35030, acc=0.8357, auc=0.9227 (50.4s) |
| 2026-12-28T16:59:53+00:00 | `screen` | **DONE** | xgboost_init_core93: macro_ll=0.35114, acc=0.8347, auc=0.9221 (27.7s) |
| 2026-12-28T17:00:06+00:00 | `screen` | **DONE** | lightgbm_init_core93: macro_ll=0.35102, acc=0.8348, auc=0.9223 (12.3s) |
| 2026-12-28T17:00:09+00:00 | `ablation` | **DONE** | A_CONTEXT_ONLY (41f): macro_ll=0.53540, auc=0.7926 (2.6s) |
| 2026-12-28T17:00:15+00:00 | `ablation` | **DONE** | B_HISTORY_ONLY (52f): macro_ll=0.36689, auc=0.9150 (6.5s) |
| 2026-12-28T17:00:27+00:00 | `ablation` | **DONE** | C_CONTEXT_PLUS_HISTORY (93f): macro_ll=0.35102, auc=0.9223 (12.0s) |
| 2026-12-28T17:00:33+00:00 | `ablation` | **DONE** | D_CONTEXT_PLUS_WITHIN_GAME (70f): macro_ll=0.40957, auc=0.8932 (5.4s) |
| 2026-12-28T17:00:44+00:00 | `ablation` | **DONE** | E_CONTEXT_PLUS_CROSS_GAME (70f): macro_ll=0.35177, auc=0.9218 (10.5s) |
| 2026-12-28T17:00:56+00:00 | `ablation` | **DONE** | F_CONTEXT_PLUS_HIST_NO_PREV_CHOICE (91f): macro_ll=0.35474, auc=0.9203 (12.4s) |
| 2026-12-28T17:01:03+00:00 | `ablation` | **DONE** | G_CONTEXT_PLUS_HIST_NO_ROLLING (69f): macro_ll=0.37937, auc=0.9093 (6.2s) |
| 2026-12-28T17:01:20+00:00 | `ablation` | **DONE** | H_CONTEXT_PLUS_HISTORY_EXTENDED (110f): macro_ll=0.34843, auc=0.9235 (17.1s) |
| 2026-12-28T17:01:20+00:00 | `optuna` | **START** | selected feature_set=extended110 (110 cols; core=0.35102, ext=0.34843) |
| 2026-12-28T17:18:00+00:00 | `optuna_lgb` | **COMPLETED** | trials=20 best_cv_macro_ll=0.32764 |
| 2026-12-28T17:28:53+00:00 | `optuna_xgb` | **PAUSED_SAFELY** | lgb=20/20 complete (0.32764), xgb=8/15 complete (0.32805), 1 interrupted trial marked FAIL; DB integrity=ok |
