# HUMAN.EXE ML Issue 06 — Remaining Issues

1. **4 exact duplicate features in F4 (`173 -> 169`)**: `A_p_loss==A_p_neg`, `B_p_loss==B_p_neg`, `A_is_deterministic==A_moments_undefined`, `B_is_deterministic==B_moments_undefined` (kept intact to avoid breaking saved v2/v3 schemas; remove in v4).
2. **Phase 3 nestedness caveat**: Base-learner hyperparameters came from Phase 2 Optuna on the same 5-fold dev split; future v4 tuning should run full inner-loop HPO.
3. **Hardest Choices13K subgroups**: `small_ev_gap_Q1` (`RMSE=0.1001`) and `high_risk_gap_Q4` (`RMSE=0.0976`) show highest irreducible variance / behavioural heterogeneity.
4. **CPC18 domain shift bias**: `+0.0161` positive bias on zero-shot transfer (MTurk vs lab baseline).
5. **External blockers**: Choices13K commercial licence verification, GoEmotions Reddit data terms check, live PostgreSQL credentials, and real consented HBD-1 user decisions.
