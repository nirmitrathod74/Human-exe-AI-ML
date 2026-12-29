# HUMAN.EXE Leakage Audit (Issue 06)

| Check | Status | Details |
|---|---|---|
| Train / test scenario separation (`Choices13K`) | **PASS** | `0` overlapping symmetric pair fingerprints (`A/B == B/A`) and `0` overlapping `Problem` IDs |
| Target leakage (`bRate`, `bRate_std`, `n`) | **PASS** | Strictly excluded from all v1, v2, and v3 feature lists |
| Preprocessing fit isolation | **PASS** | All imputers/scalers/encoders live inside sklearn `Pipeline` fitted per fold |
| Base-model hyperparameter selection nesting (Phase 3) | **PARTIAL / DISCLOSED** | **CRITICAL TRANSPARENCY NOTE**: `run_phase3.py` reused `best_params_v2.json` (tuned via Optuna in Phase 2 on the same 5-fold GroupKFold train split). Thus Phase 3's `5×3` stacking is nested for **meta-learner / SLSQP weights ONLY**, NOT for base-learner hyperparameter tuning. |
| Feature selection / ablation nesting | **PARTIAL** | F0→F4 group choice (`F4`) was picked by comparing global 5-fold OOF on dev split; slight selection optimism possible (~`0.0001–0.0003`). |
| CPC18 external OOD independence | **PASS (for Choices13K models)** | `2` exact overlapping signatures removed; `0` Choices13K rows in CPC18. **WARNING**: CPC18 aggregate OOD shares participants with the CPC18 individual `70/15/15` split and is NOT independent for any future model trained on CPC18 individual trials. |
| Personalized model evaluation (`train_personalized.py`) | **PASS (Fix 01)** | Strict user-independent `GroupKFold`, zero artifact loading, zero user overlap. |
| GoEmotions cross-split duplicates (`Issue 05.1`) | **FLAGGED** | `98` / `92` / `25` normalized text overlaps across official splits; clean ID eval manifest saved. |
| CPC18 current-trial post-decision leakage (`Issue 05.1`) | **PASS (Schema)** | `B, Button, Payoff, Forgone, RT, Apay, Bpay, SubjID, GameID, Set` marked ineligible. |
