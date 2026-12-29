# HUMAN.EXE — ISSUE 05.1 Dataset Partition Integrity & Bias Correction

**No model training, fitting, Optuna optimization, artifact edits, PostgreSQL checks, or Git commits/pushes were performed.**

## Key Verified Corrections
1. **CPC18 Partition Audit (`CPC18_PARTITION_MANIFEST.csv`, `CPC18_PARTITION_INTEGRITY.json`)**:
   - Independently verified **exact** counts: `694,500` trials, `926` participants (`750` each), `270` games.
   - Aggregate OOD benchmark: `1,160` conditions, `232` games, **`580,250`** underlying trials (`926` participants).
   - Remaining non-OOD: **`114,250`** trials, **`38`** games, **`605`** participants (**ALL `605` also appear in OOD!**).
   - Created deterministic `70/15/15` participant-level partition (`seed=42`): `648 / 139 / 139` participants (`0` overlap). Explicitly documented that the aggregate OOD benchmark is **NOT** independent for any model trained on CPC18 individual trials.
2. **CPC18 Feature Eligibility (`CPC18_FEATURE_ELIGIBILITY.csv`)**: Classified all `30` columns; excluded `B` (target), `Button`, `Payoff`, `Forgone`, `RT`, `Apay`, `Bpay`, `SubjID`, `GameID`, `Set`.
3. **CPC18 RT Structural Missingness (`CPC18_RT_MISSINGNESS.md`)**: Proven **`100%` structural** by experimental wave (`Sets 1–5`: `100%` missing; `Sets 6–9`: `0%` missing; `0` partial participants). `RT` excluded from baseline schema; all `694,500` valid decisions preserved.
4. **HBD-1 Option-Position Bias (`HBD1_POSITION_BIAS_REPORT.md`)**: Audited all `12` dimensions (`A_risk=0.283` vs `B_risk=0.635`, `0` strictly dominated options). Added `ml/src/data/display_order.py` (50/50 deterministic randomization + canonical choice reconstruction) and separate `ml/data/scenarios/hbd1_scenario_bank_300_v3_1_candidate.json` (original preserved untouched, `NEEDS_HUMAN_REVIEW`).
5. **GoEmotions Integrity & Leakage (`GOEMOTIONS_LEAKAGE_REPORT.md`)**: `0` empty texts, `0` invalid labels, `0` duplicate `comment_id`s, **`16.4% / 16.2% / 15.4%` multi-label**. Caught cross-split normalized-text overlaps: `train↔dev = 98` (`41` exact), `train↔test = 92` (`32` exact), `dev↔test = 25` (`10` exact). Saved clean-eval ID manifest without altering original TSVs.

## All 8 Required Outputs Generated
- `ml/reports/fixes/FIX_05_1_DATASET_CORRECTIONS.md`
- `ml/reports/datasets/CPC18_PARTITION_MANIFEST.csv`
- `ml/reports/datasets/CPC18_FEATURE_ELIGIBILITY.csv`
- `ml/reports/datasets/CPC18_RT_MISSINGNESS.md`
- `ml/reports/datasets/CPC18_PARTITION_INTEGRITY.json`
- `ml/reports/datasets/HBD1_POSITION_BIAS_REPORT.md`
- `ml/reports/datasets/GOEMOTIONS_LEAKAGE_REPORT.md`
- `ml/reports/datasets/DATASET_READINESS_UPDATED.md`
