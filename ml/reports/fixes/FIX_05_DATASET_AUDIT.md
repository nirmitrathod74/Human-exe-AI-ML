# HUMAN.EXE ML ISSUE 05 — Dataset Discovery, Quality & Compatibility Audit

**No model training, fitting, optimization, artifact edits, PostgreSQL checks, or Git pushes were performed.**

## Key Outcomes
1. **Verified existing local datasets**:
   - **Choices13K**: `14,568` rows × `16` cols, `13,006` unique problems, `0` missing, `0` exact duplicates. Commercial license remains `unspecified_in_repo` (`pending_verification`).
   - **CPC18** (`CC-BY-4.0`, Zenodo `2571510`): `694,500` individual trial rows × `30` cols, **`926` unique human participants × exact `750` trials each**, `270` games, `0` exact duplicates. Missing values (`334,500` / `48.16%`) are 100% localized to `RT` (response time).
2. **Newly downloaded dataset**:
   - **GoEmotions** (`Apache-2.0`, commit `b58316bfe718ba898b4a6f332624186b17140061`): `54,263` rows (`train=43,410`, `dev=5,426`, `test=5,427`), `28` emotions, `0` missing, `0` duplicate `comment_id`s (`4.19 MB` total).
3. **Total downloaded raw/external data on disk**: **`69.46 MB`** (`Choices13K 2.74 MB` + `CPC18 62.53 MB` + `GoEmotions 4.19 MB`; `196.37 GB` free).
4. **HBD-1 300-Scenario Bank Audit**: `300/300` unique texts & options, `60` families, `25` per domain across 12 domains, `0` exact duplicates, max TF-IDF cosine sim `0.2595`, `0` fabricated labels. **Catch**: systematic option-order bias (`A_risk=0.283` vs `B_risk=0.635`) — randomize `display_order` during collection!
5. **Licence-restricted / excluded**: OpenPsychometrics BIG5 (`CC-BY-NC-SA`), MovieLens (research-only), CPC15 (subset duplicate of CPC18).

## Generated Reports (11/11 Complete)
- `ml/reports/fixes/FIX_05_DATASET_AUDIT.md`
- `ml/reports/datasets/DATASET_INVENTORY.csv`
- `ml/reports/datasets/DATASET_DOWNLOAD_MANIFEST.json`
- `ml/reports/datasets/DATASET_QUALITY_REPORT.md`
- `ml/reports/datasets/DATASET_COMPATIBILITY.csv`
- `ml/reports/datasets/CROSS_DATASET_OVERLAP.csv`
- `ml/reports/datasets/MISSING_VALUE_REPORT.csv`
- `ml/reports/datasets/OUTLIER_REPORT.csv`
- `ml/reports/datasets/SCENARIO_BANK_AUDIT.md`
- `ml/reports/datasets/MODEL_DATASET_MAPPING.csv`
- `ml/reports/datasets/TRAINING_READINESS.md`
