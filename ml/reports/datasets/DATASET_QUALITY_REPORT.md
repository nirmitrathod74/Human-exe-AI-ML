# HUMAN.EXE Dataset Quality Report (Issue 05)

## 1. Choices13K (`ml/data/raw/choices13k/`)
- **Rows / Columns**: `14,568` × `16` (`13,006` unique problems; `n` per problem: min `15`, median `16.0`, mean `16.67`, max `33`).
- **Missing values**: **`0`** (`0.00%`).
- **Exact duplicate rows**: **`0`** (`0.00%`).
- **Target (`bRate`)**: `[0.0, 1.0]`, mean `0.5186`.
- **CSV ↔ JSON alignment**: `14,568 / 14,568` valid; `0` probability deviations > `1e-6`.
- **Outliers**: Detailed IQR, Z-score (`|z| > 3`), and modified Z-score (`|z_rob| > 3.5`) counts in [OUTLIER_REPORT.csv](OUTLIER_REPORT.csv). Extreme monetary payoffs are retained as legitimate behavioural signals.

## 2. CPC18 (`ml/data/external/cpc18/all_cpc18_raw_data.csv`, `CC-BY-4.0`)
- **Rows / Columns**: `694,500` individual trial rows × `30` columns.
- **Unique participants (`SubjID`)**: **`926`**, EVERY participant completed **exact `750` trials** (`min=750, median=750, mean=750, max=750`).
- **Unique games (`GameID`)**: **`270`** (`235` with `LotNumA==1`, `35` with `LotNumA>1`).
- **Missing values**: `334,500` total (`48.16%`), **100% localized to `RT` (response time)**. All core fields (`SubjID`, `GameID`, `B`, `Ha`, `La`, `Hb`, `Lb`, `Feedback`, `Amb`, `Payoff`, `Forgone`) have **`0` missing values**.
- **Exact duplicate rows**: **`0`** (`0.00%`).
- **Class balance (`B`)**: `0` (Gamble A): `52.26%`, `1` (Gamble B): `47.74%`.
- **Individual-level usability**: **YES** — `CPC18` is suitable for a **separate** individual repeated-choice risky-decision benchmark (`SEPARATE_MODEL_REQUIRED`), while keeping the `1,160` non-overlapping `LotNumA==1` aggregate conditions reserved strictly as our external OOD benchmark.

## 3. GoEmotions (`ml/data/external/goemotions/`, `Apache-2.0`) — Newly Downloaded
- **Splits**: `train=43,410`, `dev=5,426`, `test=5,427` (**`54,263` total rows**, `28` emotion labels).
- **Missing values**: **`0`** (`0.00%`).
- **Duplicate `comment_id`s**: **`0`** (duplicate text: train `183` / `0.42%`, dev `3`, test `6`).
- **Note**: Licensed under `Apache-2.0` (commercial eligible with attribution). Text emotion must never be used for clinical/psychological diagnosis.

## 4. HBD-1 Scenario Bank v3
- See [SCENARIO_BANK_AUDIT.md](SCENARIO_BANK_AUDIT.md).
