# HUMAN.EXE Dataset Expansion Report (Phase 3)

- **CPC18 (`DOI: 10.5281/zenodo.2571510`, `CC-BY-4.0`)** was downloaded in full (`694,500` trials, `926` unique human participants, `270` games, `65.36 MB`, SHA-256 verified).
- Exact parameter-signature deduplication against **Choices13K** identified **`2` overlapping signatures**, which were excluded.
- Filtering to `LotNumA == 1` (structurally compatible with Choices13K's 2-outcome Gamble A) yielded **`1,160` completely non-overlapping external OOD problem × Feedback × block records** across `232` unique games.
- **Zero-shot OOD progression** (trained exclusively on Choices13K):
  - `v1_catboost`: RMSE `0.124988` (`R² = 0.7831`)
  - `v2_catboost`: RMSE `0.124119` (`R² = 0.7861`, `Δ = -0.000869`)
  - **`v3_slsqp`**: RMSE **`0.123900`** (**`R² = 0.7869`**, `Pearson r = 0.90665`, `Δ = -0.001087`)
- **CPC15** (`DOI: 10.5281/zenodo.321652`) was deliberately NOT downloaded because CPC18 is a superset containing CPC15's problems.
