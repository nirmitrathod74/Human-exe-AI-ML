# HUMAN.EXE Dataset Registry

## Primary Training Dataset

| Dataset | Official Source | Pinned Commit / Version | Files | Rows / Scope | Licensing Status |
|---|---|---|---|---|---|
| **Choices13K** | https://github.com/jcpeterson/choices13k | `821ae7e88386b508ebb46fae76fac63cb62ec876` (branch `main`) | `c13k_selections.csv`, `c13k_problems.json`, `README.md` | 14,568 rows covering 13,006 risky choice problems (aggregate choice rate `bRate`) | `RESEARCH_INTERNAL_PROTOTYPE_PENDING_VERIFICATION` (explicit commercial license not listed in GitHub repo metadata; verify before commercial deployment or redistribution) |

> Raw dataset files are kept strictly local under `data/raw/choices13k/` and are gitignored. Never publish or redistribute raw data.

## Secondary Reference Resources (Schema & Scoring Only)

| Resource | URL | Intended Use | Status |
|---|---|---|---|
| **OpenPsychometrics Raw Data** | https://openpsychometrics.org/_rawdata/ | Reference for Big Five questionnaire schemas and item distributions | Reference only — not joined with Choices13K; verify usage terms before any internal download |
| **IPIP Official Site** | https://ipip.ori.org/ | Public-domain personality item scales & documentation | Reference only |
| **IPIP Big Five 5-Broad Key** | https://ipip.ori.org/newBigFive5broadKey.htm | Official item keying verification for `personality_scoring.py` | Reference only — key verification flagged `PENDING_OFFICIAL_KEY_VERIFICATION` |

## Reference-Only Resources (Not Downloaded)

| Resource | URL | Relevance | Notes |
|---|---|---|---|
| **LongMemEval** | https://github.com/xiaowu0162/LongMemEval | Long-term conversational memory evaluation architecture | Reference only; not downloaded |
| **BLS Time Use Survey** | https://www.bls.gov/tus/data.htm | Activity taxonomy reference for HBD-1 | Reference only; not downloaded |
| **MovieLens 100K** | https://grouplens.org/datasets/movielens/100k/ | Recommendation pipeline prototyping reference | Reference only; do NOT use for commercial training without explicit permission |
| **GoEmotions** | https://github.com/google-research/google-research/tree/master/goemotions | Emotion/communication taxonomy reference | Reference only; not downloaded |

## First-Party Dataset Schema

| Dataset | Status | Schema Location |
|---|---|---|
| **HBD-1 (HUMAN.EXE Behavioural Dataset)** | Schemas & empty templates created (`AWAITING_CONSENTED_USER_DATA`) | `data/schemas/hbd1_*.schema.json`, `data/schemas/hbd1_*_template.csv` |

Never combine unrelated public datasets by row index or join unrelated individuals across datasets.
