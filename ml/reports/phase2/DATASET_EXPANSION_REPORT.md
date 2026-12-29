# HUMAN.EXE Phase 2 — Dataset Expansion Report

## Summary

We evaluated candidate published behavioural risky-choice datasets from official academic and Zenodo repositories for compatibility with the primary **Choices13K** aggregate prediction task.

## Candidate Evaluation

| Dataset | Official Source | License | Commercial Permission | Size / Observations | Compatibility with Choices13K | Action Taken |
|---|---|---|---|---|---|---|
| **Choices13K** (Primary) | https://github.com/jcpeterson/choices13k (`821ae7e88386b508ebb46fae76fac63cb62ec876`) | Not explicitly listed in GitHub metadata | Pending verification | `14,568` rows (`13,006` unique problems) | **Primary training & historical benchmark** | Retained unchanged |
| **CPC18** (Choice Prediction Competition 2018) | https://zenodo.org/records/2571510 (`DOI: 10.5281/zenodo.2571510`), https://cpc-18.com | CC BY 4.0 (Zenodo) | Permissive with attribution | ~694,500 trial-level choices across ~270 unique problems | High structural compatibility (same 2-option lottery format, Block/Feedback/Amb/Corr), **but** small problem count (~270 vs 13,006) & collected in-lab (different population/incentive protocol vs MTurk). Very small exact problem overlap with Choices13K. | Documented as **external benchmark candidate**; NOT blindly merged into v2 training |
| **CPC15** (Choice Prediction Competition 2015) | https://zenodo.org/records/321652 (`DOI: 10.5281/zenodo.321652`) | CC BY 4.0 (Zenodo) | Permissive with attribution | ~330,000 trial-level choices (~150 problems) | **Subset of CPC18** (high overlap with CPC18; merging both would double-count problems). | Excluded to prevent duplication with CPC18 |
| **OpenPsychometrics Big Five** | https://openpsychometrics.org/_rawdata/ | Research / check terms | Unverified | Questionnaire responses only | **Incompatible target** (no risky choice labels). | Not merged |
| **IPIP** | https://ipip.ori.org/ | Public domain | Yes | Scoring keys / item pools only | Questionnaire specification reference only. | Reference only |

## Scientific Decision

- Merging CPC15/CPC18 (~270 unique in-lab problems) into Choices13K (`13,006` unique crowdsourced problems) would add only **~2%** unique scenarios while introducing **lab-vs-MTurk domain shift**, and could confound direct v1-vs-v2 feature/hyperparameter ablation comparisons.
- Therefore, **Phase 2 optimizes exclusively on the verified, deduplicated Choices13K dataset (`14,568` rows / `11,666` dev / `2,902` historical holdout)**, and reserves CPC18 as a documented future external out-of-distribution benchmark.
- No synthetic data or duplicated rows were added to inflate reported dataset size.
