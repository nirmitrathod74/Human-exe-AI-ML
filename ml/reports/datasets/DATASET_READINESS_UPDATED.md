# HUMAN.EXE Dataset Readiness Updated (Issue 05.1)

| Dataset | Role | Partition Status | Leakage / Bias Controls | Commercial Status |
|---|---|---|---|---|
| **Choices13K** | Primary aggregate risky choice | Preserved v1/v2/v3 group split (`11,666 / 2,902`, `0` overlap) | `bRate_std` & `n` excluded | `BLOCKED_PENDING_VERIFICATION` |
| **CPC18 (Aggregate OOD)** | External zero-shot OOD benchmark (`1,160` conditions, `232` games, `580,250` underlying trials) | Unchanged | `2` exact Choices13K overlaps excluded; **shares participants with CPC18 individual split!** | `CC-BY-4.0` (with attribution) |
| **CPC18 (Individual Research)** | Future separate individual risky-choice model (`694,500` trials, `926` participants) | Deterministic `70/15/15` (`648 / 139 / 139`, seed `42`, `0` participant overlap) | `B, Button, Payoff, Forgone, RT, Apay, Bpay, SubjID, GameID, Set` excluded as current-trial features | `CC-BY-4.0` (with attribution) |
| **GoEmotions** | Separate optional multi-label text emotion model (`54,263` rows, `28` emotions) | Original official splits preserved + clean eval manifest (`goemotions_clean_eval_manifest.json`) | Cross-split normalized-text overlaps documented (`98 / 92 / 25`); multi-label only | Repo code `Apache-2.0`; verify Reddit dataset-specific redistribution terms |
| **HBD-1 Scenario Bank v3.1** | First-party collection bank (`300` unlabelled scenarios) | Separate candidate file (`hbd1_scenario_bank_300_v3_1_candidate.json`) | Randomized `display_order` contract (`src/data/display_order.py`) | First-party (`NEEDS_HUMAN_REVIEW`, `0` human labels) |
| **IPIP-50 Scoring Key** | Deterministic Big Five scoring | N/A (not an ML training dataset) | Verified `50/50` vs `ipip.ori.org` | Public domain |
| **OpenPsychometrics / MovieLens** | Excluded | Not downloaded | — | Restricted (`CC-BY-NC-SA` / research-only) |

> **No model training is authorized in Issue 05.1.**
