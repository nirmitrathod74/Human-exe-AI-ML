# HUMAN.EXE Dataset Registry v3

| Dataset | Official Source / DOI | License | Commercial Eligibility | Records / Users | SHA-256 | Download Status | Training Usage |
|---|---|---|---|---|---|---|---|
| **Choices13K** | https://github.com/jcpeterson/choices13k (`821ae7e88386b508ebb46fae76fac63cb62ec876`) | Unspecified in repo metadata | `BLOCKED_PENDING_VERIFICATION` | `14,568` rows (`13,006` unique problems) | CSV `e2194171...` / JSON `c6bdb0ae...` | Downloaded & verified | Primary training & historical holdout |
| **CPC18** | https://doi.org/10.5281/zenodo.2571510 | **`CC-BY-4.0`** | Permissive with attribution | `694,500` trial rows (`926` humans, `270` games; `1,160` compatible non-overlapping OOD rows) | `cb0dab5ca34adebc49f2dfe57f98096ab74468dea5a12a4558ce5c50ef07952d` | Downloaded & verified (`65.36 MB`) | **External zero-shot OOD benchmark ONLY** (2 exact overlapping sigs excluded!) |
| **CPC15** | https://doi.org/10.5281/zenodo.321652 | `CC-BY-4.0` | Permissive with attribution | ~330,000 trials (~150 games) | N/A | Not downloaded (duplicate subset of CPC18) | Excluded to prevent duplication |
| **IPIP Big-Five 50-Item Key** | https://ipip.ori.org/newBigFive5broadKey.htm | Public domain | Yes | 50 items (10 × 5 factors) | Verified HTML stored in `experiments/phase3/` | Downloaded & verified | Deterministic scoring engine (`VERIFIED_OFFICIAL_IPIP_ORI_ORG`) |
| **OpenPsychometrics Big Five** | https://openpsychometrics.org/_rawdata/ | Varies | Unverified | Questionnaire responses | N/A | Reference only | Not joined with risky-choice labels |
| **LongMemEval** | https://github.com/xiaowu0162/LongMemEval | Check repo | Unverified | Memory benchmark | N/A | Reference only | Not downloaded |
| **BLS Time Use Survey** | https://www.bls.gov/tus/data.htm | US Gov public | Verify | Activity taxonomy | N/A | Reference only | Not downloaded |
| **GoEmotions** | https://github.com/google-research/google-research/tree/master/goemotions | Check repo | Verify | Text emotion | N/A | Reference only | Not downloaded |
| **MovieLens 100K** | https://grouplens.org/datasets/movielens/ | Research only | No commercial use without permission | Movie ratings | N/A | Reference only | Not used |
| **HBD-1 Scenario Bank v3** | Original internal (`data/scenarios/hbd1_scenario_bank_300.json`) | First-party | Internal | `300` unlabelled scenarios (12 domains × 25) | N/A | Generated (`0` human labels) | Pending human review & participant collection |
