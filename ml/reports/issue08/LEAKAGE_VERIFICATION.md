# CPC18 Leakage Verification (Issue 08)

| Check | Result | Detail |
|---|---|---|
| Dataset SHA-256 verified | **PASS** | `cb0dab5ca34adebc49f2dfe57f98096ab74468dea5a12a4558ce5c50ef07952d` |
| Participant partition overlap (`train/val/test`) | **PASS** | `0 / 0 / 0` (`648 / 139 / 139`) |
| RT excluded from inputs | **PASS** | Structurally missing `48.16%`; never used |
| Current-trial forbidden cols excluded | **PASS** | `B, Button, Payoff, Forgone, RT, Apay, Bpay` |
| Direct IDs excluded from predictors | **PASS** | `SubjID, GameID, Set` (audit only) |
| Future-outcome perturbation test (train users) | **PASS** | Bit-for-bit identical earlier feature vectors |
| Current-target perturbation test (train users) | **PASS** | Bit-for-bit identical current trial feature vector |
| ByProb / ByFB chronology verified | **PASS** | `ByFB`: `chrono_phase=Feedback` before `Order, Trial` |
| Ambiguous Option B probability masking | **PASS** | `Amb==1` (`104,450` rows) -> hidden features `NaN` |
| Hidden feedback outcome masking | **PASS** | `Feedback==0` masked to `NaN` BEFORE shifting |
| Test partition sealed during development | **PASS** | Loaded once after champion freeze |
