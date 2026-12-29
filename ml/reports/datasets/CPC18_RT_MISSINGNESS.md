# CPC18 Response Time (`RT`) Missingness Analysis (Issue 05.1)

## Summary
- Total trials: `694,500`
- Missing `RT` trials: **`334,500`** (**`48.1641%`**)
- Non-missing `RT` trials: **`360,000`** (`51.8359%`)

## Conclusion: **100% Structural Missingness (By Experimental Set / Wave)**

| Dimension | Finding |
|---|---|
| **By `Set`** | Sets `1–5` (`334,500` trials): **`100.00%` missing RT**. Sets `6–9` (`360,000` trials): **`0.00%` missing RT**. |
| **By `Condition`** | `ByFB` (`170,250` trials): **`100.00%` missing RT**. `ByProb` (`524,250` trials): **`31.33%` missing RT**. |
| **By `Participant`** | **`446` participants** have `100%` missing RT; **`480` participants** have `0%` missing RT; **`0` participants** have partial missing RT. |
| **By `Location`** | `Rehovot`: `47.83%` missing; `Technion`: `48.50%` missing (nearly uniform across labs). |
| **By `block`** | Exactly `48.16%` missing across every block (`1..5`). |
| **By `Trial`** | Exactly `48.2%` missing across every trial (`1..25`). |

## Required Modelling Rule
- **Do NOT impute `RT`** with mean, median, KNN, or regression — missingness is a deterministic experimental-wave property, and current-trial `RT` is **post-decision leakage** anyway.
- **Preserve all `694,500` valid decision records** including those with missing `RT`.
- Future baseline feature schema **excludes `RT`** (`CPC18_FEATURE_ELIGIBILITY.csv`).
