# HBD-1 Option-Position Bias Report (Issue 05.1)

Source inspected: `ml/data/scenarios/hbd1_scenario_bank_300.json` (300 scenarios, 12 domains × 25).

| Dimension | Mean A | Mean B | Mean (B−A) | Med A | Med B | B > A (%) |
|---|---|---|---|---|---|---|
| `financial_security` | 0.697 | 0.437 | -0.260 | 0.69 | 0.43 | 8.3% |
| `financial_upside` | 0.422 | 0.710 | +0.288 | 0.43 | 0.71 | 91.3% |
| `risk` | 0.283 | 0.635 | +0.352 | 0.28 | 0.64 | 95.3% |
| `independence` | 0.510 | 0.650 | +0.141 | 0.50 | 0.65 | 73.3% |
| `career_growth` | 0.521 | 0.726 | +0.205 | 0.51 | 0.72 | 82.3% |
| `learning_opportunity` | 0.540 | 0.707 | +0.167 | 0.55 | 0.71 | 76.0% |
| `family_alignment` | 0.637 | 0.484 | -0.153 | 0.64 | 0.49 | 23.3% |
| `work_life_balance` | 0.667 | 0.452 | -0.214 | 0.67 | 0.45 | 17.7% |
| `time_commitment` | 0.460 | 0.652 | +0.192 | 0.46 | 0.65 | 79.3% |
| `flexibility` | 0.544 | 0.601 | +0.057 | 0.54 | 0.59 | 58.0% |
| `stability` | 0.719 | 0.398 | -0.321 | 0.72 | 0.40 | 7.7% |
| `personal_interest` | 0.551 | 0.656 | +0.105 | 0.56 | 0.65 | 66.7% |

- **Strict 12-dimension dominance**: `A_dom_B = 0`, `B_dom_A = 0` (0 strictly dominated options).
- **Missing feature coverage**: `0 / 7,200` attribute cells missing.
- **Root cause**: Option A was anchored as the safer/lower-risk choice (`A_risk=0.283` vs `B_risk=0.635`, `A_fin_sec=0.697` vs `B_fin_sec=0.437`) across the bank.
- **Mitigation implemented (without distorting valid feature values)**:
  - Added `ml/src/data/display_order.py` (`assign_display_order()` + `map_displayed_choice_to_canonical()`).
  - Created separate candidate bank `ml/data/scenarios/hbd1_scenario_bank_300_v3_1_candidate.json` preserving original `hbd1_scenario_bank_300.json` and `NEEDS_HUMAN_REVIEW` status with zero fake labels.
