# HBD-1 300-Scenario Bank Audit (`hbd1_scenario_bank_300.json`)

- **Total scenarios**: `300`
- **Unique normalized descriptions**: **`300 / 300`** (`0` exact duplicates)
- **Unique Option A texts**: **`300 / 300`**
- **Unique Option B texts**: **`300 / 300`**
- **Scenario families**: **`60`** (5 scenarios per family)
- **Domain balance**: **`25` scenarios in every one of the 12 domains** (perfect balance)
- **Near-duplicates (`TF-IDF cosine >= 0.80`)**: **`0`** (max pairwise similarity: `0.2595`)
- **Feature range**: `[0.05, 0.98]` (all bounded within `[0, 1]`, `0` missing)
- **Human review status**: `100%` marked `NEEDS_HUMAN_REVIEW`
- **Fabricated human labels**: **`0`** (`contains_human_labels: false`)

## Important Audit Finding — Option Ordering Bias
- Mean `Option A` `financial_security`: **`0.697`** vs `Option B`: **`0.437`**
- Mean `Option A` `risk`: **`0.283`** vs `Option B`: **`0.635`**
- `Option A` is systematically configured as the safer/lower-risk option in the anchor definitions.
- **Required Collection Control**: Production HBD-1 collection **MUST** randomize `display_order` (`A_FIRST` / `B_FIRST` with 50/50 probability) while preserving canonical option IDs so position bias is decoupled from risk preference.
