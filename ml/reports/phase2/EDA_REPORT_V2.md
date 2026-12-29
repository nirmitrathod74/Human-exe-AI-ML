# HUMAN.EXE Phase 2 — EDA & Feature Stability Summary (v2)

All Phase 2 EDA, stability checks, and ablation studies were performed strictly on the **development/training split** (`11,666` rows, `10,393` unique scenario groups, `0` overlap with the historical holdout test set).

## Progressive Feature Ablation (5-Fold GroupKFold OOF)

| Level | Features | CatBoost OOF RMSE | CatBoost OOF R² | LightGBM OOF RMSE | LightGBM OOF R² |
|---|---|---|---|---|---|
| `F0` | 90 | `0.094797` | `0.817673` | `0.095317` | `0.815668` |
| `F1` | 135 | `0.094563` | `0.818572` | `0.095490` | `0.814995` |
| `F2` | 157 | `0.094374` | `0.819296` | `0.095163` | `0.816262` |
| `F3` | 162 | `0.094218` | `0.819891` | `0.095067` | `0.816633` |
| **`F4`** | **173** | **`0.094113`** | **`0.820294`** | `0.095405` | `0.815325` |
| `F4_visible_amb_masked` | 173 | `0.094632` | `0.818306` | — | — |

## Key Findings
- Every single added behavioural-economics feature group monotonically improved CatBoost OOF RMSE (`0.09480` → `0.09456` → `0.09437` → `0.09422` → `0.09411`) before any hyperparameter tuning.
- The participant-visible F4 view (`Amb == 1` probabilities masked with explicit uniform prior + `LotShapeB="UNKNOWN_AMB"`) achieved `0.094632` OOF RMSE — beating v1 default CatBoost (`0.09480`) even without hidden probabilities!
- Detailed per-feature stability, missingness, and Pearson correlation with `bRate` are saved in [feature_stability.csv](feature_stability.csv).
