# CPC18 Individual Risky-Choice Evaluation Plan

## Preserved Participant Partition (`CPC18_PARTITION_MANIFEST.csv`, seed `42`, `0` overlap)

| Partition | Participants | Trials | Role |
|---|---:|---:|---|
| `train` | `648` | `486,000` | Model fitting, inner CV, feature/HP selection |
| `val` | `139` | `104,250` | Model selection, early stopping, ablation comparisons |
| `test` | `139` | `104,250` | Final reporting ONLY (never used for tuning) |

> **Critical Independence Note**: Do NOT evaluate a CPC18 individual model against the CPC18 aggregate OOD benchmark — `605` participants overlap.

## Two Evaluation Modes

### Mode A — Cold Start (Unseen Participants, No Adaptation History)
- Uses `CONTEXT_ONLY` (`41` features) on unseen validation/test participants.
- Establishes baseline accuracy from observable gamble structure alone.

### Mode B — Sequential Personalization (Predict Before Update)
- Global model parameters remain **frozen** during validation and test evaluation.
- Per participant, iterate strictly along condition-aware `chrono_step`:
  1. Predict $P(B_t = 1)$ using only context at trial $t$ and history from steps $< t$.
  2. Record prediction and log loss / Brier contribution.
  3. Reveal actual choice $B_t$ (and payoff/forgone **only if** `Feedback_t == 1`).
  4. Update eligible participant history buffer.
- Compare `CONTEXT_ONLY` vs `HISTORY_ONLY` vs `CONTEXT_PLUS_HISTORY` to measure the genuine lift from personal history.

## History-Size Stratification Bins
Evaluate and report metrics separately for:
`0`, `1–5`, `6–10`, `11–25`, `26–50`, `51–100`, `101–250`, `251+` prior eligible observations.

## Secondary Unseen-Scenario Evaluation
Where feasible, stratify validation metrics by whether `GameID` appeared in training games vs unseen scenario families.

## Planned Metrics
`accuracy`, `balanced_accuracy`, `precision`, `recall`, `f1`, `roc_auc`, `log_loss`, `brier_score`, `ece`, `macro_user_accuracy`, `macro_user_log_loss`.
