# CPC18 Individual Risky-Choice Model Architecture (Design Only — Not Trained)

## Dataset & Partition (Preserved from Issue 05.1)
- **Data**: `694,500` individual trials, `926` participants (`750` trials each), `270` games (`CC-BY-4.0`).
- **Partition (`CPC18_PARTITION_MANIFEST.csv`, seed `42`, `0` overlap)**: `648` train / `139` val / `139` test participants.
- **Excluded current-trial columns**: `B` (target), `Button`, `Payoff`, `Forgone`, `RT` (48.2% structurally missing + post-decision), `Apay`, `Bpay`, `SubjID`, `GameID`, `Set`.

## Two Separate Evaluation Modes
- **Mode A — Cold-Start Unseen User**: Predict trial $t$ for an unseen participant using ONLY pre-decision gamble/context features (and optionally lagged prior-trial history from the same participant).
- **Mode B — Online Prequential Personalization (Unseen User)**: Freeze global parameters; for each unseen test participant sorted by `(Order, Trial)`, predict choice $t$ **before** revealing outcome $t$, then update personal adjustment $\delta_u$ or lagged history buffer using observed `(choice_t, payoff_t, forgone_t)`.

## Recommended Implementation Order
1. **L2 Logistic Regression baseline** (fast, calibrated probabilities, clean sanity check).
2. **Hierarchical / Mixed-Effects Logistic Regression** ($\beta_{\text{global}} + \delta_u$, directly mirrors HUMAN.EXE's Digital Self math!).
3. **CatBoost / XGBoost (`float32`, CUDA)** with pre-decision distribution features + **lagged** feedback features (`prev_choice`, `prev_payoff`, `prev_forgone`, rolling win rate).
4. **Compact GRU / LSTM** (only if sequential trial dynamics beat GBDT + lagged features on val users — well within 8 GB RTX 5050 VRAM!).
