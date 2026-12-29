# CPC18 Individual Risky-Choice Feature Schema (`cpc18_combined_v1.0.0`)

## Ablation Configurations & Exact Feature Counts

| Mode | Context | Temporal History | Cold-Start Flags | Total Features |
|---|---:|---:|---:|---:|
| `CONTEXT_ONLY` | `41` | `0` | `0` | **`41`** |
| `HISTORY_ONLY` | `0` | `48` | `4` | **`52`** |
| `CONTEXT_PLUS_HISTORY` | `41` | `48` | `4` | **`93`** |

## A. Participant-Visible Decision Context (`cpc18_context_v1.0.0`, `41` features)
Built in [`ml/src/features/cpc18_context.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/features/cpc18_context.py) using the verified Erev, Ert, Plonsky, Cohen & Cohen (2017) discrete lottery reconstruction for **both** Option A (`LotNumA > 1` on `105,000` rows!) and Option B:
- **Option A (`13`)**: `a_ev`, `a_var`, `a_std`, `a_p_loss`, `a_p_gain`, `a_entropy`, `a_payoff_min`, `a_payoff_max`, `a_payoff_range`, `a_guaranteed_reward`, `a_is_certain`, `a_n_outcomes`, `a_lot_num`.
- **Option B (`13`)**: `b_ev`, `b_var`, `b_std`, `b_p_loss`, `b_p_gain`, `b_entropy`, `b_payoff_min`, `b_payoff_max`, `b_payoff_range`, `b_guaranteed_reward`, `b_is_certain`, `b_n_outcomes`, `b_lot_num`.
- **Pairwise (`10`)**: `ev_diff`, `risk_diff`, `relative_ev_diff`, `p_gain_diff`, `p_loss_diff`, `dist_overlap`, `b_fosd_a`, `a_fosd_b`, `b_sosd_a`, `a_sosd_b`.
- **Indicators (`5`)**: `amb`, `b_probs_hidden`, `corr`, `ctx_feedback`, `ctx_block`.

**Ambiguity Masking (`Amb == 1`, `104,450` rows)**: All Option B probability-dependent features (`b_ev`, `b_var`, `b_std`, `b_p_loss`, `b_p_gain`, `b_entropy`, `b_guaranteed_reward`, `b_is_certain`) and all `10` pairwise features are masked to `NaN` with `b_probs_hidden = 1.0`. Support/outcome range remains visible.

## B. Temporal & Behavioural History (`cpc18_temporal.py`, `48` features)
- **Positional (`6`)**: `trial_position`, `game_order`, `experimental_block`, `feedback_available`, `chrono_phase`, `chrono_step`.
- **Within-game `(SubjID, GameID)` (`21`)** & **Across-game `(SubjID)` (`21`)**:
  - `prior_trial_count_{scope}`, `prev_choice_b_{scope}`, `prev_feedback_{scope}`, `prev_displayed_payoff_{scope}`, `prev_displayed_forgone_{scope}`, `prev_displayed_loss_{scope}` (all `Feedback == 0` outcomes masked to `NaN` **before** shifting).
  - Expanding shifted: `hist_choice_b_rate_{scope}`, `hist_displayed_payoff_mean_{scope}`, `hist_choice_switch_rate_{scope}`.
  - Rolling shifted (`3, 5, 10, 20`): `roll{w}_choice_b_rate_{scope}`, `roll{w}_displayed_payoff_mean_{scope}`, `roll{w}_choice_switch_rate_{scope}`.

## C. Cold-Start Presence Flags (`4` features)
`has_prior_game_obs`, `has_prior_subj_obs`, `has_prior_game_feedback`, `has_prior_subj_feedback` — explicitly distinguish zero prior history (`NaN`, flag `0.0`) from an observed zero value (`0.0`, flag `1.0`).

## Excluded Columns (Never in Predictive Matrix)
- Current-trial forbidden: `B`, `Button`, `Payoff`, `Forgone`, `RT`, `Apay`, `Bpay`
- Identifiers (audit metadata only): `SubjID`, `GameID`, `Set`
