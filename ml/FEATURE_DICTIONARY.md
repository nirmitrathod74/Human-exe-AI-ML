# HUMAN.EXE Feature Dictionary (Choices13K Aggregate Risky Choice)

All distribution features are computed **after consolidating identical payoff outcomes** (summing probabilities of identical rounded payoffs, dropping outcomes with zero probability mass). For deterministic gambles (variance = 0), skewness and kurtosis are set to `0.0` with `*_moments_undefined = 1.0`.

## Per-Gamble Features (computed for both `A_` and `B_`)

| Feature | Formula / Definition | Units | Assumptions / Notes |
|---|---|---|---|
| `{G}_ev` | $\sum_i p_i x_i$ | Payoff | Exact discrete expected value |
| `{G}_var` | $\sum_i p_i (x_i - EV)^2$ | Payoff² | Clamped $\ge 0$ for floating-point safety |
| `{G}_std` | $\sqrt{Var}$ | Payoff | Standard deviation of payoff |
| `{G}_min` | $\min_i x_i$ | Payoff | Worst possible payoff |
| `{G}_max` | $\max_i x_i$ | Payoff | Best possible payoff |
| `{G}_range` | $\max - \min$ | Payoff | Support width |
| `{G}_p_pos` | $\sum_{x_i > 0} p_i$ | Prob [0,1] | Probability of strictly positive payoff |
| `{G}_p_neg` | $\sum_{x_i < 0} p_i$ | Prob [0,1] | Probability of strictly negative payoff |
| `{G}_p_zero` | $\sum_{x_i = 0} p_i$ | Prob [0,1] | Probability of zero payoff |
| `{G}_exp_pos` | $\sum_{x_i > 0} p_i x_i$ | Payoff | Expected positive payoff contribution |
| `{G}_exp_neg` | $\sum_{x_i < 0} p_i x_i$ | Payoff | Expected negative payoff contribution |
| `{G}_n_outcomes` | $|\{x_i : p_i > 0\}|$ | Count | Distinct positive-probability outcomes |
| `{G}_entropy` | $-\sum_i p_i \ln(p_i)$ | Nats | Shannon entropy (0 for deterministic) |
| `{G}_skewness` | $\sum_i p_i ((x_i - EV)/std)^3$ | Unitless | `0.0` if deterministic |
| `{G}_kurtosis` | $\sum_i p_i ((x_i - EV)/std)^4$ | Unitless | `0.0` if deterministic |
| `{G}_moments_undefined` | $1$ if $std = 0$ else $0$ | Binary | Flags deterministic gambles |
| `{G}_p_best` | $p$ of $\max x_i$ | Prob [0,1] | Probability of highest payoff |
| `{G}_p_worst` | $p$ of $\min x_i$ | Prob [0,1] | Probability of lowest payoff |
| `{G}_downside_risk` | $\sqrt{\sum_i p_i \min(x_i, 0)^2}$ | Payoff | Root lower partial moment relative to 0 |
| `{G}_upside_potential` | $\sqrt{\sum_i p_i \max(x_i, 0)^2}$ | Payoff | Root upper partial moment relative to 0 |
| `{G}_p_loss` | Same as `{G}_p_neg` | Prob [0,1] | Explicit alias for loss probability |
| `{G}_exp_abs` | $\sum_i p_i |x_i|$ | Payoff | Expected payoff magnitude |
| `{G}_is_deterministic` | $1$ if single outcome or $std=0$ | Binary | Certain option indicator |
| `{G}_is_mixed` | $1$ if both gains and losses possible | Binary | Mixed-domain indicator |
| `{G}_all_non_neg` | $1$ if $\min x_i \ge 0$ | Binary | Pure-gain domain indicator |
| `{G}_all_non_pos` | $1$ if $\max x_i \le 0$ | Binary | Pure-loss domain indicator |

## Pairwise Comparison Features

| Feature | Definition |
|---|---|
| `ev_diff`, `ev_diff_norm`, `ev_diff_symlog` | $EV_B - EV_A$, scale-normalized, and $\text{sign}(\Delta)\ln(1+|\Delta|)$ |
| `var_diff`, `std_diff`, `std_diff_symlog` | Risk differences ($B - A$) |
| `min_diff`, `max_diff`, `range_diff` | Support boundary differences ($B - A$) |
| `p_loss_diff`, `p_gain_diff`, `p_best_diff`, `p_worst_diff` | Probability differences ($B - A$) |
| `entropy_diff`, `n_outcomes_diff` | Complexity differences ($B - A$) |
| `downside_diff`, `upside_diff`, `exp_pos_diff`, `exp_neg_diff` | Domain-asymmetric payoff differences |
| `skew_diff`, `kurt_diff` | Higher moment differences ($B - A$) |
| `abs_ev_gap`, `abs_risk_gap` | $|EV_B - EV_A|$ and $|std_B - std_A|$ |
| `risk_return_tradeoff` | $(EV_B - EV_A) / (|std_B - std_A| + 1)$ |
| `equal_ev` | $1$ if $|EV_B - EV_A| \le 10^{-6}$ |
| `b_fosd_a`, `a_fosd_b` | Exact First-Order Stochastic Dominance indicators on union support |
| `det_vs_risky` | $+1$ if A safe/B risky, $-1$ if B safe/A risky, $0$ otherwise |

## Experimental Context & Interactions

- `Feedback`, `Amb`, `Block`, `LotNumB`, `LotShapeB` (one-hot encoded), `Corr`
- Interactions: `ev_diff_x_feedback`, `std_diff_x_feedback`, `p_loss_diff_x_feedback`, `ev_diff_x_amb`

## Explicitly Excluded Columns (Leakage Prevention)

- `bRate` (target)
- `bRate_std` (target-derived aggregate statistic)
- `Problem` / `problem` (ID)
- `csv_row_index` (row index)
- `n` (participant count; excluded as default predictive feature)
- `group_id`, `split`, `cv_fold` (split metadata)
