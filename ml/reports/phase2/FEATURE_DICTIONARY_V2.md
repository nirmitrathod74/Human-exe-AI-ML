# HUMAN.EXE Feature Dictionary v2 (Choices13K — 173 Features)

Extends v1 (`FEATURE_DICTIONARY.md`, 90 features) without modifying v1 or duplicating feature names.

## Progressive Ablation Levels

| Level | Features | Added Group |
|---|---|---|
| **F0** | 90 | Original verified v1 distribution, comparison, FOSD, and context features |
| **F1** | 135 | Weighted quantiles (`Q05, Q10, Q25, Q50, Q75, Q90, Q95`), lower-tail Expected Shortfall (`ES05, ES10, ES25` with exact fractional mass), `MAD`, `excess_kurtosis` (`m4/sigma^4 - 3`), normalized entropy `H_norm`, certainty avoidance (`certain_gain`, `certain_loss`, `has_zero`, extreme gain/loss probs, `e_loss_mag`), symmetric relative EV/risk gaps, `median_diff`, `iqr_*`, `es*_diff`, `mad_diff`, `entropy_norm_diff` |
| **F2** | 157 | Exact **Cumulative Prospect Theory** (Tversky & Kahneman 1992 upper-tail weighting for gains, lower-tail weighting for losses) across 4 predefined parameter configs (`tk92`, `mild`, `strong_la`, `linear_pw`) + numerically stable CARA exponential utility (`cara_low`, `cara_med`) and pairwise differences (`cpt_diff_*`, `cpt_diff_symlog_*`, `cara_diff_*`) |
| **F3** | 162 | **Wasserstein-1** distance (`wasserstein_1`, `wasserstein_1_log`), exact discrete **probability-mass overlap** (`prob_overlap`), and **Second-Order Stochastic Dominance** (`b_sosd_a`, `a_sosd_b`) via integrated CDFs |
| **F4** | 173 | Inference-time context/domain interactions: `block_x_feedback`, `amb_x_std_diff`, `amb_x_ev_diff_norm`, `certainty_x_ev_diff`, `mixed_domain_x_std_diff`, `cpt_tk92_x_feedback`, `cpt_tk92_x_amb` |

## Ambiguity & Information Availability
- **Objective view**: Uses exact payoff/probability distributions from `c13k_problems.json`.
- **Participant-visible view** (`choices13k_features_v2_visible.parquet`): For `Amb == 1`, replaces undisclosed Gamble B probabilities with an **explicit uniform prior modelling assumption** and masks `LotShapeB` to `"UNKNOWN_AMB"` so no hidden probability leaks through entropy, variance, quantiles, or CPT utilities.

## Leakage Exclusions
Excluded from all predictive inputs: `bRate`, `bRate_std`, `Problem`/`problem`, `csv_row_index`, `n`, `group_id`, `split`, `cv_fold`.
