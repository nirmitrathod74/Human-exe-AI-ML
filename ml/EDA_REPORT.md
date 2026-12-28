# Exploratory Data Analysis Report (Training Split Only)

All EDA statistics and plots were generated strictly from the **training split** after group-aware holdout separation.

## Dataset Summary (Train)
- Rows: 11666
- Target (`bRate`) mean: 0.5175, std: 0.2220, median: 0.5250
- Target min / max: 0.0000 / 1.0000
- Feedback=1 fraction: 0.8363
- Ambiguous (Amb=1) fraction: 0.1930

## Key Statistical Associations (Non-Causal)
- Pearson corr(`ev_diff_symlog`, `bRate`): **0.6448**
- Pearson corr(`std_diff_symlog`, `bRate`): **-0.0731**
- Pearson corr(`p_loss_diff`, `bRate`): **-0.4277**
- B first-order stochastically dominates A (`b_fosd_a==1`): 1148 problems
- A first-order stochastically dominates B (`a_fosd_b==1`): 816 problems

> Note: Correlations describe statistical associations in this aggregate experimental dataset and do not imply causal mechanisms or individual psychological traits.

## Generated Figures
- `reports/figures/eda_target_distribution.png`
- `reports/figures/eda_ev_distributions.png`
- `reports/figures/eda_risk_distributions.png`
- `reports/figures/eda_context_distributions.png`
- `reports/figures/eda_key_relationships.png`
- `reports/figures/eda_correlation_heatmap.png`
- `reports/figures/eda_complexity_vs_brate.png`
