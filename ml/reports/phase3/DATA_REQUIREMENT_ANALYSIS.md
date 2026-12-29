# Data Requirement Analysis (Learning Curve)

- 10% (`~934` rows) Val RMSE: **`0.10413`**
- 60% (`~5614` rows) Val RMSE: **`0.09396`**
- 80% (`~7447` rows) Val RMSE: **`0.09299`**
- 100% (`~9332` rows) Val RMSE: **`0.09226`**
- Delta from 80% -> 100%: **`-0.00073`** RMSE

## Interpretation
Validation RMSE is still gently decreasing at 100% of available Choices13K training groups, suggesting additional **compatible, deduplicated, independent risky-choice problems** could yield modest incremental gains. However, human aggregate `bRate` also contains irreducible sampling noise (each problem averages ~15–20 participants), so reaching RMSE <= 0.090 purely via sample size on Choices13K is not guaranteed.
