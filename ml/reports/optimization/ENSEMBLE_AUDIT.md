# Ensemble & Calibration Audit (Issue 06)

## Mathematics Verified (Zero Optimizer Execution)
- Prediction: $P = \sum_i w_i P_i$ with $w_i \ge 0$, $\sum_i w_i = 1$.
- Loss: $L(w) = \frac{1}{N} \sum_j (P_j - y_j)^2$.
- Exact analytical gradient: $\nabla_w L = \frac{2}{N} X^T (Xw - y)$.
- Scaling factor `1e4` resolved Phase 2's premature SLSQP termination (`[0.25]*4` → `5/5` folds converged cleanly in Phase 3).

## Measured Comparison

| Model | Artifact Size | Warm P50 Latency | Hist. Test RMSE | CPC18 OOD RMSE | Δ vs `v2_cb` (Hist / OOD) |
|---|---|---|---|---|---|
| `v2_catboost` (single) | **`1.771 MB`** | **~`3.4 ms`** | `0.094011` | `0.124119` | baseline |
| `v3_slsqp` (`0.806 CB + 0.079 LGB + 0.061 HistGBR + 0.055 XGB`) | `5.288 MB` | ~`12 ms` (est. 4 models) | **`0.093899`** | **`0.123900`** | `-0.000112` / `-0.000219` |
| `v2_ensemble` (deprecated equal blend incl. ExtraTrees) | `86.755 MB` | `87.06 ms` | `0.094377` | N/A | `+0.000366` (worse!) |

## Engineering Verdict
- **Is `v3_slsqp` justified over `v2_catboost`?** Marginally yes for offline/batch accuracy (`-0.000112` hist test, `-0.000219` CPC18 OOD, only `5.29 MB`), **no** if ultra-low latency (`< 5 ms`), single dependency (`catboost` only), or simplest maintenance is preferred.
- **Calibration**: Phase 2 cross-fitted check showed `none` (`RMSE=0.093382, ECE=0.003108`) outperformed linear, logistic, and isotonic recalibration — keep **uncalibrated** for Choices13K.
- **CPC18 Domain Shift Note**: Mean signed bias on CPC18 external OOD is **`+0.016131`** (MTurk vs lab baseline choice rate shift), which is expected under OOD transfer and NOT fixable by Choices13K-only calibration.
