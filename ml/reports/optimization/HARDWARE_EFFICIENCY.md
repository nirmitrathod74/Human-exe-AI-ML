# Hardware & Computational Efficiency Audit (Issue 06)

## Measured Hardware Profile
- **OS**: Windows | **CPU**: `16` logical threads (reserving `2` threads -> `max 12–14`)
- **RAM**: `16.76 GB` total (~`5.4 GB` available under load during Phase 3)
- **GPU**: NVIDIA GeForce RTX 5050 Laptop GPU (`8 GB` VRAM, CUDA 13.3)

## Measured Training & Inference Summary
- **CatBoost**: CPU **`1.23s`** vs GPU **`10.34s`** (CPU is **8.4× faster** on ~11k tabular rows due to kernel launch overhead).
- **XGBoost**: CUDA **`0.28s`** vs CPU **`0.32s`** (CUDA faster and frees CPU).
- **LightGBM**: CPU **`0.07s`** (PyPI wheel lacks `-DUSE_GPU=1`).
- **v2 single-request feature generation**: P50 **`0.372 ms`**, P95 `0.500 ms`, P99 `0.592 ms`.
- **v1 CatBoost warm single request**: P50 **`3.366 ms`**, P95 `3.706 ms`, cold load `19.85 ms`, size `1.858 MB`.
- **v2 CatBoost single**: size **`1.771 MB`**, refit `11.11s`.
- **v3 SLSQP ensemble**: size **`5.288 MB`**, refit `19.72s`.
- **v2 deprecated equal blend (with ExtraTrees)**: `86.755 MB`, P50 `87.06 ms` — discontinue ExtraTrees in deployed ensembles.

## Optimization Recommendations (No Retraining Performed)
1. Drop the **4 exact duplicate features** (`A_p_loss`, `B_p_loss`, `A_moments_undefined`, `B_moments_undefined`) in future v4 schema (`173 -> 169` features, exact zero info loss!).
2. Use **Parquet + `float32`** for future `CPC18` `694,500`-row training tables (~50% RAM savings on 16 GB host!).
3. Keep `CatBoost` on **CPU** for `< 50k` rows; test **GPU** for `CPC18` `694k` rows or `GoEmotions` Transformer fine-tuning on the 8 GB RTX 5050!
4. Never reload joblib models per request; keep single-instance startup loading.
