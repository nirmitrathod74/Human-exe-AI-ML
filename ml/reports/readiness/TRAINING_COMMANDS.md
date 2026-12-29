# HUMAN.EXE Training Entry-Point Commands (DO NOT RUN `--train` WITHOUT AUTHORIZATION)

All commands are run from `ml/` using `.venv\Scripts\python.exe`. Default invocation and `--dry-run` / `--check-readiness` never train, fit, optimize, or download weights.

| Model | Dataset Size | Expected Input Dim | Algorithm Candidates | Device Preference | Est. Resources | Expected Output Directory |
|---|---:|---|---|---|---|---|
| **CPC18 Individual** (`train_cpc18.py`) | `694,500` trials (`926` users) | `41` / `52` / `93` | Majority, Prev-Choice, L2 LogReg, Hierarchical LogReg, CatBoost, XGBoost, optional GRU | `auto` (CPU for linear/small; CUDA for XGBoost/GRU) | `float32`, ~`4–8 GB` RAM, RTX 5050 (`8 GB`) | `artifacts/candidates/cpc18_v1/` |
| **GoEmotions Multi-Label** (`train_goemotions.py`) | `54,263` rows (`43,410` train) | Sparse TF-IDF (`20k–50k`) or `max_len=128` | OvR LogReg, Linear SVM, optional DistilBERT / RoBERTa | CPU for TF-IDF; CUDA `fp16` for Transformer | `< 2 GB` RAM (TF-IDF) / `< 7 GB` VRAM (`fp16`) | `artifacts/candidates/goemotions_v1/` |
| **Aggregate Risk V4** (`train_risk_v4.py`) | `14,568` rows (`11,666` train) | `169` (`risk_features_v4.0.0`) | CatBoost, LightGBM, XGBoost, HistGBR, Ridge | CPU (CatBoost/LGB); CUDA (XGBoost) | `< 2 GB` RAM, `14` CPU threads max | `artifacts/candidates/v4/` |
| **Personalized HBD-1** (`train_personalized.py`) | `0` eligible (awaiting data) | `12` canonical dims | Prior-anchored hierarchical L2 logistic | CPU (`< 1s/user`) | `< 1 GB` RAM | `artifacts/candidates/hbd1_v1/` |

### Safe Readiness & Dry-Run Commands
```powershell
Set-Location ml
.\.venv\Scripts\python.exe -m training.train_cpc18 --dry-run
.\.venv\Scripts\python.exe -m training.train_goemotions --dry-run
.\.venv\Scripts\python.exe -m training.train_risk_v4 --dry-run
.\.venv\Scripts\python.exe -m training.train_personalized --dry-run
```

### Future Authorized Training Commands (Currently Guarded / Blocked)
```powershell
.\.venv\Scripts\python.exe -m training.train_cpc18 --train --config configs/cpc18_individual.yaml
.\.venv\Scripts\python.exe -m training.train_goemotions --train --config configs/goemotions_multilabel.yaml
.\.venv\Scripts\python.exe -m training.train_risk_v4 --train --config configs/aggregate_risk_v4.yaml
.\.venv\Scripts\python.exe -m training.train_personalized --train --config configs/personalized_hbd1.yaml
```
