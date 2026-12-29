# HUMAN.EXE Future Training Plan (Ranked by Product Value — Not Executed)

| Priority | Task | Dataset / Size | Algorithm Progression | Split Strategy | Hardware | Primary Blocker |
|---|---|---|---|---|---|---|
| **1 (FIRST)** | **CPC18 Individual Risky-Choice Prototype** | `CPC18` (`694,500` trials, `926` users, **`CC-BY-4.0`**) | L2 LogReg → Hierarchical LogReg → CatBoost/XGBoost w/ lagged history → optional GRU | Fixed `70/15/15` participant split (`0` overlap) | RTX 5050 / 16 GB RAM (`float32` Parquet) | Explicit authorization to train |
| **2** | **GoEmotions Multi-Label Emotion Classifier** | `GoEmotions` (`54,263` rows, `28` labels, repo `Apache-2.0`) | TF-IDF + OvR LogReg → DistilBERT/RoBERTa `fp16` | Official splits + clean-eval manifest | RTX 5050 8 GB (`fp16`) | Explicit authorization + verify Reddit data redistribution terms |
| **3** | **First-Party Personalized Decision Model (Core Product)** | `HBD-1` (currently `0` real rows) | Hierarchical L2 Logistic (`global + delta_u`, prior-anchored) | User `GroupKFold` (Fix 01) + within-user chronological | CPU (< 1s/user) | **`AWAITING_CONSENTED_USER_DATA`** + live PostgreSQL credentials |
| **4** | **Aggregate Risk Model v4 Optimization** | `Choices13K` (`14,568` rows) | Drop 4 dup features (`169` feats); true fully nested `5×3` Optuna; compare CatBoost + Ridge/SLSQP | Symmetric pair `GroupKFold` | CPU (CatBoost) + CUDA (XGB) | Low marginal ROI (`0.0939` near noise floor) + Choices13K commercial license pending |

> **Why train CPC18 Individual Risky-Choice FIRST?** It is **already downloaded**, explicitly **`CC-BY-4.0`**, has **`926` real humans × `750` repeated choices each** (`0` missing core fields), and directly validates HUMAN.EXE's core **individual-adaptation & prequential prediction-before-update architecture** on real human behaviour (without risking commercial licence issues!).
