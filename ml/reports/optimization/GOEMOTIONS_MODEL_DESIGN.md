# GoEmotions Multi-Label Model Architecture (Design Only — Not Trained)

## Task Formulation
- **28 mutually non-exclusive emotion labels** (`16.4%` multi-label in train).
- Output dimension: **`28`** | Activation: **independent `sigmoid`** | Loss: **`BCEWithLogitsLoss`** (NEVER `softmax`!).
- Preserve official splits (`43,410 / 5,426 / 5,427`) AND report secondary zero-overlap metrics using `goemotions_clean_eval_manifest.json` (`98 / 92 / 25` cross-split normalized-text duplicates excluded).

## Candidate Progression
1. **Baseline**: `TF-IDF` (word 1–2 grams) + `OneVsRestClassifier(LogisticRegression)` or `LinearSVC` (CPU, < 30s).
2. **Advanced**: Fine-tuned **DistilBERT** or **RoBERTa-base** (`fp16`, batch `32`, max_len `128`) — fits comfortably in **8 GB RTX 5050 VRAM**!
3. **Metrics**: Micro F1, Macro F1, Per-label F1, Precision, Recall, Average Precision, Hamming Loss. Tune per-label thresholds **on `dev` split only**.

## Multilingual Limitation
- GoEmotions is **English Reddit text only**. It does **NOT** establish accuracy on **Gujarati, Hindi, or Roman Gujarati**; future multilingual support requires a multilingual encoder (`XLM-RoBERTa` / `IndicBERT`) plus dedicated consented regional evaluation data.
