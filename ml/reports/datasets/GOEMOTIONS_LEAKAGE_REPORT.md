# GoEmotions Data Integrity & Cross-Split Leakage Report (Issue 05.1)

## Official Split Diagnostics
| Split | Rows | Empty Text | Bad Labels | Multi-Label (>1) | Exact Dup Text | Norm Dup Text | Dup `comment_id` |
|---|---|---|---|---|---|---|---|
| `train` | 43410 | 0 | 0 | 7102 (16.4%) | 183 | 559 | 0 |
| `dev` | 5426 | 0 | 0 | 878 (16.2%) | 3 | 22 | 0 |
| `test` | 5427 | 0 | 0 | 837 (15.4%) | 6 | 18 | 0 |

## Cross-Split Overlap
| Split Pair | Exact Text Overlap | Normalized Text Overlap | `comment_id` Overlap |
|---|---|---|---|
| `train` ↔ `dev` | 41 | 98 | 0 |
| `train` ↔ `test` | 32 | 92 | 0 |
| `dev` ↔ `test` | 10 | 25 | 0 |

## Neutral & Class Distribution (Train)
- `neutral` index: `27` | rows containing `neutral`: `14219` (`32.8%`)
- `neutral` co-occurring with another emotion (annotation conflict/ambiguity): **`1396`**
- Top 5 emotions: `[('neutral', 14219), ('admiration', 4130), ('approval', 2939), ('gratitude', 2662), ('annoyance', 2470)]`
- Bottom 5 emotions: `[('embarrassment', 303), ('nervousness', 164), ('relief', 153), ('pride', 111), ('grief', 77)]`
- **Task type**: Strictly **multi-label** (28 binary emotion targets; never treat as single-label!).

## Dataset Licensing vs Repository Source Code Licensing
- Repository source code (`google-research/google-research`) is licensed under **Apache-2.0**.
- Verify underlying Reddit content / dataset-specific redistribution terms independently before commercial deployment (`GOEMOTIONS_README_NOTES`: **GoEmotions** is a corpus of 58k carefully curated comments extracted from Reddit,; [BERT-base model](https://github.com/google-research/bert).; [here](https://github.com/google-research/bert) and unzip them inside the).
- Original official splits (`train.tsv`, `dev.tsv`, `test.tsv`) remain preserved unchanged; no tokenizers, TF-IDF, embeddings, or classifiers were fitted.
