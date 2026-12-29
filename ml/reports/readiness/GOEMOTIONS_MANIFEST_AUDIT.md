# GoEmotions Manifest Consistency Audit (`goemotions_norm_v1.0.0`)

## Root Cause of Issue 05.1 vs Issue 06.1 Count Delta

| Version | Deduplication Rule | `dev` Clean | `test` Clean | Difference Explanation |
|---|---|---:|---:|---|
| Issue 05.1 (`_issue05_1_audit.py`) | Lowercase, **delete** all `[^\w\s]` (`""`) | `5,311` | `5,312` | Matched contractions (`"i'm"=="im"`), merged hyphen/ellipsis words (`"you...next"=="younext"`) |
| Issue 06.1 (`goemotions_loader.py` initial) | NFC + lowercase, **space-replace** all `[^\w\s]` (`" "`) | `5,313` | `5,313` | Split contractions (`"i'm"->"i m" != "im"`), split ellipses (`"you...next"->"you next"`) |
| **Issue 07 Canonical (`goemotions_norm_v1.0.0`)** | NFC + lowercase + **strip apostrophes** + **space-replace remaining punctuation** | **`5,311`** | **`5,311`** | Handles **both** contractions AND punctuation boundaries consistently |

### Exact Rows Responsible for the Issue 05.1 vs 06.1 Delta
- `dev`: `ed3nr9w` (`"im excited!"`), `eem5vrq` (`"Couldnt agree more."`)
- `test`: `edlj3i9` (`"Let's go boys"`), `eev5hpa` (`"Thank you...next"`), `eei92s2` (`"I dont know."`)

## Final Canonical Clean-Eval Manifest (`goemotions_clean_eval_manifest_v2.json`)
- Module: [`ml/src/data/text_normalization.py`](file:///c:/Users/NIrmit/Desktop/Human.exe%20AI%20ml/ml/src/data/text_normalization.py)
- **Model input text (`normalize_display_text`)**: Unicode `NFC`, remove control chars, collapse whitespace — **preserves emotionally meaningful punctuation** (`!`, `?`, `...`, `'`).
- **Duplicate key (`canonical_dedup_key`)**: Used **only** for duplicate detection & clean-eval splitting.
- **Duplicate ownership**: `train` owns first occurrence; `dev` excludes keys in `train`; `test` excludes keys in `train ∪ dev`.
- **Official TSVs untouched**:

| Split | Official Rows | Cross-Split Dups | Clean-Eval Rows | `neutral` + Other Label | Empty Texts |
|---|---:|---:|---:|---:|---:|
| `train.tsv` | `43,410` | `0` | `43,410` | `1,396` | `0` |
| `dev.tsv` | `5,426` | `115` | **`5,311`** | `174` | `0` |
| `test.tsv` | `5,427` | `116` | **`5,311`** | `181` | `0` |

- **Zero normalized-text overlap verified across clean partitions**: `True`.
- **Neutral co-occurrence policy**: Original annotations preserved intact and flagged (`has_neutral_and_other`) for transparent reporting.
