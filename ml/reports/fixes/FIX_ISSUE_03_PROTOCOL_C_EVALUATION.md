# Issue 03 — Protocol C Game Matching, Nested-Fold Isolation & Closure Record

- **Status:** `CLOSED` (development-only; no production or commercial promotion; `model_release_manifest.json` unchanged; sealed test untouched)
- **Date:** `2027-01-01`
- **Base Commit:** `dbbc0ec` (ordered-signature fix originally committed in `1a0c6bf`, `90c4ddc`, `8103742`; provisional rerun record in `caca57b`)
- **Final Run Directory (gitignored):** `ml/experiments/phase01_5_0_3c_protocol_c_nested_v1/`
- **Nested Offset Cache (gitignored):** `ml/experiments/phase01_5_0_3c_nested_offsets_v1/` (`protocol_c_nested_offsets_v1.1.0`)
- **Superseded Provisional Run (gitignored, preserved unchanged):** `ml/experiments/phase01_5_0_3c_protocol_c_corrected/`
- **Historical Run (gitignored, preserved unchanged):** `ml/experiments/phase01_5_0_3c/cpc18_personalization_summary.json`

## 1. Root Causes & Implemented Fixes

1. **Ordered vs unordered signature join mismatch (fixed in `1a0c6bf`, `90c4ddc`, `8103742`):**
   - Historical `phase01_5_0_3c_runner.py` stored unordered `build_canonical_unordered_signature(raw)` (`min(fwd, rev)`) into `raw["gamble_sig"]` and joined against ordered `CrossedFoldSplit.val_signatures` from `build_gamble_signatures(raw)`. Every Protocol C target with `fwd > rev` (`97 / 270` games, `1,624` targets, `494,520` history refs) was silently dropped. `build_canonical_unordered_signature()` also previously swapped A↔B when `Amb == 1`.
   - Separated orientation-preserving `ordered_gamble_sig` from swap-invariant `canon_unordered_sig` (swapping only when `Amb == 0`), added shared `select_protocol_c_targets_and_history()`, and verified `0` missing, `0` extra, `0` duplicate target rows, and `0` chronology violations across all 5 outer folds.
2. **Inner-fold `p_pop_a` contamination (fixed in `protocol_c_nested.py` v1.1.0):**
   - Previous Protocol C inner tuning (`prior_var`) and Empirical Bayes (`fit_delta_group_eb`) evaluated outer-train users with Protocol A OOF predictions `p_pop_a` whose generating models had trained on outer `val_users` and `val_signatures`.
   - Implemented `ml/src/training/protocol_c_nested.py` (`protocol_c_nested_offsets_v1.1.0`, `implementation_version: 1.1.0`):
     - 5 outer × 3 inner crossed participant-and-game-group splits strictly inside `outer_fold.train_users` × `outer_fold.train_sigs`.
     - Explicit separation of inner **prediction coverage** (`inner_pred_row_idx`, all `outer_train_row_idx` of `inner_val_users` so history references are populated) from inner **target eligibility** (`sp.val_signatures & (pg == 0) & (ps > 0)` only).
     - Per-inner-fold `sd_scale` fitting strictly on `sp.inner_train_row_idx` (no outer-train scaler leakage into inner val).
     - Explicit chronology validation via `extract_verified_chrono_array()` (`chrono_step` or `(Order, Trial)`, rejecting non-finite or tied keys per participant) and strict `c_sorted < chrono[ri_i]` history filtering.
     - Fail-closed provenance checks (`labels_sha256`, exact `expected_inner_specs` / `inner_fold_id`, SHA-256 verification, atomic `mkstemp` + `os.replace` `.npz` writes, overwrite refusal, and refusal to fall back to `p_pop_a` in both `phase01_5_0_3c_protocol_c_rerun.py` and `phase01_5_0_3c_runner.py`).
     - Independent inner-fold tuning for `fit_delta_iso_inner_tuned` (`best_pv_iso`) and `fit_delta_recency_hl100` (`best_pv_rec`).
     - Protocol A and Protocol B logic preserved unchanged.

## 2. Evaluation Chronology (Three Distinct Stages)

| Stage | Artifact Dir (gitignored) | Targets | Users | History Refs | Inner Offset Source | Status |
|---|---|---:|---:|---:|---|---|
| **(A) Original defective** | `phase01_5_0_3c/` | 2,843 | 787 | 822,600 | `p_pop_a` | Defective (unordered join drop + indirect `p_pop_a` leakage) |
| **(B) Corrected membership (provisional)** | `phase01_5_0_3c_protocol_c_corrected/` | 4,467 / 4,427 | 787 | 1,317,120 / 1,306,450 | `p_pop_a` | Superseded (membership fixed; inner tuning/EB/recency provisional) |
| **(C) Final nested development evaluation** | `phase01_5_0_3c_protocol_c_nested_v1/` | **4,467 / 4,427** | **787** | **1,317,120 / 1,306,450** | `protocol_c_nested_inner_oof` | **Authoritative dev result (all 5 variants outer-fold isolated)** |

- **Per-fold primary target counts:** `{0: 862, 1: 883, 2: 917, 3: 881, 4: 924}` (sum `4,467`, `0` missing, `0` extra, `0` chronology violations).
- **Strict first-exposure reconciliation (`37` vs `40`):** `is_first_ord == is_first_canon` on all `590,250` CPC18 dev rows. Duplicate `GameID` pairs `[12, 13]` (Fold 4: `18` both `ps>0` + `1` first `ps==0`) and `[19, 20]` (Fold 2: `19` both `ps>0` + `2` first `ps==0`) yield `37 + 3 = 40` excluded non-first rows → `4,467 - 40 = 4,427` targets (`1,306,450` refs).

### Reference Metrics from Superseded Stages (A) and (B)

*ECE: 10 equal-width bins in `[0, 1]`, clipped to `[1e-7, 1 - 1e-7]`.*

| Variant | (A) `2,843` Acc / LL / Macro LL | (B) `4,467` Acc / LL / Macro LL (superseded) |
|---|---:|---:|
| `population_only` | `0.682026` / `0.580019` / `0.581742` | `0.688829` / `0.582805` / `0.576478` |
| `fit_delta_iso_0_01` | `0.705593` / `0.565690` / `0.570279` | `0.703380` / `0.571880` / `0.566794` |
| `fit_delta_iso_inner_tuned` | `0.706648` / `0.565403` / `0.570694` | `0.704724` / `0.570823` / `0.566296` |
| `fit_delta_group_eb` | `0.696096` / `0.599732` / `0.601025` | `0.688829` / `0.611059` / `0.603643` |
| `fit_delta_recency_hl100` | `0.697854` / `0.566550` / `0.570529` | `0.700246` / `0.568944` / `0.564391` |

*(Selected `prior_var` in both (A) and (B) was `[0.01, 0.03, 0.01, 0.01, 0.003]`, shifted downward under leak-free nested offsets below.)*

## 3. Final Nested Development Evaluation — Stage (C)

*Paired participant-cluster bootstrap: `n_boot = 2000`, `n_clusters = 787`. All metrics independently recomputed from `per_target_predictions.npz` (`max diff = 4.94e-07`, 6-decimal rounding only). `population_only` and `fit_delta_iso_0_01` match Stage (B) identically (zero dependence on inner offsets).*

### Primary (`4,467` targets, `787` users, `1,317,120` refs)

| Variant | Accuracy | Log Loss | Macro LL | Brier | ECE | ΔLL vs pop (95% CI) | ΔAcc vs pop (95% CI) | ΔLL vs `d01` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `population_only` | 0.688829 | 0.582805 | 0.576478 | 0.199153 | 0.027958 | 0.000000 | 0.000000 | — |
| **`fit_delta_iso_0_01`** | **0.703380** | 0.571880 | 0.566794 | 0.194563 | **0.024411** | `-0.010925` `[-0.017710, -0.004224]` | `+0.014551` `[+0.004093, +0.025635]` | 0.000000 |
| `fit_delta_iso_inner_tuned` | 0.697784 | 0.571794 | 0.566484 | 0.194627 | 0.027477 | `-0.011011` `[-0.015672, -0.006097]` | `+0.008955` `[+0.000914, +0.017616]` | `-0.000086` `[-0.003420, +0.002985]` |
| `fit_delta_group_eb` | 0.688381 | 0.610000 | 0.602585 | 0.205263 | 0.049293 | `+0.027195` `[+0.012286, +0.042385]` | `-0.000448` `[-0.014983, +0.014425]` | `+0.038120` `[+0.027912, +0.048224]` |
| `fit_delta_recency_hl100` | 0.698455 | **0.571199** | **0.566055** | **0.194340** | 0.026610 | `-0.011606` `[-0.017274, -0.005508]` | `+0.009626` `[+0.000674, +0.018699]` | `-0.000681` `[-0.004947, +0.003423]` |

### Strict First-Exposure (`4,427` targets, `787` users, `1,306,450` refs)

| Variant | Accuracy | Log Loss | Macro LL | Brier | ECE | ΔLL vs pop (95% CI) | ΔLL vs `d01` (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `population_only` | 0.690761 | 0.581699 | 0.575558 | 0.198640 | 0.028882 | 0.000000 | — |
| **`fit_delta_iso_0_01`** | **0.704089** | 0.571101 | 0.565964 | 0.194219 | **0.025293** | `-0.010598` `[-0.017415, -0.003989]` | 0.000000 |
| `fit_delta_iso_inner_tuned` | 0.698441 | 0.570492 | 0.565235 | 0.194069 | 0.028915 | `-0.011207` `[-0.015839, -0.006420]` | `-0.000609` `[-0.003840, +0.002427]` |
| `fit_delta_group_eb` | 0.688954 | 0.608017 | 0.600502 | 0.204692 | 0.047989 | `+0.026318` `[+0.011416, +0.042105]` | `+0.036915` `[+0.026589, +0.047198]` |
| `fit_delta_recency_hl100` | 0.700023 | **0.569552** | **0.564489** | **0.193641** | 0.028448 | `-0.012147` `[-0.017868, -0.006041]` | `-0.001549` `[-0.005661, +0.002668]` |

- **Selected nested priors per outer fold:**
  - `best_prior_var_iso`: `[0.003, 0.01, 0.01, 0.003, 0.001]`
  - `best_prior_var_recency`: `[0.01, 0.03, 0.03, 0.01, 0.001]`
  - Inner evaluation targets per fold: `{0: 316, 1: 317, 2: 307, 3: 314, 4: 305}` (sum `1,559`, `40` EB users/fold = `200` total).
  - Calibration slope on primary `fit_delta_iso_0_01`: `1.0516` (`fit_delta_group_eb`: `0.6743`, severely overconfident).

## 4. Technical Model Decision (Development-Level Only)

*No production promotion or `commercial_eligible` / `api_serving_ready` change.*

| Variant | Decision | Rationale |
|---|---|---|
| `fit_delta_iso_0_01` | **Primary dev candidate** | Highest accuracy (`0.703380` / `0.704089`), lowest ECE (`0.024411` / `0.025293`), simplest fixed prior (`0.01`), statistically indistinguishable in log loss from tuned/recency variants. |
| `fit_delta_recency_hl100` | **Alternative probability candidate** | Lowest log loss (`0.571199` / `0.569552`), macro LL (`0.566055` / `0.564489`), and Brier (`0.194340` / `0.193641`), but ΔLL vs `d01` CI crosses zero (`[-0.004947, +0.003423]` primary). |
| `fit_delta_iso_inner_tuned` | **Experimental** | Adds nested tuning complexity with negligible ΔLL vs `d01` (`-0.000086`, CI `[-0.003420, +0.002985]`) and lower accuracy (`0.697784`). |
| `fit_delta_group_eb` | **Rejected** | Significantly degrades every metric vs `population_only` and `d01` (ΔLL vs `d01` `+0.038120` `[+0.027912, +0.048224]`, ECE `0.049293`, cal slope `0.6743`). |
| `population_only` | **Population baseline** | Unpersonalized baseline (`0.688829` acc, `0.582805` LL). |

## 5. Optimizer Count Reconciliation, Runtime & Provenance

- **Authoritative L-BFGS-B count (`optimizer_stats` in both primary and strict JSONs — identical object):**
  - `inner_tune_iso_and_recency`: `15,790` (`status 0`)
  - `eval_fit_delta_iso_0_01`: `4,467` (`status 0`)
  - `eval_fit_delta_iso_inner_tuned`: `2,667` (`status 0`; `1,800` targets in Folds 1 & 2 reused `d01` because `best_pv_iso == 0.01`: `883 + 917 = 1,800`)
  - `eval_fit_delta_group_eb`: `4,467` (`status 0`)
  - `eval_fit_delta_recency_hl100`: `4,467` (`status 0`)
  - **Total: `31,858 / 31,858` converged, `0` failed, `0` non-finite outputs.**
  - *Discrepancy note:* An earlier brief interim progress update reported `31,581` due to a manual arithmetic typo (`-277`) before printing `optimizer_stats`. The saved JSON telemetry unambiguously records `31,858`.
- **Hardware & Execution:** `NVIDIA GeForce RTX 5050 Laptop GPU` (`8,151 MiB` VRAM, driver `610.71`), Python `3.12.16`, `numpy 2.5.5`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.10.0`, `torch 2.11.0+cu128`. `15` XGBoost (`cuda`) + `15` CatBoost (`GPU`) inner fits, `0` CPU fallbacks, script runtime `718.22s` (wall `725.28s`), peak GPU VRAM `6,551 / 8,151 MiB`, min free system RAM `1,099 MB`.
  - *Telemetry limitation:* Process RSS probe (`5 MB`) captured the launcher stub PID rather than the worker child PID; system-wide free RAM and GPU VRAM were measured via `Win32_OperatingSystem` and `nvidia-smi`.
- **Source SHA-256 Parity (`run_manifest.json` vs disk: `6/6 MATCH`):**
  - `training/phase01_5_0_3c_protocol_c_rerun.py`: `b9ea6d55ee14816bbfb3bb2e2ab6ab80c25d63912744476d15edefd919082449`
  - `training/phase01_5_0_3c_runner.py`: `8d9d91eed964cd03b4f3c4bc93cfc2c7402e43ba7fa357322fc94a0ede1b12cb`
  - `src/training/protocol_c_nested.py`: `2943a82c5540d0b9a7526383cca04a664138e29e30b0e5daeaf8b6fecc6b1971`
  - `src/features/cpc18_temporal.py`: `3651248308a6d8ee856ed45e3ad3e92b89eaa3d29a9450ddcdab9ce08a125a81`
  - `src/features/cpc18_k_protocols.py`: `d2288891c1e6acb0566b05bfb99df4a83818c103f864480be6eef1d411a2e5b4`
  - `src/models/delta_personalizer.py`: `10505129136bd337d4587bfad2deacf93ad7d1669fecc253b25b3be3dc9a99c7`
- **Nested Cache SHA-256 (`5/5` verified, `15` inner folds total):**
  - `outer_f0_nested_offsets.npz` (`686,604` B): `20ad15beeb08f96ddabe1326f90eafc796d8cf40a4bbc6cea97bddcaf3d9d23c`
  - `outer_f1_nested_offsets.npz` (`689,754` B): `a3ad677180b1380b2c2f976ace4e7576449a4452d03ba64124a9dc39b80faee0`
  - `outer_f2_nested_offsets.npz` (`679,344` B): `99f66ad22791e0ccc306426a850d4d8e386a00cc897d4c76a6d6191a025166f9`
  - `outer_f3_nested_offsets.npz` (`687,208` B): `b8ba7671d9978527bd6366724c3241921543e36404054aa8c3b80c7e517ef004`
  - `outer_f4_nested_offsets.npz` (`685,990` B): `d8a1f6bc2fd760faea0a909295450a3cf50aa81ab5ee878ee90eb66264b0f225`
- **Protected Historical Hashes (unchanged):**
  - `ml/experiments/phase01_5_0_3c/pop_oof_cache.npz`: `19d74a2b1b9146d6e3906d6335cbeeb59badddd1b1474edabc6042a17df01277`
  - `ml/experiments/phase01_5_0_3c/frozen_run_manifest.json`: `e8c8d3b738f8bc0dd49556dd659379dfba685bfb465e12ce352d0bebd110ae5d`
  - `ml/experiments/phase01_5_0_3c/cpc18_personalization_summary.json`: `b0c2084ab43ed2aa91c4b6ffe7c8df60a279c7204b312e0714429f7bd576818f`
  - `ml/experiments/phase01_5_0_3c_protocol_c_corrected/corrected_protocol_c_summary.json`: `8942b78737ac5aa7584f97991da23706db735ffb417b8fb15e7e3e1663ec6305`
  - `ml/experiments/phase01_5_0_3c_protocol_c_corrected/strict_first_exposure_summary.json`: `49a197f3a9fd54d001e85be52aaeefa675741a80500f5da15e4e9f896decd2d4`
  - `ml/configs/model_release_manifest.json`: `6e0ac4711c12ae0f5f337bd663e6b3234cee44fe2f51bc1bb230d85b95f19b61`

## 6. Reproducibility & Remaining Limitations

- **Reproducibility command (requires explicit approval; fresh directories only — refuses overwrites):**

```powershell
Set-Location ml
.\.venv\Scripts\python.exe training/phase01_5_0_3c_protocol_c_rerun.py `
  --confirm-training `
  --generate-nested-cache `
  --nested-cache-dir experiments/phase01_5_0_3c_nested_offsets_repro `
  --output-dir experiments/phase01_5_0_3c_protocol_c_nested_repro
```

- **Remaining scientific & product limitations:**
  1. Benchmark results reflect CPC18 laboratory risky-choice data (`787` dev participants), not genuine first-party HUMAN.EXE user decisions.
  2. Sealed test partition (`partition == 'test'`) remains strictly untouched; no sealed-test performance claim is made.
  3. Historical `phase01_5_0_3c_runner.py` was untracked at `1ccd408` (first committed in `90c4ddc`); outer-fold cache provenance rests on `frozen_run_manifest.json` hash parity and direct cache mask verification.
  4. `fit_delta_recency_hl100` uses a fixed `half_life = 100` steps (not tuned); paired comparison vs `fit_delta_iso_0_01` is not statistically separated on `4,467` targets.
  5. `fit_delta_group_eb` variance estimation on `40` sampled users per outer fold produced overconfident posteriors (`cal_slope = 0.6743`) and is rejected for adoption.
