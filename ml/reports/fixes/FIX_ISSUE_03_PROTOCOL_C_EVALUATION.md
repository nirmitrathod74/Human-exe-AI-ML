# Issue 03 — Corrected Protocol C Evaluation & Provenance Record

- **Status:** `COMPLETED_WITH_PROVENANCE_CAVEAT` (development-only; no production or commercial eligibility change; sealed test untouched)
- **Date:** `2027-01-01`
- **Code Commit Base:** `af24f98` (`phase01_5_0_3c_runner.py` was untracked at historical run `git_head: 1ccd408` and first committed in `90c4ddc`)
- **Run Output Directory (gitignored):** `ml/experiments/phase01_5_0_3c_protocol_c_corrected/`
- **Historical Report Preserved (gitignored, unchanged):** `ml/experiments/phase01_5_0_3c/cpc18_personalization_summary.json`

## 1. Historical Bug vs Corrected Behavior

- **Root Cause:** `phase01_5_0_3c_runner.py` previously stored unordered `build_canonical_unordered_signature(raw)` (`min(fwd, rev)`) into `raw["gamble_sig"]` and joined it against ordered `CrossedFoldSplit.val_signatures` from `build_gamble_signatures(raw)`. Every Protocol C target where `fwd > rev` (`97 / 270` unique games; `1,624` targets; `494,520` history refs) was silently dropped, yielding `2,843` targets and `822,600` history refs. `build_canonical_unordered_signature()` also previously swapped A↔B when `Amb == 1` (asymmetric probability visibility).
- **Fix (committed in `1a0c6bf`, `90c4ddc`, `8103742`):**
  - Separated orientation-preserving `ordered_gamble_sig` (`build_gamble_signatures`) from swap-invariant `canon_unordered_sig` (`build_canonical_unordered_signature`, swapping only when `Amb == 0`).
  - Added shared selector `select_protocol_c_targets_and_history()` verifying disjoint users/signatures, exact match with `f.protocol_c_eval_idx[(pg == 0) & (ps > 0)]`, duplicate checks, and strict chronology (`chrono_step` / `(Order, Trial)`).
  - Updated `build_crossed_participant_game_splits()` to keep reversed `Amb == 0` equivalent gambles together while preserving ordered `val_signatures` and `Amb == 1` asymmetry.

## 2. Counts & `37` vs `40` Reconciliation

| Population | Targets | Users | History Refs | Missing | Extra | Chronology Violations |
|---|---:|---:|---:|---:|---:|---:|
| Historical pre-fix (unordered join) | 2,843 | 787 | 822,600 | 1,624 | 0 | — |
| **Corrected primary (`pg == 0 & ps > 0`)** | **4,467** | **787** | **1,317,120** | **0** | **0** | **0** |
| **Strict first-exposure subset** | **4,427** | **787** | **1,306,450** | **0** | **0** | **0** |

- `is_first_ord == is_first_canon` on all `590,250` CPC18 dev rows.
- Duplicate `GameID` pairs `[12, 13]` (Fold 4: `18` both `ps>0` + `1` first `ps==0`) and `[19, 20]` (Fold 2: `19` both `ps>0` + `2` first `ps==0`): `37 + 3 = 40` excluded non-first rows → `4,467 - 40 = 4,427`.

## 3. Corrected Metrics & 95% Paired Participant-Cluster Bootstrap CIs (`n_boot=2000`)

*ECE: 10 equal-width bins in `[0, 1]`, clipped to `[1e-7, 1 - 1e-7]`. All `25,408 / 25,408` L-BFGS-B calls converged (`status == 0`, `0` failures, `0` non-finite outputs).*

### Primary (`4,467` targets, `1,317,120` refs)

| Variant | Isolation Status | Accuracy | Log Loss | Macro LL | Brier | ECE | ΔLL vs pop (95% CI) | ΔAcc vs pop (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `population_only` | Clean outer-fold | 0.688829 | 0.582805 | 0.576478 | 0.199153 | 0.027958 | 0.000000 | 0.000000 |
| `fit_delta_iso_0_01` | Clean outer-fold | 0.703380 | 0.571880 | 0.566794 | 0.194563 | 0.024411 | `-0.010925` `[-0.017710, -0.004224]` | `+0.014551` `[+0.004093, +0.025635]` |
| `fit_delta_iso_inner_tuned` | Provisional (see §4) | 0.704724 | 0.570823 | 0.566296 | 0.194090 | 0.024721 | `-0.011982` `[-0.018409, -0.005226]` | `+0.015895` `[+0.005865, +0.026254]` |
| `fit_delta_group_eb` | Provisional (see §4) | 0.688829 | 0.611059 | 0.603643 | 0.205528 | 0.048938 | `+0.028254` `[+0.013157, +0.043673]` | `+0.000000` `[-0.014611, +0.014552]` |
| `fit_delta_recency_hl100` | Provisional (see §4) | 0.700246 | 0.568944 | 0.564391 | 0.193351 | 0.028337 | `-0.013861` `[-0.018795, -0.008796]` | `+0.011417` `[+0.002437, +0.020091]` |

### Strict First-Exposure (`4,427` targets, `1,306,450` refs)

| Variant | Accuracy | Log Loss | Macro LL | Brier | ECE | ΔLL vs pop (95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| `population_only` | 0.690761 | 0.581699 | 0.575558 | 0.198640 | 0.028882 | 0.000000 |
| `fit_delta_iso_0_01` | 0.704089 | 0.571101 | 0.565964 | 0.194219 | 0.025293 | `-0.010598` `[-0.017415, -0.003989]` |
| `fit_delta_iso_inner_tuned` | 0.705218 | 0.569804 | 0.565274 | 0.193653 | 0.025887 | `-0.011895` `[-0.018405, -0.005419]` |
| `fit_delta_group_eb` | 0.689406 | 0.609089 | 0.601558 | 0.204959 | 0.047632 | `+0.027390` `[+0.012408, +0.043227]` |
| `fit_delta_recency_hl100` | 0.700248 | 0.568098 | 0.563578 | 0.192980 | 0.029643 | `-0.013601` `[-0.018464, -0.008449]` |

## 4. Cache Provenance & Outer-Fold Isolation Findings

- **Historical source availability:** `ml/training/phase01_5_0_3c_runner.py` did not exist in Git commit `1ccd408` (it was untracked at run time and first committed in `90c4ddc`). Provenance therefore rests on `frozen_run_manifest.json` (`source_sha256` & `data_sha256`), current `_build_full_pop_oof()` code (`phase01_5_0_3c_runner.py:1475-1566`), and direct cache mask inspection:
  - All `3/3` data files and all `10/10` feature/model modules (`cpc18_context.py`, `cpc18_behavioral_econ.py`, `cpc18_combined.py`, `cpc18_schemas.py`, `delta_personalizer.py`, etc.) match `frozen_run_manifest.json` SHA-256 identically.
  - `tr_c = f.protocol_c_train_idx[is_pg0[f.protocol_c_train_idx]]` excludes both `f.val_users` and `f.val_signatures`. Every `p_pop_c_f{0..4}` is finite exclusively on `f.val_users` (`train_users` strictly `NaN`), with `|p_pop_a - p_pop_c|` of `0.0070-0.0077` on `train_sigs` vs `0.0681-0.0848` on `val_sigs`.
- **Indirect outer-fold contamination caveat (inner tuning & EB only):**
  - Inside `run_stage_cpc18_personalization()` (`phase01_5_0_3c_runner.py:1810-1856`) and the matching rerun, inner-fold `prior_var` selection and `fit_delta_group_eb` variance estimation evaluate outer-train users `su ∈ f.train_users` using `p_pop_a[idx_u]`. Because `p_pop_a` was generated via 5-fold Protocol A OOF, the model producing `p_pop_a[idx_u]` had seen `f.val_users` and `f.val_signatures` in its training set (no self-user leakage for `su`, but indirect cross-fold influence on hyperparameter selection of `prior_var` / group variances).
  - Consequently, **`population_only` and `fit_delta_iso_0_01` (fixed `prior_var = 0.01`) are strictly outer-fold clean**, while **`fit_delta_iso_inner_tuned`, `fit_delta_group_eb`, and `fit_delta_recency_hl100` (which reuses inner-tuned `best_pv`) are marked provisional** pending strict nested inner-fold population offsets if promoted beyond dev diagnostics.

## 5. Artifact Hashes & Fresh-Output Rerun Command

- **Protected historical hashes (unchanged):**
  - `ml/experiments/phase01_5_0_3c/pop_oof_cache.npz`: `19D74A2B1B9146D6E3906D6335CBEEB59BADDDD1B1474EDABC6042A17DF01277`
  - `ml/experiments/phase01_5_0_3c/cpc18_personalization_summary.json`: `B0C2084AB43ED2AA91C4B6FFE7C8DF60A279C7204B312E0714429F7BD576818F`
  - `ml/experiments/phase01_5_0_3c/frozen_run_manifest.json`: `E8C8D3B738F8BC0DD49556DD659379DFBA685BFB465E12CE352D0BEBD110AE5D`
  - `ml/configs/model_release_manifest.json`: `6E0AC4711C12AE0F5F337BD663E6B3234CEE44FE2F51BC1BB230D85B95F19B61`
- **Reproducible rerun command (fresh output path; refuses to overwrite existing runs):**

```powershell
Set-Location ml
.\.venv\Scripts\python.exe training/phase01_5_0_3c_protocol_c_rerun.py `
  --confirm-training `
  --output-dir experiments/phase01_5_0_3c_protocol_c_rerun_fresh
```
