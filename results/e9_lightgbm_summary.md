# E9 — LightGBM on Domain Features & Domain + SVD-Reduced TF-IDF

Tree-based model experiment testing whether gradient boosted trees exploit threshold/non-linear rules on the 30 E7 domain features alone (`E9a`) and combined with train-only `TruncatedSVD` TF-IDF (`E9b`).

## Setup & Leakage Protocol

- **Experiment ID:** `E9_lightgbm_domain_svd`
- **Model family:** `lightgbm.LGBMClassifier` (`objective='multiclass'`, `num_class=5`, `learning_rate=0.05`, `early_stopping=50` on validation `multi_logloss`, `seed=42`)
- **Splits (exact alignment):** train / val / test = `19,946 / 2,493 / 2,494`
- **Domain features:** Raw unscaled 30 E7 features (no scaling needed for tree splits; preserves exact thresholds like `N ≤ 20`, `f_max_exp10`, `f_len_chars`).
- **SVD TF-IDF (zero leakage):** `TruncatedSVD(n_components=k, n_iter=5, random_state=42)` fit **strictly on `X_train_tfidf`**, then `.transform()` applied to `val` and `test`, for `k ∈ [100, 200, 300]`.
- **Validation grid:** `num_leaves ∈ [15, 31, 63]` × `min_child_samples ∈ [20, 50]` × `class_weight ∈ {None, 'balanced'}` (`48` total configs evaluated on validation).
- **Selection rule (val only):** highest validation Macro-F1, then validation QWK, then fewer features, then smaller `num_leaves`. Only the single validation winner was evaluated on test.
- **Validation winner:** `domain_plus_svd` (`n_features=230`, `svd_components=200`, `num_leaves=63`, `min_child_samples=50`, `class_weight=balanced`, `best_iteration=254`, fit time `29.43s`).

## Validation Comparison: Domain-Only vs. Domain + SVD (Before Touching Test)

| Variant | Features | SVD Explained Var | Best Val Config | Best Iter | Val Macro-F1 | Val Acc | Val QWK | Val MAE | Val ±1 Acc | Δ Val F1 vs E4 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| E4 Baseline (`LinearSVC`, TF-IDF only) | 10,000 | — | `C=0.1, cw=None` | — | 0.4627 | 0.4749 | 0.5910 | 0.8696 | 0.7541 | +0.0000 |
| E8 (`LinearSVC`, TF-IDF + Domain) | 10,030 | — | `C=0.15, cw=balanced, w=0.25` | — | 0.4901 | 0.4998 | 0.6186 | 0.8175 | 0.7714 | +0.0274 |
| E9a LightGBM (Domain features only) | 30 | — | `leaves=63, min_child=50, cw=None` | 127 | 0.4351 | 0.4428 | 0.5371 | 0.9366 | 0.7365 | -0.0276 |
| E9b LightGBM (Domain + SVD-100) | 130 | 18.1% | `leaves=63, min_child=50, cw=balanced` | 195 | 0.4881 | 0.4926 | 0.6237 | 0.8030 | 0.7842 | +0.0254 |
| E9b LightGBM (Domain + SVD-200) **(Winner)** | 230 | 25.7% | `leaves=63, min_child=50, cw=balanced` | 254 | 0.4933 | 0.4970 | 0.6184 | 0.8010 | 0.7866 | +0.0306 |
| E9b LightGBM (Domain + SVD-300) | 330 | 31.3% | `leaves=31, min_child=20, cw=None` | 384 | 0.4920 | 0.4970 | 0.6161 | 0.8067 | 0.7810 | +0.0293 |

Domain + SVD beat Domain-only on validation by **+0.0581 Macro-F1** and **+0.0813 QWK**.

## Full Split Performance: E9 Winner vs. E4 Baseline & E8 LinearSVC

| Split | Run | Macro-F1 | Accuracy | QWK | MAE | ±1 Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train | E4 Baseline (`LinearSVC`, TF-IDF only) | 0.6672 | 0.6734 | 0.7398 | 0.5432 | 0.8477 |
| Train | E8 (`LinearSVC`, TF-IDF + Domain) | 0.7021 | 0.7065 | 0.7703 | 0.4809 | 0.8666 |
| Train | E9 Winner (`LightGBM`, domain_plus_svd) | 0.9992 | 0.9992 | 0.9994 | 0.0013 | 0.9996 |
| Val | E4 Baseline (`LinearSVC`, TF-IDF only) | 0.4627 | 0.4749 | 0.5910 | 0.8696 | 0.7541 |
| Val | E8 (`LinearSVC`, TF-IDF + Domain) | 0.4901 | 0.4998 | 0.6186 | 0.8175 | 0.7714 |
| Val | E9 Winner (`LightGBM`, domain_plus_svd) | 0.4933 | 0.4970 | 0.6184 | 0.8010 | 0.7866 |
| Test | E4 Baseline (`LinearSVC`, TF-IDF only) | 0.4310 | 0.4455 | 0.6012 | 0.8837 | 0.7578 |
| Test | E8 (`LinearSVC`, TF-IDF + Domain) | 0.4374 | 0.4503 | 0.6046 | 0.8729 | 0.7622 |
| Test | E9 Winner (`LightGBM`, domain_plus_svd) | 0.4552 | 0.4599 | 0.6187 | 0.8340 | 0.7799 |
| **Test Δ vs E4** | **E9 − E4** | **+0.0242** | **+0.0144** | **+0.0175** | **-0.0497** | **+0.0221** |
| **Test Δ vs E8** | **E9 − E8** | **+0.0178** | **+0.0096** | **+0.0141** | **-0.0389** | **+0.0176** |

*(Higher is better for Macro-F1, Accuracy, QWK, and ±1 Accuracy; lower is better for MAE.)*

## Per-Class Test Performance (E9 Winner vs. E4 & E8)

| Class | Support | E4 Recall | E8 Recall | E9 Recall | Δ vs E4 | E4 F1 | E8 F1 | E9 F1 | Δ F1 vs E4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy` | 500 | 0.7140 | 0.7120 | 0.6880 | -0.0260 | 0.6347 | 0.6312 | 0.6546 | +0.0199 |
| `medium` | 500 | 0.3320 | 0.3400 | 0.3540 | +0.0220 | 0.3677 | 0.3749 | 0.3852 | +0.0175 |
| `medium_hard` | 500 | 0.2280 | 0.2560 | 0.3480 | +0.1200 | 0.2705 | 0.2980 | 0.3690 | +0.0986 |
| `hard` | 500 | 0.3400 | 0.3360 | 0.3580 | +0.0180 | 0.3459 | 0.3443 | 0.3548 | +0.0089 |
| `very_hard` | 494 | 0.6154 | 0.6093 | 0.5526 | -0.0628 | 0.5362 | 0.5385 | 0.5122 | -0.0240 |

## Feature Importance Analysis (Split Gain)

- **Gain share in E9 winner:** Domain features (`30` cols) account for **13.5%** of total split gain; SVD TF-IDF (`200` cols) account for **86.5%**.

### Top 10 Features — E9a Domain-Only LightGBM

| Rank | Feature | Gain Share (%) | Split Count |
| ---: | --- | ---: | ---: |
| 1 | `f_len_chars` | 13.02% | 5091 |
| 2 | `f_sample_in_lines_max` | 11.37% | 3371 |
| 3 | `f_sample_max_number_log10` | 10.09% | 5036 |
| 4 | `f_len_words` | 9.20% | 4680 |
| 5 | `f_math_symbol_count` | 8.92% | 3977 |
| 6 | `f_max_exp10` | 7.03% | 2958 |
| 7 | `f_len_title_words` | 6.12% | 2346 |
| 8 | `f_len_sentences` | 5.67% | 2782 |
| 9 | `f_num_constraint_ineq` | 5.50% | 2378 |
| 10 | `f_sample_out_lines_max` | 4.95% | 1879 |

### Top 15 Features — E9 Validation Winner

| Rank | Feature | Group | Gain Share (%) | Split Count |
| ---: | --- | --- | ---: | ---: |
| 1 | `svd_004` | svd_tfidf | 3.09% | 887 |
| 2 | `svd_003` | svd_tfidf | 2.54% | 730 |
| 3 | `f_sample_in_lines_max` | domain | 2.46% | 718 |
| 4 | `f_len_chars` | domain | 2.19% | 718 |
| 5 | `svd_001` | svd_tfidf | 1.71% | 703 |
| 6 | `svd_018` | svd_tfidf | 1.35% | 680 |
| 7 | `svd_006` | svd_tfidf | 1.32% | 618 |
| 8 | `svd_016` | svd_tfidf | 1.24% | 617 |
| 9 | `f_math_symbol_count` | domain | 1.19% | 378 |
| 10 | `svd_022` | svd_tfidf | 0.99% | 617 |
| 11 | `svd_000` | svd_tfidf | 0.98% | 569 |
| 12 | `svd_002` | svd_tfidf | 0.97% | 539 |
| 13 | `f_sample_max_number_log10` | domain | 0.96% | 477 |
| 14 | `svd_014` | svd_tfidf | 0.95% | 555 |
| 15 | `f_len_words` | domain | 0.93% | 421 |

## Error Analysis & Key Takeaways

- **Most frequent test confusions:** `hard` → `very_hard`: 164; `very_hard` → `hard`: 111; `medium` → `easy`: 103; `medium_hard` → `hard`: 101; `medium` → `hard`: 91.
- **Overfitting gap (Train − Test Macro-F1):** `0.5441` (vs. E4's `0.2362`, E8's `0.2647`).
- **Tracker logged:** Upserted `E9_lightgbm_domain_svd` into `results/experiment_tracker.csv` via `scripts/eval_utils.py`.
- **Saved artifacts:** `results/e9_lightgbm/` (`metrics.json`, `val_grid_results.csv`, `selected_lightgbm.joblib`, `feature_importance_domain_only.csv`, `feature_importance_winner.csv`, `classification_report_test.txt`, `val_comparison.png`, `feature_importance_domain_only.png`, `feature_importance_winner.png`, `confusion_matrix_test.png`).
