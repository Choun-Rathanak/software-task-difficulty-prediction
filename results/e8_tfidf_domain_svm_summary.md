# E8 — TF-IDF + Domain Features + LinearSVC

First formal **after** experiment logged against the locked E4 TF-IDF baseline (`E4_linear_svm_baseline`).

## Setup & Leakage Protocol

- **Experiment ID:** `E8_tfidf_domain_linear_svm`
- **Baseline compared against:** `E4_linear_svm_baseline` (`LinearSVC(C=0.1, class_weight=None)` on saved E2 TF-IDF only)
- **Features:** Saved E2 TF-IDF (`10,000` features) + E7 domain features (`30` features, including `sample_io`) joined via `scipy.sparse.hstack` → `10,030` total features
- **Domain scaling (zero leakage):** `StandardScaler` fit strictly on `X_train_domain` (`19,946` rows), then `.transform()` applied to `val` (`2,493`) and `test` (`2,494`)
- **C grid swept on val:** `[0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0, 2.0]` × `class_weight ∈ {None, 'balanced'}` (same C grid as E4), `seed=42`
- **Selection rule (val only):** validation macro-F1, then QWK, then smaller C
- **Selected model:** `LinearSVC(C=0.15, class_weight=balanced, max_iter=10000, random_state=42)` with `log1p` on 6 skewed count/exponent columns + `StandardScaler` (fit on train only) scaled by `w=0.25`
- **Convergence:** `90/90` validation grid configs converged (`selected` converged: `True`, fit time: `3.58s`)

## Validation Preprocessing Comparison (Before Touching Test)

We evaluated both plain `StandardScaler (w=1.0)` and `log1p + StandardScaler` with domain block weighting `w ∈ {0.1, 0.25, 0.5, 1.0}` across the full `C` grid strictly on validation:

| Variant | Best Val Config | Val Macro-F1 | Val Accuracy | Val QWK | Val MAE | Val ±1 Acc | Δ Val Macro-F1 vs E4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E4 Baseline (TF-IDF only) | `C=0.1, cw=None` | 0.4627 | 0.4749 | 0.5910 | 0.8696 | 0.7541 | +0.0000 |
| TF-IDF + Domain (`StandardScaler`, `w=1.0`) | `C=0.1, cw=None` | 0.4889 | 0.4986 | 0.6186 | 0.8163 | 0.7742 | +0.0262 |
| TF-IDF + Domain (`log1p + StandardScaler`, `w=0.25`) | `C=0.15, cw=balanced` | 0.4901 | 0.4998 | 0.6186 | 0.8175 | 0.7714 | +0.0274 |

Only the single validation-selected winner was evaluated on the held-out test set.

## Before vs. After — Full Split Comparison

| Split | Run | Macro-F1 | Accuracy | QWK | MAE | ±1 Accuracy |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Train | E4 Baseline (TF-IDF only) | 0.6672 | 0.6734 | 0.7398 | 0.5432 | 0.8477 |
| Train | E8 After (TF-IDF + Domain) | 0.7021 | 0.7065 | 0.7703 | 0.4809 | 0.8666 |
| Val | E4 Baseline (TF-IDF only) | 0.4627 | 0.4749 | 0.5910 | 0.8696 | 0.7541 |
| Val | E8 After (TF-IDF + Domain) | 0.4901 | 0.4998 | 0.6186 | 0.8175 | 0.7714 |
| **Val Δ** | **E8 − E4** | **+0.0274** | **+0.0249** | **+0.0275** | **-0.0521** | **+0.0172** |
| Test | E4 Baseline (TF-IDF only) | 0.4310 | 0.4455 | 0.6012 | 0.8837 | 0.7578 |
| Test | E8 After (TF-IDF + Domain) | 0.4374 | 0.4503 | 0.6046 | 0.8729 | 0.7622 |
| **Test Δ** | **E8 − E4** | **+0.0064** | **+0.0048** | **+0.0034** | **-0.0108** | **+0.0044** |

*(Higher is better for Macro-F1, Accuracy, QWK, and ±1 Accuracy; lower is better for MAE.)*

## Per-Class Test Performance (Before vs. After)

| Class | Support | E4 Test Recall | E8 Test Recall | Δ Recall | E4 Test F1 | E8 Test F1 | Δ F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy` | 500 | 0.7140 | 0.7120 | -0.0020 | 0.6347 | 0.6312 | -0.0035 |
| `medium` | 500 | 0.3320 | 0.3400 | +0.0080 | 0.3677 | 0.3749 | +0.0072 |
| `medium_hard` | 500 | 0.2280 | 0.2560 | +0.0280 | 0.2705 | 0.2980 | +0.0276 |
| `hard` | 500 | 0.3400 | 0.3360 | -0.0040 | 0.3459 | 0.3443 | -0.0016 |
| `very_hard` | 494 | 0.6154 | 0.6093 | -0.0061 | 0.5362 | 0.5385 | +0.0023 |

## Top Domain Feature Weights (Selected LinearSVC)

Strongest positive and negative domain-feature coefficients per class (on the scaled domain block):

| Class | Top 3 Positive Domain Features | Top 3 Negative Domain Features |
| --- | --- | --- |
| `easy` | `f_sample_count` (+0.616), `f_sample_out_lines_max` (+0.345), `f_n_le_1e5` (+0.338) | `f_len_chars` (-0.818), `f_sample_in_lines_max` (-0.428), `f_out_is_multiline` (-0.425) |
| `medium` | `f_len_words` (+0.229), `f_out_is_int` (+0.138), `f_num_constraint_ineq` (+0.095) | `f_len_chars` (-0.347), `f_math_symbol_count` (-0.254), `f_has_mod_998244353` (-0.141) |
| `medium_hard` | `f_len_title_words` (+0.227), `f_len_sentences` (+0.169), `f_out_is_multiline` (+0.141) | `f_sample_count` (-0.317), `f_sample_in_lines_max` (-0.160), `f_len_words` (-0.134) |
| `hard` | `f_sample_in_lines_max` (+0.291), `f_len_chars` (+0.179), `f_len_words` (+0.133) | `f_sample_out_lines_max` (-0.130), `f_n_le_1e5` (-0.094), `f_has_mod_998244353` (-0.087) |
| `very_hard` | `f_len_chars` (+0.959), `f_has_mod_998244353` (+0.232), `f_math_symbol_count` (+0.228) | `f_len_words` (-0.470), `f_n_le_1e5` (-0.231), `f_len_sentences` (-0.217) |

## Error Analysis & Key Takeaways

- **Most frequent test confusions:** `hard` → `very_hard`: 170; `medium` → `easy`: 121; `medium_hard` → `medium`: 101; `very_hard` → `hard`: 94; `medium_hard` → `hard`: 92.
- **Overfitting gap (Train − Test Macro-F1):** `0.2647` (vs. E4's `0.2362`).
- **Tracker logged:** Appended `E8_tfidf_domain_linear_svm` to `results/experiment_tracker.csv` via `scripts/eval_utils.py`.
- **Saved artifacts:** `results/e8_tfidf_domain_svm/` (`metrics.json`, `val_grid_results.csv`, `selected_linear_svm.joblib`, `classification_report_test.txt`, `val_macro_f1_by_c.png`, `confusion_matrix_test.png`).
