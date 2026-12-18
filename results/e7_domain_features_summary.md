# E7 — Domain Feature Extraction Summary

Hand-crafted competitive programming domain features extracted from `title`, `description`, and `sample_io` (excluding `problem_class` and `problem_score`).

- **Extractor script:** `scripts/domain_features.py` (tested via `tests/test_domain_features.py`)
- **Notebook:** `notebooks/08_domain_feature_extraction.ipynb`
- **Input splits:** `data/processed/taco_{train,val,test}.csv` — train/val/test = `19946 / 2493 / 2494`
- **Saved outputs (unscaled):** `data/features/domain/X_{train,val,test}_domain.csv`, `feature_names.json`, `domain_metadata.json`
- **Feature count:** `30` (`18` binary flags + `12` numeric/count features)
- **Constraint regex coverage (`f_max_exp10 > 0` on train):** `54.73%`
- **Always-0 flags:** `None`
- **Always-1 flags:** `None`

## Split Alignment & Integrity Check

| Split | Split CSV Rows | Domain CSV Shape | TF-IDF NPZ Shape | NaN / Inf | Row Order |
| --- | ---: | --- | --- | ---: | --- |
| train | 19,946 | `19,946 x 30` | `19,946 x 10,000` | 0 | EXACT |
| val | 2,493 | `2,493 x 30` | `2,493 x 10,000` | 0 | EXACT |
| test | 2,494 | `2,494 x 30` | `2,494 x 10,000` | 0 | EXACT |

## Binary Flag Activation Rates (Train Split, n = 19,946)

| Feature | Train Mean | Active (%) | Easy (%) | Medium (%) | Med-Hard (%) | Hard (%) | Very Hard (%) | Spearman ρ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f_n_le_20` | 0.0541 | 5.41% | 4.1% | 3.0% | 4.5% | 6.0% | 9.5% | +0.0862 |
| `f_n_le_1e3` | 0.2327 | 23.27% | 28.2% | 16.7% | 19.7% | 25.4% | 26.5% | +0.0169 |
| `f_n_le_1e5` | 0.4007 | 40.07% | 43.4% | 32.2% | 37.0% | 45.6% | 42.3% | +0.0320 |
| `f_n_ge_1e9` | 0.0542 | 5.42% | 6.3% | 5.1% | 6.4% | 5.5% | 3.8% | -0.0292 |
| `f_has_mod_1e9_7` | 0.0583 | 5.83% | 1.6% | 5.0% | 6.6% | 7.0% | 9.1% | +0.1023 |
| `f_has_mod_998244353` | 0.0274 | 2.74% | 0.1% | 0.5% | 1.4% | 3.2% | 8.6% | +0.1707 |
| `f_has_mod_any` | 0.0957 | 9.57% | 2.0% | 6.2% | 8.9% | 11.6% | 19.3% | +0.1911 |
| `f_kw_graph` | 0.1379 | 13.79% | 4.0% | 12.3% | 12.4% | 17.5% | 22.8% | +0.1750 |
| `f_kw_tree` | 0.0660 | 6.60% | 2.2% | 5.7% | 6.1% | 8.3% | 10.7% | +0.1115 |
| `f_kw_query` | 0.0609 | 6.09% | 1.9% | 4.6% | 5.9% | 7.6% | 10.5% | +0.1189 |
| `f_kw_probability` | 0.0363 | 3.63% | 2.7% | 2.5% | 3.1% | 4.0% | 5.9% | +0.0594 |
| `f_kw_expected` | 0.0080 | 0.80% | 0.1% | 0.4% | 0.5% | 1.0% | 2.1% | +0.0718 |
| `f_kw_interactive` | 0.0097 | 0.97% | 0.1% | 0.4% | 0.8% | 1.2% | 2.5% | +0.0814 |
| `f_kw_geometry` | 0.1644 | 16.44% | 10.8% | 13.5% | 17.3% | 20.0% | 20.7% | +0.1010 |
| `f_out_is_yesno` | 0.0471 | 4.71% | 7.2% | 4.6% | 4.5% | 3.8% | 3.5% | -0.0545 |
| `f_out_is_int` | 0.3439 | 34.39% | 27.1% | 40.0% | 34.4% | 35.9% | 34.6% | +0.0328 |
| `f_out_is_float` | 0.0443 | 4.43% | 2.2% | 3.4% | 4.2% | 6.7% | 5.7% | +0.0706 |
| `f_out_is_multiline` | 0.3492 | 34.92% | 28.8% | 31.2% | 34.1% | 38.5% | 42.2% | +0.1013 |

## Continuous & Count Features (Train Split, Unscaled)

| Feature | Non-zero (%) | Median | Mean | 95th %ile | 99th %ile | Max | Spearman ρ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f_max_exp10` | 54.7% | 3.18 | 98.11 | 12.00 | 19.99 | 500000.0 | +0.1336 |
| `f_max_exp2` | 1.6% | 0.00 | 15.50 | 0.00 | 4.00 | 200000.0 | +0.0329 |
| `f_num_constraint_ineq` | 66.4% | 3.00 | 4.04 | 12.00 | 18.00 | 338.0 | +0.1620 |
| `f_math_symbol_count` | 92.4% | 11.00 | 14.16 | 39.00 | 60.00 | 675.0 | +0.1815 |
| `f_len_chars` | 100.0% | 1103.50 | 1131.49 | 2000.00 | 2009.00 | 2038.0 | +0.2729 |
| `f_len_words` | 100.0% | 212.00 | 217.08 | 390.00 | 416.00 | 640.0 | +0.2636 |
| `f_len_sentences` | 100.0% | 11.00 | 11.66 | 22.00 | 26.55 | 41.0 | +0.2436 |
| `f_len_title_words` | 100.0% | 3.00 | 3.42 | 10.00 | 12.00 | 19.0 | +0.0221 |
| `f_sample_count` | 92.3% | 2.00 | 1.57 | 2.00 | 2.00 | 2.0 | -0.0832 |
| `f_sample_in_lines_max` | 89.0% | 3.00 | 5.10 | 18.00 | 31.00 | 100.0 | +0.1739 |
| `f_sample_out_lines_max` | 92.0% | 1.00 | 2.76 | 10.00 | 24.00 | 101.0 | +0.0641 |
| `f_sample_max_number_log10` | 88.2% | 1.08 | 2.78 | 9.05 | 18.00 | 200.0 | +0.0915 |

## Key Takeaways for Downstream Modeling

- **Strongest positive difficulty signals (train Spearman ρ):** `f_len_chars` (+0.273), `f_len_words` (+0.264), `f_len_sentences` (+0.244), `f_has_mod_any` (+0.191), `f_math_symbol_count` (+0.181), `f_kw_graph` (+0.175), `f_sample_in_lines_max` (+0.174), `f_has_mod_998244353` (+0.171).
- **Strongest negative difficulty signals (train Spearman ρ):** `f_sample_count` (-0.083), `f_out_is_yesno` (-0.054), `f_n_ge_1e9` (-0.029).
- **Modulo & algorithmic cues separate hard problems cleanly:** For example, `f_has_mod_998244353` rises from `0.07%` on `easy` to `8.64%` on `very_hard`, and `f_kw_graph` rises from `4.05%` to `22.78%`.
- **Scaling recommendation (fit on train only):** `f_max_exp10` (99th percentile `19.99`, max `500000.0` from big-integer digit-string problems) and `f_max_exp2` (99th percentile `4.0`, max `200000.0`) are heavily right-tailed. When combining with TF-IDF for linear models (`LinearSVC` / `LogisticRegression`), consider applying `np.log1p` (or train-fit clipping) before fitting `StandardScaler` on `X_train_domain` only, then stacking via `scipy.sparse.hstack`.
- **Zero data leakage:** No scaler was fitted here, and all class-stratified summaries above use `taco_train.csv` exclusively.
