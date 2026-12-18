# Locked Baseline — E4 TF-IDF + LinearSVC

Reference run used for comparing every subsequent feature, ordinal, embedding, or model step.

- **Experiment ID:** `E4_linear_svm_baseline`
- **Model:** `LinearSVC(C=0.1, class_weight=None, max_iter=10000, random_state=42)`
- **Features:** Saved E2 TF-IDF (`title` + `description`, 10,000 unigrams + bigrams, `stop_words='english'`, `sublinear_tf=True`)
- **Splits:** `data/processed/taco_{train,val,test}.csv` — train/val/test = `19946 / 2493 / 2494` (stratified 80/10/10, `seed=42`)
- **Selection rule:** validation macro-F1, then QWK, then smaller C
- **Source artifact:** `data/models/tfidf_svm/metrics.json`

## Summary metrics

| Split | Rows | Macro F1 | Accuracy | QWK | MAE | ±1 Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 19946 | 0.6672 | 0.6734 | 0.7398 | 0.5432 | 0.8477 |
| Validation | 2493 | 0.4627 | 0.4749 | 0.5910 | 0.8696 | 0.7541 |
| Test | 2494 | 0.4310 | 0.4455 | 0.6012 | 0.8837 | 0.7578 |

## Per-class recall (and F1)

| Class | Val Recall | Val F1 | Val Support | Test Recall | Test F1 | Test Support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy` | 0.6700 | 0.6074 | 500 | 0.7140 | 0.6347 | 500 |
| `medium` | 0.4220 | 0.4306 | 500 | 0.3320 | 0.3677 | 500 |
| `medium_hard` | 0.2460 | 0.3056 | 500 | 0.2280 | 0.2705 | 500 |
| `hard` | 0.3980 | 0.4154 | 500 | 0.3400 | 0.3459 | 500 |
| `very_hard` | 0.6410 | 0.5544 | 493 | 0.6154 | 0.5362 | 494 |

## Comparison protocol

- Reuse the exact same `taco_train.csv`, `taco_val.csv`, and `taco_test.csv` splits and `seed=42`.
- Select hyperparameters strictly on validation; evaluate on test once per completed experiment.
- Log each new experiment via `scripts/eval_utils.py` (`log_experiment`) into `results/experiment_tracker.csv` to track deltas against this row (higher is better for Macro F1, QWK, and ±1 Accuracy; lower is better for MAE).
