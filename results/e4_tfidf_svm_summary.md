# E4 — TF-IDF + SVM

Saved E2 title + description features; train/validation/test = 19946/2493/2494.
Selection: validation macro-F1, then QWK, then smaller C. Seed: 42.
Best LinearSVC: C=0.1, class_weight=None, max_iter=10000.
Convergence: 6/6 grid configurations converged.

| Model | Train macro-F1 | Train accuracy |
| --- | ---: | ---: |
| LinearSVC | 0.6672 | 0.6734 |
| RBF SVC | 0.9902 | 0.9902 |

| Model | Val macro-F1 | Val accuracy | Val ±1 | Val QWK | Val MAE | Test macro-F1 | Test accuracy | Test ±1 | Test QWK | Test MAE | Fit seconds | Val / test predict seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LinearSVC | 0.4627 | 0.4749 | 0.7541 | 0.5910 | 0.8696 | 0.4310 | 0.4455 | 0.7578 | 0.6012 | 0.8837 | 0.73 | 0.00 / 0.00 |
| RBF SVC (300-component TruncatedSVD fit on train only) | 0.4599 | 0.4617 | 0.7706 | 0.5869 | 0.8536 | 0.4401 | 0.4427 | 0.7731 | 0.5987 | 0.8621 | 54.79 | 5.04 / 5.04 |

RBF validation macro-F1 difference from LinearSVC: -0.0028. The validation split selects the model; small differences on one random split may be noise. Compare the fit and prediction times before accepting the extra cost.

### LinearSVC per-class recall

| Class | Val recall | Test recall | Test F1 | Test support |
| --- | ---: | ---: | ---: | ---: |
| easy | 0.6700 | 0.7140 | 0.6347 | 500 |
| medium | 0.4220 | 0.3320 | 0.3677 | 500 |
| medium_hard | 0.2460 | 0.2280 | 0.2705 | 500 |
| hard | 0.3980 | 0.3400 | 0.3459 | 500 |
| very_hard | 0.6410 | 0.6154 | 0.5362 | 494 |

Validation context: majority macro-F1=0.0668, accuracy=0.2006; logistic_regression macro-F1=0.4655, accuracy=0.4709.
Most frequent LinearSVC test confusions: hard → very_hard: 176; medium → easy: 116; medium_hard → medium: 108.
Feature caution: leading positive terms should be checked for source/format cues; a high coefficient does not show a causal difficulty signal.
The split is stratified random, not source-held-out; performance on unseen sources is unknown.
