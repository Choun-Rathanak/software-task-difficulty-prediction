# E4 — TF-IDF + SVM

Saved E2 title + description features; train/validation/test = 23189/2899/2899.
Selection: validation macro-F1, then QWK, then smaller C. Seed: 42.
Best LinearSVC: C=0.1, class_weight=balanced, max_iter=10000.
Convergence: 6/6 grid configurations converged.

| Model | Train macro-F1 | Train accuracy |
| --- | ---: | ---: |
| LinearSVC | 0.6657 | 0.6925 |
| RBF SVC | 0.7401 | 0.7527 |

| Model | Val macro-F1 | Val accuracy | Val ±1 | Val QWK | Test macro-F1 | Test accuracy | Test ±1 | Test QWK | Fit seconds | Val / test predict seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LinearSVC | 0.4530 | 0.5074 | 0.7699 | 0.6336 | 0.4411 | 0.4988 | 0.7613 | 0.6312 | 0.71 | 0.00 / 0.00 |
| RBF SVC (300-component TruncatedSVD fit on train only) | 0.4711 | 0.5074 | 0.7837 | 0.6432 | 0.4623 | 0.5012 | 0.7761 | 0.6384 | 47.76 | 5.51 / 5.46 |

RBF validation macro-F1 difference from LinearSVC: +0.0181. The validation split selects the model; small differences on one random split may be noise. Compare the fit and prediction times before accepting the extra cost.

Validation context: majority macro-F1=0.0952, accuracy=0.3122; logistic_regression macro-F1=0.4538, accuracy=0.5112.
Most frequent LinearSVC test confusions: hard → very_hard: 156; medium → easy: 145; medium_hard → very_hard: 111.
Feature caution: leading positive terms should be checked for source/format cues; a high coefficient does not show a causal difficulty signal.
The split is stratified random, not source-held-out; performance on unseen sources is unknown.
