# E10 — 5-Fold Stratified Cross-Validation: LinearSVC vs. RBF SVC (TF-IDF + Domain)

Leak-free 5-fold stratified cross-validation on `train + val` (`22,439` rows) with the held-out `test` split (`2,494` rows) strictly untouched until final one-time evaluation.

## Setup & Zero-Leakage Protocol

- **Development pool (`train + val`):** `22,439` rows (`19,946` train + `2,493` val), split via `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Held-out test split:** `2,494` rows (`data/processed/taco_test.csv`), never touched during CV tuning or model selection.
- **Per-fold leak-free transforms:** Inside every fold, `TfidfVectorizer` (exact E2 params: 10,000 unigrams+bigrams, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `stop_words='english'`), `StandardScaler` (after `log1p` on the 6 heavy-tailed E8 domain columns), and `TruncatedSVD(300)` (for RBF SVC) are fit **strictly on the fold's training split** (`~17,951` rows) and applied via `.transform()` to the fold's validation split (`~4,488` rows).
- **Fold SVD explained variance (300 components):** mean `31.48%` ± `0.05%` (full dev refit: `31.21%`).
- **LinearSVC CV grid (42 configs × 5 folds):** `C ∈ [0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0]`, `domain_weight ∈ [0.1, 0.25, 0.5]`, `class_weight ∈ {None, 'balanced'}` — all `42/42` configs converged across all folds.
- **RBF SVC CV grid (18 configs × 5 folds):** `C ∈ [1.0, 3.0, 10.0]`, `domain_weight ∈ [0.05, 0.1, 0.25]`, `class_weight ∈ {None, 'balanced'}`, `gamma='scale'`, `TruncatedSVD(300)` + scaled domain (`330` dense features).
- **Selection rule:** highest 5-fold CV mean Macro-F1, then CV mean QWK, then smaller `C`. Each winning model is refit once on full `dev` (`22,439` rows) and evaluated once on `test` (`2,494` rows).

## 5-Fold Cross-Validation Results (`train + val`, `22,439` rows)

| Model | Selected Config | CV Macro-F1 (mean ± std) | OOF Macro-F1 | CV Accuracy | CV QWK | CV MAE | CV ±1 Acc | Mean Fold Fit (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LinearSVC** | `C=0.2, cw=balanced, w=0.25` | **0.4562 ± 0.0095** | 0.4562 | 0.4661 ± 0.0096 | 0.6005 ± 0.0090 | 0.8596 ± 0.0176 | 0.7641 ± 0.0075 | 8.78 |
| **RBF SVC** | `C=3, cw=balanced, w=0.05` | **0.4835 ± 0.0055** | 0.4835 | 0.4879 ± 0.0055 | 0.6282 ± 0.0084 | 0.7991 ± 0.0111 | 0.7871 ± 0.0044 | 193.45 |

**Paired fold delta (RBF SVC − LinearSVC):** mean Macro-F1 = `+0.0273` ± `0.0049` (RBF wins `5/5` folds); mean QWK = `+0.0277` ± `0.0062` (RBF wins `5/5` folds).

### Fold-by-Fold Breakdown (Winners)

| Fold | LinearSVC F1 | RBF SVC F1 | Δ F1 (RBF − Lin) | LinearSVC QWK | RBF SVC QWK | Δ QWK (RBF − Lin) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fold 1 | 0.4494 | 0.4782 | +0.0288 | 0.5878 | 0.6241 | +0.0363 |
| Fold 2 | 0.4535 | 0.4850 | +0.0315 | 0.6014 | 0.6302 | +0.0288 |
| Fold 3 | 0.4714 | 0.4922 | +0.0208 | 0.6112 | 0.6356 | +0.0245 |
| Fold 4 | 0.4480 | 0.4797 | +0.0317 | 0.5961 | 0.6157 | +0.0196 |
| Fold 5 | 0.4587 | 0.4823 | +0.0235 | 0.6062 | 0.6353 | +0.0291 |

## Held-Out Test Evaluation (`2,494` untouched rows) — Comparison vs. Prior Holdout Runs

| Experiment | Model & Features | Split Protocol | Test Macro-F1 | Test Acc | Test QWK | Test MAE | Test ±1 Acc | Δ Test F1 vs E4 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E4 Baseline | LinearSVC (TF-IDF only) | Single 80/10/10 | 0.4310 | 0.4455 | 0.6012 | 0.8837 | 0.7578 | +0.0000 |
| E4 RBF | RBF SVC (SVD-300 TF-IDF only) | Single 80/10/10 | 0.4401 | 0.4427 | 0.5987 | 0.8621 | 0.7731 | +0.0092 |
| E8 Holdout | LinearSVC (TF-IDF + Domain) | Single 80/10/10 | 0.4374 | 0.4503 | 0.6046 | 0.8729 | 0.7622 | +0.0064 |
| **E10a (5-Fold CV)** | **LinearSVC (TF-IDF + Domain)** | 5-Fold CV → Refit dev | **0.4375** | 0.4495 | 0.6009 | 0.8765 | 0.7606 | +0.0065 |
| **E10b (5-Fold CV)** | **RBF SVC (SVD-300 + Domain)** | 5-Fold CV → Refit dev | **0.4712** | 0.4755 | 0.6476 | 0.7903 | 0.7979 | +0.0402 |

## Per-Class Held-Out Test Performance (LinearSVC vs. RBF SVC)

| Class | Support | LinearSVC Recall | RBF SVC Recall | LinearSVC F1 | RBF SVC F1 | Δ F1 (RBF − Lin) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `easy` | 500 | 0.7080 | 0.6900 | 0.6327 | 0.6559 | +0.0232 |
| `medium` | 500 | 0.3460 | 0.4060 | 0.3781 | 0.4301 | +0.0519 |
| `medium_hard` | 500 | 0.2700 | 0.3320 | 0.3086 | 0.3609 | +0.0523 |
| `hard` | 500 | 0.3200 | 0.3820 | 0.3323 | 0.3734 | +0.0411 |
| `very_hard` | 494 | 0.6053 | 0.5688 | 0.5358 | 0.5357 | -0.0001 |

## Overfitting & Runtime Diagnostics (Full Dev Refit → Held-Out Test)

- **LinearSVC:** Dev Macro-F1 = `0.7229`, CV Macro-F1 = `0.4562`, Test Macro-F1 = `0.4375` (Dev − Test gap = `0.2854`); full refit time = `5.57s`, test predict = `0.0010s`.
- **RBF SVC:** Dev Macro-F1 = `0.9419`, CV Macro-F1 = `0.4835`, Test Macro-F1 = `0.4712` (Dev − Test gap = `0.4707`); full refit time = `67.21s`, test predict = `5.51s` (`n_support=21,079` / `22,439`).
