"""Shared evaluation metrics, baseline locking, and experiment tracking."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLASS_ORDER = ["easy", "medium", "medium_hard", "hard", "very_hard"]
LABELS = list(range(5))

DEFAULT_BASELINE_METRICS = PROJECT_ROOT / "data/models/tfidf_svm/metrics.json"
DEFAULT_BASELINE_MD = PROJECT_ROOT / "results/baseline_locked.md"
DEFAULT_TRACKER_CSV = PROJECT_ROOT / "results/experiment_tracker.csv"
DEFAULT_E4_SUMMARY_MD = PROJECT_ROOT / "results/e4_tfidf_svm_summary.md"

BASELINE_EXPERIMENT_ID = "E4_linear_svm_baseline"

TRACKER_COLUMNS = [
    "experiment_id",
    "model",
    "seed",
    "train_rows",
    "val_rows",
    "test_rows",
    "val_macro_f1",
    "val_accuracy",
    "val_qwk",
    "val_mae",
    "val_adjacent_accuracy",
    "test_macro_f1",
    "test_accuracy",
    "test_qwk",
    "test_mae",
    "test_adjacent_accuracy",
    "test_recall_easy",
    "test_recall_medium",
    "test_recall_medium_hard",
    "test_recall_hard",
    "test_recall_very_hard",
    "delta_test_macro_f1",
    "delta_test_qwk",
    "delta_test_mae",
    "delta_test_adjacent_accuracy",
    "notes",
]


def evaluate(y_true, y_pred) -> dict:
    """One definition of every metric, reused for all baselines and models."""
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        cohen_kappa_score,
        confusion_matrix,
        f1_score,
        mean_absolute_error,
        precision_recall_fscore_support,
    )

    yt, yp = np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)
    p, r, f, support = precision_recall_fscore_support(
        yt, yp, labels=LABELS, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(yt, yp)),
        "macro_f1": float(f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(yt, yp, labels=LABELS, average="weighted", zero_division=0)),
        "macro_precision": float(np.mean(p)),
        "macro_recall": float(np.mean(r)),
        "per_class": {
            name: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(CLASS_ORDER)
        },
        "confusion_matrix": confusion_matrix(yt, yp, labels=LABELS).tolist(),
        "ordinal_mae": float(mean_absolute_error(yt, yp)),
        "adjacent_accuracy": float(np.mean(np.abs(yt - yp) <= 1)),
        "qwk": float(cohen_kappa_score(yt, yp, labels=LABELS, weights="quadratic")),
    }


def load_saved_e4_result(metrics_path: Path = DEFAULT_BASELINE_METRICS) -> dict:
    """Load the saved E4 metrics JSON and validate class ordering."""
    with Path(metrics_path).open(encoding="utf-8") as file:
        result = json.load(file)
    assert result["class_names"] == CLASS_ORDER, f"Unexpected class_names: {result['class_names']}"
    return result


def load_baseline_test_metrics(
    tracker_csv: Path = DEFAULT_TRACKER_CSV,
    metrics_path: Path = DEFAULT_BASELINE_METRICS,
) -> dict[str, float]:
    """Read locked test metrics from the tracker CSV, falling back to E4 metrics.json."""
    tracker_path = Path(tracker_csv)
    if tracker_path.exists():
        with tracker_path.open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                if row.get("experiment_id") == BASELINE_EXPERIMENT_ID:
                    return {
                        "macro_f1": float(row["test_macro_f1"]),
                        "qwk": float(row["test_qwk"]),
                        "ordinal_mae": float(row["test_mae"]),
                        "adjacent_accuracy": float(row["test_adjacent_accuracy"]),
                    }
    result = load_saved_e4_result(metrics_path)
    t = result["linear"]["test"]["metrics"]
    return {
        "macro_f1": float(t["macro_f1"]),
        "qwk": float(t["qwk"]),
        "ordinal_mae": float(t["ordinal_mae"]),
        "adjacent_accuracy": float(t["adjacent_accuracy"]),
    }


def _fmt(value: float) -> str:
    return f"{float(value):.4f}"


def _fmt_delta(value: float) -> str:
    return f"{float(value):+.4f}"


def build_tracker_row(
    experiment_id: str,
    model: str,
    seed: int,
    split_sizes: dict[str, int],
    val_metrics: dict,
    test_metrics: dict,
    baseline_test: dict[str, float] | None = None,
    notes: str = "",
) -> dict[str, str]:
    """Format one validation/test experiment row for results/experiment_tracker.csv."""
    base = baseline_test or test_metrics
    row = {
        "experiment_id": experiment_id,
        "model": model,
        "seed": str(seed),
        "train_rows": str(split_sizes["train"]),
        "val_rows": str(split_sizes["val"]),
        "test_rows": str(split_sizes["test"]),
        "val_macro_f1": _fmt(val_metrics["macro_f1"]),
        "val_accuracy": _fmt(val_metrics["accuracy"]),
        "val_qwk": _fmt(val_metrics["qwk"]),
        "val_mae": _fmt(val_metrics["ordinal_mae"]),
        "val_adjacent_accuracy": _fmt(val_metrics["adjacent_accuracy"]),
        "test_macro_f1": _fmt(test_metrics["macro_f1"]),
        "test_accuracy": _fmt(test_metrics["accuracy"]),
        "test_qwk": _fmt(test_metrics["qwk"]),
        "test_mae": _fmt(test_metrics["ordinal_mae"]),
        "test_adjacent_accuracy": _fmt(test_metrics["adjacent_accuracy"]),
        "delta_test_macro_f1": _fmt_delta(test_metrics["macro_f1"] - base["macro_f1"]),
        "delta_test_qwk": _fmt_delta(test_metrics["qwk"] - base["qwk"]),
        "delta_test_mae": _fmt_delta(test_metrics["ordinal_mae"] - base["ordinal_mae"]),
        "delta_test_adjacent_accuracy": _fmt_delta(
            test_metrics["adjacent_accuracy"] - base["adjacent_accuracy"]
        ),
        "notes": notes,
    }
    for name in CLASS_ORDER:
        row[f"test_recall_{name}"] = _fmt(test_metrics["per_class"][name]["recall"])
    return row


def log_experiment(
    experiment_id: str,
    model: str,
    val_metrics: dict,
    test_metrics: dict,
    split_sizes: dict[str, int],
    seed: int = 42,
    notes: str = "",
    tracker_csv: Path = DEFAULT_TRACKER_CSV,
    baseline_metrics_path: Path = DEFAULT_BASELINE_METRICS,
) -> dict[str, str]:
    """Upsert an experiment row into results/experiment_tracker.csv."""
    tracker_path = Path(tracker_csv)
    tracker_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_test = (
        test_metrics
        if experiment_id == BASELINE_EXPERIMENT_ID
        else load_baseline_test_metrics(tracker_path, baseline_metrics_path)
    )
    new_row = build_tracker_row(
        experiment_id=experiment_id,
        model=model,
        seed=seed,
        split_sizes=split_sizes,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        baseline_test=baseline_test,
        notes=notes,
    )

    rows: list[dict[str, str]] = []
    replaced = False
    if tracker_path.exists():
        with tracker_path.open(encoding="utf-8", newline="") as file:
            for existing in csv.DictReader(file):
                if existing.get("experiment_id") == experiment_id:
                    rows.append(new_row)
                    replaced = True
                else:
                    rows.append(existing)
    if not replaced:
        rows.append(new_row)

    with tracker_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=TRACKER_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return new_row


def write_baseline_report(result: dict, path: Path = DEFAULT_BASELINE_MD) -> None:
    """Write the locked E4 LinearSVC baseline reference table."""
    best = result["best_hyperparameters"]
    sizes = result["split_sizes"]
    val_m = result["linear"]["val"]["metrics"]
    test_m = result["linear"]["test"]["metrics"]
    train_m = result["linear"]["train"]["metrics"]

    lines = [
        "# Locked Baseline — E4 TF-IDF + LinearSVC",
        "",
        "Reference run used for comparing every subsequent feature, ordinal, embedding, or model step.",
        "",
        f"- **Experiment ID:** `{BASELINE_EXPERIMENT_ID}`",
        f"- **Model:** `LinearSVC(C={best['C']}, class_weight={best['class_weight']}, max_iter={best['max_iter']}, random_state={result['seed']})`",
        "- **Features:** Saved E2 TF-IDF (`title` + `description`, 10,000 unigrams + bigrams, `stop_words='english'`, `sublinear_tf=True`)",
        f"- **Splits:** `data/processed/taco_{{train,val,test}}.csv` — train/val/test = `{sizes['train']} / {sizes['val']} / {sizes['test']}` (stratified 80/10/10, `seed={result['seed']}`)",
        f"- **Selection rule:** {result['selection']}",
        "- **Source artifact:** `data/models/tfidf_svm/metrics.json`",
        "",
        "## Summary metrics",
        "",
        "| Split | Rows | Macro F1 | Accuracy | QWK | MAE | ±1 Accuracy |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Train | {sizes['train']} | {train_m['macro_f1']:.4f} | {train_m['accuracy']:.4f} | {train_m['qwk']:.4f} | {train_m['ordinal_mae']:.4f} | {train_m['adjacent_accuracy']:.4f} |",
        f"| Validation | {sizes['val']} | {val_m['macro_f1']:.4f} | {val_m['accuracy']:.4f} | {val_m['qwk']:.4f} | {val_m['ordinal_mae']:.4f} | {val_m['adjacent_accuracy']:.4f} |",
        f"| Test | {sizes['test']} | {test_m['macro_f1']:.4f} | {test_m['accuracy']:.4f} | {test_m['qwk']:.4f} | {test_m['ordinal_mae']:.4f} | {test_m['adjacent_accuracy']:.4f} |",
        "",
        "## Per-class recall (and F1)",
        "",
        "| Class | Val Recall | Val F1 | Val Support | Test Recall | Test F1 | Test Support |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in CLASS_ORDER:
        vp = val_m["per_class"][name]
        tp = test_m["per_class"][name]
        lines.append(
            f"| `{name}` | {vp['recall']:.4f} | {vp['f1']:.4f} | {vp['support']} | "
            f"{tp['recall']:.4f} | {tp['f1']:.4f} | {tp['support']} |"
        )
    lines.extend([
        "",
        "## Comparison protocol",
        "",
        "- Reuse the exact same `taco_train.csv`, `taco_val.csv`, and `taco_test.csv` splits and `seed=42`.",
        "- Select hyperparameters strictly on validation; evaluate on test once per completed experiment.",
        "- Log each new experiment via `scripts/eval_utils.py` (`log_experiment`) into `results/experiment_tracker.csv` to track deltas against this row (higher is better for Macro F1, QWK, and ±1 Accuracy; lower is better for MAE).",
        "",
    ])
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_e4_summary(result: dict, path: Path = DEFAULT_E4_SUMMARY_MD) -> None:
    """Write report-ready E4 summary values from the saved experiment only."""

    def row(name: str, item: dict) -> str:
        v, t = item["val"]["metrics"], item["test"]["metrics"]
        return (
            f"| {name} | {v['macro_f1']:.4f} | {v['accuracy']:.4f} | "
            f"{v['adjacent_accuracy']:.4f} | {v['qwk']:.4f} | {v['ordinal_mae']:.4f} | "
            f"{t['macro_f1']:.4f} | {t['accuracy']:.4f} | "
            f"{t['adjacent_accuracy']:.4f} | {t['qwk']:.4f} | {t['ordinal_mae']:.4f} | "
            f"{item['training_seconds']:.2f} | "
            f"{item['val']['inference_seconds']:.2f} / {item['test']['inference_seconds']:.2f} |"
        )

    best = result["best_hyperparameters"]
    rbf = result["rbf"]
    linear_val = result["linear"]["val"]["metrics"]
    linear_test = result["linear"]["test"]["metrics"]
    cm = linear_test["confusion_matrix"]
    pairs = [
        (int(cm[i][j]), CLASS_ORDER[i], CLASS_ORDER[j])
        for i in LABELS
        for j in LABELS
        if i != j
    ]
    pairs.sort(reverse=True)

    val_test_header = (
        "| Model | Val macro-F1 | Val accuracy | Val ±1 | Val QWK | Val MAE | "
        "Test macro-F1 | Test accuracy | Test ±1 | Test QWK | Test MAE | "
        "Fit seconds | Val / test predict seconds |"
    )
    lines = [
        "# E4 — TF-IDF + SVM",
        "",
        "Saved E2 title + description features; train/validation/test = "
        + "/".join(str(result["split_sizes"][s]) for s in ("train", "val", "test"))
        + ".",
        f"Selection: {result['selection']}. Seed: {result['seed']}.",
        f"Best LinearSVC: C={best['C']}, class_weight={best['class_weight']}, max_iter={best['max_iter']}.",
        f"Convergence: {sum(bool(g['converged']) for g in result['grid_results'])}/6 grid configurations converged.",
        "",
        "| Model | Train macro-F1 | Train accuracy |",
        "| --- | ---: | ---: |",
        f"| LinearSVC | {result['linear']['train']['metrics']['macro_f1']:.4f} | {result['linear']['train']['metrics']['accuracy']:.4f} |",
        "",
        val_test_header,
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        row("LinearSVC", result["linear"]),
    ]
    if rbf["status"] == "completed":
        lines.insert(
            lines.index(val_test_header) - 1,
            f"| RBF SVC | {rbf['train']['metrics']['macro_f1']:.4f} | {rbf['train']['metrics']['accuracy']:.4f} |",
        )
        lines.append(row("RBF SVC (" + rbf["feature_space"] + ")", rbf))
        delta = rbf["val"]["metrics"]["macro_f1"] - linear_val["macro_f1"]
        lines.append(
            f"\nRBF validation macro-F1 difference from LinearSVC: {delta:+.4f}. "
            "The validation split selects the model; small differences on one random split may be noise. "
            "Compare the fit and prediction times before accepting the extra cost."
        )
    else:
        lines.append(f"\nRBF: skipped — {rbf['reason']}.")

    lines.extend([
        "",
        "### LinearSVC per-class recall",
        "",
        "| Class | Val recall | Test recall | Test F1 | Test support |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name in CLASS_ORDER:
        vp = linear_val["per_class"][name]
        tp = linear_test["per_class"][name]
        lines.append(
            f"| {name} | {vp['recall']:.4f} | {tp['recall']:.4f} | {tp['f1']:.4f} | {tp['support']} |"
        )

    lines.extend([
        "",
        "Validation context: "
        + "; ".join(
            f"{name} macro-F1={entry['val']['metrics']['macro_f1']:.4f}, "
            f"accuracy={entry['val']['metrics']['accuracy']:.4f}"
            for name, entry in result["baselines"].items()
        )
        + ".",
        "Most frequent LinearSVC test confusions: "
        + "; ".join(f"{actual} → {predicted}: {count}" for count, actual, predicted in pairs[:3])
        + ".",
        "Feature caution: leading positive terms should be checked for source/format cues; "
        "a high coefficient does not show a causal difficulty signal.",
        "The split is stratified random, not source-held-out; performance on unseen sources is unknown.",
        "",
    ])
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def lock_baseline(
    metrics_path: Path = DEFAULT_BASELINE_METRICS,
    baseline_md: Path = DEFAULT_BASELINE_MD,
    tracker_csv: Path = DEFAULT_TRACKER_CSV,
    e4_summary_md: Path | None = DEFAULT_E4_SUMMARY_MD,
) -> dict[str, str]:
    """Lock the saved E4 LinearSVC run into results/ reports and experiment_tracker.csv."""
    result = load_saved_e4_result(metrics_path)
    best = result["best_hyperparameters"]
    write_baseline_report(result, baseline_md)
    if e4_summary_md is not None:
        write_e4_summary(result, e4_summary_md)
    model_label = f"LinearSVC (C={best['C']}, class_weight={best['class_weight']})"
    return log_experiment(
        experiment_id=BASELINE_EXPERIMENT_ID,
        model=model_label,
        val_metrics=result["linear"]["val"]["metrics"],
        test_metrics=result["linear"]["test"]["metrics"],
        split_sizes=result["split_sizes"],
        seed=result["seed"],
        notes="Locked E4 baseline on saved E2 TF-IDF (10k, unigrams+bigrams, english stopwords)",
        tracker_csv=tracker_csv,
        baseline_metrics_path=metrics_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock-baseline",
        action="store_true",
        help="Write results/baseline_locked.md, update results/e4_tfidf_svm_summary.md, and seed results/experiment_tracker.csv from saved E4 metrics.json.",
    )
    parser.add_argument("--metrics-json", type=Path, default=DEFAULT_BASELINE_METRICS)
    parser.add_argument("--baseline-md", type=Path, default=DEFAULT_BASELINE_MD)
    parser.add_argument("--tracker-csv", type=Path, default=DEFAULT_TRACKER_CSV)
    parser.add_argument("--e4-summary-md", type=Path, default=DEFAULT_E4_SUMMARY_MD)
    parser.add_argument(
        "--skip-e4-summary",
        action="store_true",
        help="Do not rewrite results/e4_tfidf_svm_summary.md when locking the baseline.",
    )
    args = parser.parse_args()
    if args.lock_baseline:
        summary_target = None if args.skip_e4_summary else args.e4_summary_md
        row = lock_baseline(
            metrics_path=args.metrics_json,
            baseline_md=args.baseline_md,
            tracker_csv=args.tracker_csv,
            e4_summary_md=summary_target,
        )
        print(
            f"Locked {row['experiment_id']}: test Macro F1={row['test_macro_f1']}, "
            f"QWK={row['test_qwk']}, MAE={row['test_mae']}, ±1={row['test_adjacent_accuracy']}"
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
