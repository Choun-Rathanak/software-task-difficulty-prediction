"""E8: Join saved TF-IDF with scaled domain features and retrain LinearSVC."""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
from joblib import Parallel, delayed
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

try:
    from eval_utils import (
        BASELINE_EXPERIMENT_ID,
        CLASS_ORDER,
        DEFAULT_BASELINE_METRICS,
        DEFAULT_TRACKER_CSV,
        LABELS,
        PROJECT_ROOT,
        evaluate,
        load_saved_e4_result,
        log_experiment,
    )
except ImportError:
    from scripts.eval_utils import (
        BASELINE_EXPERIMENT_ID,
        CLASS_ORDER,
        DEFAULT_BASELINE_METRICS,
        DEFAULT_TRACKER_CSV,
        LABELS,
        PROJECT_ROOT,
        evaluate,
        load_saved_e4_result,
        log_experiment,
    )


EXPERIMENT_ID = "E8_tfidf_domain_linear_svm"
C_GRID: tuple[float, ...] = (0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0, 2.0)
CLASS_WEIGHTS: tuple[str | None, ...] = (None, "balanced")
DOMAIN_WEIGHTS: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0)
HEAVY_TAILED_COLS: tuple[str, ...] = (
    "f_max_exp10",
    "f_max_exp2",
    "f_sample_in_lines_max",
    "f_sample_out_lines_max",
    "f_num_constraint_ineq",
    "f_math_symbol_count",
)


def load_aligned_data(
    tfidf_dir: Path,
    domain_dir: Path,
    splits_dir: Path,
) -> tuple[dict[str, sparse.csr_matrix], dict[str, pd.DataFrame], dict[str, np.ndarray], list[str], list[str]]:
    """Load TF-IDF, domain CSVs, and labels with strict row/label alignment checks."""
    tfidf_dir = Path(tfidf_dir)
    domain_dir = Path(domain_dir)
    splits_dir = Path(splits_dir)

    with (tfidf_dir / "tfidf_metadata.json").open(encoding="utf-8") as file:
        tfidf_meta = json.load(file)
    with (splits_dir / "label_mapping.json").open(encoding="utf-8") as file:
        mapping = json.load(file)
    assert tfidf_meta["class_order"] == CLASS_ORDER
    assert mapping["label_to_id"] == {c: i for i, c in enumerate(CLASS_ORDER)}

    vectorizer = joblib.load(tfidf_dir / "tfidf_vectorizer.joblib")
    tfidf_names = [str(name) for name in vectorizer.get_feature_names_out()]

    with (domain_dir / "feature_names.json").open(encoding="utf-8") as file:
        expected_domain_names = json.load(file)

    x_tfidf: dict[str, sparse.csr_matrix] = {}
    x_domain: dict[str, pd.DataFrame] = {}
    y: dict[str, np.ndarray] = {}

    for split in ("train", "val", "test"):
        x_tf = sparse.load_npz(tfidf_dir / f"X_{split}_tfidf.npz").tocsr()
        dom_df = pd.read_csv(domain_dir / f"X_{split}_domain.csv")
        split_df = pd.read_csv(splits_dir / f"taco_{split}.csv", usecols=["problem_class"])

        raw_y = np.load(tfidf_dir / f"y_{split}.npy", allow_pickle=False)
        y_from_npy = np.array([mapping["label_to_id"][str(v)] for v in raw_y], dtype=int)
        y_from_csv = np.array(
            [mapping["label_to_id"][str(v)] for v in split_df["problem_class"].tolist()],
            dtype=int,
        )

        assert x_tf.shape[0] == len(dom_df) == len(split_df) == len(y_from_npy), (
            f"{split} row count mismatch: tfidf={x_tf.shape[0]}, "
            f"domain={len(dom_df)}, csv={len(split_df)}, y={len(y_from_npy)}"
        )
        assert np.array_equal(y_from_npy, y_from_csv), f"{split} label order mismatch between y_*.npy and split CSV"
        assert x_tf.shape[1] == len(tfidf_names), f"{split} TF-IDF feature count mismatch"
        assert list(dom_df.columns) == expected_domain_names, f"{split} domain feature columns mismatch"
        assert not dom_df.isna().any().any(), f"{split} domain features contain NaN"
        assert np.isfinite(dom_df.to_numpy(dtype=float)).all(), f"{split} domain features contain Inf"
        assert set(y_from_npy) == set(LABELS), f"{split} missing class labels"

        x_tfidf[split] = x_tf
        x_domain[split] = dom_df
        y[split] = y_from_npy

    return x_tfidf, x_domain, y, tfidf_names, list(expected_domain_names)


def preprocess_domain_block(
    x_domain: dict[str, pd.DataFrame],
    use_log1p: bool,
) -> tuple[dict[str, sparse.csr_matrix], StandardScaler]:
    """Fit StandardScaler on train domain features only, then transform val and test."""
    transformed: dict[str, np.ndarray] = {}
    for split, df in x_domain.items():
        work = df.copy()
        if use_log1p:
            for col in HEAVY_TAILED_COLS:
                if col in work.columns:
                    work[col] = np.log1p(np.clip(work[col].to_numpy(dtype=float), a_min=0.0, a_max=None))
        transformed[split] = work.to_numpy(dtype=float)

    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(transformed["train"])
    scaled_val = scaler.transform(transformed["val"])
    scaled_test = scaler.transform(transformed["test"])

    return (
        {
            "train": sparse.csr_matrix(scaled_train),
            "val": sparse.csr_matrix(scaled_val),
            "test": sparse.csr_matrix(scaled_test),
        },
        scaler,
    )


def combine_features(
    x_tfidf: dict[str, sparse.csr_matrix],
    x_dom_scaled: dict[str, sparse.csr_matrix],
    domain_weight: float,
) -> dict[str, sparse.csr_matrix]:
    """Horizontally stack TF-IDF and scaled domain matrices with scipy.sparse.hstack."""
    return {
        split: sparse.hstack(
            [x_tfidf[split], x_dom_scaled[split] * float(domain_weight)],
            format="csr",
        )
        for split in ("train", "val", "test")
    }


def fit_timed(model: LinearSVC, x: sparse.csr_matrix, y: np.ndarray) -> tuple[float, bool, list[str], list[int]]:
    """Fit model while recording runtime and convergence warnings."""
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    seconds = time.perf_counter() - start
    convergence_warnings = [
        str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)
    ]
    n_iter = np.atleast_1d(getattr(model, "n_iter_", []))
    converged = not convergence_warnings and (
        not n_iter.size or bool(np.all(n_iter < model.max_iter))
    )
    return seconds, converged, convergence_warnings, [int(v) for v in n_iter.tolist()]


def _eval_svm_config(
    x_tr: sparse.csr_matrix,
    y_tr: np.ndarray,
    x_val: sparse.csr_matrix,
    y_val: np.ndarray,
    preproc_name: str,
    dom_w: float,
    c_val: float,
    cw: str | None,
    seed: int,
) -> dict[str, Any]:
    """Fit and validate one LinearSVC configuration (process-safe worker)."""
    max_iter = 10000
    while True:
        model = LinearSVC(
            C=c_val,
            class_weight=cw,
            max_iter=max_iter,
            random_state=seed,
        )
        train_sec, converged, warn_msgs, n_iter = fit_timed(model, x_tr, y_tr)
        if converged or max_iter >= 50000:
            break
        max_iter = 50000
    val_pred, val_infer = predict_timed(model, x_val)
    val_m = evaluate(y_val, val_pred)
    return {
        "preprocessing": preproc_name,
        "domain_weight": float(dom_w),
        "C": float(c_val),
        "class_weight": cw,
        "class_weight_label": str(cw),
        "max_iter": int(max_iter),
        "converged": bool(converged),
        "n_iter": n_iter,
        "warnings": warn_msgs,
        "train_seconds": float(train_sec),
        "val_inference_seconds": float(val_infer),
        "val_accuracy": float(val_m["accuracy"]),
        "val_macro_f1": float(val_m["macro_f1"]),
        "val_weighted_f1": float(val_m["weighted_f1"]),
        "val_ordinal_mae": float(val_m["ordinal_mae"]),
        "val_adjacent_accuracy": float(val_m["adjacent_accuracy"]),
        "val_qwk": float(val_m["qwk"]),
    }


def predict_timed(model: LinearSVC, x: sparse.csr_matrix) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    pred = model.predict(x)
    return pred, time.perf_counter() - start


def plot_val_grid(grid_df: pd.DataFrame, out_dir: Path, best_variant: str, best_weight: float) -> None:
    """Plot validation Macro-F1 across C for plain StandardScaler vs best log1p+weighted variant."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)

    plain = grid_df[(grid_df["preprocessing"] == "standard") & (grid_df["domain_weight"] == 1.0)]
    for cw, grp in plain.groupby("class_weight_label"):
        grp = grp.sort_values("C")
        axes[0].plot(grp["C"], grp["val_macro_f1"], marker="o", label=f"class_weight={cw}")
    axes[0].set(
        xscale="log",
        xlabel="C",
        ylabel="Validation Macro-F1",
        title="Plain StandardScaler (w=1.0)",
    )
    axes[0].axhline(0.4627, color="gray", linestyle="--", linewidth=1, label="E4 Baseline Val (0.4627)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    log_sub = grid_df[grid_df["preprocessing"] == "log1p_standard"]
    best_cw_for_plot = (
        grid_df.iloc[0]["class_weight_label"]
        if not grid_df.empty
        else "None"
    )
    sub = log_sub[log_sub["class_weight_label"] == best_cw_for_plot]
    for w_val, grp in sub.groupby("domain_weight"):
        grp = grp.sort_values("C")
        marker = "s" if (best_variant == "log1p_standard" and float(w_val) == float(best_weight)) else "o"
        axes[1].plot(grp["C"], grp["val_macro_f1"], marker=marker, label=f"w={w_val:g}")
    axes[1].set(
        xscale="log",
        xlabel="C",
        title=f"log1p + StandardScaler (class_weight={best_cw_for_plot})",
    )
    axes[1].axhline(0.4627, color="gray", linestyle="--", linewidth=1, label="E4 Baseline Val (0.4627)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "val_macro_f1_by_c.png", dpi=160)
    plt.close(fig)


def plot_confusion(matrix: list[list[int]], out_dir: Path) -> None:
    counts = np.asarray(matrix)
    normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, data, fmt, title in zip(
        axes, (counts, normalized), ("d", ".2f"), ("Test Counts", "Test Row-Normalized")
    ):
        image = ax.imshow(data, cmap="Blues", vmin=0)
        ax.set(title=title, xlabel="Predicted", ylabel="Actual")
        ax.set_xticks(range(len(CLASS_ORDER)))
        ax.set_yticks(range(len(CLASS_ORDER)))
        ax.set_xticklabels(CLASS_ORDER, rotation=45, ha="right")
        ax.set_yticklabels(CLASS_ORDER)
        for i in LABELS:
            for j in LABELS:
                ax.text(
                    j,
                    i,
                    format(data[i, j], fmt),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if data[i, j] > data.max() / 2 else "black",
                )
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_test.png", dpi=160)
    plt.close(fig)


def write_markdown_report(
    result: dict[str, Any],
    baseline_result: dict[str, Any],
    report_path: Path,
) -> None:
    """Write a detailed, report-ready markdown summary comparing E8 vs locked E4 baseline."""
    best = result["best_hyperparameters"]
    sizes = result["split_sizes"]
    train_m = result["selected"]["train"]["metrics"]
    val_m = result["selected"]["val"]["metrics"]
    test_m = result["selected"]["test"]["metrics"]

    e4_best = baseline_result["best_hyperparameters"]
    e4_train = baseline_result["linear"]["train"]["metrics"]
    e4_val = baseline_result["linear"]["val"]["metrics"]
    e4_test = baseline_result["linear"]["test"]["metrics"]

    plain_best = result["best_plain_standard_val"]
    log_best = result["best_log1p_standard_val"]

    def delta_str(new_val: float, old_val: float) -> str:
        return f"{new_val - old_val:+.4f}"

    cm = test_m["confusion_matrix"]
    conf_pairs = [
        (int(cm[i][j]), CLASS_ORDER[i], CLASS_ORDER[j])
        for i in LABELS
        for j in LABELS
        if i != j
    ]
    conf_pairs.sort(reverse=True)

    preproc_desc = (
        f"`log1p` on 6 skewed count/exponent columns + `StandardScaler` (fit on train only) "
        f"scaled by `w={best['domain_weight']}`"
        if best["preprocessing"] == "log1p_standard"
        else f"plain `StandardScaler` (fit on train only, `w={best['domain_weight']}`)"
    )

    lines = [
        "# E8 — TF-IDF + Domain Features + LinearSVC",
        "",
        "First formal **after** experiment logged against the locked E4 TF-IDF baseline (`E4_linear_svm_baseline`).",
        "",
        "## Setup & Leakage Protocol",
        "",
        f"- **Experiment ID:** `{EXPERIMENT_ID}`",
        f"- **Baseline compared against:** `{BASELINE_EXPERIMENT_ID}` (`LinearSVC(C={e4_best['C']}, class_weight={e4_best['class_weight']})` on saved E2 TF-IDF only)",
        f"- **Features:** Saved E2 TF-IDF (`{result['feature_dims']['tfidf']:,}` features) + E7 domain features (`{result['feature_dims']['domain']}` features, including `sample_io`) joined via `scipy.sparse.hstack` → `{result['feature_dims']['combined']:,}` total features",
        f"- **Domain scaling (zero leakage):** `StandardScaler` fit strictly on `X_train_domain` (`{sizes['train']:,}` rows), then `.transform()` applied to `val` (`{sizes['val']:,}`) and `test` (`{sizes['test']:,}`)",
        f"- **C grid swept on val:** `{list(C_GRID)}` × `class_weight ∈ {{None, 'balanced'}}` (same C grid as E4), `seed={result['seed']}`",
        f"- **Selection rule (val only):** {result['selection']}",
        f"- **Selected model:** `LinearSVC(C={best['C']}, class_weight={best['class_weight']}, max_iter={best['max_iter']}, random_state={result['seed']})` with {preproc_desc}",
        f"- **Convergence:** `{result['converged_count']}/{result['total_grid_configs']}` validation grid configs converged (`selected` converged: `{result['selected']['converged']}`, fit time: `{result['selected']['training_seconds']:.2f}s`)",
        "",
        "## Validation Preprocessing Comparison (Before Touching Test)",
        "",
        "We evaluated both plain `StandardScaler (w=1.0)` and `log1p + StandardScaler` with domain block weighting `w ∈ {0.1, 0.25, 0.5, 1.0}` across the full `C` grid strictly on validation:",
        "",
        "| Variant | Best Val Config | Val Macro-F1 | Val Accuracy | Val QWK | Val MAE | Val ±1 Acc | Δ Val Macro-F1 vs E4 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| E4 Baseline (TF-IDF only) | `C={e4_best['C']}, cw={e4_best['class_weight']}` | {e4_val['macro_f1']:.4f} | {e4_val['accuracy']:.4f} | {e4_val['qwk']:.4f} | {e4_val['ordinal_mae']:.4f} | {e4_val['adjacent_accuracy']:.4f} | +0.0000 |",
        f"| TF-IDF + Domain (`StandardScaler`, `w=1.0`) | `C={plain_best['C']}, cw={plain_best['class_weight']}` | {plain_best['val_macro_f1']:.4f} | {plain_best['val_accuracy']:.4f} | {plain_best['val_qwk']:.4f} | {plain_best['val_ordinal_mae']:.4f} | {plain_best['val_adjacent_accuracy']:.4f} | {delta_str(plain_best['val_macro_f1'], e4_val['macro_f1'])} |",
        f"| TF-IDF + Domain (`log1p + StandardScaler`, `w={log_best['domain_weight']:g}`) | `C={log_best['C']}, cw={log_best['class_weight']}` | {log_best['val_macro_f1']:.4f} | {log_best['val_accuracy']:.4f} | {log_best['val_qwk']:.4f} | {log_best['val_ordinal_mae']:.4f} | {log_best['val_adjacent_accuracy']:.4f} | {delta_str(log_best['val_macro_f1'], e4_val['macro_f1'])} |",
        "",
        "Only the single validation-selected winner was evaluated on the held-out test set.",
        "",
        "## Before vs. After — Full Split Comparison",
        "",
        "| Split | Run | Macro-F1 | Accuracy | QWK | MAE | ±1 Accuracy |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Train | E4 Baseline (TF-IDF only) | {e4_train['macro_f1']:.4f} | {e4_train['accuracy']:.4f} | {e4_train['qwk']:.4f} | {e4_train['ordinal_mae']:.4f} | {e4_train['adjacent_accuracy']:.4f} |",
        f"| Train | E8 After (TF-IDF + Domain) | {train_m['macro_f1']:.4f} | {train_m['accuracy']:.4f} | {train_m['qwk']:.4f} | {train_m['ordinal_mae']:.4f} | {train_m['adjacent_accuracy']:.4f} |",
        f"| Val | E4 Baseline (TF-IDF only) | {e4_val['macro_f1']:.4f} | {e4_val['accuracy']:.4f} | {e4_val['qwk']:.4f} | {e4_val['ordinal_mae']:.4f} | {e4_val['adjacent_accuracy']:.4f} |",
        f"| Val | E8 After (TF-IDF + Domain) | {val_m['macro_f1']:.4f} | {val_m['accuracy']:.4f} | {val_m['qwk']:.4f} | {val_m['ordinal_mae']:.4f} | {val_m['adjacent_accuracy']:.4f} |",
        f"| **Val Δ** | **E8 − E4** | **{delta_str(val_m['macro_f1'], e4_val['macro_f1'])}** | **{delta_str(val_m['accuracy'], e4_val['accuracy'])}** | **{delta_str(val_m['qwk'], e4_val['qwk'])}** | **{delta_str(val_m['ordinal_mae'], e4_val['ordinal_mae'])}** | **{delta_str(val_m['adjacent_accuracy'], e4_val['adjacent_accuracy'])}** |",
        f"| Test | E4 Baseline (TF-IDF only) | {e4_test['macro_f1']:.4f} | {e4_test['accuracy']:.4f} | {e4_test['qwk']:.4f} | {e4_test['ordinal_mae']:.4f} | {e4_test['adjacent_accuracy']:.4f} |",
        f"| Test | E8 After (TF-IDF + Domain) | {test_m['macro_f1']:.4f} | {test_m['accuracy']:.4f} | {test_m['qwk']:.4f} | {test_m['ordinal_mae']:.4f} | {test_m['adjacent_accuracy']:.4f} |",
        f"| **Test Δ** | **E8 − E4** | **{delta_str(test_m['macro_f1'], e4_test['macro_f1'])}** | **{delta_str(test_m['accuracy'], e4_test['accuracy'])}** | **{delta_str(test_m['qwk'], e4_test['qwk'])}** | **{delta_str(test_m['ordinal_mae'], e4_test['ordinal_mae'])}** | **{delta_str(test_m['adjacent_accuracy'], e4_test['adjacent_accuracy'])}** |",
        "",
        "*(Higher is better for Macro-F1, Accuracy, QWK, and ±1 Accuracy; lower is better for MAE.)*",
        "",
        "## Per-Class Test Performance (Before vs. After)",
        "",
        "| Class | Support | E4 Test Recall | E8 Test Recall | Δ Recall | E4 Test F1 | E8 Test F1 | Δ F1 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for name in CLASS_ORDER:
        b_cls = e4_test["per_class"][name]
        n_cls = test_m["per_class"][name]
        lines.append(
            f"| `{name}` | {n_cls['support']} | {b_cls['recall']:.4f} | {n_cls['recall']:.4f} | "
            f"{delta_str(n_cls['recall'], b_cls['recall'])} | {b_cls['f1']:.4f} | {n_cls['f1']:.4f} | "
            f"{delta_str(n_cls['f1'], b_cls['f1'])} |"
        )

    lines.extend([
        "",
        "## Top Domain Feature Weights (Selected LinearSVC)",
        "",
        "Strongest positive and negative domain-feature coefficients per class (on the scaled domain block):",
        "",
        "| Class | Top 3 Positive Domain Features | Top 3 Negative Domain Features |",
        "| --- | --- | --- |",
    ])

    for name in CLASS_ORDER:
        pos_list = ", ".join(
            f"`{item['feature']}` ({item['weight']:+.3f})"
            for item in result["top_domain_features"][name]["positive"][:3]
        )
        neg_list = ", ".join(
            f"`{item['feature']}` ({item['weight']:+.3f})"
            for item in result["top_domain_features"][name]["negative"][:3]
        )
        lines.append(f"| `{name}` | {pos_list} | {neg_list} |")

    lines.extend([
        "",
        "## Error Analysis & Key Takeaways",
        "",
        "- **Most frequent test confusions:** "
        + "; ".join(f"`{actual}` → `{pred}`: {cnt}" for cnt, actual, pred in conf_pairs[:5])
        + ".",
        f"- **Overfitting gap (Train − Test Macro-F1):** `{train_m['macro_f1'] - test_m['macro_f1']:.4f}` (vs. E4's `{e4_train['macro_f1'] - e4_test['macro_f1']:.4f}`).",
        f"- **Tracker logged:** Appended `{EXPERIMENT_ID}` to `results/experiment_tracker.csv` via `scripts/eval_utils.py`.",
        "- **Saved artifacts:** `results/e8_tfidf_domain_svm/` (`metrics.json`, `val_grid_results.csv`, `selected_linear_svm.joblib`, `classification_report_test.txt`, `val_macro_f1_by_c.png`, `confusion_matrix_test.png`).",
        "",
    ])

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_experiment(
    tfidf_dir: Path,
    domain_dir: Path,
    splits_dir: Path,
    out_dir: Path,
    report_md: Path,
    tracker_csv: Path,
    baseline_metrics_path: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit StandardScaler on train only, hstack with TF-IDF, tune LinearSVC on val, evaluate once on test."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    x_tfidf, x_domain, y, tfidf_names, domain_names = load_aligned_data(
        tfidf_dir, domain_dir, splits_dir
    )
    baseline_result = load_saved_e4_result(baseline_metrics_path)

    preproc_cache: dict[str, tuple[dict[str, sparse.csr_matrix], StandardScaler]] = {
        "standard": preprocess_domain_block(x_domain, use_log1p=False),
        "log1p_standard": preprocess_domain_block(x_domain, use_log1p=True),
    }

    configs: list[tuple[str, float]] = [("standard", 1.0)] + [
        ("log1p_standard", w) for w in DOMAIN_WEIGHTS
    ]

    grid_rows: list[dict[str, Any]] = []
    for preproc_name, dom_w in configs:
        x_dom_scaled, _ = preproc_cache[preproc_name]
        x_comb = combine_features(x_tfidf, x_dom_scaled, dom_w)
        x_tr, x_val = x_comb["train"], x_comb["val"]
        y_tr, y_val = y["train"], y["val"]

        batch = Parallel(n_jobs=-1)(
            delayed(_eval_svm_config)(
                x_tr, y_tr, x_val, y_val, preproc_name, dom_w, c_val, cw, seed
            )
            for c_val in C_GRID
            for cw in CLASS_WEIGHTS
        )
        for row in batch:
            grid_rows.append(row)
            print(
                f"[{preproc_name} w={dom_w:g}] C={row['C']:g}, cw={row['class_weight']}: "
                f"val macro-F1={row['val_macro_f1']:.4f}, qwk={row['val_qwk']:.4f}, "
                f"mae={row['val_ordinal_mae']:.4f}, converged={row['converged']}",
                flush=True,
            )

    def sort_key(r: dict[str, Any]) -> tuple:
        return (
            not r["converged"],
            -r["val_macro_f1"],
            -r["val_qwk"],
            r["C"],
            0 if r["preprocessing"] == "standard" else 1,
            r["class_weight_label"],
        )

    grid_rows.sort(key=sort_key)
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(out_dir / "val_grid_results.csv", index=False)

    best = grid_rows[0]
    if not best["converged"]:
        raise RuntimeError("Selected LinearSVC configuration did not converge.")

    plain_rows = [r for r in grid_rows if r["preprocessing"] == "standard"]
    log_rows = [r for r in grid_rows if r["preprocessing"] == "log1p_standard"]
    best_plain = plain_rows[0]
    best_log = log_rows[0]

    plot_val_grid(grid_df, out_dir, best["preprocessing"], best["domain_weight"])

    # Refit the single validation-selected model on train and evaluate once on test
    best_dom_scaled, best_scaler = preproc_cache[best["preprocessing"]]
    x_best = combine_features(x_tfidf, best_dom_scaled, best["domain_weight"])

    final_model = LinearSVC(
        C=best["C"],
        class_weight=best["class_weight"],
        max_iter=best["max_iter"],
        random_state=seed,
    )
    fit_sec, final_ok, final_warn, final_n_iter = fit_timed(
        final_model, x_best["train"], y["train"]
    )
    if not final_ok:
        raise RuntimeError(f"Final LinearSVC refit did not converge: {final_warn}")

    train_pred, train_infer = predict_timed(final_model, x_best["train"])
    val_pred, val_infer = predict_timed(final_model, x_best["val"])
    test_pred, test_infer = predict_timed(final_model, x_best["test"])

    train_metrics = evaluate(y["train"], train_pred)
    val_metrics = evaluate(y["val"], val_pred)
    test_metrics = evaluate(y["test"], test_pred)

    # Save model bundle, classification report, and confusion matrix
    joblib.dump(
        {
            "model": final_model,
            "scaler": best_scaler,
            "preprocessing": best["preprocessing"],
            "use_log1p": best["preprocessing"] == "log1p_standard",
            "heavy_tailed_cols": list(HEAVY_TAILED_COLS),
            "domain_weight": best["domain_weight"],
            "domain_feature_names": domain_names,
            "class_order": CLASS_ORDER,
        },
        out_dir / "selected_linear_svm.joblib",
    )

    (out_dir / "classification_report_test.txt").write_text(
        classification_report(
            y["test"],
            test_pred,
            labels=LABELS,
            target_names=CLASS_ORDER,
            zero_division=0,
        ),
        encoding="utf-8",
    )
    plot_confusion(test_metrics["confusion_matrix"], out_dir)

    # Inspect domain feature coefficients
    n_tfidf = len(tfidf_names)
    domain_coefs = final_model.coef_[:, n_tfidf:]
    top_domain_features: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for i, cls_name in enumerate(CLASS_ORDER):
        w_vec = domain_coefs[i]
        pos_idx = np.argsort(w_vec)[-5:][::-1]
        neg_idx = np.argsort(w_vec)[:5]
        top_domain_features[cls_name] = {
            "positive": [
                {"feature": domain_names[j], "weight": float(w_vec[j])} for j in pos_idx
            ],
            "negative": [
                {"feature": domain_names[j], "weight": float(w_vec[j])} for j in neg_idx
            ],
        }

    split_sizes = {s: int(len(y[s])) for s in ("train", "val", "test")}
    result: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "baseline_experiment_id": BASELINE_EXPERIMENT_ID,
        "seed": seed,
        "class_names": CLASS_ORDER,
        "split_sizes": split_sizes,
        "feature_dims": {
            "tfidf": int(n_tfidf),
            "domain": int(len(domain_names)),
            "combined": int(x_best["train"].shape[1]),
        },
        "c_grid": list(C_GRID),
        "class_weights": list(CLASS_WEIGHTS),
        "domain_weights_log1p": list(DOMAIN_WEIGHTS),
        "heavy_tailed_cols": list(HEAVY_TAILED_COLS),
        "selection": "validation macro-F1, then QWK, then smaller C",
        "best_hyperparameters": {
            "preprocessing": best["preprocessing"],
            "domain_weight": best["domain_weight"],
            "C": best["C"],
            "class_weight": best["class_weight"],
            "max_iter": best["max_iter"],
        },
        "best_plain_standard_val": {k: v for k, v in best_plain.items() if k != "warnings"},
        "best_log1p_standard_val": {k: v for k, v in best_log.items() if k != "warnings"},
        "total_grid_configs": len(grid_rows),
        "converged_count": sum(1 for r in grid_rows if r["converged"]),
        "selected": {
            "training_seconds": float(fit_sec),
            "converged": bool(final_ok),
            "n_iter": final_n_iter,
            "train": {"metrics": train_metrics, "inference_seconds": float(train_infer)},
            "val": {"metrics": val_metrics, "inference_seconds": float(val_infer)},
            "test": {"metrics": test_metrics, "inference_seconds": float(test_infer)},
        },
        "top_domain_features": top_domain_features,
    }

    (out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    model_label = (
        f"LinearSVC (C={best['C']}, class_weight={best['class_weight']}, "
        f"{best['preprocessing']}, w={best['domain_weight']:g})"
    )
    notes = (
        f"TF-IDF (10k) + 30 domain features hstack; "
        f"{best['preprocessing']} StandardScaler fit on train only (w={best['domain_weight']:g}); "
        f"E4 C-grid"
    )
    tracker_row = log_experiment(
        experiment_id=EXPERIMENT_ID,
        model=model_label,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        split_sizes=split_sizes,
        seed=seed,
        notes=notes,
        tracker_csv=tracker_csv,
        baseline_metrics_path=baseline_metrics_path,
    )
    result["tracker_row"] = tracker_row

    write_markdown_report(result, baseline_result, report_md)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tfidf-dir", type=Path, default=PROJECT_ROOT / "data/features/tfidf")
    parser.add_argument("--domain-dir", type=Path, default=PROJECT_ROOT / "data/features/domain")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results/e8_tfidf_domain_svm")
    parser.add_argument(
        "--report-md",
        type=Path,
        default=PROJECT_ROOT / "results/e8_tfidf_domain_svm_summary.md",
    )
    parser.add_argument("--tracker-csv", type=Path, default=DEFAULT_TRACKER_CSV)
    parser.add_argument("--baseline-metrics", type=Path, default=DEFAULT_BASELINE_METRICS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = run_experiment(
        tfidf_dir=args.tfidf_dir,
        domain_dir=args.domain_dir,
        splits_dir=args.splits_dir,
        out_dir=args.out_dir,
        report_md=args.report_md,
        tracker_csv=args.tracker_csv,
        baseline_metrics_path=args.baseline_metrics,
        seed=args.seed,
    )
    best = result["best_hyperparameters"]
    row = result["tracker_row"]
    print("\n=== E8 Summary ===")
    print(f"Selected: {best}")
    print(
        f"Val  : macro_f1={row['val_macro_f1']}, acc={row['val_accuracy']}, "
        f"qwk={row['val_qwk']}, mae={row['val_mae']}, ±1={row['val_adjacent_accuracy']}"
    )
    print(
        f"Test : macro_f1={row['test_macro_f1']} ({row['delta_test_macro_f1']}), "
        f"acc={row['test_accuracy']}, qwk={row['test_qwk']} ({row['delta_test_qwk']}), "
        f"mae={row['test_mae']} ({row['delta_test_mae']}), "
        f"±1={row['test_adjacent_accuracy']} ({row['delta_test_adjacent_accuracy']})"
    )


if __name__ == "__main__":
    main()
