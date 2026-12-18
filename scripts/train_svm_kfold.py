"""E10: Leak-free 5-fold Stratified CV on train+val for LinearSVC and RBF SVC (TF-IDF + Domain)."""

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
from sklearn.decomposition import TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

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


LINEAR_EXPERIMENT_ID = "E10a_linear_svm_5fold_cv"
RBF_EXPERIMENT_ID = "E10b_rbf_svm_5fold_cv"

# Exact E2 TF-IDF vectorizer configuration (refitted strictly inside each training fold)
TFIDF_PARAMS: dict[str, Any] = {
    "max_features": 10000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
    "stop_words": "english",
}

# Exact E8 heavy-tailed domain columns that receive log1p before StandardScaler
HEAVY_TAILED_COLS: tuple[str, ...] = (
    "f_max_exp10",
    "f_max_exp2",
    "f_sample_in_lines_max",
    "f_sample_out_lines_max",
    "f_num_constraint_ineq",
    "f_math_symbol_count",
)

# Hyperparameter grids
LINEAR_C_GRID: tuple[float, ...] = (0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0)
LINEAR_DOMAIN_WEIGHTS: tuple[float, ...] = (0.1, 0.25, 0.5)
LINEAR_CLASS_WEIGHTS: tuple[str | None, ...] = (None, "balanced")

RBF_SVD_COMPONENTS: int = 300
RBF_C_GRID: tuple[float, ...] = (1.0, 3.0, 10.0)
RBF_DOMAIN_WEIGHTS: tuple[float, ...] = (0.05, 0.1, 0.25)
RBF_CLASS_WEIGHTS: tuple[str | None, ...] = (None, "balanced")
RBF_CACHE_SIZE_MB: int = 1000

METRIC_KEYS: tuple[str, ...] = (
    "macro_f1",
    "accuracy",
    "weighted_f1",
    "qwk",
    "ordinal_mae",
    "adjacent_accuracy",
)


def build_combined_text(frame: pd.DataFrame) -> np.ndarray:
    """Replicate E2 combined_text construction from title + description."""
    combined = (
        frame["title"].fillna("").astype(str).str.strip()
        + " "
        + frame["description"].fillna("").astype(str).str.strip()
    ).str.strip()
    assert (combined.str.len() > 0).all(), "Empty combined_text detected"
    return combined.to_numpy(dtype=object)


def load_dev_and_test(
    splits_dir: Path,
    domain_dir: Path,
) -> tuple[dict[str, Any], list[str]]:
    """Load train+val as dev pool (22,439 rows) and untouched test split (2,494 rows)."""
    splits_dir = Path(splits_dir)
    domain_dir = Path(domain_dir)

    with (splits_dir / "label_mapping.json").open(encoding="utf-8") as file:
        mapping = json.load(file)
    assert mapping["label_to_id"] == {c: i for i, c in enumerate(CLASS_ORDER)}

    with (domain_dir / "feature_names.json").open(encoding="utf-8") as file:
        domain_names = list(json.load(file))

    split_dfs: dict[str, pd.DataFrame] = {}
    dom_dfs: dict[str, pd.DataFrame] = {}
    ys: dict[str, np.ndarray] = {}

    for split in ("train", "val", "test"):
        df = pd.read_csv(splits_dir / f"taco_{split}.csv")
        dom = pd.read_csv(domain_dir / f"X_{split}_domain.csv")
        y = np.array([mapping["label_to_id"][str(v)] for v in df["problem_class"]], dtype=int)

        assert len(df) == len(dom) == len(y), f"{split} row mismatch"
        assert list(dom.columns) == domain_names, f"{split} domain columns mismatch"
        assert not dom.isna().any().any(), f"{split} domain features contain NaN"
        assert np.isfinite(dom.to_numpy(dtype=float)).all(), f"{split} domain features contain Inf"
        assert set(y) == set(LABELS), f"{split} missing class labels"

        split_dfs[split] = df
        dom_dfs[split] = dom
        ys[split] = y

    dev_df = pd.concat([split_dfs["train"], split_dfs["val"]], ignore_index=True)
    dev_dom = pd.concat([dom_dfs["train"], dom_dfs["val"]], ignore_index=True)
    y_dev = np.concatenate([ys["train"], ys["val"]])

    data = {
        "dev_texts": build_combined_text(dev_df),
        "dev_domain": dev_dom,
        "y_dev": y_dev,
        "test_texts": build_combined_text(split_dfs["test"]),
        "test_domain": dom_dfs["test"],
        "y_test": ys["test"],
        "split_sizes": {
            "train": int(len(ys["train"])),
            "val": int(len(ys["val"])),
            "dev": int(len(y_dev)),
            "test": int(len(ys["test"])),
        },
    }
    return data, domain_names


def apply_log1p(df: pd.DataFrame) -> np.ndarray:
    """Apply log1p to the 6 heavy-tailed domain columns without fitting any statistics."""
    work = df.copy()
    for col in HEAVY_TAILED_COLS:
        if col in work.columns:
            work[col] = np.log1p(np.clip(work[col].to_numpy(dtype=float), a_min=0.0, a_max=None))
    return work.to_numpy(dtype=np.float64)


def prepare_fold_features(
    fold_idx: int,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    dev_texts: np.ndarray,
    dev_domain_log: np.ndarray,
    y_dev: np.ndarray,
    svd_components: int,
    seed: int,
) -> dict[str, Any]:
    """Fit TF-IDF, StandardScaler, and TruncatedSVD strictly on fold_train (zero leakage)."""
    t0 = time.perf_counter()

    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    x_tr_tfidf = vectorizer.fit_transform(dev_texts[tr_idx]).tocsr()
    x_va_tfidf = vectorizer.transform(dev_texts[va_idx]).tocsr()
    tfidf_sec = time.perf_counter() - t0

    scaler = StandardScaler()
    x_tr_dom = scaler.fit_transform(dev_domain_log[tr_idx]).astype(np.float64)
    x_va_dom = scaler.transform(dev_domain_log[va_idx]).astype(np.float64)

    t_svd = time.perf_counter()
    svd = TruncatedSVD(n_components=svd_components, n_iter=5, random_state=seed)
    x_tr_svd = svd.fit_transform(x_tr_tfidf).astype(np.float64)
    x_va_svd = svd.transform(x_va_tfidf).astype(np.float64)
    svd_sec = time.perf_counter() - t_svd
    explained_var = float(np.sum(svd.explained_variance_ratio_))

    return {
        "fold": int(fold_idx),
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "y_tr": y_dev[tr_idx],
        "y_va": y_dev[va_idx],
        "x_tr_tfidf": x_tr_tfidf,
        "x_va_tfidf": x_va_tfidf,
        "x_tr_dom_sparse": sparse.csr_matrix(x_tr_dom),
        "x_va_dom_sparse": sparse.csr_matrix(x_va_dom),
        "x_tr_dom_dense": x_tr_dom,
        "x_va_dom_dense": x_va_dom,
        "x_tr_svd": x_tr_svd,
        "x_va_svd": x_va_svd,
        "tfidf_seconds": float(tfidf_sec),
        "svd_seconds": float(svd_sec),
        "svd_explained_var": explained_var,
    }


def fit_linear_svc_timed(
    x_tr: sparse.csr_matrix,
    y_tr: np.ndarray,
    c_val: float,
    class_weight: str | None,
    seed: int,
) -> tuple[LinearSVC, float, bool, int, list[int], list[str]]:
    """Fit LinearSVC with automatic max_iter escalation on ConvergenceWarning."""
    max_iter = 10000
    while True:
        model = LinearSVC(
            C=c_val,
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=seed,
        )
        t0 = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(x_tr, y_tr)
        seconds = time.perf_counter() - t0
        warn_msgs = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        n_iter = np.atleast_1d(getattr(model, "n_iter_", []))
        converged = not warn_msgs and (not n_iter.size or bool(np.all(n_iter < model.max_iter)))
        if converged or max_iter >= 50000:
            return model, seconds, converged, max_iter, [int(v) for v in n_iter.tolist()], warn_msgs
        max_iter = 50000


def _run_linear_fold(
    fold: dict[str, Any],
    c_val: float,
    class_weight: str | None,
    dom_w: float,
    seed: int,
) -> dict[str, Any]:
    """Fit and validate one LinearSVC config on one fold."""
    x_tr = sparse.hstack([fold["x_tr_tfidf"], fold["x_tr_dom_sparse"] * float(dom_w)], format="csr")
    x_va = sparse.hstack([fold["x_va_tfidf"], fold["x_va_dom_sparse"] * float(dom_w)], format="csr")

    model, train_sec, converged, max_iter, n_iter, warn_msgs = fit_linear_svc_timed(
        x_tr, fold["y_tr"], c_val=c_val, class_weight=class_weight, seed=seed
    )
    t_inf = time.perf_counter()
    va_pred = model.predict(x_va)
    inf_sec = time.perf_counter() - t_inf
    metrics = evaluate(fold["y_va"], va_pred)

    return {
        "fold": fold["fold"],
        "va_idx": fold["va_idx"],
        "va_pred": va_pred,
        "train_seconds": float(train_sec),
        "val_inference_seconds": float(inf_sec),
        "converged": bool(converged),
        "max_iter": int(max_iter),
        "n_iter": n_iter,
        "warnings": warn_msgs,
        "metrics": metrics,
    }


def _run_rbf_fold(
    fold: dict[str, Any],
    c_val: float,
    class_weight: str | None,
    dom_w: float,
    cache_size_mb: int,
) -> dict[str, Any]:
    """Fit and validate one RBF SVC config on one fold (SVD-300 + scaled domain)."""
    x_tr = np.hstack([fold["x_tr_svd"], fold["x_tr_dom_dense"] * float(dom_w)])
    x_va = np.hstack([fold["x_va_svd"], fold["x_va_dom_dense"] * float(dom_w)])

    model = SVC(
        C=c_val,
        kernel="rbf",
        gamma="scale",
        class_weight=class_weight,
        cache_size=cache_size_mb,
    )
    t0 = time.perf_counter()
    model.fit(x_tr, fold["y_tr"])
    train_sec = time.perf_counter() - t0

    t_inf = time.perf_counter()
    va_pred = model.predict(x_va)
    inf_sec = time.perf_counter() - t_inf
    metrics = evaluate(fold["y_va"], va_pred)

    return {
        "fold": fold["fold"],
        "va_idx": fold["va_idx"],
        "va_pred": va_pred,
        "train_seconds": float(train_sec),
        "val_inference_seconds": float(inf_sec),
        "converged": True,
        "n_support_total": int(np.sum(model.n_support_)),
        "metrics": metrics,
    }


def aggregate_cv_config(
    model_name: str,
    c_val: float,
    class_weight: str | None,
    dom_w: float,
    fold_outputs: list[dict[str, Any]],
    y_dev: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray, list[dict[str, Any]]]:
    """Aggregate 5 fold results into mean/std summary + pooled OOF evaluation."""
    fold_outputs = sorted(fold_outputs, key=lambda item: item["fold"])
    oof_pred = np.full(len(y_dev), -1, dtype=int)
    per_fold_rows: list[dict[str, Any]] = []

    for item in fold_outputs:
        oof_pred[item["va_idx"]] = item["va_pred"]
        m = item["metrics"]
        per_fold_rows.append(
            {
                "model": model_name,
                "fold": int(item["fold"]),
                "C": float(c_val),
                "class_weight": str(class_weight),
                "domain_weight": float(dom_w),
                "macro_f1": float(m["macro_f1"]),
                "accuracy": float(m["accuracy"]),
                "weighted_f1": float(m["weighted_f1"]),
                "qwk": float(m["qwk"]),
                "ordinal_mae": float(m["ordinal_mae"]),
                "adjacent_accuracy": float(m["adjacent_accuracy"]),
                "train_seconds": float(item["train_seconds"]),
                "val_inference_seconds": float(item["val_inference_seconds"]),
                "converged": bool(item["converged"]),
            }
        )

    assert (oof_pred >= 0).all(), "Incomplete OOF predictions"
    oof_metrics = evaluate(y_dev, oof_pred)

    summary: dict[str, Any] = {
        "model": model_name,
        "C": float(c_val),
        "class_weight": class_weight,
        "class_weight_label": str(class_weight),
        "domain_weight": float(dom_w),
        "all_folds_converged": bool(all(item["converged"] for item in fold_outputs)),
        "mean_train_seconds": float(np.mean([item["train_seconds"] for item in fold_outputs])),
        "total_fold_train_seconds": float(np.sum([item["train_seconds"] for item in fold_outputs])),
        "mean_val_inference_seconds": float(np.mean([item["val_inference_seconds"] for item in fold_outputs])),
    }
    for key in METRIC_KEYS:
        vals = [float(item["metrics"][key]) for item in fold_outputs]
        summary[f"cv_mean_{key}"] = float(np.mean(vals))
        summary[f"cv_std_{key}"] = float(np.std(vals, ddof=1))
        summary[f"oof_{key}"] = float(oof_metrics[key])

    summary["oof_metrics"] = oof_metrics
    summary["fold_macro_f1s"] = [float(item["metrics"]["macro_f1"]) for item in fold_outputs]
    summary["fold_qwks"] = [float(item["metrics"]["qwk"]) for item in fold_outputs]
    return summary, oof_pred, per_fold_rows


def sort_cv_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank by convergence, CV mean macro-F1, CV mean QWK, then smaller C."""
    return sorted(
        rows,
        key=lambda r: (
            not r["all_folds_converged"],
            -r["cv_mean_macro_f1"],
            -r["cv_mean_qwk"],
            r["C"],
            r["domain_weight"],
            r["class_weight_label"],
        ),
    )


def strip_nested_for_csv(rows: list[dict[str, Any]]) -> pd.DataFrame:
    drop_keys = {"oof_metrics", "fold_macro_f1s", "fold_qwks"}
    return pd.DataFrame([{k: v for k, v in r.items() if k not in drop_keys} for r in rows])


def plot_cv_tuning_curves(
    lin_df: pd.DataFrame,
    rbf_df: pd.DataFrame,
    lin_best: dict[str, Any],
    rbf_best: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot 5-fold CV mean Macro-F1 (±1 std) across C and domain_weight for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharey=True)

    for ax, df, best, title in (
        (
            axes[0],
            lin_df,
            lin_best,
            f"LinearSVC (TF-IDF + Domain, cw={lin_best['class_weight_label']})",
        ),
        (
            axes[1],
            rbf_df,
            rbf_best,
            f"RBF SVC (SVD-300 + Domain, cw={rbf_best['class_weight_label']})",
        ),
    ):
        sub = df[df["class_weight_label"] == best["class_weight_label"]]
        for w_val, grp in sub.groupby("domain_weight"):
            grp = grp.sort_values("C")
            marker = "s" if float(w_val) == float(best["domain_weight"]) else "o"
            ax.errorbar(
                grp["C"],
                grp["cv_mean_macro_f1"],
                yerr=grp["cv_std_macro_f1"],
                marker=marker,
                capsize=3,
                linewidth=1.6,
                label=f"w={w_val:g}",
            )
        ax.set(xscale="log", xlabel="C", title=title)
        ax.grid(True, alpha=0.3)
        ax.legend(title="Domain weight", fontsize=8.5)

    axes[0].set_ylabel("5-Fold CV Macro-F1 (mean ± std)")
    fig.suptitle("E10 5-Fold Stratified CV Tuning Curves — LinearSVC vs. RBF SVC", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_fold_comparison(
    lin_folds: list[dict[str, Any]],
    rbf_folds: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot fold-by-fold Macro-F1 and QWK comparing LinearSVC vs RBF SVC."""
    folds = [r["fold"] for r in lin_folds]
    x = np.arange(len(folds))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, key, title, ylabel in (
        (axes[0], "macro_f1", "Per-Fold Macro-F1 (5-Fold CV)", "Macro-F1"),
        (axes[1], "qwk", "Per-Fold QWK (5-Fold CV)", "Quadratic Weighted Kappa"),
    ):
        lin_vals = [r[key] for r in lin_folds]
        rbf_vals = [r[key] for r in rbf_folds]

        b1 = ax.bar(x - width / 2, lin_vals, width, label=f"LinearSVC (mean={np.mean(lin_vals):.4f}±{np.std(lin_vals, ddof=1):.4f})", color="#2980b9", edgecolor="black", linewidth=0.5)
        b2 = ax.bar(x + width / 2, rbf_vals, width, label=f"RBF SVC (mean={np.mean(rbf_vals):.4f}±{np.std(rbf_vals, ddof=1):.4f})", color="#27ae60", edgecolor="black", linewidth=0.5)

        ax.axhline(float(np.mean(lin_vals)), color="#2980b9", linestyle="--", linewidth=1, alpha=0.8)
        ax.axhline(float(np.mean(rbf_vals)), color="#27ae60", linestyle="--", linewidth=1, alpha=0.8)

        all_vals = lin_vals + rbf_vals
        ax.set_ylim(max(0.0, min(all_vals) - 0.04), min(1.0, max(all_vals) + 0.04))
        ax.set_xticks(x)
        ax.set_xticklabels([f"Fold {f}" for f in folds])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5, loc="lower right")

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.002,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )

    fig.suptitle("E10 Fold-by-Fold Comparison: LinearSVC vs. RBF SVC (TF-IDF + Domain)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_side_by_side_confusion(
    lin_cm: list[list[int]],
    rbf_cm: list[list[int]],
    out_path: Path,
) -> None:
    """Plot row-normalized held-out test confusion matrices side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    for ax, cm, title in (
        (axes[0], lin_cm, "LinearSVC (5-Fold CV Winner) — Held-Out Test"),
        (axes[1], rbf_cm, "RBF SVC (5-Fold CV Winner) — Held-Out Test"),
    ):
        arr = np.asarray(cm, dtype=int)
        row_sums = arr.sum(axis=1, keepdims=True)
        pct = np.divide(arr, row_sums, out=np.zeros_like(arr, dtype=float), where=row_sums != 0)

        im = ax.imshow(pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=0.8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row recall")
        ax.set_xticks(LABELS)
        ax.set_yticks(LABELS)
        ax.set_xticklabels(CLASS_ORDER, rotation=30, ha="right")
        ax.set_yticklabels(CLASS_ORDER)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(title)

        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                color = "white" if pct[i, j] > 0.42 else "black"
                ax.text(
                    j,
                    i,
                    f"{arr[i, j]}\n({pct[i, j] * 100:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=8,
                )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def write_summary_markdown(
    result: dict[str, Any],
    e4_result: dict[str, Any],
    e8_result: dict[str, Any] | None,
    summary_path: Path,
) -> None:
    """Write report-ready E10 markdown summary comparing 5-fold CV LinearSVC and RBF SVC."""
    lin = result["linear_svc"]
    rbf = result["rbf_svc"]
    sizes = result["split_sizes"]

    e4_test = e4_result["linear"]["test"]["metrics"]
    e4_rbf_test = e4_result["rbf"]["test"]["metrics"] if e4_result["rbf"].get("status") == "completed" else None
    e8_test = e8_result["selected"]["test"]["metrics"] if e8_result else None

    lin_best = lin["best_cv"]
    rbf_best = rbf["best_cv"]
    lin_test = lin["refit_dev"]["test"]["metrics"]
    rbf_test = rbf["refit_dev"]["test"]["metrics"]
    lin_dev = lin["refit_dev"]["dev"]["metrics"]
    rbf_dev = rbf["refit_dev"]["dev"]["metrics"]

    paired = result["paired_fold_comparison"]

    lines = [
        "# E10 — 5-Fold Stratified Cross-Validation: LinearSVC vs. RBF SVC (TF-IDF + Domain)",
        "",
        "Leak-free 5-fold stratified cross-validation on `train + val` (`22,439` rows) with the held-out `test` split (`2,494` rows) strictly untouched until final one-time evaluation.",
        "",
        "## Setup & Zero-Leakage Protocol",
        "",
        f"- **Development pool (`train + val`):** `{sizes['dev']:,}` rows (`{sizes['train']:,}` train + `{sizes['val']:,}` val), split via `StratifiedKFold(n_splits={result['n_splits']}, shuffle=True, random_state={result['seed']})`.",
        f"- **Held-out test split:** `{sizes['test']:,}` rows (`data/processed/taco_test.csv`), never touched during CV tuning or model selection.",
        "- **Per-fold leak-free transforms:** Inside every fold, `TfidfVectorizer` (exact E2 params: 10,000 unigrams+bigrams, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `stop_words='english'`), `StandardScaler` (after `log1p` on the 6 heavy-tailed E8 domain columns), and `TruncatedSVD(300)` (for RBF SVC) are fit **strictly on the fold's training split** (`~17,951` rows) and applied via `.transform()` to the fold's validation split (`~4,488` rows).",
        f"- **Fold SVD explained variance (300 components):** mean `{result['fold_svd_explained_var_mean'] * 100:.2f}%` ± `{result['fold_svd_explained_var_std'] * 100:.2f}%` (full dev refit: `{rbf['refit_dev']['svd_explained_var'] * 100:.2f}%`).",
        f"- **LinearSVC CV grid ({lin['total_grid_configs']} configs × {result['n_splits']} folds):** `C ∈ {list(LINEAR_C_GRID)}`, `domain_weight ∈ {list(LINEAR_DOMAIN_WEIGHTS)}`, `class_weight ∈ {{None, 'balanced'}}` — all `{lin['converged_configs']}/{lin['total_grid_configs']}` configs converged across all folds.",
        f"- **RBF SVC CV grid ({rbf['total_grid_configs']} configs × {result['n_splits']} folds):** `C ∈ {list(RBF_C_GRID)}`, `domain_weight ∈ {list(RBF_DOMAIN_WEIGHTS)}`, `class_weight ∈ {{None, 'balanced'}}`, `gamma='scale'`, `TruncatedSVD(300)` + scaled domain (`330` dense features).",
        "- **Selection rule:** highest 5-fold CV mean Macro-F1, then CV mean QWK, then smaller `C`. Each winning model is refit once on full `dev` (`22,439` rows) and evaluated once on `test` (`2,494` rows).",
        "",
        "## 5-Fold Cross-Validation Results (`train + val`, `22,439` rows)",
        "",
        "| Model | Selected Config | CV Macro-F1 (mean ± std) | OOF Macro-F1 | CV Accuracy | CV QWK | CV MAE | CV ±1 Acc | Mean Fold Fit (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **LinearSVC** | `C={lin_best['C']:g}, cw={lin_best['class_weight_label']}, w={lin_best['domain_weight']:g}` | "
            f"**{lin_best['cv_mean_macro_f1']:.4f} ± {lin_best['cv_std_macro_f1']:.4f}** | {lin_best['oof_macro_f1']:.4f} | "
            f"{lin_best['cv_mean_accuracy']:.4f} ± {lin_best['cv_std_accuracy']:.4f} | "
            f"{lin_best['cv_mean_qwk']:.4f} ± {lin_best['cv_std_qwk']:.4f} | "
            f"{lin_best['cv_mean_ordinal_mae']:.4f} ± {lin_best['cv_std_ordinal_mae']:.4f} | "
            f"{lin_best['cv_mean_adjacent_accuracy']:.4f} ± {lin_best['cv_std_adjacent_accuracy']:.4f} | "
            f"{lin_best['mean_train_seconds']:.2f} |"
        ),
        (
            f"| **RBF SVC** | `C={rbf_best['C']:g}, cw={rbf_best['class_weight_label']}, w={rbf_best['domain_weight']:g}` | "
            f"**{rbf_best['cv_mean_macro_f1']:.4f} ± {rbf_best['cv_std_macro_f1']:.4f}** | {rbf_best['oof_macro_f1']:.4f} | "
            f"{rbf_best['cv_mean_accuracy']:.4f} ± {rbf_best['cv_std_accuracy']:.4f} | "
            f"{rbf_best['cv_mean_qwk']:.4f} ± {rbf_best['cv_std_qwk']:.4f} | "
            f"{rbf_best['cv_mean_ordinal_mae']:.4f} ± {rbf_best['cv_std_ordinal_mae']:.4f} | "
            f"{rbf_best['cv_mean_adjacent_accuracy']:.4f} ± {rbf_best['cv_std_adjacent_accuracy']:.4f} | "
            f"{rbf_best['mean_train_seconds']:.2f} |"
        ),
        "",
        f"**Paired fold delta (RBF SVC − LinearSVC):** mean Macro-F1 = `{paired['mean_delta_macro_f1']:+.4f}` ± `{paired['std_delta_macro_f1']:.4f}` (RBF wins `{paired['rbf_wins_macro_f1']}/{result['n_splits']}` folds); mean QWK = `{paired['mean_delta_qwk']:+.4f}` ± `{paired['std_delta_qwk']:.4f}` (RBF wins `{paired['rbf_wins_qwk']}/{result['n_splits']}` folds).",
        "",
        "### Fold-by-Fold Breakdown (Winners)",
        "",
        "| Fold | LinearSVC F1 | RBF SVC F1 | Δ F1 (RBF − Lin) | LinearSVC QWK | RBF SVC QWK | Δ QWK (RBF − Lin) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for lf, rf in zip(lin["winner_folds"], rbf["winner_folds"]):
        lines.append(
            f"| Fold {lf['fold']} | {lf['macro_f1']:.4f} | {rf['macro_f1']:.4f} | {rf['macro_f1'] - lf['macro_f1']:+.4f} | "
            f"{lf['qwk']:.4f} | {rf['qwk']:.4f} | {rf['qwk'] - lf['qwk']:+.4f} |"
        )

    lines.extend([
        "",
        "## Held-Out Test Evaluation (`2,494` untouched rows) — Comparison vs. Prior Holdout Runs",
        "",
        "| Experiment | Model & Features | Split Protocol | Test Macro-F1 | Test Acc | Test QWK | Test MAE | Test ±1 Acc | Δ Test F1 vs E4 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| E4 Baseline | LinearSVC (TF-IDF only) | Single 80/10/10 | "
            f"{e4_test['macro_f1']:.4f} | {e4_test['accuracy']:.4f} | {e4_test['qwk']:.4f} | "
            f"{e4_test['ordinal_mae']:.4f} | {e4_test['adjacent_accuracy']:.4f} | +0.0000 |"
        ),
    ])

    if e4_rbf_test is not None:
        lines.append(
            f"| E4 RBF | RBF SVC (SVD-300 TF-IDF only) | Single 80/10/10 | "
            f"{e4_rbf_test['macro_f1']:.4f} | {e4_rbf_test['accuracy']:.4f} | {e4_rbf_test['qwk']:.4f} | "
            f"{e4_rbf_test['ordinal_mae']:.4f} | {e4_rbf_test['adjacent_accuracy']:.4f} | "
            f"{e4_rbf_test['macro_f1'] - e4_test['macro_f1']:+.4f} |"
        )
    if e8_test is not None:
        lines.append(
            f"| E8 Holdout | LinearSVC (TF-IDF + Domain) | Single 80/10/10 | "
            f"{e8_test['macro_f1']:.4f} | {e8_test['accuracy']:.4f} | {e8_test['qwk']:.4f} | "
            f"{e8_test['ordinal_mae']:.4f} | {e8_test['adjacent_accuracy']:.4f} | "
            f"{e8_test['macro_f1'] - e4_test['macro_f1']:+.4f} |"
        )

    lines.extend([
        (
            f"| **E10a (5-Fold CV)** | **LinearSVC (TF-IDF + Domain)** | 5-Fold CV → Refit dev | "
            f"**{lin_test['macro_f1']:.4f}** | {lin_test['accuracy']:.4f} | {lin_test['qwk']:.4f} | "
            f"{lin_test['ordinal_mae']:.4f} | {lin_test['adjacent_accuracy']:.4f} | "
            f"{lin_test['macro_f1'] - e4_test['macro_f1']:+.4f} |"
        ),
        (
            f"| **E10b (5-Fold CV)** | **RBF SVC (SVD-300 + Domain)** | 5-Fold CV → Refit dev | "
            f"**{rbf_test['macro_f1']:.4f}** | {rbf_test['accuracy']:.4f} | {rbf_test['qwk']:.4f} | "
            f"{rbf_test['ordinal_mae']:.4f} | {rbf_test['adjacent_accuracy']:.4f} | "
            f"{rbf_test['macro_f1'] - e4_test['macro_f1']:+.4f} |"
        ),
        "",
        "## Per-Class Held-Out Test Performance (LinearSVC vs. RBF SVC)",
        "",
        "| Class | Support | LinearSVC Recall | RBF SVC Recall | LinearSVC F1 | RBF SVC F1 | Δ F1 (RBF − Lin) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for name in CLASS_ORDER:
        lp = lin_test["per_class"][name]
        rp = rbf_test["per_class"][name]
        lines.append(
            f"| `{name}` | {lp['support']} | {lp['recall']:.4f} | {rp['recall']:.4f} | "
            f"{lp['f1']:.4f} | {rp['f1']:.4f} | {rp['f1'] - lp['f1']:+.4f} |"
        )

    lines.extend([
        "",
        "## Overfitting & Runtime Diagnostics (Full Dev Refit → Held-Out Test)",
        "",
        f"- **LinearSVC:** Dev Macro-F1 = `{lin_dev['macro_f1']:.4f}`, CV Macro-F1 = `{lin_best['cv_mean_macro_f1']:.4f}`, Test Macro-F1 = `{lin_test['macro_f1']:.4f}` (Dev − Test gap = `{lin_dev['macro_f1'] - lin_test['macro_f1']:.4f}`); full refit time = `{lin['refit_dev']['training_seconds']:.2f}s`, test predict = `{lin['refit_dev']['test']['inference_seconds']:.4f}s`.",
        f"- **RBF SVC:** Dev Macro-F1 = `{rbf_dev['macro_f1']:.4f}`, CV Macro-F1 = `{rbf_best['cv_mean_macro_f1']:.4f}`, Test Macro-F1 = `{rbf_test['macro_f1']:.4f}` (Dev − Test gap = `{rbf_dev['macro_f1'] - rbf_test['macro_f1']:.4f}`); full refit time = `{rbf['refit_dev']['training_seconds']:.2f}s`, test predict = `{rbf['refit_dev']['test']['inference_seconds']:.2f}s` (`n_support={rbf['refit_dev']['n_support_total']:,}` / `{sizes['dev']:,}`).",
        "",
    ])

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--domain-dir", type=Path, default=PROJECT_ROOT / "data/features/domain")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results/e10_svm_kfold")
    parser.add_argument(
        "--summary-md",
        type=Path,
        default=PROJECT_ROOT / "results/e10_svm_kfold_summary.md",
    )
    parser.add_argument("--tracker-csv", type=Path, default=DEFAULT_TRACKER_CSV)
    parser.add_argument("--e4-metrics", type=Path, default=DEFAULT_BASELINE_METRICS)
    parser.add_argument(
        "--e8-metrics",
        type=Path,
        default=PROJECT_ROOT / "results/e8_tfidf_domain_svm/metrics.json",
    )
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--svd-components", type=int, default=RBF_SVD_COMPONENTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total_t0 = time.perf_counter()

    print("Loading train+val (dev pool) and untouched test split...")
    data, domain_names = load_dev_and_test(args.splits_dir, args.domain_dir)
    sizes = data["split_sizes"]
    print(
        f"Loaded dev={sizes['dev']:,} (train={sizes['train']:,} + val={sizes['val']:,}), "
        f"test={sizes['test']:,} | domain_cols={len(domain_names)}",
        flush=True,
    )

    dev_domain_log = apply_log1p(data["dev_domain"])
    test_domain_log = apply_log1p(data["test_domain"])

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    split_indices = list(skf.split(np.zeros(sizes["dev"]), data["y_dev"]))

    print(
        f"\n=== Preparing {args.n_splits} leak-free folds (TF-IDF + StandardScaler + SVD-{args.svd_components} fit strictly on fold_train) ===",
        flush=True,
    )
    fold_prep_t0 = time.perf_counter()
    folds = Parallel(n_jobs=min(args.n_splits, 5))(
        delayed(prepare_fold_features)(
            fold_idx=idx + 1,
            tr_idx=tr_idx,
            va_idx=va_idx,
            dev_texts=data["dev_texts"],
            dev_domain_log=dev_domain_log,
            y_dev=data["y_dev"],
            svd_components=args.svd_components,
            seed=args.seed,
        )
        for idx, (tr_idx, va_idx) in enumerate(split_indices)
    )
    folds.sort(key=lambda f: f["fold"])
    fold_svd_vars = [f["svd_explained_var"] for f in folds]
    print(
        f"Prepared {len(folds)} folds in {time.perf_counter() - fold_prep_t0:.2f}s | "
        f"SVD-{args.svd_components} explained var: {np.mean(fold_svd_vars)*100:.2f}% ± {np.std(fold_svd_vars, ddof=1)*100:.2f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Part 1: 5-Fold CV for LinearSVC (TF-IDF + Domain)
    # ------------------------------------------------------------------
    lin_configs = [
        (c_val, cw, w_val)
        for w_val in LINEAR_DOMAIN_WEIGHTS
        for c_val in LINEAR_C_GRID
        for cw in LINEAR_CLASS_WEIGHTS
    ]
    print(
        f"\n=== E10a: 5-Fold Stratified CV for LinearSVC ({len(lin_configs)} configs × {args.n_splits} folds = {len(lin_configs) * args.n_splits} fits) ===",
        flush=True,
    )
    lin_t0 = time.perf_counter()
    lin_jobs = [
        (cfg_idx, fold, c_val, cw, w_val)
        for cfg_idx, (c_val, cw, w_val) in enumerate(lin_configs)
        for fold in folds
    ]
    lin_raw = Parallel(n_jobs=args.n_jobs)(
        delayed(_run_linear_fold)(fold, c_val, cw, w_val, args.seed)
        for _, fold, c_val, cw, w_val in lin_jobs
    )

    lin_grouped: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(lin_configs))}
    for (cfg_idx, *_), res in zip(lin_jobs, lin_raw):
        lin_grouped[cfg_idx].append(res)

    lin_rows: list[dict[str, Any]] = []
    lin_per_fold_by_cfg: dict[tuple[float, str, float], list[dict[str, Any]]] = {}
    for cfg_idx, (c_val, cw, w_val) in enumerate(lin_configs):
        summary, _, per_fold = aggregate_cv_config(
            "LinearSVC", c_val, cw, w_val, lin_grouped[cfg_idx], data["y_dev"]
        )
        lin_rows.append(summary)
        lin_per_fold_by_cfg[(c_val, str(cw), w_val)] = per_fold

    lin_rows = sort_cv_rows(lin_rows)
    lin_best = lin_rows[0]
    lin_winner_folds = lin_per_fold_by_cfg[
        (lin_best["C"], lin_best["class_weight_label"], lin_best["domain_weight"])
    ]
    print(
        f"LinearSVC CV finished in {time.perf_counter() - lin_t0:.2f}s | "
        f"Best: C={lin_best['C']:g}, cw={lin_best['class_weight_label']}, w={lin_best['domain_weight']:g} | "
        f"CV Macro-F1={lin_best['cv_mean_macro_f1']:.4f} ± {lin_best['cv_std_macro_f1']:.4f}, "
        f"QWK={lin_best['cv_mean_qwk']:.4f} ± {lin_best['cv_std_qwk']:.4f}",
        flush=True,
    )
    for row in lin_rows[:5]:
        print(
            f"  [Linear top] C={row['C']:g}, cw={row['class_weight_label']:8s}, w={row['domain_weight']:g} -> "
            f"CV F1={row['cv_mean_macro_f1']:.4f}±{row['cv_std_macro_f1']:.4f}, "
            f"QWK={row['cv_mean_qwk']:.4f}±{row['cv_std_qwk']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Part 2: 5-Fold CV for RBF SVC (SVD-300 TF-IDF + Domain)
    # ------------------------------------------------------------------
    rbf_configs = [
        (c_val, cw, w_val)
        for w_val in RBF_DOMAIN_WEIGHTS
        for c_val in RBF_C_GRID
        for cw in RBF_CLASS_WEIGHTS
    ]
    print(
        f"\n=== E10b: 5-Fold Stratified CV for RBF SVC ({len(rbf_configs)} configs × {args.n_splits} folds = {len(rbf_configs) * args.n_splits} fits) ===",
        flush=True,
    )
    rbf_t0 = time.perf_counter()
    rbf_jobs = [
        (cfg_idx, fold, c_val, cw, w_val)
        for cfg_idx, (c_val, cw, w_val) in enumerate(rbf_configs)
        for fold in folds
    ]
    rbf_raw = Parallel(n_jobs=args.n_jobs)(
        delayed(_run_rbf_fold)(fold, c_val, cw, w_val, RBF_CACHE_SIZE_MB)
        for _, fold, c_val, cw, w_val in rbf_jobs
    )

    rbf_grouped: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(rbf_configs))}
    for (cfg_idx, *_), res in zip(rbf_jobs, rbf_raw):
        rbf_grouped[cfg_idx].append(res)

    rbf_rows: list[dict[str, Any]] = []
    rbf_per_fold_by_cfg: dict[tuple[float, str, float], list[dict[str, Any]]] = {}
    for cfg_idx, (c_val, cw, w_val) in enumerate(rbf_configs):
        summary, _, per_fold = aggregate_cv_config(
            "RBF_SVC", c_val, cw, w_val, rbf_grouped[cfg_idx], data["y_dev"]
        )
        rbf_rows.append(summary)
        rbf_per_fold_by_cfg[(c_val, str(cw), w_val)] = per_fold

    rbf_rows = sort_cv_rows(rbf_rows)
    rbf_best = rbf_rows[0]
    rbf_winner_folds = rbf_per_fold_by_cfg[
        (rbf_best["C"], rbf_best["class_weight_label"], rbf_best["domain_weight"])
    ]
    print(
        f"RBF SVC CV finished in {time.perf_counter() - rbf_t0:.2f}s | "
        f"Best: C={rbf_best['C']:g}, cw={rbf_best['class_weight_label']}, w={rbf_best['domain_weight']:g} | "
        f"CV Macro-F1={rbf_best['cv_mean_macro_f1']:.4f} ± {rbf_best['cv_std_macro_f1']:.4f}, "
        f"QWK={rbf_best['cv_mean_qwk']:.4f} ± {rbf_best['cv_std_qwk']:.4f}",
        flush=True,
    )
    for row in rbf_rows[:5]:
        print(
            f"  [RBF top]    C={row['C']:g}, cw={row['class_weight_label']:8s}, w={row['domain_weight']:g} -> "
            f"CV F1={row['cv_mean_macro_f1']:.4f}±{row['cv_std_macro_f1']:.4f}, "
            f"QWK={row['cv_mean_qwk']:.4f}±{row['cv_std_qwk']:.4f}",
            flush=True,
        )

    # Save CV grids and winner fold table
    lin_grid_df = strip_nested_for_csv(lin_rows)
    rbf_grid_df = strip_nested_for_csv(rbf_rows)
    lin_grid_df.to_csv(out_dir / "linear_cv_grid_results.csv", index=False)
    rbf_grid_df.to_csv(out_dir / "rbf_cv_grid_results.csv", index=False)

    fold_winner_df = pd.DataFrame(lin_winner_folds + rbf_winner_folds)
    fold_winner_df.to_csv(out_dir / "fold_metrics_winners.csv", index=False)

    # Paired fold-by-fold comparison
    delta_f1s = [r["macro_f1"] - l["macro_f1"] for l, r in zip(lin_winner_folds, rbf_winner_folds)]
    delta_qwks = [r["qwk"] - l["qwk"] for l, r in zip(lin_winner_folds, rbf_winner_folds)]
    paired_cmp = {
        "fold_delta_macro_f1_rbf_minus_linear": [float(v) for v in delta_f1s],
        "mean_delta_macro_f1": float(np.mean(delta_f1s)),
        "std_delta_macro_f1": float(np.std(delta_f1s, ddof=1)),
        "rbf_wins_macro_f1": int(sum(v > 0 for v in delta_f1s)),
        "fold_delta_qwk_rbf_minus_linear": [float(v) for v in delta_qwks],
        "mean_delta_qwk": float(np.mean(delta_qwks)),
        "std_delta_qwk": float(np.std(delta_qwks, ddof=1)),
        "rbf_wins_qwk": int(sum(v > 0 for v in delta_qwks)),
    }

    # ------------------------------------------------------------------
    # Part 3: Refit both CV winners on full dev (train+val) and test ONCE
    # ------------------------------------------------------------------
    print("\n=== Refitting Both CV Winners on Full Dev (22,439 rows) & Evaluating Once on Held-Out Test (2,494 rows) ===", flush=True)

    full_tfidf = TfidfVectorizer(**TFIDF_PARAMS)
    x_dev_tfidf = full_tfidf.fit_transform(data["dev_texts"]).tocsr()
    x_test_tfidf = full_tfidf.transform(data["test_texts"]).tocsr()

    full_scaler = StandardScaler()
    x_dev_dom = full_scaler.fit_transform(dev_domain_log).astype(np.float64)
    x_test_dom = full_scaler.transform(test_domain_log).astype(np.float64)

    # 3a. Refit LinearSVC winner
    x_dev_lin = sparse.hstack([x_dev_tfidf, sparse.csr_matrix(x_dev_dom) * float(lin_best["domain_weight"])], format="csr")
    x_test_lin = sparse.hstack([x_test_tfidf, sparse.csr_matrix(x_test_dom) * float(lin_best["domain_weight"])], format="csr")

    lin_model, lin_fit_sec, lin_ok, lin_max_iter, lin_n_iter, lin_warn = fit_linear_svc_timed(
        x_dev_lin,
        data["y_dev"],
        c_val=lin_best["C"],
        class_weight=lin_best["class_weight"],
        seed=args.seed,
    )
    if not lin_ok:
        raise RuntimeError(f"Final LinearSVC refit did not converge: {lin_warn}")

    t0 = time.perf_counter()
    lin_dev_pred = lin_model.predict(x_dev_lin)
    lin_dev_inf = time.perf_counter() - t0
    t0 = time.perf_counter()
    lin_test_pred = lin_model.predict(x_test_lin)
    lin_test_inf = time.perf_counter() - t0

    lin_dev_metrics = evaluate(data["y_dev"], lin_dev_pred)
    lin_test_metrics = evaluate(data["y_test"], lin_test_pred)

    joblib.dump(
        {
            "model": lin_model,
            "vectorizer": full_tfidf,
            "scaler": full_scaler,
            "heavy_tailed_cols": list(HEAVY_TAILED_COLS),
            "domain_weight": float(lin_best["domain_weight"]),
            "domain_feature_names": domain_names,
            "class_order": CLASS_ORDER,
        },
        out_dir / "selected_linear_svm_cv.joblib",
    )
    (out_dir / "classification_report_linear_test.txt").write_text(
        classification_report(
            data["y_test"], lin_test_pred, labels=LABELS, target_names=CLASS_ORDER, digits=4, zero_division=0
        ),
        encoding="utf-8",
    )
    print(
        f"LinearSVC Test: Macro-F1={lin_test_metrics['macro_f1']:.4f}, Acc={lin_test_metrics['accuracy']:.4f}, "
        f"QWK={lin_test_metrics['qwk']:.4f}, MAE={lin_test_metrics['ordinal_mae']:.4f}, ±1={lin_test_metrics['adjacent_accuracy']:.4f} "
        f"(refit={lin_fit_sec:.2f}s)",
        flush=True,
    )

    # 3b. Refit RBF SVC winner
    t_svd = time.perf_counter()
    full_svd = TruncatedSVD(n_components=args.svd_components, n_iter=5, random_state=args.seed)
    x_dev_svd = full_svd.fit_transform(x_dev_tfidf).astype(np.float64)
    x_test_svd = full_svd.transform(x_test_tfidf).astype(np.float64)
    full_svd_sec = time.perf_counter() - t_svd
    full_svd_var = float(np.sum(full_svd.explained_variance_ratio_))

    x_dev_rbf = np.hstack([x_dev_svd, x_dev_dom * float(rbf_best["domain_weight"])])
    x_test_rbf = np.hstack([x_test_svd, x_test_dom * float(rbf_best["domain_weight"])])

    rbf_model = SVC(
        C=rbf_best["C"],
        kernel="rbf",
        gamma="scale",
        class_weight=rbf_best["class_weight"],
        cache_size=RBF_CACHE_SIZE_MB,
    )
    t0 = time.perf_counter()
    rbf_model.fit(x_dev_rbf, data["y_dev"])
    rbf_fit_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    rbf_dev_pred = rbf_model.predict(x_dev_rbf)
    rbf_dev_inf = time.perf_counter() - t0
    t0 = time.perf_counter()
    rbf_test_pred = rbf_model.predict(x_test_rbf)
    rbf_test_inf = time.perf_counter() - t0

    rbf_dev_metrics = evaluate(data["y_dev"], rbf_dev_pred)
    rbf_test_metrics = evaluate(data["y_test"], rbf_test_pred)

    joblib.dump(
        {
            "model": rbf_model,
            "vectorizer": full_tfidf,
            "svd": full_svd,
            "scaler": full_scaler,
            "heavy_tailed_cols": list(HEAVY_TAILED_COLS),
            "domain_weight": float(rbf_best["domain_weight"]),
            "domain_feature_names": domain_names,
            "class_order": CLASS_ORDER,
        },
        out_dir / "selected_rbf_svm_cv.joblib",
    )
    (out_dir / "classification_report_rbf_test.txt").write_text(
        classification_report(
            data["y_test"], rbf_test_pred, labels=LABELS, target_names=CLASS_ORDER, digits=4, zero_division=0
        ),
        encoding="utf-8",
    )
    print(
        f"RBF SVC   Test: Macro-F1={rbf_test_metrics['macro_f1']:.4f}, Acc={rbf_test_metrics['accuracy']:.4f}, "
        f"QWK={rbf_test_metrics['qwk']:.4f}, MAE={rbf_test_metrics['ordinal_mae']:.4f}, ±1={rbf_test_metrics['adjacent_accuracy']:.4f} "
        f"(refit={rbf_fit_sec:.2f}s, n_support={int(np.sum(rbf_model.n_support_)):,})",
        flush=True,
    )

    # Generate figures
    plot_cv_tuning_curves(lin_grid_df, rbf_grid_df, lin_best, rbf_best, out_dir / "cv_tuning_curves.png")
    plot_fold_comparison(lin_winner_folds, rbf_winner_folds, out_dir / "cv_fold_comparison.png")
    plot_side_by_side_confusion(
        lin_test_metrics["confusion_matrix"],
        rbf_test_metrics["confusion_matrix"],
        out_dir / "confusion_matrices_test.png",
    )

    # Save metrics JSON
    result: dict[str, Any] = {
        "experiment": "E10_SVM_5FOLD_CV",
        "baseline_experiment_id": BASELINE_EXPERIMENT_ID,
        "seed": int(args.seed),
        "n_splits": int(args.n_splits),
        "class_names": CLASS_ORDER,
        "split_sizes": sizes,
        "tfidf_params": TFIDF_PARAMS,
        "heavy_tailed_cols": list(HEAVY_TAILED_COLS),
        "svd_components": int(args.svd_components),
        "fold_svd_explained_var_mean": float(np.mean(fold_svd_vars)),
        "fold_svd_explained_var_std": float(np.std(fold_svd_vars, ddof=1)),
        "paired_fold_comparison": paired_cmp,
        "total_runtime_seconds": float(time.perf_counter() - total_t0),
        "linear_svc": {
            "experiment_id": LINEAR_EXPERIMENT_ID,
            "total_grid_configs": len(lin_rows),
            "converged_configs": sum(1 for r in lin_rows if r["all_folds_converged"]),
            "best_cv": {k: v for k, v in lin_best.items() if k != "oof_metrics"},
            "oof_metrics": lin_best["oof_metrics"],
            "winner_folds": lin_winner_folds,
            "refit_dev": {
                "training_seconds": float(lin_fit_sec),
                "converged": bool(lin_ok),
                "max_iter": int(lin_max_iter),
                "n_iter": lin_n_iter,
                "dev": {"metrics": lin_dev_metrics, "inference_seconds": float(lin_dev_inf)},
                "test": {"metrics": lin_test_metrics, "inference_seconds": float(lin_test_inf)},
            },
        },
        "rbf_svc": {
            "experiment_id": RBF_EXPERIMENT_ID,
            "total_grid_configs": len(rbf_rows),
            "converged_configs": len(rbf_rows),
            "best_cv": {k: v for k, v in rbf_best.items() if k != "oof_metrics"},
            "oof_metrics": rbf_best["oof_metrics"],
            "winner_folds": rbf_winner_folds,
            "refit_dev": {
                "svd_seconds": float(full_svd_sec),
                "svd_explained_var": float(full_svd_var),
                "training_seconds": float(rbf_fit_sec),
                "n_support_total": int(np.sum(rbf_model.n_support_)),
                "dev": {"metrics": rbf_dev_metrics, "inference_seconds": float(rbf_dev_inf)},
                "test": {"metrics": rbf_test_metrics, "inference_seconds": float(rbf_test_inf)},
            },
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    # Log both winners into results/experiment_tracker.csv
    tracker_sizes = {"train": sizes["dev"], "val": sizes["dev"], "test": sizes["test"]}
    lin_cv_as_val = {
        "macro_f1": lin_best["cv_mean_macro_f1"],
        "accuracy": lin_best["cv_mean_accuracy"],
        "qwk": lin_best["cv_mean_qwk"],
        "ordinal_mae": lin_best["cv_mean_ordinal_mae"],
        "adjacent_accuracy": lin_best["cv_mean_adjacent_accuracy"],
    }
    rbf_cv_as_val = {
        "macro_f1": rbf_best["cv_mean_macro_f1"],
        "accuracy": rbf_best["cv_mean_accuracy"],
        "qwk": rbf_best["cv_mean_qwk"],
        "ordinal_mae": rbf_best["cv_mean_ordinal_mae"],
        "adjacent_accuracy": rbf_best["cv_mean_adjacent_accuracy"],
    }

    log_experiment(
        experiment_id=LINEAR_EXPERIMENT_ID,
        model=f"LinearSVC 5-fold CV (C={lin_best['C']:g}, cw={lin_best['class_weight_label']}, w={lin_best['domain_weight']:g})",
        val_metrics=lin_cv_as_val,
        test_metrics=lin_test_metrics,
        split_sizes=tracker_sizes,
        seed=args.seed,
        notes=(
            f"Leak-free 5-fold StratifiedKFold on train+val (22,439); TF-IDF(10k)+30 domain log1p+StandardScaler fit per fold; "
            f"val_* cols = 5-fold CV mean (F1 std={lin_best['cv_std_macro_f1']:.4f}); refit on dev for test"
        ),
        tracker_csv=args.tracker_csv,
        baseline_metrics_path=args.e4_metrics,
    )
    log_experiment(
        experiment_id=RBF_EXPERIMENT_ID,
        model=f"RBF SVC 5-fold CV (SVD-{args.svd_components}, C={rbf_best['C']:g}, cw={rbf_best['class_weight_label']}, w={rbf_best['domain_weight']:g})",
        val_metrics=rbf_cv_as_val,
        test_metrics=rbf_test_metrics,
        split_sizes=tracker_sizes,
        seed=args.seed,
        notes=(
            f"Leak-free 5-fold StratifiedKFold on train+val (22,439); SVD-{args.svd_components}+30 domain log1p+StandardScaler fit per fold; "
            f"val_* cols = 5-fold CV mean (F1 std={rbf_best['cv_std_macro_f1']:.4f}); refit on dev for test"
        ),
        tracker_csv=args.tracker_csv,
        baseline_metrics_path=args.e4_metrics,
    )

    e4_result = load_saved_e4_result(args.e4_metrics)
    e8_result = None
    if Path(args.e8_metrics).exists():
        with Path(args.e8_metrics).open(encoding="utf-8") as file:
            e8_result = json.load(file)

    write_summary_markdown(result, e4_result, e8_result, args.summary_md)
    print(f"\nDone in {time.perf_counter() - total_t0:.1f}s. Summary saved to {args.summary_md}", flush=True)


if __name__ == "__main__":
    main()
