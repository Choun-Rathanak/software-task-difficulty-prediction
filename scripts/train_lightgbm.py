"""E9: Train LightGBM on domain features alone and on domain + train-only SVD TF-IDF."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import classification_report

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


DEFAULT_SVD_DIMS: tuple[int, ...] = (100, 200, 300)
NUM_LEAVES_GRID: tuple[int, ...] = (15, 31, 63)
MIN_CHILD_SAMPLES_GRID: tuple[int, ...] = (20, 50)
CLASS_WEIGHTS_GRID: tuple[str | None, ...] = (None, "balanced")
LEARNING_RATE = 0.05
MAX_ESTIMATORS = 2000
EARLY_STOPPING_ROUNDS = 50


def load_aligned_data(
    tfidf_dir: Path,
    domain_dir: Path,
    splits_dir: Path,
) -> tuple[dict[str, sparse.csr_matrix], dict[str, pd.DataFrame], dict[str, np.ndarray], list[str]]:
    """Load TF-IDF, raw domain CSVs, and labels with strict row/label alignment checks."""
    tfidf_dir = Path(tfidf_dir)
    domain_dir = Path(domain_dir)
    splits_dir = Path(splits_dir)

    with (tfidf_dir / "tfidf_metadata.json").open(encoding="utf-8") as file:
        tfidf_meta = json.load(file)
    with (splits_dir / "label_mapping.json").open(encoding="utf-8") as file:
        mapping = json.load(file)
    assert tfidf_meta["class_order"] == CLASS_ORDER
    assert mapping["label_to_id"] == {c: i for i, c in enumerate(CLASS_ORDER)}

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
        assert np.array_equal(y_from_npy, y_from_csv), (
            f"{split} label order mismatch between y_*.npy and split CSV"
        )
        assert list(dom_df.columns) == expected_domain_names, (
            f"{split} domain feature columns mismatch"
        )
        assert not dom_df.isna().any().any(), f"{split} domain features contain NaN"
        assert np.isfinite(dom_df.to_numpy(dtype=float)).all(), (
            f"{split} domain features contain Inf"
        )
        assert set(y_from_npy) == set(LABELS), f"{split} missing class labels"

        x_tfidf[split] = x_tf
        x_domain[split] = dom_df.astype(np.float32)
        y[split] = y_from_npy

    return x_tfidf, x_domain, y, list(expected_domain_names)


def fit_train_only_svd(
    x_tfidf: dict[str, sparse.csr_matrix],
    n_components: int,
    seed: int,
) -> tuple[dict[str, pd.DataFrame], TruncatedSVD, float, float]:
    """Fit TruncatedSVD strictly on train TF-IDF and transform train/val/test."""
    start = time.perf_counter()
    svd = TruncatedSVD(n_components=n_components, n_iter=5, random_state=seed)
    tr_svd = svd.fit_transform(x_tfidf["train"]).astype(np.float32)
    val_svd = svd.transform(x_tfidf["val"]).astype(np.float32)
    test_svd = svd.transform(x_tfidf["test"]).astype(np.float32)
    svd_seconds = time.perf_counter() - start
    explained_var = float(np.sum(svd.explained_variance_ratio_))

    cols = [f"svd_{i:03d}" for i in range(n_components)]
    frames = {
        "train": pd.DataFrame(tr_svd, columns=cols),
        "val": pd.DataFrame(val_svd, columns=cols),
        "test": pd.DataFrame(test_svd, columns=cols),
    }
    return frames, svd, svd_seconds, explained_var


def concat_domain_svd(
    x_domain: dict[str, pd.DataFrame],
    x_svd: dict[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Concatenate raw domain features with train-fit SVD TF-IDF components."""
    return {
        split: pd.concat(
            [
                x_domain[split].reset_index(drop=True),
                x_svd[split].reset_index(drop=True),
            ],
            axis=1,
        )
        for split in ("train", "val", "test")
    }


def build_lgbm_classifier(
    num_leaves: int,
    min_child_samples: int,
    class_weight: str | None,
    seed: int,
    n_jobs: int,
) -> lgb.LGBMClassifier:
    """Create a regularized 5-class multiclass LightGBM classifier."""
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(CLASS_ORDER),
        learning_rate=LEARNING_RATE,
        n_estimators=MAX_ESTIMATORS,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=n_jobs,
        verbosity=-1,
        force_col_wise=True,
    )


def fit_and_validate_lgbm(
    x_tr: pd.DataFrame,
    y_tr: np.ndarray,
    x_val: pd.DataFrame,
    y_val: np.ndarray,
    feature_set: str,
    svd_components: int,
    svd_explained_var: float,
    num_leaves: int,
    min_child_samples: int,
    class_weight: str | None,
    seed: int,
    n_jobs: int,
) -> tuple[lgb.LGBMClassifier, dict[str, Any]]:
    """Train one LightGBM configuration with early stopping on validation."""
    model = build_lgbm_classifier(
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        class_weight=class_weight,
        seed=seed,
        n_jobs=n_jobs,
    )
    t0 = time.perf_counter()
    model.fit(
        x_tr,
        y_tr,
        eval_set=[(x_val, y_val)],
        eval_metric="multi_logloss",
        callbacks=[lgb.early_stopping(stopping_rounds=EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    train_seconds = time.perf_counter() - t0
    best_iter = int(model.best_iteration_ or MAX_ESTIMATORS)

    t_val = time.perf_counter()
    val_pred = model.predict(x_val, num_iteration=best_iter)
    val_infer_seconds = time.perf_counter() - t_val
    val_m = evaluate(y_val, val_pred)

    best_logloss = None
    if hasattr(model, "best_score_") and "valid_0" in model.best_score_:
        best_logloss = float(model.best_score_["valid_0"].get("multi_logloss", np.nan))

    row = {
        "feature_set": feature_set,
        "svd_components": int(svd_components),
        "n_features": int(x_tr.shape[1]),
        "svd_explained_var": float(svd_explained_var),
        "num_leaves": int(num_leaves),
        "min_child_samples": int(min_child_samples),
        "class_weight": class_weight,
        "class_weight_label": str(class_weight),
        "learning_rate": float(LEARNING_RATE),
        "best_iteration": best_iter,
        "val_multi_logloss": best_logloss,
        "train_seconds": float(train_seconds),
        "val_inference_seconds": float(val_infer_seconds),
        "val_accuracy": float(val_m["accuracy"]),
        "val_macro_f1": float(val_m["macro_f1"]),
        "val_weighted_f1": float(val_m["weighted_f1"]),
        "val_ordinal_mae": float(val_m["ordinal_mae"]),
        "val_adjacent_accuracy": float(val_m["adjacent_accuracy"]),
        "val_qwk": float(val_m["qwk"]),
    }
    return model, row


def rank_key(row: dict[str, Any]) -> tuple[float, float, int, int]:
    """Selection key: highest val macro-F1, then val QWK, then fewer features, then smaller leaves."""
    return (
        float(row["val_macro_f1"]),
        float(row["val_qwk"]),
        -int(row["n_features"]),
        -int(row["num_leaves"]),
    )


def extract_feature_importance(
    model: lgb.LGBMClassifier,
    feature_names: list[str],
    domain_feature_set: set[str],
) -> pd.DataFrame:
    """Return gain and split importance sorted by total gain."""
    booster = model.booster_
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    total_gain = float(np.sum(gain)) or 1.0
    total_split = float(np.sum(split)) or 1.0
    df = pd.DataFrame(
        {
            "feature": feature_names,
            "group": [
                "domain" if name in domain_feature_set else "svd_tfidf"
                for name in feature_names
            ],
            "gain": gain.astype(float),
            "gain_share": gain.astype(float) / total_gain,
            "split": split.astype(int),
            "split_share": split.astype(float) / total_split,
        }
    )
    return df.sort_values(["gain", "split"], ascending=False).reset_index(drop=True)


def plot_val_comparison(
    grid_df: pd.DataFrame,
    e4_val: dict[str, Any],
    e8_val: dict[str, Any] | None,
    out_path: Path,
) -> None:
    """Plot validation Macro-F1 and QWK for E9 variants vs E4 and E8."""
    labels: list[str] = ["E4\nTF-IDF\nLinearSVC"]
    f1s: list[float] = [float(e4_val["macro_f1"])]
    qwks: list[float] = [float(e4_val["qwk"])]
    colors: list[str] = ["#7f8c8d"]

    if e8_val is not None:
        labels.append("E8\nTF-IDF+Dom\nLinearSVC")
        f1s.append(float(e8_val["macro_f1"]))
        qwks.append(float(e8_val["qwk"]))
        colors.append("#2980b9")

    # Best domain-only
    dom_only = grid_df[grid_df["feature_set"] == "domain_only"]
    if not dom_only.empty:
        best_dom = dom_only.iloc[0]
        labels.append("E9a\nDomain only\nLightGBM")
        f1s.append(float(best_dom["val_macro_f1"]))
        qwks.append(float(best_dom["val_qwk"]))
        colors.append("#e67e22")

    # Best per SVD dim
    svd_sub = grid_df[grid_df["feature_set"] == "domain_plus_svd"]
    for k in sorted(svd_sub["svd_components"].unique()):
        best_k = svd_sub[svd_sub["svd_components"] == k].iloc[0]
        labels.append(f"E9b\nDom+SVD({k})\nLightGBM")
        f1s.append(float(best_k["val_macro_f1"]))
        qwks.append(float(best_k["val_qwk"]))
        colors.append("#27ae60")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(labels))

    for ax, vals, title, ylabel in (
        (axes[0], f1s, "Validation Macro-F1", "Macro-F1"),
        (axes[1], qwks, "Validation QWK (Ordinal Agreement)", "Quadratic Weighted Kappa"),
    ):
        bars = ax.bar(x, vals, color=colors, width=0.6, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ymin = max(0.0, min(vals) - 0.06)
        ymax = min(1.0, max(vals) + 0.05)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", alpha=0.3)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.004,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    fig.suptitle("E9 LightGBM Validation Comparison vs. E4 & E8 LinearSVC", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(
    imp_df: pd.DataFrame,
    title: str,
    out_path: Path,
    top_n: int = 20,
) -> None:
    """Horizontal bar plot of top features by total split gain."""
    top = imp_df.head(top_n).iloc[::-1]
    palette = {"domain": "#e67e22", "svd_tfidf": "#2980b9"}
    bar_colors = [palette.get(g, "#7f8c8d") for g in top["group"]]

    fig, ax = plt.subplots(figsize=(9.5, max(5.2, top_n * 0.28)))
    ax.barh(top["feature"], top["gain_share"] * 100.0, color=bar_colors, edgecolor="black", linewidth=0.4)
    ax.set_xlabel("Share of Total Gain (%)")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)

    if set(top["group"]) == {"domain", "svd_tfidf"}:
        from matplotlib.patches import Patch

        ax.legend(
            handles=[
                Patch(facecolor="#e67e22", edgecolor="black", label="Domain feature"),
                Patch(facecolor="#2980b9", edgecolor="black", label="SVD TF-IDF component"),
            ],
            loc="lower right",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm: list[list[int]], title: str, out_path: Path) -> None:
    """Plot 5x5 test confusion matrix with counts and row percentages."""
    arr = np.asarray(cm, dtype=int)
    row_sums = arr.sum(axis=1, keepdims=True)
    pct = np.divide(arr, row_sums, out=np.zeros_like(arr, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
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
                fontsize=8.5,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def write_summary_markdown(
    summary_path: Path,
    result: dict[str, Any],
    e4_result: dict[str, Any],
    e8_result: dict[str, Any] | None,
    grid_df: pd.DataFrame,
    imp_dom_df: pd.DataFrame,
    imp_win_df: pd.DataFrame,
) -> None:
    """Write report-ready E9 summary comparing Domain-only, Domain+SVD, E4, and E8."""
    winner_cfg = result["winner_config"]
    win_train = result["winner"]["train"]["metrics"]
    win_val = result["winner"]["val"]["metrics"]
    win_test = result["winner"]["test"]["metrics"]

    e4_train = e4_result["linear"]["train"]["metrics"]
    e4_val = e4_result["linear"]["val"]["metrics"]
    e4_test = e4_result["linear"]["test"]["metrics"]

    e8_train = e8_result["selected"]["train"]["metrics"] if e8_result else None
    e8_val = e8_result["selected"]["val"]["metrics"] if e8_result else None
    e8_test = e8_result["selected"]["test"]["metrics"] if e8_result else None

    dom_best = result["best_domain_only_val"]
    svd_best = result["best_domain_plus_svd_val"]
    dom_gain_share = float(imp_win_df.loc[imp_win_df["group"] == "domain", "gain_share"].sum())
    svd_gain_share = float(imp_win_df.loc[imp_win_df["group"] == "svd_tfidf", "gain_share"].sum())

    cm = win_test["confusion_matrix"]
    pairs = sorted(
        [
            (int(cm[i][j]), CLASS_ORDER[i], CLASS_ORDER[j])
            for i in LABELS
            for j in LABELS
            if i != j
        ],
        reverse=True,
    )

    lines = [
        "# E9 — LightGBM on Domain Features & Domain + SVD-Reduced TF-IDF",
        "",
        "Tree-based model experiment testing whether gradient boosted trees exploit threshold/non-linear rules on the 30 E7 domain features alone (`E9a`) and combined with train-only `TruncatedSVD` TF-IDF (`E9b`).",
        "",
        "## Setup & Leakage Protocol",
        "",
        f"- **Experiment ID:** `{result['experiment_id']}`",
        f"- **Model family:** `lightgbm.LGBMClassifier` (`objective='multiclass'`, `num_class=5`, `learning_rate={LEARNING_RATE}`, `early_stopping={EARLY_STOPPING_ROUNDS}` on validation `multi_logloss`, `seed={result['seed']}`)",
        f"- **Splits (exact alignment):** train / val / test = `{result['split_sizes']['train']:,} / {result['split_sizes']['val']:,} / {result['split_sizes']['test']:,}`",
        "- **Domain features:** Raw unscaled 30 E7 features (no scaling needed for tree splits; preserves exact thresholds like `N ≤ 20`, `f_max_exp10`, `f_len_chars`).",
        f"- **SVD TF-IDF (zero leakage):** `TruncatedSVD(n_components=k, n_iter=5, random_state={result['seed']})` fit **strictly on `X_train_tfidf`**, then `.transform()` applied to `val` and `test`, for `k ∈ {list(result['svd_dims'])}`.",
        f"- **Validation grid:** `num_leaves ∈ {list(NUM_LEAVES_GRID)}` × `min_child_samples ∈ {list(MIN_CHILD_SAMPLES_GRID)}` × `class_weight ∈ {{None, 'balanced'}}` (`{result['total_grid_configs']}` total configs evaluated on validation).",
        "- **Selection rule (val only):** highest validation Macro-F1, then validation QWK, then fewer features, then smaller `num_leaves`. Only the single validation winner was evaluated on test.",
        f"- **Validation winner:** `{winner_cfg['feature_set']}` (`n_features={winner_cfg['n_features']}`, `svd_components={winner_cfg['svd_components']}`, `num_leaves={winner_cfg['num_leaves']}`, `min_child_samples={winner_cfg['min_child_samples']}`, `class_weight={winner_cfg['class_weight']}`, `best_iteration={winner_cfg['best_iteration']}`, fit time `{winner_cfg['train_seconds']:.2f}s`).",
        "",
        "## Validation Comparison: Domain-Only vs. Domain + SVD (Before Touching Test)",
        "",
        "| Variant | Features | SVD Explained Var | Best Val Config | Best Iter | Val Macro-F1 | Val Acc | Val QWK | Val MAE | Val ±1 Acc | Δ Val F1 vs E4 |",
        "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| E4 Baseline (`LinearSVC`, TF-IDF only) | 10,000 | — | `C=0.1, cw=None` | — | {e4_val['macro_f1']:.4f} | {e4_val['accuracy']:.4f} | {e4_val['qwk']:.4f} | {e4_val['ordinal_mae']:.4f} | {e4_val['adjacent_accuracy']:.4f} | +0.0000 |",
    ]
    if e8_val is not None:
        lines.append(
            f"| E8 (`LinearSVC`, TF-IDF + Domain) | 10,030 | — | `C=0.15, cw=balanced, w=0.25` | — | {e8_val['macro_f1']:.4f} | {e8_val['accuracy']:.4f} | {e8_val['qwk']:.4f} | {e8_val['ordinal_mae']:.4f} | {e8_val['adjacent_accuracy']:.4f} | {e8_val['macro_f1'] - e4_val['macro_f1']:+.4f} |"
        )

    lines.append(
        f"| E9a LightGBM (Domain features only) | 30 | — | `leaves={dom_best['num_leaves']}, min_child={dom_best['min_child_samples']}, cw={dom_best['class_weight']}` | {dom_best['best_iteration']} | {dom_best['val_macro_f1']:.4f} | {dom_best['val_accuracy']:.4f} | {dom_best['val_qwk']:.4f} | {dom_best['val_ordinal_mae']:.4f} | {dom_best['val_adjacent_accuracy']:.4f} | {dom_best['val_macro_f1'] - e4_val['macro_f1']:+.4f} |"
    )

    svd_sub = grid_df[grid_df["feature_set"] == "domain_plus_svd"]
    for k in sorted(svd_sub["svd_components"].unique()):
        bk = svd_sub[svd_sub["svd_components"] == k].iloc[0]
        star = " **(Winner)**" if (winner_cfg["feature_set"] == "domain_plus_svd" and winner_cfg["svd_components"] == int(k)) else ""
        lines.append(
            f"| E9b LightGBM (Domain + SVD-{int(k)}){star} | {int(bk['n_features'])} | {bk['svd_explained_var']*100:.1f}% | `leaves={int(bk['num_leaves'])}, min_child={int(bk['min_child_samples'])}, cw={bk['class_weight_label']}` | {int(bk['best_iteration'])} | {bk['val_macro_f1']:.4f} | {bk['val_accuracy']:.4f} | {bk['val_qwk']:.4f} | {bk['val_ordinal_mae']:.4f} | {bk['val_adjacent_accuracy']:.4f} | {bk['val_macro_f1'] - e4_val['macro_f1']:+.4f} |"
        )

    lines.extend([
        "",
        f"Domain + SVD beat Domain-only on validation by **{svd_best['val_macro_f1'] - dom_best['val_macro_f1']:+.4f} Macro-F1** and **{svd_best['val_qwk'] - dom_best['val_qwk']:+.4f} QWK**.",
        "",
        "## Full Split Performance: E9 Winner vs. E4 Baseline & E8 LinearSVC",
        "",
        "| Split | Run | Macro-F1 | Accuracy | QWK | MAE | ±1 Accuracy |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| Train | E4 Baseline (`LinearSVC`, TF-IDF only) | {e4_train['macro_f1']:.4f} | {e4_train['accuracy']:.4f} | {e4_train['qwk']:.4f} | {e4_train['ordinal_mae']:.4f} | {e4_train['adjacent_accuracy']:.4f} |",
    ])
    if e8_train is not None:
        lines.append(
            f"| Train | E8 (`LinearSVC`, TF-IDF + Domain) | {e8_train['macro_f1']:.4f} | {e8_train['accuracy']:.4f} | {e8_train['qwk']:.4f} | {e8_train['ordinal_mae']:.4f} | {e8_train['adjacent_accuracy']:.4f} |"
        )
    lines.extend([
        f"| Train | E9 Winner (`LightGBM`, {winner_cfg['feature_set']}) | {win_train['macro_f1']:.4f} | {win_train['accuracy']:.4f} | {win_train['qwk']:.4f} | {win_train['ordinal_mae']:.4f} | {win_train['adjacent_accuracy']:.4f} |",
        f"| Val | E4 Baseline (`LinearSVC`, TF-IDF only) | {e4_val['macro_f1']:.4f} | {e4_val['accuracy']:.4f} | {e4_val['qwk']:.4f} | {e4_val['ordinal_mae']:.4f} | {e4_val['adjacent_accuracy']:.4f} |",
    ])
    if e8_val is not None:
        lines.append(
            f"| Val | E8 (`LinearSVC`, TF-IDF + Domain) | {e8_val['macro_f1']:.4f} | {e8_val['accuracy']:.4f} | {e8_val['qwk']:.4f} | {e8_val['ordinal_mae']:.4f} | {e8_val['adjacent_accuracy']:.4f} |"
        )
    lines.extend([
        f"| Val | E9 Winner (`LightGBM`, {winner_cfg['feature_set']}) | {win_val['macro_f1']:.4f} | {win_val['accuracy']:.4f} | {win_val['qwk']:.4f} | {win_val['ordinal_mae']:.4f} | {win_val['adjacent_accuracy']:.4f} |",
        f"| Test | E4 Baseline (`LinearSVC`, TF-IDF only) | {e4_test['macro_f1']:.4f} | {e4_test['accuracy']:.4f} | {e4_test['qwk']:.4f} | {e4_test['ordinal_mae']:.4f} | {e4_test['adjacent_accuracy']:.4f} |",
    ])
    if e8_test is not None:
        lines.append(
            f"| Test | E8 (`LinearSVC`, TF-IDF + Domain) | {e8_test['macro_f1']:.4f} | {e8_test['accuracy']:.4f} | {e8_test['qwk']:.4f} | {e8_test['ordinal_mae']:.4f} | {e8_test['adjacent_accuracy']:.4f} |"
        )
    lines.extend([
        f"| Test | E9 Winner (`LightGBM`, {winner_cfg['feature_set']}) | {win_test['macro_f1']:.4f} | {win_test['accuracy']:.4f} | {win_test['qwk']:.4f} | {win_test['ordinal_mae']:.4f} | {win_test['adjacent_accuracy']:.4f} |",
        f"| **Test Δ vs E4** | **E9 − E4** | **{win_test['macro_f1'] - e4_test['macro_f1']:+.4f}** | **{win_test['accuracy'] - e4_test['accuracy']:+.4f}** | **{win_test['qwk'] - e4_test['qwk']:+.4f}** | **{win_test['ordinal_mae'] - e4_test['ordinal_mae']:+.4f}** | **{win_test['adjacent_accuracy'] - e4_test['adjacent_accuracy']:+.4f}** |",
    ])
    if e8_test is not None:
        lines.append(
            f"| **Test Δ vs E8** | **E9 − E8** | **{win_test['macro_f1'] - e8_test['macro_f1']:+.4f}** | **{win_test['accuracy'] - e8_test['accuracy']:+.4f}** | **{win_test['qwk'] - e8_test['qwk']:+.4f}** | **{win_test['ordinal_mae'] - e8_test['ordinal_mae']:+.4f}** | **{win_test['adjacent_accuracy'] - e8_test['adjacent_accuracy']:+.4f}** |"
        )

    lines.extend([
        "",
        "*(Higher is better for Macro-F1, Accuracy, QWK, and ±1 Accuracy; lower is better for MAE.)*",
        "",
        "## Per-Class Test Performance (E9 Winner vs. E4 & E8)",
        "",
        "| Class | Support | E4 Recall | E8 Recall | E9 Recall | Δ vs E4 | E4 F1 | E8 F1 | E9 F1 | Δ F1 vs E4 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in CLASS_ORDER:
        e4p = e4_test["per_class"][name]
        e8p = e8_test["per_class"][name] if e8_test else None
        e9p = win_test["per_class"][name]
        e8_rec_str = f"{e8p['recall']:.4f}" if e8p else "—"
        e8_f1_str = f"{e8p['f1']:.4f}" if e8p else "—"
        lines.append(
            f"| `{name}` | {e9p['support']} | {e4p['recall']:.4f} | {e8_rec_str} | {e9p['recall']:.4f} | "
            f"{e9p['recall'] - e4p['recall']:+.4f} | {e4p['f1']:.4f} | {e8_f1_str} | {e9p['f1']:.4f} | "
            f"{e9p['f1'] - e4p['f1']:+.4f} |"
        )

    lines.extend([
        "",
        "## Feature Importance Analysis (Split Gain)",
        "",
        f"- **Gain share in E9 winner:** Domain features (`30` cols) account for **{dom_gain_share * 100:.1f}%** of total split gain; SVD TF-IDF (`{winner_cfg['svd_components']}` cols) account for **{svd_gain_share * 100:.1f}%**.",
        "",
        "### Top 10 Features — E9a Domain-Only LightGBM",
        "",
        "| Rank | Feature | Gain Share (%) | Split Count |",
        "| ---: | --- | ---: | ---: |",
    ])
    for idx, row in imp_dom_df.head(10).iterrows():
        lines.append(
            f"| {idx + 1} | `{row['feature']}` | {row['gain_share'] * 100:.2f}% | {int(row['split'])} |"
        )

    lines.extend([
        "",
        "### Top 15 Features — E9 Validation Winner",
        "",
        "| Rank | Feature | Group | Gain Share (%) | Split Count |",
        "| ---: | --- | --- | ---: | ---: |",
    ])
    for idx, row in imp_win_df.head(15).iterrows():
        lines.append(
            f"| {idx + 1} | `{row['feature']}` | {row['group']} | {row['gain_share'] * 100:.2f}% | {int(row['split'])} |"
        )

    lines.extend([
        "",
        "## Error Analysis & Key Takeaways",
        "",
        "- **Most frequent test confusions:** "
        + "; ".join(f"`{actual}` → `{pred}`: {cnt}" for cnt, actual, pred in pairs[:5])
        + ".",
        f"- **Overfitting gap (Train − Test Macro-F1):** `{win_train['macro_f1'] - win_test['macro_f1']:.4f}` "
        f"(vs. E4's `{e4_train['macro_f1'] - e4_test['macro_f1']:.4f}`"
        + (f", E8's `{e8_train['macro_f1'] - e8_test['macro_f1']:.4f}`" if e8_train and e8_test else "")
        + ").",
        f"- **Tracker logged:** Upserted `{result['experiment_id']}` into `results/experiment_tracker.csv` via `scripts/eval_utils.py`.",
        "- **Saved artifacts:** `results/e9_lightgbm/` (`metrics.json`, `val_grid_results.csv`, `selected_lightgbm.joblib`, `feature_importance_domain_only.csv`, `feature_importance_winner.csv`, `classification_report_test.txt`, `val_comparison.png`, `feature_importance_domain_only.png`, `feature_importance_winner.png`, `confusion_matrix_test.png`).",
        "",
    ])

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tfidf-dir", type=Path, default=PROJECT_ROOT / "data/features/tfidf")
    parser.add_argument("--domain-dir", type=Path, default=PROJECT_ROOT / "data/features/domain")
    parser.add_argument("--splits-dir", type=Path, default=PROJECT_ROOT / "data/processed")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results/e9_lightgbm")
    parser.add_argument(
        "--summary-md",
        type=Path,
        default=PROJECT_ROOT / "results/e9_lightgbm_summary.md",
    )
    parser.add_argument("--tracker-csv", type=Path, default=DEFAULT_TRACKER_CSV)
    parser.add_argument("--e4-metrics", type=Path, default=DEFAULT_BASELINE_METRICS)
    parser.add_argument(
        "--e8-metrics",
        type=Path,
        default=PROJECT_ROOT / "results/e8_tfidf_domain_svm/metrics.json",
    )
    parser.add_argument("--svd-dims", type=int, nargs="+", default=list(DEFAULT_SVD_DIMS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading aligned TF-IDF, raw domain features, and labels...")
    x_tfidf, x_domain, y, domain_names = load_aligned_data(
        args.tfidf_dir, args.domain_dir, args.splits_dir
    )
    domain_name_set = set(domain_names)
    split_sizes = {s: int(len(y[s])) for s in ("train", "val", "test")}
    print(
        f"Loaded splits: train={split_sizes['train']}, val={split_sizes['val']}, "
        f"test={split_sizes['test']} | domain_cols={len(domain_names)}, tfidf_cols={x_tfidf['train'].shape[1]}"
    )

    grid_rows: list[dict[str, Any]] = []
    best_domain_only_model: lgb.LGBMClassifier | None = None
    best_domain_only_row: dict[str, Any] | None = None

    best_svd_model: lgb.LGBMClassifier | None = None
    best_svd_row: dict[str, Any] | None = None
    best_svd_transformer: TruncatedSVD | None = None
    best_svd_frames: dict[str, pd.DataFrame] | None = None

    # ------------------------------------------------------------------
    # Part 1: LightGBM on the 30 domain features alone
    # ------------------------------------------------------------------
    print("\n=== E9a: LightGBM on 30 Domain Features Alone ===")
    for num_leaves in NUM_LEAVES_GRID:
        for min_child in MIN_CHILD_SAMPLES_GRID:
            for cw in CLASS_WEIGHTS_GRID:
                model, row = fit_and_validate_lgbm(
                    x_tr=x_domain["train"],
                    y_tr=y["train"],
                    x_val=x_domain["val"],
                    y_val=y["val"],
                    feature_set="domain_only",
                    svd_components=0,
                    svd_explained_var=0.0,
                    num_leaves=num_leaves,
                    min_child_samples=min_child,
                    class_weight=cw,
                    seed=args.seed,
                    n_jobs=args.n_jobs,
                )
                grid_rows.append(row)
                print(
                    f"  [domain_only] leaves={num_leaves:2d} min_child={min_child:2d} "
                    f"cw={str(cw):8s} iter={row['best_iteration']:4d} | "
                    f"val F1={row['val_macro_f1']:.4f} QWK={row['val_qwk']:.4f} "
                    f"MAE={row['val_ordinal_mae']:.4f} ({row['train_seconds']:.2f}s)"
                )
                if best_domain_only_row is None or rank_key(row) > rank_key(best_domain_only_row):
                    best_domain_only_row = row
                    best_domain_only_model = model

    # ------------------------------------------------------------------
    # Part 2: LightGBM on 30 domain features + train-only SVD TF-IDF
    # ------------------------------------------------------------------
    svd_info: dict[str, dict[str, float]] = {}
    for k in sorted(set(int(d) for d in args.svd_dims)):
        print(f"\n=== E9b: Fitting Train-Only TruncatedSVD(n_components={k}) ===")
        x_svd, svd_model, svd_sec, exp_var = fit_train_only_svd(x_tfidf, n_components=k, seed=args.seed)
        svd_info[str(k)] = {
            "svd_seconds": float(svd_sec),
            "explained_variance_ratio_sum": float(exp_var),
        }
        print(f"  SVD({k}) fit on train only in {svd_sec:.2f}s | explained variance={exp_var * 100:.2f}%")
        x_comb = concat_domain_svd(x_domain, x_svd)

        for num_leaves in NUM_LEAVES_GRID:
            for min_child in MIN_CHILD_SAMPLES_GRID:
                for cw in CLASS_WEIGHTS_GRID:
                    model, row = fit_and_validate_lgbm(
                        x_tr=x_comb["train"],
                        y_tr=y["train"],
                        x_val=x_comb["val"],
                        y_val=y["val"],
                        feature_set="domain_plus_svd",
                        svd_components=k,
                        svd_explained_var=exp_var,
                        num_leaves=num_leaves,
                        min_child_samples=min_child,
                        class_weight=cw,
                        seed=args.seed,
                        n_jobs=args.n_jobs,
                    )
                    grid_rows.append(row)
                    print(
                        f"  [dom+svd({k:3d})] leaves={num_leaves:2d} min_child={min_child:2d} "
                        f"cw={str(cw):8s} iter={row['best_iteration']:4d} | "
                        f"val F1={row['val_macro_f1']:.4f} QWK={row['val_qwk']:.4f} "
                        f"MAE={row['val_ordinal_mae']:.4f} ({row['train_seconds']:.2f}s)"
                    )
                    if best_svd_row is None or rank_key(row) > rank_key(best_svd_row):
                        best_svd_row = row
                        best_svd_model = model
                        best_svd_transformer = svd_model
                        best_svd_frames = x_comb

    assert best_domain_only_row is not None and best_domain_only_model is not None
    assert best_svd_row is not None and best_svd_model is not None and best_svd_frames is not None

    grid_rows_sorted = sorted(grid_rows, key=rank_key, reverse=True)
    grid_df = pd.DataFrame(grid_rows_sorted)
    grid_df.to_csv(out_dir / "val_grid_results.csv", index=False)

    # Select overall validation winner
    if rank_key(best_svd_row) >= rank_key(best_domain_only_row):
        winner_row = best_svd_row
        winner_model = best_svd_model
        winner_frames = best_svd_frames
        winner_svd = best_svd_transformer
        experiment_id = "E9_lightgbm_domain_svd"
    else:
        winner_row = best_domain_only_row
        winner_model = best_domain_only_model
        winner_frames = x_domain
        winner_svd = None
        experiment_id = "E9_lightgbm_domain_only"

    winner_iter = int(winner_row["best_iteration"])
    winner_feature_names = list(winner_frames["train"].columns)

    print("\n=== Validation Winner Selected (Evaluating Once on Held-Out Test) ===")
    print(
        f"Winner: {experiment_id} | features={winner_row['n_features']} "
        f"(svd={winner_row['svd_components']}) | leaves={winner_row['num_leaves']} "
        f"min_child={winner_row['min_child_samples']} cw={winner_row['class_weight']} "
        f"iter={winner_iter} | val F1={winner_row['val_macro_f1']:.4f} QWK={winner_row['val_qwk']:.4f}"
    )

    winner_eval: dict[str, Any] = {}
    test_pred_arr: np.ndarray | None = None
    for split in ("train", "val", "test"):
        t0 = time.perf_counter()
        pred = winner_model.predict(winner_frames[split], num_iteration=winner_iter)
        infer_sec = time.perf_counter() - t0
        winner_eval[split] = {
            "metrics": evaluate(y[split], pred),
            "inference_seconds": float(infer_sec),
        }
        if split == "test":
            test_pred_arr = np.asarray(pred, dtype=int)

    # Also record train metrics for best domain-only for complete reporting (without touching test!)
    dom_only_train_pred = best_domain_only_model.predict(
        x_domain["train"], num_iteration=int(best_domain_only_row["best_iteration"])
    )
    dom_only_train_metrics = evaluate(y["train"], dom_only_train_pred)

    assert test_pred_arr is not None
    report_txt = classification_report(
        y["test"], test_pred_arr, labels=LABELS, target_names=CLASS_ORDER, digits=4
    )
    (out_dir / "classification_report_test.txt").write_text(report_txt, encoding="utf-8")

    # Feature importance
    imp_dom_df = extract_feature_importance(best_domain_only_model, domain_names, domain_name_set)
    imp_win_df = extract_feature_importance(winner_model, winner_feature_names, domain_name_set)
    imp_dom_df.to_csv(out_dir / "feature_importance_domain_only.csv", index=False)
    imp_win_df.to_csv(out_dir / "feature_importance_winner.csv", index=False)

    # Save winner artifact bundle
    joblib.dump(
        {
            "experiment_id": experiment_id,
            "model": winner_model,
            "svd": winner_svd,
            "best_iteration": winner_iter,
            "feature_names": winner_feature_names,
            "domain_feature_names": domain_names,
            "config": winner_row,
            "class_names": CLASS_ORDER,
        },
        out_dir / "selected_lightgbm.joblib",
    )

    # Load E4 and E8 for comparison & plots
    e4_result = load_saved_e4_result(args.e4_metrics)
    e8_result = None
    if Path(args.e8_metrics).exists():
        with Path(args.e8_metrics).open(encoding="utf-8") as file:
            e8_result = json.load(file)

    plot_val_comparison(
        grid_df=grid_df,
        e4_val=e4_result["linear"]["val"]["metrics"],
        e8_val=e8_result["selected"]["val"]["metrics"] if e8_result else None,
        out_path=out_dir / "val_comparison.png",
    )
    plot_feature_importance(
        imp_dom_df,
        title="E9a Domain-Only LightGBM — Top 20 Features by Split Gain",
        out_path=out_dir / "feature_importance_domain_only.png",
        top_n=20,
    )
    plot_feature_importance(
        imp_win_df,
        title=f"E9 Winner ({winner_row['feature_set']}, SVD={winner_row['svd_components']}) — Top 25 Features by Split Gain",
        out_path=out_dir / "feature_importance_winner.png",
        top_n=25,
    )
    plot_confusion_matrix(
        winner_eval["test"]["metrics"]["confusion_matrix"],
        title=f"E9 Winner Test Confusion Matrix ({winner_row['feature_set']}, SVD={winner_row['svd_components']})",
        out_path=out_dir / "confusion_matrix_test.png",
    )

    result_payload = {
        "experiment_id": experiment_id,
        "baseline_experiment_id": BASELINE_EXPERIMENT_ID,
        "seed": int(args.seed),
        "class_names": CLASS_ORDER,
        "split_sizes": split_sizes,
        "svd_dims": [int(d) for d in sorted(set(args.svd_dims))],
        "svd_info": svd_info,
        "selection": "validation macro-F1, then validation QWK, then fewer features, then smaller num_leaves",
        "total_grid_configs": len(grid_rows),
        "best_domain_only_val": best_domain_only_row,
        "best_domain_only_train_metrics": dom_only_train_metrics,
        "best_domain_plus_svd_val": best_svd_row,
        "winner_config": winner_row,
        "winner": winner_eval,
        "domain_gain_share_winner": float(
            imp_win_df.loc[imp_win_df["group"] == "domain", "gain_share"].sum()
        ),
        "svd_gain_share_winner": float(
            imp_win_df.loc[imp_win_df["group"] == "svd_tfidf", "gain_share"].sum()
        ),
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(result_payload, file, indent=2)

    write_summary_markdown(
        summary_path=Path(args.summary_md),
        result=result_payload,
        e4_result=e4_result,
        e8_result=e8_result,
        grid_df=grid_df,
        imp_dom_df=imp_dom_df,
        imp_win_df=imp_win_df,
    )

    # Log validation winner to experiment_tracker.csv
    if winner_row["feature_set"] == "domain_plus_svd":
        model_label = (
            f"LightGBM (Domain+SVD-{winner_row['svd_components']}, "
            f"leaves={winner_row['num_leaves']}, min_child={winner_row['min_child_samples']}, "
            f"cw={winner_row['class_weight']}, iter={winner_iter})"
        )
        notes = (
            f"30 raw domain features + train-only TruncatedSVD({winner_row['svd_components']}) TF-IDF "
            f"(explained_var={winner_row['svd_explained_var']*100:.1f}%); beat domain-only val F1 "
            f"{best_domain_only_row['val_macro_f1']:.4f} -> {winner_row['val_macro_f1']:.4f}"
        )
    else:
        model_label = (
            f"LightGBM (Domain-only, leaves={winner_row['num_leaves']}, "
            f"min_child={winner_row['min_child_samples']}, cw={winner_row['class_weight']}, "
            f"iter={winner_iter})"
        )
        notes = (
            f"30 raw domain features alone; beat domain+SVD val F1 "
            f"{best_svd_row['val_macro_f1']:.4f} -> {winner_row['val_macro_f1']:.4f}"
        )

    tracker_row = log_experiment(
        experiment_id=experiment_id,
        model=model_label,
        val_metrics=winner_eval["val"]["metrics"],
        test_metrics=winner_eval["test"]["metrics"],
        split_sizes=split_sizes,
        seed=int(args.seed),
        notes=notes,
        tracker_csv=args.tracker_csv,
        baseline_metrics_path=args.e4_metrics,
    )

    print("\n=== Final Test Metrics (Validation Winner) ===")
    tm = winner_eval["test"]["metrics"]
    print(
        f"Test Macro-F1={tm['macro_f1']:.4f} (Δ vs E4: {tracker_row['delta_test_macro_f1']}) | "
        f"Acc={tm['accuracy']:.4f} | QWK={tm['qwk']:.4f} (Δ vs E4: {tracker_row['delta_test_qwk']}) | "
        f"MAE={tm['ordinal_mae']:.4f} (Δ vs E4: {tracker_row['delta_test_mae']}) | "
        f"±1={tm['adjacent_accuracy']:.4f} (Δ vs E4: {tracker_row['delta_test_adjacent_accuracy']})"
    )
    print(f"Summary written to: {args.summary_md}")
    print(f"Tracker updated:    {args.tracker_csv}")


if __name__ == "__main__":
    main()
