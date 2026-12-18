"""E4: compare SVMs on the saved E2 TF-IDF splits (no vectorizer refit)."""

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.svm import LinearSVC, SVC

try:
    from eval_utils import (
        CLASS_ORDER,
        LABELS,
        PROJECT_ROOT,
        evaluate,
        write_e4_summary as write_summary,
    )
except ImportError:
    from scripts.eval_utils import (
        CLASS_ORDER,
        LABELS,
        PROJECT_ROOT,
        evaluate,
        write_e4_summary as write_summary,
    )


def load_features(features_dir):
    features_dir = Path(features_dir)
    x = {s: sparse.load_npz(features_dir / f"X_{s}_tfidf.npz").tocsr()
         for s in ("train", "val", "test")}
    with (features_dir / "tfidf_metadata.json").open(encoding="utf-8") as file:
        metadata = json.load(file)
    with (PROJECT_ROOT / "data/processed/label_mapping.json").open(encoding="utf-8") as file:
        mapping = json.load(file)
    assert metadata["class_order"] == CLASS_ORDER
    assert mapping["label_to_id"] == {c: i for i, c in enumerate(CLASS_ORDER)}
    vectorizer = joblib.load(features_dir / "tfidf_vectorizer.joblib")
    names = vectorizer.get_feature_names_out()
    y = {}
    for s in x:
        raw = np.load(features_dir / f"y_{s}.npy", allow_pickle=False)
        y[s] = np.array([mapping["label_to_id"][str(v)] for v in raw], dtype=int)
        assert x[s].shape[0] == len(y[s]) and x[s].shape[1] == len(names)
        assert set(y[s]) == set(LABELS)
    return x, y, names


def fit_timed(model, x, y):
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    seconds = time.perf_counter() - start
    convergence_warnings = [str(w.message) for w in caught
                            if issubclass(w.category, ConvergenceWarning)]
    n_iter = np.atleast_1d(getattr(model, "n_iter_", []))
    converged = not convergence_warnings and (
        not n_iter.size or bool(np.all(n_iter < model.max_iter))
    )
    return seconds, converged, convergence_warnings, n_iter.tolist()


def predict_timed(model, x):
    start = time.perf_counter()
    pred = model.predict(x)
    return pred, time.perf_counter() - start


def plot_grid(grid, out_dir):
    fig, ax = plt.subplots(figsize=(7, 4))
    for weight, group in grid.groupby("class_weight_label"):
        ax.plot(group["C"], group["val_macro_f1"], marker="o", label=weight)
    ax.set(xscale="log", xlabel="C", ylabel="Validation macro-F1", title="LinearSVC grid")
    ax.legend(title="class_weight")
    fig.tight_layout()
    fig.savefig(out_dir / "val_macro_f1_by_c.png", dpi=160)
    plt.close(fig)


def plot_confusion(matrix, out_dir):
    counts = np.asarray(matrix)
    normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, data, fmt, title in zip(axes, (counts, normalized), ("d", ".2f"),
                                    ("Counts", "Row normalized")):
        image = ax.imshow(data, cmap="Blues", vmin=0)
        ax.set(title=title, xlabel="Predicted", ylabel="Actual")
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xticklabels(CLASS_ORDER, rotation=45, ha="right")
        ax.set_yticklabels(CLASS_ORDER)
        for i in LABELS:
            for j in LABELS:
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                        fontsize=8, color="white" if data[i, j] > data.max() / 2 else "black")
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix_test.png", dpi=160)
    plt.close(fig)


def model_scores(model, x, y, splits):
    out = {}
    for s in splits:
        pred, seconds = predict_timed(model, x[s])
        out[s] = {"metrics": evaluate(y[s], pred), "inference_seconds": seconds}
    return out


def run_experiment(features_dir, out_dir, seed=42, run_rbf=False):
    """Fit on train, select with val, evaluate each final model on test once."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    x, y, names = load_features(features_dir)
    rows = []
    for c in (0.1, 1.0, 10.0):
        for weight in (None, "balanced"):
            max_iter = 10000
            while True:
                model = LinearSVC(C=c, class_weight=weight, max_iter=max_iter,
                                  random_state=seed)
                seconds, converged, notices, iterations = fit_timed(model, x["train"], y["train"])
                if converged or max_iter >= 50000:
                    break
                max_iter = 50000
            val_pred, infer = predict_timed(model, x["val"])
            metric = evaluate(y["val"], val_pred)
            rows.append({"C": c, "class_weight": weight,
                         "class_weight_label": str(weight), "max_iter": max_iter,
                         "converged": converged, "n_iter": iterations,
                         "warnings": notices, "train_seconds": seconds,
                         "val_inference_seconds": infer,
                         **{f"val_{k}": metric[k] for k in
                            ("accuracy", "macro_f1", "weighted_f1", "adjacent_accuracy", "qwk")}})
            print(f"Linear C={c}, weight={weight}: macro-F1={metric['macro_f1']:.4f}, converged={converged}", flush=True)
    rows.sort(key=lambda row: (-row["val_macro_f1"], -row["val_qwk"], row["C"],
                               row["class_weight_label"]))
    grid = pd.DataFrame(rows)
    grid.to_csv(out_dir / "val_grid_results.csv", index=False)
    plot_grid(grid, out_dir)
    best = rows[0]
    if not best["converged"]:
        raise RuntimeError("Selected LinearSVC configuration did not converge")
    linear = LinearSVC(C=best["C"], class_weight=best["class_weight"],
                       max_iter=best["max_iter"], random_state=seed)
    linear_time, linear_ok, linear_warn, _ = fit_timed(linear, x["train"], y["train"])
    if not linear_ok:
        raise RuntimeError(f"Final LinearSVC refit did not converge: {linear_warn}")
    joblib.dump(linear, out_dir / "svm_best.joblib")
    linear_scores = model_scores(linear, x, y, ("train", "val"))
    linear_scores["training_seconds"] = linear_time
    test_pred, test_infer = predict_timed(linear, x["test"])
    linear_scores["test"] = {"metrics": evaluate(y["test"], test_pred),
                             "inference_seconds": test_infer}
    (out_dir / "classification_report_test.txt").write_text(
        classification_report(y["test"], test_pred, labels=LABELS,
                              target_names=CLASS_ORDER, zero_division=0), encoding="utf-8")
    plot_confusion(linear_scores["test"]["metrics"]["confusion_matrix"], out_dir)
    top_features = {}
    for i, name in enumerate(CLASS_ORDER):
        indices = np.argsort(linear.coef_[i])[-20:][::-1]
        top_features[name] = [{"term": str(names[j]), "weight": float(linear.coef_[i, j])}
                              for j in indices]

    baselines = {}
    for name, model in (("majority", DummyClassifier(strategy="most_frequent")),
                        ("logistic_regression", LogisticRegression(max_iter=10000,
                                                                   random_state=seed))):
        start = time.perf_counter()
        model.fit(x["train"], y["train"])
        baselines[name] = model_scores(model, x, y, ("val",))
        baselines[name]["training_seconds"] = time.perf_counter() - start

    rbf = {"status": "skipped", "reason": "--run-rbf was not provided"}
    if run_rbf:
        # A fixed random pilot measures sparse full-dimensional SVC cost first.
        rng = np.random.default_rng(seed)
        pilot_indices = rng.choice(len(y["train"]), size=min(2000, len(y["train"])), replace=False)
        pilot = SVC(C=1, gamma="scale", class_weight=best["class_weight"])
        start = time.perf_counter()
        pilot.fit(x["train"][pilot_indices], y["train"][pilot_indices])
        pilot_seconds = time.perf_counter() - start
        full_estimate = pilot_seconds * (len(y["train"]) / len(pilot_indices)) ** 2
        rbf = {"status": "running", "pilot_rows": len(pilot_indices),
               "pilot_seconds": pilot_seconds, "full_fit_estimate_seconds": full_estimate}
        try:
            if full_estimate > 180:
                start = time.perf_counter()
                svd = TruncatedSVD(n_components=300, n_iter=5, random_state=seed)
                x_rbf = {"train": svd.fit_transform(x["train"]),
                         "val": svd.transform(x["val"]), "test": svd.transform(x["test"])}
                svd_seconds = time.perf_counter() - start
                rbf.update({"feature_space": "300-component TruncatedSVD fit on train only",
                            "svd_seconds": svd_seconds})
            else:
                svd = None
                x_rbf = x
                rbf["feature_space"] = "original sparse TF-IDF"
            candidates = []
            for c in (1, 10):
                model = SVC(C=c, gamma="scale", class_weight=best["class_weight"])
                start = time.perf_counter()
                model.fit(x_rbf["train"], y["train"])
                train_seconds = time.perf_counter() - start
                pred, infer = predict_timed(model, x_rbf["val"])
                metric = evaluate(y["val"], pred)
                candidates.append({"C": c, "training_seconds": train_seconds,
                                   "val_inference_seconds": infer, "val_metrics": metric,
                                   "model": model})
                print(f"RBF C={c}: macro-F1={metric['macro_f1']:.4f}", flush=True)
            candidates.sort(key=lambda v: (-v["val_metrics"]["macro_f1"],
                                           -v["val_metrics"]["qwk"], v["C"]))
            selected = candidates[0]
            train_pred, train_infer = predict_timed(selected["model"], x_rbf["train"])
            pred, infer = predict_timed(selected["model"], x_rbf["test"])
            rbf.update({"status": "completed", "best_C": selected["C"],
                        "class_weight": best["class_weight"],
                        "grid": [{k: v for k, v in item.items() if k != "model"}
                                 for item in candidates],
                        "train": {"metrics": evaluate(y["train"], train_pred),
                                  "inference_seconds": train_infer},
                        "val": {"metrics": selected["val_metrics"],
                                "inference_seconds": selected["val_inference_seconds"]},
                        "test": {"metrics": evaluate(y["test"], pred),
                                 "inference_seconds": infer},
                        "training_seconds": selected["training_seconds"]})
            joblib.dump({"svd": svd, "svc": selected["model"]}, out_dir / "rbf_best.joblib")
        except (MemoryError, ValueError) as exc:
            rbf.update({"status": "skipped", "reason": f"RBF computation failed: {exc}"})

    result = {"experiment": "E4_TFIDF_SVM", "seed": seed, "class_names": CLASS_ORDER,
              "split_sizes": {s: len(y[s]) for s in y}, "selection": "validation macro-F1, then QWK, then smaller C",
              "best_hyperparameters": {"C": best["C"], "class_weight": best["class_weight"],
                                       "max_iter": best["max_iter"]},
              "grid_results": rows, "linear": linear_scores, "rbf": rbf,
              "baselines": baselines, "top_positive_features": top_features}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_summary(result, PROJECT_ROOT / "results/e4_tfidf_svm_summary.md")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-dir", type=Path, default=PROJECT_ROOT / "data/features/tfidf")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data/models/tfidf_svm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-rbf", action="store_true", help="Run timed RBF pilot and, if needed, train-only SVD + RBF")
    args = parser.parse_args()
    result = run_experiment(args.features_dir, args.out_dir, args.seed, args.run_rbf)
    print("Best:", result["best_hyperparameters"], "RBF:", result["rbf"]["status"])


if __name__ == "__main__":
    main()
