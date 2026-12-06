"""Train or verify the Phase 2 baselines on the frozen train and validation sets."""

import argparse
import csv
from dataclasses import dataclass
import hashlib
from itertools import product
import json
from pathlib import Path
import re
from time import perf_counter

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import sklearn
from scipy.special import expit
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
)
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from src.eda import WARNING_PATTERNS
from src.glove_features import CONFIG, GLOVE_PATH, average_reviews, load_vectors
from src.preprocess import atomic_output, sha256_file, write_json


SEED = 354
DATASET = Path("data/processed/model_ready_50k.parquet")
RESULTS = Path("results/traditional")
MODELS = ("majority", "tfidf", "glove")
SPLIT_SIZES = {"train": 40004, "validation": 4999, "test": 4997}
C_VALUES = (0.1, 1, 10)
CLASS_WEIGHTS = (None, "balanced")
DEFAULT_THRESHOLD = 0.5


@dataclass
class Reviews:
    ids: list[str]
    labels: np.ndarray
    texts: list[str]


def load_reviews(dataset):
    actual_sizes = dict.fromkeys(SPLIT_SIZES, 0)
    for split in pq.read_table(dataset, columns=["split"])["split"].to_pylist():
        actual_sizes[split] = actual_sizes.get(split, 0) + 1
    if actual_sizes != SPLIT_SIZES:
        raise ValueError(f"Expected the frozen Phase 1 split sizes, got {actual_sizes}.")

    partitions = {}
    for split in ("train", "validation"):
        table = pq.read_table(
            dataset, columns=["review_id", "label", "model_text"],
            filters=[("split", "=", split)],
        )
        ids = table["review_id"].to_pylist()
        labels = table["label"].to_numpy()
        if len(set(ids)) != len(ids) or set(labels) != {0, 1}:
            raise ValueError(f"Invalid review IDs or labels in {split}.")
        partitions[split] = Reviews(ids, labels, table["model_text"].to_pylist())
    if set(partitions["train"].ids).intersection(partitions["validation"].ids):
        raise ValueError("A review appears in both train and validation.")
    return partitions["train"], partitions["validation"]


def partition_hash(reviews):
    digest = hashlib.sha256()
    for review_id, label in zip(reviews.ids, reviews.labels):
        digest.update(f"{review_id}\t{label}\n".encode("utf-8"))
    return digest.hexdigest()


def write_csv(path, rows):
    with atomic_output(path) as temporary:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def predictions(scores, threshold):
    return (scores >= threshold).astype(np.int8)


def metrics(labels, scores, threshold):
    predicted = predictions(scores, threshold)
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(labels, predicted),
        "spoiler_precision": precision_score(labels, predicted, zero_division=0),
        "spoiler_recall": recall_score(labels, predicted, zero_division=0),
        "spoiler_f1": f1_score(labels, predicted, zero_division=0),
        "macro_f1": f1_score(labels, predicted, average="macro", labels=[0, 1], zero_division=0),
        "average_precision": average_precision_score(labels, scores),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def select_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The final precision/recall pair has no corresponding threshold.
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(2 * precision[:-1] * recall[:-1], total,
                   out=np.zeros_like(total), where=total != 0)
    # Also consider 0.5, which can give the same predictions as a score cutoff.
    thresholds = np.append(thresholds, DEFAULT_THRESHOLD)
    f1 = np.append(f1, f1_score(labels, predictions(scores, DEFAULT_THRESHOLD), zero_division=0))
    candidates = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))
    winner = min(candidates, key=lambda i: (abs(thresholds[i] - DEFAULT_THRESHOLD), -thresholds[i]))
    return float(thresholds[winner])


def logistic_search(train_features, train_labels, validation_features, validation_labels):
    best_f1 = -1.0
    attempts = []
    for c, class_weight in product(C_VALUES, CLASS_WEIGHTS):
        model = LogisticRegression(C=c, class_weight=class_weight, penalty="l2", solver="lbfgs",
                                   random_state=SEED, max_iter=1000)
        start = perf_counter()
        model.fit(train_features, train_labels)
        fit_seconds = perf_counter() - start
        if not (np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all()):
            raise ValueError(f"Nonfinite logistic coefficients for C={c}, class_weight={class_weight}.")
        start = perf_counter()
        scores = model.predict_proba(validation_features)[:, 1]
        inference_seconds = perf_counter() - start
        row = {
            "C": c,
            "class_weight": class_weight or "none",
            "threshold": DEFAULT_THRESHOLD,
            "lr_fit_seconds": fit_seconds,
            "lr_validation_inference_seconds": inference_seconds,
            "iterations": int(model.n_iter_[0]),
            **metrics(validation_labels, scores, DEFAULT_THRESHOLD),
        }
        attempts.append(row)
        if row["spoiler_f1"] > best_f1:
            best_f1 = row["spoiler_f1"]
            selected_model, selected_row = model, row
    for row in attempts:
        row["selected"] = row is selected_row
    return selected_model, selected_row, attempts


def validation_results(name, labels, scores, threshold):
    return [
        {"model": name, "threshold_type": mode, "threshold": cutoff,
         **metrics(labels, scores, cutoff)}
        for mode, cutoff in (("default", DEFAULT_THRESHOLD), ("validation_selected", threshold))
    ]


def plot_confusion_matrices(path, name, rows):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), layout="constrained")
    for ax, row in zip(axes, rows):
        matrix = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
        ConfusionMatrixDisplay(matrix, display_labels=["Non-spoiler", "Spoiler"]).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d",
        )
        mode = row["threshold_type"].replace("_", " ").capitalize()
        ax.set_title(f"{mode} ({row['threshold']:.4f})")
    title = {"majority": "Majority baseline", "tfidf": "TF-IDF + logistic regression",
             "glove": "GloVe + logistic regression", "distilbert": "DistilBERT"}[name]
    fig.suptitle(f"{title} validation confusion matrices")
    with atomic_output(path) as temporary:
        fig.savefig(temporary, format="png", dpi=180, facecolor="white")
    plt.close(fig)


def write_coefficients(path, pipeline):
    features = pipeline["tfidf"].get_feature_names_out()
    coefficients = pipeline["logistic"].coef_[0]
    warning = re.compile("|".join(f"(?:{pattern})" for pattern in WARNING_PATTERNS.values()),
                         re.IGNORECASE)
    order = np.argsort(coefficients, kind="stable")
    rows = []
    for direction, indices in (
        ("spoiler", order[coefficients[order] > 0][-20:][::-1]),
        ("non_spoiler", order[coefficients[order] < 0][:20]),
    ):
        for rank, index in enumerate(indices, start=1):
            term = features[index]
            rows.append({
                "direction": direction, "rank": rank, "term": term,
                "coefficient": coefficients[index],
                "matches_warning_pattern": bool(warning.search(term)),
            })
    if rows:
        write_csv(path, rows)


def train_model(name, train, validation, output, dataset_hash, glove_path):
    start = perf_counter()
    coverage = None
    vectorizer = None
    feature_config = {}
    feature_train_seconds = feature_validation_seconds = embedding_load_seconds = 0.0
    embedding_metadata = {}
    if name == "majority":
        fit_start = perf_counter()
        model = DummyClassifier(strategy="most_frequent", random_state=SEED)
        model.fit(np.zeros((len(train.ids), 1)), train.labels)
        selected_fit_seconds = perf_counter() - fit_start
        validation_features = np.zeros((len(validation.ids), 1))
        selected_params = {"training_majority_label": int(np.argmax(np.bincount(train.labels)))}
    else:
        if name == "tfidf":
            feature_config = {
                "ngram_range": [1, 2], "max_features": 50000, "min_df": 2, "sublinear_tf": True,
            }
            vectorizer = TfidfVectorizer(**{**feature_config, "ngram_range": (1, 2)})
            feature_start = perf_counter()
            train_features = vectorizer.fit_transform(train.texts)
            feature_train_seconds = perf_counter() - feature_start
            feature_start = perf_counter()
            validation_features = vectorizer.transform(validation.texts)
            feature_validation_seconds = perf_counter() - feature_start
            feature_config["fitted_features"] = len(vectorizer.vocabulary_)
        else:
            load_start = perf_counter()
            vectors = load_vectors(glove_path)
            embedding_load_seconds = perf_counter() - load_start
            embedding_metadata = {"embedding_sha256": sha256_file(glove_path),
                                  "pretrained_vocabulary_size": len(vectors)}
            feature_start = perf_counter()
            train_features, train_coverage = average_reviews(train.texts, vectors)
            feature_train_seconds = perf_counter() - feature_start
            feature_start = perf_counter()
            validation_features, validation_coverage = average_reviews(validation.texts, vectors)
            feature_validation_seconds = perf_counter() - feature_start
            coverage = {"train": train_coverage, "validation": validation_coverage}
            feature_config = CONFIG

        model, selected, attempts = logistic_search(
            train_features, train.labels, validation_features, validation.labels,
        )
        selected_fit_seconds = selected["lr_fit_seconds"]
        selected_params = {
            "C": selected["C"], "class_weight": model.class_weight, "penalty": model.penalty,
            "solver": model.solver, "max_iter": model.max_iter,
        }
        write_csv(output / "hyperparameter_search.csv", attempts)
        if vectorizer is not None:
            model = Pipeline([("tfidf", vectorizer), ("logistic", model)])
            write_coefficients(output / "feature_coefficients.csv", model)

    # Include full raw-text transformation for TF-IDF. For GloVe, add its
    # separately timed validation feature generation to the classifier time.
    if vectorizer is not None:
        inference_start = perf_counter()
        scores = model.predict_proba(validation.texts)[:, 1]
        end_to_end_seconds = perf_counter() - inference_start
    else:
        inference_start = perf_counter()
        scores = model.predict_proba(validation_features)[:, 1]
        end_to_end_seconds = feature_validation_seconds + perf_counter() - inference_start
    threshold = select_threshold(validation.labels, scores)
    rows = validation_results(name, validation.labels, scores, threshold)
    training_and_selection_seconds = perf_counter() - start

    with atomic_output(output / "model.joblib") as temporary:
        joblib.dump(model, temporary)
    write_csv(output / "validation_predictions.csv", [
        {"review_id": review_id, "label": int(label), "spoiler_probability": score,
         "pred_default": int(default), "pred_selected": int(tuned)}
        for review_id, label, score, default, tuned in zip(
            validation.ids, validation.labels, scores, predictions(scores, DEFAULT_THRESHOLD),
            predictions(scores, threshold),
        )
    ])
    write_csv(output / "validation_metrics.csv", rows)
    plot_confusion_matrices(output / "validation_confusion_matrices.png", name, rows)
    write_json(output / "experiment.json", {
        "model": name, "dataset_sha256": dataset_hash, "split_sizes": SPLIT_SIZES,
        "seed": SEED, "scikit_learn_version": sklearn.__version__,
        "train_id_label_sha256": partition_hash(train),
        "validation_id_label_sha256": partition_hash(validation),
        "selected_hyperparameters": selected_params, "selected_threshold": threshold,
        "feature_config": feature_config, "glove_coverage": coverage, **embedding_metadata,
        "timings_seconds": {
            "selected_classifier_fit": selected_fit_seconds,
            "train_feature_generation": feature_train_seconds,
            "validation_feature_generation": feature_validation_seconds,
            "pretrained_embedding_load": embedding_load_seconds,
            "selected_fit_including_train_features": selected_fit_seconds + feature_train_seconds,
            "validation_inference_including_features": end_to_end_seconds,
            "training_and_validation_selection_wall_clock": training_and_selection_seconds,
        },
    })
    return rows


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_model(name, train, validation, output, dataset_hash, glove_path):
    report = json.loads((output / "experiment.json").read_text(encoding="utf-8"))
    if report["dataset_sha256"] != dataset_hash or report["split_sizes"] != SPLIT_SIZES:
        raise ValueError(f"{name} was trained against a different dataset.")
    if (report["train_id_label_sha256"] != partition_hash(train)
            or report["validation_id_label_sha256"] != partition_hash(validation)):
        raise ValueError(f"{name} has different review IDs, row order, or labels.")
    model = joblib.load(output / "model.joblib")
    if name == "tfidf":
        features = validation.texts
    elif name == "glove":
        if report["feature_config"] != CONFIG or sha256_file(glove_path) != report["embedding_sha256"]:
            raise ValueError("GloVe feature configuration or source vectors have changed.")
        features, _ = average_reviews(validation.texts, load_vectors(glove_path))
    else:
        features = np.zeros((len(validation.ids), 1))

    saved = read_csv(output / "validation_predictions.csv")
    if [row["review_id"] for row in saved] != validation.ids:
        raise ValueError(f"Saved {name} predictions have different IDs or row order.")
    np.testing.assert_array_equal([int(row["label"]) for row in saved], validation.labels)
    saved_scores = np.array([float(row["spoiler_probability"]) for row in saved])
    reloaded_scores = model.predict_proba(features)[:, 1]
    if name == "glove":
        # Cross-check dense BLAS inference with a separate summation path.
        logits = np.einsum("ij,j->i", features, model.coef_[0]) + model.intercept_[0]
        np.testing.assert_allclose(expit(logits), reloaded_scores, rtol=0, atol=1e-12)
    np.testing.assert_allclose(reloaded_scores, saved_scores, rtol=0, atol=1e-12)

    threshold = report["selected_threshold"]
    if threshold != select_threshold(validation.labels, saved_scores):
        raise ValueError(f"Saved {name} threshold does not match validation threshold search.")
    for field, cutoff in (("pred_default", DEFAULT_THRESHOLD), ("pred_selected", threshold)):
        expected = [int(row[field]) for row in saved]
        np.testing.assert_array_equal(predictions(saved_scores, cutoff), expected)
        np.testing.assert_array_equal(predictions(reloaded_scores, cutoff), expected)

    rows = validation_results(name, validation.labels, saved_scores, threshold)
    stored_metrics = read_csv(output / "validation_metrics.csv")
    if len(stored_metrics) != len(rows):
        raise ValueError(f"Expected two threshold reports for {name}.")
    for stored, computed in zip(stored_metrics, rows):
        if stored["model"] != name or stored["threshold_type"] != computed["threshold_type"]:
            raise ValueError(f"Unexpected model or threshold mode in {name} metrics.")
        numeric = [key for key in computed if key not in {"model", "threshold_type"}]
        np.testing.assert_allclose([float(stored[key]) for key in numeric],
                                   [computed[key] for key in numeric], rtol=0, atol=1e-12)

    if name != "majority":
        attempts = read_csv(output / "hyperparameter_search.csv")
        expected_configurations = [(c, weight or "none") for c, weight in product(C_VALUES, CLASS_WEIGHTS)]
        actual_configurations = [(float(row["C"]), row["class_weight"]) for row in attempts]
        if actual_configurations != expected_configurations:
            raise ValueError(f"Unexpected hyperparameter grid for {name}.")
        winner = max(attempts, key=lambda row: float(row["spoiler_f1"]))
        classifier = model["logistic"] if name == "tfidf" else model
        if [row for row in attempts if row["selected"] == "True"] != [winner] or (
            classifier.C != float(winner["C"]) or (classifier.class_weight or "none") != winner["class_weight"]
        ):
            raise ValueError(f"Reloaded {name} classifier differs from the grid winner.")
        np.testing.assert_allclose(float(winner["spoiler_f1"]), rows[0]["spoiler_f1"], rtol=0, atol=1e-12)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("--model", choices=("all", *MODELS), default="all")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--glove", type=Path, default=GLOVE_PATH)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    train, validation = load_reviews(args.dataset)
    dataset_hash = sha256_file(args.dataset)
    names = MODELS if args.model == "all" else (args.model,)
    rows = []
    with threadpool_limits(limits=1):
        for name in names:
            directory = args.output / name
            if args.action == "train":
                result = train_model(name, train, validation, directory, dataset_hash, args.glove)
            else:
                result = verify_model(name, train, validation, directory, dataset_hash, args.glove)
            rows.extend(result)
            print(f"{name} {args.action}: default F1={result[0]['spoiler_f1']:.4f}, "
                  f"selected F1={result[1]['spoiler_f1']:.4f}", flush=True)
    if args.model == "all":
        write_csv(args.output / "validation_metrics.csv", rows)


if __name__ == "__main__":
    main()
