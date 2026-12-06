import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src import traditional
from src.glove_features import average_reviews, load_vectors, tokenize
from src.traditional import metrics, predictions, select_threshold


def test_glove_counts_oov_and_keeps_negation(tmp_path):
    path = tmp_path / "tiny-glove.txt"
    path.write_text("can 0 0\nn't 3 0\nwork 0 3\n", encoding="utf-8")
    vectors = load_vectors(path, dimension=2)
    assert list(tokenize("Can’t work, WORK!")) == ["can", "n't", "work", "work"]

    features, coverage = average_reviews(["Can’t work, WORK! unknown", "unknown"], vectors, 2)
    np.testing.assert_array_equal(features, [[0.75, 1.5], [0, 0]])
    assert coverage["types"] == 4
    assert coverage["recognized_types"] == 3
    assert coverage["vocabulary_coverage_pct"] == 75
    assert coverage["tokens"] == 6
    assert coverage["oov_tokens"] == 2
    assert coverage["reviews_without_embeddings"] == 1


def test_threshold_and_metrics_agree_with_known_predictions():
    labels = np.array([0, 1, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.7])
    threshold = select_threshold(labels, scores)
    assert threshold == 0.2
    np.testing.assert_array_equal(predictions(scores, threshold), [0, 1, 1, 1, 1])
    report = metrics(labels, scores, threshold)
    assert [report[key] for key in ("tn", "fp", "fn", "tp")] == [1, 1, 0, 3]
    assert report["accuracy"] == 0.8
    assert report["spoiler_precision"] == 0.75
    assert report["spoiler_recall"] == 1.0
    assert report["spoiler_f1"] > metrics(labels, scores, 0.5)["spoiler_f1"]
    assert report["average_precision"] == metrics(labels, scores, 0.5)["average_precision"]


def test_loader_excludes_test_and_vectorizer_fits_on_train(tmp_path, monkeypatch):
    monkeypatch.setattr(traditional, "SPLIT_SIZES", {"train": 4, "validation": 2, "test": 1})
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({
        "review_id": list("abcdefg"),
        "label": [0, 1, 0, 1, 0, 1, 1],
        "split": ["train"] * 4 + ["validation"] * 2 + ["test"],
        "model_text": ["pleasant movie", "surprise ending"] * 2
        + ["pleasant validationonly", "surprise validationonly", "testonly"],
    }), path)
    train, val = traditional.load_reviews(path)
    assert train.ids == list("abcd")
    assert val.ids == list("ef")

    traditional.train_model("tfidf", train, val, tmp_path / "fit", "test_hash", None)
    saved = joblib.load(tmp_path / "fit/model.joblib")
    assert "validationonly" not in saved["tfidf"].vocabulary_
    assert "testonly" not in saved["tfidf"].vocabulary_
    traditional.verify_model("tfidf", train, val, tmp_path / "fit", "test_hash", None)
