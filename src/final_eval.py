"""Score the frozen models on paired original and warning-removed test reviews."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from time import perf_counter

import joblib
import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import load_model
from threadpoolctl import threadpool_limits

from src import distilbert
from src.eda import WARNING_PATTERNS
from src.glove_features import CONFIG, GLOVE_PATH, average_reviews, load_vectors
from src.model_text import load_tokenizer, normalize
from src.preprocess import sha256_file, write_json
from src.traditional import (
    DATASET, DEFAULT_THRESHOLD, SPLIT_SIZES, load_reviews, partition_hash, predictions,
    read_csv, verify_model, write_csv,
)


OUTPUT = Path("results/final")
MODELS = ("majority", "tfidf", "glove", "distilbert")
NAMES = {"majority": "Majority", "tfidf": "TF-IDF + LR", "glove": "GloVe + LR",
         "distilbert": "DistilBERT"}
TRAINED = MODELS[1:]
NEGATIVE_CUES = {
    "no spoilers": r"\bno\s+spoilers?\b",
    "non-spoiler": r"\bnon(?:\s*[-–—]\s*|\s+)spoilers?\b",
    "spoiler-free": r"\bspoilers?(?:\s*[-–—]\s*|\s+)free\b",
}
CUE_PATTERNS = {**WARNING_PATTERNS, **NEGATIVE_CUES}
CUE_REGEXES = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in CUE_PATTERNS.items()}
TOLERANCE = 2e-5


def remove_cues(text):
    """Remove the union of matched spans while retaining other characters."""
    spans, names = [], []
    for name, pattern in CUE_REGEXES.items():
        matches = list(pattern.finditer(text))
        if matches:
            names.append(name)
            spans.extend(match.span() for match in matches)
    if not spans:
        return text, names
    pieces = []
    cursor = 0
    for start, end in sorted(spans):
        if start >= cursor:
            pieces.append(text[cursor:start])
        cursor = max(cursor, end)
    pieces.append(text[cursor:])
    return normalize(" ".join(pieces)), names


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_test(dataset):
    assignment = pq.read_table(dataset, columns=["review_id", "movie_id", "split"]).to_pylist()
    if Counter(row["split"] for row in assignment) != SPLIT_SIZES:
        raise ValueError("Frozen split sizes differ.")
    if len({row["review_id"] for row in assignment}) != len(assignment):
        raise ValueError("Duplicate review IDs in the frozen dataset.")
    movie_splits = {}
    for row in assignment:
        if movie_splits.setdefault(row["movie_id"], row["split"]) != row["split"]:
            raise ValueError("A movie crosses splits.")
    rows = pq.read_table(dataset, filters=[("split", "=", "test")]).to_pylist()
    np.testing.assert_array_equal(
        [row["review_id"] for row in rows],
        [row["review_id"] for row in assignment if row["split"] == "test"],
    )
    if set(row["label"] for row in rows) != {0, 1}:
        raise ValueError("Expected binary test labels and both classes.")
    return rows


def thresholds(name, report, validation_rows):
    cutoffs = {"default": DEFAULT_THRESHOLD}
    if name != "majority":
        cutoff, = [float(row["threshold"]) for row in validation_rows
                   if row["model"] == name and row["threshold_type"] == "validation_selected"]
        if not 0 <= cutoff <= 1 or cutoff != report["selected_threshold"]:
            raise ValueError(f"{name} threshold differs from the recorded validation cutoff.")
        cutoffs["validation_selected"] = cutoff
    return cutoffs


def load_frozen(args):
    dataset_hash = sha256_file(args.dataset)
    train, validation = load_reviews(args.dataset)
    record = {
        "dataset_sha256": dataset_hash, "split_sizes": SPLIT_SIZES,
        "train_id_label_sha256": partition_hash(train),
        "validation_id_label_sha256": partition_hash(validation),
    }
    settings = {}
    for name in MODELS:
        is_transformer = name == "distilbert"
        directory = args.transformer if is_transformer else args.traditional / name
        model_path = args.checkpoint if is_transformer else directory / "model.joblib"
        report = read_json(directory / "experiment.json")
        if any(report[key] != value for key, value in record.items()):
            raise ValueError(f"Dataset provenance mismatch for {name}.")
        validation_path = (args.transformer if is_transformer else args.traditional) / "validation_metrics.csv"
        cutoffs = thresholds(name, report, read_csv(validation_path))
        model_hash = sha256_file(model_path)
        if is_transformer:
            if model_hash != report["checkpoint_sha256"]:
                raise ValueError("DistilBERT checkpoint checksum differs.")
        else:
            verify_model(name, train, validation, directory, dataset_hash, args.glove)
        settings[name] = (model_path, model_hash, report, cutoffs)
    return settings, record


def paired_scores(name, model_path, report, original, ablated, args):
    if name == "distilbert":
        config = distilbert.TrainingConfig(**report["training_config"])
        device = distilbert.device_for(args.device)
        model, dtype = distilbert.build_model(config.trainable_blocks, config.precision, device)
        load_model(model, str(model_path))
        tokenizer = load_tokenizer()
        pad_id = tokenizer.token_to_id("[PAD]")
        reference = distilbert.encode_texts(original, tokenizer)
        results = []
        for texts in (original, ablated):
            start = perf_counter()
            inputs = distilbert.encode_texts(texts, tokenizer)
            scores, _ = distilbert.score(model, inputs, pad_id, config.batch_size,
                                         device, dtype, reference_inputs=reference)
            results.append((scores.astype(np.float64), perf_counter() - start))
        return results, device.type

    model = joblib.load(model_path)
    if name == "glove":
        if report["feature_config"] != CONFIG or sha256_file(args.glove) != report["embedding_sha256"]:
            raise ValueError("GloVe features differ from the frozen experiment.")
        vectors = load_vectors(args.glove)
    results = []
    for texts in (original, ablated):
        start = perf_counter()
        if name == "glove":
            features, _ = average_reviews(texts, vectors)
        elif name == "majority":
            features = np.zeros((len(texts), 1))
        else:
            features = texts
        results.append((model.predict_proba(features)[:, 1], perf_counter() - start))
    if name == "majority" and any(scores.any() for scores, _ in results):
        raise ValueError("Expected the frozen always-non-spoiler baseline.")
    return results, "cpu"


def paired_check(original, ablated, affected, cutoffs):
    if not all(np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()
               for scores in (original, ablated)):
        raise ValueError("Scores must be finite probabilities.")
    np.testing.assert_allclose(original[~affected], ablated[~affected], atol=TOLERANCE, rtol=0)
    for cutoff in cutoffs.values():
        np.testing.assert_array_equal(predictions(original[~affected], cutoff),
                                      predictions(ablated[~affected], cutoff))
    return float(np.max(np.abs(original[~affected] - ablated[~affected]), initial=0.0))


def run_inference(args):
    settings, record = load_frozen(args)
    print("Verified frozen checkpoints, validation thresholds, and training manifests.", flush=True)
    reviews = load_test(args.dataset)
    original = [row["model_text"] for row in reviews]
    edits = [remove_cues(text) for text in original]
    ablated, cue_names = zip(*edits)
    affected = np.array([bool(names) for names in cue_names])
    np.testing.assert_array_equal(affected, [before != after for before, after in zip(original, ablated)])
    local = args.output / "local"
    labels = np.array([row["label"] for row in reviews])
    manifest = [{
        "review_id": row["review_id"], "movie_id": row["movie_id"], "label": row["label"],
        "affected": int(affected[i]), "cue_names": "|".join(cue_names[i]),
        "empty_after_removal": int(not ablated[i]), "truncated": int(normalize(row["original_text"]) != original[i]),
    } for i, row in enumerate(reviews)]
    write_csv(local / "test_manifest.csv", manifest)
    provenance = {}
    for name in MODELS:
        path, digest, report, cutoffs = settings[name]
        print(f"Scoring {name} on {len(reviews):,} original and edited inputs.", flush=True)
        ((before, before_time), (after, after_time)), device = paired_scores(
            name, path, report, original, ablated, args,
        )
        difference = paired_check(before, after, affected, cutoffs)
        output = [{"review_id": row["review_id"], "label": int(label),
                   "original_score": float(a), "ablated_score": float(b)}
                  for row, label, a, b in zip(reviews, labels, before, after, strict=True)]
        for version, scores in (("original", before), ("ablated", after)):
            for mode, cutoff in cutoffs.items():
                for row, predicted in zip(output, predictions(scores, cutoff), strict=True):
                    row[f"{version}_{mode}"] = int(predicted)
        filename = f"{name}_test_predictions.csv"
        write_csv(local / filename, output)
        provenance[name] = {
            "model_sha256": digest, "predictions_sha256": sha256_file(local / filename), "device": device,
            "thresholds": cutoffs, "inference_seconds": {"original": before_time, "ablated": after_time},
            "unaffected_max_score_difference": difference,
        }

    write_json(args.output / "experiment.json", {
        **record, "test_reviews": len(reviews), "test_movies": len({row["movie_id"] for row in reviews}),
        "no_movie_overlap": True, "models": provenance, "cue_patterns": CUE_PATTERNS,
        "test_manifest_sha256": sha256_file(local / "test_manifest.csv"),
        "unaffected_score_tolerance": TOLERANCE,
    })
    print(f"Saved paired predictions for {len(reviews):,} test reviews.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--traditional", type=Path, default=Path("results/traditional"))
    parser.add_argument("--transformer", type=Path, default=distilbert.RESULTS)
    parser.add_argument("--checkpoint", type=Path, default=distilbert.CHECKPOINT)
    parser.add_argument("--glove", type=Path, default=GLOVE_PATH)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run_inference(args)


if __name__ == "__main__":
    main()
