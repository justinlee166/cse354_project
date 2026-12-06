"""Verify a saved model-ready dataset against a fresh split and sample plan."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.model_text import MAX_TOKENS, load_tokenizer, normalize
from src.preprocess import BATCH_SIZE, CLEAN_PATH, text_key, write_json
from src.split_data import DEFAULT_SEED, READY_PATH, READY_SCHEMA, SPLITS, plan_splits


def verify(clean_path, ready_path, seed, sample_size, tokenizer_path=None):
    movies, labels, assignments, selected, _ = plan_splits(clean_path, seed, sample_size)
    review_ids = pq.read_table(clean_path, columns=["review_id"])["review_id"].to_pylist()
    expected_indices = np.flatnonzero(selected)
    tokenizer = load_tokenizer(tokenizer_path)
    parquet = pq.ParquetFile(ready_path)
    if parquet.schema_arrow != READY_SCHEMA:
        raise ValueError("The saved dataset does not have the model-ready schema.")
    if parquet.metadata.num_rows != len(expected_indices):
        raise ValueError("The saved row count differs from the rebuilt sample plan.")

    seen_text = set()
    movie_splits = {}
    model_text_splits = {}
    max_tokens = 0
    row_number = 0
    for batch in parquet.iter_batches(batch_size=BATCH_SIZE):
        model_texts = batch["model_text"].to_pylist()
        if any(not text or not text.strip() for text in model_texts):
            raise ValueError("A saved model_text is empty.")
        encodings = tokenizer.encode_batch(model_texts, add_special_tokens=True)
        max_tokens = max(max_tokens, max(len(encoding.ids) for encoding in encodings))
        if max_tokens > MAX_TOKENS:
            raise ValueError(f"Input exceeds the {MAX_TOKENS}-token limit.")

        for row in batch.to_pylist():
            index = expected_indices[row_number]
            row_number += 1
            review_id, movie, label, split = (row[key] for key in
                                              ("review_id", "movie_id", "label", "split"))
            original = normalize(row["original_text"] or "")
            if not original or not original.startswith(row["model_text"]):
                raise ValueError(f"Invalid original_text or model prefix for {review_id}.")
            digest = text_key(original)
            if digest in seen_text or review_id != digest.hex():
                raise ValueError(f"Duplicate normalized review text or invalid review ID: {review_id}.")
            seen_text.add(digest)
            if label not in (0, 1) or split not in SPLITS:
                raise ValueError(f"Invalid label or split for {review_id}.")
            if movie_splits.setdefault(movie, split) != split:
                raise ValueError(f"Movie {movie} appears in more than one split.")
            if model_text_splits.setdefault(text_key(row["model_text"]), split) != split:
                raise ValueError("An identical model_text appears in more than one split.")
            expected = (review_ids[index], movies[index], labels[index], SPLITS[assignments[index]])
            if (review_id, movie, label, split) != expected:
                raise ValueError(f"Saved row {row_number} differs from the rebuilt split/sample plan.")

    if row_number != len(expected_indices):
        raise ValueError("The number of readable rows differs from the rebuilt sample plan.")
    return {
        "reviews_verified": row_number,
        "movies_verified": len(movie_splits),
        "movie_ids_crossing_splits": 0,
        "normalized_duplicate_reviews": 0,
        "model_texts_crossing_splits": 0,
        "maximum_tokens_including_special_tokens": max_tokens,
        "reproduced_saved_assignments": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=CLEAN_PATH)
    parser.add_argument("--dataset", type=Path, default=READY_PATH)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--tokenizer-json", type=Path)
    args = parser.parse_args()
    report = verify(args.input, args.dataset, args.seed, args.sample_size, args.tokenizer_json)
    report_path = args.report or args.dataset.with_suffix(".verification.json")
    write_json(report_path, report)
    print(f"Verified {report['reviews_verified']:,} reviews. Report: {report_path}")


if __name__ == "__main__":
    main()
