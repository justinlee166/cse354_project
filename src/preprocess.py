"""Clean the IMDb review JSON Lines file into a Parquet dataset."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq

from src.model_text import MAX_TOKENS, MODEL, REVISION, load_tokenizer, model_prefixes, normalize


RAW_PATH = Path("data/raw/IMDB_reviews.json")
CLEAN_PATH = Path("data/processed/clean_reviews.parquet")
CLEAN_SCHEMA = pa.schema([
    ("review_id", pa.string()),
    ("movie_id", pa.string()),
    ("label", pa.int8()),
    ("original_text", pa.string()),
    ("model_text", pa.string()),
])
BATCH_SIZE = 2048
MOVIE_ID = re.compile(r"tt[0-9]+")


def read_reviews(path):
    """Yield source line and object. Invalid JSON or non-objects yield None."""
    with path.open("rb") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                row = None
            yield line_number, row if isinstance(row, dict) else None


def text_key(text):
    return hashlib.sha256(text.encode("utf-8")).digest()


def valid_label(value):
    # Accept JSON booleans and integer 0/1. Reject strings and floats.
    return type(value) in (bool, int) and value in (0, 1)


def field_issues(row):
    """Return independent issue counts, ordered by cleaning precedence."""
    issues = []
    movie, label, text = (row.get(field) for field in ("movie_id", "is_spoiler", "review_text"))
    if movie is None:
        issues.append("missing_movie_id")
    elif not isinstance(movie, str) or not MOVIE_ID.fullmatch(movie):
        issues.append("invalid_movie_id")
    if label is None:
        issues.append("missing_label")
    elif not valid_label(label):
        issues.append("invalid_label")
    if text is None:
        issues.append("missing_text")
    elif not isinstance(text, str):
        issues.append("invalid_text")
    elif not text.strip():
        issues.append("empty_text")
    else:
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            issues.append("invalid_text")
    return issues


@contextmanager
def atomic_output(path):
    """Replace an output only after writing it successfully."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        yield temporary_path
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_output(path) as temporary_path:
        temporary_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_model_batch(writer, batch, tokenizer):
    prefixes = model_prefixes([row["original_text"] for row in batch], tokenizer)
    for row, prefix in zip(batch, prefixes):
        row["model_text"] = prefix
    writer.write_table(pa.Table.from_pylist(batch, schema=CLEAN_SCHEMA))


def clean_reviews(raw_path, output_path, tokenizer_path=None):
    """Keep the first occurrence of consistent text and drop all conflicts."""
    removed = Counter(dict.fromkeys([
        "invalid_json_or_non_object", "missing_movie_id", "invalid_movie_id",
        "missing_label", "invalid_label", "missing_text", "invalid_text", "empty_text",
        "conflicting_duplicate_text", "repeated_consistent_text",
    ], 0))
    # Each key maps to (first source line, label, occurrences). A None label
    # indicates disagreement. We make a second pass to avoid storing raw text.
    groups = {}
    total = 0
    for line_number, row in read_reviews(raw_path):
        total += 1
        if row is None:
            removed["invalid_json_or_non_object"] += 1
            continue
        issues = field_issues(row)
        if issues:
            removed[issues[0]] += 1
            continue
        key = text_key(normalize(row["review_text"]))
        label = int(row["is_spoiler"])
        first, first_label, count = groups.get(key, (line_number, label, 0))
        groups[key] = (first, label if label == first_label else None, count + 1)

    keep_lines = {}
    conflicts = 0
    for key, (first, label, count) in groups.items():
        if label is None:
            conflicts += 1
            removed["conflicting_duplicate_text"] += count
        else:
            keep_lines[first] = key.hex()
            removed["repeated_consistent_text"] += count - 1
    if not keep_lines:
        raise ValueError("No valid reviews remain after cleaning.")
    del groups

    tokenizer = load_tokenizer(tokenizer_path)
    labels = Counter()
    movies = set()
    whitespace_changed = 0
    with atomic_output(output_path) as temporary:
        with pq.ParquetWriter(temporary, CLEAN_SCHEMA, compression="zstd") as writer:
            batch = []
            for line_number, row in read_reviews(raw_path):
                if line_number not in keep_lines:
                    continue
                raw_text = row["review_text"]
                whitespace_changed += normalize(raw_text) != raw_text
                movie_id, label = row["movie_id"], int(row["is_spoiler"])
                movies.add(movie_id)
                labels[label] += 1
                batch.append(dict(review_id=keep_lines[line_number], movie_id=movie_id,
                                  label=label, original_text=raw_text))
                if len(batch) == BATCH_SIZE:
                    write_model_batch(writer, batch, tokenizer)
                    batch.clear()
            if batch:
                write_model_batch(writer, batch, tokenizer)

    return {
        "source_sha256": sha256_file(raw_path),
        "tokenizer": {"model": MODEL, "revision": REVISION} if tokenizer_path is None
        else {"model": "local JSON", "sha256": sha256_file(tokenizer_path)},
        "max_tokens_including_special_tokens": MAX_TOKENS,
        "raw_records": total,
        "removed": dict(removed),
        "conflicting_text_groups": conflicts,
        "clean_reviews": len(keep_lines),
        "clean_movies": len(movies),
        "clean_label_counts": {str(label): labels[label] for label in (0, 1)},
        "retained_reviews_with_whitespace_normalized_for_model_text": whitespace_changed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, default=CLEAN_PATH)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--tokenizer-json", type=Path, help="Use a local copy of tokenizer.json.")
    args = parser.parse_args()
    report = clean_reviews(args.input, args.output, args.tokenizer_json)
    report_path = args.report or args.output.with_suffix(".json")
    write_json(report_path, report)
    print(f"Kept {report['clean_reviews']:,} reviews. Report: {report_path}")


if __name__ == "__main__":
    main()
