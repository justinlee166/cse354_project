"""Assign movie-disjoint splits and prepare shared DistilBERT-length inputs."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.model_text import MAX_TOKENS, normalize
from src.preprocess import BATCH_SIZE, CLEAN_PATH, CLEAN_SCHEMA, atomic_output, sha256_file, text_key, write_json


SPLITS = ("train", "validation", "test")
TARGET = np.array([0.8, 0.1, 0.1])
DEFAULT_SEED = 354
READY_PATH = Path("data/processed/model_ready.parquet")
READY_SCHEMA = CLEAN_SCHEMA.append(pa.field("split", pa.string()))


def assign_movies(movies, labels, seed):
    """Search seeded movie orders for review and per-class shares near 80/10/10."""
    unique_movies, movie_indices = np.unique(movies, return_inverse=True)
    count = len(unique_movies)
    if count < 3:
        raise ValueError("At least three movies are required for movie-disjoint splits.")

    movie_labels = np.zeros((count, 2), dtype=np.int64)
    np.add.at(movie_labels, (movie_indices, labels), 1)
    label_totals = movie_labels.sum(axis=0)
    active_labels = label_totals > 0
    rng = np.random.default_rng(seed)
    best_score = np.inf
    best_split = None
    for _ in range(512):
        order = rng.permutation(count)
        cumulative_labels = movie_labels[order].cumsum(axis=0)
        cumulative_reviews = cumulative_labels.sum(axis=1)
        cut_options = np.searchsorted(cumulative_reviews, len(movies) * np.cumsum(TARGET)[:2])
        # Check both sides of each target, always leaving a movie for each split.
        for first in np.unique(np.clip(cut_options[0] + np.array([0, 1]), 1, count - 2)):
            for second in np.unique(np.clip(cut_options[1] + np.array([0, 1]), first + 1, count - 1)):
                train_labels, train_validation_labels = cumulative_labels[[first - 1, second - 1]]
                totals = np.array([train_labels, train_validation_labels - train_labels,
                                   label_totals - train_validation_labels])
                shares = totals.sum(axis=1) / len(movies)
                class_shares = totals[:, active_labels] / label_totals[active_labels]
                score = np.square(shares - TARGET).sum()
                score += np.square(class_shares - TARGET[:, None]).sum(axis=0).mean()
                if score < best_score:
                    best_score = score
                    best_split = np.empty(count, dtype=np.int8)
                    best_split[order[:first]] = 0
                    best_split[order[first:second]] = 1
                    best_split[order[second:]] = 2
    return best_split[movie_indices]


def allocate(total, weights, minimum=0):
    """Round proportional quotas while honoring a per-group minimum."""
    exact = total * weights / weights.sum()
    quotas = np.maximum(np.floor(exact).astype(int), minimum)
    while quotas.sum() > total:
        error = np.where(quotas > minimum, quotas - exact, -np.inf)
        quotas[np.argmax(error)] -= 1
    while quotas.sum() < total:
        error = np.where(quotas < weights, exact - quotas, -np.inf)
        quotas[np.argmax(error)] += 1
    return quotas


def sample_reviews(assignments, labels, sample_size, seed):
    """Sample without replacement within fixed split and class memberships."""
    if sample_size is None or sample_size == len(labels):
        return np.ones(len(labels), dtype=bool)
    if not len(SPLITS) <= sample_size <= len(labels):
        raise ValueError(f"Sample size must be between {len(SPLITS)} and {len(labels)}.")

    split_sizes = np.bincount(assignments, minlength=len(SPLITS))
    split_quotas = allocate(sample_size, split_sizes, minimum=1)
    # A separate generator keeps sampling independent of the split search.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    selected = np.zeros(len(labels), dtype=bool)
    for split, quota in enumerate(split_quotas):
        groups = [np.flatnonzero((assignments == split) & (labels == label)) for label in (0, 1)]
        label_quotas = allocate(quota, np.array([len(group) for group in groups]))
        for indices, label_quota in zip(groups, label_quotas):
            selected[rng.choice(indices, size=label_quota, replace=False)] = True
    return selected


def summarize(movies, labels, assignments, selected):
    def metrics(mask):
        counts = np.bincount(labels[mask], minlength=2)
        return {
            "reviews": int(counts.sum()),
            "movies": int(len(np.unique(movies[mask]))),
            "non_spoilers": int(counts[0]),
            "spoilers": int(counts[1]),
            "spoiler_pct": round(100 * counts[1] / counts.sum(), 4),
            "review_share_pct": round(100 * counts.sum() / selected.sum(), 4),
        }

    return {
        "all": metrics(selected),
        **{name: metrics(selected & (assignments == split)) for split, name in enumerate(SPLITS)},
    }


def link_movies(clean_path):
    """Group movies that share an exact model input after truncation."""
    first_movie = {}
    parents = {}

    def root(movie):
        while movie in parents:
            movie = parents[movie]
        return movie

    for batch in pq.ParquetFile(clean_path).iter_batches(
        batch_size=BATCH_SIZE, columns=["movie_id", "model_text"],
    ):
        for movie, text in zip(batch[0].to_pylist(), batch[1].to_pylist()):
            other = first_movie.setdefault(text_key(text), movie)
            if movie != other:
                left, right = sorted((root(movie), root(other)))
                if left != right:
                    parents[right] = left

    return {movie: root(movie) for movie in parents}


def plan_splits(clean_path, seed, sample_size):
    metadata = pq.read_table(clean_path, columns=["movie_id", "label"])
    movies = np.asarray(metadata["movie_id"].to_pylist())
    labels = metadata["label"].to_numpy()
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Cleaned data contains an invalid label.")
    linked = link_movies(clean_path)
    groups = np.asarray([linked.get(movie, movie) for movie in metadata["movie_id"].to_pylist()])
    assignments = assign_movies(groups, labels, seed)
    selected = sample_reviews(assignments, labels, sample_size, seed)
    return movies, labels, assignments, selected, len(linked)


def prepare(clean_path, output_path, seed, sample_size):
    movies, labels, assignments, selected, linked_movies = plan_splits(clean_path, seed, sample_size)
    kept = int(selected.sum())
    truncated = 0
    offset = 0

    with atomic_output(output_path) as temporary:
        with pq.ParquetWriter(temporary, READY_SCHEMA, compression="zstd") as writer:
            for batch in pq.ParquetFile(clean_path).iter_batches(batch_size=BATCH_SIZE):
                end = offset + batch.num_rows
                mask = selected[offset:end]
                if mask.any():
                    table = batch.filter(pa.array(mask))
                    texts = table["original_text"].to_pylist()
                    model_texts = table["model_text"].to_pylist()
                    truncated += sum(model_text != normalize(text)
                                     for text, model_text in zip(texts, model_texts))
                    model_batch = pa.RecordBatch.from_arrays(
                        [*table.columns,
                         pa.array([SPLITS[index] for index in assignments[offset:end][mask]])],
                        schema=READY_SCHEMA,
                    )
                    writer.write_batch(model_batch)
                offset = end

    return {
        "seed": seed,
        "clean_data_sha256": sha256_file(clean_path),
        "sample_size_requested": sample_size,
        "linked_movies_beyond_component_representatives": linked_movies,
        "max_tokens_including_special_tokens": MAX_TOKENS,
        "truncated_reviews": truncated,
        "truncated_pct": round(100 * truncated / kept, 4),
        "before_sampling": summarize(movies, labels, assignments, np.ones(len(labels), dtype=bool)),
        "after_sampling": summarize(movies, labels, assignments, selected),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=CLEAN_PATH)
    parser.add_argument("--output", type=Path, default=READY_PATH)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--sample-size", type=int, help="Omit to keep all cleaned reviews.")
    args = parser.parse_args()
    report = prepare(args.input, args.output, args.seed, args.sample_size)
    report_path = args.report or args.output.with_suffix(".json")
    write_json(report_path, report)
    print(f"Saved {report['after_sampling']['all']['reviews']:,} reviews. Report: {report_path}")


if __name__ == "__main__":
    main()
