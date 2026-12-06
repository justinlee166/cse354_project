"""Analyze raw IMDb reviews and save aggregate tables and figures."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import chain
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.model_text import normalize
from src.preprocess import (
    RAW_PATH, atomic_output, field_issues, read_reviews, text_key, valid_label, write_json,
)


EDA_PATH = Path("results/eda")
BLUE, ORANGE = "#0072B2", "#D55E00"
WARNING_PATTERNS = {
    "spoiler warning": r"\bspoilers?\s+warnings?\b",
    "warning: spoilers": r"\bwarnings?\s*[:!\-–—]\s*spoilers?\b",
    "spoiler alert": r"\bspoilers?\s+alerts?\b",
    "contains spoilers": r"\bcontains?\s+(?:major\s+|minor\s+|some\s+)?spoilers?\b",
    "spoilers ahead": r"\bspoilers?\s+ahead\b",
}
WARNING_PATTERN = re.compile("|".join(
    f"(?=(?P<phrase_{index}>{pattern}))" for index, pattern in enumerate(WARNING_PATTERNS.values())
), re.IGNORECASE)
WARNING_GROUPS = dict(zip(WARNING_PATTERN.groupindex, WARNING_PATTERNS))


def write_csv(path, header, rows):
    with atomic_output(path) as temporary:
        with temporary.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(header)
            writer.writerows(rows)


def save_chart(path, title, xlabel, ylabel, draw):
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    draw(ax)
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def percent(numerator, denominator):
    return round(100 * numerator / denominator, 4) if denominator else None


def quantiles(values):
    if not len(values):
        return {}
    return dict(zip(("min", "p25", "median", "p75", "p90", "p95", "p99", "max"),
                    np.percentile(values, [0, 25, 50, 75, 90, 95, 99, 100]).tolist()))


def explore(raw_path, output_dir):
    total = malformed = text_count = 0
    movie_total, labels = Counter(), Counter()
    issues = Counter(dict.fromkeys([
        "missing_movie_id", "invalid_movie_id", "missing_label", "invalid_label",
        "missing_text", "invalid_text", "empty_text",
    ], 0))
    movie_labels = defaultdict(Counter)
    exact_texts, normalized_texts = Counter(), Counter()
    lengths = Counter()
    warnings = defaultdict(Counter)

    for _, row in read_reviews(raw_path):
        total += 1
        if row is None:
            malformed += 1
            continue
        problems = field_issues(row)
        issues.update(problems)
        label = row.get("is_spoiler")
        has_label = valid_label(label)
        if has_label:
            labels[int(label)] += 1
        if not {"missing_movie_id", "invalid_movie_id"}.intersection(problems):
            movie = row["movie_id"]
            movie_total[movie] += 1
            if has_label:
                movie_labels[movie][int(label)] += 1
        if {"missing_text", "invalid_text", "empty_text"}.intersection(problems):
            continue

        text = row["review_text"]
        normalized = normalize(text)
        text_count += 1
        exact_texts[text_key(text)] += 1
        normalized_texts[text_key(normalized)] += 1
        lengths[normalized.count(" ") + 1] += 1
        matched = {WARNING_GROUPS[match.lastgroup] for match in WARNING_PATTERN.finditer(normalized)}
        if matched:
            for phrase in chain(matched, ["Any listed warning"]):
                warnings[phrase]["all"] += 1
                if has_label:
                    warnings[phrase][int(label)] += 1

    output_dir.mkdir(parents=True, exist_ok=True)
    label_names = ("Non-spoilers", "Spoilers")
    class_counts = [labels[index] for index in (0, 1)]
    lengths_array = np.repeat(list(lengths), list(lengths.values()))
    movie_counts = list(movie_total.values())
    prevalence = [100 * counts[1] / counts.total() for counts in movie_labels.values()]
    measures = {}
    for name, counts in [("raw_exact", exact_texts), ("whitespace_normalized", normalized_texts)]:
        measures[name] = {
            "duplicated_text_groups": sum(count > 1 for count in counts.values()),
            "repeated_rows_beyond_first": text_count - len(counts),
        }
    warning_rows = [
        (phrase, warnings[phrase]["all"], percent(warnings[phrase]["all"], text_count),
         warnings[phrase][0], warnings[phrase][1])
        for phrase in [*WARNING_PATTERNS, "Any listed warning"]
    ]
    report = {
        "raw_records": total,
        "invalid_json_or_non_object": malformed,
        "field_issues": dict(issues),
        "valid_movie_ids": len(movie_total),
        "class_counts": dict(zip(label_names, class_counts)),
        "class_pct_of_valid_labels": {name: percent(count, labels.total())
                                     for name, count in zip(label_names, class_counts)},
        "valid_nonempty_review_texts": text_count,
        "duplicate_text": measures,
        "review_length_whitespace_word_quantiles": quantiles(lengths_array),
        "reviews_per_movie_quantiles": quantiles(movie_counts),
        "spoiler_prevalence_pct_per_movie_quantiles": quantiles(prevalence),
        "warning_patterns": WARNING_PATTERNS,
        "reviews_with_any_warning": warnings["Any listed warning"]["all"],
        "reviews_with_any_warning_pct_of_valid_texts": percent(
            warnings["Any listed warning"]["all"], text_count
        ),
    }
    write_json(output_dir / "summary.json", report)
    write_csv(output_dir / "class_distribution.csv", ("class", "reviews", "pct_valid_labels"),
              ((name, count, percent(count, labels.total()))
               for name, count in zip(label_names, class_counts)))
    write_csv(output_dir / "movies.csv",
              ("movie_id", "reviews", "non_spoilers", "spoilers", "spoiler_pct_valid_labels"),
              ((movie, movie_total[movie], movie_labels[movie][0], movie_labels[movie][1],
                percent(movie_labels[movie][1], movie_labels[movie].total()))
               for movie in sorted(movie_total)))
    write_csv(output_dir / "review_lengths.csv", ("whitespace_words", "reviews"), sorted(lengths.items()))
    write_csv(output_dir / "warning_phrases.csv",
              ("phrase", "reviews", "pct_valid_texts", "non_spoilers", "spoilers"), warning_rows)

    save_chart(output_dir / "class_distribution.png", "Raw review class distribution", "Spoiler label",
               "Reviews", lambda ax: ax.bar(label_names, class_counts, color=[BLUE, ORANGE]))

    def draw_log_histogram(values, ax):
        bins = np.geomspace(1, max(values, default=1) + 1, 35)
        ax.hist(values, bins=bins, color=BLUE)
        ax.set_xscale("log")

    save_chart(output_dir / "review_lengths.png", "Raw review length distribution",
               "Whitespace-delimited words per review (log scale)", "Reviews",
               lambda ax: draw_log_histogram(lengths_array, ax))
    save_chart(output_dir / "reviews_per_movie.png", "Review counts across movies",
               "Reviews per movie (log scale)", "Movies",
               lambda ax: draw_log_histogram(movie_counts, ax))
    save_chart(output_dir / "spoiler_prevalence.png", "Spoiler prevalence across movies",
               "Spoiler reviews within a movie (%)", "Movies",
               lambda ax: ax.hist(prevalence, bins=np.linspace(0, 100, 21), color=BLUE))
    save_chart(output_dir / "warning_phrases.png", "Explicit spoiler warning phrases",
               "Reviews containing the phrase", "",
               lambda ax: ax.barh([row[0] for row in warning_rows][::-1],
                                  [row[1] for row in warning_rows][::-1], color=ORANGE))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_PATH)
    parser.add_argument("--output-dir", type=Path, default=EDA_PATH)
    args = parser.parse_args()
    report = explore(args.input, args.output_dir)
    print(f"Analyzed {report['raw_records']:,} raw records. Reports: {args.output_dir}")


if __name__ == "__main__":
    main()
