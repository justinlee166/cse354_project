"""Build report-ready aggregates from the saved, paired test predictions."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
from sklearn.metrics import precision_recall_curve

from src.final_eval import CUE_PATTERNS, MODELS, NAMES, NEGATIVE_CUES, OUTPUT, TRAINED, paired_check, read_json
import matplotlib.pyplot as plt
from src.preprocess import atomic_output, sha256_file, write_json
from src.traditional import DATASET, SEED, metrics, predictions, read_csv, write_csv


BOOTSTRAP_REPLICATES = 1000
COLORS = ("#555555", "#0072B2", "#D55E00", "#009E73")
SUGGESTIONS = {
    "explicit_plot_revelation": r"\b(dies?|died|kills?|killed|murderer|revealed|survives?|survived)\b",
    "indirect_spoiler": r"\b(foreshadow\w*|hints?|twist|unexpected|turns out)\b",
    "general_plot_summary": r"\b(is about|story follows|tells the story|centers on|revolves around)\b",
    "ending_reference": r"\b(endings?|at the end|final scene|last scene|climax)\b",
    "negation_or_ambiguity": r"\b(not|never|no|maybe|perhaps|seems?|could)\b|n['’]t\b",
    "movie_specific_context": r"\b(sequel|prequel|original film|character|protagonist)\b",
}


def checked_predictions(output):
    experiment = read_json(output / "experiment.json")
    local = output / "local"
    path = local / "test_manifest.csv"
    if sha256_file(path) != experiment["test_manifest_sha256"]:
        raise ValueError("Test manifest checksum differs.")
    manifest = read_csv(path)
    ids = [row["review_id"] for row in manifest]
    labels = np.array([int(row["label"]) for row in manifest])
    if len(set(ids)) != experiment["test_reviews"] or len(ids) != len(set(ids)):
        raise ValueError("Test manifest is missing rows or has duplicate IDs.")
    affected = np.array([row["affected"] == "1" for row in manifest])
    saved = {}
    for name in MODELS:
        model = experiment["models"][name]
        file = local / f"{name}_test_predictions.csv"
        if sha256_file(file) != model["predictions_sha256"]:
            raise ValueError(f"Saved {name} prediction checksum differs.")
        rows = read_csv(file)
        np.testing.assert_array_equal([row["review_id"] for row in rows], ids)
        np.testing.assert_array_equal([int(row["label"]) for row in rows], labels)
        scores = {kind: np.array([float(row[f"{kind}_score"]) for row in rows])
                  for kind in ("original", "ablated")}
        difference = paired_check(scores["original"], scores["ablated"], affected, model["thresholds"])
        if difference != model["unaffected_max_score_difference"]:
            raise ValueError(f"Unaffected-score report differs for {name}.")
        for kind, values in scores.items():
            for mode, cutoff in model["thresholds"].items():
                np.testing.assert_array_equal(
                    predictions(values, cutoff), [int(row[f"{kind}_{mode}"]) for row in rows],
                )
        saved[name] = scores
    return experiment, manifest, labels, affected, saved


def subset_counts(labels):
    return {"reviews": len(labels), "spoilers": int(labels.sum()), "spoiler_prevalence": float(labels.mean())}


def model_tables(experiment, manifest, labels, affected, saved):
    truncated = np.array([row["truncated"] == "1" for row in manifest])
    test_rows, ablation_rows, truncation_rows = [], [], []
    all_reviews = np.ones(len(labels), dtype=bool)
    for name, versions in saved.items():
        model = experiment["models"][name]
        for mode, cutoff in model["thresholds"].items():
            key = {"model": name, "threshold_type": mode, "threshold": cutoff}
            test_rows.append({
                **key, **subset_counts(labels),
                **metrics(labels, versions["original"], cutoff),
                "inference_seconds": model["inference_seconds"]["original"],
            })
            for subset, mask in (("all", all_reviews), ("affected", affected), ("unaffected", ~affected)):
                original, ablated = versions["original"][mask], versions["ablated"][mask]
                before = metrics(labels[mask], original, cutoff)
                after = metrics(labels[mask], ablated, cutoff)
                original_labels = predictions(original, cutoff)
                ablated_labels = predictions(ablated, cutoff)
                delta = ablated - original
                ablation_rows.append({
                    **key, "subset": subset, **subset_counts(labels[mask]),
                    **{f"{metric}_{condition}": values[metric] for condition, values in
                       (("before", before), ("after", after)) for metric in
                       ("spoiler_precision", "spoiler_recall", "spoiler_f1")},
                    "f1_change": after["spoiler_f1"] - before["spoiler_f1"],
                    "flips": int(np.count_nonzero(original_labels != ablated_labels)),
                    "flips_to_spoiler": int(np.count_nonzero(ablated_labels > original_labels)),
                    "flips_to_non_spoiler": int(np.count_nonzero(ablated_labels < original_labels)),
                    "mean_score_change": float(delta.mean()),
                    "median_score_change": float(np.median(delta)),
                    "mean_absolute_score_change": float(np.abs(delta).mean()),
                })
            for subset, mask in (("fits_budget", ~truncated), ("truncated", truncated)):
                scores = versions["original"][mask]
                row = metrics(labels[mask], scores, cutoff)
                truncation_rows.append({
                    **key, "subset": subset, **subset_counts(labels[mask]),
                    **{metric: row[metric] for metric in ("spoiler_precision", "spoiler_recall", "spoiler_f1")},
                })
    return test_rows, ablation_rows, truncation_rows


def f1_from_counts(counts):
    tp, fp, fn = np.moveaxis(counts, -1, 0)
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator != 0)


def bootstrap_f1(movies, labels, paired_predictions, replicates=BOOTSTRAP_REPLICATES, seed=SEED):
    """Sample test movies with replacement and keep every review in each drawn movie."""
    unique, indices = np.unique(movies, return_inverse=True)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=replicates)
    estimates = {}
    for name, predicted in paired_predictions.items():
        contributions = np.column_stack([
            (predicted == 1) & (labels == 1),
            (predicted == 1) & (labels == 0),
            (predicted == 0) & (labels == 1),
        ])
        counts = np.zeros((len(unique), 3), dtype=np.int64)
        np.add.at(counts, indices, contributions)
        estimates[name] = (f1_from_counts(counts.sum(axis=0)), f1_from_counts(weights @ counts))
    rows = []
    for left, right in combinations(estimates, 2):
        observed_left, samples_left = estimates[left]
        observed_right, samples_right = estimates[right]
        low, high = np.percentile(samples_left - samples_right, [2.5, 97.5])
        rows.append({
            "model_a": left, "model_b": right, "f1_difference_a_minus_b": float(observed_left - observed_right),
            "ci_low": float(low), "ci_high": float(high), "replicates": replicates,
            "movie_clusters": len(unique), "seed": seed,
        })
    return rows


def error_suggestions(text, meta, label):
    tags = [tag for tag, pattern in SUGGESTIONS.items() if re.search(pattern, text, re.IGNORECASE)]
    if meta["truncated"] == "1":
        tags.append("truncated")
    cues = set(meta["cue_names"].split("|")) - {""}
    if cues:
        tags.append("explicit_warning_cue")
    if (label and cues.intersection(NEGATIVE_CUES)) or (not label and cues.difference(NEGATIVE_CUES)):
        tags.append("cue_label_mismatch_for_review")
    return tags


def worksheet(output, dataset, manifest, labels, saved, experiment):
    cutoffs = {name: record["thresholds"].get("validation_selected", 0.5)
               for name, record in experiment["models"].items()}
    predicted = {name: predictions(saved[name]["original"], cutoffs[name]) for name in MODELS}
    tfidf_wrong = predicted["tfidf"] != labels
    distilbert_wrong = predicted["distilbert"] != labels
    all_wrong = np.logical_and.reduce([predicted[name] != labels for name in MODELS])
    learned = np.array([predicted[name] for name in TRAINED])
    groups = {
        "all four models incorrect": all_wrong,
        "DistilBERT correct, TF-IDF incorrect": ~distilbert_wrong & tfidf_wrong,
        "TF-IDF correct, DistilBERT incorrect": ~tfidf_wrong & distilbert_wrong,
        "false positive from a trained model": (labels == 0) & (learned == 1).any(axis=0),
        "false negative from a trained model": (labels == 1) & (learned == 0).any(axis=0),
    }
    test = pq.read_table(dataset, columns=["review_id", "model_text", "original_text"],
                         filters=[("split", "=", "test")]).to_pylist()
    np.testing.assert_array_equal([row["review_id"] for row in test], [row["review_id"] for row in manifest])
    suggestions = [error_suggestions(row["model_text"], meta, label)
                   for row, meta, label in zip(test, manifest, labels, strict=True)]
    any_error = (learned != labels).any(axis=0)
    supplemental = {
        f"targeted {tag.replace('_', ' ')}": any_error & np.array([tag in tags for tags in suggestions])
        for tag in ("general_plot_summary", "explicit_warning_cue", "cue_label_mismatch_for_review")
    }
    rng = np.random.default_rng(SEED)
    used = set()
    rows, group_counts = [], []
    summary = Counter()
    path = output / "local" / "error_worksheet.csv"
    existing = {row["review_id"]: row for row in read_csv(path)} if path.exists() else {}
    for name, mask in {**groups, **supplemental}.items():
        available = [int(i) for i in np.flatnonzero(mask) if i not in used]
        selected = rng.choice(available, min(2 if name in supplemental else 8, len(available)), replace=False)
        group_counts.append({"selection_group": name, "eligible_reviews": int(mask.sum()), "sampled": len(selected)})
        for i in selected:
            used.add(int(i))
            text = test[i]["model_text"]
            meta = manifest[i]
            tags = suggestions[i]
            summary.update(tags or ["no_heuristic_match"])
            annotation = existing.get(meta["review_id"], {})
            rows.append({
                "review_id": meta["review_id"], "movie_id": meta["movie_id"], "label": int(labels[i]),
                "selection_group": name, "automated_suggestions": "|".join(tags),
                "annotation_status": annotation.get("annotation_status", "pending human review"),
                "human_category": annotation.get("human_category", ""),
                "human_notes": annotation.get("human_notes", ""),
                **{f"{model}_{field}": value for model in MODELS for field, value in
                   (("prediction", int(predicted[model][i])), ("score", float(saved[model]["original"][i])))},
                "model_text": text, "original_text": test[i]["original_text"],
            })
    write_csv(path, rows)
    write_csv(output / "error_sample_groups.csv", group_counts)
    write_csv(output / "error_suggestions.csv", [{"suggestion": name, "reviews": count}
                                                  for name, count in summary.most_common()])
    return len(rows)


def save_figure(fig, path):
    with atomic_output(path) as temporary:
        fig.savefig(temporary, format="png", dpi=180, facecolor="white")
    plt.close(fig)


def make_figures(output, test_rows, ablation_rows, labels, saved):
    keys = ("spoiler_precision", "spoiler_recall", "spoiler_f1")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", sharey=True)
    for ax, mode, title in zip(axes, ("default", "validation_selected"),
                               ("Default cutoff", "Validation-selected cutoffs")):
        by_model = {row["model"]: row for row in test_rows if row["threshold_type"] == mode}
        by_model["majority"] = next(row for row in test_rows if row["model"] == "majority")
        for offset, (name, color) in enumerate(zip(MODELS, COLORS)):
            ax.bar(np.arange(3) + (offset - 1.5) * .19, [by_model[name][key] for key in keys],
                   width=.18, label=NAMES[name], color=color)
        ax.set(xticks=np.arange(3), xticklabels=["Precision", "Recall", "F1"], ylim=(0, 1), title=title)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Spoiler-class score")
    axes[1].legend(loc="upper center", ncols=2, fontsize=8)
    fig.suptitle("Performance on held-out movies")
    save_figure(fig, output / "performance.png")

    fig, axes = plt.subplots(2, 4, figsize=(12.4, 6.2), layout="constrained")
    max_count = max(max(row[key] for key in ("tn", "fp", "fn", "tp")) for row in test_rows)
    for mode, axis_row in zip(("default", "validation_selected"), axes):
        for ax, name in zip(axis_row, MODELS):
            row = next((r for r in test_rows if r["model"] == name and r["threshold_type"] == mode), None)
            if row is None:
                ax.set_axis_off()
                ax.text(.5, .5, "Majority uses the\nfixed cutoff above", ha="center", va="center")
                continue
            counts = [[row["tn"], row["fp"]], [row["fn"], row["tp"]]]
            ax.imshow(counts, cmap="Blues", vmin=0, vmax=max_count)
            for i in range(2):
                for j in range(2):
                    count = counts[i][j]
                    ax.text(j, i, f"{count:,}", ha="center", va="center",
                            color="white" if count > .55 * max_count else "#182B49")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Non-sp.", "Spoiler"],
                   yticklabels=["Non-sp.", "Spoiler"], title=f"{NAMES[name]}  |  {row['threshold']:.4f}")
            ax.set_xlabel("Predicted")
            if name == MODELS[0] or (mode == "validation_selected" and name == TRAINED[0]):
                ax.set_ylabel("Actual")
    fig.suptitle("Held-out confusion matrices")
    save_figure(fig, output / "confusion_matrices.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
    for name, color in zip(MODELS, COLORS):
        precision, recall, _ = precision_recall_curve(labels, saved[name]["original"])
        ap = next(row["average_precision"] for row in test_rows if row["model"] == name)
        ax.step(recall, precision, where="post", label=f"{NAMES[name]} (AP {ap:.3f})", color=color,
                linestyle="--" if name == "majority" else "-")
    ax.set(xlabel="Spoiler recall", ylabel="Spoiler precision", title="Held-out precision–recall curves",
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="upper right")
    ax.grid(alpha=.2)
    save_figure(fig, output / "precision_recall.png")

    chosen = [row for row in ablation_rows if row["threshold_type"] == "validation_selected"
              and row["subset"] == "affected"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), layout="constrained", sharey=True)
    for ax, key in zip(axes, keys):
        x = np.arange(len(chosen))
        ax.bar(x - .18, [row[f"{key}_before"] for row in chosen], .35, color="#0072B2", label="Original")
        ax.bar(x + .18, [row[f"{key}_after"] for row in chosen], .35, color="#D55E00", label="Warning removed")
        ax.set(xticks=x, xticklabels=[NAMES[row["model"]] for row in chosen], ylim=(0, 1),
               title=key.replace("spoiler_", "").capitalize())
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    axes[-1].legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Spoiler-class score")
    fig.suptitle(f"Warning removal on {chosen[0]['reviews']} affected reviews at frozen cutoffs")
    save_figure(fig, output / "warning_ablation.png")


def build_report(output, dataset):
    experiment, manifest, labels, affected, saved = checked_predictions(output)
    if sha256_file(dataset) != experiment["dataset_sha256"]:
        raise ValueError("The worksheet requires the same frozen dataset.")
    metadata = pq.read_table(dataset, columns=["split", "movie_id", "label"]).to_pylist()
    overview = []
    for split in ("train", "validation", "test"):
        partition = [row for row in metadata if row["split"] == split]
        overview.append({"split": split, "movies": len({row["movie_id"] for row in partition}),
                         **subset_counts(np.array([row["label"] for row in partition]))})
    write_csv(output / "dataset_overview.csv", overview)
    test_rows, ablation_rows, truncation_rows = model_tables(experiment, manifest, labels, affected, saved)
    for filename, rows in (("heldout_metrics.csv", test_rows), ("ablation_metrics.csv", ablation_rows),
                           ("truncation_metrics.csv", truncation_rows)):
        write_csv(output / filename, rows)

    bootstrap = []
    movies = [row["movie_id"] for row in manifest]
    for mode in ("default", "validation_selected"):
        paired = {name: predictions(saved[name]["original"], experiment["models"][name]["thresholds"][mode])
                  for name in ("distilbert", "tfidf", "glove")}
        bootstrap.extend({"threshold_type": mode, **row} for row in bootstrap_f1(movies, labels, paired))
    write_csv(output / "bootstrap_intervals.csv", bootstrap)

    cue_sets = [set(row["cue_names"].split("|")) for row in manifest]
    write_csv(output / "warning_cues.csv", [
        {"cue": name, "reviews": sum(name in cues for cues in cue_sets),
         "spoilers": sum(int(label) for label, cues in zip(labels, cue_sets) if name in cues)}
        for name in CUE_PATTERNS
    ])
    sample_size = worksheet(output, dataset, manifest, labels, saved, experiment)
    make_figures(output, test_rows, ablation_rows, labels, saved)
    write_json(output / "verification.json", {
        "test_reviews_verified_per_model": len(manifest), "identical_test_ids_and_labels": True,
        "matching_prediction_checksums": True, "saved_classes_match_frozen_cutoffs": True,
        "no_movie_overlap": experiment["no_movie_overlap"], "test_movies": experiment["test_movies"],
        "affected": subset_counts(labels[affected]), "unaffected": subset_counts(labels[~affected]),
        "empty_after_removal": sum(int(row["empty_after_removal"]) for row in manifest),
        "error_sample_size": sample_size, "human_review": "pending",
    })
    print(f"Verified {len(manifest):,} paired rows per model and saved aggregate tables and figures.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    build_report(args.output, args.dataset)


if __name__ == "__main__":
    main()
