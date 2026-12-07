"""Verify the completed Colab export without fitting models or downloading data.

Run from the repository root: python scripts/verify_colab_results.py
Full verification requires the ignored results/colab/local export.
"""
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "colab"


def read_csv(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    local = OUT / "local"
    if not (local / "review_manifest.jsonl").exists():
        raise SystemExit("Full export required: place the downloaded results in results/colab/local/.")
    if not (local / "manual_error_analysis.csv").is_file():
        raise SystemExit("Place the completed worksheet in results/colab/local/manual_error_analysis.csv.")
    settings = json.loads((OUT / "experiment.json").read_text())
    manifest_path = local / "review_manifest.jsonl"
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    assert digest == settings["manifest_sha256"], "Manifest checksum mismatch"
    manifest = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    predictions = [json.loads(line) for line in (local / "test_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    groups = {s: [r for r in manifest if r["split"] == s] for s in settings["split_sizes"]}
    assert len({r["review_id"] for r in manifest}) == len(manifest)
    for split, size in settings["split_sizes"].items():
        assert len(groups[split]) == size
    for left, right in itertools.combinations(groups, 2):
        for key in ("movie_id", "review_id", "model_text", "normalized_text"):
            assert not ({r[key] for r in groups[left]} & {r[key] for r in groups[right]})
    for summary in read_csv("split_summary.csv"):
        rows = groups[summary["split"]]
        assert int(summary["reviews"]) == len(rows)
        assert int(summary["movies"]) == len({r["movie_id"] for r in rows})
        assert int(summary["truncated"]) == sum(r["was_truncated"] for r in rows)
        assert math.isclose(float(summary["spoiler_rate"]), sum(r["label"] for r in rows) / len(rows))
    by_id = {r["review_id"]: r for r in predictions}
    assert len(by_id) == len(predictions) == settings["split_sizes"]["test"]
    assert by_id == {r["review_id"]: {**by_id[r["review_id"]], **r} for r in groups["test"]}
    models = {"GloVe + LR": "glove", "DistilBERT": "distilbert"}
    confusion = {}
    for metric in read_csv("test_metrics.csv"):
        slug, condition = models[metric["model"]], metric["condition"]
        subset = [r for r in predictions if metric["subset"] == "all" or r["model_text"] != r["cue_removed_text"]]
        assert len(subset) == int(metric["reviews"])
        cutoff = settings["thresholds"][metric["model"]]
        assert math.isclose(float(metric["threshold"]), cutoff)
        for row in subset:
            score = row[f"{slug}_{condition}_score"]
            assert math.isfinite(score) and 0 <= score <= 1
            assert row[f"{slug}_{condition}_prediction"] == int(score >= cutoff)
        counts = Counter((r["label"], r[f"{slug}_{condition}_prediction"]) for r in subset)
        tn, fp, fn, tp = [counts[k] for k in [(0, 0), (0, 1), (1, 0), (1, 1)]]
        computed = {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn)}
        for key, value in computed.items():
            assert math.isclose(value, float(metric[key]), abs_tol=1e-12)
        if condition == "original" and metric["subset"] == "all":
            confusion[metric["model"]] = dict(tn=tn, fp=fp, fn=fn, tp=tp)
    annotations = read_csv("local/manual_error_analysis.csv")
    keys = set()
    for row in annotations:
        key = (row["review_id"], row["model"], row["error_type"])
        assert key not in keys
        keys.add(key)
        assert row["human_category"].strip() and row["human_notes"].strip()
        source = by_id[row["review_id"]]
        for field in ("movie_id", "model_text", "original_text"):
            assert source[field] == row[field]
        assert source["label"] == int(row["label"])
        assert source["was_truncated"] == (row["was_truncated"].lower() == "true")
        expected = (0, 1) if row["error_type"] == "false_positive" else (1, 0)
        assert (source["label"], source[f"{models[row['model']]}_original_prediction"]) == expected
    categories = Counter(r["human_category"] for r in annotations)
    with (OUT / "error_category_counts.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["human_category", "reviewed_rows"])
        writer.writerows(sorted(categories.items(), key=lambda item: (-item[1], item[0])))
    flips = {name: sum(r[f"{slug}_original_prediction"] != r[f"{slug}_cue_removed_prediction"] for r in predictions) for name, slug in models.items()}
    unchanged = [r for r in predictions if r["model_text"] == r["cue_removed_text"]]
    for slug in models.values():
        assert all(r[f"{slug}_original_score"] == r[f"{slug}_cue_removed_score"] for r in unchanged)
    report = {
        "status": "passed", "scope": "Saved export consistency; no model training or inference rerun",
        "manifest_sha256": digest, "split_sizes": settings["split_sizes"],
        "movie_review_normalized_text_and_model_input_overlap": 0,
        "test_metrics_recomputed": True, "confusion_counts": confusion,
        "cue_affected_reviews": len(predictions) - len(unchanged), "prediction_flips": flips,
        "reviewed_rows": len(annotations), "unique_reviewed_reviews": len({r["review_id"] for r in annotations}),
        "all_annotations_complete_and_match_test_errors": True,
        "published_file_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "verification.json"},
    }
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
