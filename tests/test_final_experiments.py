import numpy as np
import pytest
import torch
from sklearn.metrics import f1_score

from src.distilbert import padded_batch
from src.final_eval import paired_check, remove_cues, thresholds
from src.final_report import bootstrap_f1, error_suggestions


def test_warning_removal_merges_overlaps_and_preserves_unmatched_text():
    text, names = remove_cues("Keep WARNING: SPOILERS AHEAD! Also: No Spoilers, Non–Spoiler.")
    assert text == "Keep ! Also: , ."
    assert set(names) == {"warning: spoilers", "spoilers ahead", "no spoilers", "non-spoiler"}
    assert remove_cues("A quieter  ending.") == ("A quieter  ending.", [])
    assert remove_cues("spoiler-free") == ("", ["spoiler-free"])
    assert remove_cues("I found no spoilersome passages.") == ("I found no spoilersome passages.", [])


def test_unchanged_scores_are_checked_at_each_frozen_cutoff():
    base = np.array([.499999, .54, .4])
    edited = np.array([.499999, .24, .4])
    affected = np.array([False, True, False])
    assert paired_check(base, edited, affected, {"default": .5, "selected": .55}) == 0
    edited[0] = .500001  # Within numerical tolerance but changes a label.
    with pytest.raises(AssertionError):
        paired_check(base, edited, affected, {"default": .5})
    edited[0] = .499
    with pytest.raises(AssertionError):
        paired_check(base, edited, affected, {"default": .5})


def test_majority_does_not_adopt_zero_threshold_and_trainable_cutoffs_are_frozen():
    rows = [{"model": "tfidf", "threshold_type": "validation_selected", "threshold": "0.49406828746697073"}]
    assert thresholds("majority", {"selected_threshold": 0}, []) == {"default": .5}
    assert thresholds("tfidf", {"selected_threshold": .49406828746697073}, rows) == {
        "default": .5, "validation_selected": .49406828746697073,
    }
    with pytest.raises(ValueError, match="recorded validation cutoff"):
        thresholds("tfidf", {"selected_threshold": .4941}, rows)


def test_padded_ablated_batch_uses_original_width_and_handles_empty_review_tokens():
    inputs = [[101, 102], [101, 55, 102]]
    original = [[101, *[44] * 44, 102], [101, 55, 102]]
    batch = padded_batch(inputs, np.array([0, 1]), 0, torch.device("cpu"), original)
    assert batch["input_ids"].shape == (2, 64)
    assert batch["attention_mask"].sum(dim=1).tolist() == [2, 3]


def test_movie_bootstrap_matches_expanded_cluster_draws_and_repeats():
    movies = np.array(["movie-a", "movie-a", "movie-b", "movie-c"])
    labels = np.array([1, 0, 1, 0])
    left = np.array([1, 0, 0, 0])
    right = np.array([0, 1, 1, 0])
    scores = {"left": left, "right": right}
    boot = bootstrap_f1(movies, labels, scores, replicates=100, seed=354)
    assert boot == bootstrap_f1(movies, labels, scores, replicates=100, seed=354)
    differences = []
    for weights in np.random.default_rng(354).multinomial(3, [1 / 3] * 3, size=100):
        rows = np.repeat(np.arange(4), weights[[0, 0, 1, 2]])
        differences.append(f1_score(labels[rows], left[rows], zero_division=0)
                           - f1_score(labels[rows], right[rows], zero_division=0))
    np.testing.assert_allclose([boot[0]["ci_low"], boot[0]["ci_high"]],
                               np.percentile(differences, [2.5, 97.5]))


def test_error_tags_are_suggestions_based_on_text_and_metadata():
    tags = error_suggestions("No spoilers, maybe the final scene hinted at it.",
                             {"cue_names": "no spoilers", "truncated": "1"}, 1)
    assert {"ending_reference", "negation_or_ambiguity", "truncated", "explicit_warning_cue",
            "cue_label_mismatch_for_review"}.issubset(tags)
