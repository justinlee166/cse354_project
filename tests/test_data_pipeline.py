import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

from src.eda import explore
from src.model_text import MAX_TOKENS, model_prefixes
from src.preprocess import clean_reviews
from src.split_data import assign_movies, prepare, sample_reviews
from src.verify import verify


@pytest.fixture
def tokenizer_path(tmp_path):
    vocab = {word: index for index, word in enumerate(
        ["[UNK]", "[CLS]", "[SEP]", "word", "un", "##seen", "!", "spoiler"]
    )}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer()
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 1), ("[SEP]", 2)]
    )
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    return path


def row(movie, text, label=False):
    return dict(movie_id=f"tt{movie:03d}", review_text=text, is_spoiler=label)


def write_rows(path, rows):
    path.write_text("".join(json.dumps(record) + "\n" for record in rows), encoding="utf-8")
    return path


def test_cleaning_removes_cross_movie_duplicates_and_conflicts(tmp_path, tokenizer_path):
    raw = write_rows(tmp_path / "reviews.json", [
        row(1, "Spoiler warning!\tI DON'T agree. ", True),
        row(2, "Spoiler warning! I DON'T agree.", 1),
        row(1, "A conflict.", 0),
        row(3, "A conflict.", True),
        row(1, "   "),
        row(1, None),
        row(1, "Wrong label.", "0"),
        row(1, "Floating label.", 1.0),
        {**row(1, "Wrong movie."), "movie_id": "unknown"},
        row(3, "Usable review."),
    ])
    with raw.open("a", encoding="utf-8") as stream:
        stream.write("broken JSON\n")
    output = tmp_path / "clean.parquet"
    report = clean_reviews(raw, output, tokenizer_path)
    saved = pq.read_table(output).to_pylist()

    assert [record["movie_id"] for record in saved] == ["tt001", "tt003"]
    assert saved[0]["original_text"] == "Spoiler warning!\tI DON'T agree. "
    assert report["raw_records"] - sum(report["removed"].values()) == 2
    assert report["removed"]["repeated_consistent_text"] == 1
    assert report["removed"]["conflicting_duplicate_text"] == 2
    assert report["removed"]["invalid_label"] == 2
    assert report["removed"]["invalid_json_or_non_object"] == 1
    clean_reviews(raw, output, tokenizer_path)
    assert pq.read_table(output).to_pylist() == saved


def test_movie_split_and_sample_are_reproducible():
    movies = np.repeat([f"tt{index:03d}" for index in range(20)], 10)
    labels = np.tile([0, 1], 100)
    assignments = assign_movies(movies, labels, seed=354)
    assert np.bincount(assignments).tolist() == [160, 20, 20]
    assert all(len(set(assignments[movies == movie])) == 1 for movie in set(movies))
    assert np.array_equal(assignments, assign_movies(movies, labels, seed=354))

    selected = sample_reviews(assignments, labels, sample_size=50, seed=354)
    assert np.bincount(assignments[selected]).tolist() == [40, 5, 5]
    assert abs(labels[selected].sum() - 25) <= 1
    assert np.array_equal(selected, sample_reviews(assignments, labels, 50, seed=354))
    assert set(assignments[sample_reviews(assignments, labels, 3, seed=354)]) == {0, 1, 2}
    with pytest.raises(ValueError, match="At least three movies"):
        assign_movies(movies[:20], labels[:20], seed=354)


def test_prefix_keeps_case_and_does_not_split_wordpieces(tokenizer_path):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    head = " ".join(["WORD"] * (MAX_TOKENS - 3))
    originals = [head + " unseen!", "  Spoiler\twarning!  "]
    prefixes = model_prefixes(originals, tokenizer)
    assert prefixes == [head, "Spoiler warning!"]
    assert len(tokenizer.encode(prefixes[0]).ids) == MAX_TOKENS - 1


def test_saved_dataset_round_trip_and_leakage_check(tmp_path, tokenizer_path):
    records = [row(movie, f"Review {movie} number {index}!", index % 2)
               for movie in range(10) for index in range(6)]
    raw = write_rows(tmp_path / "reviews.json", records)
    clean = tmp_path / "clean.parquet"
    ready = tmp_path / "ready.parquet"
    clean_reviews(raw, clean, tokenizer_path)
    prepare(clean, ready, seed=19, sample_size=30)
    result = verify(clean, ready, seed=19, sample_size=30, tokenizer_path=tokenizer_path)
    assert result["reviews_verified"] == 30
    assert result["movie_ids_crossing_splits"] == 0
    assert result["normalized_duplicate_reviews"] == 0
    assert result["reproduced_saved_assignments"]

    saved = pq.read_table(ready)
    rows = saved.to_pylist()
    rows[1] = rows[0].copy()
    pq.write_table(pa.Table.from_pylist(rows, schema=saved.schema), ready)
    with pytest.raises(ValueError, match="Duplicate normalized review text"):
        verify(clean, ready, seed=19, sample_size=30, tokenizer_path=tokenizer_path)


def test_eda_counts_review_level_warning_matches(tmp_path):
    raw = write_rows(tmp_path / "reviews.json", [
        row(1, "Warning: SPOILERS ahead!", True),
        row(2, "Warning: SPOILERS ahead!", False),
        row(2, ""),
    ])
    report = explore(raw, tmp_path / "eda")
    assert report["duplicate_text"]["raw_exact"]["repeated_rows_beyond_first"] == 1
    assert report["reviews_with_any_warning"] == 2
    assert report["field_issues"]["empty_text"] == 1
    phrases = (tmp_path / "eda/warning_phrases.csv").read_text()
    assert "spoilers ahead,2,100.0,1,1" in phrases
    assert "warning: spoilers,2,100.0,1,1" in phrases


def test_movies_with_identical_truncated_inputs_share_split(tmp_path, tokenizer_path):
    prefix = " ".join(["word"] * (MAX_TOKENS - 2))
    records = [row(movie, f"Unique review of movie {movie}.") for movie in range(10)]
    records.extend([row(1, prefix + " ending A."), row(2, prefix + " ending B.", True)])
    raw = write_rows(tmp_path / "reviews.json", records)
    clean, ready = tmp_path / "clean.parquet", tmp_path / "ready.parquet"
    clean_reviews(raw, clean, tokenizer_path)
    report = prepare(clean, ready, seed=19, sample_size=None)
    assert report["linked_movies_beyond_component_representatives"] == 1
    rows = pq.read_table(ready).to_pylist()
    assert len({row["split"] for row in rows if row["movie_id"] in {"tt001", "tt002"}}) == 1
    assert verify(clean, ready, 19, None, tokenizer_path)["model_texts_crossing_splits"] == 0
