"""Check proposal notebook logic without downloads, transformers, or a GPU."""
import ast
import json
from pathlib import Path
import re
import zipfile
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/spoiler_police_colab.ipynb"


def notebook_functions():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"np": np, "pd": pd, "re": re,
                 "train_test_split": train_test_split,
                 "precision_recall_curve": precision_recall_curve, "MAX_LENGTH": 128}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code" or cell["source"].startswith("%"):
            continue
        tree = ast.parse(cell["source"])
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in {"shared_prefix", "sample_partition", "best_threshold",
                                       "words", "glove_features", "remove_cues", "download_glove"}]
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CUE_PATTERN"
                                                    for t in node.targets):
                namespace["cue_regex"] = re.compile(ast.literal_eval(node.value), re.IGNORECASE)
    return notebook, namespace


def test_notebook_code_compiles_and_has_no_fabricated_outputs():
    notebook, _ = notebook_functions()
    assert notebook["nbformat"] == 4
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            if not cell["source"].startswith("%"):
                compile(cell["source"], str(NOTEBOOK), "exec")


def test_threshold_maximizes_f1_with_tied_scores():
    _, functions = notebook_functions()
    labels = np.array([0, 1, 1, 0, 0, 1])
    scores = np.array([0.1, 0.3, 0.3, 0.4, 0.7, 0.9])
    cutoff = functions["best_threshold"](labels, scores)
    assert f1_score(labels, scores >= cutoff) == max(
        f1_score(labels, scores >= candidate) for candidate in np.unique(scores))


def test_sampling_preserves_class_shares_without_replacement():
    _, functions = notebook_functions()
    frame = pd.DataFrame({"review_id": range(2000), "label": [0] * 1500 + [1] * 500})
    selected = functions["sample_partition"](frame, 1000, 354)
    assert len(selected) == 1000 and selected.review_id.is_unique
    assert selected.label.mean() == 0.25
    pd.testing.assert_frame_equal(selected, functions["sample_partition"](frame, 1000, 354))
    with pytest.raises(ValueError):
        functions["sample_partition"](frame, 2001, 354)


def test_prefix_stops_before_wordpiece_boundary_and_preserves_case():
    _, functions = notebook_functions()
    tokenizer = Tokenizer(models.WordPiece({"[UNK]": 0, "word": 1, "un": 2, "##seen": 3}))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()

    class Encoding(dict):
        def word_ids(self):
            return self.words

    def adapter(text, **kwargs):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        result = Encoding(input_ids=encoded.ids[:127], offset_mapping=encoded.offsets[:127])
        result.words = encoded.word_ids[:127]
        return result

    functions["tokenizer"] = adapter
    text = "Word " * 125 + "unseen ending"
    prefix = functions["shared_prefix"](text)
    assert prefix == ("Word " * 125).rstrip()
    assert len(tokenizer.encode(prefix).ids) <= 126
    assert functions["shared_prefix"]("Word unseen") == "Word unseen"


def test_cue_removal_preserves_other_text_and_handles_empty_input():
    _, functions = notebook_functions()
    remove = functions["remove_cues"]
    assert remove("SPOILER ALERT: details. No spoilers here; non-spoiler.") == ": details.  here; ."
    assert remove("The ending surprised me.") == "The ending surprised me."
    assert remove("spoiler-free") == ""
    assert remove("spoiler alerts ahead") == " ahead"


def test_glove_mean_repeated_words_negation_and_unknown_tokens():
    _, functions = notebook_functions()
    functions["vectors"] = {"good": np.ones(50), "not": np.full(50, 4)}
    features, coverage = functions["glove_features"](["good good not unknown", "", "unrecognized"])
    np.testing.assert_allclose(features[0], 2)
    assert np.all(features[1:] == 0)
    assert coverage == {"token_coverage": 3 / 5, "zero_vector_reviews": 2}
    assert functions["words"]("isn't good") == ["is", "n't", "good"]


def test_complete_split_cell_saves_exact_movie_disjoint_manifest(tmp_path):
    notebook, namespace = notebook_functions()

    class Encoded(dict):
        def word_ids(self):
            return list(range(len(self["input_ids"])))

    class TinyTokenizer:
        def __call__(self, text, **kwargs):
            if isinstance(text, list):
                return {"input_ids": [[1, 2, 3, 4] for _ in text]}
            spans = list(re.finditer(r"\S+", text))
            return Encoded(input_ids=list(range(len(spans))),
                           offset_mapping=[span.span() for span in spans])

    class Factory:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return TinyTokenizer()

    # Each movie has both labels and more reviews than its sampling quota.
    reviews = pd.DataFrame([
        {"review_id": f"{movie}-{review}", "movie_id": f"tt{movie:04d}",
         "label": int(review % 4 == 0), "normalized_text": f"Movie {movie} review {review}",
         "original_text": f"Movie {movie} review {review}"}
        for movie in range(100) for review in range(120)
    ])
    namespace.update(AutoTokenizer=Factory, MODEL="fake", REVISION="fake", SEED=354,
                     SPLIT_SIZES={"train": 6000, "validation": 1000, "test": 1000},
                     reviews=reviews, OUT=tmp_path, display=lambda *args: None)
    source = next(cell["source"] for cell in notebook["cells"]
                  if cell["cell_type"] == "code" and cell["source"].startswith("tokenizer = AutoTokenizer"))
    exec(compile(source, str(NOTEBOOK), "exec"), namespace)
    manifest = pd.read_json(tmp_path / "review_manifest.jsonl", lines=True)
    assert manifest.groupby("split").size().to_dict() == {"train": 6000, "validation": 1000, "test": 1000}
    assert manifest.groupby("movie_id")["split"].nunique().max() == 1
    assert manifest.groupby("model_text")["split"].nunique().max() == 1
    assert manifest.review_id.is_unique
    assert manifest.groupby("split").label.mean().eq(0.25).all()


@pytest.mark.parametrize("failure", ["connection", "invalid_archive"])
def test_glove_download_falls_back_to_second_source(tmp_path, failure):
    _, namespace = notebook_functions()
    calls = []

    def download(url, destination):
        calls.append(url)
        if len(calls) == 1:
            if failure == "connection":
                raise OSError("No route to host")
            destination.write_text("Sign-in page instead of ZIP")
        else:
            assert not destination.exists()
            with zipfile.ZipFile(destination, "w") as archive:
                archive.writestr("glove.6B.50d.txt", "test vector")

    namespace.update(download=download, zipfile=zipfile,
                     requests=SimpleNamespace(RequestException=ConnectionError))
    archive = tmp_path / "glove.6B.zip"
    namespace["download_glove"](archive)
    assert len(calls) == 2
    assert calls[0].startswith("https://huggingface.co/stanfordnlp/glove/resolve/")
    assert zipfile.is_zipfile(archive)


def test_glove_download_explains_manual_fallback_when_all_sources_fail(tmp_path):
    _, namespace = notebook_functions()

    def download(url, destination):
        raise OSError("No route to host")

    namespace.update(download=download, zipfile=zipfile,
                     requests=SimpleNamespace(RequestException=ConnectionError))
    with pytest.raises(RuntimeError, match="Upload glove.6B.50d.txt"):
        namespace["download_glove"](tmp_path / "glove.6B.zip")
