"""Average fixed 100-dimensional GloVe vectors over review tokens."""

from collections import Counter
from pathlib import Path
import re

import numpy as np


GLOVE_PATH = Path("data/raw/glove.6B.100d.txt")
GLOVE_DIM = 100
TOKEN_PATTERN = r"[^\W_]+(?:['’][^\W_]+)*"
WORD = re.compile(TOKEN_PATTERN)
NEGATION_BASES = {"ca": "can", "wo": "will", "sha": "shall"}
CONFIG = {
    "source": "Stanford GloVe 6B: Wikipedia 2014 + Gigaword 5",
    "archive_member": "glove.6B.100d.txt",
    "dimension": GLOVE_DIM,
    "token_pattern": TOKEN_PATTERN,
    "normalization": "Unicode lowercase; normalize curly apostrophes",
    "negative_contractions": "Split n't from its base, with can/will/shall restored",
    "negative_contraction_bases": NEGATION_BASES,
    "pooling": "Unweighted arithmetic mean over recognized token occurrences",
    "oov": "Ignore unrecognized tokens; use a zero vector if none are recognized",
}


def tokenize(text):
    for word in WORD.findall(text.lower().replace("’", "'")):
        if word.endswith("n't") and len(word) > 3:
            base = word[:-3]
            yield NEGATION_BASES.get(base, base)
            yield "n't"
        else:
            yield word


def load_vectors(path, dimension=GLOVE_DIM):
    """Read the standard headerless GloVe text format."""
    vectors = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            word, _, values = line.partition(" ")
            vector = np.fromstring(values, sep=" ", dtype=np.float32)
            if vector.size != dimension:
                raise ValueError(f"Expected {dimension} values in {path}, line {line_number}.")
            vectors[word] = vector
    if not vectors:
        raise ValueError(f"No embeddings found in {path}.")
    return vectors


def average_reviews(texts, vectors, dimension=GLOVE_DIM):
    """Return one vector per input row plus observed token and type coverage."""
    features = np.zeros((len(texts), dimension), dtype=np.float32)
    vocabulary = set()
    tokens = recognized_tokens = unmatched_reviews = 0
    for index, text in enumerate(texts):
        counts = Counter(tokenize(text))
        vocabulary.update(counts)
        tokens += counts.total()
        known = [(vectors[word], count) for word, count in counts.items() if word in vectors]
        if not known:
            unmatched_reviews += 1
            continue
        embeddings, frequencies = zip(*known)
        features[index] = np.average(embeddings, weights=frequencies, axis=0)
        recognized_tokens += sum(frequencies)

    recognized_types = len(vocabulary.intersection(vectors))
    return features, {
        "types": len(vocabulary),
        "recognized_types": recognized_types,
        "vocabulary_coverage_pct": 100 * recognized_types / len(vocabulary) if vocabulary else 0.0,
        "tokens": tokens,
        "oov_tokens": tokens - recognized_tokens,
        "oov_token_pct": 100 * (tokens - recognized_tokens) / tokens if tokens else 0.0,
        "reviews_without_embeddings": unmatched_reviews,
    }
