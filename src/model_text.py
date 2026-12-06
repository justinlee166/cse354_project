"""Build a shared original-text prefix with the pinned DistilBERT tokenizer."""

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


MODEL = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MAX_TOKENS = 256


def normalize(text):
    return " ".join(text.split())


def load_tokenizer(path=None):
    if path is None:
        path = hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def model_prefixes(texts, tokenizer):
    normalized = [normalize(text) for text in texts]
    budget = MAX_TOKENS - tokenizer.num_special_tokens_to_add(False)
    encodings = tokenizer.encode_batch(normalized, add_special_tokens=False)
    prefixes = []
    for text, encoding in zip(normalized, encodings):
        if len(encoding.ids) <= budget:
            prefixes.append(text)
            continue
        # If the cutoff lands inside a word, keep the preceding complete
        # pre-tokenized units so re-tokenization does not change that word.
        words = encoding.word_ids
        cut = budget
        while cut > 0 and words[cut - 1] == words[budget]:
            cut -= 1
        prefixes.append(text[:encoding.offsets[cut - 1][1]] if cut else "")
    return prefixes
