import numpy as np
import pytest
import torch
from transformers import DistilBertConfig, DistilBertForSequenceClassification

from src import distilbert


def test_batches_are_seeded_cover_every_review_and_pad_without_truncation():
    sequences = [[index + 1] * length for index, length in enumerate([35, 10, 256, 23, 12])]
    batches = distilbert.batch_indices(sequences, batch_size=2, seed=354)
    assert sorted(np.concatenate(batches)) == list(range(len(sequences)))
    assert [batch.tolist() for batch in batches] == [
        batch.tolist() for batch in distilbert.batch_indices(sequences, batch_size=2, seed=354)
    ]
    for batch in batches:
        tensors = distilbert.padded_batch(sequences, batch, 0, torch.device("cpu"))
        assert tensors["input_ids"].shape[1] % 32 == 0
        for row, index in enumerate(batch):
            mask = tensors["attention_mask"][row].bool()
            assert tensors["input_ids"][row, mask].tolist() == sequences[index]
            assert not tensors["input_ids"][row, ~mask].any()


def test_final_block_and_head_are_trainable(monkeypatch):
    model = DistilBertForSequenceClassification(DistilBertConfig(
        n_layers=2, dim=16, hidden_dim=32, n_heads=2, vocab_size=128,
    ))
    monkeypatch.setattr(distilbert.AutoModelForSequenceClassification,
                        "from_pretrained", lambda *args, **kwargs: model)
    result, _ = distilbert.build_model(1, "float32", torch.device("cpu"))
    distilbert.training_mode(result, 1)

    first, last = model.distilbert.transformer.layer
    assert not first.training and not model.distilbert.embeddings.training
    assert last.training and model.classifier.training
    assert all(not param.requires_grad for param in first.parameters())
    assert all(not param.requires_grad for param in model.distilbert.embeddings.parameters())
    assert all(param.requires_grad for param in last.parameters())
    assert all(param.requires_grad for param in model.classifier.parameters())


def test_tokenization_rejects_review_beyond_shared_budget():
    class Tokenizer:
        def encode_batch(self, texts):
            return [type("Encoding", (), {"ids": list(range(len(text)))}) for text in texts]

    with pytest.raises(ValueError, match="Phase 1 token-limited"):
        distilbert.encode_texts(["word" * 100], Tokenizer())
