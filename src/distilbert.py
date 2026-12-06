"""Fine-tune DistilBERT and verify validation artifacts on the frozen Phase 1 splits."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_model, save_model
from transformers import AutoModelForSequenceClassification

from src.model_text import MAX_TOKENS, MODEL, REVISION, load_tokenizer
from src.preprocess import atomic_output, sha256_file, write_json
from src.traditional import (
    DATASET, DEFAULT_THRESHOLD, SEED, SPLIT_SIZES, load_reviews, partition_hash,
    plot_confusion_matrices, predictions, read_csv, select_threshold, validation_results, write_csv,
)
import matplotlib.pyplot as plt


RESULTS = Path("results/distilbert")
CHECKPOINT = Path("checkpoints/distilbert/best.safetensors")
NAME = "distilbert"


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 32
    epochs: int = 1
    learning_rate: float = 3e-5
    trainable_blocks: int = 1
    precision: str = "float32"


def device_for(requested):
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def encode_texts(texts, tokenizer):
    inputs = []
    for start in range(0, len(texts), 1024):
        inputs.extend(enc.ids for enc in tokenizer.encode_batch(texts[start:start + 1024]))
    if not inputs or not all(2 <= len(ids) <= MAX_TOKENS for ids in inputs):
        raise ValueError("Expected nonempty, Phase 1 token-limited inputs. Check the dataset and tokenizer.")
    return inputs


def batch_indices(inputs, batch_size, seed=None):
    """Batch similar lengths for efficient padding. Shuffle only for training."""
    sizes = np.asarray([len(ids) for ids in inputs])
    rng = np.random.default_rng(seed) if seed is not None else None
    order = rng.permutation(len(inputs)) if rng is not None else np.arange(len(inputs))
    order = order[np.argsort(sizes[order], kind="stable")]
    groups = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if rng is not None:
        rng.shuffle(groups)
    return groups


def padded_batch(inputs, indices, pad_id, device, reference_inputs=None):
    reference = inputs if reference_inputs is None else reference_inputs
    max_length = max(max(len(inputs[index]), len(reference[index])) for index in indices)
    width = math.ceil(max_length / 32) * 32
    ids = np.full((len(indices), width), pad_id, dtype=np.int64)
    mask = np.zeros_like(ids)
    for row, index in enumerate(indices):
        seq = inputs[index]
        ids[row, :len(seq)] = seq
        mask[row, :len(seq)] = 1
    return {
        "input_ids": torch.from_numpy(ids).to(device),
        "attention_mask": torch.from_numpy(mask).to(device),
    }


def build_model(trainable_blocks, precision, device):
    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, use_safetensors=True, num_labels=2,
        id2label={0: "non_spoiler", 1: "spoiler"}, label2id={"non_spoiler": 0, "spoiler": 1},
    )
    model.distilbert.requires_grad_(False)
    for layer in model.distilbert.transformer.layer[-trainable_blocks:]:
        layer.requires_grad_(True)
    dtype = torch.bfloat16 if precision == "bfloat16" else torch.float32
    # Keep trainable weights and optimizer states in FP32. Autocast is used
    # separately for forward passes when reduced precision is requested.
    return model.to(device), dtype


def training_mode(model, trainable_blocks):
    model.train()
    model.distilbert.embeddings.eval()
    for layer in model.distilbert.transformer.layer[:-trainable_blocks]:
        layer.eval()


@torch.inference_mode()
def score(model, inputs, pad_id, batch_size, device, dtype, reference_inputs=None):
    start = perf_counter()
    model.eval()
    scores = np.empty(len(inputs), dtype=np.float32)
    reference = inputs if reference_inputs is None else reference_inputs
    for indices in batch_indices(reference, batch_size):
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            logits = model(**padded_batch(inputs, indices, pad_id, device, reference)).logits
        scores[indices] = logits.float().softmax(dim=1)[:, 1].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Inference produced nonfinite probabilities.")
    return scores, perf_counter() - start


def train(model, train_inputs, train_labels, val_inputs, val_labels, pad_id, config,
          device, dtype, checkpoint, output):
    weights = len(train_labels) / (2 * np.bincount(train_labels))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device, dtype=torch.float32))
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_inputs) / config.batch_size)
    total_steps = config.epochs * steps_per_epoch
    warmup = max(1, total_steps // 10)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min((step + 1) / warmup, (total_steps - step) / max(1, total_steps - warmup)),
    )
    validation_interval = max(1, steps_per_epoch // 2)
    history = []
    best_f1 = -1.0
    step = 0
    start = perf_counter()
    for epoch in range(config.epochs):
        training_mode(model, config.trainable_blocks)
        interval_loss = 0.0
        interval_examples = 0
        for indices in batch_indices(train_inputs, config.batch_size, SEED + epoch):
            optimizer.zero_grad(set_to_none=True)
            labels = torch.as_tensor(train_labels[indices], device=device, dtype=torch.long)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
                logits = model(**padded_batch(train_inputs, indices, pad_id, device)).logits
                loss = loss_fn(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            step += 1
            interval_loss += float(loss.detach()) * len(indices)
            interval_examples += len(indices)
            if step % 100 == 0:
                print(f"Step {step}/{total_steps} after {perf_counter() - start:.0f} s", flush=True)
            if (step - 1) % steps_per_epoch + 1 not in (validation_interval, steps_per_epoch):
                continue
            scores, evaluation_seconds = score(model, val_inputs, pad_id, config.batch_size, device, dtype)
            row = validation_results(NAME, val_labels, scores, DEFAULT_THRESHOLD)[0]
            history.append({
                "step": step, "epoch": step / steps_per_epoch,
                "mean_training_batch_loss": interval_loss / interval_examples,
                "elapsed_seconds": perf_counter() - start,
                "validation_inference_seconds": evaluation_seconds,
                **{k: v for k, v in row.items() if k not in {"model", "threshold_type", "threshold"}},
            })
            if row["spoiler_f1"] > best_f1:
                best_f1, best_step, best_scores = row["spoiler_f1"], step, scores
                with atomic_output(checkpoint) as temporary:
                    save_model(model, str(temporary))
            write_csv(output / "training_history.csv", history)
            print(f"Step {step}/{total_steps} validation spoiler F1={row['spoiler_f1']:.4f}", flush=True)
            training_mode(model, config.trainable_blocks)
            interval_loss = 0.0
            interval_examples = 0
    return best_step, best_scores, history, perf_counter() - start


def plot_history(path, history):
    steps = [row["step"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
    axes[0].plot(steps, [row["mean_training_batch_loss"] for row in history], "o-", color="#0072B2")
    axes[0].set(ylabel="Training loss", title="Mean loss between validation checks")
    axes[1].plot(steps, [row["spoiler_f1"] for row in history], "o-", color="#D55E00")
    axes[1].set(ylabel="Spoiler F1", title="Validation at threshold 0.5")
    for ax in axes:
        ax.set(xlabel="Optimizer step", xticks=steps)
        ax.grid(alpha=0.2)
    with atomic_output(path) as temporary:
        fig.savefig(temporary, format="png", dpi=180, facecolor="white")
    plt.close(fig)


def run_training(args, train_set, val_set, dataset_record):
    config = TrainingConfig(args.batch_size, args.epochs, args.learning_rate,
                            args.trainable_blocks, args.precision)
    if min(config.batch_size, config.epochs) < 1 or not 1 <= config.trainable_blocks <= 6:
        raise ValueError("Use positive batch size and epochs, and between one and six trainable blocks.")
    device = device_for(args.device)
    tokenizer = load_tokenizer()
    pad_id = tokenizer.token_to_id("[PAD]")
    start = perf_counter()
    train_tokens = encode_texts(train_set.texts, tokenizer)
    val_tokens = encode_texts(val_set.texts, tokenizer)
    tokenization_seconds = perf_counter() - start
    model, dtype = build_model(config.trainable_blocks, config.precision, device)
    best_step, scores, history, train_seconds = train(
        model, train_tokens, train_set.labels, val_tokens, val_set.labels, pad_id,
        config, device, dtype, args.checkpoint, args.output,
    )

    # Stabilize comparisons at the cutoff using the precision saved to CSV.
    scores = scores.astype(np.float64)
    threshold = select_threshold(val_set.labels, scores)
    rows = validation_results(NAME, val_set.labels, scores, threshold)
    write_csv(args.output / "validation_predictions.csv", [
        {"review_id": review_id, "label": int(label), "spoiler_probability": probability,
         "pred_default": int(default), "pred_selected": int(selected)}
        for review_id, label, probability, default, selected in zip(
            val_set.ids, val_set.labels, scores, predictions(scores, DEFAULT_THRESHOLD),
            predictions(scores, threshold),
        )
    ])
    write_csv(args.output / "validation_metrics.csv", rows)
    plot_confusion_matrices(args.output / "validation_confusion_matrices.png", NAME, rows)
    plot_history(args.output / "training_history.png", history)
    write_json(args.output / "experiment.json", {
        "model": MODEL, "revision": REVISION, "seed": SEED, "device": device.type,
        "torch_version": torch.__version__, "max_tokens_including_special_tokens": MAX_TOKENS,
        **dataset_record, "training_config": asdict(config),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "optimizer": "AdamW", "weight_decay": 0.01, "gradient_clip": 1.0,
        "loss": "train-class-balanced cross entropy",
        "lr_schedule": "Linear warmup over first 10% of steps, then linear decay",
        "selected_checkpoint_step": best_step, "checkpoint_sha256": sha256_file(args.checkpoint),
        "checkpoint_selection_metric": "validation spoiler F1 at 0.5, earliest step breaks ties",
        "selected_threshold": threshold, "tokenization_seconds": tokenization_seconds,
        "training_and_selection_seconds": train_seconds,
    })


def verify_run(args, val_set, dataset_record):
    report = json.loads((args.output / "experiment.json").read_text(encoding="utf-8"))
    if any(report[key] != value for key, value in dataset_record.items()):
        raise ValueError("The dataset or its train/validation manifest differs from the saved run.")
    if sha256_file(args.checkpoint) != report["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum differs from the recorded run.")
    config = TrainingConfig(**report["training_config"])
    device = device_for(args.device)
    tokenizer = load_tokenizer()
    model, dtype = build_model(config.trainable_blocks, config.precision, device)
    load_model(model, str(args.checkpoint))
    scores, inference_seconds = score(
        model, encode_texts(val_set.texts, tokenizer), tokenizer.token_to_id("[PAD]"),
        config.batch_size, device, dtype,
    )
    saved = read_csv(args.output / "validation_predictions.csv")
    np.testing.assert_array_equal([item["review_id"] for item in saved], val_set.ids)
    np.testing.assert_array_equal([int(item["label"]) for item in saved], val_set.labels)
    saved_scores = np.array([float(item["spoiler_probability"]) for item in saved])
    error = float(np.max(np.abs(scores - saved_scores)))
    np.testing.assert_allclose(scores, saved_scores, atol=2e-5, rtol=0)
    threshold = report["selected_threshold"]
    if threshold != select_threshold(val_set.labels, saved_scores):
        raise ValueError("The saved threshold differs from the validation F1 optimum.")
    for field, cutoff in (("pred_default", DEFAULT_THRESHOLD), ("pred_selected", threshold)):
        expected = [int(item[field]) for item in saved]
        np.testing.assert_array_equal(predictions(saved_scores, cutoff), expected)
        np.testing.assert_array_equal(predictions(scores, cutoff), expected)
    recalculated = validation_results(NAME, val_set.labels, saved_scores, threshold)
    if [{key: str(value) for key, value in row.items()} for row in recalculated] != read_csv(
        args.output / "validation_metrics.csv"
    ):
        raise ValueError("Saved metrics differ from the validation predictions.")
    history = read_csv(args.output / "training_history.csv")
    winner = max(history, key=lambda row: float(row["spoiler_f1"]))
    if (int(winner["step"]) != report["selected_checkpoint_step"]
            or float(winner["spoiler_f1"]) != recalculated[0]["spoiler_f1"]):
        raise ValueError("Selected checkpoint does not match the validation history.")
    write_json(args.output / "verification.json", {
        **dataset_record, "validation_reviews_verified": len(saved),
        "checkpoint_reloaded": True, "checkpoint_selection_verified": True,
        "predictions_reproduced": True, "metrics_and_threshold_reproduced": True,
        "max_probability_difference": error, "validation_inference_seconds": inference_seconds,
        "verification_device": device.type,
    })
    print(f"Verified {len(saved):,} validation predictions. Max score difference: {error:.3g}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "verify"))
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=TrainingConfig.batch_size)
    parser.add_argument("--epochs", type=int, default=TrainingConfig.epochs)
    parser.add_argument("--learning-rate", type=float, default=TrainingConfig.learning_rate)
    parser.add_argument("--trainable-blocks", type=int, default=TrainingConfig.trainable_blocks)
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default=TrainingConfig.precision)
    args = parser.parse_args()
    train_set, val_set = load_reviews(args.dataset)
    record = {
        "dataset_sha256": sha256_file(args.dataset), "split_sizes": SPLIT_SIZES,
        "train_id_label_sha256": partition_hash(train_set),
        "validation_id_label_sha256": partition_hash(val_set),
    }
    if args.action == "train":
        run_training(args, train_set, val_set, record)
    else:
        verify_run(args, val_set, record)


if __name__ == "__main__":
    main()
