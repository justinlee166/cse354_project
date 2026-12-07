# Spoiler Police

CSE 354 Natural Language Processing: detecting spoilers in reviews of movies
excluded from training. The current completed Google Colab experiment compares
averaged 50-dimensional GloVe + logistic regression with fully fine-tuned
DistilBERT on the same 6,000 training, 1,000 validation, and 1,000 test reviews.

## Files for grading and presentation preparation

| Path | Contents |
|---|---|
| [notebooks/spoiler_police_colab.ipynb](notebooks/spoiler_police_colab.ipynb) | Standalone training and evaluation notebook for the current Colab run |
| [results/colab/](results/colab/) | Current run's exported CSVs, figures, configuration, and verification evidence |
| [results/colab/manual_error_analysis.csv](results/colab/manual_error_analysis.csv) | Human-reviewed worksheet: 40 model/error rows covering 39 unique reviews |
| [results/colab/error_category_counts.csv](results/colab/error_category_counts.csv) | Counts of the human categories across the sampled worksheet rows |
| [results/colab/test_metrics.csv](results/colab/test_metrics.csv) | Original and warning-removed test precision, recall, and F1, overall and on changed inputs |
| [results/colab/validation_metrics.csv](results/colab/validation_metrics.csv) | Validation-selected thresholds and validation scores |
| [results/colab/split_summary.csv](results/colab/split_summary.csv) | Split sizes, movie counts, spoiler rates, and truncation counts |
| [results/colab/experiment.json](results/colab/experiment.json) | Actual run settings, timings, hardware, package versions, and source checksums |
| [results/colab/verification.json](results/colab/verification.json) | Independently recomputed metrics, overlap checks, annotation checks, and file hashes |
| [results/colab/confusion_matrices.png](results/colab/confusion_matrices.png) | Exported confusion matrices |
| [results/colab/cue_removal_f1.png](results/colab/cue_removal_f1.png) | Exported warning-removal comparison |
| [scripts/verify_colab_results.py](scripts/verify_colab_results.py) | Recheck the full saved export without retraining |
| [tests/test_colab_notebook.py](tests/test_colab_notebook.py) | Notebook logic and download fallback checks |
| [src/](src/) and [notebooks/spoiler_police.ipynb](notebooks/spoiler_police.ipynb) | Earlier modular implementation and its notebook; a separate experiment |

The current notebook was run by the project owner in Colab. The repository copy
is the runnable source notebook, with empty outputs. The downloaded results
folder did not include an executed `.ipynb`; this repository does not claim that
its Colab notebook contains the original run's cell outputs. To include those,
download the executed notebook from Colab and replace
`notebooks/spoiler_police_colab.ipynb` before committing. Keep the saved CSVs as
the evidence for the completed run. The report and presentation are prepared
separately by the project team.

## Current experiment and measured results

Movies are split before sampling. Both models use the same original-text prefix
within 128 DistilBERT tokens including special tokens. Cleaning collapses
whitespace for duplicate detection, keeps one consistent duplicate, and removes
conflicting duplicate groups. The export records 573,272 cleaned reviews after
641 duplicate/conflicting rows were removed. Metadata is used for grouping and
analysis, not as model features.

GloVe uses averaged 50-dimensional static embeddings and logistic regression
with C=1, max_iter=1000, and no class weighting. DistilBERT fine-tunes all layers
for one epoch, batch size 16, learning rate 2e-5, on a Tesla T4 with mixed
precision. The seed is 354. Spoiler F1 on validation selects each model's
threshold; the models and thresholds stay fixed during test evaluation and
warning removal.

| Model | Validation threshold | Test precision | Test recall | Test spoiler F1 |
|---|---:|---:|---:|---:|
| GloVe + LR | 0.171533 | 0.2947 | 0.9270 | 0.4472 |
| DistilBERT | 0.244138 | 0.3467 | 0.6642 | 0.4556 |

The test set contains 1,000 reviews from 185 movies, including 274 spoilers.
DistilBERT has slightly higher F1 and fewer false positives (343 versus 608);
GloVe catches more spoilers (254 versus 182). This run has no confidence
intervals or repeated-seed analysis, so the small F1 gap is descriptive.

Warning removal changes 9 test inputs. Both models' scores change on those
inputs, but no predicted classes change; overall and affected-subset F1 stay
unchanged. This small affected subset does not establish that the models are
independent of warning cues.

Of the 1,000 test reviews, 887 are truncated. Full-review labels may describe
spoilers absent from the visible prefix. Human review tagged 8 worksheet rows
as possibly missing spoilers through truncation, 10 as ambiguous/potentially
incorrect labels, and 6 as spoiler-free character or ending discussion. These
are sampled error-row counts, not population estimates or corrected test labels.
One review occurs under both models, explaining 40 rows versus 39 unique reviews.
Original labels and metric files are preserved.

## Run the current notebook

Open `notebooks/spoiler_police_colab.ipynb` in Google Colab, select
**Runtime > Change runtime type > T4 GPU**, and run all cells. The notebook
installs its dependencies, downloads the IMDb dataset and GloVe vectors,
trains both models, evaluates the frozen settings, and exports a results ZIP.
It attempts Hugging Face for GloVe before falling back to Stanford; manual
upload instructions are provided if both downloads fail. Downloads need
several GB of disk space. Hardware and library versions can affect reruns.
The notebook references the original proposal filename, which is not present
in this checkout; its experimental settings are documented here and in the notebook.

The notebook writes to `spoiler_police_colab/results/` in its runtime. To reuse
the human-reviewed annotations when rerunning the worksheet cell with matching
cases, first copy `results/colab/manual_error_analysis.csv` to that runtime's
`spoiler_police_colab/results/manual_error_analysis.csv`. Download the new ZIP
before ending the Colab session. Compare reruns separately before replacing
published results.

The exact observed versions are in `results/colab/experiment.json`. The root
`requirements.txt` and `requirements-notebook.txt` belong to the earlier local
pipeline; the standalone Colab notebook uses its own installation cell.

## Local export and verification

The complete downloaded export was copied into `results/colab/local/` on the
project machine. It contains the review manifest, paired test predictions,
GloVe vectors/classifier, DistilBERT weights/tokenizer, and original result files.
This folder is ignored by Git, as are raw datasets and model weights. The
268 MB transformer checkpoint exceeds GitHub's normal single-file limit.
A fresh clone contains the published evidence above; rerun Colab to regenerate
the full export, or unpack an existing export into `results/colab/local/`.

From the repository root, full export verification uses only the Python standard library:

```powershell
python scripts/verify_colab_results.py
```

It checks the manifest checksum; split sizes and summaries; disjoint movies,
review IDs, normalized reviews and model inputs; test text/labels; saved scores
and predictions; all exported test metrics; and the completed human annotations.
It regenerates `verification.json` and `error_category_counts.csv` without
training or inference. Notebook logic tests can be run in the existing test
environment with:

```powershell
py -3.11 -m pytest -q tests/test_colab_notebook.py
```

## Commit and push manually

Run these commands from the repository root after reviewing the changes:

```powershell
git status --short
git diff --stat
git add README.md PROGRESS.md PROJECT_PLAN.md .gitignore notebooks/spoiler_police_colab.ipynb tests/test_colab_notebook.py scripts/verify_colab_results.py results/colab
git diff --cached --stat
git commit -m "Add completed Colab results and human-reviewed error analysis"
git push
```

Git will exclude `results/colab/local/` automatically. Existing tracked source
and the earlier notebook remain available in GitHub. No commit or push was
performed during preparation.

## Earlier experiment archive

The remaining instructions and metrics describe the earlier 50,000-review,
256-token experiment with TF-IDF, 100-dimensional GloVe, and partial DistilBERT
fine-tuning. They are retained for the existing modules and executed notebook.
**Do not mix these scores, timings, bootstrap intervals, or 46-case worksheet
with the current Colab run above.** References to pending phases below describe
the historical workflow rather than current Colab status.

## Phase 1 from a fresh checkout

The commands use Python 3.12 and were verified on macOS. Allow at least 3 GB of disk space for the archive, source file, environment, and both processed datasets. Run from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

mkdir -p data/raw
curl -fL --retry 2 \
  https://www.kaggle.com/api/v1/datasets/download/rmisra/imdb-spoiler-dataset \
  -o data/raw/imdb-spoiler-dataset.zip
unzip -o data/raw/imdb-spoiler-dataset.zip IMDB_reviews.json -d data/raw
shasum -a 256 data/raw/IMDB_reviews.json
```

The public download worked without Kaggle credentials. If it requires authentication or returns an HTML sign-in page, download the archive from the [Kaggle dataset page](https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset) and extract `IMDB_reviews.json` into `data/raw/`. The review file used here has SHA-256 `895a08ea19472525538f1df6d38500351075f05a6de8849f6c21825b96437ad7`. The source is JSON Lines with `movie_id` and `review_text` strings and an `is_spoiler` Boolean. The separate movie details file is optional. See [Misra's dataset paper](https://arxiv.org/abs/2212.06034) for provenance.

```bash
python -m src.preprocess
python -m src.eda

# Full and 50,000-review datasets use the same movie assignments.
python -m src.split_data --seed 354
python -m src.split_data --seed 354 --sample-size 50000 \
  --output data/processed/model_ready_50k.parquet

python -m src.verify --seed 354
python -m src.verify --seed 354 --sample-size 50000 \
  --dataset data/processed/model_ready_50k.parquet
python -m pytest -q
```

Use `--help` on each module for alternate paths. If offline after acquisition, supply a local copy of the [pinned tokenizer JSON](https://huggingface.co/distilbert/distilbert-base-uncased/blob/12040accade4e8a0f71eabdb258fecc2e7e948be/tokenizer.json) via `--tokenizer-json` on the preprocessing and verification commands. Only the tokenizer is needed in Phase 1.

## Data decisions

- Cleaning rejects malformed records, invalid IMDb movie IDs, missing or empty text, and nonbinary labels. Boolean and integer 0/1 labels are accepted. The cleaning report records one removal reason per row in validation order. The raw EDA counts field issues independently.
- The pipeline matches duplicate reviews after collapsing whitespace. If all labels agree, it retains the first source row globally. If labels disagree, it drops every row in that text group. The SHA-256 of normalized text is the stable `review_id` and can be reconstructed independently of the seed and sampling.
- `original_text` preserves the source text. `model_text` collapses whitespace and uses offsets from the pinned DistilBERT tokenizer to keep the longest whole-word or punctuation prefix at the cutoff. The budget allows for two special tokens within 256 total. Case, punctuation, negation, and warning phrases present in the retained prefix stay in the shared text.
- A seeded search tries 512 orders of groups and scores how closely the resulting total and per-class review shares match 80% train, 10% validation, and 10% test. Each movie has a single split. Movies sharing an identical `model_text` are linked into the same group so truncation cannot create exact input overlap across splits.
- Smaller datasets sample reviews without replacement within the already assigned split and class groups. Quotas preserve review shares and label balance as far as integer counts allow. At least one review is selected per split. Movie coverage can decrease with sampling. The source checksum, Python dependencies, tokenizer revision, seed, sample size, and saved row IDs make selection reproducible.

## Outputs and use

| Path | Contents |
|---|---|
| `src/preprocess.py` and `src/model_text.py` | Cleaning, stable IDs, and common model inputs |
| `src/split_data.py` | Movie grouping, seeded splitting, and sampling |
| `src/eda.py` | Raw review statistics, CSV tables, and plots |
| `src/verify.py` and `tests/` | Dataset verification and regression tests |
| `data/processed/clean_reviews.parquet` | Cleaned reviews with common text and no split column yet |
| `data/processed/model_ready{,_50k}.parquet` | Saved datasets with `review_id`, `movie_id`, `label`, `original_text`, `model_text`, and `split` |
| `data/processed/*.json` | Cleaning, split and sampling, truncation, and verification reports |
| `results/eda/` | Summary JSON, four CSV tables, and five PNG figures |
| `notebooks/` | Space for later exploratory notebooks |

Use the same saved dataset for all three models. Read `model_text` as the only feature source and `label` as the target. The remaining columns support identity, analysis, and partitioning. Fit all learned preprocessing and model parameters on the training split, tune on validation, and use test only for the final locked evaluation. The raw warning counts use case-insensitive phrase matches as heuristics for Phase 4. See [PROGRESS.md](PROGRESS.md) for the recorded run and [PROJECT_PLAN.md](PROJECT_PLAN.md) for later phases.

## Phase 2 traditional baselines

Use the existing `data/processed/model_ready_50k.parquet` from Phase 1 and the same Python environment. The run used the 100-dimensional, uncased vectors from the Stanford GloVe 6B release trained on Wikipedia 2014 and Gigaword 5. The download below uses the Stanford NLP repository on Hugging Face at a fixed revision. [Stanford GloVe release](https://github.com/stanfordnlp/GloVe) · [GloVe paper](https://aclanthology.org/D14-1162/)

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/raw
curl -fL --retry 2 \
  https://huggingface.co/stanfordnlp/glove/resolve/1db2080b2d94def6e5b0386a523102f9d8849e9d/glove.6B.zip \
  -o data/raw/glove.6B.zip
unzip -jo data/raw/glove.6B.zip glove.6B.100d.txt -d data/raw
shasum -a 256 data/raw/glove.6B.100d.txt data/processed/model_ready_50k.parquet
```

The GloVe text file SHA-256 is `be4367dd257eb945217234f16307c5c74236b648a222cc0b4ffd0dda6a3350b6`. The recorded dataset SHA-256 is `5e3d9f299efd762b67017c7507b386ce36fd9a6cd3f99e68231515c08795c58a`. Byte checksums identify the exact files used for the recorded run. Each experiment also records ordered review-ID and label hashes for train and validation.

```bash
# Train all three baselines.
python -m src.traditional train --model all

# Run a single baseline when iterating.
# python -m src.traditional train --model majority
# python -m src.traditional train --model tfidf
# python -m src.traditional train --model glove

# Reload the models, score validation, and verify the saved results.
python -m src.traditional evaluate --model all
python -m pytest -q
```

The 40,004 training rows and 4,999 validation rows come directly from the frozen file. The 4,997 test rows remain reserved for Phase 4. Training and validation use `model_text` as the sole text input. Use `--output` to reproduce into a different directory and `--glove` for a different local copy of the same embedding file.

Both logistic-regression searches use L2-regularized LBFGS at seed 354. TF-IDF fits its vocabulary and IDF once on train using unigrams and bigrams, a 50,000-feature cap, minimum document frequency 2, and sublinear term frequency. Each feature representation tries six configurations using C of 0.1, 1, or 10 and either unweighted or balanced training classes. The winner maximizes spoiler F1 at 0.5 on validation, with ties resolved by the first grid configuration in the saved search order.

After configuration selection, each model sweeps thresholds on validation, predicts spoiler when probability is at least the threshold, and saves the F1-maximizing cutoff. Ties favor a cutoff closest to 0.5, then the larger cutoff. The threshold-adjusted validation scores were optimized on the same validation set. Results at the frozen settings will be measured on test in Phase 4. The majority reference predicts the training majority at 0.5. Its all-zero scores also admit a threshold of zero that predicts spoiler for every review, which appears in the threshold-sweep row as a diagnostic. Average precision summarizes the precision-recall curve from the probabilities and stays constant across threshold rows. [scikit-learn metrics documentation](https://scikit-learn.org/1.7/modules/model_evaluation.html)

GloVe tokenization lowercases words and normalizes curly apostrophes. It retains standalone negations such as `not` and splits negative contractions into a base word and `n't`. The mean includes repeated occurrences of recognized tokens. Unrecognized words are skipped, and reviews with no recognized words get a zero vector. Coverage reports count unique token types as well as token occurrences for each split. Averaging static embeddings keeps semantic associations. The mean discards order and negation scope. For example, “good, not great” and “great, not good” yield the same mean, even though the meaning differs. Word bigrams in the TF-IDF baseline retain some local ordering.

Each model directory under `results/traditional/` contains the fitted `model.joblib`, validation predictions keyed by review ID, metrics CSV, confusion matrices, and `experiment.json` with timings and the selected cutoff. Both LR directories also contain all six search results. The TF-IDF directory contains the 20 strongest coefficients in each direction. The GloVe directory records the feature-generation configuration, the embedding checksum, and coverage. To use the GloVe classifier after reloading, generate review vectors with `src.glove_features` and the recorded source embeddings. The `evaluate` command demonstrates reload for all models. Training times distinguish the selected fit from feature generation and search. Inference includes feature generation on the entire validation batch and uses one compute thread. GloVe embedding load is timed separately.

The recorded Apple M4 run emitted NumPy Accelerate `matmul` warnings. The fitted coefficients and validation scores were finite, an independent calculation reproduced GloVe inference, and a second training run with the OpenBLAS build of the same NumPy version matched the validation confusion counts and F1. [NumPy M4 issue](https://github.com/numpy/numpy/issues/28687)

## Phase 3 DistilBERT

Phase 3 uses the existing Phase 1 Parquet dataset and the same train and validation manifest as the traditional baselines. It uses the original pretrained DistilBERT weights and the tokenizer revision already pinned for Phase 1. Batches group similar lengths to reduce padding. The script rejects overlength inputs so it can use the saved review text without a second truncation. [DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased)

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.distilbert train --device mps --precision bfloat16
python -m src.distilbert verify --device mps
python -m pytest -q
```

The recorded run fine-tunes the final transformer block and the classification head in one pass through all training reviews. It uses batch size 32, AdamW with a peak learning rate of 3e-5, training-class-weighted cross entropy, and seed 354. It checks validation halfway through and at the end of the epoch. The best spoiler F1 at 0.5 selects the checkpoint, with the earliest step breaking ties. The chosen checkpoint then gets a separate F1-maximizing cutoff on validation. Test evaluation is scheduled for Phase 4. Use `--device auto` for automatic device selection or `--device cpu` for a slower CPU run. Omit `--precision bfloat16` to train in FP32. Hardware or precision changes can affect the reproduced scores.

Under `results/distilbert/`, the notebook reads `experiment.json`, `training_history.csv`, `validation_metrics.csv`, and `verification.json`. The same directory holds local review-ID keyed `validation_predictions.csv`, `training_history.png`, and `validation_confusion_matrices.png`. The selected weights are saved locally at `checkpoints/distilbert/best.safetensors`. The aggregate JSON and CSV files are part of the GitHub submission. Regenerate the local artifacts from the commands above when starting from a fresh clone.

The main notebook is [notebooks/spoiler_police.ipynb](notebooks/spoiler_police.ipynb). Install its kernel and execution dependencies with `python -m pip install -r requirements-notebook.txt`. It can read the committed aggregate results from a fresh clone. The executed notebook now includes the verification, error analysis, and held-out results described below.

## Final held-out evaluation

The test split has 4,997 reviews from 164 movies absent from training and validation. Every model uses the frozen Phase 1 review IDs, labels, and 256-token shared prefix. The final evaluator loads the existing models and full-precision validation cutoffs. DistilBERT’s one-epoch partial fine-tuning updated the final transformer block and classification head. Training choices were made on validation. The majority baseline classifies every review as non-spoiler.

| Model | Cutoff | Accuracy | Spoiler precision | Spoiler recall | Spoiler F1 | Macro F1 | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | 0.5000 fixed | 0.7366 | 0.0000 | 0.0000 | 0.0000 | 0.4242 | 0.2634 |
| TF-IDF + LR | 0.5000 default | 0.6718 | 0.4212 | 0.6581 | 0.5136 | 0.6330 | 0.4952 |
| TF-IDF + LR | 0.4941 selected | 0.6632 | 0.4152 | 0.6831 | 0.5165 | 0.6291 | 0.4952 |
| GloVe + LR | 0.5000 default | 0.6400 | 0.3927 | 0.6717 | 0.4957 | 0.6079 | 0.4328 |
| GloVe + LR | 0.4550 selected | 0.5862 | 0.3631 | 0.7576 | 0.4909 | 0.5711 | 0.4328 |
| DistilBERT | 0.5000 default | 0.6974 | 0.4516 | 0.6945 | 0.5473 | 0.6600 | 0.5853 |
| DistilBERT | 0.5008 selected | 0.6982 | 0.4525 | 0.6945 | **0.5480** | 0.6607 | 0.5853 |

DistilBERT led spoiler F1 and AP. At validation-selected cutoffs, the paired difference in F1 between DistilBERT and TF-IDF was 0.0314, with an unadjusted 95% movie-bootstrap interval of [0.0187, 0.0459]. All pairs use the same 1,000 resampled movie sets at seed 354. The intervals describe this benchmark and training run.

Case-insensitive warning removal covers the original five positive patterns and the negative cues `no spoilers`, `non-spoiler`, and `spoiler-free`. It preserves all non-matching review content and the labels. Of the 4,997 test reviews, 62 changed (46 spoilers). There were no empty reviews after removal. An empty review would use an empty TF-IDF input, the zero GloVe average, or the DistilBERT special-token pair. On the affected subset, spoiler F1 fell from 0.8367 to 0.7556 for TF-IDF, 0.8283 to 0.8163 for GloVe, and 0.8598 to 0.8211 for DistilBERT. Aggregate changes were smaller. The affected subset is small, spoiler-heavy, and contains a mix of positive and negative cues.

The truncated subset has a 36.50% spoiler rate, compared with 17.41% in the subset that fits the token budget. The truncation table is descriptive. Original labels apply to the full review, and error worksheet tags are automated suggestions for 46 sampled cases. Treat cue-label contradictions as candidates for review.

### Reproduce and inspect

**Standard notebook mode** uses the committed aggregate JSON, CSV, and figures. After cloning and activating the Python 3.12 environment, run:

```bash
python -m pip install -r requirements.txt -r requirements-notebook.txt
jupyter execute --timeout=60 --inplace notebooks/spoiler_police.ipynb
```

**Full local reproduction** requires the frozen Parquet file, saved Phase 2 models and validation artifacts, GloVe text file, and saved Phase 3 checkpoint from the earlier instructions. On the project machine, reuse the existing local artifacts. For a fresh checkout, use the Phase 1 acquisition commands and the pinned Phase 2 and 3 training commands to recreate these files. Hardware-dependent reruns can change trained weights and scores. The final evaluation checks the model, dataset, and threshold provenance recorded alongside the local artifacts. Run on the recorded Apple M4 setup with:

```bash
python -m src.final_eval --device mps
python -m src.final_report
python -m pytest -q
```

To rerun inference from the notebook, start Jupyter with `SPOILER_NOTEBOOK_MODE=full SPOILER_DEVICE=mps` and run all cells. For a headless run:

```bash
SPOILER_NOTEBOOK_MODE=full SPOILER_DEVICE=mps jupyter execute --timeout=300 notebooks/spoiler_police.ipynb
```

Full mode keeps its files under `results/final/local/notebook_reproduction/`. The default CLI stores paired scores, the frozen test manifest, and the error worksheet under `results/final/local/`. This directory is ignored by Git. Annotate the `human_category` and `human_notes` fields in `error_worksheet.csv` and update `annotation_status` after reviewing a case. The report command preserves annotations for matching review IDs. The notebook saves aggregate outputs only.

[Dataset paper](https://arxiv.org/abs/2212.06034) · [GloVe paper](https://aclanthology.org/D14-1162/) · [DistilBERT paper](https://arxiv.org/abs/1910.01108)
