# Spoiler Police

CSE 354 Natural Language Processing. How well can classifiers detect spoilers in reviews of movies they have never seen during training?

The original project code was developed in the [Spoiler Police GitHub repository](https://github.com/justinlee166/cse354_project). The classifiers take review text directly and use no prompts.

The proposed December 11 submission centers on the frozen **50,000-review benchmark**. The movie-disjoint splits contain 40,004 training, 4,999 validation, and 4,997 test reviews. We compare a majority baseline, TF-IDF, averaged 100d GloVe vectors, and one epoch of partial DistilBERT fine-tuning.

## Start here

| Task | Where to start |
|---|---|
| Walk through the primary results | [Executed notebook](notebooks/spoiler_police.ipynb) and [five-minute TA walkthrough](#five-minute-ta-walkthrough) |
| Find numbers and figures for the report | [Held-out results and figures](results/final/) |
| Trace a result to the code | [Primary pipeline map](#primary-pipeline) |
| Train the supplemental experiment in Colab | [Hou Wai Yip’s standalone notebook](notebooks/spoiler_police_colab.ipynb) and [its run settings](#supplemental-colab-experiment) |

## Five-minute TA walkthrough

Open the [primary notebook](notebooks/spoiler_police.ipynb) in standard mode. Run setup before showing the live demo.

| Time | In the notebook |
|---|---|
| 0:00–0:35 | Ask how well the classifiers detect spoilers for movies excluded from training. |
| 0:35–1:20 | Show the movie-disjoint split and the shared 256-token input limit. |
| 1:20–2:15 | Explain the baseline and three learned models. Show how validation selected the scoring thresholds. |
| 2:15–3:20 | Show the held-out F1 table and precision-recall curves. Explain the movie-level bootstrap comparison. |
| 3:20–4:20 | Show the 62 affected reviews in the warning phrase ablation. Edit a review and run **Live demo on one review**. |
| 4:20–5:00 | Explain how to reproduce the results and how truncation limits what the models can see. |

## Primary pipeline

The [primary notebook](notebooks/spoiler_police.ipynb) opens with the walkthrough and live demo. Its **Implementation appendix** contains editable cells for data preparation, training, evaluation, analysis, and tests. The setup cell loads those cells into a temporary directory for use by the notebook. Hou Wai Yip’s [Colab notebook](notebooks/spoiler_police_colab.ipynb) runs its separate benchmark independently.

| Appendix section | Functions in `notebooks/spoiler_police.ipynb` | What the code does |
|---|---|---|
| Data cleaning and validation | `clean_reviews`, `model_prefixes`, `assign_movies`, `sample_reviews` | Removes duplicates, makes the shared 256-token prefix, and creates movie-disjoint splits. |
| Feature extraction and model training | `average_reviews`, `train_model`, `select_threshold`, `build_model`, `train` | Trains the traditional models, selects validation thresholds, and partially fine-tunes DistilBERT. |
| Held-out evaluation and analysis | `load_frozen`, `remove_cues`, `run_inference`, `model_tables`, `bootstrap_f1`, `worksheet`, `make_figures` | Scores original and warning-removed reviews and generates tables, intervals, the review worksheet, and figures. |

Run the primary notebook’s setup cell in standard mode first. Add a code cell for the commands below that use `run_project_module` or `run_project_tests`. The walkthrough itself reads saved metrics. It does not train models when you run the notebook.

## Phase 1 from a fresh checkout

The commands use Python 3.12 and were verified on macOS. The main dependencies are scikit-learn 1.7.2, PyTorch 2.9.1, and Transformers 4.55.4. The full versions are pinned in [requirements.txt](requirements.txt) and [requirements-notebook.txt](requirements-notebook.txt). Allow at least 3 GB of disk space for the archive, source file, environment, and both processed datasets. Run from the repository root.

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

```python
run_project_module("src.preprocess")
run_project_module("src.eda")
run_project_module("src.split_data", "--seed", "354")
run_project_module(
    "src.split_data", "--seed", "354", "--sample-size", "50000",
    "--output", "data/processed/model_ready_50k.parquet",
)
run_project_module("src.verify", "--seed", "354")
run_project_module(
    "src.verify", "--seed", "354", "--sample-size", "50000",
    "--dataset", "data/processed/model_ready_50k.parquet",
)
run_project_tests()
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
| `data/processed/clean_reviews.parquet` | Cleaned reviews with common text and no split column yet |
| `data/processed/model_ready{,_50k}.parquet` | Saved datasets with `review_id`, `movie_id`, `label`, `original_text`, `model_text`, and `split` |
| `data/processed/*.json` | Cleaning, split and sampling, truncation, and verification reports |
| `results/eda/` | Summary JSON, four CSV tables, and five PNG figures |
| `notebooks/` | Primary executed walkthrough and supplemental Colab notebook |

Use the same saved dataset for all three models. Read `model_text` as the only feature source and `label` as the target. The remaining columns support identity, analysis, and partitioning. Fit all learned preprocessing and model parameters on the training split, tune on validation, and use test only for the final locked evaluation. The raw warning counts use case-insensitive phrase matches as heuristics for Phase 4. [Saved exploratory results](results/eda/)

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

```python
run_project_module("src.traditional", "train", "--model", "all")
run_project_module("src.traditional", "evaluate", "--model", "all")
run_project_tests()
```

Use `majority`, `tfidf`, or `glove` in place of `all` to run one model.

The 40,004 training rows and 4,999 validation rows come directly from the frozen file. Phase 4 evaluates the 4,997 test rows after selection. Training and validation use `model_text` as the sole text input. Use `--output` to reproduce into a different directory and `--glove` for a different local copy of the same embedding file.

Both logistic-regression searches use L2-regularized LBFGS at seed 354. TF-IDF fits its vocabulary and IDF once on train using unigrams and bigrams, a 50,000-feature cap, minimum document frequency 2, and sublinear term frequency. Each feature representation tries six configurations using C of 0.1, 1, or 10 and either unweighted or balanced training classes. The winner maximizes spoiler F1 at 0.5 on validation, with ties resolved by the first grid configuration in the saved search order.

After configuration selection, each model sweeps thresholds on validation, predicts spoiler when probability is at least the threshold, and saves the F1-maximizing cutoff. Ties favor a cutoff closest to 0.5, then the larger cutoff. The threshold-adjusted validation scores were optimized on the same validation set. Phase 4 evaluates the frozen settings on test. The majority reference predicts the training majority at 0.5. Its all-zero scores also admit a threshold of zero that predicts spoiler for every review, which appears in the threshold-sweep row as a diagnostic. Average precision summarizes the precision-recall curve from the probabilities and stays constant across threshold rows. [scikit-learn metrics documentation](https://scikit-learn.org/1.7/modules/model_evaluation.html)

GloVe tokenization lowercases words and normalizes curly apostrophes. It retains standalone negations such as `not` and splits negative contractions into a base word and `n't`. The mean includes repeated occurrences of recognized tokens. Unrecognized words are skipped, and reviews with no recognized words get a zero vector. Coverage reports count unique token types as well as token occurrences for each split. Averaging static embeddings keeps semantic associations. The mean discards order and negation scope. For example, “good, not great” and “great, not good” yield the same mean, even though the meaning differs. Word bigrams in the TF-IDF baseline retain some local ordering.

Each model directory under `results/traditional/` contains the fitted `model.joblib`, validation predictions keyed by review ID, metrics CSV, confusion matrices, and `experiment.json` with timings and the selected cutoff. Both LR directories also contain all six search results. The TF-IDF directory contains the 20 strongest coefficients in each direction. The GloVe directory records the feature-generation configuration, the embedding checksum, and coverage. To use the GloVe classifier after reloading, generate review vectors with `src.glove_features` and the recorded source embeddings. The `evaluate` command demonstrates reload for all models. Training times distinguish the selected fit from feature generation and search. Inference includes feature generation on the entire validation batch and uses one compute thread. GloVe embedding load is timed separately.

The recorded Apple M4 run emitted NumPy Accelerate `matmul` warnings. The fitted coefficients and validation scores were finite, an independent calculation reproduced GloVe inference, and a second training run with the OpenBLAS build of the same NumPy version matched the validation confusion counts and F1. [NumPy M4 issue](https://github.com/numpy/numpy/issues/28687)

## Phase 3 DistilBERT

Phase 3 uses the existing Phase 1 Parquet dataset and the same train and validation manifest as the traditional baselines. It uses the original pretrained DistilBERT weights and the tokenizer revision already pinned for Phase 1. Batches group similar lengths to reduce padding. The script rejects overlength inputs so it can use the saved review text without a second truncation. [DistilBERT model card](https://huggingface.co/distilbert/distilbert-base-uncased)

```python
run_project_module("src.distilbert", "train", "--device", "mps", "--precision", "bfloat16")
run_project_module("src.distilbert", "verify", "--device", "mps")
run_project_tests()
```

The recorded run fine-tunes the final transformer block and the classification head in one pass through all training reviews. It uses batch size 32, AdamW with a peak learning rate of 3e-5, training-class-weighted cross entropy, and seed 354. It checks validation halfway through and at the end of the epoch. The best spoiler F1 at 0.5 selects the checkpoint, with the earliest step breaking ties. The chosen checkpoint then gets a separate F1-maximizing cutoff on validation. Phase 4 evaluates the selected checkpoint on test. Use `--device auto` for automatic device selection or `--device cpu` for a slower CPU run. Omit `--precision bfloat16` to train in FP32. Hardware or precision changes can affect the reproduced scores.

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

**Full local reproduction** requires the frozen Parquet file, saved Phase 2 models and validation artifacts, GloVe text file, and saved Phase 3 checkpoint. The fitted models are stored on the project machine at `results/traditional/{majority,tfidf,glove}/model.joblib` and `checkpoints/distilbert/best.safetensors`. GitHub contains the code and aggregate results. For a fresh checkout, use the Phase 1 acquisition commands and the pinned Phase 2 and 3 training commands to recreate the local files. Hardware-dependent reruns can change trained weights and scores. The final evaluation checks the model, dataset, and threshold provenance recorded alongside the local artifacts. Run on the recorded Apple M4 setup with:

```python
run_project_module("src.final_eval", "--device", "mps")
run_project_module("src.final_report")
run_project_tests()
```

To rerun inference from the notebook, start Jupyter with `SPOILER_NOTEBOOK_MODE=full SPOILER_DEVICE=mps` and run all cells. For a headless run:

```bash
SPOILER_NOTEBOOK_MODE=full SPOILER_DEVICE=mps jupyter execute --timeout=300 notebooks/spoiler_police.ipynb
```

Full mode keeps its files under `results/final/local/notebook_reproduction/`. The default CLI stores paired scores, the frozen test manifest, and the error worksheet under `results/final/local/`. This directory is ignored by Git. Annotate the `human_category` and `human_notes` fields in `error_worksheet.csv` and update `annotation_status` after reviewing a case. The report command preserves annotations for matching review IDs. The notebook saves aggregate outputs only.

[Dataset paper](https://arxiv.org/abs/2212.06034) · [GloVe paper](https://aclanthology.org/D14-1162/) · [DistilBERT paper](https://arxiv.org/abs/1910.01108)


## Supplemental Colab experiment

Hou Wai Yip added the [standalone source notebook](notebooks/spoiler_police_colab.ipynb), [aggregate export and figures](results/colab/), export verifier, and notebook tests. The verifier and tests are preserved in the primary notebook’s appendix. The notebook copy has empty cell outputs. Its saved CSVs and figures document the reported Colab run.

The Colab notebook uses `shared_prefix` and `sample_partition` to prepare the split inputs, `glove_features` and `bert_scores` for feature generation and scoring, and `best_threshold`, `score_metrics`, and `remove_cues` for evaluation.

| Setting | Primary benchmark | Supplemental Colab |
|---|---|---|
| Reviews | 50,000 | 8,000 |
| Train / validation / test | 40,004 / 4,999 / 4,997 | 6,000 / 1,000 / 1,000 |
| Test movies | 164 | 185 |
| Shared token limit, including special tokens | 256 | 128 |
| GloVe embedding dimension | 100 | 50 |
| DistilBERT updates in one epoch | Final transformer block and classification head | All layers and classification head |
| Other models | TF-IDF + LR and fixed majority | GloVe + LR and DistilBERT only |

On the Colab test split, the exported F1 is 0.4472 for GloVe and 0.4556 for DistilBERT at their own validation-selected thresholds. The export reports nine inputs changed and zero prediction flips after cue removal. These results are descriptive for the supplemental split. Each run has its own review assignments, preprocessing, checkpoints, cutoffs, and warning rule. Keep the tables and interpretations within their respective experiments. [Colab test metrics](results/colab/test_metrics.csv) · [Colab settings](results/colab/experiment.json)

For the delivered results, use the tracked Colab aggregate files. A new Colab run requires a GPU and the notebook's dependency and download cells. To verify an existing full export without running inference, place its manifest, test predictions, and completed worksheet under the ignored `results/colab/local/` directory, then run `run_project_module("scripts.verify_colab_results")` from the primary notebook. This optional verifier regenerates aggregate verification and category counts. The full export was unavailable on the consolidation machine. [Saved Colab verification](results/colab/verification.json)

### Review text and annotation handling

Kaggle's dataset metadata lists CC BY 4.0. The license grants rights the licensor has authority to grant, and the available sources do not establish permission for individual IMDb review text. This submission uses aggregate annotation counts and category summaries. The byte-for-byte Colab worksheet copy is retained at ignored `results/colab/local/manual_error_analysis.csv`. Its 40 annotated model/error rows represent 39 reviews. The submitted summaries retain the teammate's categories, including 10 ambiguous or potentially incorrect label cases and eight possible truncation cases. These are sampled counts. [Kaggle dataset](https://www.kaggle.com/datasets/rmisra/imdb-spoiler-dataset) · [Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/rmisra/imdb-spoiler-dataset) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/legalcode.en) · [Category counts](results/colab/error_category_counts.csv)

The primary review worksheet is `results/final/local/error_worksheet.csv`. Its 46 unique cases and automated suggestions are ready for manual annotation. Read the retained prefix before the full review. Record the category in `human_category` and your evidence in `human_notes`, then update `annotation_status`. Keep review text and notes local.
