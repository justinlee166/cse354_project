# Spoiler Police progress

## Notebook consolidation, December 10, 2026

- Moved the primary benchmark implementation, verification helpers, and tests into the editable appendix of `notebooks/spoiler_police.ipynb`. The setup cell loads them from temporary files. Earlier entries below refer to their original repository paths.
- Preserved Hou Wai Yip’s `notebooks/spoiler_police_colab.ipynb` and both sets of saved results.

## Submission consolidation, December 7, 2026

- Set the frozen 50,000-review benchmark as the proposed primary submission. Its executed notebook, report outline, and TA script use the original movie groups, shared 256-token prefix, saved checkpoints, and frozen validation cutoffs.
- Preserved Hou Wai Yip’s 8,000-review Colab notebook, results, and tests. The supplemental run uses separate partitions, a 128-token limit, 50d GloVe, and full one-epoch DistilBERT fine-tuning.
- Retained the 40-row Colab worksheet byte-for-byte from Git in the ignored local export directory. The submission retains aggregate category counts. The published count file matches the originally recorded hash after CRLF normalization. The worksheet copy has a different digest from the original export attestation, and the full Colab export is unavailable for reconciliation on this machine. Both digests are recorded in `results/colab/verification.json`.
- Checked the 46-case primary worksheet against its saved predictions. All human annotation fields remain pending. The TA script gives reviewers the steps for recording judgments.
- All 28 tests passed and the primary notebook executed in a clean kernel. I recomputed the primary metrics and bootstrap from saved predictions, checked frozen cutoff and checkpoint hashes, and reproduced all four final figures and five raw EDA figures pixel-for-pixel. The supplemental aggregate hashes, confusion-matrix counts, metric arithmetic, cutoffs, and annotation totals matched the committed evidence. Full Colab inference and row-level export verification remain outside this check.

## Supplemental Colab export integrated by Hou Wai Yip, December 7, 2026

- Imported the project owner's completed Colab export from Downloads into
  `results/colab/local/`, preserving the original files and model artifacts.
  Published the four supplied CSVs, experiment metadata and two figures under
  `results/colab/`; retained large model/data files in the ignored local folder.
- This supplemental experiment uses 6,000/1,000/1,000 reviews, 128 tokens, GloVe 50d
  with LR and one epoch of full DistilBERT fine-tuning on a Tesla T4. Test spoiler
  F1 is 0.447183 for GloVe and 0.455569 for DistilBERT. Nine test inputs change
  after cue removal, with zero prediction flips and unchanged F1 for both models.
- Confirmed all 40 human annotation rows (39 unique reviews) are complete and
  match saved test text, original labels and model errors. Generated category
  counts; sampled row counts are not population error rates.
- Added `scripts/verify_colab_results.py`: verified the manifest checksum, split
  sizes/summaries, no movie/review/normalized-text/model-input overlap, test
  alignment, score-based classes, exported test metrics and reviewed cases.
  Saved the checks and published-file hashes in `results/colab/verification.json`.
  This checks saved artifacts; it does not rerun inference or training.
- Updated README paths, measured results, limitations, reproduction and manual
  Git instructions. Described the Colab run separately from the 50,000-review benchmark. The available Colab notebook is source-only, with empty outputs; no
  executed Colab notebook was present in the supplied export.
- The team will create the report and presentation. Hou Wai Yip published the Colab implementation and export in commit `15a4413`.
- Validation: all 10 Colab notebook tests passed. `git diff --check` passed;
  README file links resolve; every imported file matches the downloaded original
  byte-for-byte; Git excludes the local full export and includes the published
  CSVs, figures, metadata and verification evidence.


## Proposal-aligned Colab implementation, December 6, 2026

Download fix: after a Colab run could not route to `nlp.stanford.edu`, changed
the GloVe cell to try the pinned `stanfordnlp/glove` archive on Hugging Face
first, then Stanford. Invalid archives are removed before fallback. If both
sources fail, the error explains where to upload the extracted 50-dimensional
file. All 10 notebook checks passed, including simulated connection failures,
invalid archive responses, and failure of both sources. The full archive
download and training have not been rerun locally.

Added `notebooks/spoiler_police_colab.ipynb` as a standalone implementation of
the proposal at `../spoiler-police-proposal.md` relative to the workspace root.
The earlier notebook and experiments below are preserved and use different settings.

The new notebook downloads and cleans the IMDb reviews, splits movies before
sampling exactly 6,000/1,000/1,000 reviews, and creates one shared original-text
prefix within 128 DistilBERT tokens including special tokens. It compares
50-dimensional averaged GloVe with one logistic regression fit against one epoch
of full DistilBERT fine-tuning at batch size 16 and learning rate 2e-5. A small
feature and forward/backward smoke test runs before training. Validation selects
the F1 thresholds; final test evaluation and case-insensitive cue removal use
frozen models and thresholds. Unchanged cue-removal inputs reuse original scores;
cue-removal inference timings therefore cover only changed reviews. The notebook
saves confusion matrices, paired predictions, metrics, training times, provenance,
models, and a worksheet with up to 10 false positives and 10 false negatives per
model. Human annotation fields are left for manual review and preserved on reruns.

Local validation: `py -3.11 -m pytest -q tests/test_colab_notebook.py` passed
all seven tests. These compile every Python cell and check sampling, a synthetic
8,000-review split with no overlapping movies or texts, tokenizer wordpiece
boundaries, GloVe averaging and unknown tokens, threshold maximization, and
positive/negative cue removal. The checks use notebook code directly and require
no downloads or GPU. The notebook has not been trained or executed end to end;
no new benchmark scores or runtime claims are reported. Full execution requires
the Colab dependencies, downloads, and GPU. Manual error analysis remains pending.

## Phase 1 run on December 4, 2026

- Cloned the empty GitHub repository and set up the Python package, reproducibility documentation, tests, and ignored data and results directories.
- Downloaded the public Kaggle release without credentials. Inspected `IMDB_reviews.json` as JSON Lines. The source SHA-256 is `895a08ea19472525538f1df6d38500351075f05a6de8849f6c21825b96437ad7`. The separate movie details file was outside the model pipeline.
- Used Python 3.12.12, the versions pinned in `requirements.txt`, and the DistilBERT tokenizer at revision `12040accade4e8a0f71eabdb258fecc2e7e948be`.
- Retained the first source row for duplicate normalized text with consistent labels. Removed every member of conflicting text groups so labels were never resolved by guesswork. Used the normalized text hash as the stable ID and kept original text for analysis.
- Built a common prefix at a whole pre-tokenized unit boundary. In the initial full-data split, four identical prefixes from distinct original reviews crossed splits. Linked movies that share an identical prefix before splitting. In the recorded run this linked 14 movies to other movies' groups while retaining all cleaned reviews.
- Assigned movie groups once at seed 354. Sampled exact split and class quotas from those assignments. The sample covers 1,561 of 1,572 cleaned movies.

## Observed dataset statistics

| Measure | Observed |
|---|---:|
| Raw reviews | 573,913 |
| Unique raw IMDb movie IDs | 1,572 |
| Raw non-spoilers | 422,989 (73.70%) |
| Raw spoilers | 150,924 (26.30%) |
| Missing or invalid required fields and malformed records | 0 |
| Repeated exact text rows beyond the first | 528 |
| Repeated whitespace-normalized text rows beyond the first | 556 |
| Rows removed as repeated consistent text | 427 |
| Rows removed for label conflicts across 85 text groups | 214 |
| Cleaned reviews | 573,272 |
| Median raw review length | 189 whitespace-delimited words |
| Median reviews per movie | 326 |
| Median per-movie spoiler prevalence | 24.37% |
| Raw reviews matching at least one listed warning phrase | 6,954 (1.21%) |

The 556 repeated normalized rows count occurrences beyond the first in every text group. Cleaning also removes the first row in each of the 85 conflicting groups, for 641 total removals.

## Saved split assignments

| Dataset | Split | Reviews | Movies | Spoiler rate |
|---|---|---:|---:|---:|
| Full | Train | 458,670 | 1,253 | 26.30% |
| Full | Validation | 57,312 | 154 | 26.28% |
| Full | Test | 57,290 | 165 | 26.34% |
| 50,000 | Train | 40,004 | 1,244 | 26.30% |
| 50,000 | Validation | 4,999 | 153 | 26.29% |
| 50,000 | Test | 4,997 | 164 | 26.34% |

Truncation affected 266,206 full-data reviews (46.44%) and 23,218 sampled reviews (46.44%). The full spoiler rate is 26.30% before sampling and stays at 26.30% after sampling.

## Artifacts and verification

- `data/processed/clean_reviews.parquet` and `clean_reviews.json` contain cleaned reviews and preprocessing counts.
- `data/processed/model_ready.parquet` and `model_ready_50k.parquet` contain the model inputs and saved split column. The matching JSON reports record sampling, class balance, movie coverage, and truncation. The `.verification.json` files record checks against freshly rebuilt assignments.
- `results/eda/` contains `summary.json` and CSVs for class distribution, review lengths, movies, and warning phrases. The five checked PNGs show class distribution, review length, reviews per movie, spoiler prevalence, and warning matches.
- Both Parquet datasets reloaded and reproduced their saved assignments from seed 354. All labels were binary, all texts were nonempty, and each review was in one split. No movie, duplicate normalized review, or identical model input crossed splits. Re-tokenization observed a maximum of 256 tokens including special tokens in both datasets. All 50,000 sampled review IDs retained their full-dataset split.
- Six focused tests passed. `pip check` found no broken requirements. Git ignores the raw downloads, generated reports and data, and the local virtual environment.

## Next step

Phase 1 is complete locally. The source changes are in the working tree.

Start Phase 2 with `data/processed/model_ready_50k.parquet` as the shared experimental dataset. Use only `model_text` for features and fit TF-IDF and the logistic regression baselines on the training split. Select settings on validation. Use the same review IDs and split assignments for DistilBERT in Phase 3.

## Phase 2 run on December 4, 2026

Trained the three baselines with seed 354 on the frozen 50,000-review Phase 1 Parquet file. The file SHA-256 was `5e3d9f299efd762b67017c7507b386ce36fd9a6cd3f99e68231515c08795c58a`. All models shared exactly 40,004 training and 4,999 validation review IDs and labels. The 4,997 test rows are reserved for Phase 4. The feature source was the existing `model_text`.

### Validation metrics

Spoiler precision, recall, and F1 use label 1 as positive. Hyperparameters were selected using spoiler F1 at threshold 0.5. The threshold sweep used the same validation examples after hyperparameter selection. Its scores reflect the tuning procedure. AP is average precision from the scores and stays constant across cutoffs.

| Model | Threshold | Accuracy | Spoiler precision | Spoiler recall | Spoiler F1 | Macro F1 | AP | TN / FP / FN / TP |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Majority | 0.5000 default | 0.7371 | 0.0000 | 0.0000 | 0.0000 | 0.4243 | 0.2629 | 3685 / 0 / 1314 / 0 |
| Majority | 0.0000 selected | 0.2629 | 0.2629 | 1.0000 | 0.4163 | 0.2081 | 0.2629 | 0 / 3685 / 0 / 1314 |
| TF-IDF + LR | 0.5000 default | 0.6645 | 0.4131 | 0.6568 | 0.5072 | 0.6265 | 0.4884 | 2459 / 1226 / 451 / 863 |
| TF-IDF + LR | 0.4941 selected | 0.6543 | 0.4064 | 0.6842 | 0.5099 | 0.6215 | 0.4884 | 2372 / 1313 / 415 / 899 |
| GloVe + LR | 0.5000 default | 0.6269 | 0.3767 | 0.6408 | 0.4745 | 0.5927 | 0.4214 | 2292 / 1393 / 472 / 842 |
| GloVe + LR | 0.4550 selected | 0.5757 | 0.3526 | 0.7344 | 0.4764 | 0.5599 | 0.4214 | 1913 / 1772 / 349 / 965 |

- TF-IDF selected C = 0.1 with balanced class weights. GloVe selected C = 10 with balanced class weights. Each search evaluated all six requested configurations.
- The majority model predicted non-spoiler for every review at 0.5. Its validation cutoff of zero labels every review as spoiler. This threshold-sweep result shows why the fixed majority reference is interpreted at 0.5.
- The most positive TF-IDF features were `spoilers`, `spoiler`, `he`, `her`, and `they`. The most negative were `great`, `this`, `movie`, `this movie`, and `it`. The top 20 positive coefficients included the warning-related unigrams `spoilers` and `spoiler`. Full warning phrases ranked lower, with `spoiler alert` at 59 and `spoilers ahead` at 92. These coefficients are associations in the fitted linear model. Phase 4 measures the effect of removing warnings.
- Stanford's 100-dimensional GloVe file covered 53,044 of 72,547 unique training tokens (73.12%) and 24,603 of 27,926 validation tokens (88.10%). Out-of-vocabulary tokens accounted for 1.52% of training and 1.50% of validation token occurrences. Every review in both partitions had at least one recognized token. Word-vector averages discard order and negation scope and give one representation to each word across contexts.

### Timing

Wall-clock seconds on an Apple M4 with one compute thread. Inference covers the full 4,999-review validation batch, including text features. The GloVe inference timing uses vectors already loaded into memory.

| Model | Selected classifier fit | Train feature generation | Selected total fit | Validation inference | Training and selection |
|---|---:|---:|---:|---:|---:|
| Majority | 0.0007 | 0.0000 | 0.0007 | 0.0001 | 0.0085 |
| TF-IDF + LR | 0.0917 | 5.9730 | 6.0647 | 0.4181 | 9.8598 |
| GloVe + LR | 0.0593 | 3.6906 | 3.7499 | 0.4497 | 7.4137 |

GloVe loading took 2.61 s and validation vector generation took 0.45 s. Vector generation runs once per partition for the entire search, so there is no disk feature cache.

### Artifacts and verification

- Added `src/traditional.py`, `src/glove_features.py`, and `tests/test_traditional.py`. Updated the README, dependency pins, and gitignore.
- Saved fitted models, predictions with review IDs, metrics and confusion matrix figures, timing and selection metadata, both search tables, and 40 TF-IDF coefficients under `results/traditional/`.
- Reloaded all three joblib models without fitting and reproduced both sets of validation labels and probabilities. Verified the frozen dataset and partition hashes, thresholds, winning grid configurations, and metrics recomputed from the saved predictions.
- All nine tests passed, including the six Phase 1 tests. A fixture verifies that validation-only and test-only tokens are absent from the fitted TF-IDF vocabulary. Another checks GloVe averaging, coverage, and zero vectors.
- The Apple M4 Accelerate build emitted `matmul` warnings. The fitted coefficients and probabilities were finite. An independent summation reproduced GloVe inference, and training again with the OpenBLAS wheel of NumPy 2.2.6 reproduced all confusion counts, F1, AP, and selected cutoffs within numerical tolerance. [NumPy M4 issue](https://github.com/numpy/numpy/issues/28687)

### Phase 3 readiness

Use the same Parquet file and train/validation review IDs for DistilBERT. The baseline models and validation-selected cutoffs are frozen for Phase 4. Transformer training, held-out testing, and the warning-phrase ablation remain later milestones.

## Phase 3 run on December 6, 2026

DistilBERT used the frozen Phase 1 Parquet file and the ordered train and validation review IDs and labels from Phase 2. The dataset checksum and both partition hashes matched all three traditional baselines. The 4,997 test reviews are reserved for Phase 4.

The run used seed 354, the pinned `distilbert-base-uncased` revision, and PyTorch 2.9.1 on Apple M4 MPS with bfloat16 autocast. One epoch processed all 40,004 training examples in batches of up to 32. The final transformer block and classification head accounted for 7,680,002 trainable parameters out of 66,955,010. The optimizer was AdamW with a peak learning rate of 3e-5 and training-class-weighted cross entropy. The script used the saved `model_text` with a 256-token budget including special tokens.

| Validation checkpoint | Mean training loss since last check | Spoiler F1 at 0.5 |
|---|---:|---:|
| Step 625 | 0.6316 | 0.5168 |
| Step 1,251 | 0.5799 | 0.5322 |

The end-of-epoch checkpoint won on validation spoiler F1. Training and checkpoint selection took 650 seconds, including two validation passes. Tokenization took about two seconds.

| Cutoff | Accuracy | Spoiler precision | Spoiler recall | Spoiler F1 | Macro F1 | Avg. precision |
|---|---:|---:|---:|---:|---:|---:|
| 0.5000 default | 0.6901 | 0.4412 | 0.6705 | 0.5322 | 0.6503 | 0.5411 |
| 0.5008 validation-selected | 0.6907 | 0.4418 | 0.6705 | 0.5326 | 0.6508 | 0.5411 |

At the default cutoff DistilBERT scored 0.0250 higher spoiler F1 than TF-IDF (0.5072) on the same validation examples. The validation-selected cutoff removed three false positives while catching the same 881 spoilers. Its score was tuned on validation. Phase 4 will measure generalization on the held-out movies with the frozen checkpoint and threshold.

The main notebook at `notebooks/spoiler_police.ipynb` imports existing modules and reads the traditional and transformer validation summaries. It also loads Phase 3 training history, configuration, verification, figures, and row-level predictions when available. The executed final notebook and GitHub integration are Phase 5 deliverables. The Phase 3 source, documentation, and aggregate validation outputs are prepared for GitHub. The local checkpoint, data, embeddings, figures, and individual predictions are ignored by Git.

The saved checkpoint reproduced all 4,999 validation probabilities exactly on the verification run, which took 57.1 seconds for inference. The validation labels, checkpoint selection, metrics, and cutoff also matched. All 12 tests passed. The Phase 3 version of the notebook ran end to end in a Jupyter kernel and loaded both figures and all local validation predictions.

## Phases 4 and 5 final experiments

- Evaluated the four saved models on all 4,997 test reviews across 164 movies. Verified the Phase 1 dataset checksum, the original train and validation manifests, no movie overlap, identical test IDs and labels, and the full-precision validation cutoffs. The majority uses its fixed non-spoiler rule.
- At the validation-selected cutoffs, spoiler F1 was 0.5480 for DistilBERT, 0.5165 for TF-IDF, and 0.4909 for GloVe. The majority reference caught zero spoilers and achieved 73.66% accuracy. DistilBERT took about 44 seconds for test inference with the model already loaded on MPS. TF-IDF and GloVe took about 0.40 and 0.42 seconds on CPU with one compute thread.
- With 1,000 paired movie-bootstrap draws at seed 354, the validation-selected F1 differences were 0.0314 [0.0187, 0.0459] for DistilBERT minus TF-IDF, 0.0571 [0.0434, 0.0730] for DistilBERT minus GloVe, and 0.0256 [0.0119, 0.0402] for TF-IDF minus GloVe. The intervals are unadjusted and specific to this design.
- Warning removal affected 62 reviews (46 spoilers). All 4,935 unaffected inputs, scores, and classes stayed identical. At validation-selected cutoffs, affected-subset F1 dropped by 0.0812, 0.0120, and 0.0388 for TF-IDF, GloVe, and DistilBERT, respectively. The models flipped 8, 1, and 12 predictions to non-spoiler. No review became empty.
- Of the test reviews, 2,337 were truncated (36.50% spoilers) and 2,660 fit (17.41% spoilers). At the selected cutoffs, precision, recall, and F1 were higher on the truncated subset for all three learned models. The comparison describes different subsets.
- The local worksheet contains 46 unique cases. Shared errors and DistilBERT/TF-IDF disagreements were sampled alongside false positives, false negatives, and targeted examples. Preliminary inspection identified false positives prompted by a plot premise or details about the final scene. Cue-label contradictions are candidates for review. Human annotations are pending.
- Published aggregate metrics, confusion matrices, PR curves, truncation and warning tables, and the executed main notebook. Kept the data, weights, embeddings, and row-level predictions and worksheet local.

### Phase 6 remaining work

Manually review the local worksheet, decide which cases the report can discuss, and turn the measured results into the course report. Rehearse the five-minute walkthrough using the executed notebook.

Verification passed all 18 tests. An independent check matched test-manifest IDs and labels, reconstructed the confusion counts, spoiler F1, and average precision, and confirmed the frozen cutoffs. The full local notebook reproduced the saved prediction files byte-for-byte and matched all non-timing aggregates.
