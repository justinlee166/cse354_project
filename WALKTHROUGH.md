# Five-minute TA walkthrough

Open the [executed primary notebook](notebooks/spoiler_police.ipynb) in standard mode. Use the saved outputs for the results and run the **Live demo on one review** cell under Warning phrase ablation. The supplemental Colab experiment belongs in the appendix. [Primary results and figures](results/final/)

| Time | Show | Say |
|---|---|---|
| 0:00–0:35 | Research question | How well do models detect spoilers in reviews of movies excluded from training? Movie-based isolation reduces the chance that repeated characters, plots, or duplicate review text make the evaluation look easier. |
| 0:35–1:20 | Dataset and split table | We deduplicated the IMDb spoiler corpus and froze a 50,000-review sample. Train, validation, and test contain 40,004, 4,999, and 4,997 reviews. Test covers 164 movies. Each model receives the same text prefix that fits within 256 DistilBERT tokens including special tokens. Movie IDs only support grouping and analysis. |
| 1:20–2:15 | Model and validation sections | The majority baseline predicts non-spoiler. TF-IDF uses training-only word unigrams and bigrams with logistic regression. GloVe averages 100d static vectors before logistic regression. DistilBERT uses contextual self-attention and one epoch of partial fine-tuning of the final block and classification head. Validation fixed the learned models’ operating cutoffs before held-out evaluation. |
| 2:15–3:20 | Held-out table and PR curves | At the frozen validation cutoffs, spoiler F1 is 0.5165 for TF-IDF, 0.4909 for GloVe, and 0.5480 for DistilBERT. DistilBERT has AP 0.5853. Majority accuracy is 73.66%, with zero spoiler recall. The paired movie-bootstrap F1 difference between DistilBERT and TF-IDF is 0.0314 with a 95% interval of [0.0187, 0.0459]. |
| 3:20–4:20 | Affected-subset warning figure | The warning rule changed 62 test reviews, 46 labeled spoilers. Their F1 drops from 0.8367 to 0.7556 for TF-IDF, 0.8283 to 0.8163 for GloVe, and 0.8598 to 0.8211 for DistilBERT. The other 4,935 scores and predictions are unchanged. This small, spoiler-heavy subset limits the interpretation. Truncation can hide a spoiler from every model while the full review keeps its label. |
| 4:20–5:00 | Reproduction and limitations | Standard notebook mode reads committed aggregate data. Full local mode uses the frozen data and artifacts to reproduce predictions. The test set was evaluated once settings were frozen. Bootstrap intervals describe uncertainty across sampled movies for this run. Point to the README and leave detailed tables for questions. |

## Before the session

- Run the notebook's setup cell, then edit `review` in the live demo and run the demo cell to show the original input and its warning-removed version. On the project machine, the saved TF-IDF model scores both versions. Run the notebook in standard mode.
- Use the ignored `results/final/local/error_worksheet.csv`. It has 46 unique cases, model scores, predictions, retained prefixes, and full review text. All 46 are pending human review.
- Read the prefix first and the full review second. Use `human_category` to record a category such as explicit revelation, premise summary, warning ambiguity, possible truncation, or uncertain label. Record what supports the judgment in `human_notes`; update `annotation_status` after review. Keep the recorded label and automated suggestions intact.
- For the report, select two or three paraphrased, non-identifying examples after review. Keep row-level text, notes, and identifiers local. The Colab review counts come from a separate sample.

## Reproducibility

Run from the repository root in Python 3.12 for the standard walkthrough.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-notebook.txt
jupyter execute --timeout=60 notebooks/spoiler_police.ipynb
```

With the original frozen data and saved model files present, run the following in a new notebook cell after setup in the recorded MPS environment to reproduce the primary held-out artifacts. See the [README](README.md) for file requirements and setup.

```python
run_project_module("src.final_eval", "--device", "mps")
run_project_module("src.final_report")
run_project_tests()
```
