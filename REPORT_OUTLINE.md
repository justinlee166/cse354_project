# Proposed report outline

Use the frozen 50,000-review benchmark for the main paper. The supplemental Colab run can be described in a separate appendix with its own methods and outcomes. [Primary executed notebook](notebooks/spoiler_police.ipynb)

## 1. Abstract and research question

Ask how well a spoiler classifier generalizes to unseen movies. State the movie-disjoint design, the three learned representations, and the fixed majority reference. Lead with spoiler-class F1 and average precision and give the affected-subset warning result as a secondary finding.

## 2. Dataset and experimental design

- Cite Misra’s IMDb Spoiler Dataset. Describe 573,913 raw reviews and 573,272 after cleaning. Explain duplicate and conflicting-label handling, stable review IDs, and grouping movies to prevent split overlap even when distinct reviews share a truncated prefix. [Dataset paper](https://arxiv.org/abs/2212.06034)
- Describe the frozen 40,004 / 4,999 / 4,997 partitions and their 1,244 / 153 / 164 movies. The 256-token limit includes special tokens and applies to the text for every model. The original review remains available for local analysis. [Split summary](results/final/dataset_overview.csv)
- Explain positive-class F1, macro F1, accuracy, and AP. Give default and validation-selected operating points. Select models and cutoffs on validation, then evaluate on test. Test prevalence is 1,316/4,997 (26.34%).

## 3. Models and course concepts

| Model | Implementation and concept |
|---|---|
| Majority | Always predicts non-spoiler. Connect high accuracy with class imbalance and zero spoiler recall. |
| TF-IDF + logistic regression | Up to 50,000 unigrams and bigrams, train-only vocabulary and IDF, balanced class weights and C=0.1. Discuss sparse lexical features, local word order, and how linear weights affect a decision. |
| GloVe + logistic regression | Averaged 100d pretrained static representations, balanced class weights and C=10. Explain distributional meaning, token coverage, and how averaging loses order and negation scope. |
| DistilBERT | Contextual self-attention. The final transformer block and classifier were updated for one epoch, with earlier layers and embeddings frozen. Discuss transfer learning, position, and the comparison between contextual and static features. |

[GloVe paper](https://aclanthology.org/D14-1162/) · [DistilBERT paper](https://arxiv.org/abs/1910.01108) · [Saved DistilBERT settings](results/distilbert/experiment.json)

## 4. Results and figures

These rows use the validation-selected cutoffs for learned models and the fixed 0.5 cutoff for majority. Display cutoff values to four decimals and compute with the stored full-precision values.

| Model | Cutoff | Accuracy | Spoiler precision | Spoiler recall | Spoiler F1 | Macro F1 | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | 0.5000 | 0.7366 | 0.0000 | 0.0000 | 0.0000 | 0.4242 | 0.2634 |
| TF-IDF + LR | 0.4941 | 0.6632 | 0.4152 | 0.6831 | 0.5165 | 0.6291 | 0.4952 |
| GloVe + LR | 0.4550 | 0.5862 | 0.3631 | 0.7576 | 0.4909 | 0.5711 | 0.4328 |
| DistilBERT | 0.5008 | 0.6982 | 0.4525 | 0.6945 | 0.5480 | 0.6607 | 0.5853 |

The default 0.5 F1 values for TF-IDF, GloVe, and DistilBERT are 0.5136, 0.4957, and 0.5473. Include the full cutoff table in an appendix. Report the paired 1,000-replicate movie bootstrap. DistilBERT’s selected-cutoff F1 difference versus TF-IDF is +0.0314 with a 95% interval [+0.0187, +0.0459]. Intervals are unadjusted and specific to the frozen predictions. [Held-out table](results/final/heldout_metrics.csv) · [All paired intervals](results/final/bootstrap_intervals.csv)

- **Figure 1: held-out PR curves.** Show ranking across cutoffs. [PR curves](results/final/precision_recall.png)
- **Figure 2: held-out precision, recall, and F1.** Include both operating points and note the majority model’s zero recall. [Comparison figure](results/final/performance.png)
- **Figure 3: warning ablation.** Show the 62 affected reviews, including 46 spoilers. At the validation cutoffs, absolute F1 drops are 0.0812 for TF-IDF, 0.0120 for GloVe, and 0.0388 for DistilBERT. All 4,935 unaffected scores stayed identical. [Warning figure](results/final/warning_ablation.png) · [Ablation metrics](results/final/ablation_metrics.csv)
- Put detailed confusion matrices and EDA figures in an appendix if space is tight. [Confusion matrices](results/final/confusion_matrices.png) · [EDA results](results/eda/)

## 5. Error analysis, limitations, and conclusion

- Report 2,337 truncated test reviews with 36.50% spoiler prevalence and 2,660 fitting reviews with 17.41% prevalence. The subsets differ in composition. Full-review labels can refer to content outside the model prefix. [Truncation table](results/final/truncation_metrics.csv)
- Use the 46-case primary worksheet to check suspected premise summaries, ambiguous warnings or negation, and plot details outside the prefix. Human categories and notes are pending. Report paraphrased examples after review, without IDs or source quotations. [Sample groups](results/final/error_sample_groups.csv)
- Limit conclusions to this corpus, split, and training run. Mention threshold dependence, the small spoiler-heavy warning subset, possible label ambiguity, and hardware-specific inference times. DistilBERT led F1 and AP, with substantially higher measured inference time than TF-IDF.
- Credit Hou Wai Yip for the separate Colab implementation, verification tooling, and annotated export. Describe its 6,000 / 1,000 / 1,000 split, 128-token budget, 50d GloVe, and full one-epoch fine-tuning in a supplemental appendix. Use only Colab tables and its own annotations there. [Supplemental settings and results](README.md#supplemental-colab-experiment)
