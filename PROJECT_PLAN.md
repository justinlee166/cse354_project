# Spoiler Police project plan

The proposed submission uses the frozen **50,000-review primary benchmark** and the executed [walkthrough notebook](notebooks/spoiler_police.ipynb). Main report figures and results come from `results/final/`. The [report outline](REPORT_OUTLINE.md) and [TA script](WALKTHROUGH.md) use that evidence.

Hou Wai Yip's [supplemental Colab workflow](notebooks/spoiler_police_colab.ipynb) and saved aggregates remain available under `results/colab/`. Its independent 8,000-review split and model settings support a separate appendix. The annotation counts summarize its own reviewed cases. Primary annotations are still pending.

The final report is due December 11, 2026. The TA walkthrough is five minutes. The main question is how well models generalize to reviews of movies excluded from training.

| Phase | Deliverables | Completion criteria |
|---|---|---|
| 1. Data preparation | Review acquisition instructions, raw EDA, deterministic cleaning, full and sampled Parquet datasets, leakage tests | Real data parses, artifacts reload, saved splits reproduce at the fixed seed, movies and duplicate texts remain disjoint, and all model inputs fit 256 tokens |
| 2. Traditional NLP models | Word unigram/bigram TF-IDF with logistic regression and averaged GloVe with logistic regression | Both train on the selected shared manifest, fit train-only components, and record configurations and validation results |
| 3. Transformer training | Partially fine-tuned DistilBERT with the pinned tokenizer and documented training configuration | Training and validation run on the same inputs and assignments as the traditional systems, with seed, checkpoint selection, and validation evidence recorded |
| 4. Evaluation and warning phrase ablation | Held-out baseline and warning-removed comparisons, paired movie bootstrap intervals, metrics, local prediction files, and figures | The phrase rule and all settings are fixed using training and validation. Baseline and ablation use the same IDs and splits. Final held-out test results come from locked settings |
| 5. Error analysis and reproducibility | Truncation comparison, local error worksheet, documented limitations, an executed `notebooks/spoiler_police.ipynb`, and GitHub integration | The notebook runs top to bottom, loads saved results, and includes the editable implementation and tests in its appendix. Prediction examples substantiate error patterns. The GitHub repository contains both notebooks, documentation, and aggregate results with reproducible commands |
| 6. Final report and TA walkthrough | Course report, figures, and a five-minute walkthrough | The report answers the held-out movie question with measured evidence. The walkthrough explains data grouping, representations, model choices, evaluation, and limitations within five minutes |

The project ties count-based, static, and contextual representations to supervised text classification. The report should connect logistic regression and transformer self-attention to the observed tradeoffs in generalization.

Phases 1–5 are complete. Phase 6 includes human review of the 46-case local worksheet, then the course report and rehearsal of the five-minute TA walkthrough. The worksheet’s current tags are automated suggestions.
