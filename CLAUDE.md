# Working on Spoiler Police

Compare supervised spoiler classification in movie reviews when the evaluation movies are excluded from training. The planned models are word unigram/bigram TF-IDF with logistic regression, averaged GloVe embeddings with logistic regression, and fine-tuned DistilBERT.

- Keep the Python implementation cells in the primary notebook small and readable enough to explain during a five-minute TA walkthrough. Put configuration in CLI arguments, pin dependencies, and document how to rerun each experiment.
- Use the same saved review IDs, split membership, and `model_text` for all models within each experiment. The label is the target. Review IDs, movie IDs, ratings, usernames, summaries, and other metadata may support grouping or analysis only.
- Keep movies, duplicate normalized review text, and identical model inputs from crossing splits. Fit TF-IDF and learned model components on training data. Use validation for tuning, including threshold selection. Reserve test for final evaluation.
- Preserve `original_text` and the case, punctuation, and negation in the shared tokenizer-length prefix. Preserve explicit spoiler warnings in the baseline. Use a separate, controlled warning-removal experiment in Phase 4.
- Report only statistics and results backed by actual runs. Record data and tokenizer provenance, seeds, settings, sample sizes, and verification evidence in `PROGRESS.md`. Update it before completing each phase.
- Keep raw data, generated datasets, caches, credentials, and weights out of Git. Use focused tests for important cleaning, splitting, or reproducibility regressions.
