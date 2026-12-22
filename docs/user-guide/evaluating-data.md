<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Synthetic Data Quality

Reference for diagnosing and improving synthetic data quality and privacy. Covers differential
privacy errors, PII replacement issues, evaluation metric behavior, and score
interpretation for operational use. For conceptual explanations of what SQS and
DPS measure and how to read the HTML report, see
[Product Overview -- Evaluation](../product-overview/evaluation.md).
For runtime errors, OOM issues, and configuration problems, see
[Program Runtime](troubleshooting.md). For environment variables and model
caching, see [Environment Variables](environment.md).

There is always an inherent trade off between privacy and quality. A high level of privacy protection is achieved simply through the process of generating synthetic data, and is often a sufficient balance between privacy and utility. However, parameter tuning can often help you improve one without sacrificing the other.

---

## Row count

Your dataset should have at least 1,000 records (10,000 records if enabling differential privacy). If you have fewer, both quality and privacy are likely to suffer considerably.

---

## Differential Privacy

Differentially private (DP) training has strict requirements. Violating them produces errors that may not immediately point to the root cause.

### Requirements

For the full list of DP compatibility constraints
(`max_sequences_per_example`, gradient checkpointing), see
[Configuration -- Differential Privacy](configuration.md#differential-privacy).

!!! note
    `data_fraction` and `true_dataset_size` must be available at runtime --
    these are set automatically when running the full pipeline.

### Common DP Errors

```text
Unable to automatically determine a noise multiplier
```

The privacy budget (epsilon) is too low for your dataset size. Either increase
`privacy.epsilon` or add more training records. Generally, you need a minimum of ~10,000 records to achieve reasonable quality when DP is enabled.

```text
Discrete mean differs
```

The [PRV accountant](https://github.com/microsoft/prv_accountant) failed and
the system is falling back to the [Opacus](https://opacus.ai/) RDP accountant.
This is handled automatically -- there is no user-facing config to select the
accountant. The fallback may produce slightly different privacy guarantees,
since the two accountants use different composition methods: PRV uses privacy
loss random variables ([Gopi et al. 2021](https://arxiv.org/abs/2106.02848)),
while RDP uses Rényi divergence
([Mironov 2017](https://arxiv.org/abs/1702.07476)).

```text
Number of entities in dataset is low
```

Small datasets cause poor privacy budget utilization. Consider lowering
`training.batch_size` or adding more records.

---

## PII Replacement

The synthesis pipeline retains the original training and test splits for
evaluation while training on the PII-replaced split. PII replay receives the
replacement engine's per-column statistics, including structured occurrence
counts and accepted free-text span counts. The complete original-to-replacement
map is intentionally neither logged nor persisted.

---

## Evaluation

For out-of-memory errors during evaluation, see
[Troubleshooting > OOM During Evaluation](troubleshooting.md#out-of-memory-during-evaluation).

### Which Columns Are Scored

Each column has a value type, an entity type, and a categorical flag. The value type is integer, decimal, date and time, text, or empty. The entity type says what the column holds, for example `first_name`, `state`, `free_text`, or `other`. The same settings apply to the training and synthetic data. You can set any of them in `data.columns`.

- Categorical: the column has few distinct values for its size. With n non-blank values, that means at most √n distinct values, with at most ∛n of them appearing only once. Blanks don't count, so a mostly blank column whose few values are all different isn't categorical. Columns whose entity type is gender, ethnic background, state, or country always are. A column stored as pandas `category` in the input is categorical too, unless it's replaced. Otherwise, replaced columns, unique identifiers, free text, and empty columns never are. The time-series timestamp column never is. Generation uses only values seen in training, and the metrics compare how often each value appears.
- Numeric: other whole-number and decimal columns. The metrics compare histograms.
- Text: text columns that aren't categorical, for example notes, names, cities, and ZIP codes. The text metrics check that synthetic values look like the training values. They don't check that each value is real.

A column's `evaluate_quality` flag says whether the quality metrics score it. Unless you set it in `data.columns`, it is false for:

- empty columns, and JSON columns that aren't categorical;
- identifier-like columns, which hold IDs, phone numbers, national IDs, card numbers, API keys, IP addresses, or dates of birth;
- date and time columns that aren't categorical.

It is true for every other column. Replaced columns are scored too. Set `evaluate_quality: false` on a column to leave it out.

The table shows which columns each metric scores. The first six are quality metrics. They score only columns whose `evaluate_quality` is true.

| Metric | Scores |
| :- | :- |
| Column Distribution Stability | Categorical columns, by each value's share. Other integer and decimal columns, by histogram. |
| Column Correlation Stability | Categorical, integer, and decimal columns |
| Deep Structure Stability | Categorical, integer, and decimal columns |
| Text Structure Similarity | Text columns that aren't categorical |
| Text Semantic Similarity | Text columns that aren't categorical, when there is a holdout |
| Autocorrelation Similarity (time series) | Integer and decimal columns, or the columns you list in `evaluation.time_series.autocorrelation.value_columns`. Never the timestamp or group column. |
| Membership Inference Protection | Every column except those in `evaluation.mia_excluded_columns` |
| Attribute Inference Protection | Every column, identifiers included |
| PII Replay | Every PII column except those with `replace: false`. Free text where PII detection found PII. |

The report's Training Data table lists every column. For each one, it shows the value type, entity type, categorical flag, and the quality metrics that scored it. When no metric scored a column, it gives the reason. When the data has more columns than `evaluation.sqs_report_columns`, the report samples that many. The columns left out skip the table and the quality metrics, and are named below it.

### Minimum Data Requirements

Several evaluation metrics have minimum data requirements:

| Metric | Minimum | Behavior if Unmet |
|--------|---------|-------------------|
| Holdout split | 200 records | Raises `ValueError` (pipeline stops) |
| Text semantic similarity | 200 records | Skipped; score marked UNAVAILABLE |
| Attribute Inference Protection | FAISS installed + `evaluation.quasi_identifier_count` columns (default 3; auto-reduced for smaller datasets) | Skipped if FAISS missing; UNAVAILABLE if too few columns |
| Deep Structure Stability | 2 columns, 2 rows | Skipped with warning; score marked UNAVAILABLE |

### UNAVAILABLE Metrics

`UNAVAILABLE` is the literal string that appears in the evaluation report when
a metric could not be computed. Many evaluation components catch errors and
return this grade instead of failing the pipeline.

Common reasons a metric shows `UNAVAILABLE`:

- Column type mismatch -- [`ColumnDistribution`][nemo_safe_synthesizer.evaluation.components.column_distribution.ColumnDistribution], [`DeepStructure`][nemo_safe_synthesizer.evaluation.components.deep_structure.DeepStructure] (PCA), and
  [`Correlation`][nemo_safe_synthesizer.evaluation.components.correlation.Correlation] apply only to numeric and categorical columns; [`TextSemanticSimilarity`][nemo_safe_synthesizer.evaluation.components.text_semantic_similarity.TextSemanticSimilarity]
  and [`TextStructureSimilarity`][nemo_safe_synthesizer.evaluation.components.text_structure_similarity.TextStructureSimilarity] apply only to text columns. A dataset with no
  text columns will show `UNAVAILABLE` for text metrics, and vice versa. This is
  by design. See [Which Columns Are Scored](#which-columns-are-scored)
  for how each column's type is decided and which columns each metric scores. The report's Training
  Data table gives the reason for each column that no quality metric scored.
- No holdout split -- [`TextSemanticSimilarity`][nemo_safe_synthesizer.evaluation.components.text_semantic_similarity.TextSemanticSimilarity] and [`MembershipInferenceProtection`][nemo_safe_synthesizer.evaluation.components.membership_inference_protection.MembershipInferenceProtection]
  both require a held-out test set. If `data.holdout` is `0` (no holdout), these
  metrics are skipped and marked `UNAVAILABLE`.
- Too few records or columns -- see the minimums table above.
- Model download failure -- the SentenceTransformer model must be present in
  your Hugging Face cache (`$HF_HOME`, default `~/.cache/huggingface`). Run
  once with internet access before switching to offline mode.

If the reason is not obvious, check the logs for warnings and exceptions logged
during the evaluation stage.

### Report Truncation

SQS reports are limited to `sqs_report_columns=250` columns and
`sqs_report_rows=5000` rows by default. Larger datasets are silently
truncated in the HTML report. Adjust these in `evaluation` config if needed.
See [Configuration -- Evaluation](configuration.md#evaluation) for the full list of `evaluation` fields.

### Report Charts

Column distribution charts in the report may not match a histogram you plot
yourself from the training data since the report has some protections to reduce privacy risk when sharing the report. The histograms for numeric column use bins with rounded edges. The histograms for categorical columns will group rare categories with fewer than 5 training records into a single "Other (N categories)" bar. The Deep Structure Stability and Text Semantic
Similarity charts plot one point per record on two principal components;
these are projections, not column values.

### Low SQS Scores

If the SQS (Synthetic Quality Score) report shows low quality scores:

1. Review column distributions in the HTML report -- large divergences
   indicate the model did not learn the data patterns well
2. Check that training data is representative and not too small
3. Consider increasing `generation.num_records` for a larger sample
4. Modify `training.num_input_records_to_sample` -- this controls how much
   data the model sees during training (analogous to training duration) and
   affects generation quality. Increasing it is usually the first thing to try,
   but note that very small input datasets can lead to over-training, so
   try both increasing and decreasing it if quality remains poor

---

## Interpreting Results

For a conceptual overview of evaluation metrics -- what SQS and DPS measure,
how to read the HTML report, and what score ranges indicate -- see
[Product Overview -- Evaluation](../product-overview/evaluation.md).
