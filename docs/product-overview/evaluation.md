<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Evaluation

Evaluation is a critical component of Safe Synthesizer that helps you understand both the utility and privacy of your synthetic data. The evaluation step is enabled by default and provides comprehensive reports comparing your input and synthetic datasets across multiple dimensions.

## How It Works

The pipeline splits your input data into two parts before any model training begins:

- Training data: the portion used for PII replacement, fine-tuning, and generation. This is the reference dataset for most evaluation metrics.
- Test (holdout) data: a small portion (5% by default) withheld from training entirely. Used by Membership Inference Protection and Text Semantic Similarity to detect memorization.

After generation, one new dataset is produced:

- Synthetic data: the records produced by the fine-tuned model during the generation step.

```mermaid
flowchart LR
    data[("Input Data")]
    data --> split{"Train / Test\nSplit"}
    split -- "Training\nSplit" --> pipeline["PII Replacement\n→ Assemble\n→ Fine-tune\n→ Generate"]
    split -. "Test (holdout)\nSplit" .-> evaluate
    pipeline --> synthetic[("Synthetic\nData")]
    synthetic --> evaluate["Evaluate"]
    split -- "Training Split" --> evaluate
```

The evaluation system compares these datasets using two main frameworks:

1. Synthetic Quality Score (SQS): measures how well the synthetic data preserves statistical properties and utility
2. Data Privacy Score (DPS): assesses privacy protection and resistance to various attack vectors

We combine multiple metrics from each framework into an overall score.

## Synthetic Quality Score (SQS)

SQS is a measure of how well the synthetic data matches the training data. It is a score out of 10, where higher is better.

SQS comprises five metrics:

- Column Correlation Stability: analyzes correlations across every pair of columns
- Deep Structure Stability: uses Principal Component Analysis (PCA) to reduce dimensionality when comparing the training and synthetic data
- Column Distribution Stability: compares the distribution for each column in the training data to its counterpart in the synthetic data
- Text Structure Similarity: compares sentence, word, and character counts across the two datasets
- Text Semantic Similarity: determines whether the semantic meaning of the text is preserved after synthesis

The first three metrics score numeric and categorical columns and make up a tabular score; the last two score text columns that aren't categorical, such as notes, names, and cities, and make up a text score. Overall SQS weights the two parts by the number of columns each part scored, so columns that no metric scores, such as IDs, add weight to neither. For example, with 2 categorical columns, 8 ID columns, and 2 free-text columns, each part gets half the weight. We show metrics with no applicable columns as N/A.

### Which Columns Are Scored

Each column's value type (integer, decimal, date and time, text, or empty), entity type (what the column holds, such as `first_name`, `state`, `free_text`, or `other`), and categorical flag are decided once, before the data is split, and saved in the column profile. Generation and evaluation both read the profile, so the training and synthetic copies of a column are always treated alike. You can set any of these for a column in `data.columns`.

- Categorical: the column has few distinct values for its size. With n non-blank values, that means at most √n distinct values, with at most ∛n of them appearing only once. Blanks don't count, so a mostly blank column whose few values are all different isn't categorical. Columns whose entity type is gender, ethnic background, state, or country always are. A column stored as pandas `category` in the input is categorical too, unless it's replaced or it's the time-series timestamp column. Otherwise, replaced columns, unique identifiers, free text, empty columns, and the time-series timestamp column never are. Generation uses only values seen in training, and the metrics compare how often each value appears.
- Numeric: other whole-number and decimal columns. The metrics compare histograms.
- Text: text columns that aren't categorical, such as notes, reviews, names, cities, and ZIP codes. The text metrics score them. For short values, such as names or ZIP codes, the scores check that the values look like the training values and spread across them the same way: a ZIP code column is checked for format and for how the codes spread across regions, not for whether each code exists.

A column's `evaluate_quality` flag says whether the quality metrics score it. Unless you set it in `data.columns`, it is false for:

- empty columns, and JSON columns that aren't categorical;
- identifier-like columns, whatever their value type: the entity types `unique_identifier`, `phone_number`, `national_id`, `credit_debit_card`, `api_key`, `ipv4`, `ipv6`, and `date_of_birth`;
- date and time columns that aren't categorical.

It is true for every other column. Replacement plays no part: a replaced name, email, or address column is scored by the text metrics against the original training values, and replaced IDs and dates of birth are skipped by the identifier-like rule. In a test, fake names scored about as high as real names the model never saw. Set `evaluate_quality: false` on a column to leave it out.

Each metric scores these columns. Every quality metric (the first six) scores only columns whose `evaluate_quality` is true.

| Metric | Scores | Skips |
| :- | :- | :- |
| Column Distribution Stability | Categorical columns, by each value's share, and other integer and decimal columns, by histogram | All others |
| Column Correlation Stability | Categorical, integer, and decimal columns | All others |
| Deep Structure Stability | Categorical, integer, and decimal columns; categorical columns are encoded by how often each value appears, and blank numbers are filled with the median | All others |
| Text Structure Similarity | Text columns that aren't categorical | All others |
| Text Semantic Similarity | Text columns that aren't categorical, when there is a holdout | All others |
| Autocorrelation Similarity (time series) | Integer and decimal columns, or the columns in `evaluation.time_series.autocorrelation.value_columns` | The timestamp and group columns |
| Membership Inference Protection | Every column | `evaluation.mia_excluded_columns` |
| Attribute Inference Protection | Every column, identifiers included | None |
| PII Replay | Columns whose entity type is PII (names, contact details, IDs, and dates of birth), whether or not they were replaced, and columns PII detection found PII in, such as free text | All others |

A column whose values aren't all numbers in the training or synthetic data, which happens only when you pass DataFrames to evaluation directly, is left out of the metrics that compare numbers. The report's Training Data table lists every column with its value type, entity type, whether it is categorical, the quality metrics that scored it, and the reason when none did. Training columns left out of the column table and the standard quality metrics, because the synthetic data lacks them or column sampling (`evaluation.sqs_report_columns`) didn't pick them, are named below the table.

### Column Correlation Stability

We compute correlations for every numeric and categorical column pair in the training and synthetic data, then average the absolute differences. Lower average difference = higher score.

The report shows three heatmaps (training, synthetic, and their difference). The difference heatmap is most useful for interpreting results: lighter colors indicate closer correlation matching.

### Deep Structure Stability

We assess deep, multi-field structure by running joint Principal Component Analysis (PCA) on the training and synthetic data. PCA reduces dimensionality while capturing maximum variability of the dataset, yielding principal components that summarize the dataset's overall shape.

We compare the distributional distance between principal components from the training and synthetic data. The closer the principal components are, the higher the Deep Structure Stability score.

### Column Distribution Stability

This score measures how closely each synthetic column's value distribution matches the corresponding training column using Jensen-Shannon Distance. Lower average JS Distance across columns yields a higher score. Blanks count as a value of their own, so a different share of blanks lowers the score. A synthetic column left entirely blank is scored too: it scores close to a training column that is almost all blank, and far from a full one.

### Text Structure Similarity

This score measures how well the structure of synthetic text matches the training data by comparing average sentence, word, and character counts. Higher similarity indicates a better match.

### Text Semantic Similarity

We assess how well the semantic meaning of synthetic text matches that of the training data using cosine similarity of sentence embeddings. To penalize replaying of the training text, we hold out a 5% test set from the input data prior to training the model. We do not report Text Semantic Similarity when there is no test set, and the report says so, or when sample sizes are too small. Text Structure Similarity still runs without a test set.

## Data Privacy Score (DPS)

DPS analyzes the synthetic data to measure how well protected your training data is from adversarial attacks. It returns a score out of 10, where higher is better.

DPS includes three metrics:

- Membership Inference Protection: tests whether attackers can determine if specific records were in the training data
- Attribute Inference Protection: assesses whether sensitive attributes can be inferred from synthetic data
- PII Replay: evaluates the frequency with which sensitive values from the training data appear in the synthetic version

We average the first two to provide an overall DPS. We do not factor PII Replay into DPS; you should analyze it separately. Read more about these privacy metrics [here](https://arxiv.org/abs/2501.03941).

### Membership Inference Protection

This score measures resistance to membership inference attacks -- whether an attacker can tell if a specific record was in the training set. We simulate 360 attacks using a 5% holdout test set from the input data. The score reflects whether an attacker could infer membership above random chance by exploiting differences in the model's responses to training data versus unseen data. Low scores indicate potential memorization risk.

The attack reads each column's role from the column profile, as attribute inference does: number columns that aren't categorical are scaled as numbers, free text is compared by meaning, and every other column, categorical numbers included, is encoded as a label.

### Attribute Inference Protection

This score measures resistance to attribute inference attacks -- whether sensitive attributes can be predicted based on other attributes in the synthetic data. For a given attribute, a high score indicates that even when other attributes are known, the target attribute is difficult to predict.

The attack reads each column's role from the column profile: categorical columns, dates and other text are compared by exact match, number columns that aren't categorical within a small tolerance, and free text by meaning.

### PII Replay

PII Replay counts the total and unique instances of personally identifiable information (PII) from your training data that show up in your synthetic data. Lower counts indicate higher privacy. It checks every column whose entity type is PII, whether or not it was replaced, so a name column you keep with `replace: false` is checked too. Where PII detection scanned a column, it looks for the values detection found; otherwise it compares whole values, leaving out blanks. A free-text column that detection didn't scan isn't checked, because its whole values are notes, not PII.

You should expect some PII replay, and it is often not a cause for concern. We typically see rarer entities (for example, full address, full name) replayed less frequently than common ones (for example, first name, U.S. state). To reduce replay, keep [PII replacement](pii_replacement.md) turned on; it is on by default.

## Time-Series Metrics (beta)

Time-series metrics compare the temporal properties of synthetic and training sequences. They run by default when `data.is_timeseries` is true and appear in a Time-Series Metrics panel in the Synthetic Quality section of the report. Their scores do not yet contribute to the overall Synthetic Quality Score (SQS) calculation. Set `evaluation.time_series.enabled: false` to skip them.

Each time-series metric measures one specific temporal property, and not every property matters for every use case. Before treating a low score as a sign that a run or its synthetic data is bad, review what the metric measures and consider whether that property matters for how you plan to use the data. A low score on one metric can coexist with values, distributions, and column relationships that match well. In the end, how well the synthetic data performs in its intended use case is the final measure of its quality.

### Autocorrelation Similarity

This score measures whether each synthetic numeric column keeps the persistence and periodicity of its training counterpart: how long values stay close to their recent past, and whether they rise and fall in the same repeating cycles, such as daily or weekly patterns. Focus on this metric when those patterns matter for your use case. We compare the autocorrelation at lags 1 to 20 for every group-column pair, after discounting the differences that sampling noise alone would produce. Synthetic data from the same process scores near 10, and shuffled or constant data scores near 0 when the training data has structure over time. See [Autocorrelation Similarity](../user-guide/time-series-metrics/autocorrelation-similarity.md) for example scenarios, a walkthrough of the report charts, and configuration.

### Window Membership Inference Protection

Window Membership Inference Protection (wMIP) measures whether the synthetic data reproduces stretches of the training sequences closely enough to reveal which sequences were used for training. This metric can expose privacy leakage when individual sequences are sensitive. We compare short windows of consecutive values from the training groups and from the holdout groups with their nearest synthetic window, and measure how much more often training windows are flagged as close, after discounting the difference that chance alone would produce. Synthetic data that copies nothing scores near 10, and synthetic data that copies training sequences scores near 0. It needs grouped data and a holdout of at least two whole groups ([when the score is available](../user-guide/time-series-metrics/window-membership-inference-protection.md#when-the-score-is-available)), appears in the Protection Metrics panel of the Data Privacy section of the report, and is reported separately from the Data Privacy Score (DPS). See [Window Membership Inference Protection](../user-guide/time-series-metrics/window-membership-inference-protection.md) for example scenarios, a walkthrough of the report charts, and configuration.

## Evaluation Reports

Every Safe Synthesizer job automatically generates an HTML evaluation report saved to `generate/evaluation_report.html` inside the run directory (by default `./safe-synthesizer-artifacts/<config>---<dataset>/<run_name>/`). A machine-readable companion file, `generate/evaluation_metrics.json`, contains the same scores and timing data as structured JSON. A second one, `generate/evaluation_report_data.json`, holds everything the HTML report shows, and the HTML report is rendered from it: the overall scores, each metric's score with the values its charts are drawn from (binned distributions, correlation matrices, principal component projections, attack results, and time-series details), per-column statistics and scoring, and the PII replacement applied. Use it to present the results in your own interface; it is also available as `results.evaluation_report_data` in the SDK. When evaluation is skipped, none of the three files is written. When the report data can't be built, the HTML report and `evaluation_report_data.json` are not written, `results.evaluation_report_data` is `None`, and `evaluation_metrics.json` still has the scores. Distributions can include training category labels held by at least 5 training records, even in columns detected as PII, as in the HTML report's charts; but the lists of detected PII values and each column's full list of values are left out. Readers should accept a `schema_version` higher than the one they were written for. The report contains:

- Overall SQS and DPS scores
- Statistics describing the training and synthetic data
- A table of the training columns with each one's value type, entity type, categorical flag, the quality metrics that scored it, and the reason when none did
- Detailed subscores for each metric
- Visualizations comparing training and synthetic data

## Configuration

Evaluation is enabled by default but can be customized in your YAML config:

```yaml
evaluation:
  enabled: true       # Enable evaluation
  mia_enabled: true   # Membership Inference Attack
  aia_enabled: true   # Attribute Inference Attack
```

## Interpreting Scores

### SQS Interpretation

| Score Range | Rating | Guidance |
|-------------|--------|----------|
| **8.0-10.0** | Excellent | Production-ready utility; differences are negligible. Proceed to privacy review and standard validation. |
| **6.0-7.9** | Very Good | Usable for most analytics/ML with minor drift. Validate key KPIs/models; consider light tuning to close gaps. |
| **4.0-5.9** | Good | Noticeable utility gaps. Limit to exploratory analysis; increase training steps, adjust hyperparameters, or add data coverage; then re-evaluate. |
| **2.0-3.9** | Moderate | Significant quality loss. Do not use for decisions; fix preprocessing/schema typing, address class imbalance, increase model capacity, retrain, then re-evaluate. |
| **Below 2.0** | Poor | Fails utility bar. Block use; audit data quality and configuration, revise modeling approach, and re-run. |

### DPS Interpretation

| Score Range | Rating | Guidance |
|-------------|--------|----------|
| **8.0-10.0** | Excellent | Ready for external sharing; residual risk is very low. Proceed with utility review and standard governance. |
| **6.0-7.9** | Very Good | Low risk for most uses. Safe for internal sharing and many external partners; tighten handling for any high-sensitivity columns. |
| **4.0-5.9** | Good | Meaningful privacy risk present. Limit use to controlled internal analysis; strengthen PII replacement or enable DP (lower epsilon if already enabled), then re-evaluate. |
| **2.0-3.9** | Moderate | High leakage/memorization risk. Do not distribute; expand detection coverage, apply stronger transformations, and retune synthesis. |
| **Below 2.0** | Poor | Fails privacy bar. Block release; increase training data, fix detection gaps, or enable strong DP and re-run. |

## Related Topics

- [Synthetic Data Quality](../user-guide/evaluating-data.md): See recommendations for increasing quality and privacy scores
- [Autocorrelation Similarity](../user-guide/time-series-metrics/autocorrelation-similarity.md): Read and configure the time-series metric
- [Window Membership Inference Protection](../user-guide/time-series-metrics/window-membership-inference-protection.md): Read and configure the time-series privacy metric
