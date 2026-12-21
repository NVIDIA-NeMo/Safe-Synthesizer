<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Column Types

Safe Synthesizer decides each column's type once, when it loads the data, and saves the decision
in the dataset profile. Every later step reads the profile instead of looking at the values
again. So the training and synthetic copies of a column are always treated the same way.

This page is a map of that code. The docstrings named here hold the exact rules. For the
settings users see, refer to [Per-Column Settings](../user-guide/configuration.md#per-column-settings).

## Load: value type and pattern

Each column gets one value type: `integer`, `decimal`, `datetime`, `text` or `empty`. Value
type detection reads the column's text, and the first rule that fits every value wins.

- **Where:** `data_processing/dataset_profile.py`, `read_columns`. The module docstring lists
  the rules in order. `sdk/config_builder.py` calls it in `_resolve_datasource`.
- **CSV files:** `data_processing/csv_source.py` (`CsvSource`) reads every cell as text, so
  `02054` stays a ZIP code and never becomes `2054`.
- **DataFrame and Parquet inputs:** their numeric and date columns keep their types. Only text
  columns go through detection. `input_dtype` records the original dtype, and
  `restore_input_dtypes` gives it back on output.
- **Nullable numbers:** integers are held as pandas `Int64` and decimals as `Float64`, whatever
  the input. Blanks stay blank, so `12345` is never written back as `12345.0`.
- **Number patterns:** a column of formatted numbers, such as `$1,234.50`, gets a Unicode
  (LDML) number pattern, such as `$#,##0.00`. Look in `data_processing/number_patterns.py`:
  `detect_number_pattern` reads it and `format_numbers` writes values back.
- **Date patterns:** a date column gets the strftime format that reads and writes back every
  value exactly. The parsing helpers are in `data_processing/date_patterns.py`.
  `format_datetimes` and `datetimes_to_text` write dates back as text.
- **Locale:** `data.locale` decides which characters numbers use as separators
  (`number_patterns.babel_locale`). It also decides whether `01/02/2024` is read day first or
  month first (`is_month_first`). If a column fits both orders and there is no locale, it stays
  text. The profile saves the locale (`DatasetProfile.locale`) so output uses the same
  separators.
- **UTC offsets:** a date column must have one offset, or none. The profile saves it in
  `utc_offset`, and generated dates are written with that offset. A column with mixed offsets
  stays text.

## The dataset profile

`DatasetProfile` holds one `ColumnProfile` per input column, in input order. It holds no data
values. Each column has:

- `value_type`, `pattern` and `utc_offset`, from load.
- `entity_type`, `categorical` and `evaluate_quality`, from classification and the column flags.
- `input_dtype`, `from_text` and `holds_json`, which describe the input.
- `stats`: counts that classification reads.

Both models are in `data_processing/dataset_profile.py`.

The profile is built before the holdout split, from the full input. `Holdout` in
`holdout/holdout.py` holds out the `data.holdout` fraction of the rows, or of the groups when
`data.group_training_examples_by` is set. It doesn't read the profile, so both splits share it.
The split's seed is `data.random_state`, drawn once when unset and saved with the config. The builder saves it as metadata of `training.parquet`
(`DatasetProfile.stored_form`), and a resumed run reads it back with `read_saved_profile`. The
saved copy drops `stats`, so a resumed run can't classify columns again.

Who reads the profile:

- **PII replacement:** `pii_replacer/replacer.py` writes replacements as text, then
  `convert_replaced_columns` reads them back in the column's value type. Replacement never
  changes a column's type.
- **Training:** `datetimes_to_text` writes each date in its pattern before the assembler builds
  the training text. `make_json_schema` in `data_processing/dataset.py` builds the schema that
  generation must follow, such as the allowed values of a categorical column.
- **Generation:** `GenerateJobResults.from_batches` in `generation/results.py` types the generated records with
  `apply_value_types`. `format_for_output` and `restore_input_dtypes` write the final output.
- **Evaluation:** every metric gets column types from the profile, never from the values. See
  [Evaluation](#evaluation) below.

`build_profile` profiles a DataFrame outside a full job, such as when evaluation runs on
DataFrames directly.

## Classification

Classification decides each column's entity type: what the column means, such as `full_name`,
`unique_identifier` or `other`. It runs on every run, whether PII replacement is on or off,
because entity types also decide which columns are categorical and which are scored.
`pii_replacer/planning/resolver.py` (`resolve_columns`) runs the steps in this order:

1. **Rules.** `data_processing/column_classification.py` (`classify_columns`) checks values
   first, then column names. Value checks look for emails, IP addresses and card numbers that
   pass the Luhn check (`data_processing/value_shapes.py`, `is_luhn_valid`). Name rules
   (`NAME_RULES`) match names such as `first_name` or `zip_code`, when the value type allows
   it. A column no rule is sure of is `other`.
2. **LLM.** `LLMPlanEnhancer.classify` in `pii_replacer/planning/llm.py` reads each column's
   profile, the rules' answer and a few values. Where it disagrees with the rules, it wins. It
   skips columns the rules settle from the profile alone (`settled_by_rules`), such as decimal
   and empty columns. `column_classification.use_llm: false` turns it off.
3. **User settings.** Any field set in `data.columns` wins over both.
   `data_processing/column_settings.py` (`resolve_column_settings`) merges the three and checks
   the rejected combinations in `config/columns.py` (`BANNED_COMBINATIONS`).

Classification changes a value type in one case only. A column read from text, such as phone
numbers read as `integer`, becomes `text` when its entity type needs text.

**Masks.** A text column whose entity type is an ID, API key, card number or phone number gets a
character mask read from its values, such as `CUST-10[01]###`. Replacements then keep the
column's format. `column_mask` in `column_classification.py` reads the mask, using
`infer_character_mask` from `data_processing/character_masks.py`. The mask must fit at least 99%
of the values.

**Categorical columns.** `finalize_profile` sets the `categorical` and `evaluate_quality` flags.
Some entity types decide it: `gender` and `state` columns always are categorical, and IDs, free
text and replaced columns never are. Otherwise, `few_distinct_values` checks the counts. With
`n` non-blank values, a column is categorical when it has at most `√n` distinct values and at
most `∛n` of them appear only once. The rules also use this test to tell labels from free text.

## Evaluation

Evaluation routes columns by their profile, so it never guesses a type from synthetic values.

- **Quality metrics:** `field_type` in `evaluation/data_model/evaluation_field.py` maps each
  column to `CATEGORICAL`, `NUMERIC`, `TEXT`, `EMPTY` or `OTHER`. Categorical and numeric
  columns go to the tabular metrics: Column Distribution, Column Correlation and Deep Structure.
  Text columns that aren't categorical go to the text metrics. `OTHER` columns aren't scored.
  `EvaluationDatasets` in `evaluation/data_model/evaluation_datasets.py` groups the columns for
  each metric.
- **Skip rules:** `evaluate_quality` is false by default for empty columns, JSON columns that
  aren't categorical, identifier-like entity types (`IDENTIFIER_ENTITY_TYPES`), and date columns
  that aren't categorical. `quality_skip_reason` in `dataset_profile.py` gives the reason the
  report shows. A user setting in `data.columns` wins. Replacement plays no part: a replaced
  name column is still scored against the real training names.
- **Privacy metrics:** `column_roles` in `evaluation/components/privacy_metric_utils.py` sorts
  columns into free text, numbers and labels for the inference attacks. These metrics use every
  column, whatever `evaluate_quality` says. PII Replay (`evaluation/components/pii_replay.py`)
  checks the columns whose entity type is PII.
