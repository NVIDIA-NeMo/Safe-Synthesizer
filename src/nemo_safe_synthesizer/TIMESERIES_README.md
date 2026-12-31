<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Time Series Support for Safe Synthesizer

This document describes the time series synthesis capabilities added to NeMo Safe Synthesizer. It covers the design decisions, configuration parameters, data preprocessing, generation logic, validation, and evaluation components.

## Table of Contents

1. [Overview](#overview)
2. [Configuration Parameters](#configuration-parameters)
   - [Timestamp Validation Mode (Planned)](#timestamp-validation-mode-planned)
3. [Preprocessing Pipeline](#preprocessing-pipeline)
4. [Training Data Assembly](#training-data-assembly)
5. [Generation Logic](#generation-logic)
6. [Record Validation](#record-validation)
7. [Evaluation Metrics (In Progress)](#evaluation-metrics-in-progress)
8. [Usage Examples](#usage-examples)
9. [Design Decisions & Rationale](#design-decisions--rationale)

---

## Overview

Time series support enables Safe Synthesizer to generate synthetic tabular data that preserves temporal ordering and sequential dependencies. This is crucial for datasets where records represent measurements over time (e.g., sensor readings, financial data, IoT telemetry).

### Key Features

- Unified grouped architecture: All time series are processed through a unified grouped architecture. Single-sequence data is automatically treated as a single group via an internal pseudo-group column, enabling consistent processing paths.
- Automatic shape routing: Data with equal group lengths, common start and stop
  timestamps, and consistent intervals uses deterministic time-range
  generation. Data that fails one or more of those constraints is routed to
  flexible marker-based generation.
- Sliding window generation: Uses a sliding window approach where recently generated records are fed back as context for generating the next batch.
- Parallel group generation: Multiple groups are processed in parallel batches for efficiency, even single-sequence data uses this optimized path.
- Shape-aware termination: Deterministic generation uses the configured time
  range and interval. Flexible generation learns a final-row marker, and the
  maximum observed group length is a hard limit for synthetic groups.
- Chronological constraint enforcement: Validates that generated timestamps follow the expected interval pattern.
- Time-series evaluation (In Progress): Measures how well the synthetic data preserves temporal patterns from the original data, starting with Autocorrelation Similarity and Rolling Stats Similarity, and whether it copies stretches of training sequences, with Window Membership Inference Protection.

---

## Configuration Parameters

### TimeSeriesParameters

Located in `src/nemo_safe_synthesizer/config/time_series.py`, this configuration class controls time series behavior:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `is_timeseries` | `bool` | `False` | Master switch to enable time series mode. When enabled, `timestamp_column` or `timestamp_interval_seconds` must be provided. |
| `timestamp_column` | `str \| None` | `None` | Name of the column containing timestamps. Required when `is_timeseries=True` unless `timestamp_interval_seconds` is provided. |
| `timestamp_interval_seconds` | `int \| None` | `None` | Asserted positive whole-number interval in seconds between consecutive timestamps. A mismatch with the data is an error (`timestamp_interval_mismatch`). If not provided, it is inferred from the data when consistent. |
| `timestamp_format` | `str \| None` | `None` | Format string for parsing timestamps (e.g., `"%Y-%m-%d %H:%M:%S"`) or `"elapsed_seconds"` for numeric timestamps. If not provided, will be inferred from the data. |
| `start_timestamp` | `str \| int \| None` | `None` | Deterministic mode only: start timestamp for generation, resolved from the common first timestamp of all groups. |
| `stop_timestamp` | `str \| int \| None` | `None` | Deterministic mode only: stop timestamp for generation, resolved from the common last timestamp of all groups. |

Validation Rules:
- When `is_timeseries=True`, at least one of `timestamp_column` or `timestamp_interval_seconds` must be provided.
- When `is_timeseries=False`, `timestamp_column` cannot be set.
- For grouped time series, `group_training_examples_by` (in data config) should also be set.
- `timestamp_column` and `order_training_examples_by` (in data config) must name
  the same column. When only `timestamp_column` is set, it also orders records.
  When only `order_training_examples_by` is set together with
  `timestamp_interval_seconds`, that column is treated as the timestamp and
  must follow the interval.
- When a source timestamp column is configured, its values must be present,
  parseable, and finite. Malformed timestamp data remains an error rather than
  a flexible-routing condition.

### Automatic Shape Routing

Routing happens during training preprocessing, requires no additional user
configuration, and is reported in the training log. Pre-flight validates
timestamps and any asserted `timestamp_interval_seconds` but does not select a
representation. The deterministic pipeline is selected only when every source
group has:

- the same number of records;
- the same start timestamp;
- the same stop timestamp;
- one consistent positive whole-second interval within and across groups.

When `timestamp_interval_seconds` is set, a spacing mismatch is an error rather
than a routing condition; differences in length, start, or stop still select
flexible processing. If any of these four shape constraints does not hold, preprocessing assigns a
zero-based `_time_idx` within each group and an `_is_last_row` marker to the
final source row. A configured source timestamp remains a synthesized column;
`_time_idx` becomes the checked generation-time sequence column with interval
one. If training-time preprocessing actions remove rows, the index, marker, and
record cap are recomputed afterward. During generation, source timestamps are
checked after data actions restore the source representation: they must not
decrease within a group and must follow `timestamp_interval_seconds` when it is
set. Both control columns are removed from final output; the original
source-column order is restored, followed by any columns added by
preprocessing.

The resolved representation is persisted as internal `TimeseriesMetadata`
(defined in `llm/metadata.py`) on the trained model's
`ModelMetadata.timeseries_metadata`. It always records the original source
column order. For flexible routing, its nested `FlexibleTimeseriesMetadata`
holds the control-column names, record cap, and source timestamp column,
format, and asserted interval; `use_flexible_timeseries` reports which route
was selected. None of these are user-configurable time-series parameters.

### Generation Parameters

Additional generation parameters in `src/nemo_safe_synthesizer/config/generate.py`:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enforce_timeseries_fidelity` | `bool` | `False` | When enabled, enforces strict time series ordering, intervals, and start/end times during generation for consistent time intervals. |
| `invalid_fraction_threshold` | `float` | `0.95` | Threshold for invalid record fraction. Groups fail after `patience` consecutive batches exceeding this threshold. |
| `patience` | `int` | `1` | Number of consecutive batches with high invalid fraction before a group fails. |
| `num_records` | `int \| "auto"` | `"auto"` | Output size. `"auto"` generates every training group's full sequence. A number is a target: a single series stops once its rows reach it, and grouped data generates whole, randomly drawn groups until their rows reach it. Rows already generated are kept, so output can slightly exceed it. It must not exceed the training row count. |



### Evaluation Parameters (In Progress)

Time-series evaluation is configured under `evaluation.time_series`, defined in `src/nemo_safe_synthesizer/config/evaluate.py`.
Each metric has its own nested section; Autocorrelation Similarity, Rolling Stats Similarity, and Window Membership Inference Protection are available today, and more metrics are being added.

```yaml
evaluation:
  time_series:
    enabled: null          # null follows time_series.is_timeseries; false turns time-series metrics off
    autocorrelation:
      value_columns: null  # null evaluates every numeric training column
      max_lag: 20          # largest lag compared; capped for short sequences
      min_points: 4        # minimum finite observations in each sequence
      max_groups: 128      # reproducible sample of shared groups above this count
    rolling_stats:
      value_columns: null  # null evaluates every numeric training column
      window_size: 20      # values in each rolling window; smaller for short sequences, at least 3
      min_points: 4        # minimum finite training observations; sparser synthetic sequences score 0
      max_groups: 128      # reproducible sample of shared groups above this count
    window_group_mia:
      value_columns: null  # null combines numeric training columns, up to max_columns, into each window
      window_size: 10      # consecutive values compared as one window, with a training and holdout stride of half of it
      max_windows: 1000    # reproducible sample of training and holdout windows, each, above this count
      max_columns: 12      # reproducible sample of automatically selected columns above this count
```

Metrics read timestamp ordering from `time_series.timestamp_column` and sequence grouping from `data.group_training_examples_by`; each metric chooses only which value columns it evaluates, with `value_columns`.
See the [Autocorrelation Similarity guide](../../docs/user-guide/time-series-metrics/autocorrelation-similarity.md), the [Rolling Stats Similarity guide](../../docs/user-guide/time-series-metrics/rolling-stats-similarity.md), and the [Window Membership Inference Protection guide](../../docs/user-guide/time-series-metrics/window-membership-inference-protection.md) for how to read the scores and choose these values.

---

## Preprocessing Pipeline

Time series preprocessing occurs during training data preparation in `src/nemo_safe_synthesizer/training/timeseries_preprocessing.py`.

### Processing Steps

1. Pseudo-Group Column Addition
   - If no `group_training_examples_by` column is specified, a `__pseudo_group__` column is added with all rows set to 0.
   - This unifies the processing of grouped and ungrouped time series through a single code path.

2. Timestamp Column Creation (if needed)
   - If `timestamp_column` is not provided but `timestamp_interval_seconds` is, a synthetic `elapsed_seconds` column is created.
   - Records are indexed sequentially with the specified interval per group.

3. Validation
   - Verifies the timestamp column exists in the data.
   - Checks for missing values in the timestamp column.

4. Sorting
   - Data is always sorted by group column first, then by timestamp within each group.
   - Even ungrouped data follows this pattern (using the pseudo-group column).

5. Format Inference and Conversion
   - If `timestamp_format` is not provided, attempts to infer the datetime format using `guess_datetime_format()`.
   - Special format `"elapsed_seconds"` indicates integer elapsed time (not datetime).
   - Validates user-provided format matches the actual data.
   - Converts timestamp column to datetime for processing (then back to string format).

6. Interval Inference and Validation
   - Collects timestamp statistics for each group.
   - If `timestamp_interval_seconds` is provided, validates that actual intervals match (with 0.1s tolerance).
   - If not provided, infers the interval only if all groups have consistent intervals.

7. Shape Routing
   - Keeps deterministic processing when group lengths, starts, stops, and intervals are consistent.
   - Otherwise assigns `_time_idx` and `_is_last_row` for flexible processing.
   - Uses the largest observed group length as a dataset-level generation cap.

8. Identity Column Ordering
   - Places the group and checked timestamp/index columns before all generated value columns.
   - This order is persisted in the schema and training JSONL so generation can begin with those known fields.
   - With `training.use_shuffled_order`, the value columns are shuffled per record and pass, while the group and timestamp/index columns stay first and the flexible end marker stays last.
   - The pseudo-group remains internal and is excluded from the persisted schema.

### Code Flow

```text
HuggingFaceBackend._process_timeseries()
    └── process_timeseries_data(df, config)
            ├── resolve_timeseries_routing()       # Resolve timestamp/order columns, validate, inspect shape
            ├── flexible: prepare_flexible_timeseries_data()
            │       └── add the generated index and marker columns
            ├── deterministic: reuse routing inspection
            │       ├── generated elapsed-seconds timestamp normalization
            │       ├── timestamp format/parse validation
            │       └── validate_deterministic_inspection()
            ├── order group and timestamp columns first
            └── Return (processed_df, updated_config, timeseries_metadata)
```

The backend stores the returned metadata on
`ModelMetadata.timeseries_metadata`.

---

## Training Data Assembly

The `SequentialExampleAssembler` in `src/nemo_safe_synthesizer/data_processing/assembler.py` handles time series training data.

### Key Differences from Tabular Assembler

1. No Shuffling: Records maintain their original order to preserve temporal relationships.

2. Single-Group Examples: Each training example contains records from exactly one group. This ensures the model learns patterns within a group's sequence without cross-group contamination.

3. Sequential Packing: Records are packed into training examples sequentially, respecting:
   - Token budget (70-100% of max context length for training, 100% for validation)
   - Group boundaries (one group per example)
   - Dataset boundaries (restart detection when row index decreases for data_fraction > 1)

4. Pseudo-Group Handling: When no group column is specified, preprocessing adds a `__pseudo_group__` column so ungrouped time series is treated as a single group. This unifies the grouped and ungrouped code paths.

5. Group Registry Extraction
   - Ordered list of typed group values, including the pseudo-group for single sequences.
   - Stored in `model_metadata.timeseries_group_values` so generation can recover the trained groups.
   - Training records are not copied into production generation prompts.

6. Train/Test Split
   - Split is done by group boundaries using `grouped_train_test_split`.
   - Entire groups go to train OR validation, never split across.
   - Re-sort after split since GroupShuffleSplit shuffles indices.
   - Row indices are added to detect dataset restart boundaries.

### Example Generation Algorithm

```python
def _fill_context_with_records_generator(dataset):
    # Iteration indices for slicing
    example_start = 0
    current_idx = 0

    while current_idx < len(dataset):
        record = dataset[current_idx]
        row_idx = record["__row_idx"]  # Original position

        # Set group value at start of new example
        if token_total == 0:
            current_group_value = record_group

        # Check flush conditions
        restart_boundary = prev_row_idx is not None and row_idx < prev_row_idx
        group_boundary = current_group_value is not None and record_group != current_group_value
        would_exceed_tokens = token_total + record_len > token_budget

        if _should_flush_example(...):
            yield _flush_example(dataset, example_start, current_idx)
            # Reset state for next example
            example_start = current_idx
            token_budget = _next_token_budget()  # Random 70-100% for train
            continue

        # Add record to current example
        token_total += record_len
        current_idx += 1
```

### Class Hierarchy

```
TrainingExampleAssembler (ABC)
    ├── TabularDataExampleAssembler       # Standard tabular (shuffled)
    ├── SequentialExampleAssembler        # Time series (ordered, single-group examples)
    └── GroupedDataExampleAssembler       # Grouped tabular (multiple groups per example)
```

---

## Generation Logic

Time series generation is handled by `TimeseriesBackend` in `src/nemo_safe_synthesizer/generation/timeseries_backend.py`.

### Architecture

All time series (including single-sequence) use parallel group generation.
Single-sequence data is treated as 1 group via the pseudo-group column added
during preprocessing.

```
TimeseriesBackend(VllmBackend)
    └── Parallel group generation (_generate_parallel_groups)
```

### Key Concepts

- Deterministic Time-Range Generation: For fixed-shape inputs, the number of
  records is determined by `(stop_timestamp - start_timestamp) / interval_seconds`.
- Flexible Marker Generation: For automatically routed inputs, each accepted
  row must advance `_time_idx` by one. The row carrying `_is_last_row=true` is
  retained and completes the group; later rows in the same completion are
  discarded. If no marker appears, generation stops at the dataset-level
  maximum source-group length.
- Rows Past a Series' End: Rows generated after a series' end (the stop
  timestamp, or an accepted end marker or length cap) are discarded like the
  extra samples, whether they are valid or not. Rows rejected at or before the
  stop still count as invalid; rows past it do not, even if rejected. In
  fixed-interval mode a row exactly at the stop
  timestamp is kept, and a group also completes when its rows jump past the
  stop, as long as its accepted rows reach the last timestamp in range. If data
  actions reject a tentative flexible end marker, the rows after it are invalid
  because the sequence did not end there.
- Kept-Sample Statistics: Only the sample kept for each group counts toward
  statistics. Discarded samples and rows stay out of the counts: prompts are
  still counted, but those rows count as neither valid nor invalid, and their
  tokens are reported as `discarded_sample_tokens` instead of non-record tokens. The
  per-batch valid fraction, the invalid-fraction strike, error statistics, the
  saved results, and W&B metrics all describe kept samples. When no sample
  continues a group in a batch, none is discarded: every sample's invalid rows
  count, so error statistics show why all of them failed.
- Internal Control Cleanup: `_time_idx`, `_is_last_row`, and any pseudo-group
  column are removed before returning final synthetic data.
- Partial-Record Initialization: Every group starts with an incomplete JSON
  record containing its known group ID and start timestamp, plus the opening
  quote of the next field name. Including the complete training `,"` token
  makes the prefix tokenization identical to a full training record while
  leaving the field name and value for the model.
- Training-Dialect Serialization: Constructed prefixes and rolling records use
  the same compact JSON representation as training, including escaped slashes
  and schema field order.
- Training-Compatible Token Boundary: Generation explicitly reproduces the
  prompt BOS/EOS settings and sequence BOS token used by training. The first
  JSON byte follows the sequence BOS directly, without added whitespace.
- Sliding Window: Maintains the three most recent generated records for context continuity.
- Rolling Context Budget: Each generation batch clamps `max_tokens` against its
  longest current rolling prompt so prompt plus completion cannot exceed the
  model context.
- Groups from Training: Groups are the same as those seen during training
  (from `model_metadata.timeseries_group_values`).

### Sliding Window Approach

1. Partial Prefix Initialization: Start an incomplete first record with the group and start timestamp fields.
2. Token-Prompt Assembly: Reproduce the training prompt and sequence special-token boundary, then append the prefix or history bytes.
3. Batch Generation: Clamp completion length to the remaining context and generate multiple candidate suffixes (default 5) per prompt for each active group.
4. Record Reconstruction: During the first iteration, prepend the JSON-only prefix before parsing each candidate.
5. Response Selection: Apply data actions and post-processing checks to every response, then keep one per group. Deterministic groups keep the response with the most accepted rows; flexible groups keep the first response whose accepted rows end with the final-row marker, otherwise the first response with an accepted row. A response rejected by data actions therefore never displaces another valid response. The other responses are emptied (see Kept-Sample Statistics).
6. History Update: Switch from the prefix to a sliding history containing exact accepted record text.
7. Repeat: Continue until each group completes. Deterministic groups complete at the stop timestamp; flexible groups complete at an accepted final-row marker or the maximum source-group length. A single series with an explicit `num_records` also completes once its accepted rows reach it.

### Key Parameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| `_samples_per_prompt` | 5 | Minimum number of samples generated per prompt, for both deterministic and flexible groups |
| `_max_prompts_per_batch` | 100 | Max prompts per batch in parallel generation |
| `_history_window_size` | 3 | Internal number of recent records in the history window |

### Parallel Group Generation Flow

All time series use parallel group generation (single-sequence is just 1 group):

```
1. Order the groups: training order for num_records "auto"; otherwise a random
   order, drawn without replacement (see Output Size)
2. Compute expected records per group: (stop - start) / interval + 1 (for flexible
   groups this is the maximum source-group length)
3. While groups remain to admit or are active:
   a. Fill active slots with admitted groups (up to max_groups_per_batch),
      initializing each GroupState with a partial first record
   b. Build prompts for all active groups using the initial prefix or generated history
   c. Generate completions for all prompts in single LLM batch call
   d. Process LLM outputs into per-group Batch objects
   e. For each group:
      - Validate chronological order against group's last timestamp
      - Apply data actions and post-processing checks to every response
      - Cut accepted rows at the series' end (stop timestamp, end marker, or length cap)
      - Retain one validated response (deterministic: most accepted rows, or one that jumped
        past the stop; flexible: first with an end marker, else first valid) and empty the others
      - Update group state (history, last_timestamp) from accepted rows only
      - Deterministic: check if stop timestamp reached (marks group complete)
      - Flexible: check for an accepted final-row marker or the length limit
      - Track low valid fraction; fail group after max retries
   f. Remove completed/failed groups from active list
   g. Save progress snapshots if thresholds are met
   h. If any group completed or failed in this batch, log the job-wide
      "Generation Summary" and "Error Statistics" tables
   i. Log the "Batch Progress" and "Overall Progress" tables, and "Group Progress" at debug level
```

### Progress and Error Logs

Time-series generation logs the same structured tables as tabular generation,
through `logger.user.info` with `render_table`, in the same order: summary and
error tables first, progress tables last. Like tabular generation, it also
logs a periodic "Generation in progress" heartbeat and, when generation ends or
fails, the "vLLM generation complete" observability event.

- "Batch Progress", after every batch, describes that batch only: speed,
  duration, samples per prompt, groups finished and unfinished in the batch,
  and token throughput (`tokens_per_second` and `valid_tokens_per_second`).
- "Overall Progress", after every batch, describes the run so far: valid
  records, and completed, failed, remaining, and total groups. With an explicit
  `num_records`, it also reports `target_records` and `progress_fraction`, as
  tabular generation does; with `"auto"`, fixed-shape runs report the expected
  record total instead.
- "Group Progress", after every batch at debug level only: one row per group
  processed in the batch, labeled by group ordinal, never by group value.
  Columns are the status (`Active`, `Completed`, or `Failed`), the kept
  sample's `num_valid_records` and `valid_record_fraction` (as a percentage),
  progress (`accepted/expected` for fixed-shape groups, the accepted row count
  for flexible groups), and retries (consecutive failed batches against
  `patience`, for example `2/3`). Per-batch strike and per-group failure
  details are also logged at debug level.
- "Generation Summary" and "Error Statistics", after every batch in which a
  group completes or fails: the totals for the job so far (see Kept-Sample
  Statistics). Unlike tabular generation, which logs these per batch, the tables
  are cumulative, so a run with many parallel groups is not flooded with tables.
  `use_detailed_logs` controls detailed error messages, as in tabular mode. The
  last table is logged before failed groups' rows are discarded, so it shows
  generation reasons rather than the end-of-run reclassification.

### GroupState Tracking

Each group maintains independent state:

```python
@dataclass
class GroupState:
    group_id: TimeSeriesGroupValue
    prompt_state: RecordPromptState  # Prefix/history prompt state
    expected_records: int          # Based on (stop - start) / interval
    last_timestamp_seconds: int | None
    low_valid_fraction_count: int  # Counter for consecutive bad batches
    completed: bool
    failed: bool
    total_valid_records: int
    total_invalid_records: int
```

### Stopping Conditions

Per-Group Stopping:
- Deterministic completion: A group completes when an accepted record reaches or passes `stop_timestamp` and its accepted rows reach the last timestamp in range. If data actions reject the last in-range rows, the group keeps retrying instead of completing without them.
- Flexible completion: A group completes on the first accepted
  `_is_last_row=true` row or when `_time_idx` reaches the dataset-level safety
  cap.
- Single-series target: With an explicit `num_records`, a single ungrouped
  series also completes once its accepted rows reach it. Rows accepted in the
  same batch are kept, so it can end slightly above the target. With `"auto"`, a
  flexible series still has to generate its final-row marker.
- Failure (low valid fraction): A group fails after `config.generation.patience` consecutive batches where invalid fraction >= `config.generation.invalid_fraction_threshold`. Failed groups produce no synthetic data; rows they accepted earlier are discarded.

Global Stopping:
- Natural completion: No group is active and no more are admitted, either
  because every group was tried or because the `num_records` target was reached
  (see Output Size).
- Per-group retry state is authoritative. A zero-valid result for one group does
  not trigger the generic global no-record stop while other parallel groups can
  still progress.
- With `"auto"`, the final status is `complete` only when every group completes;
  if any group fails, the status is `incomplete`, and the run logs completed
  groups out of all groups.
- With an explicit `num_records`, the final status is `complete` when the rows
  of completed groups reach it, and the run logs generated and requested
  records. A run below it is a shortfall with status `incomplete`.
- A failed single ungrouped sequence keeps no records, so the message says how
  many records it had accepted before failing.
- Generating again into the same workdir overwrites earlier output when the
  new run finishes, as for other generation modes. This includes the flexible
  artifacts `raw_generations.jsonl`, `flexible_timeseries_metrics.json`, and
  `synthetic_data_internal.csv`; a run that fails partway leaves them intact.

### Output Size

`generation.num_records` sets how many rows time-series generation outputs. It
must be positive, and an explicit number must not exceed the training row count;
preflight checks this before training, and resumed generation checks it again
against the cached training split.

- `"auto"` (default): every training group is generated in full, in training
  order.
- Single ungrouped series: the series stops once its accepted rows reach
  `num_records`. Rows accepted in the batch that reaches it are kept, so it can
  return slightly more than requested. It can return fewer if the time range or
  final-row marker ends it first, which is a shortfall.
- Grouped data: a target. Groups are drawn in random order without replacement
  and generated in full; groups are never cut short. No new group starts once
  the rows of completed groups plus the expected rows of groups in progress
  reach the target, and the groups in progress finish. The output can therefore
  exceed the target by part of a group: for a target of 100, groups of 35, 40,
  and 30 rows return 105 rows. The expected rows of a group do not depend on how
  far it has run, so long flexible groups are neither favored nor dropped. A
  failed group's rows are discarded and the next group is drawn. A run that
  tries every group without reaching the target is a shortfall.
- New group IDs are never generated, which is why `num_records` cannot exceed
  the training data.

### Progress Checkpoints

Partial results are saved at 25%, 50%, and 75% of the expected output: the total expected records across all groups, at most `num_records`.

---

## Record Validation

Validation occurs at two levels:

### 1. Record-Level Validation (record_utils.py)

The `TimeSeriesDataProcessor` uses `extract_and_validate_timeseries_records()`:

```python
def extract_and_validate_timeseries_records(
    jsonl_string: str,
    schema: dict,
    time_column: str,
    interval_seconds: int | None,
    time_format: str,
) -> tuple[list[dict], list[str], list[tuple[str, str]]]:
```

Validation Steps:
1. Parse JSON and validate against schema.
2. Check for large number issues.
3. Verify timestamp column exists.
4. Parse timestamp using the specified format.
5. If interval_seconds is provided: Validate sequential increment.
   - Handles day rollovers (adds 24h offset when timestamp wraps).
   - Rejects records if interval doesn't match expected step.
6. Early termination: Stops at first invalid record (streaming validation).

### 2. Batch-Level Chronological Validation (timeseries_backend.py)

After record-level validation, the backend performs per-group chronological checks using `_check_chronological_for_group()`:

```python
def _is_chronological_for_group(self, records: list[dict], group_state: GroupState) -> bool:
    """Check if records continue from the group's last timestamp."""
    if not records:
        return False

    first_record = records[0]
    timestamp_seconds = self._parse_timestamp_seconds(first_record.get(self._time_column))

    if group_state.last_timestamp_seconds is not None:
        expected_ts = self._advance_expected_time(group_state.last_timestamp_seconds)
        if timestamp_seconds != expected_ts:
            return False

    return True
```

Key Design Decision: If records don't continue from the group's last timestamp, all records in that response are moved to `invalid_records` with an "Out-of-order time step" error, and the response is discarded. This is done per-group during `_process_group_result()`.

---

## Evaluation Metrics (In Progress)

### Autocorrelation Similarity

Located in `src/nemo_safe_synthesizer/evaluation/components/autocorrelation_similarity.py`.

Purpose: Measures how well the synthetic data preserves temporal autocorrelation patterns from the reference data.
It compares training and synthetic autocorrelation profiles for each shared group and numeric column, discounts differences explained by sampling noise, and averages the pair similarities into a 0--10 score.
See `docs/user-guide/time-series-metrics/autocorrelation-similarity.md` for the full calculation.

### Rolling Stats Similarity

Located in `src/nemo_safe_synthesizer/evaluation/components/rolling_stats_similarity.py`.

This metric measures whether the local average (rolling mean) and local spread (rolling standard deviation) of synthetic sequences change from beginning to end like the training sequences.
It averages both rolling statistics over ten aligned segments of each shared group and numeric column, discounts differences explained by chance, and averages the pair similarities into a 0--10 score.
Datasets with fewer than 1,000 data points (training rows in the evaluated groups times evaluated numeric columns) get no score, and fewer than 5,000 get a note that the score can change between runs.
See `docs/user-guide/time-series-metrics/rolling-stats-similarity.md` for the full calculation.

### Window Membership Inference Protection

Located in `src/nemo_safe_synthesizer/evaluation/components/window_group_mia.py`.

Purpose: Measures privacy by checking whether the synthetic data sits closer to stretches of the training sequences than to stretches of holdout sequences it never saw.
It compares short windows of consecutive values, across the numeric columns, from training and holdout groups with their nearest synthetic window, and scores the log ratio of their flag rates after discounting chance on a 0--10 scale.
The score needs grouped data and a holdout of at least two whole groups. Without them, only copy diagnostics are reported (see the guide's [When the score is available](../../docs/user-guide/time-series-metrics/window-membership-inference-protection.md#when-the-score-is-available)).
It is reported on its own and is not part of the Data Privacy Score.
See `docs/user-guide/time-series-metrics/window-membership-inference-protection.md` for the full calculation.

Auto-Enable: When `is_timeseries=True`, time-series evaluation runs even without explicit evaluation config.

### Integration with Multimodal Report

The multimodal report runs every component in `TIME_SERIES_COMPONENTS` (in `multimodal_report.py`) when time-series evaluation is enabled, and renders each as a card in the Time-Series Metrics panel, or in the Data Privacy section's Protection Metrics panel when its `report_section` is `"data_privacy"`.
It is enabled by default when `is_timeseries=True`, and can be turned off with `evaluation.time_series.enabled: false`.

Shared pieces every time-series metric uses:

- `evaluation/components/time_series_common.py`: the `TimeSeriesComponent` base class with the card attributes, plus grouping column resolution, value column selection, shared-group sampling, and per-group and per-column summaries. It also holds `evaluate_pairs`, the evaluation flow for metrics that score each group and column pair, and the helpers that convert values to floats with gaps.
- `evaluation/components/time_series_common_figures.py`: the Pair scores chart, the column order the charts share, and column label shortening.
- `evaluation/assets/jinja/components/time_series_charts.j2`: `comparison_notes` and `chart_grid` macros for the card body.
- `TimeSeriesValueColumnCheck` in `preflight/checks/dataframe.py`: validates `value_columns` for every `TimeSeriesMetricParameters` field.

### Adding a time-series metric

1. Add a `TimeSeriesMetricParameters` subclass with a `metric_label` to `config/evaluate.py`, and a field for it on `TimeSeriesEvaluationParameters`. Preflight then validates its `value_columns` with no further code.
2. Write the component as a `TimeSeriesComponent` subclass, using `time_series_common` for grouping, column selection, and group sampling. A metric that scores each group and column pair passes its pair scorer to `evaluate_pairs`. Set its card attributes, including `report_section` when the card belongs under Data Privacy, set `metric_key`, add a metric model with typed `details` to `Metrics` in `config/evaluation_report_data.py` with a `None` default so data saved before it existed still loads, build it from the component in `build_report_data` in `evaluation/report_data.py`, parametrize the subclass with that model (`TimeSeriesComponent[YourMetric]`), and build its figures in `report_context` with `figure_rows` from the exported `details`.
3. Write its card template from the `time_series_charts.j2` macros, and add its tooltip keys to `evaluation/assets/text/multi_modal_tooltips.py`.
4. Add the component class to `TIME_SERIES_COMPONENTS`.
5. Export the score: a `SafeSynthesizerSummary` field and its `eval/` W&B key in `config/external_results.py`, and an entry in `_REPORT_SCORE_FIELDS` in `results.py`.
6. Document it: a guide under `docs/user-guide/time-series-metrics/`, its `mkdocs.yml` nav entry, and its paragraphs in `docs/product-overview/evaluation.md`, `docs/user-guide/configuration.md`, and `docs/user-guide/running.md`.

---

## Usage Examples

### Running the Pipeline

Use the `safe-synthesizer run` command with a config file and data URL:

```bash
EXPORT SHARED_DIR=/lustre/fsw/portfolios/nemotron/projects/nemotron_data_dev/users/kendrickb/shared_safe_synthesizer/configs
uv run safe-synthesizer run --config $SHARED_DIR/smollm_grouped-utility.yaml --data-source $SHARED_DIR/synthetic_kpi_qoe_policy_dataset.csv
```

### Example Configuration (Grouped Time Series)

```yaml
data:
  group_training_examples_by: Cell_ID
  holdout: 0

time_series:
  is_timeseries: true
  timestamp_column: Timestamp
  timestamp_interval_seconds: null  # Will be inferred
  timestamp_format: null            # Will be inferred
  start_timestamp: null             # From data
  stop_timestamp: null              # From data

generation:
  enforce_timeseries_fidelity: true
  invalid_fraction_threshold: 0.95
  num_records: auto  # every group; set a number to target the output size
  patience: 1
  temperature: 0.8

training:
  batch_size: 1
  gradient_accumulation_steps: 8
  pretrained_model: HuggingFaceTB/SmolLM3-3B
```

### Single Time Sequence (No Group Column)

For single-sequence time series, simply omit the `group_training_examples_by` parameter. The system will automatically add a pseudo-group column internally.

```yaml
data:
  # No group_training_examples_by - treated as single sequence

time_series:
  is_timeseries: true
  timestamp_column: timestamp
  timestamp_interval_seconds: 60  # Or let it be inferred
```

---

## Design Decisions & Rationale

### 1. Unified Grouped Architecture

Decision: All time series (including single-sequence) use the grouped architecture via a pseudo-group column.

Rationale:
- Single code path simplifies maintenance and testing.
- Single-sequence is just 1 group, no special-casing needed.
- Parallel generation optimizations apply to all cases.

### 2. Multiple Samples per Prompt

Decision: Generate 5 samples per prompt and keep one per group.

Rationale:
- Time series generation is more constrained than tabular.
- Multiple samples increase the chance of getting a valid continuation.
- Deterministic groups keep the sample with the most valid records; a longer
  valid sequence moves toward the fixed stop timestamp.
- Flexible groups keep the first sample that ends with an accepted final-row
  marker, otherwise the first valid sample. Choosing the sample with the most
  valid records would favor samples that continue past the point where the
  group should end, so sample order is used instead of length.

### 3. Parallel Group Generation

Decision: Process multiple groups simultaneously in the same batch.

Rationale:
- GPU utilization is maximized.
- Independent groups have no cross-dependencies.
- Reduces total wall-clock time significantly.

### 4. Consistent Start/Stop Across Groups

Decision: Require all groups to have identical start and stop timestamps.

Rationale:
- Simplifies generation logic (fixed expected_records per group).
- Many real-world applications have synchronized sensors.
- Future: Could relax this for asynchronous time series.

### 5. Random Token Budget for Training

Decision: Sample token budget from [70%, 100%] of max for training examples.

Rationale:
- Prevents overfitting to fixed sequence lengths.
- Creates variable-length examples for robustness.
- 100% used for validation for consistency.

### 6. Single-Group Examples

Decision: Each training example contains records from exactly one group.

Rationale:
- Ensures model learns patterns within a group's sequence.
- Prevents cross-group contamination during training.
- Sequence continuation across example boundaries is natural.

### 7. Time-Range Based Generation

Decision: Each group's length is determined by its time range and interval, or
its final-row marker, not by a target count. `num_records` chooses how many
groups to generate, and can end a single series early.

Rationale:
- Ensures complete time coverage for each generated group.
- Groups complete when stop timestamp is reached.
- Keeping every row already generated, instead of cutting at the target, keeps
  grouped series whole, at the cost of a small overshoot.

---

## Next Steps

- Support for variable/irregular intervals — Planned via `timestamp_validation_mode` (see below).
- More testing on datasets and different models
- Compare NSS to other models
- Add more unit tests

### Timestamp Validation Mode (Planned)

> ⚠️ Not Yet Implemented — This section describes planned functionality.

The `timestamp_validation_mode` parameter controls how timestamps are handled during training and generation. This is particularly useful for time series with varying/irregular intervals where enforcing a fixed interval is not possible.

| Mode | Training Behavior | Generation Behavior | Use Case |
|------|-------------------|---------------------|----------|
| `ignore` | Exclude timestamp column from training and generation | Generate only non-timestamp columns | When temporal order matters but exact timestamps don't |
| `replace` | Exclude timestamp column from training | Generate rows, then add timestamps post-hoc | When you need specific timestamps but model shouldn't/couldn't learn them |
| `strict` | Include timestamp column, capture exact values | Enforce generated timestamps match training distribution | The temporal context is significant for the model to learn |

---

## File Reference

| File | Purpose |
|------|---------|
| `config/time_series.py` | Time series configuration parameters |
| `config/evaluate.py` | Evaluation config including ACF parameters |
| `training/timeseries_preprocessing.py` | Preprocessing and validation logic |
| `data_processing/assembler.py` | `SequentialExampleAssembler` class for time series |
| `data_processing/record_utils.py` | `extract_and_validate_timeseries_records()` |
| `generation/processors.py` | `TimeSeriesDataProcessor` class |
| `generation/timeseries_backend.py` | `TimeseriesBackend` generation class |
| `evaluation/components/autocorrelation_similarity.py` | ACF evaluation metric |
| `evaluation/components/rolling_stats_similarity.py` | Rolling statistics evaluation metric |
| `evaluation/components/window_group_mia.py` | Window membership inference protection metric |
| `evaluation/components/time_series_common.py` | Component base class, pair evaluation flow, and grouping, column, and value helpers shared by time-series metrics |
| `evaluation/components/time_series_common_figures.py` | Pair scores chart and column order shared by time-series metrics |
| `llm/metadata.py` | Typed time-series group registry and source column order |
| `defaults.py` | `PSEUDO_GROUP_COLUMN` constant |
