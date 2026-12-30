<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Conditional Generation

!!! warning "Beta"
    Conditional generation is in beta. This release generates tabular and
    static requests. Continuation and trajectory requests are coming in a
    later release. APIs and behavior may change between releases.

Conditional generation asks a trained model for records that hold values you
choose. You write those values in a request dataset, one row per record or
sequence step, and the model generates the columns you leave out. Before any
model loads, NSS checks the whole request against the trained model and stops
with a list of every problem it finds.

The model must be trained with `training.use_shuffled_order: true`. See
[Shuffled column order](configuration.md#shuffled-column-order).

For worked requests in every mode, with the errors NSS reports, see
[Conditional Generation Examples](conditional-generation-examples.md).

## Run a Request

Set the request on a generation-only run from a trained model. Training runs
reject it.

=== "CLI"

    ```bash
    safe-synthesizer run generate \
      --run-path ./safe-synthesizer-artifacts/myconfig---mydata/2026-01-15T12:00:00 \
      --generation__conditional_dataset request.csv
    ```

=== "SDK"

    ```python
    from pathlib import Path

    import pandas as pd

    from nemo_safe_synthesizer.cli.artifact_structure import Workdir
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    request = pd.DataFrame({"segment": ["premium", "standard"], "region": ["Denver", "Seattle"]})
    workdir = Workdir.from_path(Path("./safe-synthesizer-artifacts/myconfig---mydata/2026-01-15T12:00:00"))
    synthesizer = SafeSynthesizer(workdir=workdir).with_conditional_dataset(request).load_from_save_path()
    synthesizer.generate()
    ```

=== "Config reference"

    ```yaml
    generation:
      conditional_dataset: request.csv
    ```

The CLI and configuration take a path or URL to a CSV, Parquet, JSON, or JSONL
file. The SDK also takes a pandas DataFrame, which stays in memory and is not
written to the saved configuration. Set the request in one place. A run that
sets it both ways stops with an error.

## Write a Request

A request uses the original training column names, in any order. Every row
supplies the same columns.

```csv
segment,region
premium,Denver
standard,Seattle
premium,Seattle
```

This request holds `segment` and `region` on three records, and the model
generates every other column.

Each supplied cell is a value to hold. An empty cell asks for a missing value
in that column, which works only when the column had missing values in
training.

Supplied values must match what the model saw in training:

- Categories must be ones from training. NSS treats a column as a set of
  categories when it has a small number of distinct values for its row count.
- Numbers must fall within the training range. A number the training data
  never had is fine when it is inside that range.
- Text must fall within the training lengths.

New combinations of supported values are fine. A request can ask for a
segment and region pair that never appeared together in training.

Leave out the columns NSS adds during training, such as `_time_idx` and
`_is_last_row` in time series. A request supplies only original columns.

## How NSS Reads a Request

NSS reads every request in one mode, chosen once from its columns and rows.
The mode covers the whole request, including every group in a grouped time
series.

```mermaid
flowchart TD
    request["Request"] --> timeseries{"Model trained on time series?"}
    timeseries -- No --> tabular["Tabular"]
    timeseries -- Yes --> allcolumns{"Request has every training column?"}
    allcolumns -- Yes --> continuation["Continuation"]
    allcolumns -- No --> multirow{"Any sequence with more than one row?"}
    multirow -- No --> static["Static"]
    multirow -- Yes --> trajectory["Trajectory"]
```

| Mode | When | What the request asks for | Status |
|------|------|---------------------------|--------|
| Tabular | The model was trained without time series | One record per request row, holding that row's values | Available in beta |
| Static | Time series, some training columns, one row per sequence | Values that hold on every row of the sequence while time advances | Available in beta |
| Continuation | Time series, every training column | Observed history, which generation continues after its last row | Coming soon |
| Trajectory | Time series, some training columns, several rows in at least one sequence | One row per request row, each holding its values at its own step | Coming soon |

NSS checks continuation and trajectory requests the same way as the others,
and stops before generation starts.

Three rules decide between the time-series modes:

- A request with every training column is continuation, even with one row or
  with empty cells. Empty cells in that history are observed missing values.
- A request with some training columns and one row per sequence is static.
- When any sequence has more than one row, the whole request is a trajectory.
  Sequences with a single row become one-step trajectories.

The run log names the mode and the reason before generation starts, so you can
check that NSS read the request the way you meant.

Models trained on grouped data without time series
(`data.group_training_examples_by` without `time_series.is_timeseries`) do not
accept requests. Retrain them as time series, or without grouping.

## Time-Series Requests

Grouped time series need the group column on every row, with groups from the
training data. A request can't start a new group.

Static, trajectory, and continuation requests also need at least one value
column besides the group and timestamp columns.

When the training data has a timestamp or order column, trajectory and
continuation rows include it:

- Each row in a sequence has its own timestamp.
- Rows list each sequence in time order.
- Rows list every step. A trajectory with turns 1, 2, and 5 fails, and the
  error names turns 3 and 4.

A static request can leave out the timestamp to start at the beginning of the
sequence.

When every training sequence shares one start, stop, and interval, requested
timestamps must be ones from training. For daily training data from January 1
to January 10, a request can start on January 4, and a request that starts on
January 15 fails. When training sequences differ in length or spacing,
timestamps only need to follow the training format and order, plus any
interval set in `time_series.timestamp_interval_seconds`.

When the training data has no timestamp column, a request starts at the
beginning of the sequence and its rows follow in order.

Continuation history must end before the end of the training sequences, so
generation has room to continue.

## What a Request Returns

This release generates tabular and static requests. Continuation and
trajectory requests are not supported in this release. NSS reads and checks
them, then stops before generation starts.

### Tabular Requests

A tabular request returns one generated record per request row, in request
order. Each record holds the values its row supplies exactly, including
requested missing values, and the model generates the other columns. The
request sets the output size, so NSS ignores `generation.num_records` for
conditional requests. Repeated request rows are separate requests and give
independent records.

NSS keeps a generated record only when it passes the same checks as ordinary
generation and still holds every supplied value after post-processing.
Each round samples several candidates for every row that still needs a
record, and more of them as fewer rows remain. NSS stops after
`generation.patience` rounds in a row that complete no new row. Raise it to
give hard rows more rounds.

When any row can't be generated, the run fails and saves no synthetic data.
The error lists each row that failed and why its last record was rejected:

```text
Conditional generation completed 2 of 3 requested rows, so no synthetic data was saved.
- Row 2: No valid record held the requested values in 64 attempts. Last rejection: Invalid field value.
```

### Static Requests

A static request returns one generated sequence for each request row. Every
generated row of a sequence holds that row's supplied values, and an empty
cell stays missing on every row. Time advances from the requested timestamp,
or from the beginning of the training sequences when the request leaves out
the timestamp.

```csv
date,sensor_type
2026-01-04,indoor
```

For daily sensor data from January 1 to January 10, this request returns
seven rows, January 4 through January 10, each with `sensor_type` set to
`indoor`. The model generates `temp_c` and `humidity_pct` on every row.

A sequence ends the way ordinary time-series generation ends:

- When every training sequence shares one start, stop, and interval, a
  sequence runs to the training stop timestamp.
- When training sequences differ in length or spacing, a sequence runs until
  the model writes its last row, up to the length of the longest training
  sequence.

NSS generates only the groups in the request, and `generation.num_records`
does not change how many rows a static request returns. NSS keeps a generated
row only when every supplied value still holds after post-processing. When a
sequence can't produce its next row within the retry limit set by
`generation.patience`, the run fails and saves no synthetic data. The error
lists each incomplete sequence with its request row, group, and reason:

```text
Conditional generation completed 1 of 2 requested sequences, so no synthetic data was saved.
- Row 2, group 'S2': Generation stopped after 3 of 7 rows; the last rejected row changed 'sensor_type'.
```

## When a Request Fails

NSS checks the whole request before any model loads. When something is wrong,
the run stops and lists every problem with its row, column, group, and fix:

```text
The conditional request has 1 problem, so generation did not start.
- Row 2, column 'region': 'Boston' is not a value the model saw in training. Use one of: 'Austin', 'Denver', 'Seattle'.
```

Row numbers count request rows after the header. The CLI prints the problems
and exits with status 1. The SDK raises `ConditionalRequestError`, whose
`issues` attribute holds each problem with its `code`, `row`, `column`,
`group`, `message`, and `remedy`.

Problems are reported in stages. A request with an unknown column is reported
for its columns first, and its cells are checked once the columns are fixed.
