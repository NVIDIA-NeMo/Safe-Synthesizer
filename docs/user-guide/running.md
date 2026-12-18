<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Running Safe Synthesizer

Full reference for pipeline execution. For a quick first run, see
[Getting Started](getting-started.md). For parameter tables, see
[Configuration Reference](configuration.md). For environment variables, see
[Environment Variables](environment.md).

---

## Configuration Interfaces

NeMo Safe Synthesizer has two ways to run the pipeline and four-and-a-half ways to configure it.

Two ways to run:

- `safe-synthesizer` CLI -- the command-line application
- Python SDK -- the [`SafeSynthesizer`][nemo_safe_synthesizer.sdk.library_builder.SafeSynthesizer] builder, for use in scripts, notebooks, and services

Four-and-a-half ways to configure:

- YAML config file -- a portable, versionable snapshot of parameters; passed to the CLI via `--config` or loaded in the SDK with [`SafeSynthesizerParameters.from_yaml()`][nemo_safe_synthesizer.config.parameters.SafeSynthesizerParameters]
- CLI flags -- `--generation__num_records 10000`, `--privacy__dp_enabled true`; override the YAML file when both are provided
- Python SDK builder calls -- `.with_generate(num_records=10000)`, `.with_differential_privacy(dp_enabled=True)`; override the YAML file when both are used
- [Dataset registry](#dataset-registry) -- a YAML file (passed via `--dataset-registry`) that defines named datasets and their parameter overrides so you can refer to them by name in the CLI
- Environment variables (the half) -- control infrastructure only: artifact paths, logging, model cache locations, WandB mode. They do not set synthesis parameters like learning rate or record count

The asymmetry matters: YAML and environment variables are *configuration only* -- they don't invoke the pipeline. CLI and SDK are *run and configure* -- they set parameters and execute.

All configuration surfaces share the same underlying [Pydantic](https://docs.pydantic.dev/) parameter models defined in `src/nemo_safe_synthesizer/config/`. The `__` syntax used in CLI flags (e.g. `--privacy__dp_enabled true`) mirrors the nested structure of those models: `privacy` is the config section, `dp_enabled` is the field. Setting a parameter via YAML, CLI flag, or SDK call resolves to the same field in the same model.

Exactly what avenues of configuration are available, and thus how precedence is resolved, depends on how you run the pipeline. Settings are resolved in this order, from highest (first) to lowest priority (last):

- CLI: `CLI flags` > `dataset registry` > `YAML config file` > `model defaults`
- SDK: `Python SDK builder calls` > `YAML config file` > `model defaults`

See [Configuration Precedence](configuration.md#configuration-precedence) for details.

The same run, three ways -- 10,000 records with DP-SGD:

=== "CLI"

    ```bash
    safe-synthesizer run \
      --data-source data.csv \
      --generation__num_records 10000 \
      --privacy__dp_enabled true \
      --privacy__epsilon 8.0
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("data.csv")
        .with_generate(num_records=10000)
        .with_differential_privacy(dp_enabled=True, epsilon=8.0)
    )
    synthesizer.run()
    ```

=== "Config reference"

    ```yaml
    # config.yaml
    generation:
      num_records: 10000
    privacy:
      dp_enabled: true
      epsilon: 8.0
    ```

    ```bash
    safe-synthesizer run --config config.yaml --data-source data.csv
    ```

---

## Running the Pipeline

The pipeline runs five stages in sequence. PII replacement is on by default as a pre-processing step; disable it with `--no-replace-pii` (CLI) or `.with_replace_pii(enable=False)` (SDK).

```mermaid
flowchart LR
    data[Data Input] --> pii["PII Replacement<br/>(on by default)"]
    pii --> train["Training<br/>LoRA fine-tune"]
    train --> gen["Generation<br/>vLLM sampling"]
    gen --> eval["Evaluation<br/>SQS + DPS report"]
```

Run the full end-to-end pipeline in one step:

=== "CLI"

    ```bash
    safe-synthesizer run \
      --config config.yaml \
      --data-source data.csv \
      --artifact-path ./artifacts
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer
    synthesizer = SafeSynthesizer().with_data_source("data.csv")
    synthesizer.run()

    results = synthesizer.results
    ```

You can also run stages individually:

- `safe-synthesizer run train` -- train only, saves the adapter
- `safe-synthesizer run generate` -- generate only (use `--auto-discover-adapter` or `--run-path`)
- `safe-synthesizer run replace-pii` -- replace PII in the complete input without entering the synthesis pipeline
- `safe-synthesizer run replace-pii --plan-only` -- resolve a reusable PII replacement configuration without
  replacing rows
- SDK stepwise: `process_data()` → `train()` → `generate()` → `evaluate()`

## Pre-flight Validation

Use `--validate` to check your dataset and configuration before committing to
a full run. Pre-flight catches configuration mistakes, missing columns, token
budget overflows, and GPU issues in seconds -- before the pipeline downloads
models or starts training. See [`run --validate`](#run-validate) in CLI
Commands for the full reference.

---

## Using YAML Config Files

A `config.yaml` file is optional for the CLI and SDK. When omitted, model
defaults apply. When provided, CLI flags and SDK builder calls override the
values from the file.

### CLI

Pass `--config` to load a base config, then override individual fields with
`--key__subkey value` syntax:

```bash
# All defaults, no config file
safe-synthesizer run --data-source data.csv

# Config file as base, override two fields
safe-synthesizer run \
  --config config.yaml \
  --data-source data.csv \
  --training__learning_rate 0.001 \
  --generation__num_records 2000
```

### SDK

Pass a [`SafeSynthesizerParameters`][nemo_safe_synthesizer.config.parameters.SafeSynthesizerParameters] loaded from YAML as the seed, then use
`with_*` calls to override specific sections:

```python
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer
from nemo_safe_synthesizer.config import SafeSynthesizerParameters

# Load base config from file, override generation settings
config = SafeSynthesizerParameters.from_yaml("config.yaml")
synthesizer = (
    SafeSynthesizer(config)
    .with_data_source("data.csv")
    .with_generate(num_records=2000, temperature=0.8)
)
synthesizer.run()
```

`with_*` keyword arguments take precedence over whatever is in the YAML file.
Fields you don't pass keep their values from `config`, and so do sections not
mentioned in the builder call.

See [Configuration Reference -- CLI Override Syntax](configuration.md#cli-override-syntax)
for the full override precedence rules.

---

## CLI Commands

Print the installed version and exit:

```bash
safe-synthesizer --version
```

```bash
safe-synthesizer --help
```

### `run` -- Execute the Pipeline

Without a subcommand, `run` executes the full end-to-end pipeline (data processing,
PII replacement, training, generation, evaluation). PII replacement is on by default.

```bash
safe-synthesizer run --config config.yaml --data-source data.csv
```

#### Common Options

These options apply to `run`, `run train`, `run generate`, and `run replace-pii`.
Only `--data-source` is required for new runs; all others have defaults or are
optional.

| Option | Env var | Default | Description |
|--------|---------|---------|-------------|
| `--config` | `NSS_CONFIG` | (model defaults) | Path to YAML config file; omit to use all model defaults |
| `--data-source` | -- | (required) | Dataset path, URL, or name from `--dataset-registry` |
| `--artifact-path` | `NSS_ARTIFACTS_PATH` | `./safe-synthesizer-artifacts` | Base directory for all runs |
| `--run-path` | -- | -- | Explicit run directory (for `run generate`, must point to an existing trained run) |
| `--output-file` | -- | -- | Path to output file; `run replace-pii` writes Parquet when it ends in `.parquet`, and CSV otherwise |
| `--log-format` | `NSS_LOG_FORMAT` | `plain` (TTY) / `json` (non-TTY) | Console log format -- auto-detected from TTY; accepts `plain` or `json` |
| `--log-file` | `NSS_LOG_FILE` | -- | Log file path (defaults to run directory) |
| `--log-color` / `--no-log-color` | `NSS_LOG_COLOR` | auto | Colorize console output (auto-detected from TTY) |
| `--wandb-mode` | `NSS_WANDB_MODE` | `disabled` | WandB mode (`online`, `offline`, `disabled`) |
| `--wandb-project` | `NSS_WANDB_PROJECT` | -- | WandB project name |
| `--wandb-upload-evaluation-report` / `--no-wandb-upload-evaluation-report` | `NSS_WANDB_UPLOAD_EVALUATION_REPORT` | `true` | Control evaluation HTML and artifact publishing |
| `--dataset-registry` | `NSS_DATASET_REGISTRY` | -- | Dataset registry YAML path/URL |
| `--inference-endpoint-url` | `NSS_INFERENCE_ENDPOINT` | -- (local vLLM server) | OpenAI-compatible endpoint for PII plan discovery; a non-loopback URL sends planning data to that service ([details](environment.md#where-planning-requests-go)) |
| `--inference-api-key` | `NSS_INFERENCE_KEY` | -- | API key for the PII inference endpoint |
| `--inference-timeout-seconds` | `NSS_INFERENCE_TIMEOUT` | local profile's timeout, else `60` | Per-request PII inference timeout, including model reasoning |
| `--inference-request-options` | `NSS_INFERENCE_REQUEST_OPTIONS` | local profile's options, else none (server defaults) | JSON object of fields for each PII inference request; overrides a profile's options field by field |
| `--inference-model-id` | `NSS_INFERENCE_MODEL` | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` locally; required with an endpoint | Model ID for PII inference; without an endpoint, selects the bundled local profile |
| `--inference-local-profile` | `NSS_INFERENCE_LOCAL_PROFILE` | -- | Custom profile YAML, or bundled profile name, for the local vLLM server used for PII planning ([details](customize-pii-replacement.md#local-inference-server)) |
| `-v` / `-vv` | -- | -- | Verbose logging (`-v` debug, `-vv` debug + dependencies) |

#### Synthesis Parameter Overrides

Any synthesis parameter can be overridden on the command line using
`--section__field` syntax (e.g., `--training__learning_rate 0.001`).
See [Configuration Reference -- CLI Override Syntax](configuration.md#cli-override-syntax)
for the full syntax, examples, and precedence rules.

List-valued parameters accept repeated flags, comma-separated values,
bracketed values, or JSON arrays:

```bash
# Repeated flags (recommended)
safe-synthesizer run --data-source data.csv \
  --preflight__disabled_checks timeseries.shape \
  --preflight__disabled_checks gpu.vram

# Equivalent single-flag forms
safe-synthesizer run --data-source data.csv \
  --preflight__disabled_checks 'timeseries.shape,gpu.vram'
safe-synthesizer run --data-source data.csv \
  --preflight__disabled_checks '[timeseries.shape, gpu.vram]'
safe-synthesizer run --data-source data.csv \
  --preflight__disabled_checks '["timeseries.shape", "gpu.vram"]'
```

Use repeated flags when values may contain commas or brackets; each repeated
argument is preserved as one list item. In a single comma-separated argument,
escape a literal comma as `\,`, for example
`--evaluation__mia_excluded_columns 'last\, first,account_id'`. To preserve
literal brackets in a single value, escape them as `\[customer\]` or use a
JSON string array such as `'["[customer]"]'`. Lists of structured objects
require JSON: repeat the flag with one JSON object per item or pass one JSON
array.

### `run train`

Train only -- saves the adapter without generating or evaluating.

```bash
safe-synthesizer run train --config config.yaml --data-source data.csv
```

Accepts the same common options and synthesis parameter overrides as `run`.

### `run generate`

Generate only -- requires a previously trained adapter.

```bash
safe-synthesizer run generate \
  --config config.yaml \
  --data-source data.csv \
  --auto-discover-adapter

# Or specify an explicit run path
safe-synthesizer run generate \
  --config config.yaml \
  --data-source data.csv \
  --run-path ./safe-synthesizer-artifacts/myconfig---mydata/2026-01-15T12:00:00
```

| Option | Description |
|--------|-------------|
| `--auto-discover-adapter` | Find the latest trained adapter in the artifact directory |
| `--run-path` | Explicit path to a previous run's output directory |
| `--wandb-resume-job-id` | WandB run ID to resume (or path to file containing the ID) |

Accepts the same common options and synthesis parameter override syntax as `run`.

!!! note "Override scope on resume"
    `run generate` reloads the trained run's saved configuration. Only
    `generation` and `evaluation` overrides (and `emit_telemetry`) supplied via
    `--config` or `--section__field` flags take effect; fields you do not set
    keep their saved values. `training`, `data` (time-series settings included), and `privacy`
    are always inherited from the trained run and cannot be changed at generate
    time, since they describe how the adapter was produced.

### `run replace-pii`

Replace PII in the complete input without holdout, training, generation, or
evaluation:

```bash
safe-synthesizer run replace-pii \
  --config config.yaml \
  --data-source data.csv \
  --output-file pii_replaced.csv
```

Add `--plan-only` to write every column's resolved settings for review without
replacing any rows. Both forms write `column_settings.yaml` and
`safe-synthesizer-config.yaml`, whose `data.columns` names it, to the run
directory. See
[Customizing PII Replacement](customize-pii-replacement.md#review-and-reuse-the-column-settings)
for the review workflow and SDK equivalents.

### `run --validate`

Validate your dataset and configuration without starting training or
downloading model weights. The tokenizer and model config may still be
fetched from the Hugging Face cache (needed for token-budget checks).
Available on `run` and `run train`.

```bash
safe-synthesizer run --data-source data.csv --validate
```

Pre-flight runs the following core checks, grouped by stage. Stages
execute in order (`config` → `dataframe` → `metadata` → `advisory`).

| Check name | Stage | What it validates |
|-------|-------|-------------------|
| `gpu.cuda` | config | PyTorch is importable and a CUDA GPU is visible |
| `env.inference` | config | Validates the PII planning endpoint and hosted authentication, or that the local vLLM server can run, when LLM classification will run |
| `env.hf_model_availability` | config | The pretrained model reference is usable locally or can be fetched from Hugging Face; warns about a missing HF token only when online HF access may be needed |
| `dataset.size` | dataframe | Training split meets the hard minimum row count |
| `columns.groupby` | dataframe | `group_training_examples_by` column is present and has no nulls |
| `columns.orderby` | dataframe | `order_training_examples_by` column is present and has no nulls |
| `columns.mia_excluded` | dataframe | Every column in `evaluation.mia_excluded_columns` is present |
| `columns.pseudo` | dataframe | Input does not use the reserved `__nss_sequence_id` column name |
| `columns.constant` | dataframe | No column is constant (warning only) |
| `columns.undeclared_pii` | dataframe | Rule-based classification finds no PII, such as email addresses, in a column `data.columns` gives a kept entity type (warning only) |
| `timeseries.timestamp` | dataframe | Timestamp column is present and has no nulls (time-series mode) |
| `timeseries.shape` | dataframe | Timestamps are valid and follow `timestamp_interval_seconds` when it is set (time-series mode) |
| `gpu.vram` | metadata | Free VRAM headroom for the chosen model, quantization load mode, and per-device batch size; emits `low_vram` as a warning and `vram_exceeds_capacity` as an error when the estimate is far above capacity |
| `token_budget` | metadata | Schema prompt, sampled records, and top groups each fit in the model's context window |
| `dataset.row_count` | advisory | Training split is above a comfort threshold (warning only) |
| `training.oversampling` | advisory | Sampling fraction is not extreme (warning only) |

If a non-advisory check produces an error, later checks that declare it
as a `requires` dependency are marked `skipped`. Advisory-stage errors
never gate other checks. For example, a missing group-by column fails
`columns.groupby`; `token_budget` still runs (its schema and sampled-
record branches don't depend on the group-by column), but the
per-group budget branch is skipped automatically when the column is
absent.

Pre-flight runs against the training split produced by `Holdout`, not
the full input dataset. Row-count, oversampling, and
token-budget messages all report on the training partition the model
will actually see. The runtime-info block at the top of the report shows
both the input dataset size and the training-split size so the scope of
each check is unambiguous.

Token budget checks use the same budget computation as the training
assembler, so the numbers pre-flight reports match what assembly will
enforce. Pre-flight samples rows and top groups for tokenization rather
than scanning the full dataset, so a long-tail outlier outside the
sample can still trip a context-length error at assembly time -- see
the best-effort caveat below.

!!! warning "`--validate` is best-effort"

    A clean `--validate` run does not guarantee a full run will succeed.
    Known gaps:

    - PII replacement is skipped in validate mode, so the training split
      that preflight sees is the *pre-replacement* data; replacement text
      can be shorter or longer than the original and shift token budgets.
      If PII replacement alters time-series timestamp or group columns, a
      later training-time invariant check can still fail.
    - Token-budget checks sample rows and top groups -- a long-tail
      outlier outside the sample can still exceed the budget at assembly.
    - VRAM headroom includes a coarse bf16 compute activation term
      (`batch_size` x `metadata.max_seq_length` x width x depth) plus base
      weights using the configured quantization mode; LoRA adapters,
      optimizer state, and attention blocks beyond that shape are not modeled
      tightly. Full training may still OOM.

    Treat `--validate` as a quick fail-fast gate, not a full-run guarantee.

#### Interpreting the Output

The CLI report is split into labeled sections:

- runtime info -- model, input dataset size, training-split size (the partition pre-flight actually checked)
- validation checks -- per-check results with status indicators (`✓` pass, `✗` error, `⚠` warning) and issue codes
- output locations -- artifact directory tree with resolved config and log file paths
- next steps -- a ready-to-copy `safe-synthesizer run` command using the resolved config

Errors block the pipeline. Warnings are informational -- review them, but they
do not prevent a run. When all checks pass, the output includes a follow-up
command:

```text
Run with the resolved configuration:
  safe-synthesizer run --data-source data.csv \
    --config ./safe-synthesizer-artifacts/<project>/<timestamp>/safe-synthesizer-config.yaml
```

The resolved config captures all auto-resolved parameters (rope scaling,
learning rate, record sampling), so the subsequent run uses deterministic
settings.

#### SDK Equivalent

In the SDK, call `process_data(check_only=True)`:

```python
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

nss = SafeSynthesizer().with_data_source("data.csv")
try:
    nss.process_data(check_only=True)
except ParameterError:
    # Preflight surfaced at least one error; the report is populated
    # before the raise so you can inspect it either way.
    pass

report = nss.preflight_report
if report is not None:
    print(f"{len(report.errors)} errors, {len(report.warnings)} warnings")
    for issue in report.errors + report.warnings:
        print(f"[{issue.severity}] {issue.code}: {issue.message}")
```

`process_data(check_only=True)` raises `ParameterError` if any check
produces errors. `nss.preflight_report` is assigned *before* the raise
when the failure comes from preflight itself, so the `try` block above
will always leave a structured report behind for the error path.

Failures that happen *before* preflight runs -- for example a
group-by column that does not exist in the input, which is checked
up-front by `process_data` -- also raise `ParameterError` but leave
`nss.preflight_report` as `None`; always guard on
`report is not None` before indexing into it.

On the CLI, `run --validate` wraps the same call: if preflight
surfaces errors, the full Rich report is rendered before the process
exits non-zero, so users see the same detail they would on a passing
validation rather than only a traceback.

#### Issue Codes

Each issue carries a short code (e.g., `no_gpu`, `schema_exceeds_context`,
`dataset_small`) for programmatic matching. The full table of codes and
severities is in [Troubleshooting -- Pre-flight Validation Codes](troubleshooting.md#pre-flight-validation-codes).

### `artifacts clean`

Delete artifacts from a previous run:

```bash
safe-synthesizer artifacts clean --artifact-path ./safe-synthesizer-artifacts
safe-synthesizer artifacts clean --caches-only   # training cache only
safe-synthesizer artifacts clean --dry-run        # preview what would be deleted
```

| Option | Description |
|--------|-------------|
| `--artifact-path` | Path to artifact directory (defaults to `./safe-synthesizer-artifacts`) |
| `--dry-run` | Preview deletions without actually deleting |
| `--caches-only` | Only delete the training cache, keep everything else |
| `--force` | Skip confirmation prompt |

---

## Data Input

Provide your dataset as a file path, URL, DataFrame (SDK), or dataset
registry name.

Data source options:

- CLI / dataset registry: `--data-source data.csv` -- supports `.csv`, `.json`, `.jsonl`, `.parquet`, `.txt`
- URL: `--data-source https://example.com/data.csv`
- DataFrame (SDK): `.with_data_source(df)` -- supports any format you can load into pandas
- File path (SDK): `.with_data_source("data.csv")` -- supports `.csv`, `.parquet`, `.json` and `.jsonl`; a CSV is read with every cell as text, and a JSON file without type guessing, so a ZIP code such as `"02054"` stays text in both
- Dataset registry name: `--data-source my_dataset` (with `--dataset-registry registry.yaml`)

Load options that would make pandas guess column types are rejected, because they change other
columns too: `dtype`, `converters`, `parse_dates`, `true_values`, `false_values`, `decimal` and
`thousands` for a CSV, and `dtype`, `dtype_backend`, `convert_dates`, `keep_default_dates` and
`date_unit` for JSON. Set a column's type with `value_type`, and its date format with `pattern`, in
`data.columns`, and number separators with `data.locale`.

### Column types

Settings in `data.columns`, such as `value_type` and `pattern`, override these rules.

Safe Synthesizer decides once, when it loads the data, how each column's values are stored. This is the column's value type:

| Value type | Values |
| ---------- | ------ |
| empty | Every value is missing. |
| integer | Whole numbers with no leading zero or `+` sign, such as `12345`. Blanks stay blank. |
| decimal | Plain decimal numbers with at most 15 significant digits. The most decimal places in the column are kept, so `12.5` next to `12.50` is written back as `12.50`. |
| datetime | Dates, date-times or times of day that one format reads and writes back exactly, such as `2024-01-15`, `1/2/1980` or `11:25:00`. NSS never guesses all-digit values such as `20240115` as dates; setting the column's `pattern` in `data.columns`, such as `pattern: '%Y%m%d'`, reads them as dates. |
| text | Anything else, such as ZIP codes like `02054`, names and free text. Lists and dicts, as JSONL and Parquet inputs hold them, become JSON text, such as `["a","b"]`, as a CSV column of JSON text is; the synthetic data has that text. |

A CSV file is read with every cell as text, so values are written back as they appeared:
`02054` stays `02054`, and an integer column with blanks is not written as `12345.0`. Empty
cells and strings such as `N/A`, `NA`, `None` and `nan` count as missing, as in `pd.read_csv`.
Spaces around a number or date, as in a file written with `, ` between fields, are ignored.

A date such as `01/02/2024` can be read day first or month first. If every value fits both,
the column is kept as text unless you set `data.locale`, such as `en_US` (month first) or
`de_DE` (day first), or the column's `pattern` in `data.columns`, such as `pattern: '%d/%m/%Y'`.
The locale's short date format in the Unicode CLDR data decides which. If
that format starts with the year, as `y-MM-dd` does for `en_CA` and `sv_SE`, the locale's longer
date formats decide instead: `en_CA` is month first and `sv_SE` day first. A locale whose every
date format starts with the year, such as `ja_JP`, can't tell, and the column stays text. A
column whose dates have different UTC offsets is kept as text. In a column with one offset, a
generated date with another offset is written with the column's, so `09:00Z` becomes
`14:00+05:00`.

PII replacement never changes a column's type. A date column stays a date column, written in
its own format. A replaced integer ID's `pattern` must be a mask of digits, such as `######`;
a pattern such as `PT-######` on an integer column is an error before replacement starts. Set
the column's `value_type: text` to replace its IDs with `PT-######`.

#### Currency and formatted numbers

A column whose values all share one number format is read as numbers, and the synthetic data is
written back in that format. The format is saved as a Unicode (LDML) number pattern, the
syntax spreadsheet number formats also use:

| Input values | Type | Pattern | Stored as |
| ------------ | ---- | ------- | --------- |
| `$1,234.50`, `$5` | decimal | `$#,##0.00` | 1234.5, 5.0 (written back `$5.00`) |
| `$1,234,567`, `$5` | integer | `$#,##0` | 1234567, 5 |
| `USD 1,234.50` | decimal | `'USD '#,##0.00` | 1234.5 |
| `12.5%`, `5.0%` | decimal | `0.0%` | 0.125, 0.05 |
| `(5.00)`, `1,234.00` | decimal | `#,##0.00;(#,##0.00)` | -5.0, 1234.0 |
| `1.5E3`, `2.0E-1` | decimal | `0.0E0` | 1500.0, 0.2 |
| `1.23E+05`, `4.50E-03` | decimal | `0.00E+00` | 123000.0, 0.0045 |
| `1.5e3`, `2.25e-1` | decimal | `0.00e0` | 1500.0, 0.225 |
| `163.1 lbs`, `5 lbs` | decimal | `0.0' lbs'` | 163.1, 5.0 (written back `5.0 lbs`) |

The text before or after the number may only be a currency sign such as `$` or `€`, a currency
code such as `USD`, or `%`. The text after it may also be one word after a space, such as a unit:
`lbs`, `kg` or `years`, whatever the data writes. Codes such as `Q1`, `Room 5` or `12B` stay
text, and so does a column that mixes units, such as `5 lbs` next to `2 kg`. Every value must be
written back exactly by the pattern, apart from added trailing zeros. A lowercase `e`, as in
`0.00e0`, is not part of the Unicode pattern syntax; it writes the exponent with a lowercase `e`,
as Excel's `0.00e+00` format does. Every number must also fit in a 64-bit float: at most 15
significant digits, and no larger than about `1.8E308` or smaller than `1E-307`, apart from zero.

The pattern says where separators go; `data.locale` decides which characters they are. With no
locale, `,` separates thousands and `.` starts the decimals, so a plain decimal such as `1.234`
is read as 1.234. Only formatted values, such as `1,234` with a thousands separator, are also
read the German way, and a column whose two readings differ (1234 in English, 1.234 in German)
stays text. With
`data.locale: de_DE`, `1.234` is 1234 and `1,5` is 1.5, and they are written back the same way.
So a locale also changes how numbers written with `.` decimals are read: with `de_DE`, `1.5`
stays text and `12.345` is read as 12345. If your file writes numbers the English way, such as
a pandas or database export, leave `data.locale` unset or pick a locale that uses `.` for decimals.
The locale doesn't change Parquet date and decimal columns, which are always written with `.`
decimals, so `de_DE` still reads a Parquet decimal `1.234` as 1.234.

A formatted number column that PII replacement rewrites keeps its pattern, so the fake values are
written like the column's other values, such as `$4,321.50`.

A DataFrame passed to `.with_data_source(df)` keeps its own numeric and date types;
only its text columns are read with the rules above. While Safe Synthesizer works with it, its
numbers are held as pandas `Int64` and `Float64`, as a CSV's are, and the synthetic data has the
input's dtypes again where they hold the generated values. A column with a value outside its input
dtype's range, such as `700` in an `int8` column, or with a blank in an `int64` column, stays
`Int64` or `Float64`. Booleans are labels: a CSV's `yes`/`no`
or `true`/`false` are text as written, and a DataFrame's boolean columns are text `True` and
`False` while Safe Synthesizer works with them, and booleans again in the synthetic data. Its date columns are written as
`2024-01-15`, or `2024-01-15 09:30:00` when they have times, wherever a step reads dates as
text. Fractions of a second are kept to the microsecond; nanoseconds are dropped. To have every column typed by these rules, pass the CSV file's path instead of a DataFrame, and set a column's type with `value_type` in `data.columns`.
A pandas `category` column
is converted to its base type while Safe Synthesizer works with it, and the synthetic data has
it as `category` again.

### Grouping and Ordering

Use `data.group_training_examples_by` to group records by a column (e.g.,
customer ID) so related rows are trained together. Use
`data.order_training_examples_by` to sort within groups (requires group_by).

!!! info "When to use grouped mode"
    Grouping is recommended when there is a natural ordering within each
    group -- i.e., `data.order_training_examples_by` points to a valid
    ordering field such as a date or sequence number. If your data has no
    meaningful intra-group order, tabular mode with shuffled records is
    usually sufficient.

=== "CLI"

    ```bash
    safe-synthesizer run \
      --data__group_training_examples_by customer_id \
      --data__order_training_examples_by transaction_date \
      --data-source transactions.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("transactions.csv")
        .with_data(
            group_training_examples_by="customer_id",
            order_training_examples_by="transaction_date",
        )
    )
    ```

=== "Config reference"

    ```yaml
    data:
      group_training_examples_by: "customer_id"
      order_training_examples_by: "transaction_date"
    ```

!!! info "What the model sees"

    With grouping enabled, each training example is tokenized as:

    ```text
    [schema prompt] <BOS> group1-record1
    group1-record2 <EOS> <BOS> group2-record1
    group2-record2 <EOS>
    ```

    Here `<BOS>` and `<EOS>` represent the model's begin-of-sequence and
    end-of-sequence tokens; the exact strings are taken from the selected
    model's metadata and may differ across model families.

    `data.max_sequences_per_example` controls how many groups are packed
    into a single example (default: `"auto"`, which resolves to 10 without
    DP). Fewer groups per example means more training examples overall.
    See [Example Generation](../developer-guide/example-generation.md) for a full walkthrough.

### Dataset Registry

Define named datasets in a YAML file to reference them by name:

```yaml
base_url: "/data/datasets"
datasets:
  - name: "customer_transactions"
    url: "customers/transactions.csv"
    overrides:
      data:
        group_training_examples_by: "customer_id"
```

```bash
safe-synthesizer run --dataset-registry registry.yaml --data-source customer_transactions
```

See [Configuration Reference -- Data](configuration.md#data) for the full parameter table.

---

## PII Replacement

During a normal run, Safe Synthesizer resolves each column's settings from the
full input and replaces PII only in the training split, so evaluation still
sees the original data. To run replacement on its own, see
[`run replace-pii`](#run-replace-pii). To review or customize the column settings, see
[Customizing PII Replacement](customize-pii-replacement.md).

---

## Training

Fine-tunes a pretrained LLM on your data using LoRA (Low-Rank Adaptation).
LoRA inserts a small set of trainable adapter weights into the frozen pretrained
model. Only the adapter is updated during training, which keeps VRAM
requirements low and produces a compact artifact that can be reused for
generation without re-training.

Training uses the HuggingFace backend -- LoRA fine-tuning via PEFT with
4-bit/8-bit quantization support and optional differential privacy (DP-SGD)
via [Opacus](https://opacus.ai/).

Three models have been extensively tested:

| Family | HuggingFace ID |
|--------|----------------|
| SmolLM3 (default) | `HuggingFaceTB/SmolLM3-3B` |
| Mistral | `mistralai/Mistral-7B-Instruct-v0.3` |
| TinyLlama | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |

We recommend you start with the default, `HuggingFaceTB/SmolLM3-3B`. However, depending on your use case, you may find a different model to be a better fit.

Based on testing, some trade-offs identified compared to SmolLM3 on average:

- TinyLlama runs ~17% faster, while Mistral takes ~2x as long to run.
- Mistral has ~6% increase in valid record fraction, while TinyLlama has ~7% decrease.
- Mistral has ~5% higher job completion rate and TinyLlama has ~3% higher.
- Mistral is comparable to SmolLM3 in Data Privacy Score, while TinyLlama has ~0.1 point decrease.
- All 3 have comparable Synthetic Quality Scores.

=== "CLI"

    ```bash
    safe-synthesizer run \
      --training__learning_rate 0.001 \
      --training__batch_size 4 \
      --data-source data.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("data.csv")
        .with_train(learning_rate=0.001, batch_size=4)
    )
    ```

=== "Config reference"

    ```yaml
    training:
      pretrained_model: "HuggingFaceTB/SmolLM3-3B"
      learning_rate: 0.001
      batch_size: 4
    ```

### Quantization

Enabling quantization reduces VRAM consumption at the cost of some numerical
precision. Set `training.quantization` to `bnb-8bit` or `bnb-4bit` (default
`none`).

| Setting | VRAM | Precision | Speed | Notes |
|---------|------|-----------|-------|-------|
| No quantization | Highest | Full | Baseline | Use when VRAM is not a constraint |
| 8-bit (`bnb-8bit`) | ~50% reduction | Near-full | Slightly slower | Good balance for most cases |
| 4-bit (`bnb-4bit`) | ~75% reduction | Reduced | Faster | Use when VRAM is tight; may affect output quality |

=== "CLI"

    ```bash
    safe-synthesizer run \
      --training__quantization bnb-4bit \
      --data-source data.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("data.csv")
        .with_train(quantization="bnb-4bit")
    )
    ```

=== "Config reference"

    ```yaml
    training:
      quantization: bnb-4bit
    ```

### Attention Backends

`training.attn_implementation` controls which attention kernel is used when
loading the model. The default is `sdpa`, which uses PyTorch scaled
dot-product attention and does not require a separate attention package.

Common values:

- `sdpa`: PyTorch scaled dot-product attention -- default and broadest compatibility
- `kernels-community/vllm-flash-attn3`: Flash Attention 3 (requires `kernels` package and a compatible prebuilt kernel)
- `flash_attention_2`: Flash Attention 2 (requires `flash-attn` package)
- `flash_attention_3`: Flash Attention 3 (requires `flash-attn-3` support)
- `eager`: standard PyTorch attention -- useful for debugging

!!! note "Training vs generation attention backends"
    The training attention backend (`training.attn_implementation`) and the
    generation attention backend (`generation.attention_backend` /
    `VLLM_ATTENTION_BACKEND`) are independent settings.

### Differential Privacy

Differential privacy (DP) provides a formal bound on what an adversary can
learn about any individual record. Safe Synthesizer implements Differentially Private Stochastic Gradient Descent (DP-SGD) via [Opacus](https://opacus.ai/).

=== "CLI"

    ```bash
    safe-synthesizer run \
      --privacy__dp_enabled true \
      --privacy__epsilon 8.0 \
      --data-source data.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("data.csv")
        .with_differential_privacy(dp_enabled=True, epsilon=8.0)
    )
    ```

=== "Config reference"

    ```yaml
    privacy:
      dp_enabled: true
      epsilon: 8.0
    ```

Compatibility constraints when DP is enabled:

- `data.max_sequences_per_example` must be `1` (or `"auto"`, which resolves to `1` when DP is enabled)
- Gradient checkpointing is disabled (incompatible with Opacus)

!!! note "DP training trade-offs"
    DP training is slower and typically requires more epochs to reach the same
    loss as non-DP training. Start with `epsilon: 8.0` -- a common, practical
    threshold -- and lower it only if your privacy requirements demand it.
    Very low epsilon values (e.g., below 1.0) significantly degrade model
    utility.

See [Configuration Reference -- Differential Privacy](configuration.md#differential-privacy) for the full parameter table.

---

## Generation

Produces synthetic records using the trained LoRA adapter via vLLM. The
generation stage runs a sampling loop: the model generates batches of records,
each record is validated against the training dataset schema (correct columns,
correct types, no malformed values), and valid records accumulate until
`num_records` is reached. If too many consecutive batches produce mostly invalid
records, the loop stops early.

```mermaid
flowchart TD
    start([Start]) --> batch[Generate batch]
    batch --> validate["Validate records\nagainst schema"]
    validate --> accum[Accumulate\nvalid records]
    accum --> enough{Enough\nrecords?}
    enough -- No --> patience{Patience\nexceeded?}
    patience -- No --> batch
    patience -- Yes --> stop([Stop early])
    enough -- Yes --> done([Done])
```

=== "CLI"

    ```bash
    safe-synthesizer run \
      --generation__num_records 5000 \
      --generation__temperature 0.7 \
      --data-source data.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("data.csv")
        .with_generate(num_records=5000, temperature=0.7)
    )
    ```

=== "Config reference"

    ```yaml
    generation:
      num_records: 5000
      temperature: 0.7
    ```

### Structured Generation

Set `generation.structured_generation.enabled` to `true` to constrain the model's
output toward the dataset schema. This usually reduces the fraction of invalid
records, typically at the cost of reducing the quality of the generated records.
Use it when the pipeline struggles to produce valid records.

=== "CLI"

    ```bash
    safe-synthesizer run \
      --generation__structured_generation__enabled true \
      --data-source data.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("data.csv")
        .with_generate(structured_generation={"enabled": True})
    )
    ```

    Pass `structured_generation` as a nested dict or
    `StructuredGenerationParameters` object. Do not use a bare `enabled=True`
    shortcut for structured generation.

=== "Config reference"

    ```yaml
    generation:
      structured_generation:
        enabled: true
        schema_method: "auto"
    ```

- `"auto"`: picks `"structural_tag"` when `structured_generation.backend` is `"auto"` or `"xgrammar"`, otherwise `"regex"`.
- `"structural_tag"`: uses XGrammar Structural Tag to compose schema-constrained JSONL output.
- `"regex"`: constructs a custom regex from the dataset schema. More comprehensive but slower.
- `"json_schema"`: passes a JSON Schema to the backend. Faster, but may miss edge cases.

### Stopping Conditions

Generation stops early when too many consecutive batches produce mostly invalid
records. `generation.patience` controls how many bad batches to tolerate;
`generation.invalid_fraction_threshold` defines what counts as "bad." If the
pipeline stops early, check the generation logs for the invalid record
fraction per batch.

=== "CLI"

    ```bash
    safe-synthesizer run \
      --generation__patience 5 \
      --generation__invalid_fraction_threshold 0.6 \
      --data-source data.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("data.csv")
        .with_generate(patience=5, invalid_fraction_threshold=0.6)
    )
    ```

=== "Config reference"

    ```yaml
    generation:
      patience: 5
      invalid_fraction_threshold: 0.6
    ```

!!! tip "Early stopping"
    If the pipeline stops early due to patience, try enabling
    `generation.structured_generation.enabled: true` to constrain outputs to
    the dataset schema, or lower `temperature` to reduce the chance of malformed
    records.

See [Configuration Reference -- Generation](configuration.md#generation) for the full parameter table.

---

## Evaluation

Measures quality and privacy of synthetic data and produces an HTML report
with interactive visualizations. Scores are from 0-10, and higher is better. Two composite scores are reported:

- SQS (Synthetic Quality Score) -- composite quality score with five subscores:
    - Column Correlation Stability -- measures the correlation across every combination of two numeric and categorical columns
    - Deep Structure Stability -- compares numeric and categorical columns in the training and synthetic data using Principal Component Analysis (PCA)
    - Column Distribution Stability -- measures the distribution of each numeric and categorical column
    - Text Structure Similarity -- measures the sentence, word, and character counts for text columns
    - Text Semantic Similarity -- measures whether the semantic meaning in text columns held after synthesizing
- DPS (Data Privacy Score) -- composite privacy score with three subscores:
    - Membership Inference Protection -- measures whether a model trained on the data can distinguish training records from held-out records
    - Attribute Inference Protection -- measures whether an attacker can infer a sensitive attribute from quasi-identifiers in the synthetic data
    - PII Replay Detection -- checks whether PII from training appears in synthetic data

See [Evaluation](../product-overview/evaluation.md) for details on score
interpretation.

=== "CLI"

    ```bash
    safe-synthesizer run \
      --evaluation__mia_enabled false \
      --evaluation__aia_enabled false \
      --data-source data.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("data.csv")
        .with_evaluate(mia_enabled=False, aia_enabled=False)
    )
    ```

=== "Config reference"

    ```yaml
    evaluation:
      mia_enabled: true
      aia_enabled: true
      pii_replay_enabled: true
    ```

### Disable Evaluation

To skip evaluation entirely (e.g., for faster iteration during development):

=== "CLI"

    ```bash
    safe-synthesizer run \
      --evaluation__enabled false \
      --data-source data.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("data.csv")
        .with_evaluate(enabled=False)
    )
    ```

=== "Config reference"

    ```yaml
    evaluation:
      enabled: false
    ```

See [Configuration Reference -- Evaluation](configuration.md#evaluation) for the full parameter table.

---

## Time Series Mode

!!! warning "Experimental"
    Time series synthesis is an experimental feature. APIs and behavior may
    change between releases.

Enable time series mode by setting `data.is_timeseries: true`. The column in
`data.order_training_examples_by` holds the timestamps, and
`data.group_training_examples_by` groups records by entity (e.g., sensor ID).

=== "CLI"

    ```bash
    safe-synthesizer run \
      --data__is_timeseries true \
      --data__order_training_examples_by timestamp \
      --data__timestamp_interval_seconds 60 \
      --data__group_training_examples_by sensor_id \
      --data-source sensor_data.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = (
        SafeSynthesizer()
        .with_data_source("sensor_data.csv")
        .with_data(
            group_training_examples_by="sensor_id",
            order_training_examples_by="timestamp",
            is_timeseries=True,
            timestamp_interval_seconds=60,
        )
    )
    ```

=== "Config reference"

    ```yaml
    data:
      group_training_examples_by: "sensor_id"
      order_training_examples_by: "timestamp"
      is_timeseries: true
      timestamp_interval_seconds: 60
    ```

See [Configuration Reference -- Time Series](configuration.md#time-series) for the full parameter table.
See [Troubleshooting -- Time Series](troubleshooting.md#time-series) for common issues.
In time-series mode, the HTML report also includes
[Autocorrelation Similarity](time-series-metrics/autocorrelation-similarity.md).
Set `evaluation.time_series.enabled: false` to skip it.
The same setting also controls
[Window Membership Inference Protection](time-series-metrics/window-membership-inference-protection.md),
which appears in the report's Data Privacy section and needs grouped data and at least two holdout groups for a score
([when the score is available](time-series-metrics/window-membership-inference-protection.md#when-the-score-is-available)).

!!! note "How time-series examples are assembled"
    Each training example contains records from a single group in
    chronological order. The model learns to continue a sequence --
    not to produce independent records. See
    [Example Generation](../developer-guide/example-generation.md) for assembly details.

---

## Run Individual Stages

### Train only

=== "CLI"

    ```bash
    safe-synthesizer run train --config config.yaml --data-source data.csv
    ```

=== "SDK"

    ```python
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    synthesizer = SafeSynthesizer().with_data_source("data.csv")
    synthesizer.process_data()
    synthesizer.train()
    ```

### Generate only

Use `--auto-discover-adapter` to find the latest trained adapter, or
`--run-path` for an explicit location. See [`run generate`](#run-generate) in
the CLI Commands section for all options.

=== "CLI"

    ```bash
    safe-synthesizer run generate \
      --config config.yaml \
      --data-source data.csv \
      --auto-discover-adapter
    ```

=== "SDK"

    ```python
    from pathlib import Path
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer
    from nemo_safe_synthesizer.config import SafeSynthesizerParameters
    from nemo_safe_synthesizer.cli.artifact_structure import Workdir

    config = SafeSynthesizerParameters.from_yaml("config.yaml")
    workdir = Workdir.from_path(
        Path("./safe-synthesizer-artifacts/myconfig---mydata/2026-01-15T12:00:00")
    )
    synthesizer = SafeSynthesizer(config, workdir=workdir)
    synthesizer.load_from_save_path()
    synthesizer.process_data()
    synthesizer.generate()
    synthesizer.evaluate()
    synthesizer.save_results()
    ```

### Stepwise execution (SDK)

For full control, call each stage individually:

```python
synthesizer = (
    SafeSynthesizer()
    .with_data_source(df)
    .process_data()
    .train()
    .generate()
    .evaluate()
)

results = synthesizer.results
synthesizer.save_results()
```

---

## Artifacts and Output

Each run writes to a directory named `<config-stem>---<dataset-stem>/<run_name>`
under the artifact path. The config and dataset stems are derived from the
filenames you pass to `--config` and `--data-source`, making it easy to identify runs
at a glance. `<run_name>` defaults to an ISO 8601 timestamp (e.g., `2026-01-15T12:00:00`).

To use an explicit output directory (skipping the auto-generated
`<config>---<dataset>/<run_name>` structure), pass `--run-path`:

```bash
safe-synthesizer run --config config.yaml --data-source data.csv --run-path ./my-run
```

```text
<artifact-path>/<config>---<dataset>/<run_name>/
├── train/
│   ├── safe-synthesizer-config.json
│   └── adapter/                     # trained PEFT adapter
├── generate/
│   ├── logs.jsonl                   # generate-only workflow
│   ├── info.json                    # generate-only workflow
│   ├── synthetic_data.csv
│   ├── evaluation_report.html
│   ├── evaluation_report_data.json  # evaluation results as JSON
│   └── evaluation_metrics.json      # machine-readable metrics
├── dataset/
│   ├── training.parquet
│   ├── test.parquet
│   ├── validation.csv               # when training.validation_ratio > 0
│   └── transformed_training.parquet # when PII replacement transforms the data
└── logs/
    └── <phase>.jsonl                # e.g. end_to_end.jsonl or train.jsonl
```

Key outputs:

- `generate/synthetic_data.csv`: the synthetic dataset
- `generate/evaluation_report.html`: quality and privacy report
- `generate/evaluation_report_data.json`: scores, per-metric results and chart values, and column statistics as JSON, for presenting them elsewhere
- `generate/evaluation_metrics.json`: machine-readable evaluation scores and timing
- `train/adapter/`: LoRA weights for resuming generation
- `train/safe-synthesizer-config.json`: resolved config snapshot

!!! tip "Clean up artifacts"
    Adapter weights and training caches can consume significant disk space
    during iterative development. Run `safe-synthesizer artifacts clean` to
    remove them when no longer needed. Use `--caches-only` to keep the adapter
    but reclaim training cache space.

### SDK Results Access

`run()` automatically saves `synthetic_data.csv`, `evaluation_report.html`,
`evaluation_report_data.json`, and `evaluation_metrics.json` to the artifacts directory; an
`output_file` override changes only where the CSV goes. For stepwise execution, call
`save_results()` explicitly after `evaluate()`.

```python
results = synthesizer.results
df = results.synthetic_data
summary = results.summary
report_data = results.evaluation_report_data  # None when evaluation was skipped
# synthesizer.save_results()  # only needed for stepwise execution; run() saves automatically
```

### Cleaning Up

See [`artifacts clean`](#artifacts-clean) in the CLI Commands section for options.

---

## Running in Offline Environments

Pre-cache models by running once with internet access, then set
`HF_HUB_OFFLINE=1` in your target environment. Export it before launching
`safe-synthesizer` (or pass `--disable-huggingface-remote`) -- huggingface_hub
reads the value once at import time, so setting it after the process starts has
no effect. For detailed cache setup and environment variables (`HF_HOME`,
`HF_HUB_OFFLINE`, `VLLM_CACHE_ROOT`), see
[Environment Variables -- Hugging Face cache and offline](environment.md#hugging-face-cache-and-offline).

For offline-specific errors, see [Program Runtime](troubleshooting.md).

---

## Logging and Experiment Tracking

### Log Format

| Method | Setting |
|--------|---------|
| CLI | `--log-format json` or `--log-format plain` |
| Environment | `NSS_LOG_FORMAT=json` |

The format auto-detects from the terminal: `plain` when stdout is a TTY, `json` otherwise.

=== "Plain"

    Human-readable columns separated by `|`. Used by default in interactive terminals.

    ```text
    2026-01-15T12:03:42.001 | Nemo Safe Synthesizer | user    | info  | training.py:TrainingBackend.train:87
    Training complete

    2026-01-15T12:03:42.105 | Nemo Safe Synthesizer | runtime | info  | generation.py:VllmBackend._generate:214
    Batch complete: {'valid': 48, 'invalid': 2}
    ```

=== "JSON"

    One JSON object per line. Used by default in non-TTY environments (CI, containers, log aggregators).

    ```json
    {"timestamp": "2026-01-15T12:03:42.001000Z", "level": "info", "filename": "training.py", "lineno": 87, "category": "user", "message": "Training complete"}
    {"timestamp": "2026-01-15T12:03:42.105000Z", "level": "info", "filename": "generation.py", "lineno": 214, "category": "runtime", "message": "Batch complete", "valid": 48, "invalid": 2}
    ```

Log categories in both formats:

- `user` -- user-relevant progress and results (training complete, generation done)
- `runtime` -- internal operational details (memory, timings, batch stats)
- `system` -- system-level events (startup, config loaded)
- `backend` -- logs from dependencies (vLLM, HuggingFace, etc.)

Verbosity: `-v` for debug, `-vv` for debug + dependencies.

### WandB Integration

WandB is configured via CLI flags or environment variables -- not in the YAML
config file.

=== "CLI"

    ```bash
    safe-synthesizer run \
      --config config.yaml \
      --data-source data.csv \
      --wandb-mode online \
      --wandb-project my-experiments
    ```

=== "SDK"

    ```python
    import os
    import wandb

    os.environ["WANDB_API_KEY"] = "your-api-key"  # pragma: allowlist secret
    wandb.init(project="my-experiments", mode="online")

    synthesizer = SafeSynthesizer().with_data_source("data.csv")
    synthesizer.run()
    ```

    Unlike the CLI, the SDK does not auto-initialize WandB. You must call
    `wandb.init(...)` before `synthesizer.run()`.

=== "Environment variables"

    ```bash
    export WANDB_API_KEY="your-api-key"  # pragma: allowlist secret
    export WANDB_PROJECT="my-experiments"
    export NSS_WANDB_MODE="online"
    ```

    These environment variables are read by the CLI only. SDK users must
    call `wandb.init(...)` explicitly.

#### Evaluation scorecard and report upload

For CLI-managed runs, final scalar `eval/*`, `gen/*`, timing, failure, and
vLLM-completion values update the W&B run summary rather than creating history
points. Existing training curves remain W&B history. After results are saved,
the CLI publishes an `evaluation/scorecard` table panel containing final
`eval/*` values.

When W&B is active, the CLI publishes the HTML evaluation report to the
user-configured project as the `evaluation/report` panel and the
`evaluation-report` artifact. To skip the HTML report panel and evaluation-report
artifact while retaining summary metrics and the evaluation scorecard, pass:

    safe-synthesizer run \
      --config config.yaml \
      --data-source data.csv \
      --wandb-mode online \
      --no-wandb-upload-evaluation-report

or set `NSS_WANDB_UPLOAD_EVALUATION_REPORT=false`. When enabled, the artifact
is named `safe-synthesizer-evaluation-report-<run-id>` and may contain
`evaluation_report.html` and `evaluation_metrics.json` when those files are
available. SDK callers retain scalar `log_wandb()` behavior and do not upload
evaluation media automatically.

For parameter precedence (CLI flags vs environment variables vs YAML), see
[Environment Variables -- Precedence](environment.md#precedence).
