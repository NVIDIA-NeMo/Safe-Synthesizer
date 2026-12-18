<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Configuration Reference

Parameter tables for all NeMo Safe Synthesizer configuration sections. For how to use
each stage with examples, see [Running Safe Synthesizer](running.md). For
environment variables, see [Environment Variables](environment.md).

---

## Configuration Precedence

Exactly what avenues of configuration are available, and thus how precedence is resolved, depends on how you run the pipeline. Settings are resolved in this order, from highest (first) to lowest priority (last):

- CLI: `CLI flags` > `dataset registry overrides` > `YAML config file` > `model defaults`
- SDK: `SDK builder calls` > `YAML config file` > `model defaults`

Each layer only overrides what it explicitly sets -- everything else falls
through to the next layer.

### Unknown Configuration Keys

Safe Synthesizer rejects unknown configuration keys recursively by default.
This catches misspelled sections and parameters before a run starts, for
example `evaluate` instead of `evaluation` or `training.epoch` when no such
training parameter exists.

Set `unknown_fields: ignore` at the top level only when a configuration must
pass between mismatched client and service versions that may not recognize the
same fields:

```yaml
unknown_fields: ignore
training:
  batch_size: 4
```

The default is `unknown_fields: reject`. The setting applies to the same
configuration input in which it appears and is preserved in serialized
configurations. It controls unknown keys only; normal Pydantic value validation
and type coercion are unchanged. Undeclared fields cannot be retained because
Safe Synthesizer would not act on them.

### Examples

Start from model defaults, override one field via CLI:

```bash
safe-synthesizer run --data-source data.csv --generation__num_records 2000
```

Use a YAML base for most settings, tune one field per run without editing the file:

```bash
safe-synthesizer run --config config.yaml --data-source data.csv \
  --training__learning_rate 0.001
```

Load a YAML base from Python, override a section with the builder:

```python
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer
from nemo_safe_synthesizer.config import SafeSynthesizerParameters

config = SafeSynthesizerParameters.from_yaml("config.yaml")
synthesizer = (
    SafeSynthesizer(config)
    .with_data_source("data.csv")
    .with_generate(num_records=2000, temperature=0.8)  # overrides config.yaml values
)
synthesizer.run()
```

!!! note
    Parameters that accept `"auto"` cannot be set to `"auto"` via CLI flags --
    omit the flag to use the default, or set it in YAML.

See [Using YAML Config Files with the CLI and SDK](running.md#using-yaml-config-files)
for more detail on combining config files with runtime overrides.

### Python Parameter Construction

`SafeSynthesizerParameters.from_params()` accepts three forms of keyword name:

- top-level fields such as `generation` or `replace_pii`;
- canonical dotted paths such as `generation.num_records`; and
- bare nested names such as `num_records`, when that name is unique in the
  configuration schema.

Python syntax requires dotted names to be passed through `**` expansion:

```python
from nemo_safe_synthesizer.config import SafeSynthesizerParameters

config = SafeSynthesizerParameters.from_params(
    generation={"temperature": 0.8},  # top-level section
    num_records=2000,  # unique bare leaf
    **{"generation.structured_generation.enabled": True},  # dotted path
)
```

An ambiguous bare name raises an error and lists the accepted dotted paths. For
example, `enabled` appears in more than one section, so specify the intended
path:

```python
SafeSynthesizerParameters.from_params(
    **{"generation.structured_generation.enabled": True}
)
```

### Sparse Sources and Explicit Values

Absence, explicit `None`, and an explicit value equal to the model default are
different inputs. An absent field inherits the next lower-precedence source or
its model default. `None` is applied when the field accepts it, and an explicitly
supplied default value still counts as an override.

SDK section methods accept a sparse model or mapping as their source. Keyword
arguments have higher precedence than that source, while omitted source fields
retain the current lower-precedence configuration values:

```python
synthesizer.with_generate({"temperature": 0.8}, num_records=2000)
```

Set an SDK-wide compatibility policy when constructing the builder so it
applies before any raw section mapping is validated:

```python
synthesizer = SafeSynthesizer(unknown_fields="ignore")
```

A mapping is a branch only when its schema field is another Pydantic model.
Mapping-valued leaf fields, such as free-form dictionaries, are replaced as one
atomic value rather than recursively merged.

Persistence with `exclude_unset=True` follows Pydantic's explicit-field
metadata. Sparse model sources also inspect nested explicit fields recursively,
so an in-place mutation such as
`source.validation.group_by_fix_unordered_records = True` is captured when that
model is used as a patch input. Unrelated defaults remain implicit.

Raw mapping sources follow the effective top-level `unknown_fields` setting.
They reject unknown extra keys by default and discard them when the policy is
`ignore`. After a name has been resolved to a canonical path,
however, that path remains strict: unknown paths and paths that descend through
an atomic leaf raise an error.

### Resume-Time Overrides

When generation resumes from a saved training run, runtime configuration may
override only `generation`, `evaluation`, `emit_telemetry`, and
`unknown_fields`. Telemetry and the unknown-field policy are overridden only
when the runtime input explicitly sets them. An explicit
`unknown_fields: ignore` is applied while loading the saved configuration,
allowing unrecognized fields to be discarded when reading configuration files
from older versions. Fields that Safe Synthesizer has removed, such as
`training.warmup_ratio`, still raise an error under this policy.
Saved `training`, `data`, `privacy`, PII replacement, time-series, and preflight
settings remain unchanged.

Runs trained with a release before 0.2.0 saved the previous `replace_pii`
format (`globals` and `steps`), which is no longer supported, so generating
from them fails with an error about the v2 schema, even with
`unknown_fields: ignore`. See [Replacing PII](#replacing-pii) for the current
format and migrate the saved configuration, or train the run again.

---

## Training

NeMo Safe Synthesizer fine-tunes a pretrained language model on your tabular data
using LoRA (Low-Rank Adaptation). See
[`TrainingHyperparams`][nemo_safe_synthesizer.config.training.TrainingHyperparams]
for the full field list.

| Field | Default | Description | Guidance |
|-------|---------|-------------|----------|
| `training.learning_rate` | `"auto"` | Initial learning rate for the `AdamW` optimizer. `"auto"` selects a model-specific default (Mistral: 1e-4, others: 5e-4) | Leave at `"auto"` for most cases; override with a float in (0, 1) to tune manually |
| `training.batch_size` | `1` | Per-device batch size | Leave at 1; increase `gradient_accumulation_steps` for a larger effective batch |
| `training.gradient_accumulation_steps` | `8` | Steps to accumulate before a backward pass; effective batch size = `batch_size` x this value | 8--32 typical |
| `training.num_input_records_to_sample` | `"auto"` | Records the model sees during training -- proxy for training time (`"auto"` or int) | First knob to increase if quality is low |
| `training.lora_r` | `32` | LoRA rank; lower values produce fewer trainable parameters | 16--64 typical; 32 is a reasonable default |
| `training.lora_alpha_over_r` | `1.0` | LoRA scaling ratio (alpha / rank) | Leave at 1.0 |
| `training.pretrained_model` | `"HuggingFaceTB/SmolLM3-3B"` | HuggingFace model ID or local path | See supported families below; `TinyLlama/TinyLlama-1.1B-Chat-v1.0` for fast CPU/low-VRAM iteration |
| `training.quantization` | `"none"` | How the frozen base model is stored during training: `none` (bf16), `bnb-4bit`, or `bnb-8bit` | Set if VRAM is limited; 8-bit has lower quality impact than 4-bit. See [Quantization and LoftQ](#quantization-and-loftq) below |
| `training.peft_implementation` | `"lora"` | How the LoRA adapter starts: `lora` (at zero) or `loftq` (at the 4-bit quantization error); `loftq` requires `quantization: bnb-4bit` | Leave at `lora`; see [Quantization and LoftQ](#quantization-and-loftq) below |
| `training.attn_implementation` | `"sdpa"` | Attention backend for model loading | Leave at default |
| `training.rope_scaling_factor` | `"auto"` | Scale the base model's context window via RoPE (`"auto"` or int) | Leave at `"auto"` |
| `training.validation_ratio` | `0.0` | Fraction of training data held out for validation loss monitoring | Leave at 0.0 unless you specifically want to monitor validation loss |
| `training.max_vram_fraction` | `0.8` | Fraction of total GPU VRAM to allocate for training. Must be in [0, 1] | Lower if other GPU consumers are active on the same device |

!!! note "validation_ratio vs holdout"
    `training.validation_ratio` splits the training data to monitor
    validation loss during fine-tuning. `data.holdout` splits the full
    dataset to create a test set used by the evaluation stage. They serve
    different purposes and are applied at different stages.

Safe Synthesizer has explicit support (prompt templates, RoPE scaling,
tokenizer handling) for the model families listed below. Models outside this
list will raise a `ValueError` at startup.

We have extensively tested the following models for synthetic data use in NSS, and encourage you to start with `SmolLM3-3B` (the default).


| Family | HuggingFace ID |
|--------|----------------|
| SmolLM3 (default) | `HuggingFaceTB/SmolLM3-3B` |
| TinyLlama | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| Mistral | `mistralai/Mistral-7B-Instruct-v0.3` |

Benchmarking data for additional models will be added as they are
validated. To understand the trade-offs with model selection, see [Training](running.md#training).

When `training.pretrained_model` is set to a Hugging Face Hub model ID, the model is downloaded from the Hub; if a local path or an offline cache is provided, no download is performed. See [Pre-Caching Models](environment.md#pre-caching-models) for details.

!!! warning "Security Note: Pretrained models from Hugging Face Hub"
    Loading and using pretrained models from Hugging Face Hub (or any public source) can expose your environment to significant risks, including arbitrary code execution (ACE) or remote code execution (RCE) vulnerabilities. Only use models you have reviewed yourself or from organizations and authors you explicitly trust. Malicious or modified models may contain embedded code, backdoors, or privacy-leaking mechanisms.

### Quantization and LoftQ

`training.quantization` sets how the frozen base model is stored while the
LoRA adapter trains. Quantizing lowers GPU memory and may lower quality.
Generation always loads the unquantized model.

| Value | Backend | Bits/param | Hardware | Notes |
|-------|---------|-----------:|----------|-------|
| `none` | bf16 | 16 | Any supported GPU | Default. |
| `bnb-4bit` | bitsandbytes NF4 + bf16 compute | 4 | Ampere+ (sm_80+) | Lowest VRAM. With `peft_implementation: lora`, this is QLoRA. |
| `bnb-8bit` | bitsandbytes int8 | 8 | Ampere+ (sm_80+) | Higher quality than 4-bit; uses ~2x the VRAM. |

Only bitsandbytes schemes are offered, because transformers can train LoRA
adapters only on bitsandbytes-quantized models.

`training.peft_implementation: loftq` starts the adapter with
[LoftQ](https://arxiv.org/abs/2310.08659) instead of at zero. Quantizing
rounds the base model's weights, and LoftQ sets the adapter's starting
weights to the best low-rank fit of that rounding error, so training starts
closer to the original model. It requires `quantization: bnb-4bit`, and the
model's original weights must be available as safetensors files.

```yaml
training:
  quantization: bnb-4bit
  peft_implementation: loftq   # or lora, for QLoRA
```

Because generation loads the unquantized model, the saved LoftQ adapter also
undoes its starting weights, which makes it rank `2 * lora_r`.

LoftQ is untested with a model split across GPUs, so a run that would split
the model stops before training; make one GPU visible with
`CUDA_VISIBLE_DEVICES`, or use `peft_implementation: lora`.

---

## Generation

The generation stage controls how the fine-tuned model produces synthetic
records. See
[`GenerateParameters`][nemo_safe_synthesizer.config.generate.GenerateParameters]
for the full API reference.

| Field | Default | Description | Guidance |
|-------|---------|-------------|----------|
| `generation.num_records` | `1000` | Number of synthetic records to generate | Match or exceed input dataset size for best quality |
| `generation.temperature` | `0.9` | Sampling temperature; lower values produce more predictable, less varied output | 0.7--1.1 typical; lower if output is noisy, higher if too repetitive |
| `generation.top_p` | `1.0` | Nucleus sampling probability | Leave at 1.0; lower (e.g. 0.9) to reduce tail tokens |
| `generation.seed` | `null` | Optional seed for the vLLM engine RNG, applied when the engine starts; defaults to vLLM's `0` when unset | Set a different seed for each generation run from the same training job (for example, `101`, `102`). Reusing a seed makes batches generated from the same adapter repeat each other's rows |
| `generation.repetition_penalty` | `1.0` | Penalty for repeated tokens; increase slightly if generation produces repetitive output | 1.0--1.15 typical; start at 1.05 if repetition is a problem |
| `generation.patience` | `3` | Consecutive bad batches before stopping | Leave at default |
| `generation.invalid_fraction_threshold` | `0.8` | Invalid record fraction that triggers the patience counter | Leave at default |
| `generation.structured_generation.enabled` | `false` | Enable structured output to constrain record format (typically at the cost of reducing the quality of generated records and increasing generation time; use when the pipeline struggles to produce valid records) | Leave off unless the pipeline cannot produce valid records |
| `generation.structured_generation.backend` | `"auto"` | vLLM guided-decoding backend | Leave at `"auto"` |
| `generation.structured_generation.schema_method` | `"auto"` | Schema method (`"auto"`, `"structural_tag"`, `"json_schema"`, or `"regex"`) | Leave at `"auto"`; it picks `"structural_tag"` on xgrammar-capable backends and `"regex"` otherwise |
| `generation.structured_generation.use_single_sequence` | `false` | Match exactly one sequence when `max_sequences_per_example` is 1 | Leave at default |
| `generation.attention_backend` | `"auto"` | vLLM attention backend | Leave at `"auto"` |

Advanced group-by validation knobs live under `generation.validation`:

| Knob | Default | Effect |
|------|---------|--------|
| `group_by_accept_no_delineator` | `false` | Treat raw JSONL without BOS/EOS markers as a single group instead of rejecting |
| `group_by_ignore_invalid_records` | `false` | Drop invalid records from a group and keep the rest, rather than discarding the whole group |
| `group_by_fix_non_unique_value` | `false` | Normalize the group-by column to the first record's value when records disagree |
| `group_by_fix_unordered_records` | `false` | Re-sort records instead of rejecting out-of-order groups |

See [Example Generation -- Validation](../developer-guide/example-generation.md#grouped-generation-validation-knobs)
for guidance on when to enable each knob, and
[`GenerateParameters`][nemo_safe_synthesizer.config.generate.GenerateParameters]
for the full API reference.

---

## Replacing PII

PII replacement runs before training and changes only the training split. It
is on by default; set `replace_pii: null`, pass `--no-replace-pii`, or call
`.with_replace_pii(enable=False)` to turn it off. For what it does, see
[PII Replacement](../product-overview/pii_replacement.md); for reviewing column
settings and setting up samplers, see
[Customizing PII Replacement](customize-pii-replacement.md).

Which columns are replaced, and how each one is written, are per-column
settings in [`data.columns`](#per-column-settings): `entity_type`, `pattern`,
`replace`, `depends_on` and `sampler_values`. PII replacement replaces exactly
the columns whose `replace` is true. The `replace_pii` section sets only how new
values are generated:

| Field | Default | Description | Guidance |
|-------|---------|-------------|----------|
| `replace_pii.seed` | `null` | Seed for generated values, not for LLM classification, which can answer differently on each run; when unset, each run draws a random seed and saves it in the run's `safe-synthesizer-config.yaml` | Leave unset; to repeat a run's replacements, reuse its saved configuration, which also fixes the column settings. Anyone who knows the seed can test guesses for original values in the replaced data, so keep that configuration as private as the input data |
| `replace_pii.sampler.backend` | unset | `nemotron-personas` or `faker`; unset uses Nemotron-Personas when downloaded, else Faker | Set `faker` for locales without a Nemotron-Personas dataset |
| `replace_pii.sampler.nemotron_personas_path` | `NSS_NEMOTRON_PERSONAS_PATH` or `~/.data-designer/managed-assets` | Directory containing `datasets/` | Leave at default |
| `replace_pii.free_text_detection.entity_thresholds` | tuned per type | Minimum GLiNER2 confidence per entity type | Lower one type to catch more of it |
| `replace_pii.free_text_detection.name_exclusion_thresholds` | tuned labels | Labels for terms often mistaken for names; a name overlapping one is not replaced | Labels you set merge into the defaults; `null` drops a label |
| `replace_pii.free_text_detection.find_and_replace` | `true` | Also replace known values the detector missed (`en_US` only) | Leave on |
| `replace_pii.free_text_detection.batch_size` | `8` | GLiNER2 batch size | Reduce on GPU out-of-memory |

Generated names and addresses follow `data.locale`, or `en_US` when it is
unset; it must match the downloaded Nemotron-Personas `datasets/<locale>.parquet`.
The classification model is set in [`column_classification`](#column-classification),
and its endpoint and API key are set at runtime, never in YAML; see
[Environment Variables -- PII Replacement](environment.md#pii-replacement).
See [`ReplacePiiConfig`][nemo_safe_synthesizer.config.replace_pii.ReplacePiiConfig]
for the full field list, including the free-text model, revision, and chunking
settings.

---

## Differential Privacy

Differential privacy (DP) provides a formal bound on what an adversary can
learn about any individual record. Safe Synthesizer implements DP-SGD
(Differentially Private Stochastic Gradient Descent) via [Opacus](https://opacus.ai/).

| Field | Default | Description | Guidance |
|-------|---------|-------------|----------|
| `privacy.dp_enabled` | `false` | Enable DP-SGD training; the only switch, since `privacy` can't be `null` | Enable for formal privacy guarantees; the fields below default to recommended values |
| `privacy.epsilon` | `8.0` | Privacy budget -- lower values give stronger privacy | 4.0--12.0 typical; values below 4.0 may make convergence difficult |
| `privacy.delta` | `"auto"` | Privacy failure probability (`"auto"` or float) | Leave at `"auto"` |
| `privacy.per_sample_max_grad_norm` | `1.0` | Max L2 norm for per-sample gradients | Leave at 1.0 |

Compatibility constraints:

- `data.max_sequences_per_example` must be `1` (or `"auto"`, which resolves to `1` when DP is enabled) -- must be 1 to limit each example's contribution to the gradient, which DP requires
- Safe Synthesizer disables gradient checkpointing automatically when DP is enabled -- no user action required (gradient checkpointing is incompatible with Opacus)

See [`DifferentialPrivacyHyperparams`][nemo_safe_synthesizer.config.differential_privacy.DifferentialPrivacyHyperparams]
for the full field list. For DP error diagnostics, see
[Synthetic Data Quality](evaluating-data.md#common-dp-errors).

---

## Data

| Field | Default | Description | Guidance |
|-------|---------|-------------|----------|
| `data.holdout` | `0.05` | Fraction (0--1) or absolute count (>1) for the holdout test set for evaluation | 0.05--0.15 typical |
| `data.max_holdout` | `2000` | Upper cap on holdout size | Leave at default for most datasets |
| `data.random_state` | `null` | Random seed -- auto-generated if `null`; set an explicit integer for reproducible splits | Set to a fixed integer for reproducibility |
| `data.group_training_examples_by` | `null` | Column to group records by | Use for multi-row entities (e.g. patient ID, session ID) |
| `data.order_training_examples_by` | `null` | Column to order within groups (requires `data.group_training_examples_by` outside time-series mode) | In time-series mode, this is the timestamp column |
| `data.max_sequences_per_example` | `"auto"` | Max sequences per example (`1` for DP, `null` for time series, `10` otherwise). `null` lets each example fill the context window. DP and time-series mode cannot be enabled together. | Leave at `"auto"` |
| `data.locale` | `null` | The dataset's locale, such as `en_US` or `de_DE`: whether `01/02/2024` is read day or month first, which separators numbers use, and the locale of generated names and addresses | Set it when dates are ambiguous or numbers use `,` for decimals; PII replacement uses `en_US` when unset |
| `data.columns` | `{}` | Per-column settings, inline or as the path of a YAML file; see [Per-Column Settings](#per-column-settings) | List a column only to change something about it |
| `data.is_timeseries`, `data.timestamp_interval_seconds` | off | Time-series mode; see [Time Series](#time-series) | |

See [`DataParameters`][nemo_safe_synthesizer.config.data.DataParameters]
for the full field list.

---

## Per-Column Settings

`data.columns` holds the settings of individual columns, by column name. Every
field defaults to `auto`: Safe Synthesizer infers it from the data and from the
fields you did set, exactly as for a column you don't list. A field you set
wins. So you list a column to change one thing and write only that field. For
example, `doctor: {replace: false}` keeps the real doctor names, while the
column's value type, entity type and flags are still inferred.

```yaml
schema_version: 4                  # optional; the current version
data:
  locale: en_US                    # the dataset's locale, for dates, numbers and PII replacement
  columns:                         # inline, or the path of a YAML file
    zip:
      value_type: text             # a code, not a number
    visit_date:
      pattern: "%d/%m/%Y"          # day first
    amount_billed:
      pattern: "$#,##0.00"         # write generated amounts as $1,234.50
    patient_id:
      value_type: text             # the mask writes letters, so not integer
      entity_type: unique_identifier
      pattern: "PT-######"         # fake IDs follow this mask
    full_name:
      depends_on: [sex]            # draw names that match each row's sex
    sex:
      sampler_values:              # dataset values to the PII sampler's values
        F: [female]
        M: [male]
    rating:
      enum_values: [1, 2, 3, 4, 5] # allow a rating the training data lacks
    age:
      max_value: 120               # never generate an older age
    doctor:
      replace: false               # keep real doctor names
    notes:
      entity_type: free_text       # free text the rules missed
      evaluate_quality: false      # leave it out of the quality score
column_classification:
  use_llm: true                    # false: rules only, no LLM
```

| Field | `auto` means | Values |
|-------|--------------|--------|
| `value_type` | Detected from the values | `text`, `integer`, `decimal`, `datetime` or `empty`; a ZIP code with a leading zero stays `text` |
| `entity_type` | Rule-based classification, then LLM classification | What the column means: `first_name`, `full_name`, `email`, `phone_number`, `unique_identifier`, `free_text`, `gender`, `state`, `other` and the other [entity types](customize-pii-replacement.md#entity-types) |
| `pattern` | Detected for dates and numbers; read from the values for IDs, API keys, card and phone numbers when one mask fits them; otherwise proposed by the LLM | One field for every format: a strftime format for a `datetime` column (`"%m/%d/%Y"`), a Unicode (LDML) number pattern for an `integer` or `decimal` column (`"$#,##0.00"`), a name template (`"{Last}, {First}"`) or a character mask (`"PT-######"`); `null` for none |
| `categorical` | From the entity type and the counts of distinct values; never for the time-series timestamp column | `true` makes generation keep to `enum_values` and evaluation compare each value's share; a categorical column takes no bounds |
| `replace` | From the entity type: names and contact details are replaced, and context such as gender or state is kept; LLM classification decides for IDs and free text, replacing only those whose values may contain personal information (all of them without the LLM) | Whether PII replacement replaces the column, or rewrites the PII in free text |
| `evaluate_quality` | Scores categorical, number and free-text columns; skips IDs, names, other short text and dates. *Changes in #867.* | Whether the quality metrics score the column; `true` on a `datetime` column that isn't categorical is an error, because no metric scores those yet |
| `depends_on` | Chosen by LLM classification for a replaced column | Columns a replaced value must fit, listed on the replaced column |
| `sampler_values` | Common spellings such as `F`/`M` are mapped, then the LLM maps the rest of a text column's values; an integer gender or ethnicity column must set it when PII replacement is on | On a column others depend on: the PII sampler's values each dataset value stands for |
| `enum_values` | The training values of a categorical column | Every value generation may write; setting it makes the column categorical |
| `min_value`, `max_value` | The training range, or none for a categorical column | Bounds of an `integer`, `decimal` or `datetime` column that isn't categorical; a date is written in the column's pattern or as ISO 8601, a column of times of day, such as `11:25:00`, takes times, and a two-digit year, as in `23.10.55`, reads 00 to 68 as 2000 to 2068, so a date bound on such a column must fall in 1969 to 2068 |
| `min_str_length`, `max_str_length` | 1.5 times shorter and longer than any training value, or none for a categorical column | Length bounds of a `text` column that isn't categorical |

A column name the data lacks is an error. `null` on an allowed-value field
removes that bound. LLM classification runs whether PII replacement is on or
off, and skips the columns whose `entity_type` you set; see
[`column_classification`](#column-classification).

### Combinations Safe Synthesizer rejects

Some settings can't hold together. A combination you set is a configuration
error. One that mixes a field you set with one inferred from a field you left
`auto` is an error too, and the message names the inferred value. An entity
type that doesn't fit the value type is handled as the table says.

| Combination | Why |
|-------------|-----|
| `categorical: true` with `replace: true` | A replaced column holds only fake values, so there are no labels to keep |
| `evaluate_quality: true` on a `datetime` column that isn't categorical | No quality metric scores these columns yet; metrics for dates are planned |
| `enum_values` with `replace: true` | The listed values would be real data in the generation schema |
| `enum_values` with `categorical: false` | `enum_values` makes a column categorical |
| An entity type with a value type it can't have, such as `phone_number` on an `integer` column | Names, emails, addresses, phone numbers, national IDs, card numbers and ZIP codes are `text`; IDs and coded gender or ethnicity may be `integer`; dates of birth may be `datetime` if the values have a date, not only a time of day. A column read from a CSV whose `value_type` is `auto` becomes `text` instead, as a column of phone numbers does |
| `replace: true` with an entity type replacement can't generate, such as `gender` or `other` | Set the entity type to what the column holds |
| `pattern` on a `text` column whose entity type takes none | Set an entity type that does, such as `unique_identifier` for an ID mask |
| `depends_on` or `sampler_values` on an entity type that doesn't use them | Only names and emails depend on other columns; only gender, ethnicity, names and organizations condition them |
| `min_value`/`max_value` on a `text` column, or string lengths on a non-`text` column | The bound doesn't apply to the value type |
| `min_value`, `max_value` or string lengths on a categorical column, whether `categorical: true`, `enum_values` or inferred | A categorical column's values are its `enum_values`, so it takes no bounds; remove the bound, or set `categorical: false` |

Each column with a PII entity type and `replace: false` gets a preflight
warning, such as `doctor (full_name) is kept, not replaced`.

### Review the settings with `--plan-only`

`safe-synthesizer run replace-pii --plan-only` resolves every column's settings
on the full input without replacing, training or generating, and writes them to
`column_settings.yaml` next to a configuration whose `data.columns` names that
file. Every column is listed with every field written out, so a run of that
configuration classifies nothing again and starts no LLM. Edit the file and rerun:

```bash
safe-synthesizer run replace-pii --plan-only --data-source patients.csv
# edit safe-synthesizer-artifacts/.../column_settings.yaml, then
safe-synthesizer run --config safe-synthesizer-artifacts/.../safe-synthesizer-config.yaml --data-source patients.csv
```

The allowed values (`enum_values`, `min_value`, `max_value` and the string
lengths) stay `auto` in this file unless you set them. A run measures them on
its training split after replacement, so a value found only in the holdout
never limits what generation writes. A full run writes the same two files to
its run directory, with the allowed values it measured. The allowed values and
`sampler_values` hold values from the data, so keep the file as private as the
data.

### `replace_pii: null`

`replace_pii: null` only skips running replacement. Each column's `replace`
setting keeps its value, so `categorical` and `evaluate_quality` come out the
same whether replacement is on or off, and you turn replacement back on without
editing `data.columns`. Safe Synthesizer logs: *replace_pii: null skips
replacement and leaves the replace field in the data.columns section as
written.* No replacement dependencies or sampler value mappings are chosen, so
`depends_on` of replaced columns and `sampler_values` stay `auto` in the saved
`column_settings.yaml`.

### Moving from earlier configurations

Configuration `schema_version: 4` moved every per-column setting into
`data.columns` and replaced or removed a few other settings. The number
continues the earlier `replace_pii.schema_version`, which was 3. Older
configurations are rejected, not translated, with an error that names each
changed field's new place or what replaced it:

| Before version 4 | Version 4 |
|-----------|-----------|
| `replace_pii.replacement_plan: auto_discovery` | Leave `data.columns` out, or list only the columns to change |
| `replace_pii.replacement_plan.columns_to_replace` entry | A `data.columns` entry with its `entity_type`, `pattern`, `replace: true`, and `depends_on` as a list of column names |
| `replace_pii.replacement_plan.data_to_sampler_value_mapping` | `sampler_values` on each conditioning column |
| A plan file (`pii_replacement_plan.yaml`) | A column settings file (`column_settings.yaml`), named by `data.columns` |
| `replace_pii.locale` | `data.locale` (PII replacement uses `en_US` when unset) |
| `replace_pii.llm` | `column_classification` (`model_id`, `max_workers`, and the new `use_llm`) |
| `replace_pii.schema_version` | The top-level `schema_version` |
| The top-level `time_series` section, or `data.time_series` | `data.is_timeseries` and `data.timestamp_interval_seconds`, set directly in `data` |
| `time_series.timestamp_column` | `data.order_training_examples_by` |
| `time_series.timestamp_format` | The timestamp column's `pattern` in `data.columns` |
| `time_series.start_timestamp`, `stop_timestamp` | The timestamp column's `min_value` and `max_value` in `data.columns` |
| `privacy: null` | `privacy.dp_enabled: false` (the default) |
| `training.quantize_model` and `training.quantization_scheme` | `training.quantization`: `none`, `bnb-4bit`, or `bnb-8bit` (`fp8`, `nvfp4`, and `mxfp4` could not train and were removed) |
| `training.peft_implementation: QLORA` | `training.peft_implementation: lora`. QLORA didn't quantize by itself: set `training.quantization` as for `quantize_model`, `none` if it was false or unset, else the old `quantization_scheme` (`bnb-8bit` if unset) |
| `evaluation.mandatory_columns` | `evaluate_quality` on the column in `data.columns` |
| `evaluation.pii_replay_columns`, `evaluation.pii_replay_entities` | The `entity_type` of each column in `data.columns`; PII replay checks those columns whether or not PII replacement is on |
| `generation.enforce_timeseries_fidelity` | Nothing: time-series generation always checks record order, interval, and time range |
| `SafeSynthesizer.plan_pii_replacement()` | `SafeSynthesizer.plan_columns()` |

---

## Column Classification

`column_classification` sets how Safe Synthesizer decides each column's entity
type. Rule-based classification always runs on every column whose
`entity_type` is `auto`; LLM classification then revises its answers. Both run
whether PII replacement is on or off, because entity types also decide which
columns are categorical and which are scored.

The rules need no LLM, and they only fire on clear evidence; a column they
aren't sure of is `other` until LLM classification revises it. In order, the
first match wins:

- JSON: a column whose every value is a JSON array or object, such as
  `["a", "b"]`, is `other`.
- Values: email addresses, IP addresses, card numbers that pass the Luhn
  check, and ID-like UUIDs or MAC addresses (see IDs below).
- Column names: `first_name`, `middle_name`, `last_name`, `full_name`,
  `street_address`, `city`, `state`, `zipcode`, `country`, `gender`,
  `ethnic_background` and `national_id` from names such as `first_name`,
  `surname`, `billing_address`, `zip_code`, `sex` or `passport_number`, when the
  value type allows the entity type. A `phone` column must also hold phone
  numbers, an `ssn` column 9-digit numbers such as `123-45-6789` or
  `123 45 6789`, and an `api_key` or `token` column key-like values. An
  `integer` column named like a ZIP code must hold numbers of 3 to 5 digits, and
  one named like a national or tax ID numbers of 9 digits, so a `postal_fee` of
  `12` stays `other`. A column named just `name` is `full_name` only when its
  values look like people's names and are mostly distinct.
- IDs: a name that says ID, such as `patient_id`, `mrn`, `order_number` or
  `patientunitstayid` (`number` and `nbr` count only as the last word, so
  `number_of_followers` isn't one), and values that pick out few rows: at
  least half the values are distinct, or, when
  `data.group_training_examples_by` is set, each value belongs to one group.
  Dates of birth are date columns named like `dob`.
- Free text: any other text column whose values average at least 1 space
  and that doesn't have few distinct values (at most `√n` distinct values and
  `∛n` that appear once, for `n` non-blank values), such as notes, reviews, or
  names in a column whose name the rules don't know. A label column with a few
  long values, such as survey answers, stays `other`, and so do codes, times
  and URLs, such as `AB-1042` or `11:25:00`, which have no spaces.

After classification, a text column whose entity type is `unique_identifier`,
`api_key`, `credit_debit_card` or `phone_number`, whoever set it, gets a
character mask read from its values, such as `CUST-10[01]###` or
`###-555-01##`, so its replacements keep the column's format. The mask must fit
at least 99% of the values, and a column of UUIDs gets none. The LLM proposes a
pattern only for a column no mask fits, such as one that mixes formats.

| Field | Default | Description | Guidance |
|-------|---------|-------------|----------|
| `column_classification.use_llm` | `true` | `false` uses rule-based classification only and starts no LLM | The rules find common PII by its values or a clear column name; with `false`, set the `entity_type` of any PII column they miss, such as a `doctor` column of names, in `data.columns` |
| `column_classification.model_id` | `null` | Classification model; without an endpoint, selects a local model (default Nemotron 3.5 Lightning) | With `NSS_INFERENCE_ENDPOINT`, set this, `NSS_INFERENCE_MODEL`, or `--inference-model-id` |
| `column_classification.max_workers` | `8` | Concurrent classification requests | Leave at default; lower it if a hosted service rate-limits requests |

LLM classification reads each column's value type, pattern and counts, the
entity type the rules gave it, and a few of its values, and keeps or changes
that entity type. Where its answer differs from the rules', its answer wins.
For an ID or free-text column whose `replace` is `auto`, it also decides
whether its values may contain personal information, and only those columns
are replaced, so an order number or a column of category labels is kept. A log line
names the columns it keeps. It skips columns that can only be `other`, which
are decimal, JSON and empty columns and columns of times of day, such as
`11:25:00`. It picks only an entity type the column's value type allows: a CSV
column of numbers can be a phone number, because NSS reads it as text again,
but an integer column of a DataFrame can't. LLM classification doesn't run when `use_llm` is false, when every
column it could classify has its entity type set in `data.columns`, or in a
`--validate` run.

---

## Time Series

!!! warning "Experimental"
    Time series synthesis is an experimental feature. APIs and behavior may
    change between releases.

| Field | Default | Description | Guidance |
|-------|---------|-------------|----------|
| `data.is_timeseries` | `false` | Enable time series mode, with `data.order_training_examples_by` as the timestamp column | Enable for datasets with sequential time-ordered records |
| `data.timestamp_interval_seconds` | `null` | Interval in seconds; must match the data when set | Required without an order column; leave unset for irregular intervals |

```yaml
data:
  group_training_examples_by: patient_id
  order_training_examples_by: visit_date   # the timestamp column
  is_timeseries: true
  timestamp_interval_seconds: 86400        # optional
```

The timestamp column's format is its `pattern` in `data.columns`, which value
type detection finds when every timestamp is written one way. Set it when dates
are ambiguous, such as `data.columns.visit_date.pattern: "%d/%m/%Y"`. A
timestamp column whose values are numbers holds elapsed seconds. A timestamp
column that is neither dates nor numbers stops the run before any LLM starts.

The time range generation covers is the timestamp column's `min_value` and
`max_value`: its earliest and latest training timestamps unless you set them in
`data.columns`. Groups do not need equal lengths, common start and stop
timestamps, or a consistent interval; Safe Synthesizer adapts to differently
shaped groups automatically, and then ignores `min_value` and `max_value` for
the range. Null, unparseable, or otherwise invalid timestamps remain data
errors.

In time-series mode, `data.order_training_examples_by` is the timestamp column.
It needs no `data.group_training_examples_by`: a single ungrouped series is
grouped automatically. Without an order column, set
`data.timestamp_interval_seconds`, and Safe Synthesizer adds a column of
elapsed seconds with that spacing.

`data.timestamp_interval_seconds` is an assertion: if the spacing of
your timestamps does not match it, the run fails with
`timestamp_interval_mismatch`. Leave it unset to allow irregular intervals.

See [`DataParameters`][nemo_safe_synthesizer.config.data.DataParameters]
for the full schema. For detailed descriptions and constraints, see the
[Time Series README](https://github.com/NVIDIA-NeMo/Safe-Synthesizer/blob/main/src/nemo_safe_synthesizer/TIMESERIES_README.md).

---

## Evaluation

| Field | Default | Description | Guidance |
|-------|---------|-------------|----------|
| `evaluation.enabled` | `true` | Master switch for evaluation | Leave enabled |
| `evaluation.mia_enabled` | `true` | Membership Inference Attack (MIA) -- privacy risk assessment | Disable to speed up evaluation if privacy assessment is not needed |
| `evaluation.mia_excluded_columns` | `null` | Columns to leave out of the MIA | Useful when identifiers were already replaced outside Safe Synthesizer, or are expected to repeat verbatim in the synthetic data |
| `evaluation.aia_enabled` | `true` | Attribute Inference Attack (AIA) -- measures whether an attacker can infer a sensitive attribute from quasi-identifiers in the synthetic data | Disable to speed up evaluation if AIA is not needed |
| `evaluation.pii_replay_enabled` | `true` | PII replay detection -- checks whether PII from training appears in synthetic data | `false` turns off only this metric. Column classification, which can use an LLM, runs either way; to start no LLM, set `column_classification.use_llm: false` |
| `evaluation.sqs_report_columns` | `250` | Max columns in the Synthetic Quality Score (SQS) report | Increase if your dataset has more columns |
| `evaluation.sqs_report_rows` | `5000` | Max rows in the SQS report | Increase for larger datasets (impacts report generation time) |
| `evaluation.quasi_identifier_count` | `3` | Number of quasi-identifiers sampled for AIA (auto-reduced for small datasets) | Leave at default |
| `evaluation.time_series.enabled` | `null` | Add time-series metrics to evaluation and the HTML report. `null` follows `data.is_timeseries` | Set `false` to skip in time-series mode; `true` requires `data.is_timeseries: true` |
| `evaluation.time_series.autocorrelation.value_columns` | `null` | Numeric columns included in Autocorrelation Similarity | Leave `null` for inferred numeric columns or provide an explicit list |
| `evaluation.time_series.autocorrelation.max_lag` | `20` | Largest positive lag requested | Select a horizon relevant to the downstream use case |
| `evaluation.time_series.autocorrelation.min_points` | `4` | Minimum finite observations required per sequence | Leave at default unless short sequences must be excluded |
| `evaluation.time_series.autocorrelation.max_groups` | `128` | Maximum shared groups evaluated in a reproducible sample | Lower to reduce evaluation time for highly grouped data |
| `evaluation.time_series.window_group_mia.value_columns` | `null` | Numeric columns combined into each window for Window Membership Inference Protection | Leave `null` for inferred numeric columns, up to `max_columns`, or provide an explicit list |
| `evaluation.time_series.window_group_mia.window_size` | `10` | Number of consecutive values compared as one window. Training and holdout windows use a stride of half the window, and synthetic windows a stride of 1 | Lower to detect partial copies in short sequences, or raise to detect copies blurred by noise |
| `evaluation.time_series.window_group_mia.max_windows` | `1000` | Maximum training and holdout windows compared, each, in a reproducible sample across groups | Lower to reduce evaluation time. Fewer windows make the score noisier |
| `evaluation.time_series.window_group_mia.max_columns` | `12` | Maximum automatically selected numeric columns combined into each window | Lower to reduce evaluation time for wide data |

See [`EvaluationParameters`][nemo_safe_synthesizer.config.evaluate.EvaluationParameters]
for the full API reference. See
[Autocorrelation Similarity](time-series-metrics/autocorrelation-similarity.md)
for calculation and interpretation guidance.
See [Window Membership Inference Protection](time-series-metrics/window-membership-inference-protection.md)
for the time-series privacy metric.

---

## Validate and Modify Configuration

### `config validate`

Check your config for errors and display the merged parameters:

```bash
safe-synthesizer config validate --config config.yaml
safe-synthesizer config validate --config config.yaml --training__learning_rate 0.001
```

Fields set to `"auto"` remain as `"auto"` in the output -- auto-resolution
happens at runtime during `process_data()`, not at validation time. To see
resolved values, check `safe-synthesizer-config.json` in the run directory
after a pipeline run.

### `config modify`

Modify a configuration and optionally save the result:

```bash
safe-synthesizer config modify --config config.yaml --training__learning_rate 0.001 --output modified.yaml
```

| Option | Description |
|--------|-------------|
| `--config` | Path to YAML config file (optional -- omit to build from overrides only) |
| `--output` | Path to write modified YAML config (prints JSON to stdout if omitted) |

### `config create`

Create a new configuration from defaults:

```bash
safe-synthesizer config create --output config.yaml
safe-synthesizer config create --training__pretrained_model "HuggingFaceTB/SmolLM3-3B" --output config.yaml
```

| Option | Description |
|--------|-------------|
| `--output` / `-o` | Path to write YAML config (prints JSON to stdout if omitted) |

### CLI Override Syntax

Use double underscores to address nested fields:

```bash
safe-synthesizer run --config config.yaml --data-source data.csv \
  --training__learning_rate 0.001 \
  --data__holdout 0.1 \
  --generation__num_records 5000
```

!!! note "Override precedence"
    CLI overrides > dataset registry overrides > YAML config file > model
    defaults. See [Configuration Precedence](#configuration-precedence) for
    examples. Parameters that accept `"auto"` cannot be set to `"auto"` via
    CLI flags -- omit the flag to use the default, or set it in YAML.

---

## Configuration Sections

| YAML Key | SDK Method | API Reference |
|----------|-----------|---------------|
| `data` | `with_data()` | [`DataParameters`][nemo_safe_synthesizer.config.data.DataParameters] |
| `training` | `with_train()` | [`TrainingHyperparams`][nemo_safe_synthesizer.config.training.TrainingHyperparams] |
| `generation` | `with_generate()` | [`GenerateParameters`][nemo_safe_synthesizer.config.generate.GenerateParameters] |
| `evaluation` | `with_evaluate()` | [`EvaluationParameters`][nemo_safe_synthesizer.config.evaluate.EvaluationParameters] |
| `column_classification` | `with_column_classification()` | [`ColumnClassificationParameters`][nemo_safe_synthesizer.config.column_classification.ColumnClassificationParameters] |
| `replace_pii` (`null` to disable) | `with_replace_pii()` | [`ReplacePiiConfig`][nemo_safe_synthesizer.config.replace_pii.ReplacePiiConfig] |
| `privacy` (`dp_enabled: true` to enable) | `with_differential_privacy()` | [`DifferentialPrivacyHyperparams`][nemo_safe_synthesizer.config.differential_privacy.DifferentialPrivacyHyperparams] |
| `data.columns` | `with_data(columns=...)` | [`ColumnSettings`][nemo_safe_synthesizer.config.columns.ColumnSettings] |

---

- [Running Safe Synthesizer](running.md) -- pipeline execution and examples
- [Environment Variables](environment.md) -- infrastructure and cache settings
- [Program Runtime](troubleshooting.md) -- runtime errors and OOM fixes
