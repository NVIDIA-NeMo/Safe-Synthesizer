<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Customizing PII Replacement

This guide shows how to review and edit which columns are replaced and how,
choose where synthetic values come from, tune free-text detection, and choose
the model that classifies columns. For what PII replacement does and why, see
[PII Replacement](../product-overview/pii_replacement.md). For a list of every
setting, see [Configuration Reference -- Replacing PII](configuration.md#replacing-pii)
and [Per-Column Settings](configuration.md#per-column-settings).

## Turn Replacement Off

Set `replace_pii: null` in YAML, pass `--no-replace-pii` on the command line, or
call `.with_replace_pii(enable=False)` in the SDK.

Columns are still classified, because entity types also decide which columns
are categorical and which are scored. Each column's `replace` setting keeps its
value. So turning replacement off changes nothing else, and one line turns it
back on. The PII replay check
in the evaluation reuses those entity types to find the PII in the training
data. Set `evaluation.pii_replay_enabled: false` to skip it.

## Review and Reuse the Column Settings

Before training, Safe Synthesizer resolves every column's settings and writes
them to `column_settings.yaml`. They include each column's entity type, format
pattern, whether it is replaced, and which columns its replacement must agree
with. Create the file without running anything else:

```bash
safe-synthesizer run replace-pii --plan-only \
  --config config.yaml \
  --data-source data.csv
```

The command writes two files to a new timestamped run directory under
`--artifact-path`:

- `column_settings.yaml`: every column with every field written out. This is
  the file to review and edit.
- `safe-synthesizer-config.yaml`: a complete configuration. Its `data.columns`
  names the settings file, and it records the sampler and seed used. Pass it to
  a later run with `--config`.

Because every other field holds a value, a run of that configuration
classifies nothing again and starts no LLM. The allowed values are
`enum_values`, `min_value`, `max_value` and the string lengths. They stay
`auto` after `--plan-only` unless you set them. A full run fills them in from
its training data. A full pipeline run writes the same two files to its run directory.

In the SDK, `plan_columns()` returns every column's settings. When you pass an
output path, it writes the configuration there and `column_settings.yaml`
beside it:

```python
from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

config = SafeSynthesizerParameters.from_yaml("config.yaml")
settings = (
    SafeSynthesizer(config)
    .with_data_source("data.csv")
    .plan_columns("safe-synthesizer-config.yaml")
)
settings["email"].replace  # True
```

To reuse the reviewed settings, run the saved `safe-synthesizer-config.yaml`
again. To point a different configuration at them, set `data.columns` to the
file's path in its YAML, or in the SDK call
`.with_data(columns="column_settings.yaml")`. A relative path in a
configuration file is resolved against that file's directory; one given on the
command line or through the SDK is resolved against the working directory.

In the SDK, `with_data(columns=...)` changes only the fields it sets. Other
fields and columns keep their current settings. After `plan_columns()`, those
are the settings it resolved. Planning again then uses the edited settings as
they are. Changing a column's `value_type` resets its `pattern` and allowed
values to `auto`. Changing its `pattern` resets its allowed values. Reset
fields are inferred again, unless the same call sets them.

The [Review the PII Replacement Plan](../tutorials/pii-replacement-review.ipynb)
tutorial walks through this end to end.

## Choose the Columns to Replace

PII replacement replaces exactly the columns whose `replace` setting is true.
You decide that in `data.columns`, one field at a time; every field you leave
out is inferred.

- **Let Safe Synthesizer decide** (the default). Rules and then the
  [classification LLM](#classification-llm) give each column an entity type,
  and `replace` follows it. Names, contact details, IDs and free text are
  replaced. Context columns are kept, like gender, city or state. Row counters
  are never replaced as IDs, like a saved `Unnamed: 0` index. Neither is the
  time-series timestamp column. The grouping column can be replaced, so
  patient IDs are anonymized.
- **Correct one column.** List it with only the field to change. Its other
  fields are still inferred:

  ```yaml
  data:
    columns:
      doctor:
        replace: false                 # keep real doctor names
      notes:
        entity_type: free_text         # free text the rules missed
      patient_id:
        value_type: text               # the mask writes letters, so not integer
        pattern: "PT-######"           # fake IDs follow this mask
  ```

- **Run without an LLM.** Set `column_classification.use_llm: false`. Only
  rule-based classification runs. It finds common PII by its values or a clear
  column name, as [Column Classification](configuration.md#column-classification)
  describes. Set the `entity_type` of each PII column it misses yourself, such
  as a `doctor` column of names:

  ```yaml
  column_classification:
    use_llm: false
  data:
    columns:
      doctor:
        entity_type: full_name         # the rules don't know this name
        pattern: "{First} {Last}"
      doctor_email:
        pattern: "{f}.{last}@{domain}" # the rules find emails by their values
        depends_on: [doctor]
  ```

Setting a column's entity type stops the LLM from classifying it. The LLM can
still read the column's values to propose patterns and value mappings. Only
`column_classification.use_llm: false` sends nothing to the LLM.
[Value mapping](#value-mappings) depends on the sampler, so set
`replace_pii.sampler` before you create the column settings.

Settings you write are checked against the data and against the
[combinations Safe Synthesizer rejects](configuration.md#combinations-safe-synthesizer-rejects).
A pattern you write that fits fewer than 99% of a column's values is used, with
a warning. Value mapping
problems stop every run: an entry the sampler cannot use, or a dependency value
with no entry and no sampler match. Each column with a PII entity type and
`replace: false` gets a preflight warning, such as
`doctor (full_name) is kept, not replaced`.

## Entity Types

Each column has an `entity_type`, which says what the column means. Types
marked "kept" are never replaced, so `replace: true` on them is an error. Of
those, `gender`, `ethnic_background`, and `organization` can be listed in
another column's `depends_on`.

| Entity type | Replaced by default | Pattern syntax |
|-------------|---------------------|----------------|
| `first_name`, `middle_name`, `last_name`, `full_name` | Yes | Name template |
| `email` | Yes | Name template |
| `phone_number` | Yes | Character mask |
| `credit_debit_card`, `api_key` | Yes | Character mask |
| `unique_identifier` | Yes when it may hold personal information, as LLM classification decides | Character mask |
| `date_of_birth` | Yes, shifted by days or weeks | Date format |
| `street_address`, `national_id`, `ipv4`, `ipv6` | Yes | None |
| `free_text` | PII inside the text, when it may hold personal information, as LLM classification decides | None |
| `gender`, `ethnic_background`, `organization` | Kept | None |
| `city`, `state`, `zipcode`, `country` | Kept | None |
| `other` | Kept | None |

`unique_identifier` covers any ID of a person or a record, such as a patient,
account, order or transaction number. `free_text` covers all free-form text,
such as notes and reviews, with or without PII. These two are replaced only
when their values may contain personal information: when you leave `replace`
as `auto`, LLM classification decides for each such column. A customer ID or a
column of notes is replaced, while an order number or a column of category
labels is kept. Without LLM classification, every ID and free-text column is
replaced. Set `replace` in `data.columns` to decide yourself.

Dates have no entity type; a date column has the `datetime` value type. The
one exception is `date_of_birth`, which is replaced.

`other` means a column has no known meaning. Phone numbers, national IDs, card
numbers and ZIP codes are kept as text. A CSV column of phone numbers, like
`5551234567`, is written back exactly. A typed column of such values is a
configuration error. This happens when you set its `value_type`, or pass it as
an `int64` DataFrame or Parquet column. For example, an `int64` `zip` column of
values like `2139` stops the run with this error. Set its `value_type: text` in
`data.columns`, or load it as text with `df["phone"].astype(str)`. Don't set
the column to `other` to avoid the error, because that skips replacement and
leaves the real values in the data.

## Patterns

A column's `pattern` sets how its values are written. One field holds
every format, read by the column's value type. A `datetime` column takes a
`strftime` format. An `integer` or `decimal` column takes a Unicode (LDML)
number pattern. A `text` column takes the name template or character mask of
its replacement values. This section covers the replacement patterns. A
replacement pattern should match at least 99% of the column's non-null values.
Values the pattern does not fit still get replacements written in the pattern.
If `pattern` is `null`, the entity's default format is used.

Name templates, for names and `email`, combine literal text with placeholders,
such as `{First} {Last}` or `{f}.{last}@{domain}`:

- `{first}`, `{middle}`, `{last}`: the name part in lowercase. `{First}` writes
  it in title case and `{FIRST}` in uppercase, and likewise for middle and last.
- `{f}`, `{m}`, `{l}`: the part's lowercase initial; `{F}`, `{M}`, `{L}` write
  it in uppercase.
- `{domain}`, `{organization}`: email only. The original email's domain (a synthetic
  one when the original has none), and the value of an organization dependency
  written as a domain label. An email pattern must contain `@`, and `#` writes
  one random digit.

A full name without a pattern keeps the original's professional titles and
suffixes, such as `Dr.` and `Jr.`, and drops forms of address such as `Mr.` and
`Mrs.`. A full name with a pattern is written exactly as the pattern says:
`{First} {Last}` writes no title, and `Dr. {First} {Last}` writes `Dr.` in
every value.

Character masks, for phone numbers, card numbers, API keys, and identifiers,
write one random character per token and copy everything else, so `pmc-######`
produces values like `pmc-482913`:

- `#` is a digit, `^` an uppercase letter, `@` a lowercase letter, `&` a digit
  or uppercase letter, `%` a digit or lowercase letter, and `*` a digit or
  letter.
- `[01]` is one character from the brackets. Brackets list characters, not
  ranges, so `CUST-10[01]###` starts with `CUST-100` or `CUST-101`.
- `\` makes the next token or bracket literal, so `\#` writes `#`. A `]` without
  an opening `[` is rejected; write it as `\]`.

When an ID, API key, card or phone number column's `pattern` is `auto`, Safe
Synthesizer reads a mask from its values. If no mask fits, an ID keeps each
value's layout with random letters and digits. For example, `CUST-100037`
becomes a value like `QXRZ-482910`.

A phone number keeps its country code and its area code, or a mobile number's
network prefix, and gets random digits for the rest, so `(415) 555-2671`
becomes a value like `(415) 830-4417`. Where the area code ends depends on the
country, and at most half of the national number is kept. A number written
without a country code is read as a number of the `data.locale`'s country. Without a
pattern, the replacement is written like the original, including any extension.
With a character mask, the mask's fixed characters are written and the area
code fills the placeholders under it. A phone value without digits, such as
`unknown` or `-`, is left unchanged.

Date formats, for `date_of_birth`, use Python `strftime` codes such as
`%m/%d/%Y` or `%B %d, %Y`. A `date_of_birth` column read as dates
already has its detected format as its `pattern`. Prose and ordinal
forms such as `December 10th` are not supported.

## Dependencies

A replaced column's `depends_on` lists other columns of the same record that
its replacement must agree with, by name. A dependency works in one of two ways:

- A kept column steers what the sampler draws and keeps its original value.
  For example, a first name that depends on `sex` comes from a persona of that
  sex. The column's entity type must be
  `gender` or `ethnic_background`; set it in `data.columns` if classification
  doesn't find it.
- A column that is replaced passes on its new value. An email that depends on
  `first_name` and `last_name` is built from their replacements, and a first
  name that depends on a full-name column takes the first name of the replaced
  full name.

Only these dependencies are allowed:

- First and middle names: gender, ethnic background, or a full name.
- Last names: ethnic background or a full name.
- Full names: gender and ethnic background.
- Email addresses: first, middle, last, or full name, and organization.

A name that depends on a full name cannot also depend on gender or ethnic
background, and an email depends on either name parts or a full name, not both.
A column can depend on a name column only if that name column is replaced too.

```yaml
data:
  columns:
    first_name:
      depends_on: [sex, race]
    email:
      depends_on: [first_name, last_name]
```

## Value Mappings

A dependency column's values must be ones the sampler understands. Matching
ignores case. Common gender spellings are mapped automatically: `F`, `Woman`,
`Girl`, `M`, `Man` and `Boy`. Any other value needs an entry in that
column's `sampler_values`. When you leave `sampler_values` as `auto`, LLM
classification fills it in; to write it yourself, list each dataset value with
the sampler values it may match:

```yaml
data:
  columns:
    sex:
      sampler_values:
        Non-binary: [female, male]
    race:
      sampler_values:
        Asian: [east asian, south asian, southeast asian]
        Black or African American: [black]
```

A gender or ethnicity column stored as integers, such as `0` and `1`, holds
codes whose meaning can't be inferred, so neither the built-in spellings nor
the LLM map them. With PII replacement on, such a column must set
`sampler_values`, whether or not another column depends on it; otherwise the
run stops before replacement. Quote the codes, because `sampler_values` keys
are text:

```yaml
data:
  columns:
    sex:
      sampler_values:
        "0": [male]
        "1": [female]
```

Each list allows any of the sampler values it names. The saved settings add
the common spellings the run mapped to the entries you set, so they list every
mapping replacement used; an entry you set wins over a common spelling for the
same value. Gender values are `female`
and `male` for every sampler; Nemotron-Personas also accepts its locale's own
words, such as `femme` in `fr_FR`. Ethnicity values exist only in
Nemotron-Personas, for locales whose dataset has them, such as `en_US`.

The entries are checked against each run's sampler and locale. If you switch
either, set `sampler_values` back to `auto` to map them again, or edit the
entries. With `replace_pii: null`, nothing is sampled. In the saved settings,
`sampler_values` and `depends_on` stay `auto` until a run with replacement
fills them in.

## Samplers

The sampler generates replacement values. Set it with
`replace_pii.sampler.backend`. When you leave it unset, Safe Synthesizer uses
Nemotron-Personas if the dataset for your locale is downloaded, and Faker
otherwise, with a warning. A run whose `sampler_values` match on ethnic
background fails instead, because only Nemotron-Personas has ethnicity.

### Nemotron-Personas

Nemotron-Personas are NVIDIA datasets of synthetic people, one per locale,
whose names, sex, ethnic background, and addresses follow that locale's census
distributions. The `nemotron-personas` sampler draws names and, for `en_US`,
street addresses from them, so names look like the locale's real population
and can match the record's gender and ethnic background. Emails come from
Faker.

Downloading a dataset requires an NGC API key and the NGC CLI. Data Designer's
[person-sampling setup](https://docs.nvidia.com/nemo/datadesigner/concepts/person-sampling)
explains how to get both and lists the available locales. Safe Synthesizer reads
datasets from the same directory as Data Designer, so a dataset already
downloaded for Data Designer needs no further setup.

Download a specific version of the resource for your locale. Safe Synthesizer
was tested with version `0.0.2` of the
[`en_US` resource](https://catalog.ngc.nvidia.com/orgs/nvidia/nemotron-personas/resources/nemotron-personas-dataset-en_us/-),
and a later version may rename columns:

```bash
ngc registry resource download-version \
  nvidia/nemotron-personas/nemotron-personas-dataset-en_us:0.0.2
mkdir -p "${HOME}/.data-designer/managed-assets/datasets"
cp nemotron-personas-dataset-*/*.parquet \
  "${HOME}/.data-designer/managed-assets/datasets/"
```

The sampler loads `datasets/<locale>.parquet`, so `data.locale` must match the
file name. An unset locale is `en_US`, which loads `en_US.parquet`. To store the files
elsewhere, set `NSS_NEMOTRON_PERSONAS_PATH` or
`replace_pii.sampler.nemotron_personas_path` to the directory containing
`datasets/`.

If you set `backend: nemotron-personas` and the dataset is missing, the run
fails rather than switching to Faker.

### Faker

Set `backend: faker` to generate every value with
[Faker](https://faker.readthedocs.io/), without downloading a dataset. Faker
supports [many more locales](https://faker.readthedocs.io/en/master/locales.html)
than Nemotron-Personas and applies gender dependencies, but it cannot match
ethnic background.

## Free-Text Detection

Replaced `free_text` columns are scanned with the GLiNER2 model
`fastino/gliner2-privacy-filter-PII-multi` plus regex checks for email
addresses, payment cards, and IP addresses. Only the detected PII is replaced.
GLiNER2 needs a CUDA GPU; see
[GLiNER2 Device and Throughput](troubleshooting.md#gliner2-device-and-throughput)
for memory and speed tuning.

The defaults favor precision: a word is replaced only when the model is very
confident it is PII. The settings you are most likely to change are:

- `entity_thresholds`: minimum confidence per entity type. Lower a value to
  catch more PII of that type, at the cost of replacing more words that are
  not PII.
- `name_exclusion_thresholds`: labels for terms often mistaken for names, such
  as medical conditions and family relationships. A detected name overlapping
  one of these is not replaced, unless it is a value already known in the
  record. Labels you set are added to the defaults or change
  their thresholds; set a label to `null` to drop it. Dropping every default
  label turns exclusion off, for text where missed names matter more than
  false ones.
- `find_and_replace`: when `true` (the default, `en_US` only), a value already
  known in the record, such as the original first name, is also replaced
  wherever it appears in free text, even if the model missed it. Short values
  and common English words, such as `Will` or `June`, are skipped.
- `batch_size`: reduce it if GLiNER2 runs out of GPU memory.

```yaml
replace_pii:
  free_text_detection:
    entity_thresholds:
      first_name: 0.9
    find_and_replace: true
    batch_size: 8
```

Entity types you leave out of `entity_thresholds` keep their defaults. See
[`FreeTextDetectionConfig`][nemo_safe_synthesizer.config.replace_pii.FreeTextDetectionConfig]
for every field and default.

## Locales Other Than en_US

`data.locale` sets the locale of generated values, and is `en_US` when unset.
Parts of replacement were built and tuned for English text and US conventions:

- Free-text detection was tuned on English text. The default GLiNER2
  checkpoint covers English, French, Spanish, German, Italian, Portuguese, and
  Dutch, and it needs spaces between words, so most PII in Chinese, Japanese,
  Korean, or Thai sentences is not detected.
- Name handling in free text knows mostly English titles and suffixes. It reads
  French `M.` as a first-name initial and a Spanish second surname, as in
  `Ana García López`, as a middle name.
- Email addresses built from generated names keep accented and non-Latin
  letters, such as `françois.prévost42@example.com`.
- Full street addresses keep their city and postal code only when the street
  comes first; other address orders are replaced whole.
- `find_and_replace` runs only for `en_US`.

## Classification LLM

LLM classification revises the rules' entity type of every column you leave
`auto`, decides whether ID and free-text columns are replaced, proposes
patterns, chooses dependencies, and maps values. It runs whether PII
replacement is on or off, and its settings are in the top-level
`column_classification` section. It doesn't run when
`column_classification.use_llm` is false or in a `--validate` run. It also
doesn't run when you rerun with a saved `column_settings.yaml`, because the file
sets every field the LLM would decide. With every
column's entity type set in `data.columns`, it classifies nothing but still
proposes patterns, chooses dependencies and maps values for the replaced
columns. By default, Safe Synthesizer starts
`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` in a temporary vLLM server on
this machine's GPU and stops it before replacement and training begin. No API
key is needed and the data stays on this machine. The first run downloads
about 66 GB of weights into the Hugging Face cache.

To use a hosted or self-hosted endpoint instead, set `NSS_INFERENCE_ENDPOINT`;
see [Environment Variables -- Where classification requests go](environment.md#where-classification-requests-go).
An application that embeds the SDK can pass the endpoint to `SafeSynthesizer`
instead; see [Set inference in code](environment.md#set-inference-in-code).

### Local inference server

Safe Synthesizer can run two classification models locally. Each needs one GPU with
at least 75 GiB of memory, such as an 80 GB A100 or H100. Without vLLM or a
large enough GPU, classification fails with an error before downloading anything,
rather than sending data elsewhere.

Choose a classification model with `column_classification.model_id`, `--inference-model-id`,
or `NSS_INFERENCE_MODEL`:

| Model ID | Request timeout | Notes |
|----------|-----------------|-------|
| `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (default) | 300 s | Performed well in our evaluation |
| `openai/gpt-oss-120b` | 120 s | Performed well in our evaluation; fastest |

Override the request timeout for very large tables with `NSS_INFERENCE_TIMEOUT`
or `--inference-timeout-seconds`. Override request fields, such as the thinking
budget, with `NSS_INFERENCE_REQUEST_OPTIONS` or `--inference-request-options`,
for example `{"thinking_token_budget": 500}`.

To run another model locally, point `NSS_INFERENCE_LOCAL_PROFILE` or
`--inference-local-profile` at your own profile YAML. If you also set
`column_classification.model_id` or `NSS_INFERENCE_MODEL`, it must match the
profile's served model name, which defaults to its `model_id`. A profile has
`model_id` and `revision`, plus optional vLLM settings such as
`gpu_memory_utilization`, `max_model_len`, `tensor_parallel_size`,
`min_gpu_memory_gib`, `extra_args`, `request_options`, `environment`, and the
request, startup, and shutdown timeouts. The built-in profiles in
`src/nemo_safe_synthesizer/pii_replacer/local_inference/profiles/` are good
starting points; if you set `thinking_token_budget`, copy their `environment`
settings too. Avoid `extra_args` that make vLLM compile kernels at startup, such as
`--mamba-backend=flashinfer`: a Safe Synthesizer install has no CUDA compiler.

`column_classification.max_workers` (default 8) sets how many classification
requests run at once.

### Reuse one server across runs

Each run starts the classification model again, which takes about a minute and a half
even after the first download. When you resolve settings or replace PII many times, for
example while refining column settings, start the server once yourself and point Safe
Synthesizer at it. This command starts the same server as the default profile,
`nemotron-3.5-lightning-30b-a3b.yaml` in
`src/nemo_safe_synthesizer/pii_replacer/local_inference/profiles/`; if the
two ever differ, follow the profile.

```bash title="Start the classification server"
# The V1 model runner keeps the thinking budget working.
VLLM_USE_V2_MODEL_RUNNER=0 vllm serve nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9 \
  --host 127.0.0.1 --port 8000 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 32768 \
  --max-num-seqs 8 \
  --mamba-ssm-cache-dtype=float16 \
  --reasoning-parser=nemotron_v3 \
  --default-chat-template-kwargs='{"enable_thinking": true}'
```

Run it in the Python environment where Safe Synthesizer is installed, which
includes vLLM. The server is ready when
`curl -s http://127.0.0.1:8000/v1/models` lists the model. Then set these
variables where you run Safe Synthesizer:

```bash title="Use the classification server"
export NSS_INFERENCE_ENDPOINT=http://127.0.0.1:8000/v1
export NSS_INFERENCE_MODEL=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
export NSS_INFERENCE_TIMEOUT=300
export NSS_INFERENCE_REQUEST_OPTIONS='{"temperature": 1.0, "top_p": 0.95, "thinking_token_budget": 4000}'
```

Keep the last two lines. With an endpoint, Safe Synthesizer applies none of the
profile's settings, so without them each request times out after 60 seconds
and the model reasons without a token budget. In a notebook, set the same
values in `os.environ` before classification starts.

- The server holds 95% of the GPU's memory until you stop it with Ctrl-C, so
  use it for `plan_columns()`, `replace_pii()`, and
  `safe-synthesizer run replace-pii`. Stop it, and unset
  `NSS_INFERENCE_ENDPOINT`, before training or generating on the same GPU.
- Binding to `127.0.0.1` keeps the data on this machine, but any user of the
  machine can call the server. To require a key, start the server with
  `VLLM_API_KEY` set and set `NSS_INFERENCE_KEY` to the same value.

## Standalone Replacement

Replace PII in a complete dataset without holdout, training, generation, or
evaluation:

!!! note "Use standalone replacement to check the column settings"
    Standalone replacement is for reviewing and refining PII replacement
    before a full run, not a privacy step on its own. It replaces only the
    kinds of PII it knows and can miss PII in free text, so its output can
    still identify people. Run the full pipeline to produce data you share.

```bash
safe-synthesizer run replace-pii \
  --config config.yaml \
  --data-source data.csv \
  --output-file pii_replaced.csv
```

The output is Parquet when its path ends in `.parquet`, and CSV otherwise.
Without `--output-file`, the command writes `<input name>_pii_replaced.csv` to
the run directory, or `.parquet` for Parquet input, such as
`data_pii_replaced.csv` for `data.csv`. The column settings and configuration files are
always written, as in [Review and Reuse the Column Settings](#review-and-reuse-the-column-settings).
Columns that aren't replaced come back exactly as given. A CSV also keeps its
missing-value markers, such as `N/A`.

The SDK equivalent returns a `TransformResult` and writes only the files you
name:

```python
result = (
    SafeSynthesizer(config)
    .with_data_source("data.csv")
    .replace_pii(
        "pii_replaced.csv",
        config_output_path="safe-synthesizer-config.yaml",
    )
)
```

## How Replacement Works Internally

For the exact rules -- how replacements stay consistent and distinct, how
discovery batches and retries LLM requests, which detector owns which entity
type, and how the local server is isolated -- see
[PII Replacement Internals](https://github.com/NVIDIA-NeMo/Safe-Synthesizer/blob/main/design.md#pii-replacement-internals)
in `design.md`.
