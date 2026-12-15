# ---
# jupyter:
#   # SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#   # SPDX-License-Identifier: Apache-2.0
#   kernelspec:
#     display_name: .venv (3.13.12)
#     language: python
#     name: python3
#   language_info:
#     codemirror_mode:
#       name: ipython
#       version: 3
#     file_extension: .py
#     mimetype: text/x-python
#     name: python
#     nbconvert_exporter: python
#     pygments_lexer: ipython3
#     version: 3.13.12
# ---

# %% [markdown]
# # Review the PII Replacement Plan Before Training
#
# #### What you'll learn
#
# Before training, NeMo Safe Synthesizer replaces personally identifiable information (PII) in your data. An LLM drafts each column's settings: what kind of data it holds, whether it is replaced, and how the new values should be generated. In this notebook, you'll draft those settings without training anything, review them, edit them if needed, and then train with exactly the settings you reviewed.
#
# The example also shows how to keep a column the LLM marks as PII. The simulated hospital wants to compare readmission rates by attending physician, so it keeps the physicians' names instead of replacing them.
#
# The steps are:
#
# 1. Draft the column settings from the data with `plan_columns()`.
# 2. Review the saved settings file, `column_settings.yaml`.
# 3. Edit the file to correct a column or keep a column you need.
# 4. Run the pipeline with the reviewed file and check the PII results in the evaluation report.
#
# > Runtime: Running the complete notebook takes about an hour on an NVIDIA A100, most of it fine-tuning. A first run may take longer while model files are downloaded.
#
# > The dataset used here is the simulated hospital admissions dataset from the [Healthcare Hospital Readmissions](healthcare-hospital-readmissions.ipynb) tutorial. It was generated with [NVIDIA NeMo Data Designer](https://docs.nvidia.com/nemo/datadesigner/getting-started/welcome) and contains no real patient data.

# %% [markdown]
# ## 1. Environment
#
# Run the cell below to install NeMo Safe Synthesizer with the engine and CUDA 12.9 extras. If it is already installed in your notebook environment, you can skip this cell. A GPU that supports CUDA 12.9 is required for column classification, training, and generation. The cell requires [uv](https://docs.astral.sh/uv/).

# %% tags=["install-safe-synthesizer"]
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import sys
import tempfile

# Installs NeMo Safe Synthesizer into this kernel's environment. Use CUDA=130 for CUDA 13, or CUDA=cpu.
# The installer is saved in a private temporary directory and runs only if the download succeeds.
installer = f"{tempfile.mkdtemp()}/install_nss.sh"
# !curl -fsSL -o "{installer}" https://github.com/NVIDIA-NeMo/Safe-Synthesizer/releases/latest/download/install_nss.sh && UV_PROJECT_ENVIRONMENT="{sys.prefix}" NSS_PYTHON="{sys.executable}" CUDA=129 bash "{installer}"

# %%
import html

import numpy as np
import pandas as pd
from faker import Faker
from IPython.display import Markdown, display

# %% [markdown]
# ## 2. Load the admissions data
#
# Pandas infers quoted numeric CSV fields as integers, so the explicit string dtype below preserves leading zeros in postal codes.
#
# The dataset has no clinician column, so the cell also adds one for this example: each admission gets one of 100 made-up attending physicians, some with more admissions than others.

# %%
source_df = pd.read_csv(
    "datasets/hospital_readmissions_synthetic_2026_08_18.csv",
    dtype={"postal_code": "string"},
)

# Add a made-up attending physician to each admission. The fixed seeds keep the names and assignments the
# same across runs.
fake = Faker("en_US")
fake.seed_instance(318)
physicians = []
while len(physicians) < 100:
    name = f"{fake.first_name()} {fake.last_name()}"
    if name not in physicians:
        physicians.append(name)
rng = np.random.default_rng(318)
source_df.insert(
    source_df.columns.get_loc("full_name") + 1,
    "attending_physician",
    rng.choice(physicians, size=len(source_df), p=rng.dirichlet(np.full(len(physicians), 2.0))),
)

print(f"Loaded {len(source_df):,} admissions with {source_df.shape[1]} fields, including attending_physician.")
display(source_df.head(3))

# %% [markdown]
# ## 3. Choose where column classification runs
#
# By default, the classification LLM runs in a temporary vLLM server on this machine's GPU, so no API key is needed and the data stays on this machine. The local model needs an 80 GB GPU and downloads about 66 GB the first time it runs.
#
# To use a hosted service instead, such as the NVIDIA API at `https://integrate.api.nvidia.com/v1`, set `NSS_INFERENCE_ENDPOINT`, `NSS_INFERENCE_MODEL`, and `NSS_INFERENCE_KEY` in the next cell. You can obtain an API key from [build.nvidia.com](https://build.nvidia.com/settings/api-keys). Column samples are then sent to that service. See [Where classification requests go](../user-guide/environment.md#where-classification-requests-go) for details.

# %%
import os

# Keep the data split and generated replacements reproducible across tutorial runs.
SPLIT_SEED = 318

# Optional: classify with a hosted service instead of a local vLLM server.
# import getpass
# os.environ["NSS_INFERENCE_ENDPOINT"] = "https://integrate.api.nvidia.com/v1"
# os.environ["NSS_INFERENCE_MODEL"] = "nvidia/nemotron-3-ultra-550b-a55b"
# os.environ["NSS_INFERENCE_KEY"] = getpass.getpass("Paste inference API key: ")
if os.environ.get("NSS_INFERENCE_ENDPOINT"):
    print(f"Column classification sends requests to {os.environ['NSS_INFERENCE_ENDPOINT']}")
else:
    print("Column classification runs a local vLLM server on this machine's GPU")

# %% [markdown]
# ## 4. Draft the column settings (10 minutes)
#
# `plan_columns()` decides every column's settings: rules and the classification LLM decide what each column holds, and that decides whether it is replaced and how. Nothing is replaced or trained yet. With `output_path`, it saves the complete configuration and `column_settings.yaml` beside it. Review `column_settings.yaml`. Run this cell once; the next cell shows the file.

# %%
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

ARTIFACT_ROOT = "safe-synthesizer-artifacts/pii-replacement-review"
builder = (
    SafeSynthesizer(save_path=ARTIFACT_ROOT)
    .with_data_source(source_df)
    .with_replace_pii(seed=SPLIT_SEED)
    .with_data(random_state=SPLIT_SEED)
    .with_generate(num_records=5_000)
)

RUN_DIR = builder._workdir.run_dir
builder.plan_columns(output_path=RUN_DIR / "safe-synthesizer-config.yaml")
SETTINGS_PATH = RUN_DIR / "column_settings.yaml"
print(f"Draft column settings saved to {SETTINGS_PATH}")

# %%
# Show the settings file. Rerun this cell after editing the file; it does not draft the settings again.
# A Markdown code block takes the notebook's own colors, so it stays readable in dark themes.
display(Markdown(f"```yaml\n{SETTINGS_PATH.read_text().rstrip()}\n```"))

# %% [markdown]
# ## 5. Review the column settings
#
# The settings are a draft from an LLM, so check them against what you know about the data. The file lists every column, with every field written out:
#
# - `entity_type` says what the column holds, for example `full_name`, `unique_identifier`, `free_text`, `gender` or `other`.
# - `replace` says whether PII replacement replaces the column. It follows the entity type: names and contact details are replaced, and context such as gender, city or state is kept. For IDs and free text, LLM classification decides: only those whose values may contain personal information are replaced, so an order number or a column of category labels is kept.
# - `pattern` sets how values are written: for a replaced text column, the format of its new values; for dates and numbers, their format.
# - `depends_on` lists the columns a replacement follows, and `sampler_values` translates values of a guiding column, such as `sex`, to values the sampler understands.
# - `categorical`, `evaluate_quality` and the allowed values (`enum_values`, `min_value`, `max_value` and the string lengths) say how generation and evaluation treat the column. The allowed values stay `auto` until a full run fills them in from the training data.
#
# The sampler and locale are set in the configuration as `replace_pii.sampler` and `data.locale`, not in this file.
#
# Check the settings:
#
# - **Nothing sensitive is kept.** Every identifier, name, contact detail, street address, and date of birth should have `replace: true`. A sensitive column with `replace: false` reaches the model as is.
# - **Nothing is replaced that you need to keep.** Clinical fields such as diagnosis, labs, and charges should have `replace: false`. So should a column you decide to keep, such as `attending_physician` in this example.
# - **Each `entity_type` is right.** It decides what kind of value is generated, for example `full_name` or `unique_identifier`.
# - **Each `pattern` keeps the format you need.** Without one, a replaced identifier gets random letters and digits in the original's layout, so a fixed prefix such as `MRN-` is not kept.
# - **The `depends_on` links make sense.** A missing link means those values are replaced independently, so they may no longer match.
# - **Free text is scanned.** Written notes such as `discharge_summary` should have `entity_type: free_text` and `replace: true`, so names and other PII inside them are found and replaced.
#
# Some kinds of values are never replaced as whole columns: cities, states, ZIP codes, countries, organizations, genders, ethnicities, and ordinary dates such as admission dates. They keep `replace: false` by design, and they may guide other replacements.

# %% [markdown]
# ## 6. Edit the column settings
#
# To change a column, edit `column_settings.yaml` at the path the draft cell printed, then rerun the display cell above to see the result.
#
# **Keep `attending_physician`.** This step is required in this example. The LLM most likely classifies `attending_physician` as a name to replace, because it holds people's names. To keep the original names for analytics by physician, set its `replace` to `false`. Your draft may differ: the entry may say `entity_type: free_text`, or have no `depends_on`. It often looks like this:
#
# ```yaml
# attending_physician:
#   value_type: text
#   entity_type: full_name
#   pattern: null
#   categorical: false
#   replace: false   # was true
#   evaluate_quality: false   # changes in #867
#   depends_on: []
# ```
#
# A kept column reaches the model unchanged, so its values can appear in the synthetic data. Keep a column of names only when your data-sharing rules allow those names to be shared. The run will warn that `attending_physician (full_name) is kept, not replaced`; that warning confirms your edit.
#
# Other edits you may need:
#
# - **Columns:** correct a column's `entity_type`, `replace` or `pattern`. For example, to keep the `MRN-` prefix of medical record numbers such as `MRN-4C806C7840`, give the `mrn` column a pattern. `&` stands for a digit or an uppercase letter, and `#` for a digit:
#
#   ```yaml
#   mrn:
#     entity_type: unique_identifier
#     pattern: MRN-&&&&&&&&&&
#     replace: true
#   ```
#
# - **Value mapping:** in a guiding column's `sampler_values`, map each value as it appears in your data to one or more values the sampler accepts. Gender uses `female` and `male` for every sampler. Matching ignores case, and a value mapped to several sampler values can draw from any of them. For example:
#
#   ```yaml
#   sex:
#     sampler_values:
#       W: [female]
#       Unknown: [female, male]
#   ```
#
# When the settings are right, run the next cell. It loads and checks the file, and stops if `attending_physician` would still be replaced. A sampler value with a typo stops with a message naming it. A value in a guiding column that matches no sampler value and has no entry also stops, with a message giving the column and how many values are missing.

# %%
# Use the reviewed file. Every field holds a value, so the classification LLM does not run again.
builder = builder.with_data(columns=str(SETTINGS_PATH))
reviewed = builder.plan_columns()
if reviewed["attending_physician"].replace:
    raise ValueError(
        f"attending_physician would still be replaced. Set its replace to false in {SETTINGS_PATH}, save the "
        "file, and rerun this cell."
    )
replaced_columns = [name for name, column in reviewed.items() if column.replace]
print(f"Using the reviewed settings: {len(replaced_columns)} columns will be replaced.")
print("attending_physician is kept unchanged.")

# %% [markdown]
# ## 7. Train, generate, and evaluate (1 hour)
#
# The next cell runs the complete pipeline with the reviewed column settings. It sets aside 499 records for evaluation, replaces PII in the remaining 9,498 records before fine-tuning the default SmolLM3 model, generates 5,000 synthetic records, and evaluates the result. The outputs are saved under `ARTIFACT_ROOT`.

# %%
builder.run()
results = builder.results
print(f"Generated {len(results.synthetic_data):,} synthetic admissions.")

# %% [markdown]
# ## 8. See what replacement changed
#
# The run saved the training records as they were before and after PII replacement. The next cell shows three of them, picked at random with the tutorial's seed, with each replaced column's original and new value. `attending_physician` is included to show a column the settings keep. In `discharge_summary`, only the PII found in the text is replaced; the rest of the text is unchanged.

# %%
# Both files hold the same training records in the same order. Each column keeps its type from
# loading. Postal codes keep their leading zero. Dates show as timestamps, and decimals as
# numbers, so 12.50 shows as 12.5.
before = pd.read_parquet(builder._workdir.dataset.training)
after = pd.read_parquet(builder._workdir.dataset.transformed_training)
shown_columns = replaced_columns + ["attending_physician"]

for number, row in enumerate(before.sample(n=3, random_state=SPLIT_SEED).index, start=1):
    display(Markdown(f"**Record {number} of 3**"))
    record = pd.DataFrame({"Before": before.loc[row, shown_columns], "After": after.loc[row, shown_columns]})
    styled = record.style.set_properties(**{"text-align": "left", "white-space": "pre-wrap"})
    styled = styled.set_table_styles(
        [
            {"selector": "th.col_heading", "props": [("text-align", "center")]},
            # Space below each table, so the next record's label sits closer to its own table.
            {"selector": "", "props": [("margin-bottom", "2em")]},
        ]
    )
    display(styled)

# %% [markdown]
# ## 9. Check the PII results in the evaluation report
#
# Open the **Data Privacy** page of the report below. Its **PII Replacement and Replay** table lists each replaced column, how its values were replaced, how much PII was found in the training data, and how many original values reappear in the synthetic data (PII Replay). Free-text columns list each kind of PII found in them. These results support review; they do not certify compliance or approve the data for sharing.

# %%
report_html = results.evaluation_report_html
if report_html:
    # srcdoc, not a data: URL: Chrome blanks data: URLs over 2 MB, and the base keeps the report's #section links in the frame.
    report_doc = report_html.replace("<head>", '<head><base href="about:srcdoc">', 1)
    frame = (
        f'<iframe srcdoc="{html.escape(report_doc)}" sandbox="allow-scripts allow-popups" '
        'width="100%" height="850"></iframe>'
    )
    # Raw display: HTML() warns about a bare <iframe>, and IFrame() cannot take srcdoc.
    display({"text/html": frame}, raw=True)
else:
    display(Markdown("The run did not return an HTML evaluation report."))


# %% [markdown]
# ## 10. Compare admissions by physician
#
# Because `attending_physician` was kept, the synthetic data uses the same physician names, so per-physician analytics work on it. The next cell compares each physician's share of admissions and 30-day readmission rate in the source and synthetic data, for the 10 physicians with the most admissions. Rates for a single physician rest on about a hundred admissions, so expect them to differ by several points.

# %%
def by_physician(df: pd.DataFrame) -> pd.DataFrame:
    # The synthetic data may hold the flag as text, so compare as text.
    readmitted = df["readmitted_within_30_days"].astype(str).eq("True")
    grouped = readmitted.groupby(df["attending_physician"])
    return pd.DataFrame({"Share of admissions": grouped.size() / len(df), "Readmission rate": grouped.mean()})


comparison = pd.concat(
    {"Source": by_physician(source_df), "Synthetic": by_physician(results.synthetic_data)}, axis=1
)
comparison = comparison.sort_values(("Source", "Share of admissions"), ascending=False).head(10)
display(comparison.style.format("{:.1%}", na_rep="-"))

# %% [markdown]
# ## Next steps
#
# - To reuse reviewed column settings in a later run, pass the file's path with `with_data(columns=...)`, or set `data.columns` in a configuration file, or run the saved `safe-synthesizer-config.yaml`.
# - See [Customizing PII Replacement](../user-guide/customize-pii-replacement.md) for entity types, pattern symbols, samplers, and the main settings.
# - See the [Healthcare Hospital Readmissions](healthcare-hospital-readmissions.ipynb) tutorial for utility checks on the same data.
