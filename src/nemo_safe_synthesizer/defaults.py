# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Default constants for the Safe Synthesizer pipeline.

Includes artifact paths, logging parameters, training and generation
defaults, prompt templates, and miscellaneous constants shared across
modules.
"""

from __future__ import annotations

import os
from pathlib import Path

# default artifacts path
DEFAULT_ARTIFACTS_PATH = Path("./safe-synthesizer-artifacts").resolve()
DEFAULT_CONFIG_SAVE_NAME = "safe-synthesizer-config.json"

# number of records tabular generation targets when ``generation.num_records`` is "auto"
DEFAULT_NUM_RECORDS = 1000

# logging parameters
LOG_DASHES = "-" * 100
LOG_NUM_ERRORS = 10
MAX_ERR_COL_WIDTH = 80
# Human-readable JSON error messages, particularly for general schema validation
# categories in prod. Schema validation messages are based on
# https://json-schema.org/draft/2020-12/json-schema-validation#name-a-vocabulary-for-structural
HUMAN_READABLE_ERR_MSGS = {
    # JSON schema errors
    "type": "Invalid field type",
    "enum": "Invalid field value",
    "const": "Invalid field value",
    "multipleOf": "Field value must be a multiple of a given number",
    "maximum": "Field value must be less than or equal to a given number",
    "exclusiveMaximum": "Field value must be less than a given number",
    "minimum": "Field value must be greater than or equal to a given number",
    "exclusiveMinimum": "Field value must be greater than a given number",
    "maxLength": "Field value must be at most a given length",
    "minLength": "Field value must be at least a given length",
    "pattern": "Field value must match a given pattern",
    "maxItems": "Field value must have at most a given number of items",
    "minItems": "Field value must have at least a given number of items",
    "uniqueItems": "Field value must have unique items",
    "maxContains": "Field value must contain at most a given number of items",
    "minContains": "Field value must contain at least a given number of items",
    "maxProperties": "Field value must have at most a given number of properties",
    "minProperties": "Field value must have at least a given number of properties",
    "required": "Missing required field",
    "dependentRequired": "Missing required field based on another field",
    # JSON decode errors
    "Invalid JSON: Unterminated string starting at": "Invalid JSON: Unterminated string",
    # Groupby errors
    "groupby": "Groupby generation failed",
}

# project paths
PACKAGE_PATH = Path(__file__).parent
PROJECT_PATH = PACKAGE_PATH.parent
DEFAULT_BASE_OUTPUT_PATH = PACKAGE_PATH.parent / "local_data"

# evaluation parameters
EVAL_STEPS = 0.3
DEFAULT_VALID_RECORD_EVAL_BATCH_SIZE = 16
NUM_EVAL_BATCHES_TABULAR = 1
NUM_EVAL_BATCHES_GROUPED = 1

# timeseries

# Pseudo-group column name for single-sequence time series
# This column is added internally when no group column is specified,
# allowing unified processing of grouped and ungrouped time series.
# It is excluded from JSONL conversion so the model never sees it.
PSEUDO_GROUP_COLUMN = "__nss_sequence_id"
DEFAULT_EXCLUDE_COLUMNS: tuple[str, ...] = (PSEUDO_GROUP_COLUMN,)

# Per-request PII inference timeout unless NSS_INFERENCE_TIMEOUT or a local
# serving profile sets one.
DEFAULT_NSS_INFERENCE_TIMEOUT_SECONDS = 60.0
# PII replacement v3 runs this model in a local vLLM server, from its bundled
# profile, when no inference endpoint or model is configured.
DEFAULT_NSS_INFERENCE_LOCAL_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
# A planning run writes the complete configuration, which names the reviewed
# reviewed ``replace_pii.replacement_plan`` written beside it.
RESOLVED_CONFIG_FILENAME = "safe-synthesizer-config.yaml"
PII_REPLACEMENT_PLAN_FILENAME = "pii_replacement_plan.yaml"

# Nemotron-Personas parquet assets for the PII sampler (``datasets/{locale}.parquet``).
NSS_NEMOTRON_PERSONAS_PATH_ENV = "NSS_NEMOTRON_PERSONAS_PATH"


def default_nemotron_personas_path() -> Path:
    """Return the Nemotron-Personas sampler assets root directory.

    Resolution order: ``NSS_NEMOTRON_PERSONAS_PATH`` environment variable, then
    ``~/.data-designer/managed-assets``.
    """
    env = os.environ.get(NSS_NEMOTRON_PERSONAS_PATH_ENV)
    if env:
        return Path(env).expanduser()
    return Path.home() / ".data-designer" / "managed-assets"


# training +  parameters
DEFAULT_BASE_SEQ_LENGTH = 2048
MAX_ROPE_SCALING_FACTOR = 6
DEFAULT_MAX_SEQ_LENGTH = DEFAULT_BASE_SEQ_LENGTH * MAX_ROPE_SCALING_FACTOR

PROMPT_TEMPLATE = "[INST] {instruction} {schema} [/INST]{prefill}"
DEFAULT_INSTRUCTION = "Generate a JSONL dataset with the following columns: "
DEFAULT_SAMPLING_PARAMETERS = {
    "repetition_penalty": 1.0,
    "temperature": 0.9,
    "top_k": 0,
    "top_p": 1,
}
MAX_NUM_PROMPTS_PER_BATCH = 100
TRAIN_SET_SIZE_BUFFER = 100

# training examples
NUM_OVERLAP_RECORDS = 3

FIXED_RUNTIME_LORA_ARGS = {"use_rslora": True}
FIXED_RUNTIME_GENERATE_ARGS = {"top_k": -1, "min_p": 0}
RUNTIME_MODEL_ARCHIVE_NAME = "model"
RUNTIME_MODEL_CONFIG_NAME = "safe-synthesizer-config"

# miscellaneous
EPS = 1e-15
NUM_SPECIAL_TOKENS = 2
DEFAULT_CACHE_PREFIX = "safe-synthesizer-dataset-cache"
DEFAULT_ATTN_IMPLEMENTATION = "FLASH_ATTN"
BACKUP_ATTN_IMPLEMENTATION = "sdpa"
