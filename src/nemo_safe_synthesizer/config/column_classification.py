# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Settings for LLM classification, which decides what each column means."""

from __future__ import annotations

from pydantic import Field

from ..configurator.parameters import Parameters
from ..defaults import DEFAULT_NSS_INFERENCE_LOCAL_MODEL

__all__ = ["ColumnClassificationParameters"]


class ColumnClassificationParameters(Parameters):
    """The top-level ``column_classification`` section: how NSS decides each column's entity type.

    Rule-based classification always runs. LLM classification then decides the entity type of every
    column whose ``entity_type`` is ``auto`` in ``data.columns``, the columns a replaced column
    depends on, and how dependency values map to the PII sampler's values. It runs whether PII
    replacement is on or off, because the entity types also decide which columns are categorical and
    which the quality metrics score. It doesn't run when ``use_llm`` is false, in a ``--validate`` run,
    or on a rerun with a saved ``column_settings.yaml``, which sets every field it decides. When every
    column it could classify has its entity type set in ``data.columns``, it classifies nothing but
    still proposes patterns, chooses dependencies and maps values for the replaced columns.

    Without an endpoint, NSS runs the model in a managed local vLLM server. An OpenAI-compatible
    endpoint is supplied at runtime through ``NSS_INFERENCE_ENDPOINT`` or ``--inference-endpoint-url``
    and is never saved in the configuration, nor is the API key.
    """

    use_llm: bool = Field(
        default=True,
        description=(
            "Whether LLM classification runs. False uses rule-based classification only and starts no LLM. "
            "The rules find few kinds of PII, so with false, set the entity_type of PII columns in data.columns."
        ),
    )
    model_id: str | None = Field(
        default=None,
        description=(
            "Model for LLM classification. When unset, uses NSS_INFERENCE_MODEL. Without an inference endpoint, "
            "selects the bundled local vLLM profile and defaults to "
            f"{DEFAULT_NSS_INFERENCE_LOCAL_MODEL}; with an endpoint, a model ID is required."
        ),
    )
    max_workers: int = Field(
        default=8,
        ge=1,
        description="Maximum concurrent requests for LLM classification. Must be at least 1.",
    )
