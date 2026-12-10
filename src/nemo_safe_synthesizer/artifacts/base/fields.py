# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Data models for field type classification and per-column statistics.

Classes:

    FieldType: How the quality metrics treat a column, read from the dataset profile.
    FieldFeatures: Summary statistics of a single DataFrame column.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class FieldType(StrEnum):
    """How the quality metrics treat a column, from its dataset profile; see ``field_type``.

    Used by ``evaluation`` to dispatch type-specific
    processing logic (e.g., numeric metrics vs. text similarity).
    """

    EMPTY = "empty"
    NUMERIC = "numeric"
    CATEGORICAL = "categorical"
    TEXT = "text"
    OTHER = "other"


class FieldFeatures(BaseModel):
    """Summary statistics of a single DataFrame column.

    Captures the column's evaluation type, value counts, missing-data rates and
    mean string length. Produced by ``describe_values`` in the
    ``analyzers.field_features`` module.
    """

    name: str = Field(description="Column name in the source DataFrame.")
    type: FieldType = Field(description="How the quality metrics treat the column, from its dataset profile.")

    count: int = Field(description="Number of non-null values.")

    unique_count: int = Field(description="Number of unique non-null values.")
    unique_percent: float = Field(description="Percentage of values that are unique, relative to non-null count.")

    missing_count: int = Field(description="Number of null/missing values.")
    missing_percent: float = Field(description="Percentage of values that are missing, relative to total count.")

    avg_str_length: float = Field(
        description="Mean string-representation length among non-null values.",
    )
