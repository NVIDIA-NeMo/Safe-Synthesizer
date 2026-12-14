# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Column value types, which value type detection sets and the dataset profile records."""

from __future__ import annotations

from enum import StrEnum

__all__ = ["ValueType"]


class ValueType(StrEnum):
    """How a column's values are stored, set by value type detection. PII replacement never changes it."""

    TEXT = "text"
    """Anything else, such as codes, names and free text. Stored as Python strings."""

    INTEGER = "integer"
    """Whole numbers with no leading zero or ``+`` sign, or formatted such as ``$1,234``. Stored as pandas ``Int64``."""

    DECIMAL = "decimal"
    """Plain decimal numbers, or formatted such as ``$1,234.50``, ``12%`` or ``163.1 lbs``. Stored as pandas
    ``Float64``; the decimal places are the pattern."""

    DATETIME = "datetime"
    """Dates or date-times that one strftime format reads and prints back exactly. Stored as pandas
    ``datetime64`` when read from text; ``datetimes_to_text`` writes them back with the pattern. The
    pattern may use ``%-m``, ``%-d``, ``%-H`` and ``%-I`` for numbers with no leading zero, and may
    hold only a time of day, such as ``%H:%M:%S``; see ``ColumnProfile.is_time_only``."""

    NESTED = "nested"
    """Lists and dicts, as JSONL and Parquet inputs hold them. Stored as compact JSON text; training records
    and the generation schema hold JSON arrays and objects, and output gives the lists and dicts back."""

    EMPTY = "empty"
    """Every value is missing."""
