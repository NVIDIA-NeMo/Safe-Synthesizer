# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Each column's evaluation type, read from the dataset profile, and its summary statistics.

Evaluation never guesses a column's type from its values: ``field_type`` reads it from the
saved ``DatasetProfile``, so a column's training and synthetic copies always get the same type.
``describe_values`` counts a column's values for the report.
"""

from __future__ import annotations

from pandas import Series

from ...data_processing.dataset_profile import ColumnProfile, ValueType
from ..base.fields import (
    FieldFeatures,
    FieldType,
)


def field_type(column: ColumnProfile) -> FieldType:
    """Return how the quality metrics treat a column, from its profile.

    - ``EMPTY``: every value is missing.
    - ``OTHER``: the profile's ``evaluate_quality`` is false, so no quality metric scores it,
      such as IDs, names and dates that aren't categorical.
    - ``CATEGORICAL``: categorical; metrics compare each value's share.
    - ``NUMERIC``: INTEGER or DECIMAL and not categorical; metrics compare histograms.
    - ``TEXT``: TEXT and not categorical, which ``evaluate_quality`` allows only for free text;
      scored by the text metrics.
    """
    if column.value_type == ValueType.EMPTY:
        return FieldType.EMPTY
    if not column.evaluate_quality:
        return FieldType.OTHER
    if column.categorical:
        return FieldType.CATEGORICAL
    if column.value_type in (ValueType.INTEGER, ValueType.DECIMAL):
        return FieldType.NUMERIC
    if column.value_type == ValueType.TEXT:
        return FieldType.TEXT
    return FieldType.OTHER


def describe_values(field_name: str, data: Series, evaluation_type: FieldType) -> FieldFeatures:
    """Count a column's values for the report; ``evaluation_type`` comes from ``field_type``.

    Args:
        field_name: Column name used as the ``FieldFeatures.name``.
        data: The column data as a pandas Series.
        evaluation_type: The column's evaluation type.

    Returns:
        A ``FieldFeatures`` with the column's counts and string lengths.
    """
    total_count = len(data)
    non_na_data = data.dropna()
    non_na_count = int(non_na_data.count())
    unique_values_list = non_na_data.unique().tolist()
    unique_count = len(unique_values_list)
    missing_count = total_count - non_na_count
    lengths = [len(str(entry)) for entry in non_na_data]
    return FieldFeatures(
        name=field_name,
        type=evaluation_type,
        count=non_na_count,
        unique_values_list=unique_values_list,
        unique_count=unique_count,
        unique_percent=(round(unique_count / non_na_count * 100, 4) if non_na_count > 0 else 0),
        missing_count=missing_count,
        missing_percent=(round(missing_count / total_count * 100, 4) if total_count > 0 else 0),
        min_str_length=min(lengths) if non_na_count > 0 else 0,
        max_str_length=max(lengths) if non_na_count > 0 else 0,
        avg_str_length=round(sum(lengths) / non_na_count, 4) if non_na_count > 0 else 0,
    )
