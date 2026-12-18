# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Callable
from enum import StrEnum
from functools import reduce

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_integer_dtype, is_numeric_dtype
from pydantic import BaseModel, Field

from ...config.columns import ValueType
from ...data_processing.dataset_profile import ColumnProfile
from ...evaluation.data_model.evaluation_score import EvaluationScore
from ...evaluation.statistics import stats
from ...observability import get_logger
from ...pii_replacer.transform_result import ColumnStatistics

logger = get_logger(__name__)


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
    mean string length. Produced by ``describe_values``.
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


def field_type(column: ColumnProfile) -> FieldType:
    """Return how the quality metrics treat a column, from its profile.

    Evaluation never guesses a column's type from its values, so a column's training and
    synthetic copies always get the same type.

    - ``EMPTY``: every value is missing.
    - ``OTHER``: the profile's ``evaluate_quality`` is false, so no quality metric scores it,
      such as IDs and dates that aren't categorical.
    - ``CATEGORICAL``: categorical; metrics compare each value's share.
    - ``NUMERIC``: INTEGER or DECIMAL and not categorical; metrics compare histograms.
    - ``TEXT``: TEXT and not categorical, such as free text, names, cities and ZIP codes; scored
      by the text metrics.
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


def describe_values(field_name: str, data: pd.Series, evaluation_type: FieldType) -> FieldFeatures:
    """Count a column's values for the report; ``evaluation_type`` comes from ``field_type``.

    Args:
        field_name: Column name used as the ``FieldFeatures.name``.
        data: The column data as a pandas Series.
        evaluation_type: The column's evaluation type.

    Returns:
        A ``FieldFeatures`` with the column's counts and mean string length.
    """
    total_count = len(data)
    non_na_data = data.dropna()
    non_na_count = int(non_na_data.count())
    unique_count = int(non_na_data.nunique())
    missing_count = total_count - non_na_count
    lengths = [len(str(entry)) for entry in non_na_data]
    return FieldFeatures(
        name=field_name,
        type=evaluation_type,
        count=non_na_count,
        unique_count=unique_count,
        unique_percent=(round(unique_count / non_na_count * 100, 4) if non_na_count > 0 else 0),
        missing_count=missing_count,
        missing_percent=(round(missing_count / total_count * 100, 4) if total_count > 0 else 0),
        avg_str_length=round(sum(lengths) / non_na_count, 4) if non_na_count > 0 else 0,
    )


def _comparable_numbers(training: pd.Series, synthetic: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return two numeric columns with equal numbers written alike, for comparing a categorical column's value shares.

    Shares are counted by each value's text, and ``str(1.0)`` is ``"1.0"`` while ``str(1)`` is ``"1"``.
    Two integer columns, or a boolean one, are returned as they are, which keeps large integers exact.
    Otherwise whole numbers are written as integers and other numbers as floats, so ``1`` and ``1.0``
    are one value and ``1.4`` is another.
    """
    if (
        (is_integer_dtype(training) and is_integer_dtype(synthetic))
        or is_bool_dtype(training)
        or is_bool_dtype(synthetic)
    ):
        return training, synthetic
    return _whole_numbers_as_int(training), _whole_numbers_as_int(synthetic)


def _whole_numbers_as_int(values: pd.Series) -> pd.Series:
    """Return ``values`` as Python numbers, whole numbers as ``int``; blanks stay ``pd.NA``."""
    numbers = values.astype("Float64")
    written = [int(v) if pd.notna(v) and float(v).is_integer() else v for v in numbers]
    return pd.Series(written, index=values.index, dtype=object)


class EvaluationField(BaseModel):
    """Per-column evaluation metadata and distribution scores."""

    name: str = Field(description="Column name from the original dataframe.")
    training_field_features: FieldFeatures = Field(
        description="Evaluation type, from the dataset profile, and descriptive statistics for the training column."
    )
    synthetic_field_features: FieldFeatures = Field(
        description="Evaluation type, the same as the training column's, and descriptive statistics for the synthetic column."
    )
    training_distribution: dict | None = Field(description="Binned distribution dict for the training column.")
    synthetic_distribution: dict | None = Field(description="Binned distribution dict for the synthetic column.")
    distribution_distance: float | None = Field(description="Jensen-Shannon distance between the two distributions.")
    distribution_stability: EvaluationScore | None = Field(
        description="Graded score derived from the distribution distance."
    )
    column_statistics: ColumnStatistics | None = Field(
        description="PII entity counts and transform metadata, if available."
    )

    @staticmethod
    def from_series(
        name: str,
        training: pd.Series,
        synthetic: pd.Series,
        field_type: FieldType,
        column_statistics: ColumnStatistics | None = None,
    ) -> EvaluationField:
        """Build an ``EvaluationField`` from paired training/synthetic column.

        Normally called internally by ``EvaluationDatasets``; direct use is
        rarely needed.

        Args:
            name: Column name.
            training: Training column data.
            synthetic: Synthetic column data.
            field_type: How the quality metrics treat the column, from its dataset profile
                (see ``field_type``). Both copies share it.
            column_statistics: PII entity metadata to attach, if available.

        Returns:
            A fully populated ``EvaluationField`` with computed distributions
            and stability score. NUMERIC columns compare histograms and CATEGORICAL columns
            compare each value's share, with blanks as a value of their own, so a synthetic copy
            that is all blank scores by how full the training copy is. Other columns, NUMERIC
            columns whose synthetic copy holds non-numbers, and columns with no training values get
            no distribution.
        """
        training_field_features = describe_values(name, training, field_type)
        synthetic_field_features = describe_values(name, synthetic, field_type)
        training_distribution = None
        synthetic_distribution = None
        distribution_distance = None
        distribution_stability = None
        has_values = training_field_features.count > 0
        # Generated values that aren't numbers, possible only in DataFrames passed in directly, can't be binned.
        both_numeric = is_numeric_dtype(training) and is_numeric_dtype(synthetic)

        # TODO Synthesizer only, but not making conditional until more new config/control is baked up.
        if field_type == FieldType.NUMERIC and has_values and both_numeric:
            bins = stats.get_numeric_distribution_bins(training, synthetic)
            training_distribution = stats.get_numeric_field_distribution(training, bins)
            synthetic_distribution = stats.get_numeric_field_distribution(synthetic, bins)
            distribution_distance = stats.compute_distribution_distance(training_distribution, synthetic_distribution)
            distribution_stability = EvaluationField.get_field_distribution_stability(distribution_distance)
        elif field_type == FieldType.CATEGORICAL and has_values:
            if both_numeric:
                training, synthetic = _comparable_numbers(training, synthetic)
            training_distribution = stats.get_categorical_field_distribution(training)
            synthetic_distribution = stats.get_categorical_field_distribution(synthetic)
            distribution_distance = stats.compute_distribution_distance(training_distribution, synthetic_distribution)
            distribution_stability = EvaluationField.get_field_distribution_stability(distribution_distance)

        return EvaluationField(
            name=name,
            training_field_features=training_field_features,
            synthetic_field_features=synthetic_field_features,
            training_distribution=training_distribution,
            synthetic_distribution=synthetic_distribution,
            distribution_distance=distribution_distance,
            distribution_stability=distribution_stability,
            column_statistics=column_statistics,
        )

    @staticmethod
    def get_average_divergence(fields: list[EvaluationField]) -> float:
        """Compute the mean Jensen-Shannon divergence across a list of fields."""
        if len(fields) > 0:
            average_divergence = reduce(
                lambda x, y: x + y,
                [f.distribution_distance for f in fields if f.distribution_distance is not None],
                0.0,  # ENGPROD-6, default accumulator value may be required
            ) / len(fields)
            return average_divergence
        return 0.0

    @staticmethod
    def text_js_scaling_func(average_divergence: float) -> float:
        """Scale average JS divergence for text data using a linear equation.

        Args:
            average_divergence: Mean JS divergence across text fields.

        Returns:
            A score in the range ``[1.5, 10]``.
        """
        # Scaling with linear equation penalizes the lower range scores drastically, setting the lower values to 15 instead of 0.
        # More explained in this doc.
        if average_divergence > 0.8:
            score = 1.5
        elif average_divergence < 0.12:
            score = 10.0
        else:
            score = -12.5 * average_divergence + 11.5
        return score

    @staticmethod
    def tabular_js_scaling_func(average_divergence: float) -> float:
        """Scale average JS divergence for tabular data using a quadratic equation.

        Args:
            average_divergence: Mean JS divergence across tabular fields.

        Returns:
            A score in the range ``[0, 10]``.
        """
        if average_divergence > 0.99:
            score = 0.0
        elif average_divergence < 0.02:
            score = 10.0
        else:
            score = 7.44 * average_divergence**2 - 16.646 * average_divergence + 10.305
        return score

    @staticmethod
    def get_field_distribution_stability(
        average_divergence: float,
        js_scaling_func: Callable[[float], float] | None = None,
    ) -> EvaluationScore:
        """Convert an average JS divergence into a graded ``EvaluationScore``.

        Args:
            average_divergence: Mean JS divergence across fields.
            js_scaling_func: Scaling function mapping divergence to a 0--10
                score. Defaults to ``tabular_js_scaling_func``.

        Returns:
            A finalized ``EvaluationScore`` with grade and scaled score.
        """
        js_scaling_func = js_scaling_func or EvaluationField.tabular_js_scaling_func
        try:
            if np.isnan(average_divergence):
                return EvaluationScore()
            score = js_scaling_func(average_divergence)
            return EvaluationScore.finalize_grade(average_divergence, score)
        except Exception as e:
            logger.exception("Failed to calculate Field Distribution Stability SQS")
            return EvaluationScore(notes=str(e))
