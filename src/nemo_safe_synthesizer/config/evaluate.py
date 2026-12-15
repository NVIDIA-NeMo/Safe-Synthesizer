# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import (
    Annotated,
    ClassVar,
)

from pydantic import (
    Field,
)

from ..configurator.parameters import (
    Parameters,
)

__all__ = [
    "AutocorrelationSimilarityParameters",
    "DEFAULT_AUTOCORRELATION_MAX_LAG",
    "DEFAULT_AUTOCORRELATION_MIN_POINTS",
    "EvaluationParameters",
    "RollingStatsSimilarityParameters",
    "TimeSeriesEvaluationParameters",
    "TimeSeriesMetricParameters",
    "WindowGroupMIAParameters",
]

DEFAULT_AUTOCORRELATION_MAX_LAG = 20
DEFAULT_AUTOCORRELATION_MIN_POINTS = 4
WINDOW_GROUP_MIA_MIN_WINDOWS = 20
DEFAULT_SQS_REPORT_COLUMNS: int = 250
DEFAULT_RECORD_COUNT = 5000
QUASI_IDENTIFIER_COUNT = 3


class TimeSeriesMetricParameters(Parameters):
    """Base for one time-series metric's parameters.

    Preflight validates ``value_columns`` for every subclass instance found on
    ``TimeSeriesEvaluationParameters``, naming the metric by ``metric_label``.
    """

    metric_label: ClassVar[str]

    value_columns: list[str] | None = Field(
        default=None,
        description=(
            "Numeric value columns to evaluate. Defaults to all shared columns inferred as numeric. "
            "Changing this selection changes the meaning of the aggregate score."
        ),
    )


class AutocorrelationSimilarityParameters(TimeSeriesMetricParameters):
    """Control autocorrelation similarity evaluation.

    Timestamp ordering and sequence grouping use the top-level time-series and
    data settings. The requested lag is capped automatically for short
    sequences, and undersized or constant training profiles are skipped. A
    constant synthetic profile paired with varying training data receives zero
    similarity.
    """

    metric_label: ClassVar[str] = "Autocorrelation"

    max_lag: int = Field(
        default=DEFAULT_AUTOCORRELATION_MAX_LAG,
        ge=1,
        description=(
            "Maximum requested lag; short sequences use a smaller stable lag cap. "
            "Scores computed with different lag horizons are not directly comparable."
        ),
    )
    min_points: int = Field(
        default=DEFAULT_AUTOCORRELATION_MIN_POINTS,
        ge=4,
        description="Minimum finite observations required in each sequence.",
    )
    max_groups: int = Field(
        default=128,
        ge=1,
        description="Maximum shared groups to evaluate using a reproducible sample to bound runtime.",
    )


class RollingStatsSimilarityParameters(TimeSeriesMetricParameters):
    """Control rolling statistics similarity evaluation.

    Timestamp ordering and sequence grouping use the top-level time-series and
    data settings. The rolling window is capped at half the shorter sequence,
    and undersized or constant training sequences are skipped. A constant or
    mostly missing synthetic sequence paired with varying training data
    receives zero similarity.
    """

    metric_label: ClassVar[str] = "Rolling Stats"

    window_size: int = Field(
        default=20,
        ge=3,
        description=(
            "Number of consecutive observations that count as local; variation faster than the window counts as "
            "local spread. Short sequences use a smaller window; see the Rolling Stats Similarity guide."
        ),
    )
    min_points: int = Field(
        default=4,
        ge=4,
        description=(
            "Minimum finite values in each training sequence, counted over the whole sequence. A synthetic sequence "
            "with fewer scores 0."
        ),
    )
    max_groups: int = Field(
        default=128,
        ge=1,
        description="Maximum shared groups to evaluate using a reproducible sample to bound runtime.",
    )


class WindowGroupMIAParameters(TimeSeriesMetricParameters):
    """Control window membership inference protection evaluation.

    Timestamp ordering and sequence grouping use the top-level time-series and
    data settings. The score needs grouped data and a holdout of at least two
    whole groups, which the pipeline creates when
    ``data.group_training_examples_by`` is set. Without them, only copy
    diagnostics are reported.
    """

    metric_label: ClassVar[str] = "Window membership inference"

    value_columns: list[str] | None = Field(
        default=None,
        description=(
            "Numeric value columns combined into each window. Defaults to all shared columns inferred as "
            "numeric, up to max_columns. Changing this selection changes the meaning of the score."
        ),
    )
    window_size: int = Field(
        default=10,
        ge=2,
        description=(
            "Number of consecutive observations compared as one window. Training and holdout windows use a "
            "stride of half the window_size, and synthetic windows use a stride of 1. Shorter windows detect "
            "partial copies in shorter sequences, and longer windows detect copies blurred by noise. Scores "
            "computed with different windows are not directly comparable."
        ),
    )
    max_windows: int = Field(
        default=1000,
        ge=WINDOW_GROUP_MIA_MIN_WINDOWS,
        description=(
            "Maximum training and holdout windows compared, each, using a reproducible sample across groups "
            "to bound runtime. Fewer windows make the score noisier but faster to compute. The score needs at "
            f"least {WINDOW_GROUP_MIA_MIN_WINDOWS} of each."
        ),
    )
    max_columns: int = Field(
        default=12,
        ge=1,
        description=(
            "Maximum automatically selected numeric columns combined into each window, chosen with a "
            "reproducible sample to bound runtime. Explicit value_columns are always used in full."
        ),
    )


class TimeSeriesEvaluationParameters(Parameters):
    """Metric-specific time-series evaluation configuration.

    Each metric's parameters are one ``TimeSeriesMetricParameters`` field.
    """

    enabled: bool | None = Field(
        default=None,
        description=(
            "Enable time-series evaluation metrics. Defaults to None, which follows "
            "time_series.is_timeseries. True requires top-level time-series mode."
        ),
    )
    autocorrelation: AutocorrelationSimilarityParameters = Field(
        default_factory=AutocorrelationSimilarityParameters,
        description="Autocorrelation similarity metric parameters.",
    )
    rolling_stats: RollingStatsSimilarityParameters = Field(
        default_factory=RollingStatsSimilarityParameters,
        description="Rolling statistics similarity metric parameters.",
    )
    window_group_mia: WindowGroupMIAParameters = Field(
        default_factory=WindowGroupMIAParameters,
        description="Window membership inference protection metric parameters.",
    )


class EvaluationParameters(Parameters):
    """Configuration for evaluating synthetic data quality and privacy.

    This class controls which evaluation metrics are computed and how they are configured.
    It includes privacy attack evaluations, statistical quality metrics, and downstream
    machine learning performance assessments.
    """

    mia_enabled: Annotated[
        bool,
        Field(
            title="mia_enabled",
            description="Enable membership inference attack evaluation for privacy assessment.",
        ),
    ] = True

    mia_excluded_columns: list[str] | None = Field(
        default=None,
        title="mia_excluded_columns",
        description=(
            "Columns to leave out of the membership inference attack. "
            "Useful when identifiers were already replaced outside Safe Synthesizer, or are expected "
            "to repeat verbatim in the synthetic data."
        ),
    )

    aia_enabled: Annotated[
        bool,
        Field(
            title="aia_enabled",
            description="Enable attribute inference attack evaluation for privacy assessment.",
        ),
    ] = True

    sqs_report_columns: int = Field(
        default=DEFAULT_SQS_REPORT_COLUMNS,
        description="Number of columns to include in statistical quality reports.",
    )

    sqs_report_rows: int = Field(
        default=DEFAULT_RECORD_COUNT,
        description="Number of rows to include in statistical quality reports.",
    )

    mandatory_columns: Annotated[
        int | None,
        Field(title="mandatory_columns", description="Number of mandatory columns that must be used in evaluation."),
    ] = None

    enabled: Annotated[
        bool,
        Field(
            title="enabled",
            description="Enable or disable evaluation.",
        ),
    ] = True

    quasi_identifier_count: Annotated[
        int,
        Field(
            description="Number of quasi-identifiers to sample for privacy attacks.",
        ),
    ] = QUASI_IDENTIFIER_COUNT

    pii_replay_enabled: Annotated[
        bool,
        Field(
            title="pii_replay_enabled",
            description="Enable PII Replay detection.",
        ),
    ] = True

    pii_replay_entities: Annotated[
        list[str] | None,
        Field(
            description="List of entities for PII Replay. If not provided, default entities will be used.",
        ),
    ] = None

    pii_replay_columns: Annotated[
        list[str] | None,
        Field(
            description="List of columns for PII Replay. If not provided, only entities will be used.",
        ),
    ] = None

    time_series: TimeSeriesEvaluationParameters = Field(
        default_factory=TimeSeriesEvaluationParameters,
        description="Time-series-specific evaluation settings.",
    )
