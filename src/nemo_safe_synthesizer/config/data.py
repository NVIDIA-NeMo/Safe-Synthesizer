# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import (
    Annotated,
)

from pydantic import (
    Field,
    field_validator,
)

from ..configurator.parameters import (
    Parameters,
)
from ..configurator.validators import (
    DependsOnValidator,
    ValueValidator,
)
from .types import (
    AUTO_STR,
    OptionalAutoInt,
)

__all__ = [
    "DataParameters",
]

# Holdout constants
DEFAULT_HOLDOUT = 0.05
DEFAULT_MAX_HOLDOUT = 2000
MIN_HOLDOUT = 10


class DataParameters(Parameters):
    """Configuration for grouping, ordering, and splitting input data for training and evaluation."""

    group_training_examples_by: Annotated[
        str | None,
        Field(
            description=(
                "Column to group training examples by. This is useful when you want the model to "
                "learn inter-record correlations for a given grouping of records."
            ),
        ),
    ] = None

    order_training_examples_by: Annotated[
        str | None,
        DependsOnValidator(
            depends_on="group_training_examples_by",
            depends_on_func=lambda v: v is not None,
            value_func=lambda v: v is not None,
            message=(
                "order_training_examples_by requires group_training_examples_by. "
                "In time-series mode (time_series.is_timeseries=true) with a single series, "
                "set time_series.timestamp_column instead; records are grouped automatically."
            ),
        ),
        Field(
            description=(
                "Column to order training examples by. This is useful when you want the model to "
                "learn sequential relationships for a given ordering of records. If you provide this "
                "parameter, you must also provide ``group_training_examples_by``."
            ),
        ),
    ] = None

    max_sequences_per_example: Annotated[
        OptionalAutoInt,
        Field(
            description=(
                "If specified, adds at most this number of sequences per example. "
                "Supports 'auto', which resolves to 1 when differential privacy is "
                "enabled, None for time-series mode (each example fills the context "
                "window), and 10 otherwise. If set to None, fills up the context window. "
                "Required for DP to limit contribution of each example."
            ),
        ),
    ] = AUTO_STR

    holdout: Annotated[
        float,
        ValueValidator(value_func=lambda v: v >= 0),
        Field(
            description=(
                "Amount of records to hold out for evaluation. If this is a float between 0 and 1, that ratio of "
                "records is held out. If an integer greater than 1, that number of records is held out. "
                "If the value is equal to zero, no holdout will be performed. Must be >= 0."
            ),
        ),
    ] = DEFAULT_HOLDOUT

    max_holdout: Annotated[
        int,
        ValueValidator(value_func=lambda v: v >= 0),
        Field(
            description="Maximum number of records to hold out. Overrides any behavior set by ``holdout``. Must be >= 0.",
        ),
    ] = DEFAULT_MAX_HOLDOUT

    random_state: Annotated[
        int | None,
        Field(
            description="Random state for holdout split to ensure reproducibility.",
        ),
    ] = None

    shuffle_column_order: Annotated[
        bool,
        Field(
            description=(
                "Write every training record with its columns in a random order (a fresh order per training "
                "pass), so the model can continue from any set of columns. Generation then puts each request's "
                "conditioned columns first, which lets a prefix or grammar condition on any column. In time-series "
                "mode the group and timestamp columns stay first, and trajectories can prescribe any other columns."
            ),
        ),
    ] = False

    @field_validator("random_state", mode="after", check_fields=False)
    def set_random_state_if_none(cls, v: int | int | None) -> int | None:
        """Generate a random state if none was provided."""
        import random

        if v is None:
            return random.randint(0, 1000000)
        return v
