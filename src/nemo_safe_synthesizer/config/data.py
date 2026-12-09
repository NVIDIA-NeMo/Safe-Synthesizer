# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import (
    Annotated,
    Self,
    cast,
)

from pydantic import (
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

from ..configurator.parameters import (
    CONFIG_DIR_CONTEXT_KEY,
    Parameters,
)
from ..configurator.validators import (
    DependsOnValidator,
)
from .columns import ColumnSettings, load_column_settings_file, normalize_column_settings
from .time_series import TimeSeriesParameters
from .types import (
    AUTO_STR,
    OptionalAutoInt,
)

__all__ = [
    "DataParameters",
]

DEFAULT_REPLACEMENT_LOCALE = "en_US"
"""The locale PII replacement uses when ``data.locale`` is unset."""

# Holdout constants
DEFAULT_HOLDOUT = 0.05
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
                "In time-series mode (data.time_series.is_timeseries=true) with a single series, "
                "set data.time_series.timestamp_column instead; records are grouped automatically."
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

    holdout: float = Field(
        default=DEFAULT_HOLDOUT,
        description=(
            "Fraction of records to hold out for evaluation. With grouped data, the same fraction of groups is "
            "held out, rounded up to whole groups. Set to 0 to turn off the holdout. Must be in [0, 1)."
        ),
    )

    max_holdout: int | None = Field(
        default=None,
        exclude=True,
        description=(
            "Deprecated. A value of 0 turns off the holdout, and other values have no effect. Use ``holdout`` instead."
        ),
    )

    locale: str | None = Field(
        default=None,
        description=(
            "The dataset's locale, such as 'en_US' or 'de_DE'. When set, it decides whether a date column "
            "such as 01/02/2024 is read day first or month first. When unset, such a column is kept as text."
            " It also picks the decimal and thousands separators of numbers such as $1,234.50; when unset, "
            "numbers use '.' for decimals and ',' for thousands."
            " PII replacement generates names, addresses and phone numbers for this locale, and for en_US "
            "when it is unset."
        ),
    )

    columns: dict[str, ColumnSettings] = Field(
        default_factory=dict,
        description=(
            "Per-column settings, by column name: value_type, entity_type, pattern, categorical, replace, "
            "evaluate_quality, depends_on, sampler_values, and the allowed values enum_values, min_value, "
            "max_value, min_str_length and max_str_length. Every field left out is auto, which NSS infers as "
            "for a column that isn't listed. Give the settings inline or as the path of a YAML file, resolved "
            "against the directory of the configuration file; --plan-only writes such a file. A column name "
            "the data lacks is an error."
        ),
    )

    time_series: TimeSeriesParameters = Field(
        default_factory=TimeSeriesParameters,
        description="Configuration for time-series mode. Time-series pipeline is currently experimental.",
    )

    random_state: Annotated[
        int | None,
        Field(
            description="Random state for holdout split to ensure reproducibility.",
        ),
    ] = None

    @model_validator(mode="after")
    def migrate_max_holdout(self) -> Self:
        """Warn on the deprecated ``max_holdout`` and keep ``max_holdout: 0`` turning off the holdout.

        Saved run configs from earlier releases contain ``max_holdout``, so the
        field is still accepted. It is excluded from dumps, so new configs drop it.
        """
        if self.max_holdout is None:
            return self
        warnings.warn(
            "data.max_holdout is deprecated and will be removed in a future release. The holdout is now the "
            "data.holdout fraction of the data, so lower data.holdout to hold out fewer records, or set it to 0 "
            "to turn off the holdout.",
            FutureWarning,
            stacklevel=2,
        )
        if self.max_holdout == 0:
            self.holdout = 0
        return self

    @field_validator("holdout", mode="after")
    @classmethod
    def check_holdout_fraction(cls, v: float) -> float:
        """Require a holdout fraction in [0, 1)."""
        if not 0 <= v < 1:
            raise ValueError(
                f"data.holdout must be a fraction in [0, 1), got {v}. Holdout row counts are no longer supported. "
                "Use a fraction such as 0.05, or 0 to turn off the holdout."
            )
        return v

    @field_validator("columns", mode="before")
    @classmethod
    def _load_columns(cls, value: object, info: ValidationInfo) -> object:
        """Read ``columns`` from a YAML file when it is a path, resolved against the configuration file's directory.

        Unknown fields are always rejected: a misspelled ``replace`` would otherwise leave the column replaced.
        """
        if isinstance(value, str | Path):
            path = Path(value).expanduser()
            context_dir = (info.context or {}).get(CONFIG_DIR_CONTEXT_KEY)
            if not path.is_absolute() and context_dir is not None:
                path = Path(context_dir) / path
            return load_column_settings_file(path)
        if value is None:
            return {}
        if isinstance(value, Mapping):
            return normalize_column_settings(cast(Mapping[object, object], value))
        return value

    @property
    def replacement_locale(self) -> str:
        """The locale PII replacement generates values for: ``locale``, or ``en_US`` when it is unset."""
        return self.locale or DEFAULT_REPLACEMENT_LOCALE

    def settings_for(self, name: str) -> ColumnSettings:
        """Return the named column's settings, with every field ``auto`` for a column that isn't listed."""
        return self.columns.get(name) or ColumnSettings()

    @field_validator("random_state", mode="after", check_fields=False)
    def set_random_state_if_none(cls, v: int | int | None) -> int | None:
        """Generate a random state if none was provided."""
        import random

        if v is None:
            return random.randint(0, 1000000)
        return v
