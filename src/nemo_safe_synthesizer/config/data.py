# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import random
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import (
    Annotated,
    ClassVar,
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
from ..errors import ParameterError
from .columns import ColumnSettings, load_column_settings_file, normalize_column_settings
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
    """Configuration for grouping, ordering, and splitting input data for training and evaluation.

    In time-series mode (``is_timeseries``), ``order_training_examples_by`` names the timestamp
    column. Its format is its ``pattern`` in ``columns``, which value type detection finds when it
    is left ``auto``; a number column holds elapsed seconds. The time range generation covers is
    its ``min_value`` and ``max_value``: its earliest and latest training values unless set in
    ``columns``. The time-series pipeline is currently experimental.
    """

    removed_legacy_fields: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "time_series": (
                "the data.time_series section moved into data: set data.is_timeseries and "
                "data.timestamp_interval_seconds directly; the timestamp column is data.order_training_examples_by, "
                "and its timestamp_format, start_timestamp and stop_timestamp are that column's pattern, min_value "
                "and max_value in data.columns"
            ),
            "timestamp_column": (
                "data.timestamp_column is data.order_training_examples_by; in time-series mode the order column "
                "holds the timestamps"
            ),
        }
    )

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
        Field(
            description=(
                "Column to order training examples by. This is useful when you want the model to "
                "learn sequential relationships for a given ordering of records. Requires "
                "``group_training_examples_by``, except in time-series mode, where this is the timestamp "
                "column (dates, or numbers of elapsed seconds) and a single series needs no group."
            ),
        ),
    ] = None

    is_timeseries: Annotated[
        bool,
        Field(
            description=(
                "Whether to treat the dataset as time series, with ``order_training_examples_by`` as the "
                "timestamp column. Requires ``order_training_examples_by`` or ``timestamp_interval_seconds``. "
                "For grouped time series, set ``group_training_examples_by``. Experimental."
            ),
        ),
    ] = False

    timestamp_interval_seconds: Annotated[
        int | None,
        Field(
            gt=0,
            description=(
                "Positive whole-number interval in seconds between timestamps, for time-series mode. With "
                "``order_training_examples_by`` set, the timestamps must have this spacing; when this is unset, "
                "the spacing is inferred. Without an order column, NSS adds a column of elapsed seconds "
                "with this spacing."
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

    random_state: Annotated[
        int | None,
        Field(
            description=(
                "Random state for holdout split to ensure reproducibility. "
                "If unset, one is drawn at random and saved with the configuration."
            ),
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
    def timestamp_column(self) -> str | None:
        """The time-series timestamp column: ``order_training_examples_by`` in time-series mode, else None."""
        return self.order_training_examples_by if self.is_timeseries else None

    @model_validator(mode="after")
    def _check_ordering_and_time_series(self) -> Self:
        """Check the order column, time-series mode and the interval against each other.

        Raises:
            ParameterError: If the order column has no group outside time-series mode, time-series mode
                has neither an order column nor an interval, or the interval is set without time-series
                mode or isn't positive.
        """
        if self.order_training_examples_by is not None and self.group_training_examples_by is None:
            if not self.is_timeseries:
                raise ParameterError(
                    "order_training_examples_by requires group_training_examples_by, except in time-series mode "
                    "(is_timeseries: true), where a single series is grouped automatically."
                )
        if self.is_timeseries:
            if self.order_training_examples_by is None and self.timestamp_interval_seconds is None:
                raise ParameterError(
                    "Time-series mode needs a timestamp column or an interval: set order_training_examples_by "
                    "or timestamp_interval_seconds."
                )
        elif self.timestamp_interval_seconds is not None:
            raise ParameterError("timestamp_interval_seconds can only be set when is_timeseries is true.")
        return self

    @property
    def replacement_locale(self) -> str:
        """The locale PII replacement generates values for: ``locale``, or ``en_US`` when it is unset."""
        return self.locale or DEFAULT_REPLACEMENT_LOCALE

    def settings_for(self, name: str) -> ColumnSettings:
        """Return the named column's settings, with every field ``auto`` for a column that isn't listed."""
        return self.columns.get(name) or ColumnSettings()

    def columns_to_classify(self, names: Iterable[str]) -> frozenset[str]:
        """Return the columns among ``names`` whose ``entity_type`` is ``auto``: those LLM classification classifies."""
        return frozenset(name for name in names if self.settings_for(name).entity_type == AUTO_STR)

    def columns_that_may_start_llm(self, names: Iterable[str], *, replacing: bool) -> frozenset[str]:
        """Return the columns among ``names`` whose settings may start the LLM; see ``ColumnSettings.may_start_llm``.

        Empty for a saved ``column_settings.yaml``, which sets every field the LLM decides.
        """
        return frozenset(name for name in names if self.settings_for(name).may_start_llm(replacing=replacing))

    @model_validator(mode="after")
    def _draw_random_state(self) -> Self:
        """Draw a random state once when none was given, and record it as set.

        Recording it as set keeps it in ``model_dump(exclude_unset=True)``, so a config rebuilt
        from that dump, such as each autoconfig patch, and the saved config keep the seed the
        holdout split used instead of drawing a new one. ``SafeSynthesizerParameters.with_config_patch``
        also carries it when the ``data`` section itself was left at its default.
        """
        if self.random_state is None:
            self.random_state = random.randint(0, 1000000)
        return self
