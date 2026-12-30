# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Whether conditional generation fulfilled every request item, and the error raised when it did not."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ...errors import GenerationError
from ...llm.metadata import TimeSeriesGroupValue
from .plan import ConditionalMode, ConditionValue
from .request import condition_value

__all__ = ["ConditionalGenerationError", "ConditionalOutcome", "UnfulfilledItem", "mismatched_columns"]

_MAX_LISTED_ITEMS = 20


def mismatched_columns(values: Mapping[str, ConditionValue], record: Mapping[str, object]) -> tuple[str, ...]:
    """Return the requested columns whose generated value differs from the requested one.

    Values are compared after the same normalization the request went
    through, so a requested missing value matches a generated ``null`` or
    ``NaN``, and a column absent from ``record`` counts as missing.
    Generated output is normalized through a CSV round trip, which reads
    text such as ``"80202"`` back as the number ``80202``, so a requested
    text value also holds when the generated value has the same text. Text
    the round trip changes, such as ``"02134"`` read back as ``2134``, does
    not hold.

    Args:
        values: Requested value per column, as in ``ConditionalRow.values``.
        record: A generated record after post-processing, or a row of the output dataframe.

    Returns:
        The mismatched columns, in ``values`` order. Empty when every requested value holds.
    """
    return tuple(column for column, value in values.items() if not _holds(value, record.get(column)))


def _holds(requested: ConditionValue, generated: object) -> bool:
    value = condition_value(generated)
    if value == requested:
        return True
    return isinstance(requested, str) and value is not None and str(value) == requested


@dataclass(frozen=True)
class UnfulfilledItem:
    """A request row or sequence that generation could not complete."""

    row: int
    """1-based request row number; for a sequence, its first request row."""

    group: TimeSeriesGroupValue | None
    """Original group value, or ``None`` for tabular requests and single-series models."""

    reason: str
    """Why the item was not completed, such as the last rejection seen."""


@dataclass(frozen=True)
class ConditionalOutcome:
    """How many request items generation completed, and why the others were not."""

    mode: ConditionalMode
    """The request's mode."""

    requested: int
    """Request items: rows for tabular and trajectory requests, sequences otherwise."""

    unfulfilled: tuple[UnfulfilledItem, ...] = ()
    """Items generation could not complete, in request order."""

    @property
    def fulfilled(self) -> int:
        """Request items generation completed."""
        return self.requested - len(self.unfulfilled)

    @property
    def complete(self) -> bool:
        """Whether every request item was completed."""
        return not self.unfulfilled


class ConditionalGenerationError(GenerationError):
    """Conditional generation could not complete every request item, so no synthetic data is returned.

    Args:
        outcome: The incomplete outcome. Must have at least one unfulfilled item.

    Attributes:
        outcome: The incomplete outcome.
    """

    def __init__(self, outcome: ConditionalOutcome) -> None:
        if outcome.complete:
            raise ValueError("ConditionalGenerationError needs an outcome with an unfulfilled item")
        self.outcome = outcome
        unit = "rows" if outcome.mode in (ConditionalMode.TABULAR, ConditionalMode.TRAJECTORY) else "sequences"
        lines = [
            f"Conditional generation completed {outcome.fulfilled} of {outcome.requested} requested {unit}, "
            "so no synthetic data was saved."
        ]
        lines.extend(f"- {_describe(item)}" for item in outcome.unfulfilled[:_MAX_LISTED_ITEMS])
        extra = len(outcome.unfulfilled) - _MAX_LISTED_ITEMS
        if extra > 0:
            lines.append(f"- and {extra} more")
        super().__init__("\n".join(lines))


def _describe(item: UnfulfilledItem) -> str:
    where = f"Row {item.row}" if item.group is None else f"Row {item.row}, group {item.group!r}"
    return f"{where}: {item.reason}"
