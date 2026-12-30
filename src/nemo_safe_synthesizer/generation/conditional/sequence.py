# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What each requested time-series sequence must hold at each step, and whether generation completed it.

Time-series generation writes one row per step. For each requested sequence,
a ``SequenceCondition`` says where the sequence starts and which values each
step's row must hold; a ``SequenceProgress`` follows the rows generation
accepted for it. Static requests hold the same values at every step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from ...errors import GenerationError
from ...llm.metadata import TimeSeriesGroupValue
from .outcome import ConditionalOutcome, UnfulfilledItem, mismatched_columns
from .plan import ConditionalMode, ConditionalPlan, ConditionValue
from .positions import SequenceShape

__all__ = [
    "SequenceCondition",
    "SequenceProgress",
    "grid_seconds",
    "sequence_outcome",
    "static_sequence_conditions",
    "step_position",
]

_NO_VALUES: Mapping[str, ConditionValue] = MappingProxyType({})


@dataclass(frozen=True)
class SequenceCondition:
    """Where one requested sequence starts and what each of its rows must hold."""

    row: int
    """1-based request row the sequence comes from."""

    group: TimeSeriesGroupValue | None
    """Original group value, or ``None`` for single-series models."""

    start_step: int
    """Zero-based step of the sequence's first generated row, counted from the saved sequence start."""

    held: Mapping[str, ConditionValue]
    """Values every generated row must hold. Never includes the group or position column."""

    first_row: Mapping[str, ConditionValue] = field(default_factory=lambda: _NO_VALUES)
    """Values supplied on the first generated row only, such as a flexible model's source timestamp.

    Later rows generate these columns, and the backend's timestamp checks keep them in order.
    """

    def values_for(self, step: int) -> Mapping[str, ConditionValue]:
        """Return the values supplied in the row at ``step``.

        Args:
            step: Zero-based step from the saved sequence start.

        Returns:
            The held values, plus ``first_row`` at the start step.
        """
        if step == self.start_step and self.first_row:
            return {**self.first_row, **self.held}
        return self.held

    def prefix_items(
        self,
        step: int,
        *,
        identity: Sequence[tuple[str, object]],
        columns: Sequence[str],
    ) -> list[tuple[str, object]]:
        """Return the columns and values that open the row at ``step``.

        ``identity`` comes first, then the supplied values in model column
        order. Shuffled-order training kept the group and position columns
        first and the flexible end marker last, so the marker is never
        supplied and the model still writes it after every value column.

        Args:
            step: Zero-based step from the saved sequence start.
            identity: Group and position columns with their values for this row, in model order.
            columns: Model columns in schema order.

        Returns:
            Column and value pairs for ``build_record_prefix``.

        Raises:
            GenerationError: If a supplied column is not a model column.
        """
        values = self.values_for(step)
        unknown = [column for column in values if column not in columns]
        if unknown:
            raise GenerationError(f"The conditional request supplies columns the model does not have: {unknown!r}.")
        opened = {column for column, _ in identity}
        return [
            *identity,
            *((column, values[column]) for column in columns if column in values and column not in opened),
        ]

    def mismatches(self, step: int, record: Mapping[str, object]) -> tuple[str, ...]:
        """Return the held columns whose value differs in a generated row.

        Position values, including ``first_row``, are left to the backend's
        timestamp checks, which compare them in seconds because data actions may
        rewrite how a timestamp is written.

        Args:
            step: Zero-based step of the row.
            record: The generated row after post-processing.

        Returns:
            Mismatched columns in ``held`` order. Empty when every held value holds.
        """
        del step  # Static sequences hold the same values at every step.
        return mismatched_columns(self.held, record)


def static_sequence_conditions(
    plan: ConditionalPlan,
    *,
    position_on_first_row: bool,
) -> tuple[SequenceCondition, ...]:
    """Turn a static plan into one condition per requested sequence.

    Args:
        plan: A static plan; it has one row per sequence.
        position_on_first_row: Whether the model generates the source position
            column as an ordinary value, as flexible models do. A supplied
            position is then held on the first row only. Otherwise the backend
            writes each row's position from its step, and the supplied position
            only sets the start step.

    Returns:
        The conditions in request order.

    Raises:
        GenerationError: If the plan is not static.
    """
    if plan.mode is not ConditionalMode.STATIC:
        raise GenerationError(f"Expected a static conditional plan, got a {plan.mode} plan.")
    identity = {column for column in (plan.group_column, plan.order_column) if column is not None}
    conditions: list[SequenceCondition] = []
    for row in plan.rows:
        held = {column: value for column, value in row.values.items() if column not in identity}
        order_column = plan.order_column
        first_row = (
            MappingProxyType({order_column: row.values[order_column]})
            if position_on_first_row and order_column is not None and order_column in row.values
            else _NO_VALUES
        )
        conditions.append(
            SequenceCondition(
                row=row.row,
                group=row.group,
                start_step=row.step or 0,
                held=MappingProxyType(held),
                first_row=first_row,
            )
        )
    return tuple(conditions)


def step_position(shape: SequenceShape, step: int) -> str | int:
    """Return the position the model writes in the row at ``step``.

    Models trained on a grid write the grid timestamp the way the source
    column writes timestamps. Flexible models write the step as their
    sequence index.

    Args:
        shape: The shape of the training sequences.
        step: Zero-based step from the saved sequence start.

    Returns:
        A formatted timestamp, or the step itself.
    """
    seconds = grid_seconds(shape, step)
    return step if seconds is None else shape.format(seconds)


def grid_seconds(shape: SequenceShape, step: int) -> int | None:
    """Return the training-grid timestamp of ``step`` in seconds, or ``None`` without a grid."""
    if not shape.on_training_grid or shape.start_seconds is None:
        return None
    return shape.start_seconds + step * (shape.interval_seconds or 0)


@dataclass
class SequenceProgress:
    """Rows generation accepted for one requested sequence, and whether the sequence finished."""

    condition: SequenceCondition
    """The sequence's condition."""

    expected_rows: int | None = None
    """Rows from the start step to the saved stop, or ``None`` when the sequence ends at a generated marker."""

    accepted_rows: int = 0
    """Rows accepted so far."""

    last_mismatch: tuple[str, ...] = ()
    """Held columns that the most recently rejected row changed."""

    completed: bool = False
    """Whether the sequence ended the way ordinary generation ends."""

    failure: str | None = None
    """Why the sequence can't be completed, once known."""

    @property
    def next_step(self) -> int:
        """Zero-based step of the next row to generate."""
        return self.condition.start_step + self.accepted_rows

    def accept(self, rows: int) -> None:
        """Count ``rows`` newly accepted rows."""
        self.accepted_rows += rows

    def reject(self, columns: Sequence[str]) -> None:
        """Remember the held columns a rejected row changed."""
        self.last_mismatch = tuple(columns)

    def finish(self) -> None:
        """Mark the sequence completed."""
        self.completed = True
        self.failure = None

    def fail(self, reason: str | None = None) -> None:
        """Mark the sequence unfulfilled, with ``reason`` or a summary of how far it got."""
        self.completed = False
        self.failure = reason or self._stopped_reason()

    def _stopped_reason(self) -> str:
        rows = f"{self.accepted_rows} of {self.expected_rows}" if self.expected_rows else str(self.accepted_rows)
        if self.last_mismatch:
            changed = ", ".join(repr(column) for column in self.last_mismatch)
            return f"Generation stopped after {rows} rows; the last rejected row changed {changed}."
        return f"Generation stopped after {rows} rows; no candidate for the next row passed the checks."


def sequence_outcome(mode: ConditionalMode, progress: Sequence[SequenceProgress]) -> ConditionalOutcome:
    """Summarize which requested sequences generation completed.

    Args:
        mode: The request's mode.
        progress: Every requested sequence, in request order.

    Returns:
        The outcome, listing each sequence that did not complete.
    """
    unfulfilled = tuple(
        UnfulfilledItem(
            row=item.condition.row,
            group=item.condition.group,
            reason=item.failure or "The sequence did not finish.",
        )
        for item in progress
        if not item.completed
    )
    return ConditionalOutcome(mode=mode, requested=len(progress), unfulfilled=unfulfilled)
