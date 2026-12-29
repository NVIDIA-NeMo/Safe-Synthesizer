# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fulfill a tabular conditional request with one generated record per request row.

Each request row is one work item, keyed by its row number, so repeated rows
are generated independently. An item's prompt ends with a partial record that
holds the row's requested values. Each round samples several candidates per
unfulfilled item, and the first candidate in sample order that parses, passes
schema validation and post-processing, and still holds those values fulfills
the item. ``VllmBackend`` does the sampling. This module has no vLLM
dependency, so the bookkeeping runs in CPU tests.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

from ...data_processing.record_utils import ParsedRecord, RecordDict, normalize_dataframe, normalize_record_keys
from ...defaults import HUMAN_READABLE_ERR_MSGS
from ...errors import InternalError
from ..timeseries_prompting import build_record_prefix
from .outcome import ConditionalOutcome, UnfulfilledItem, mismatched_columns
from .plan import ConditionalMode, ConditionalPlan, ConditionalRow, ConditionValue
from .request import condition_value

if TYPE_CHECKING:
    from ..batch import Batch

__all__ = ["MAX_CANDIDATES_PER_ROW", "TabularItem", "TabularRequest", "build_row_prefix", "unheld_columns"]

MAX_CANDIDATES_PER_ROW = 16
"""Most candidates one round samples for a row, however few rows remain."""

_NO_RECORD = "The completion ended before a complete record."
_EXTRA_RECORD_ERROR = (
    "Record after the requested record in the same completion",
    "Record after the requested record in the same completion",
)
_UNUSED_CANDIDATE_ERROR = (
    "Candidate for a row that an earlier candidate fulfilled",
    "Candidate for a row that an earlier candidate fulfilled",
)


def build_row_prefix(row: ConditionalRow, columns: Sequence[str], schema: Mapping[str, object]) -> str:
    """Build the partial record that opens a request row's prompt.

    Args:
        row: The request row.
        columns: The plan's condition columns, in model column order.
        schema: Saved JSON schema, used to type each value the way training serialized it.

    Returns:
        An incomplete JSON record with the row's requested values, ending
        with the opening quote of the next field name, such as
        ``{"segment":"premium","region":"Denver","``.

    Raises:
        GenerationError: If a value can't be serialized as its column's schema type.
    """
    return build_record_prefix([(column, row.values[column]) for column in columns if column in row.values], schema)


def unheld_columns(values: Mapping[str, ConditionValue], record: Mapping[str, object]) -> tuple[str, ...]:
    """Return the requested columns that ``record`` does not hold, as the output writes them.

    Builds on ``mismatched_columns``. Generated records are normalized
    through a CSV round trip, which reads text such as ``"80202"`` back as the
    number ``80202``. A requested text value still holds when the record has a
    number or boolean with the same text. Text the round trip changes, such
    as ``"02134"`` read back as ``2134``, does not hold.

    Args:
        values: Requested value per column, as in ``ConditionalRow.values``.
        record: A generated record after post-processing, or a row of the output dataframe.

    Returns:
        The columns that don't hold, in ``values`` order. Empty when every requested value holds.
    """
    return tuple(
        column for column in mismatched_columns(values, record) if not _same_text(values[column], record.get(column))
    )


def _same_text(requested: ConditionValue, written: object) -> bool:
    value = condition_value(written)
    return isinstance(requested, str) and value is not None and str(value) == requested


def _quoted(columns: Sequence[str]) -> str:
    return ", ".join(repr(column) for column in columns)


def _changed_values_error(columns: Sequence[str]) -> tuple[str, str]:
    noun = "value" if len(columns) == 1 else "values"
    message = f"Changed the requested {noun} in {_quoted(columns)}"
    return message, message


@dataclass
class TabularItem:
    """One request row to fulfill, and what generation has tried for it so far."""

    row: ConditionalRow
    """The request row."""

    prefix: str
    """Partial record that opens the row's prompt. It is prepended to each completion before parsing."""

    attempts: int = 0
    """Candidates sampled for the row."""

    last_rejection: str | None = None
    """Why the latest candidate was rejected, or ``None`` before any rejection."""

    record: RecordDict | None = None
    """The post-processed record that fulfilled the row, or ``None`` while the row is unfulfilled."""

    @property
    def fulfilled(self) -> bool:
        """Whether a record fulfilled the row."""
        return self.record is not None


class TabularRequest:
    """Work items for a tabular plan, and the retry rule that decides when sampling stops.

    Each round fills the batch capacity with candidates for the unfulfilled
    items, the same number for each item, in round-robin order (see
    ``plan_round``). Sampling stops when every item is fulfilled, or when
    ``patience`` rounds in a row fulfill no new item.

    Args:
        plan: A tabular plan that passed preflight.
        schema: Saved JSON schema, used to type each row's prefix.
        patience: Rounds in a row without a newly fulfilled item before sampling stops. Must be at least 1.
        detailed_errors: Report rejections with their validation messages,
            which can quote generated values. Otherwise only the error
            category is reported.

    Attributes:
        items: One work item per request row, in request order.

    Raises:
        InternalError: If ``plan`` is not a tabular plan.
        ValueError: If ``patience`` is less than 1.
        GenerationError: If a row's values can't be serialized as their columns' schema types.
    """

    def __init__(
        self,
        plan: ConditionalPlan,
        schema: Mapping[str, object],
        *,
        patience: int,
        detailed_errors: bool = False,
    ) -> None:
        if plan.mode is not ConditionalMode.TABULAR:
            raise InternalError(f"TabularRequest needs a tabular plan, got a {plan.mode} plan.")
        if patience < 1:
            raise ValueError(f"patience must be at least 1, got {patience}.")
        self.items = tuple(
            TabularItem(row=row, prefix=build_row_prefix(row, plan.condition_columns, schema)) for row in plan.rows
        )
        self._patience = patience
        self._detailed_errors = detailed_errors
        self._stalled_rounds = 0
        self._fulfilled_before_round = 0

    @property
    def pending(self) -> list[TabularItem]:
        """Unfulfilled items, in request order."""
        return [item for item in self.items if not item.fulfilled]

    @property
    def num_fulfilled(self) -> int:
        """Items a record has fulfilled."""
        return sum(item.fulfilled for item in self.items)

    @property
    def done(self) -> bool:
        """Whether sampling should stop, because every item is fulfilled or the retries ran out."""
        return self.num_fulfilled == len(self.items) or self._stalled_rounds >= self._patience

    def plan_round(self, capacity: int) -> list[list[TabularItem]]:
        """Return the candidates to sample this round, split into batches of at most ``capacity`` prompts.

        Each unfulfilled item gets ``capacity // len(pending)`` candidates, at
        least 1 and at most ``MAX_CANDIDATES_PER_ROW``, in round-robin order
        over the items in request order. A round that would need more than
        ``capacity`` prompts gives each item one candidate and spans several
        batches.

        Args:
            capacity: Most prompts one generation call may hold. Must be at least 1.

        Returns:
            Batches of items, one entry per candidate to sample. Empty when every item is fulfilled.

        Raises:
            ValueError: If ``capacity`` is less than 1.
        """
        if capacity < 1:
            raise ValueError(f"capacity must be at least 1, got {capacity}.")
        pending = self.pending
        if not pending:
            return []
        candidates = pending * min(MAX_CANDIDATES_PER_ROW, max(1, capacity // len(pending)))
        return [candidates[start : start + capacity] for start in range(0, len(candidates), capacity)]

    def review(self, batch: Batch, items: Sequence[TabularItem]) -> None:
        """Judge each candidate in sample order, and keep only the records that fulfill an item.

        Call this after the batch's data actions run with
        ``commit_history=False``, and commit the history afterward, so a
        rejected candidate never joins the history that later batches are
        validated against.

        A candidate fulfills its item with its first valid record when that
        record holds the row's values. A record that changes a requested value
        is invalidated, so it counts as an invalid record. Other valid records
        in the same completion are discarded. Once an item is fulfilled, its
        later candidates in the batch are discarded unjudged, so they count as
        neither valid nor invalid.

        Args:
            batch: The batch of candidates. Response ``i`` is the candidate for ``items[i]``.
            items: The item each candidate was sampled for, in prompt order. An item can repeat.

        Raises:
            InternalError: If the batch and ``items`` differ in length.
        """
        if batch.num_prompts != len(items):
            raise InternalError(f"A batch of {batch.num_prompts} candidates can't be matched to {len(items)} rows.")
        for index, (item, response) in enumerate(zip(items, batch.responses, strict=True)):
            if item.fulfilled:
                batch.discard_response(index, _UNUSED_CANDIDATE_ERROR)
                continue
            accepted = self._judge(item, response.records)
            extra = [record for record in response.records if record.is_valid and record is not accepted]
            if extra:
                batch.discard_records(index, extra, _EXTRA_RECORD_ERROR)

    def _judge(self, item: TabularItem, records: Sequence[ParsedRecord]) -> ParsedRecord | None:
        item.attempts += 1
        candidate = next((record for record in records if record.is_valid and record.parsed is not None), None)
        if candidate is None or candidate.parsed is None:
            error = records[0].error if records else None
            item.last_rejection = _NO_RECORD if error is None else self._describe(error)
            return None
        changed = unheld_columns(item.row.values, candidate.parsed)
        if changed:
            error = _changed_values_error(changed)
            candidate.invalidate(error)
            item.last_rejection = error[0]
            return None
        item.record = dict(candidate.parsed)
        return candidate

    def _describe(self, error: tuple[str, str]) -> str:
        message = error[0] if self._detailed_errors else error[1]
        return HUMAN_READABLE_ERR_MSGS.get(message, message)

    def end_round(self) -> None:
        """Close a round of sampling, and count it toward ``patience`` when it fulfilled no new item."""
        fulfilled = self.num_fulfilled
        self._stalled_rounds = 0 if fulfilled > self._fulfilled_before_round else self._stalled_rounds + 1
        self._fulfilled_before_round = fulfilled

    def outcome(self) -> ConditionalOutcome:
        """Return the request's outcome, with the reason each unfulfilled row failed."""
        return ConditionalOutcome(
            mode=ConditionalMode.TABULAR,
            requested=len(self.items),
            unfulfilled=tuple(
                UnfulfilledItem(row=item.row.row, group=item.row.group, reason=_unfulfilled_reason(item))
                for item in self.pending
            ),
        )

    def to_dataframe(self, columns: Sequence[str]) -> pd.DataFrame:
        """Return the fulfilling records in request order, normalized the way ordinary generation output is.

        Args:
            columns: Output columns, in output order.

        Returns:
            One row per request row.

        Raises:
            InternalError: If an item is unfulfilled.
        """
        records = [item.record for item in self.items if item.record is not None]
        if len(records) != len(self.items):
            raise InternalError("The conditional output can't be built before every request row is fulfilled.")
        return normalize_dataframe(pd.DataFrame.from_records(records))[list(columns)]

    def check_dataframe(self, df: pd.DataFrame) -> ConditionalOutcome:
        """Check the requested values again on the output dataframe.

        Args:
            df: Output from ``to_dataframe``, one row per request row in request order.

        Returns:
            The outcome, with every row whose output no longer holds its requested values.

        Raises:
            InternalError: If ``df`` doesn't have one row per request row.
        """
        if len(df) != len(self.items):
            raise InternalError(f"The conditional output has {len(df)} rows for {len(self.items)} request rows.")
        unfulfilled: list[UnfulfilledItem] = []
        for item, output_row in zip(self.items, df.to_dict("records"), strict=True):
            changed = unheld_columns(item.row.values, normalize_record_keys(output_row))
            if changed:
                reason = (
                    f"The generated record held the requested values, but the output changes {_quoted(changed)}. "
                    "Saving to a table can drop leading zeros from text that looks like a number."
                )
                unfulfilled.append(UnfulfilledItem(row=item.row.row, group=item.row.group, reason=reason))
        return ConditionalOutcome(
            mode=ConditionalMode.TABULAR, requested=len(self.items), unfulfilled=tuple(unfulfilled)
        )


def _unfulfilled_reason(item: TabularItem) -> str:
    noun = "attempt" if item.attempts == 1 else "attempts"
    last = (item.last_rejection or _NO_RECORD).rstrip(".")
    return f"No valid record held the requested values in {item.attempts} {noun}. Last rejection: {last}."
