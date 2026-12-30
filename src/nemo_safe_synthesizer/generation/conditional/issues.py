# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Problems found in a conditional request, and the error that reports them together."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...errors import DataError, InternalError

if TYPE_CHECKING:
    from ...llm.metadata import TimeSeriesGroupValue

__all__ = ["ConditionalRequestError", "ConditionalRequestIssue"]


@dataclass(frozen=True)
class ConditionalRequestIssue:
    """One problem in a conditional request, located as precisely as the check allows."""

    code: str
    """Stable identifier for the rule that failed, such as ``"unknown_column"``."""

    message: str
    """What is wrong, in terms of the user's own rows and columns."""

    remedy: str
    """How to fix the request or the model."""

    row: int | None = None
    """1-based number of the request row, not counting the header, or ``None`` when no single row is at fault."""

    column: str | None = None
    """Request column at fault, or ``None``."""

    group: TimeSeriesGroupValue | None = None
    """Original group value at fault, or ``None`` for ungrouped requests and request-wide problems."""

    def describe(self) -> str:
        """Return the issue as one line: its location, message, and remedy."""
        location = []
        if self.row is not None:
            location.append(f"row {self.row}")
        if self.column is not None:
            location.append(f"column {self.column!r}")
        if self.group is not None:
            location.append(f"group {self.group!r}")
        if not location:
            return f"{self.message} {self.remedy}"
        where = ", ".join(location)
        return f"{where[0].upper()}{where[1:]}: {self.message} {self.remedy}"


class ConditionalRequestError(DataError):
    """A conditional request failed preflight, so no generation started.

    Checks run in stages: the saved model, the request header, the mode, then
    every cell, group, and position. The error carries every issue from the
    first stage that found any, so one fix-and-retry covers that stage.

    Args:
        issues: The problems found. Must not be empty.

    Attributes:
        issues: The problems found, in the order the checks reported them.

    Raises:
        InternalError: If ``issues`` is empty.
    """

    def __init__(self, issues: Sequence[ConditionalRequestIssue]) -> None:
        if not issues:
            raise InternalError("ConditionalRequestError needs at least one issue")
        self.issues: tuple[ConditionalRequestIssue, ...] = tuple(issues)
        count = len(self.issues)
        lines = [f"The conditional request has {count} problem{'s' if count > 1 else ''}, so generation did not start."]
        lines.extend(f"- {issue.describe()}" for issue in self.issues)
        super().__init__("\n".join(lines))
