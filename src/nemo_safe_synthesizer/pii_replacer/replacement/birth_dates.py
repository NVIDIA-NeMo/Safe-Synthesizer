# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared parsing and rendering for structured and free-text birth dates."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from functools import lru_cache
from random import Random

import dateparser

from ...data_processing.dataset_profile import is_month_first
from ...data_processing.date_patterns import strftime_extra, strptime_extra
from ...data_processing.number_patterns import babel_locale

__all__ = ["birth_date_is_supported", "random_birth_date", "shift_birth_date"]

_YEAR_FIRST_PATTERNS = ("%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d")
_MONTH_FIRST_PATTERNS = ("%m/%d/%Y", "%m-%d-%Y")
_DAY_FIRST_PATTERNS = ("%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y")
# Only fixed calendar dates are accepted. dateparser's other parsers read values such as "yesterday",
# "in 2 days", or an age like "30 years" relative to the current time, which would make the output
# depend on the run day and turn ages into dates. Timestamps are excluded for the same reason.
_NATURAL_DATE_SETTINGS: dict[str, object] = {
    "PARSERS": ["custom-formats", "absolute-time"],
    "STRICT_PARSING": True,
    "REQUIRE_PARTS": ["day", "month", "year"],
    "RETURN_AS_TIMEZONE_AWARE": False,
}
_RANDOM_BIRTH_DATE_START = date(1930, 1, 1)
_RANDOM_BIRTH_DATE_DAYS = (date(2010, 12, 31) - _RANDOM_BIRTH_DATE_START).days
_SHIFT_STANDARD_DEVIATION_DAYS = 30
_MAX_SHIFT_DAYS = 180
_EARLIEST_SHIFTABLE = datetime.min + timedelta(days=_MAX_SHIFT_DAYS)
_LATEST_SHIFTABLE = datetime.max - timedelta(days=_MAX_SHIFT_DAYS + 1)


@dataclass(frozen=True, slots=True)
class _ParsedBirthDate:
    """A complete birth date and the format that can be safely preserved."""

    value: datetime
    """Parsed calendar date."""

    output_pattern: str | None
    """``strftime`` pattern to render the shifted date in, or ``None`` to emit ISO format."""


def birth_date_is_supported(value: str) -> bool:
    """Return whether ``value`` contains one complete, deterministic date."""
    # Both day-first and month-first formats are tried, so their order doesn't change the answer.
    return _parse_birth_date(value, None, month_first=False) is not None


def shift_birth_date(original: str, pattern: str | None, rng: Random, *, locale: str) -> str | None:
    """Shift a parseable birth date by a small nonzero number of days, or return ``None``.

    The shift is drawn from a normal distribution with a 30-day standard deviation and never
    exceeds 180 days, so the original date does not survive while ages and the column's
    distribution stay close to the original.

    The plan's pattern only has to cover 99% of a column, so each value is tried
    against the pattern first, then ISO 8601, common numeric formats, and strict
    complete natural-language dates. Numeric formats are tried month first where the
    ``locale``'s CLDR date formats put the month first, as for ``en_US``, ``en_CA`` and ``en_PH``,
    the same rule the dataset profile reads dates with, and day first otherwise. Relative expressions such as ``"yesterday"``
    or an age such as ``"30 years"`` are not fixed dates and are not parsed. The replacement uses the pattern when one
    is configured, else the numeric format that parsed, else ISO 8601. ``None``
    means the value could not be parsed; the caller then generates a random
    birth date so the original never survives.

    A date within the shift range of either end of the calendar, such as the
    placeholders ``0001-01-01`` and ``9999-12-31``, is returned unchanged: nobody
    is born on it, so it keeps its meaning as a placeholder.

    Example:
        With pattern ``"%m/%d/%Y"``, ``"02/14/1990"`` shifts to a date such as
        ``"11/03/1989"``, ``"1990-02-14"`` also shifts and is written as
        ``%m/%d/%Y``, and ``"08/2010"`` returns ``None``.
    """
    parsed = _parse_birth_date(original, pattern, month_first=_reads_month_first(locale))
    if parsed is None:
        return None
    # The bounds have no timezone, so compare the wall-clock value; the shift keeps any timezone.
    if not _EARLIEST_SHIFTABLE <= parsed.value.replace(tzinfo=None) <= _LATEST_SHIFTABLE:
        return original
    shifted = parsed.value + timedelta(days=_shift_days(rng))
    if parsed.output_pattern is not None:
        return strftime_extra(shifted, parsed.output_pattern)
    return shifted.date().isoformat()


def _shift_days(rng: Random) -> int:
    """Draw a nonzero shift in days from a normal distribution, at most ``_MAX_SHIFT_DAYS`` either way.

    A draw that rounds to zero or falls beyond the cap is redrawn rather than moved, so no day
    collects the extra probability and the distribution stays symmetric.
    """
    while True:
        days = round(rng.gauss(0, _SHIFT_STANDARD_DEVIATION_DAYS))
        if days != 0 and abs(days) <= _MAX_SHIFT_DAYS:
            return days


def random_birth_date(pattern: str | None, rng: Random) -> str:
    """Return a random birth date between 1930 and 2010, written with ``pattern`` or as ISO 8601.

    The date is taken at midnight UTC, so a pattern with ``%z`` or ``%Z`` still renders a timezone and the
    value parses with that pattern.

    Example:
        With pattern ``"%Y-%m-%d %z"``, the result looks like ``"1974-06-02 +0000"``.
    """
    value = _RANDOM_BIRTH_DATE_START + timedelta(days=rng.randrange(_RANDOM_BIRTH_DATE_DAYS + 1))
    if pattern is None:
        return value.isoformat()
    return strftime_extra(datetime.combine(value, time(), tzinfo=UTC), pattern)


@lru_cache(maxsize=32)
def _reads_month_first(locale: str) -> bool:
    """Return whether ``locale`` writes numeric dates month first: "05/04/1990" is 4 May in en_CA, 5 April in fr_FR.

    A locale whose formats don't say, such as ``ja_JP``, which puts the year first, reads day first.
    """
    return is_month_first(babel_locale(locale)) is True


def _parse_birth_date(original: str, pattern: str | None, *, month_first: bool) -> _ParsedBirthDate | None:
    """Return the parsed date and the format to write its replacement in, or ``None`` if no format fits."""
    if pattern is not None:
        try:
            return _ParsedBirthDate(strptime_extra(original, pattern), pattern)
        except ValueError:
            pass

    try:
        return _ParsedBirthDate(datetime.fromisoformat(original), pattern)
    except ValueError:
        pass

    for candidate in _numeric_patterns(month_first):
        try:
            return _ParsedBirthDate(datetime.strptime(original, candidate), pattern or candidate)
        except ValueError:
            continue

    # Natural-language dates always name a month in words. dateparser costs about 100 ms per value,
    # so skipping it for values without letters keeps numeric columns, such as an age mislabeled
    # as a birth date, from taking minutes.
    if not any(character.isalpha() for character in original):
        return None
    parsed_natural = dateparser.parse(original, settings=_NATURAL_DATE_SETTINGS)
    if parsed_natural is not None:
        return _ParsedBirthDate(parsed_natural, pattern)
    return None


def _numeric_patterns(month_first: bool) -> tuple[str, ...]:
    """Return the numeric date formats to try, in order, month-first ones first if ``month_first``."""
    if month_first:
        return (*_YEAR_FIRST_PATTERNS, *_MONTH_FIRST_PATTERNS, *_DAY_FIRST_PATTERNS)
    return (*_YEAR_FIRST_PATTERNS, *_DAY_FIRST_PATTERNS, *_MONTH_FIRST_PATTERNS)
