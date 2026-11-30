# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read formatted numbers such as ``$1,234.50``, ``12%`` and ``(5.00)``, and write them back.

Layer 1 (``column_types``) uses this before it falls back to TEXT. A column qualifies when every
non-empty value is a number with the same prefix and suffix, which may be a currency sign or code
(``$``, ``€``, ``USD``) or a percent sign, optionally
with thousands separators, accounting negatives in parentheses, or scientific notation, and when
writing each number back in the column's format gives its original text, apart from added
trailing zeros. The format is saved as a Unicode (LDML) number pattern, the syntax Excel and
Google Sheets number formats also follow, such as ``$#,##0.00``. Babel reads and writes them.

A pattern says only where separators go; the locale picks the characters. With no locale, the
English characters (``,`` between thousands, ``.`` before decimals) are used, and a column whose
values read as other numbers the German way, such as ``1,234`` (1.234 in German), stays TEXT.

Example:
    found = detect_number_pattern(["$1,234.50", "$5"], locale=None)
    found.pattern  # "$#,##0.00"
    found.values["$5"]  # Decimal("5")
    format_number(Decimal("5"), found.pattern, locale=None)  # "$5.00"
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

from babel import Locale, UnknownLocaleError
from babel.numbers import NumberPattern, get_decimal_symbol, get_group_symbol, list_currencies, parse_pattern

from ..observability import get_logger

__all__ = [
    "MAX_SIGNIFICANT_DIGITS",
    "DetectedNumbers",
    "babel_locale",
    "detect_number_pattern",
    "format_number",
    "is_plain_decimal_pattern",
]

logger = get_logger(__name__)

MAX_SIGNIFICANT_DIGITS = 15
"""Most significant digits a decimal value may have; ``Float64`` holds 15 exactly."""

_ENGLISH = "en"
_GERMAN = "de"
# Characters LDML gives a meaning in a pattern's prefix or suffix; text holding them is quoted.
_LDML_SPECIAL = frozenset("0123456789@#.,;%‰¤'*+-E")
_PLAIN_DECIMAL_PATTERN = re.compile(r"0(?:\.0+)?")


@dataclass(frozen=True)
class DetectedNumbers:
    """A column of formatted numbers, as ``detect_number_pattern`` found it."""

    pattern: str
    """The LDML number pattern that writes every value back, such as ``$#,##0.00``."""

    is_integer: bool
    """Whether every value is a whole number written with no decimals, percent or exponent."""

    values: Mapping[str, Decimal]
    """The number each distinct text value stands for; percentages are stored as fractions."""


@dataclass(frozen=True)
class _Parsed:
    """One formatted value split into its parts."""

    negative: bool
    parentheses: bool
    prefix: str
    integer: str  # digits with the locale's group separators, as written
    fraction: str  # digits after the decimal separator, as written
    has_decimal_separator: bool
    exponent: str | None
    suffix: str


def babel_locale(locale: str | None) -> Locale | None:
    """Return the Babel locale for a locale name such as ``en_US`` or ``de-DE.UTF-8``, or None if unknown."""
    if not locale:
        return None
    try:
        return _parse_locale(locale)
    except (ValueError, TypeError, UnknownLocaleError):
        logger.warning(f"Unknown locale {locale!r}; it is ignored for reading numbers and dates")
        return None


@lru_cache(maxsize=32)
def _parse_locale(locale: str) -> Locale:
    """Parse a locale name, dropping an encoding suffix such as ``.UTF-8``."""
    return Locale.parse(locale.split(".")[0].split("@")[0].replace("-", "_"))


def is_plain_decimal_pattern(pattern: str | None) -> bool:
    """Return whether ``pattern`` is a plain decimal pattern such as ``0`` or ``0.00``, which needs no locale."""
    return pattern is not None and _PLAIN_DECIMAL_PATTERN.fullmatch(pattern) is not None


def detect_number_pattern(distinct: Iterable[str], locale: Locale | None) -> DetectedNumbers | None:
    """Return the number pattern every value is written in, or None if the values aren't formatted numbers.

    Args:
        distinct: The column's distinct non-empty values.
        locale: The dataset's locale, which picks the decimal and group separators. With no
            locale, English separators are used, and the column is rejected if the German
            reading also fits and gives other numbers, as for ``1,234``.
    """
    values = list(distinct)
    if locale is not None:
        return _detect_with(values, locale)
    english = _detect_with(values, _parse_locale(_ENGLISH))
    if english is None:
        return None
    german = _detect_with(values, _parse_locale(_GERMAN))
    if german is not None and german.values != english.values:
        return None  # 1,234 is 1234 in English but 1.234 in German
    return english


def format_number(value: object, pattern: str, locale: Locale | None) -> str:
    """Write a number with an LDML pattern, using the locale's separators (English with no locale)."""
    return _number_pattern(pattern).apply(_to_decimal(value), locale or _parse_locale(_ENGLISH))


def _detect_with(values: list[str], locale: Locale) -> DetectedNumbers | None:
    """Return the pattern that writes every value back with this locale's separators, or None."""
    decimal_symbol, group_symbol = get_decimal_symbol(locale), get_group_symbol(locale)
    parts: list[_Parsed] = []
    for value in values:
        # Stop at the first value that isn't a number, so a free-text column costs one parse.
        if (part := _parse(value, decimal_symbol, group_symbol)) is None:
            return None
        parts.append(part)
    if not parts:
        return None
    if len({(part.prefix, part.suffix) for part in parts}) != 1:
        return None  # mixed formats, such as $5 next to USD 5
    first = parts[0]
    if not (_is_number_affix(first.prefix) and _is_number_affix(first.suffix)):
        return None  # a code such as Q1 or Room 5 is text, not a number
    grouped = any(group_symbol in part.integer for part in parts)
    scientific = any(part.exponent is not None for part in parts)
    percent = "%" in first.prefix + first.suffix
    accounting = any(part.parentheses for part in parts)
    formatted = first.prefix or first.suffix or grouped or scientific or accounting or decimal_symbol != "."
    if not formatted or (scientific and not all(part.exponent is not None for part in parts)):
        return None  # plain numbers are INTEGER or DECIMAL already
    places = max(len(part.fraction) for part in parts)
    pattern = _build_pattern(first.prefix, first.suffix, grouped, places, scientific, accounting)
    numbers = {value: _number(part, group_symbol, percent) for value, part in zip(values, parts)}
    if any(_significant_digits(number) > MAX_SIGNIFICANT_DIGITS for number in numbers.values()):
        return None
    number_pattern = _number_pattern(pattern)
    for value, part in zip(values, parts):
        if number_pattern.apply(numbers[value], locale) != _padded(part, places, decimal_symbol):
            return None
    is_integer = places == 0 and not scientific and not percent
    return DetectedNumbers(pattern=pattern, is_integer=is_integer, values=numbers)


def _parse(value: str, decimal_symbol: str, group_symbol: str) -> _Parsed | None:
    """Split a formatted value into sign, prefix, digits and suffix, or return None if it isn't one."""
    separators = re.escape(decimal_symbol + group_symbol)
    affix = rf"[^0-9(){separators}-]*"
    match = re.fullmatch(
        rf"(?P<open>\()?(?P<minus>-)?(?P<prefix>{affix}?)(?P<integer>[0-9][0-9{re.escape(group_symbol)}]*)"
        rf"(?:(?P<point>{re.escape(decimal_symbol)})(?P<fraction>[0-9]+))?"
        rf"(?:E(?P<exponent>-?[0-9]+))?(?P<suffix>{affix}?)(?P<close>\))?",
        value,
    )
    if match is None or bool(match["open"]) != bool(match["close"]) or (match["open"] and match["minus"]):
        return None
    integer = match["integer"]
    if group_symbol in integer and not re.fullmatch(
        rf"[1-9][0-9]{{0,2}}(?:{re.escape(group_symbol)}[0-9]{{3}})+", integer
    ):
        return None  # separators must split thousands
    if group_symbol not in integer and len(integer) > 1 and integer.startswith("0"):
        return None  # an extra leading zero, as in 007
    return _Parsed(
        negative=bool(match["minus"] or match["open"]),
        parentheses=bool(match["open"]),
        prefix=match["prefix"],
        integer=integer,
        fraction=match["fraction"] or "",
        has_decimal_separator=match["point"] is not None,
        exponent=match["exponent"],
        suffix=match["suffix"],
    )


def _is_number_affix(text: str) -> bool:
    """Return whether a prefix or suffix is a currency sign or code, a percent sign, or empty, with spaces allowed."""
    stripped = text.replace("\u00a0", " ").strip()
    if stripped in ("", "%"):
        return True
    if all(unicodedata.category(char) == "Sc" for char in stripped):
        return True
    return stripped in _currency_codes()


@lru_cache(maxsize=1)
def _currency_codes() -> frozenset[str]:
    """Return the ISO 4217 currency codes Babel knows, such as ``USD`` and ``EUR``."""
    return frozenset(list_currencies())


def _number(part: _Parsed, group_symbol: str, percent: bool) -> Decimal:
    """Return the number a parsed value stands for; a percentage becomes a fraction, as in spreadsheets."""
    digits = part.integer.replace(group_symbol, "") + ("." + part.fraction if part.fraction else "")
    number = Decimal(digits).scaleb(int(part.exponent or 0))
    if percent:
        number = number.scaleb(-2)
    return -number if part.negative else number


def _padded(part: _Parsed, places: int, decimal_symbol: str) -> str:
    """Return a value as written, with trailing zeros added up to ``places`` decimal places."""
    fraction = decimal_symbol + part.fraction.ljust(places, "0") if places else ""
    exponent = f"E{part.exponent}" if part.exponent is not None else ""
    body = f"{part.prefix}{part.integer}{fraction}{exponent}{part.suffix}"
    if part.parentheses:
        return f"({body})"
    return f"-{body}" if part.negative else body


def _build_pattern(prefix: str, suffix: str, grouped: bool, places: int, scientific: bool, accounting: bool) -> str:
    """Return the LDML pattern for a column's prefix, suffix, separators and decimal places."""
    number = ("#,##0" if grouped else "0") + ("." + "0" * places if places else "") + ("E0" if scientific else "")
    positive = f"{_affix(prefix)}{number}{_affix(suffix)}"
    return f"{positive};({positive})" if accounting else positive


def _affix(text: str) -> str:
    """Return a prefix or suffix for an LDML pattern, quoting characters LDML would read as symbols.

    A ``%`` stays unquoted, so the pattern writes a fraction such as 0.12 as ``12%``.
    """
    pieces = []
    for piece in re.split(r"(%)", text):
        if piece == "%" or not piece:
            pieces.append(piece)
        elif any(char in _LDML_SPECIAL or char.isalpha() for char in piece):
            pieces.append("'" + piece.replace("'", "''") + "'")
        else:
            pieces.append(piece)
    return "".join(pieces)


def _significant_digits(number: Decimal) -> int:
    """Return the number of significant digits of a value, as written."""
    return len(number.as_tuple().digits) if number != 0 else 1


def _to_decimal(value: object) -> Decimal:
    """Return a stored value as a Decimal; floats go through their shortest text, so 0.1 stays 0.1."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, float):
        # float() first: numpy 2 writes repr(np.float64(0.1)) as "np.float64(0.1)".
        return Decimal(repr(float(value)))
    return Decimal(str(value))


@lru_cache(maxsize=256)
def _number_pattern(pattern: str) -> NumberPattern:
    """Parse an LDML pattern once."""
    return parse_pattern(pattern)
