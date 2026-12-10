# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write numbers with Unicode (LDML) number patterns, such as ``0.00`` for two decimal places.

The format is saved as a Unicode (LDML) number pattern, the syntax Excel and Google Sheets number
formats also follow, such as ``$#,##0.00``. One addition: a lowercase ``e`` before the exponent,
as in ``0.0e0``, writes a lowercase ``e``, as Excel's ``0.0e+0`` does.

A pattern says only where separators go; the locale picks the characters, which Babel looks up.
With no locale, the English characters (``,`` between thousands, ``.`` before decimals) are used.

Numbers are written with Python's own formatting, which gives exactly what Babel's formatter
gives, rounding half to even, and is many times faster: float formatting for values that need no
rounding, such as every value read from the input, and decimal formatting for the rest. Every
column is written this way, plain ones such as ``0.00`` too; a pattern this module didn't build,
such as ``#,##,##0``, is written by Babel. The one difference: infinity and NaN, which no column
read here holds, are written ``inf`` and ``nan`` rather than Babel's ``∞`` and ``NaN``.

Example:
    format_number(1234.5, "$#,##0.00", locale=None)  # "$1,234.50"
    format_number(12.5, "0.00", babel_locale("de_DE"))  # "12,50"
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

import numpy as np
from babel import Locale, UnknownLocaleError
from babel.numbers import (
    NumberPattern,
    get_decimal_symbol,
    get_exponential_symbol,
    get_group_symbol,
    get_minus_sign_symbol,
    get_plus_sign_symbol,
    parse_pattern,
)

from ..observability import get_logger

__all__ = [
    "MAX_SIGNIFICANT_DIGITS",
    "babel_locale",
    "format_number",
    "format_numbers",
]

logger = get_logger(__name__)


MAX_SIGNIFICANT_DIGITS = 15
"""Most significant digits a decimal value may have; ``Float64`` holds 15 exactly."""

_ENGLISH = "en"

_QUOTED = re.compile(r"'(?:[^']|'')*'")
# A pattern this module builds: prefix, number and suffix, then the same in parentheses for
# accounting negatives. A prefix or suffix is quoted text or characters with no LDML meaning.
_AFFIX = r"(?:'(?:[^']|'')*'|[^'#0.,;])*"
_BUILT_PATTERN = re.compile(
    rf"(?P<positive>(?P<prefix>{_AFFIX})(?P<grouped>#,##)?0(?:\.(?P<places>0+))?"
    rf"(?:(?P<e>[Ee])(?P<plus>\+)?(?P<exponent_digits>0+))?(?P<suffix>{_AFFIX}))"
    r"(?P<accounting>;\((?P=positive)\))?"
)


@dataclass(frozen=True)
class _Exponent:
    """How a pattern writes the exponent of scientific notation."""

    plus: bool
    """Whether positive exponents have a plus sign, as in ``1.23E+05``."""
    digits: int
    """The fewest exponent digits, padded with zeros, as in ``E05``."""
    lowercase: bool
    """Whether the exponent starts with ``e`` rather than ``E``."""


@dataclass(frozen=True)
class _Shape:
    """The parts of a pattern this module builds, which ``format_numbers`` writes without Babel."""

    prefix: str
    """Text written before the number, such as ``$``, with LDML quotes removed."""
    suffix: str
    """Text written after the number, such as ``%``, with LDML quotes removed."""
    grouped: bool
    """Whether the integer part has group separators, as in ``1,234``."""
    places: int
    """The number of decimal places written."""
    percent: bool
    """Whether the value is multiplied by 100, as a percent pattern writes it."""
    accounting: bool
    """Whether a negative number is written in parentheses, as in ``(1.00)``, rather than with ``-``."""
    exponent: _Exponent | None
    """How scientific notation writes the exponent, or None for plain notation."""


@dataclass(frozen=True)
class _Symbols:
    """The characters a locale writes numbers with."""

    decimal: str
    """The decimal separator, such as ``.`` or ``,``."""
    group: str
    """The group separator, such as ``,`` or ``.``."""
    exponential: str
    """The exponent marker, such as ``E``."""
    minus: str
    """The minus sign; Babel uses it only in an exponent, and a negative number gets ``-``."""
    plus: str
    """The plus sign, written in a positive exponent."""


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


def format_number(value: object, pattern: str, locale: Locale | None) -> str:
    """Write a number with an LDML pattern, using the locale's separators (English with no locale)."""
    return format_numbers([value], pattern, locale)[0]


def format_numbers(values: Iterable[object], pattern: str, locale: Locale | None) -> list[str]:
    """Write numbers with an LDML pattern, using the locale's separators (English with no locale).

    The pattern and the locale's symbols are looked up once, so this is the way to write a column.
    """
    locale = locale or _parse_locale(_ENGLISH)
    shape = _shape_of(pattern)
    if shape is None:
        number_pattern = _number_pattern(pattern)
        return [number_pattern.apply(_to_decimal(value), locale) for value in values]
    symbols = _symbols(locale)
    values = list(values)
    numbers, on_grid = _on_decimal_grid(values, shape)
    # Float formatting writes every value, as the whole column is formatted at once; values off the grid are
    # rewritten with decimals below.
    spec = f"{',' if shape.grouped else ''}.{shape.places}f"
    written = [format(number, spec) for number in np.abs(numbers).tolist()]
    if (symbols.group, symbols.decimal) != (",", "."):
        table = _separator_table(symbols.group, symbols.decimal)
        written = [text.translate(table) for text in written]
    negative = np.signbit(numbers).tolist()
    return [
        _with_affixes(text, minus, shape) if fast else _write(_to_decimal(value), shape, symbols)
        for value, text, minus, fast in zip(values, written, negative, on_grid.tolist(), strict=True)
    ]


@lru_cache(maxsize=256)
def _shape_of(pattern: str) -> _Shape | None:
    """Return the parts of a pattern ``_build_pattern`` could have built, or None for any other pattern."""
    match = _BUILT_PATTERN.fullmatch(pattern)
    if match is None:
        return None
    unquoted = _QUOTED.sub("", match["prefix"] + match["suffix"])
    if "‰" in unquoted or "¤" in unquoted:
        return None  # per mille and currency placeholders are Babel's to write
    exponent = None
    if match["e"] is not None:
        exponent = _Exponent(
            plus=match["plus"] is not None, digits=len(match["exponent_digits"]), lowercase=match["e"] == "e"
        )
    return _Shape(
        prefix=_unquote(match["prefix"]),
        suffix=_unquote(match["suffix"]),
        grouped=match["grouped"] is not None,
        places=len(match["places"] or ""),
        percent="%" in unquoted,
        accounting=match["accounting"] is not None,
        exponent=exponent,
    )


def _unquote(text: str) -> str:
    """Remove LDML quotes from a prefix or suffix; a doubled quote stands for one quote."""
    return re.sub(r"'([^']*)'", lambda match: match.group(1) or "'", text)


@lru_cache(maxsize=64)
def _symbols(locale: Locale) -> _Symbols:
    """Return the characters a locale writes numbers with."""
    return _Symbols(
        decimal=get_decimal_symbol(locale),
        group=get_group_symbol(locale),
        exponential=get_exponential_symbol(locale),
        minus=get_minus_sign_symbol(locale),
        plus=get_plus_sign_symbol(locale),
    )


@lru_cache(maxsize=64)
def _separator_table(group_symbol: str, decimal_symbol: str) -> dict[int, str]:
    """Return the table that swaps Python's English separators for a locale's."""
    return str.maketrans({",": group_symbol, ".": decimal_symbol})


def _write(number: Decimal, shape: _Shape, symbols: _Symbols) -> str:
    """Write one number as Babel writes it with the pattern ``shape`` came from."""
    if not number.is_finite():
        return str(float(number))  # inf or nan, which no pattern writes
    if shape.percent:
        number = number.scaleb(2)
    negative = number.is_signed()
    number = abs(number).normalize()
    if shape.exponent is None:
        written = f"{number:{',' if shape.grouped else ''}.{shape.places}f}"
        body = written.translate(_separator_table(symbols.group, symbols.decimal))
    else:
        power = number.adjusted()
        mantissa = number.scaleb(-power)
        # With no decimal places in the pattern, Babel writes every digit the mantissa has.
        digits = f"{mantissa:.{shape.places}f}" if shape.places else f"{mantissa:f}"
        sign = symbols.minus if power < 0 else symbols.plus if shape.exponent.plus else ""
        letter = symbols.exponential.lower() if shape.exponent.lowercase else symbols.exponential
        written_power = str(abs(power)).rjust(shape.exponent.digits, "0")
        body = digits.replace(".", symbols.decimal) + letter + sign + written_power
    return _with_affixes(body, negative, shape)


def _with_affixes(body: str, negative: bool, shape: _Shape) -> str:
    """Add the pattern's prefix, suffix and negative sign or parentheses to a written number."""
    body = shape.prefix + body + shape.suffix
    if not negative:
        return body
    return f"({body})" if shape.accounting else f"-{body}"


def _on_decimal_grid(values: list[object], shape: _Shape) -> tuple[np.ndarray, np.ndarray]:
    """Return the values as floats, and which are floats that Python's float formatting writes as Babel does.

    Float formatting rounds a float's binary value, so with two places it writes 1.015 as ``1.01``
    where Babel's decimal rounding writes ``1.02``. The two agree on a float that already has no
    more decimals than the pattern, such as 12.5 with two places, and at most 15 significant
    digits, since there is nothing to round. Every value read from the input is such a float, so
    a column is written several times faster. A percent or exponent pattern always uses decimals.
    """
    none = np.zeros(len(values), dtype=bool)
    # 10.0**places overflows past float's range, so such a pattern always uses decimals.
    if shape.percent or shape.exponent is not None or not values or shape.places > sys.float_info.max_10_exp:
        return np.zeros(len(values)), none
    try:
        numbers = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        return np.zeros(len(values)), none
    is_float = np.fromiter((isinstance(value, float) for value in values), dtype=bool, count=len(values))
    with np.errstate(invalid="ignore", over="ignore"):
        scaled = numbers * 10.0**shape.places
        small = np.abs(numbers) < 10.0 ** (MAX_SIGNIFICANT_DIGITS - shape.places)
        return numbers, is_float & small & (scaled == np.round(scaled))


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
