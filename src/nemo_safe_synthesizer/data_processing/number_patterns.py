# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Write numbers with Unicode (LDML) number patterns, such as ``0.00`` for two decimal places.

It also reads formatted numbers such as ``$1,234.50``, ``12%`` and ``(5.00)``: value type
detection (``dataset_profile.read_columns``) tries ``detect_number_pattern`` on a column of raw
text before it falls back to TEXT. A column qualifies when every non-empty value is a number with
the same prefix and suffix, which may be a currency sign or code (``$``, ``€``, ``USD``) or a
percent sign, and the suffix may also be one word after a space, such as the unit in
``163.1 lbs``. Numbers may have thousands separators, accounting negatives in parentheses, or
scientific notation (``1.5E3``, ``1.23E+05`` or ``1.5e3``), and when writing each number back in
the column's format gives its original text, apart from added trailing zeros. Every number must
also fit in ``Float64``: at most 15 significant digits, and no smaller than 1E-307 or larger than
about 1.8E308, apart from zero.

The format is saved as a Unicode (LDML) number pattern, the syntax Excel and Google Sheets number
formats also follow, such as ``$#,##0.00``. One addition: a lowercase ``e`` before the exponent,
as in ``0.0e0``, writes a lowercase ``e``, as Excel's ``0.0e+0`` does.

A pattern says only where separators go; the locale picks the characters, which Babel looks up.
With no locale, the English characters (``,`` between thousands, ``.`` before decimals) are used.
A column whose values read as other numbers the German way, such as ``1,234`` (1.234 in German),
stays TEXT.

Numbers are written with Python's own formatting, which gives exactly what Babel's formatter
gives, rounding half to even, and is many times faster: float formatting for values that need no
rounding, such as every value read from the input, and decimal formatting for the rest. Every
column is written this way, plain ones such as ``0.00`` too; a pattern this module didn't build,
such as ``#,##,##0``, is written by Babel. The one difference: infinity and NaN, which no column
read here holds, are written ``inf`` and ``nan`` rather than Babel's ``∞`` and ``NaN``.

Example:
    format_numbers([1234.5], "$#,##0.00", locale=None)  # ["$1,234.50"]
    format_numbers([12.5], "0.00", babel_locale("de_DE"))  # ["12,50"]
    found = detect_number_pattern(["$1,234.50", "$5"], locale=None)
    found.pattern  # "$#,##0.00"
    found.numbers["$5"]  # 5.0
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache

import numpy as np
import pandas as pd
from babel import Locale, UnknownLocaleError
from babel.numbers import (
    NumberPattern,
    get_decimal_symbol,
    get_exponential_symbol,
    get_group_symbol,
    get_minus_sign_symbol,
    get_plus_sign_symbol,
    list_currencies,
    parse_pattern,
)

from ..observability import get_logger

__all__ = [
    "MAX_SIGNIFICANT_DIGITS",
    "DetectedNumbers",
    "babel_locale",
    "detect_number_pattern",
    "format_numbers",
]

logger = get_logger(__name__)


MAX_SIGNIFICANT_DIGITS = 15
"""Most significant digits a decimal value may have; ``Float64`` holds 15 exactly."""

_SMALLEST_NUMBER = 1e-307
"""Smallest size a nonzero value may have; ``Float64`` drops digits below about 2.2E-308."""

_MAX_EXPONENT_DIGITS = 4
"""Most digits an exponent may have past its leading zeros; any ``Float64`` value needs at most 3."""

_PROBE_SIZE = 1000
"""How many values are checked first, so a column of names is rejected without parsing all of it."""

_ENGLISH = "en"
_GERMAN = "de"
# Characters LDML gives a meaning in a pattern's prefix or suffix; text holding them is quoted.
_LDML_SPECIAL = frozenset("0123456789@#.,;%‰¤'*+-E")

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
class DetectedNumbers:
    """A column of formatted numbers, as ``detect_number_pattern`` found it."""

    pattern: str
    """The LDML number pattern that writes every value back, such as ``$#,##0.00``."""

    is_integer: bool
    """Whether every value is a whole number written with no decimals, percent or exponent."""

    numbers: pd.Series
    """The number each distinct text value stands for, indexed by the text; percentages are fractions."""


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
    if german is not None and not german.numbers.equals(english.numbers):
        return None  # 1,234 is 1234 in English but 1.234 in German
    return english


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


def _detect_with(values: list[str], locale: Locale) -> DetectedNumbers | None:
    """Return the pattern that writes every value back with this locale's separators, or None."""
    symbols = _symbols(locale)
    # The first values already reject most columns that aren't numbers, such as names or text with
    # one number in it, before the whole column is split.
    probe = _split(values[:_PROBE_SIZE], symbols)
    if probe is None or _shared_affixes(probe) is None:
        return None
    parts = _split(values, symbols)
    if parts is None or (affixes := _shared_affixes(parts)) is None:
        return None
    prefix, suffix = parts["prefix"].fillna(""), parts["suffix"].fillna("")
    letters = parts["e"].dropna().unique()
    if len(letters) > 1 or (len(letters) == 1 and parts["e"].isna().any()):
        return None  # an exponent on only some values, or E next to e
    fraction = parts["fraction"].fillna("")
    exponent = None
    if len(letters) == 1:
        written = parts["exponent"].str.lstrip("+-")
        # Exponents are padded only if a value shows it, as E05 does; E10 alone pads nothing.
        padded = bool((written.str.startswith("0") & (written.str.len() > 1)).any())
        exponent = _Exponent(
            plus=bool(parts["exponent"].str.startswith("+").any()),
            digits=int(written.str.len().min()) if padded else 1,
            lowercase=letters[0] == "e",
        )
    shape = _Shape(
        prefix=affixes[0],
        suffix=affixes[1],
        grouped=bool(parts["integer"].str.contains(symbols.group, regex=False).any()),
        places=int(fraction.str.len().max()),
        percent="%" in affixes[0] + affixes[1],
        accounting=bool(parts["open"].notna().any()),
        exponent=exponent,
    )
    if not (shape.prefix or shape.suffix or shape.grouped or exponent or shape.accounting or symbols.decimal != "."):
        return None  # plain numbers are INTEGER or DECIMAL already
    numbers = _numbers(parts, fraction, shape, symbols)
    if numbers is None:
        return None
    pattern = _build_pattern(shape)
    if format_numbers(numbers, pattern, locale) != _padded(parts, prefix, suffix, fraction, shape, symbols):
        return None  # written another way than the pattern writes it, as 1234 next to 1,234
    is_integer = shape.places == 0 and exponent is None and not shape.percent
    return DetectedNumbers(pattern=pattern, is_integer=is_integer, numbers=pd.Series(numbers, index=values))


def _shared_affixes(parts: pd.DataFrame) -> tuple[str, str] | None:
    """Return the prefix and suffix every value has, or None if they differ or could be part of a code.

    A prefix may be a currency or percent sign. A suffix may also be a unit, as in ``163.1 lbs``.
    """
    prefix, suffix = parts["prefix"].fillna(""), parts["suffix"].fillna("")
    if prefix.nunique() != 1 or suffix.nunique() != 1:
        return None  # mixed formats, such as $5 next to USD 5, or 5 lbs next to 5 kg
    if not (_is_number_affix(prefix.iloc[0]) and (_is_number_affix(suffix.iloc[0]) or _is_unit(suffix.iloc[0]))):
        return None  # a code such as Q1, Room 5 or 12B is text, not a number
    return prefix.iloc[0], suffix.iloc[0]


def _split(values: list[str], symbols: _Symbols) -> pd.DataFrame | None:
    """Split every value into sign, prefix, digits and suffix, or return None if one isn't a formatted number."""
    if not values:
        return None
    parts = pd.Series(values, dtype=object).str.extract(_value_regex(symbols.decimal, symbols.group))
    if parts["integer"].isna().any():
        return None
    opened, closed = parts["open"].notna(), parts["close"].notna()
    if (opened != closed).any() or (opened & parts["minus"].notna()).any():
        return None
    return parts


@lru_cache(maxsize=64)
def _value_regex(decimal_symbol: str, group_symbol: str) -> re.Pattern[str]:
    """Return the regex that splits a formatted value written with these separators."""
    affix = rf"[^0-9(){re.escape(decimal_symbol + group_symbol)}-]*?"
    group = re.escape(group_symbol)
    return re.compile(
        rf"\A(?P<open>\()?(?P<minus>-)?(?P<prefix>{affix})"
        # Separators must split thousands, and there's no extra leading zero, as in 007.
        rf"(?P<integer>0|[1-9][0-9]*|[1-9][0-9]{{0,2}}(?:{group}[0-9]{{3}})+)"
        rf"(?:{re.escape(decimal_symbol)}(?P<fraction>[0-9]+))?"
        rf"(?:(?P<e>[Ee])(?P<exponent>[+-]?[0-9]+))?(?P<suffix>{affix})(?P<close>\))?\Z"
    )


def _numbers(parts: pd.DataFrame, fraction: pd.Series, shape: _Shape, symbols: _Symbols) -> np.ndarray | None:
    """Return the number each value stands for, or None if one doesn't fit in ``Float64`` or is negative zero.

    Negative zero, such as ``-$0``, is rejected as the plain INTEGER and DECIMAL rules reject ``-0``:
    a stored ``-0.0`` is written back ``$0`` by an INTEGER pattern.
    """
    digits = parts["integer"].str.replace(symbols.group, "", regex=False) + fraction
    if (digits.str.lstrip("0").str.len().clip(lower=1) > MAX_SIGNIFICANT_DIGITS).any():
        return None
    if (parts["exponent"].fillna("0").str.lstrip("+-").str.lstrip("0").str.len() > _MAX_EXPONENT_DIGITS).any():
        return None  # such as 1E999999999999999999999, too long for an int and far outside Float64
    power = parts["exponent"].fillna("0").astype(int) - fraction.str.len() - (2 if shape.percent else 0)
    # NumPy reads text with Python's float(), which rounds correctly; pd.to_numeric can be one step off.
    numbers = np.array(digits + "e" + power.astype(str), dtype=object).astype(np.float64)
    negative = (parts["open"].notna() | parts["minus"].notna()).to_numpy()
    numbers = np.where(negative, -numbers, numbers)
    is_zero = (digits.str.strip("0") == "").to_numpy()
    if (negative & is_zero).any():
        return None
    with np.errstate(invalid="ignore"):
        # Neither 1.5E400 nor 1E-400 could be written back.
        too_big_or_small = ~np.isfinite(numbers) | (~is_zero & (np.abs(numbers) < _SMALLEST_NUMBER))
    return None if too_big_or_small.any() else numbers


def _padded(
    parts: pd.DataFrame, prefix: pd.Series, suffix: pd.Series, fraction: pd.Series, shape: _Shape, symbols: _Symbols
) -> list[str]:
    """Return every value as written, with trailing zeros added up to the pattern's decimal places."""
    point = (symbols.decimal + fraction.str.ljust(shape.places, "0")) if shape.places else ""
    exponent = (parts["e"] + parts["exponent"]).fillna("")
    body = prefix + parts["integer"] + point + exponent + suffix
    body = body.where(parts["open"].isna(), "(" + body + ")")
    return body.where(parts["minus"].isna(), "-" + body).tolist()


def _is_number_affix(text: str) -> bool:
    """Return whether a prefix or suffix is a currency sign or code, a percent sign, or empty, with spaces allowed."""
    stripped = text.replace(" ", " ").strip()
    if stripped in ("", "%"):
        return True
    if all(unicodedata.category(char) == "Sc" for char in stripped):
        return True
    return stripped in _currency_codes()


def _is_unit(text: str) -> bool:
    """Return whether a suffix is one word of letters after a space, such as the unit `` lbs`` or `` kg``.

    No list of units decides, since data writes units its own way: Unicode CLDR writes pounds
    ``lb``, never ``lbs``. Codes stay text: a word before the number, as in ``Room 5``, is never a
    unit, and neither are letters right after it, as in ``12B``.
    """
    return text[:1].isspace() and text.strip().isalpha()


@lru_cache(maxsize=1)
def _currency_codes() -> frozenset[str]:
    """Return the ISO 4217 currency codes Babel knows, such as ``USD`` and ``EUR``."""
    return frozenset(list_currencies())


def _build_pattern(shape: _Shape) -> str:
    """Return the LDML pattern for a column's prefix, suffix, separators, decimal places and exponent."""
    number = ("#,##0" if shape.grouped else "0") + ("." + "0" * shape.places if shape.places else "")
    if shape.exponent is not None:
        letter = "e" if shape.exponent.lowercase else "E"
        number += letter + ("+" if shape.exponent.plus else "") + "0" * shape.exponent.digits
    positive = f"{_affix(shape.prefix)}{number}{_affix(shape.suffix)}"
    return f"{positive};({positive})" if shape.accounting else positive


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
