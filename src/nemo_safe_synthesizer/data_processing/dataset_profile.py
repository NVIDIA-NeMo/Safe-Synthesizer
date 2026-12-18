# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The dataset profile: each column's value type, read from raw text at load so no value is lost, and its flags.

Columns are classified once, at load, and every later step reads the saved ``DatasetProfile``
instead of guessing again. Four steps fill in each ``ColumnProfile``; code and docs refer to
them by these names:

- Value type detection (``read_columns``, in this module): reads the raw text and sets ``value_type``, the
  format ``pattern`` and the counts in ``stats``.
- Rule-based classification: sets ``entity_type`` from rules on the values and the column name.
- LLM classification: sets ``entity_type`` with an LLM.
- Column flags: sets ``categorical`` and ``evaluate_quality``.

Each step skips a field the user set in ``data.columns`` (see ``config.columns``), and
``data_processing.column_settings`` combines the steps. The decisions are saved in ``data.columns``,
from which ``read_saved_profile`` takes a saved run's entity types and flags.

This module holds value type detection (``read_columns``) and the column flags (``finalize_profile``).
Rule-based classification is ``_rule_entity_type``, with one rule, for free text. Changes in #865.

Value type detection decides the value type from the text of the cells. A CSV is read with every cell as text
(``CsvSource.read_text``), and each column is converted on its own. Spaces around a number or
date are ignored. The first rule that matches wins:

- ``EMPTY``: no non-empty values.
- ``INTEGER``: every value is a whole number with no leading zero or ``+`` sign. Stored as pandas
  ``Int64``, so blanks stay blank and ``12345`` is never written back as ``12345.0``. A ZIP code
  such as ``02054`` fails and stays text.
- ``DECIMAL``: every value is a plain decimal number with at most 15 significant digits. Stored as
  pandas ``Float64``; the most decimal places any value has is saved as the column's pattern, such
  as ``0.00``, so only added trailing zeros can change on output.
  Skipped when ``locale`` writes decimals with another symbol, as ``de_DE`` writes ``1,5``, so
  that there ``1.234`` is 1234.
- ``DATETIME``: one strftime format reads every value and prints it back exactly, and every value
  has the same UTC offset, or none. Stored as pandas ``datetime64``, with the format saved as the
  column's pattern. ``datetimes_to_text`` writes the values back exactly as they appeared, for the
  steps that read text: training, the token checks that measure training's text, and output.
  A month, day or hour written without a leading zero, as in ``1/2/1980``, gets an unpadded
  directive such as ``%-m``, which ``strftime_extra`` writes. A two-digit year, as in ``23.10.55``,
  gets ``%y``, which reads 00 to 68 as 2000 to 2068 and 69 to 99 as 1969 to 1999, as Python does;
  the value is written back as ``55`` either way. A time with no date, such as
  ``11:25:00``, gets a time-only pattern such as ``%H:%M:%S``; its datetimes carry the placeholder
  date 1900-01-01, which the pattern never writes and ``restore_input_dtypes`` drops by giving
  Python ``time`` values. All-digit values such as ``20240115`` never match.
- ``INTEGER`` or ``DECIMAL`` again: every value is a formatted number, such as ``$1,234.50``,
  ``12%``, ``(5.00)`` or ``163.1 lbs``, that one Unicode (LDML) number pattern writes back exactly (see
  ``number_patterns``). The pattern, such as ``$#,##0.00``, is saved; whole numbers written with
  no decimals are INTEGER, and percentages are stored as fractions, so ``12%`` is 0.12.
- ``TEXT``: anything else.

Booleans are two labels, so they are TEXT: a CSV's ``yes``/``no`` or ``true``/``false`` stay as
written, and a DataFrame or Parquet input's booleans become ``"True"`` and ``"False"``, which
``restore_input_dtypes`` turns back into booleans on output.

DataFrame and Parquet inputs' numeric columns get the same dtypes as a CSV's, ``Int64`` and
``Float64``, and their datetime columns stay datetimes; ``restore_input_dtypes`` gives back the
input dtypes on output. So the training and synthetic copies of a column hold the same dtype and
the same missing value, ``<NA>``. An object column
whose every value is a list or a dict, as in JSONL, is TEXT holding each value as compact JSON
text, such as ``["a","b"]``, the same as a CSV column of JSON text. Training and the synthetic data
see that text. ``ColumnProfile.holds_json`` marks a TEXT column whose every value is a JSON array
or object, whichever way it came. Other columns, such as mixed values or timedeltas, are TEXT
holding each value's ``str``, such as ``"1 days 02:00:00"``; ``restore_input_dtypes`` turns a
timedelta column back into timedeltas.

Input columns already stored as pandas ``category`` (Parquet files and SDK DataFrames) are
converted to their base type at load, and ``restore_input_dtypes`` turns them back on output.

Example:
    text = CsvSource.load("patients.csv").read_text()
    df, profile = read_columns(text, from_text=True)
    profile["zip"].value_type  # ValueType.TEXT, values such as "02054" kept as written
"""

from __future__ import annotations

import datetime
import decimal
import itertools
import json
import math
import random
import re
import sys
import warnings
from collections.abc import Collection, Mapping
from pathlib import Path

import numpy as np
import pandas as pd
from babel import Locale
from babel.dates import get_date_format
from babel.numbers import get_decimal_symbol
from pandas.tseries.api import guess_datetime_format  # ty: ignore[unresolved-import] -- missing from pandas-stubs
from pydantic import BaseModel, Field

from ..config.columns import ColumnSettings, ValueType
from ..config.replace_pii import EntityType, is_columns_to_replace_type
from ..config.types import AUTO_STR
from ..errors import DataError, InternalError, ParameterError
from ..observability import get_logger
from .actions.dates import (
    is_strftime_pattern,
    maybe_d_str_to_fmt_multiple,
    padded_format,
    pattern_has_date,
    strftime_extra,
    strptime_pattern,
)
from .number_patterns import (
    MAX_SIGNIFICANT_DIGITS,
    DetectedNumbers,
    babel_locale,
    detect_number_pattern,
    format_numbers,
)
from .record_utils import DATETIME_MAX, DATETIME_MIN, INT64_MAX, INT64_MIN, UINT64_MAX

__all__ = [
    "DEFAULT_MISSING_TEXT",
    "PROFILE_METADATA_KEY",
    "ColumnStats",
    "ColumnProfile",
    "DatasetProfile",
    "MissingText",
    "apply_value_types",
    "build_profile",
    "convert_replaced_columns",
    "converts_text",
    "datetimes_to_text",
    "finalize_profile",
    "format_datetimes",
    "format_for_output",
    "is_month_first",
    "missing_text_values",
    "quality_skip_reason",
    "read_columns",
    "read_as_text",
    "read_saved_profile",
    "restore_input_dtypes",
]

logger = get_logger(__name__)

RULE_PROBE_SIZE = 1000
"""Distinct values the INTEGER and DECIMAL rules check first; the whole column is checked only if these pass."""

DATETIME_SAMPLE_SIZE = 50
"""Distinct values sampled to propose candidate date formats; every value must then round trip."""

DEFAULT_MISSING_TEXT = frozenset(
    {
        "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN",
        "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
    }
)  # fmt: skip
"""Cell texts ``pd.read_csv`` reads as missing by default, besides the empty cell."""

FREE_TEXT_MIN_MEAN_SPACES = 2
"""Rule-based classification: a TEXT column whose values average more spaces than this is free text."""

ALWAYS_CATEGORICAL_ENTITY_TYPES = frozenset(
    {EntityType.GENDER, EntityType.ETHNIC_BACKGROUND, EntityType.STATE, EntityType.COUNTRY}
)
"""Entity types that are categorical whatever their counts, unless the column is replaced."""

NEVER_CATEGORICAL_ENTITY_TYPES = frozenset({EntityType.UNIQUE_IDENTIFIER, EntityType.FREE_TEXT})
"""Entity types that are never categorical, whatever their counts."""

IDENTIFIER_ENTITY_TYPES = frozenset(
    {
        EntityType.UNIQUE_IDENTIFIER,
        EntityType.PHONE_NUMBER,
        EntityType.NATIONAL_ID,
        EntityType.CREDIT_DEBIT_CARD,
        EntityType.API_KEY,
        EntityType.IPV4,
        EntityType.IPV6,
        EntityType.DATE_OF_BIRTH,
    }
)
"""Identifier-like entity types, which the quality metrics never score, whatever the value type."""

_INTEGER_RE = r"-?(?:0|[1-9][0-9]*)"
_DECIMAL_RE = r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?"
_NEGATIVE_ZERO_RE = r"-0+(?:\.0+)?"
# The strftime codes a candidate format, guessed by pandas or made unpadded, has for the day, month and year.
# They don't parse anything; reading where they sit in a format tells day-first from month-first formats,
# and finds year-day-month guesses to drop.
_DAY_DIRECTIVES = ("%d", "%-d")
_MONTH_DIRECTIVES = ("%m", "%-m", "%b", "%B")
# pandas guesses no format for a time with no date, such as 11:25:00; these are tried for values shaped like one.
_TIME_OF_DAY_RE = re.compile(r"[0-9]{1,2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)? ?(?:[AP]M)?")
_TIME_OF_DAY_FORMATS = ("%H:%M", "%H:%M:%S", "%H:%M:%S.%f", "%I:%M %p", "%I:%M:%S %p", "%I:%M%p", "%I:%M:%S%p")
# The month, day and hour directives of a guessed format, which print a leading zero. Guesses have no ``%%``.
_PADDED_NUMBER_RE = re.compile(r"(%[mdHI])")
_YEAR_DIRECTIVES = ("%Y", "%y")
_TEXT_DTYPES = ("object", "string", "str")
# ``input_dtype`` of an object column of Python dates or Decimals, as Parquet date and decimal columns read.
_DATE_KIND = "object[date]"
_DECIMAL_KIND = "object[decimal]"
# ``input_dtype`` of an object column of Python booleans and blanks, and of a category column of booleans.
_BOOL_KIND = "object[bool]"
_BOOL_CATEGORY = "category[bool]"
_BOOL_DTYPES = ("bool", "boolean", _BOOL_KIND, _BOOL_CATEGORY)
# Values written as JSON arrays and objects: lists and dicts, and the tuples and arrays Parquet gives.
_JSON_CONTAINER_TYPES = (list, tuple, dict, np.ndarray)


class ColumnStats(BaseModel):
    """Counts of a column's values, taken at load; other code decides what they mean."""

    non_null_count: int = Field(description="Number of non-empty values.")
    null_count: int = Field(description="Number of missing values.")
    unique_count: int = Field(description="Number of distinct non-empty values.")
    singleton_count: int = Field(description="Number of distinct non-empty values that appear exactly once.")
    mean_spaces: float = Field(description="Average number of spaces per non-empty text value; 0 for numbers.")


class ColumnProfile(BaseModel):
    """One column's profile. Holds no data values.

    Value type detection (``read_columns``) fills in ``value_type``, ``pattern``, ``utc_offset``, ``stats``,
    ``input_dtype``, ``from_text`` and ``holds_json``. Rule-based classification, LLM classification and column flags set
    ``entity_type``, ``categorical`` and ``evaluate_quality``; until they run, those fields keep
    their defaults.
    A profile rebuilt from a saved run (``read_saved_profile``) takes those from ``data.columns``.
    """

    name: str = Field(description="Column name.")
    value_type: ValueType = Field(
        description=(
            "How the column's values are stored. Set by value type detection at load; PII replacement never "
            "changes it. Classification changes it only to TEXT, for a column read from text whose entity type "
            "needs text, such as a phone number read as INTEGER."
        )
    )
    entity_type: EntityType = Field(
        default=EntityType.OTHER,
        description=(
            "What the column means, such as 'full_name', 'unique_identifier' or 'gender'; 'other' when no "
            "known meaning applies. A value set in data.columns wins."
        ),
    )
    categorical: bool = Field(
        default=False,
        description=(
            "Whether generation and evaluation treat the column's values as labels. Set by column flags; "
            "false until they run."
        ),
    )
    evaluate_quality: bool = Field(
        default=True,
        description="Whether the quality metrics score the column. Set by column flags; true until they run.",
    )
    pattern: str | None = Field(
        default=None,
        description=(
            "How values are written: a strftime format for DATETIME, such as '%m/%d/%Y', or '%-m/%-d/%Y' for "
            "1/2/1980 with no leading zeros, and a number pattern "
            "for DECIMAL, such as '0.00' for two decimal places. None when the values carry their own format."
            " Formatted numbers, INTEGER or DECIMAL, have a Unicode (LDML) number pattern, such as '$#,##0.00'."
            " A TEXT column PII replacement replaces has the name template or character mask it writes new values "
            "with, such as 'PT-######'."
        ),
    )
    utc_offset: str | None = Field(
        default=None,
        description=(
            "The UTC offset every value of a DATETIME column with an offset had, such as '+05:00'. Generated "
            "values with another offset are written with this one. None for columns without an offset."
        ),
    )
    input_dtype: str | None = Field(
        default=None,
        description=(
            "The pandas dtype the column had in a DataFrame or Parquet input, restored on output. None for "
            "CSV inputs, whose cells are all text."
        ),
    )
    from_text: bool = Field(
        default=True,
        description="Whether the value type was decided from the text of the cells, rather than taken from the input.",
    )
    holds_json: bool = Field(
        default=False,
        description=(
            "Whether the column is TEXT and every non-blank value is a JSON array or object, such as a JSONL "
            "column of lists or a CSV column of JSON text. Set by value type detection and not saved with the "
            "run, since only steps before the save read it: quality scoring and classification, in later PRs."
        ),
    )
    stats: ColumnStats | None = Field(
        default=None,
        description="Counts of the column's values, read by classification; None in a profile rebuilt from a saved run.",
    )

    def parse_datetimes(self, values: pd.Series) -> pd.Series:
        """Parse a DATETIME column's text with its pattern into pandas datetimes.

        Values that do not match the pattern become ``NaT``. A pattern that ends in ``%!z`` (an
        ISO 8601 offset such as ``+05:00`` or ``Z``) is read with ``%z``, which accepts both.
        Values that are already datetimes are returned as they are.

        Raises:
            ValueError: If the column is not DATETIME or has no pattern.
        """
        if self.value_type != ValueType.DATETIME or self.pattern is None:
            raise ValueError(f"column {self.name!r} is not a DATETIME column with a pattern")
        if pd.api.types.is_datetime64_any_dtype(values):
            return values
        with warnings.catch_warnings():
            # Mixed offsets, possible only in generated values, warn; they are read as UTC below.
            warnings.simplefilter("ignore", FutureWarning)
            parsed = pd.to_datetime(values, format=strptime_pattern(self.pattern), errors="coerce")
        if not pd.api.types.is_datetime64_any_dtype(parsed):
            parsed = pd.to_datetime(values, format=strptime_pattern(self.pattern), errors="coerce", utc=True)
        if self.utc_offset is not None and getattr(parsed.dtype, "tz", None) is not None:
            # The same moments, written with the input's offset, so a generated "Z" isn't written as UTC.
            parsed = parsed.dt.tz_convert(_timezone(self.utc_offset))
        return parsed

    def is_time_only(self) -> bool:
        """Return whether this is a DATETIME column whose pattern writes only a time of day, such as ``%H:%M:%S``.

        Its datetimes carry a placeholder date, 1900-01-01, which only the pattern says to leave out.
        """
        return self.value_type == ValueType.DATETIME and self.pattern is not None and not pattern_has_date(self.pattern)


def format_datetimes(values: pd.Series, pattern: str | None) -> pd.Series:
    """Write datetimes as text with ``pattern``, a DATETIME column's format; missing values stay missing.

    Text values, such as those of a column with no pattern, are returned as they are.
    """
    if pattern is None:
        return values
    if not pd.api.types.is_datetime64_any_dtype(values):
        return values
    is_missing = values.isna()
    text = pd.Series(np.nan, index=values.index, dtype=object)
    present = values[~is_missing]
    if strptime_pattern(pattern) != pattern:
        # Only strftime_extra writes an offset as "+05:00" or "Z", and a month, day or hour with no leading zero.
        text[~is_missing] = [strftime_extra(value.to_pydatetime(), pattern) for value in present]
    else:
        text[~is_missing] = present.dt.strftime(pattern).astype(object)
    return text


class MissingText(BaseModel):
    """The cell texts a text input counts as missing, as ``pd.read_csv``'s ``na_values`` options set them."""

    every_column: list[str] = Field(default_factory=list, description="Texts missing in every column, such as 'N/A'.")
    by_column: dict[str, list[str]] = Field(
        default_factory=dict,
        description="More texts missing in one column, from a per-column na_values mapping such as {'age': ['-999']}.",
    )

    def for_column(self, name: str) -> frozenset[str]:
        """Return the texts that count as missing in the named column."""
        return frozenset(self.every_column).union(self.by_column.get(name, ()))


class DatasetProfile(BaseModel):
    """Every column's profile, in input order, as ``read_columns`` makes it at load."""

    columns: list[ColumnProfile] = Field(description="One entry per input column, in input order.")
    missing_text: MissingText = Field(
        default_factory=MissingText,
        description=(
            "Cell texts that counted as missing in a CSV input; generated records' cells with these texts count "
            "as missing too. Empty for DataFrame and Parquet inputs."
        ),
    )
    locale: str | None = Field(
        default=None,
        description=(
            "The data.locale the columns were read with, such as en_US. Numbers with a pattern are written "
            "back with its separators; with none, with , and ."
        ),
    )

    def __getitem__(self, name: str) -> ColumnProfile:
        if (column := self.get(name)) is None:
            raise KeyError(name)
        return column

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and self.get(name) is not None

    def get(self, name: str) -> ColumnProfile | None:
        """Return the named column's profile, or None when the dataset has no such column."""
        return next((column for column in self.columns if column.name == name), None)

    def datetime_patterns(self) -> dict[str, str]:
        """Return each DATETIME column's strftime pattern, such as ``%m/%d/%Y``, by column name."""
        return {
            column.name: column.pattern
            for column in self.columns
            if column.value_type == ValueType.DATETIME and column.pattern is not None
        }

    def stored_form(self) -> dict[bytes, bytes]:
        """Return how the saved records are stored, as Parquet schema metadata for ``write_parquet``.

        Saved with the training split: each column's value type, pattern, UTC offset,
        input dtype and ``from_text``, the missing texts, and the locale. Entity types, flags and counts are
        left out; see ``read_saved_profile``.
        """
        stored = self.model_dump(
            mode="json",
            include={"columns": {"__all__": set(_STORED_COLUMN_FIELDS)}, "missing_text": True, "locale": True},
        )
        return {PROFILE_METADATA_KEY: json.dumps(stored).encode()}


PROFILE_METADATA_KEY = b"nemo_safe_synthesizer.dataset_profile"
"""Parquet schema metadata key under which ``DatasetProfile.stored_form`` is saved."""

# Removed in #861: the whole decided profile is saved with the training split.
_STORED_COLUMN_FIELDS = ("name", "value_type", "pattern", "utc_offset", "input_dtype", "from_text")
_FLAG_FIELDS = ("entity_type", "categorical", "replace", "evaluate_quality")


def read_saved_profile(path: Path, settings: Mapping[str, ColumnSettings] | None = None) -> DatasetProfile | None:
    """Rebuild the dataset profile of a saved run from its training split.

    The stored form saved in ``path``'s metadata gives how each column is stored. Entity types
    and flags come from ``settings``, the run's resolved ``data.columns``; without it they keep
    their defaults, for callers that read only how columns are stored. The profile has no counts,
    which only classification reads, and that runs before a run is saved.

    Args:
        path: The run's ``training.parquet``.
        settings: The run's resolved ``data.columns``, as its saved configuration holds them.

    Returns:
        The profile, or None when ``path`` is missing or holds no stored form.

    Raises:
        InternalError: If ``settings`` leaves a column's entity type or flag ``auto``, or lacks a column.
    """
    # Imported here: parquet_io needs pyarrow, which only the engine extra installs.
    from .parquet_io import read_parquet_metadata

    if not path.exists() or (stored := read_parquet_metadata(path, PROFILE_METADATA_KEY)) is None:
        return None
    profile = DatasetProfile.model_validate_json(stored)
    if settings is None:
        return profile
    columns: list[ColumnProfile] = []
    for column in profile.columns:
        column_settings = settings.get(column.name)
        flags = {name: getattr(column_settings, name, AUTO_STR) for name in _FLAG_FIELDS}
        if unresolved := [name for name, value in flags.items() if value == AUTO_STR]:
            raise InternalError(f"data.columns.{column.name} has no resolved {', '.join(unresolved)}")
        columns.append(ColumnProfile.model_validate({**column.model_dump(), **flags}))
    return profile.model_copy(update={"columns": columns})


def missing_text_values(
    na_values: object = None,
    keep_default_na: bool = True,
) -> MissingText:
    """Return the cell texts that count as missing, as ``pd.read_csv`` would treat them.

    The empty string and strings such as ``N/A``, ``None`` and ``nan`` count unless
    ``keep_default_na`` is false, as in pandas, which then keeps ``""`` as a value. A list or set of ``na_values`` adds to
    them in every column, and a mapping such as ``{"age": ["-999"]}`` adds to them in the
    columns it names.

    Args:
        na_values: The ``na_values`` option a user passed to ``pd.read_csv``.
        keep_default_na: The ``keep_default_na`` option a user passed to ``pd.read_csv``.
    """
    missing = set(DEFAULT_MISSING_TEXT) | {""} if keep_default_na else set()
    by_column: dict[str, list[str]] = {}
    match na_values:
        case Mapping():
            by_column = {str(name): sorted(_texts(values)) for name, values in na_values.items()}
        case None:
            pass
        case _:
            missing.update(_texts(na_values))
    return MissingText(every_column=sorted(missing), by_column=by_column)


def _texts(values: object) -> set[str]:
    """Return one ``na_values`` entry, a string or a collection of values, as a set of texts.

    A number also matches its other common spelling, as in pandas: ``-999`` matches ``"-999.0"``.
    """
    items = [values] if isinstance(values, str) or not isinstance(values, Collection) else list(values)
    texts: set[str] = set()
    for item in items:
        texts.add(str(item))
        if isinstance(item, bool):
            continue
        try:
            number = float(item)  # ty: ignore[invalid-argument-type] -- non-numbers raise and are skipped
        except (TypeError, ValueError):
            continue
        if number.is_integer():
            texts.update({str(int(number)), f"{int(number)}.0"})
        elif math.isfinite(number):
            texts.add(str(number))
    return texts


def read_columns(
    df: pd.DataFrame,
    *,
    from_text: bool,
    locale: str | None = None,
    missing_values: MissingText | None = None,
    consume: bool = False,
    settings: Mapping[str, ColumnSettings] | None = None,
) -> tuple[pd.DataFrame, DatasetProfile]:
    """Give every column of ``df`` a value type and convert it, one column at a time.

    A column whose ``value_type`` is set in ``settings`` gets that type, and its values must
    convert; a ``pattern`` set there reads a DATETIME column's dates and writes an INTEGER or
    DECIMAL column's numbers. With ``value_type`` left ``auto``, a strftime ``pattern`` (one
    with a ``%`` code) makes the column DATETIME if it reads every value, as for day-first dates
    with no ``locale``; any other pattern leaves detection as it is.

    Args:
        df: The input. With ``from_text`` true, every cell must be the string written in the
            file, as ``CsvSource.read_text`` returns. Otherwise it is a DataFrame or Parquet input,
            whose numeric columns become ``Int64`` (``UInt64`` for unsigned values beyond it) and
            ``Float64``, whose datetime columns keep their own types and whose boolean columns
            become ``"True"`` and ``"False"``; only its text columns are read with the text rules.
        from_text: Whether ``df`` holds the raw text of a CSV.
        locale: The dataset's locale, such as ``"en_US"``. Decides whether ``01/02/2024`` is
            day first or month first; with no locale, such a column stays TEXT.
            It also picks the decimal and thousands separators numbers use; with no locale,
            ``.`` and ``,``. The profile keeps it, so numbers are written back the same way.
        missing_values: Cell texts that count as missing in a text input, saved in the profile.
            Defaults to ``missing_text_values()``.
        consume: Remove each column from ``df`` as soon as it is converted, so its text is freed
            and memory peaks at about one column more than the text table. ``df`` ends up with
            no columns. Pass it only for a table nothing else uses, such as a CSV's text read.
        settings: The user's per-column settings from ``data.columns``, by column name.

    Returns:
        The converted DataFrame, with the same columns and index as ``df``, and the dataset profile.
        ``df`` itself is not changed unless ``consume`` is true.

    Raises:
        DataError: If two columns have the same name.
        ParameterError: If a column's ``value_type`` or ``pattern`` set in ``settings`` doesn't fit its values.
    """
    if duplicates := sorted({str(name) for name in df.columns[df.columns.duplicated()]}):
        raise DataError(f"Column names must be unique; these appear more than once: {', '.join(duplicates)}")
    missing = missing_values if missing_values is not None else missing_text_values()
    parsed_locale = babel_locale(locale)
    converted: dict[str, pd.Series] = {}
    types: list[ColumnProfile] = []
    index = df.index
    if consume:
        # pandas keeps a frame's text columns in one shared array, so dropping one column frees nothing.
        # Each column gets its own copy, which points at the same strings, and ``df`` drops the shared one.
        pending = {name: df[name].copy() for name in df.columns}
        df.drop(columns=list(df.columns), inplace=True)
    else:
        pending = {name: df[name] for name in df.columns}
    for name in list(pending):
        series = pending.pop(name)
        user = (settings or {}).get(str(name))
        if from_text:
            values, column = _read_text_column(
                series, name=str(name), missing=missing.for_column(str(name)), locale=parsed_locale, settings=user
            )
        else:
            values, column = _read_typed_column(series, name=str(name), locale=parsed_locale, settings=user)
        converted[name] = values
        types.append(column)
        del series
    result = pd.DataFrame(converted, index=index)
    return result, DatasetProfile(columns=types, missing_text=missing if from_text else MissingText(), locale=locale)


def finalize_profile(
    profile: DatasetProfile,
    *,
    settings: Mapping[str, ColumnSettings] | None = None,
    timestamp_column: str | None = None,
) -> DatasetProfile:
    """Decide each column's entity type and set its column flags: ``categorical`` and ``evaluate_quality``.

    ``settings`` are the column settings decided so far, by column name, as
    ``data_processing.column_settings.resolve_column_settings`` passes them. A field there that
    holds a value, a ``pattern`` the user set included, is copied to the profile. A column without
    an entity type there gets one from rule-based classification (``_rule_entity_type``): a TEXT
    column whose values average more than 2 spaces is ``free_text``, and a column no rule matches
    is ``other``.

    A column without a ``replace`` setting is replaced when PII replacement replaces its entity
    type, or rewrites the PII in it, as for ``free_text``.

    ``categorical`` is true when the input column was a pandas category, unless the column is
    replaced. Otherwise the first rule that matches wins, with ``n`` the number of non-blank values:

    1. Replaced, ``unique_identifier``, ``free_text`` and EMPTY columns, and the time-series
       timestamp column, are never categorical. Timestamps repeat in every group of a time series,
       and the timestamp column's ``min_value`` and ``max_value`` are where generation starts and
       stops, which a categorical column can't have.
    2. ``gender``, ``ethnic_background``, ``state`` and ``country`` columns always are.
    3. A column with at most ``√n`` distinct values and at most ``∛n`` values that appear once is
       categorical. Blanks count neither as a value nor toward ``n``, so a mostly blank column of
       one-off amounts isn't categorical.

    Setting ``enum_values`` makes a column categorical, as ``categorical: true`` does.

    The decisions read only the profile, which holds no data values.

    ``evaluate_quality`` is false for EMPTY columns, JSON columns (``holds_json``) that aren't
    categorical, identifier-like columns (see ``IDENTIFIER_ENTITY_TYPES``), TEXT columns that are
    neither categorical nor free text, and DATETIME columns that aren't categorical; true
    otherwise. Replacement plays no part (see ``quality_skip_reason``).
    The TEXT rule changes in #867.

    Args:
        profile: The profile value type detection (``read_columns``) made of the data.
        settings: Column settings by column name; every field may be ``auto``.
        timestamp_column: The time-series timestamp column (``DataParameters.timestamp_column``), if any.

    Returns:
        A copy of ``profile`` with the three fields decided for every column.
    """
    settings = settings or {}
    columns = []
    for column in profile.columns:
        user = settings.get(column.name) or ColumnSettings()
        entity_type = EntityType(user.entity_type) if user.entity_type != AUTO_STR else _rule_entity_type(column)
        replace = user.replace if isinstance(user.replace, bool) else is_columns_to_replace_type(entity_type)
        override = user.categorical if isinstance(user.categorical, bool) else None
        if override is None and isinstance(user.enum_values, list):
            override = True
        if override is None and column.name == timestamp_column:
            override = False
        is_categorical = _is_categorical(column, entity_type=entity_type, replace=replace, override=override)
        update: dict[str, object] = {"entity_type": entity_type, "categorical": is_categorical}
        if user.pattern != AUTO_STR:
            update["pattern"] = user.pattern
        decided = column.model_copy(update=update)
        evaluate = (
            user.evaluate_quality if isinstance(user.evaluate_quality, bool) else quality_skip_reason(decided) is None
        )
        columns.append(decided.model_copy(update={"evaluate_quality": evaluate}))
    return profile.model_copy(update={"columns": columns})


def build_profile(df: pd.DataFrame, profile: DatasetProfile | None = None) -> tuple[pd.DataFrame, DatasetProfile]:
    """Return ``df`` with the text columns ``profile`` lacks converted, and a profile of every column.

    Columns ``profile`` lacks, or every column when there is no profile, get value type detection
    (``read_columns``) and column flags (``finalize_profile``). Text columns are read with the
    text rules, so a column of numbers written as text is INTEGER or DECIMAL. Used when
    evaluation or training runs on DataFrames outside a full job, or on columns added after load.

    Args:
        df: The data to profile.
        profile: The saved profile of the job, if any.

    Returns:
        A pair: ``df`` with each column ``profile`` lacks whose text its new value type reads as
        numbers or datetimes (``converts_text``) converted, such as ``"10"`` to ``Int64`` 10, while
        every other column keeps its values; and a profile with one entry per column of ``df``, in
        ``df``'s column order.
    """
    missing = [name for name in df.columns if profile is None or str(name) not in profile]
    built = DatasetProfile(columns=[])
    result = df
    if missing:
        converted, read = read_columns(df[missing], from_text=False)
        built = finalize_profile(read)
        result = df.copy(deep=False)
        for name in missing:
            if converts_text(built[str(name)]):
                result[name] = converted[name]
    columns = []
    for name in df.columns:
        column = profile.get(str(name)) if profile is not None else None
        columns.append(column if column is not None else built[str(name)])
    return result, DatasetProfile(columns=columns, locale=profile.locale if profile is not None else None)


def converts_text(column: ColumnProfile) -> bool:
    """Return whether ``column`` holds text that its value type reads as numbers or datetimes.

    Such a column, like ``"10"`` in a DataFrame passed in directly, must be converted before its
    values are compared as its type. Other columns' values already fit their type, or stay text.
    """
    return column.from_text and column.value_type in (ValueType.INTEGER, ValueType.DECIMAL, ValueType.DATETIME)


def _rule_entity_type(column: ColumnProfile) -> EntityType:
    """Return a column's entity type from rule-based classification, or ``other`` when no rule matches.

    Used for the columns whose entity type is neither set by the user nor decided by LLM
    classification: a TEXT column whose values average more than 2 spaces is free text, and any
    other column is ``other``.

    Removed in #865: columns are classified by rules on every run.
    """
    if column.stats is None:
        raise InternalError(f"column {column.name!r} has no counts to classify it by; it was rebuilt from a saved run")
    if column.value_type == ValueType.TEXT and column.stats.mean_spaces > FREE_TEXT_MIN_MEAN_SPACES:
        return EntityType.FREE_TEXT
    return EntityType.OTHER


def _is_categorical(column: ColumnProfile, *, entity_type: EntityType, replace: bool, override: bool | None) -> bool:
    """Return whether a column is categorical; see ``finalize_profile`` for the rules.

    ``categorical: true`` on a replaced column is rejected before this runs, by the column settings checks.
    """
    if override is not None:
        return override and not replace
    if replace:
        return False
    if column.input_dtype in ("category", _BOOL_CATEGORY):
        return True
    if column.value_type == ValueType.EMPTY or entity_type in NEVER_CATEGORICAL_ENTITY_TYPES:
        return False
    if entity_type in ALWAYS_CATEGORICAL_ENTITY_TYPES:
        return True
    stats = column.stats
    if stats is None:
        raise InternalError(f"column {column.name!r} has no counts to classify it by; it was rebuilt from a saved run")
    filled = stats.non_null_count
    # Whole-number powers, because float roots round down: 64 ** (1 / 3) is 3.9999999999999996.
    return stats.unique_count**2 <= filled and stats.singleton_count**3 <= filled


def quality_skip_reason(column: ColumnProfile) -> str | None:
    """Return why the quality metrics don't score a column by default, or ``None`` when they do.

    ``finalize_profile`` sets ``evaluate_quality`` to whether this returns ``None``, unless the
    column's settings set it. The first rule that matches gives the reason: EMPTY columns, JSON
    columns (``holds_json``) that aren't categorical, identifier-like columns (see
    ``IDENTIFIER_ENTITY_TYPES``), TEXT columns that are neither categorical nor free text, and
    DATETIME columns that aren't categorical. Replacement plays no part. The TEXT rule changes in #867.
    """
    if column.value_type == ValueType.EMPTY:
        return "Every value is missing"
    if column.holds_json and not column.categorical:
        return "Holds JSON"
    if column.entity_type in IDENTIFIER_ENTITY_TYPES:
        return f"Identifier-like entity type: {column.entity_type.value}"
    if column.value_type == ValueType.TEXT and not (column.categorical or column.entity_type == EntityType.FREE_TEXT):
        return "Text that is neither categorical nor free text"
    if column.value_type == ValueType.DATETIME and not column.categorical:
        return "Dates aren't scored unless the column is categorical"
    return None


def apply_value_types(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """Convert each column of ``df`` to the value type its profile gives it, such as for generated records.

    INTEGER columns become ``Int64`` and DECIMAL columns ``Float64``; a whole-number column read
    back as floats, such as ``12345.0``, becomes ``12345``. DATETIME columns read from text are
    parsed with their pattern into ``datetime64``; a value that doesn't match becomes ``NaT``.
    TEXT columns hold strings. In a column read from a CSV, a cell with a text the input counted
    as missing, such as ``""`` or ``"N/A"``, becomes missing.
    Columns the profile lacks are left as they are, and so are columns whose input types were kept
    and still hold them, such as a datetime column of datetimes.
    """
    result = df.copy(deep=False)
    for name in df.columns:
        column = profile.get(str(name))
        if column is None or not _needs_conversion(df[name], column):
            continue
        values = df[name]
        missing = profile.missing_text.for_column(column.name) if column.from_text else frozenset()
        if missing and values.dtype == object:
            values = values.mask(values.isin(list(missing)), np.nan)
        result[name] = _convert(values, column)
    return result


def read_as_text(
    df: pd.DataFrame, profile: DatasetProfile, names: Collection[str], locale: str | None = None
) -> tuple[pd.DataFrame, DatasetProfile]:
    """Return ``df`` and ``profile`` with each column in ``names`` made a TEXT column of the text the input wrote.

    For columns whose value type was read from text (``from_text``) and whose entity type needs
    text, such as a phone number ``5551234567`` read as INTEGER. Each value is written back with
    the column's pattern, which value type detection checked prints every value as the input
    wrote it, so ``5551234567`` and ``$1,234`` come back as written. Missing values stay missing;
    the counts are taken again from the text.

    Args:
        df: Records in the profile's value types.
        profile: The profile value type detection made of ``df``.
        names: The columns to make TEXT.
        locale: The dataset's locale, as for ``format_for_output``.
    """
    names = [name for name in names if name in df.columns]
    written = format_for_output(df[names], profile, locale=locale)
    result = df.copy(deep=False)
    columns: list[ColumnProfile] = []
    for column in profile.columns:
        if column.name in names:
            column = column.model_copy(update={"value_type": ValueType.TEXT, "pattern": None, "utc_offset": None})
            values = _convert(written[column.name], column)
            result[column.name] = values
            column = column.model_copy(update={"stats": _stats(values, ValueType.TEXT)})
        columns.append(column)
    return result, profile.model_copy(update={"columns": columns})


def convert_replaced_columns(
    df: pd.DataFrame,
    original: pd.DataFrame,
    profile: DatasetProfile,
    replaced: Collection[str],
    *,
    plan_patterns: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Return PII-replaced records in their profile's value types; replacement never changes a column's value type.

    Every column replacement didn't change is taken from ``original`` as it is, never parsed back
    from text. A replaced column is read in its own value type. A DATETIME column's new values are
    read with the plan's date format, or as ``%Y-%m-%d``, the ISO 8601 form replacement writes when
    the plan has none, and are written on output in the column's own format.

    Args:
        df: The records PII replacement returned.
        original: The records given to replacement, in the profile's value types; the same rows as ``df``.
        profile: The dataset profile ``read_columns`` made from the input.
        replaced: Names of the columns replacement changed.
        plan_patterns: The replacement plan's pattern for each column that has one.

    Raises:
        ParameterError: If replacement wrote a value a column's value type can't hold, such as
            ``PT-456503`` in an INTEGER column.
    """
    result = original.copy(deep=False)
    for column in profile.columns:
        if column.name not in replaced or column.name not in df.columns:
            continue
        values = df[column.name].set_axis(original.index)
        text = values.where(values.isna(), values.astype(str))
        plan_pattern = (plan_patterns or {}).get(column.name)
        converted = _read_replaced(text, column, plan_pattern)
        if not _holds_every_value(converted, text, column):
            kind = column.value_type.value
            source = f"Its replacement pattern {plan_pattern!r}" if plan_pattern is not None else "Replacement"
            example = " such as '######'" if column.value_type == ValueType.INTEGER else ""
            raise ParameterError(
                f"PII replacement keeps each column's value type, but column {column.name!r} is {kind}. "
                f"{source} wrote values that aren't {kind}; give it a pattern that writes {kind} values{example}."
            )
        result[column.name] = converted
    return result


# The format PII replacement writes a date in when the plan gives the column none.
_REPLACEMENT_DATE_FORMAT = "%Y-%m-%d"


def _read_replaced(text: pd.Series, column: ColumnProfile, plan_pattern: str | None) -> pd.Series:
    """Return one replaced column's text in the column's value type; see ``convert_replaced_columns``."""
    if column.value_type != ValueType.DATETIME or column.pattern is None:
        return _convert(text, column)
    reader = column.model_copy(update={"pattern": plan_pattern or _REPLACEMENT_DATE_FORMAT})
    parsed = reader.parse_datetimes(text)
    if not pd.api.types.is_datetime64_any_dtype(parsed):
        return parsed
    zone = getattr(parsed.dtype, "tz", None)
    if column.utc_offset is not None and zone is None:
        # The plan's format has no offset; the dates keep the column's.
        return parsed.dt.tz_localize(_timezone(column.utc_offset))
    if column.utc_offset is None and zone is not None:
        return parsed.dt.tz_localize(None)
    return parsed


def _holds_every_value(converted: pd.Series, text: pd.Series, column: ColumnProfile) -> bool:
    """Return whether a replaced column read in its value type holds every value replacement wrote."""
    if converted.isna().sum() > text.isna().sum():
        return False
    match column.value_type:
        case ValueType.INTEGER:
            return pd.api.types.is_integer_dtype(converted)
        case ValueType.DATETIME if column.pattern is not None:
            return pd.api.types.is_datetime64_any_dtype(converted)
    return True


def _needs_conversion(values: pd.Series, column: ColumnProfile) -> bool:
    """Return whether ``apply_value_types`` converts a column.

    Columns read from text always are, and so are INTEGER, DECIMAL and EMPTY columns, so generated
    numbers get ``Int64`` and ``Float64`` as the input's did at load.
    """
    if column.from_text or column.value_type in (ValueType.INTEGER, ValueType.DECIMAL, ValueType.EMPTY):
        return True
    if column.value_type == ValueType.DATETIME:
        # Generated values of a typed datetime column with a format arrive as text.
        return column.pattern is not None and not pd.api.types.is_datetime64_any_dtype(values)
    return False


def format_for_output(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """Write INTEGER, DECIMAL and DATETIME columns that have a pattern with it, for a text output such as CSV.

    ``12.5`` in a column whose pattern is ``0.00`` is written ``"12.50"``, and a datetime in a
    column whose pattern is ``%m/%d/%Y`` is written ``"01/15/2024"``. Other columns are returned
    unchanged: INTEGER columns are ``Int64`` and print with no ``.0``, and TEXT columns hold the
    text written in the input.

    The profile's locale, the ``data.locale`` the input was read with, picks the decimal and
    thousands separators, so ``1234.5`` in a column whose pattern is ``$#,##0.00`` is written
    ``"$1,234.50"``, or ``"$1.234,50"`` with ``de_DE``. With no locale, ``,`` and ``.`` are used.
    """
    parsed_locale = babel_locale(profile.locale)
    result = datetimes_to_text(df, profile)
    for name in df.columns:
        column = profile.get(str(name))
        if (
            column is not None
            and column.value_type in (ValueType.INTEGER, ValueType.DECIMAL)
            and column.pattern is not None
        ):
            result[name] = _write_numbers(df[name], column, parsed_locale)
    return result


def datetimes_to_text(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """Return ``df`` with every DATETIME column written as text with its pattern.

    DATETIME columns are stored as ``datetime64``, but training, the token checks that measure
    training's text, and the output read dates as text, and pandas would otherwise write them as ``2024-01-15 00:00:00``,
    or as milliseconds since 1970 in JSON. A text input's pattern was checked at load to print
    every value back exactly, so the text is what the input held. Other columns, and DATETIME
    columns with no pattern, are returned as they are.
    """
    result = df.copy(deep=False)
    for name in df.columns:
        column = profile.get(str(name))
        if column is not None and column.value_type == ValueType.DATETIME:
            result[name] = format_datetimes(df[name], column.pattern)
    return result


def restore_input_dtypes(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """Turn each column back into the pandas dtype it had in a DataFrame or Parquet input.

    A ``category`` input column becomes ``category`` again, with its categories taken from the
    values in ``df``, so a value the input lacked is kept rather than turned into a blank. A text
    input column read as numbers is written back as text with its pattern. Other
    columns get their input dtype back when it holds every value, so an ``int64`` column with a
    blank stays ``Int64``. CSV inputs have no input dtypes, so their columns are returned unchanged,
    except that a time-only DATETIME column, such as one of ``11:25:00``, becomes Python ``time``
    values, so the placeholder date its datetimes carry is never shown.
    Numbers are written with the profile's locale, as for ``format_for_output``.
    """
    parsed_locale = babel_locale(profile.locale)
    result = df.copy(deep=False)
    for name in df.columns:
        column = profile.get(str(name))
        if column is None:
            continue
        if column.input_dtype is not None:
            result[name] = _restore_input_dtype(df[name], column, parsed_locale)
        elif column.is_time_only() and pd.api.types.is_datetime64_any_dtype(df[name]):
            times = df[name].dt.time
            result[name] = times.where(df[name].notna(), None)
    return result


def _restore_input_dtype(series: pd.Series, column: ColumnProfile, locale: Locale | None) -> pd.Series:
    """Return one column in its input dtype, or as it is when that dtype can't hold its values."""
    input_dtype = column.input_dtype
    if input_dtype in _BOOL_DTYPES:
        return _to_input_booleans(series, input_dtype)
    if column.from_text and column.value_type in (ValueType.INTEGER, ValueType.DECIMAL):
        series = _write_numbers(series, column, locale)
    elif column.from_text and column.value_type == ValueType.DATETIME:
        series = format_datetimes(series, column.pattern)
    if input_dtype == "category":
        return series.astype("category")
    if input_dtype in (_DATE_KIND, _DECIMAL_KIND):
        return _to_object_kind(series, input_dtype)
    if str(series.dtype) == input_dtype or (input_dtype in _TEXT_DTYPES and column.from_text):
        return series.astype("string") if input_dtype == "string" else series
    try:
        target = pd.api.types.pandas_dtype(input_dtype)
    except (TypeError, ValueError):
        return series
    if isinstance(target, pd.DatetimeTZDtype) and isinstance(series.dtype, pd.DatetimeTZDtype):
        # astype can't move between time zones; the same moments are written in the input's zone.
        # Blanks are fine here: they stay NaT.
        return series.dt.tz_convert(target.tz)
    if pd.api.types.is_timedelta64_dtype(target):
        # A timedelta column is TEXT, such as "1 days 02:00:00"; text that isn't a timedelta keeps the column as text.
        try:
            return pd.to_timedelta(series).astype(target)
        except (TypeError, ValueError):
            return series
    if series.isna().any() and not pd.api.types.is_float_dtype(target):
        # Casting would turn blanks into False or fail, as for bool and int64 inputs.
        return series
    try:
        if not _holds_values(target, series):
            logger.warning(
                f"Column {series.name!r} has values its input type {target} can't hold; keeping it as {series.dtype}"
            )
            return series
        return series.astype(target)
    except (TypeError, ValueError):
        return series


def _holds_values(target: object, series: pd.Series) -> bool:
    """Return whether a number ``target`` type can hold every value of ``series``; other types always can.

    NumPy casts wrap values out of range instead of raising, so ``700`` cast to ``int8`` becomes ``-68``.
    """
    numpy_target = getattr(target, "numpy_dtype", target)
    if not isinstance(numpy_target, np.dtype) or numpy_target.kind not in "iuf":
        return True
    present = series.dropna()
    if present.empty or not pd.api.types.is_numeric_dtype(present):
        return True
    limits = np.iinfo(numpy_target.name) if numpy_target.kind in "iu" else np.finfo(numpy_target.name)
    return bool(limits.min <= present.min() and present.max() <= limits.max)


def _to_input_booleans(text: pd.Series, input_dtype: str) -> pd.Series:
    """Return a boolean input column's ``"True"`` and ``"False"`` as booleans; anything else becomes missing."""
    flags = pd.Series(
        pd.array([{"True": True, "False": False}.get(value, pd.NA) for value in text], dtype="boolean"),
        index=text.index,
    )
    if input_dtype in (_BOOL_KIND, _BOOL_CATEGORY):
        values = flags.astype(object).where(flags.notna(), np.nan)
        return values.astype("category") if input_dtype == _BOOL_CATEGORY else values
    if input_dtype == "bool" and not flags.isna().any():
        return flags.astype(bool)
    return flags


def _read_text_column(
    text: pd.Series,
    *,
    name: str,
    missing: frozenset[str],
    locale: Locale | None,
    settings: ColumnSettings | None = None,
) -> tuple[pd.Series, ColumnProfile]:
    """Apply the text rules to one column whose cells are all strings, honoring the user's ``settings``."""
    is_missing = text.isin(list(missing)) | text.isna()
    present = text[~is_missing]
    # Spaces around a number or date are ignored, as pandas' typed read does for a CSV written with ", ".
    stripped = present.str.strip()
    value_type, pattern, numbers = _classify_with_settings(stripped, name=name, locale=locale, settings=settings)
    column = ColumnProfile(
        name=name,
        value_type=value_type,
        pattern=pattern,
        holds_json=value_type == ValueType.TEXT and _holds_json(present),
    )
    source = present if value_type == ValueType.TEXT else stripped
    if numbers is not None:
        # Formatted numbers are swapped for the numbers they stand for before converting.
        source = source.map(numbers.numbers)
    values = _convert(source.reindex(text.index), column)
    if isinstance(getattr(values.dtype, "tz", None), datetime.tzinfo):
        # A column with mixed offsets is kept as TEXT, so a DATETIME column has one offset.
        column.utc_offset = _offset_text(values.dropna().iloc[0].utcoffset())
    column.stats = _stats(values, column.value_type, text=present)
    return values, column


def _read_typed_column(
    series: pd.Series, *, name: str, locale: Locale | None, settings: ColumnSettings | None = None
) -> tuple[pd.Series, ColumnProfile]:
    """Classify one column of a DataFrame or Parquet input, keeping non-text columns' own types.

    A ``value_type`` the user set must match the stored type, except that ``text`` turns any column into text.
    """
    values, column = _read_typed_column_as_stored(series, name=name, locale=locale, settings=settings)
    wanted = settings.value_type if settings is not None else AUTO_STR
    if wanted == AUTO_STR or wanted == column.value_type:
        return values, column
    if wanted == ValueType.TEXT:
        text = column.format_datetimes(values) if column.value_type == ValueType.DATETIME else values
        # Through object first, since a nullable dtype such as Int64 would turn the strings back into numbers.
        text = text.astype(object).map(str, na_action="ignore").where(text.notna(), np.nan)
        column = column.model_copy(update={"value_type": ValueType.TEXT, "pattern": None, "utc_offset": None})
        return text, column.model_copy(update={"stats": _stats(text, ValueType.TEXT)})
    raise ParameterError(
        f"data.columns.{name}.value_type is {wanted}, but the input stores the column as {series.dtype}, which "
        f"reads as {column.value_type}. Set value_type to {column.value_type} or text, or leave it auto"
    )


def _read_typed_column_as_stored(
    series: pd.Series, *, name: str, locale: Locale | None, settings: ColumnSettings | None
) -> tuple[pd.Series, ColumnProfile]:
    """Classify one column of a DataFrame or Parquet input by its stored type; text columns use the text rules."""
    input_dtype = str(series.dtype)
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = _from_category(series)
    elif series.dtype == object:
        series = _typed_objects(series)
    pattern: str | None = None
    utc_offset: str | None = None
    if series.notna().sum() == 0:
        value_type, from_text = ValueType.EMPTY, False
    elif pd.api.types.is_bool_dtype(series) or pd.api.types.infer_dtype(series, skipna=True) == "boolean":
        # Booleans are two labels: TEXT holding "True" and "False". Output turns them back into booleans.
        kind = {"object": _BOOL_KIND, "category": _BOOL_CATEGORY}.get(input_dtype, input_dtype)
        return _text_column(_as_strings(series), name=name, input_dtype=kind)
    elif pd.api.types.is_integer_dtype(series):
        value_type, from_text = ValueType.INTEGER, False
    elif pd.api.types.is_float_dtype(series):
        value_type, from_text = ValueType.DECIMAL, False
    elif pd.api.types.is_datetime64_any_dtype(series):
        value_type, from_text = ValueType.DATETIME, False
        # A format, so steps that read text, such as training, get dates rather than epoch milliseconds.
        pattern, utc_offset = _typed_datetime_format(series)
        if not _within_nanosecond_range(series):
            # Such as a 9999-12-31 "no end date": the text couldn't be read back as pandas datetimes.
            return _text_column(format_datetimes(series, pattern), name=name, input_dtype=input_dtype)
    elif _holds_only_json_containers(series):
        # Lists and dicts, as in JSONL, are TEXT holding JSON, as a CSV column of JSON text is.
        return _text_column(_to_json_text(series), name=name, input_dtype=input_dtype, holds_json=True)
    elif _holds_only_strings(series):
        values, column = _read_text_column(series, name=name, missing=frozenset(), locale=locale, settings=settings)
        return values, column.model_copy(update={"input_dtype": input_dtype})
    elif (kind := _object_kind(series)) is not None:
        # Parquet date and decimal columns read as Python dates and Decimals. Their text, such as
        # "2024-01-15" and "12.50", is read with the text rules; output turns it back into the same kind.
        # Python writes that text the same way in every locale, so it is read with no locale.
        text = series.map(str, na_action="ignore")
        values, column = _read_text_column(text, name=name, missing=frozenset(), locale=None)
        return values, column.model_copy(update={"input_dtype": kind})
    else:
        # Mixed values, such as numbers next to strings, and other types, such as timedeltas, are kept
        # as text so every column has one type.
        return _text_column(_as_strings(series), name=name, input_dtype=input_dtype)
    column = ColumnProfile(
        name=name,
        value_type=value_type,
        pattern=pattern,
        utc_offset=utc_offset,
        input_dtype=input_dtype,
        from_text=from_text,
    )
    # Numbers and blanks get the dtypes ``apply_value_types`` gives generated records, so both copies
    # count a blank the same way. Datetime columns already hold datetime64 in both.
    values = series if value_type == ValueType.DATETIME else _convert(series, column)
    column.stats = _stats(values, value_type)
    return values, column


def _text_column(
    values: pd.Series, *, name: str, input_dtype: str, holds_json: bool = False
) -> tuple[pd.Series, ColumnProfile]:
    """Profile a typed input column kept as TEXT, such as booleans or mixed values; output restores ``input_dtype``."""
    column = ColumnProfile(
        name=name,
        value_type=ValueType.TEXT,
        input_dtype=input_dtype,
        from_text=False,
        holds_json=holds_json,
        stats=_stats(values, ValueType.TEXT),
    )
    return values, column


def _as_strings(series: pd.Series) -> pd.Series:
    """Return each present value of ``series`` as its ``str`` text, and each missing one as ``NaN``."""
    return series.astype(object).map(str, na_action="ignore").where(series.notna(), np.nan)


def _within_nanosecond_range(series: pd.Series) -> bool:
    """Return whether every value of a datetime column lies where pandas' nanosecond datetimes reach.

    A column stored in microseconds or seconds can hold dates such as 9999-12-31, which text
    parsed back as ``datetime64[ns]`` can't, so they would come back blank.
    """
    present = series.dropna()
    if present.empty:
        return True
    local = present.dt.tz_localize(None) if present.dt.tz is not None else present
    return bool(local.min() >= DATETIME_MIN and local.max() <= DATETIME_MAX)


def _typed_datetime_format(series: pd.Series) -> tuple[str, str | None]:
    """Return a format that writes a datetime64 column's values, and its fixed UTC offset if any.

    Values all at midnight get ``%Y-%m-%d``; others add the time, and fractions of a second when
    any value has them. ``%f`` writes microseconds, so nanoseconds are dropped: strftime has no code
    for them. A time-zone-aware column adds its offset, and saves it when the zone has
    one fixed offset, such as UTC.
    """
    present = series.dropna()
    tz = present.dt.tz
    local = present.dt.tz_localize(None) if tz is not None else present
    if tz is None and (local == local.dt.normalize()).all():
        return "%Y-%m-%d", None
    whole_seconds = ((local.dt.microsecond == 0) & (local.dt.nanosecond == 0)).all()
    fmt = "%Y-%m-%d %H:%M:%S" if whole_seconds else "%Y-%m-%d %H:%M:%S.%f"
    if tz is None:
        return fmt, None
    offset = tz.utcoffset(None)
    return f"{fmt}%!z", None if offset is None else _offset_text(offset)


def _typed_objects(series: pd.Series) -> pd.Series:
    """Return an object column of Python numbers or datetimes in the matching pandas dtype.

    Only ints become ``Int64``; floats, alone or with ints, become ``Float64``; only datetimes
    become ``datetime64``. Other object columns, and ones these types can't hold, such as ints
    beyond 64 bits, ints beyond 2**53 next to floats, or datetimes with different offsets, are
    returned as they are.
    """
    present = series.dropna()
    if present.empty:
        return series
    try:
        numbers = [value for value in present if isinstance(value, int | float) and not isinstance(value, bool)]
        if len(numbers) == len(present):
            if all(isinstance(value, int) for value in numbers):
                return series.astype("Int64")
            if all(isinstance(value, float) or abs(value) <= 2**53 for value in numbers):
                return series.astype("Float64")
            return series
        if all(isinstance(value, datetime.datetime) for value in present):
            converted = pd.to_datetime(series)
            return converted if pd.api.types.is_datetime64_any_dtype(converted) else series
    except (OverflowError, TypeError, ValueError):
        pass
    return series


def _from_category(series: pd.Series) -> pd.Series:
    """Return a category column's values with its categories' type, such as object for strings.

    Integer categories with blanks become ``Int64``, which can hold them; boolean categories with
    blanks become an object column of booleans.
    """
    base = series.cat.categories.dtype
    if series.isna().any():
        if pd.api.types.is_integer_dtype(base):
            return series.astype("Int64")
        if pd.api.types.is_bool_dtype(base):
            return series.astype(object)
    return series.astype(base)


def _offset_text(offset: datetime.timedelta) -> str:
    """Return a UTC offset as text such as "+05:00"; ``strftime("%:z")`` needs Python 3.12."""
    minutes = int(offset.total_seconds()) // 60
    hours, minutes = divmod(abs(minutes), 60)
    return f"{'-' if offset < datetime.timedelta(0) else '+'}{hours:02d}:{minutes:02d}"


def _timezone(offset_text: str) -> datetime.timezone:
    """Return the fixed time zone for a UTC offset written as "+05:00" or "-03:30"."""
    sign = -1 if offset_text.startswith("-") else 1
    hours, minutes = offset_text[1:].split(":")
    return datetime.timezone(sign * datetime.timedelta(hours=int(hours), minutes=int(minutes)))


def _object_kind(series: pd.Series) -> str | None:
    """Return "date" or "decimal" for an object column of only Python dates or only Decimals, else None."""
    if series.dtype != object:
        return None
    present = series.dropna()
    if all(isinstance(value, datetime.date) and not isinstance(value, datetime.datetime) for value in present):
        return _DATE_KIND
    if all(isinstance(value, decimal.Decimal) for value in present):
        return _DECIMAL_KIND
    return None


def _to_object_kind(text: pd.Series, kind: str) -> pd.Series:
    """Return a column written as text as Python dates or Decimals; a value that doesn't parse stays text."""

    def convert(value: str) -> object:
        try:
            return datetime.date.fromisoformat(value) if kind == _DATE_KIND else decimal.Decimal(value)
        except (ValueError, decimal.InvalidOperation):
            return value

    return text.map(convert, na_action="ignore").astype(object)


def _holds_only_json_containers(series: pd.Series) -> bool:
    """Return whether every non-missing value of an object column is a list or a dict."""
    if series.dtype != object:
        return False
    present = series.dropna()
    return not present.empty and all(isinstance(value, _JSON_CONTAINER_TYPES) for value in present)


def _json_text(value: object) -> str:
    """Return a list or dict as compact JSON text, with NumPy arrays and scalars as JSON arrays and numbers."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def _json_default(value: object) -> object:
    """Return a value ``json.dumps`` can't write, such as a NumPy array from Parquet, as one it can."""
    if isinstance(value, np.ndarray):
        return list(value)  # json.dumps calls this again for NumPy scalars and arrays inside
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def _to_json_text(values: pd.Series) -> pd.Series:
    """Return a column of lists and dicts as compact JSON text; missing values stay missing."""
    return pd.Series(
        [_json_text(value) if isinstance(value, _JSON_CONTAINER_TYPES) else np.nan for value in values],
        index=values.index,
        dtype=object,
    )


def _holds_json(present: pd.Series) -> bool:
    """Return whether every distinct value of a column's non-blank text is a JSON array or object."""
    distinct = pd.Series(present.unique(), dtype=object).str.strip()
    # A cheap look at the first character rules out most text before any value is parsed.
    if distinct.empty or not distinct.str[:1].isin(["[", "{"]).all():
        return False
    for value in distinct:
        try:
            if not isinstance(json.loads(value), (list, dict)):
                return False
        except ValueError:
            return False
    return True


def _holds_only_strings(series: pd.Series) -> bool:
    """Return whether every non-missing value of an object or string column is a ``str``."""
    if str(series.dtype) not in _TEXT_DTYPES and not pd.api.types.is_string_dtype(series):
        return False
    try:
        distinct = series.dropna().unique()
    except TypeError:
        return False  # lists or dicts, which can't be hashed, next to other values
    return all(isinstance(value, str) for value in distinct)


def _classify_with_settings(
    present: pd.Series, *, name: str, locale: Locale | None, settings: ColumnSettings | None
) -> tuple[ValueType, str | None, DetectedNumbers | None]:
    """Return ``_classify_text``'s answer, changed by the ``value_type`` and ``pattern`` the user set.

    Raises:
        ParameterError: If the set value type or pattern doesn't read the values.
    """
    wanted = settings.value_type if settings is not None else AUTO_STR
    pattern = settings.pattern if settings is not None else AUTO_STR
    user_pattern = pattern if isinstance(pattern, str) and pattern != AUTO_STR else None
    distinct = pd.Series(present.unique(), dtype=object)
    where = f"data.columns.{name}"
    if wanted == ValueType.TEXT:
        return ValueType.TEXT, None, None
    if wanted == ValueType.EMPTY:
        if not present.empty:
            raise ParameterError(f"{where}.value_type is empty, but the column has {len(present)} values")
        return ValueType.EMPTY, None, None
    if present.empty:
        return ValueType.EMPTY, None, None
    if wanted == ValueType.DATETIME or (
        wanted == AUTO_STR and user_pattern is not None and is_strftime_pattern(user_pattern)
    ):
        if user_pattern is not None:
            if not _reads_every_value(distinct, user_pattern):
                raise ParameterError(
                    f"{where}.pattern {user_pattern!r} doesn't read every value of the column as a date; fix the "
                    "pattern, or remove it to let NSS find the format"
                )
            return ValueType.DATETIME, user_pattern, None
        if (date_format := _datetime_format(distinct, locale=locale)) is None:
            raise ParameterError(
                f"{where}.value_type is datetime, but no single date format reads every value; set the "
                "column's pattern, such as '%d/%m/%Y'"
            )
        return ValueType.DATETIME, date_format, None
    detected, detected_pattern = _classify_text(present, locale=locale)
    numbers = None
    if detected == ValueType.TEXT:
        # The last rule before TEXT: formatted numbers such as $1,234.50 that one LDML pattern writes back.
        numbers = detect_number_pattern(present.unique(), locale)
        if numbers is not None:
            detected = ValueType.INTEGER if numbers.is_integer else ValueType.DECIMAL
            detected_pattern = numbers.pattern
    if wanted in (ValueType.INTEGER, ValueType.DECIMAL):
        if detected not in (ValueType.INTEGER, ValueType.DECIMAL):
            raise ParameterError(
                f"{where}.value_type is {wanted}, but not every value is a number in one format; set "
                "value_type to text, or leave it auto"
            )
        if wanted == ValueType.INTEGER and detected == ValueType.DECIMAL:
            raise ParameterError(f"{where}.value_type is integer, but some values have decimal places")
        detected = ValueType(wanted)
    if detected in (ValueType.INTEGER, ValueType.DECIMAL) and user_pattern is not None:
        _check_number_pattern(user_pattern, where=where, locale=locale)
        detected_pattern = user_pattern
    return detected, detected_pattern, numbers


def _reads_every_value(distinct: pd.Series, pattern: str) -> bool:
    """Return whether a strftime ``pattern`` reads every distinct value as a date."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(distinct, format=strptime_pattern(pattern), errors="coerce")
        except (ValueError, TypeError, OverflowError):
            return False
    return pd.api.types.is_datetime64_any_dtype(parsed) and not parsed.isna().any()


def _check_number_pattern(pattern: str, *, where: str, locale: Locale | None) -> None:
    """Raise unless ``pattern`` is a Unicode (LDML) number pattern that can write a number."""
    try:
        format_numbers([1234.5], pattern, locale)
    except Exception as exc:
        raise ParameterError(
            f"{where}.pattern {pattern!r} is not a Unicode (LDML) number pattern, such as '#,##0.00', which an "
            f"integer or decimal column needs ({exc})"
        ) from exc


def _classify_text(present: pd.Series, *, locale: Locale | None) -> tuple[ValueType, str | None]:
    """Return the first value type whose rule every non-missing value meets, and the column's pattern."""
    if present.empty:
        return ValueType.EMPTY, None
    distinct = pd.Series(present.unique(), dtype=object)
    # A probe of the first distinct values rejects most non-number columns, such as names, without a full scan.
    probe = distinct.iloc[:RULE_PROBE_SIZE]
    if _is_integer_text(probe) and _is_integer_text(distinct):
        return ValueType.INTEGER, None
    # In a locale that writes decimals another way, as de_DE writes 1,5, 1.234 is the formatted number 1234.
    if (
        _uses_decimal_point(locale)
        and _decimal_places(probe) is not None
        and (places := _decimal_places(distinct)) is not None
    ):
        return ValueType.DECIMAL, "0" if places == 0 else "0." + "0" * places
    if (date_format := _datetime_format(distinct, locale=locale)) is not None:
        return ValueType.DATETIME, date_format
    return ValueType.TEXT, None


def _uses_decimal_point(locale: Locale | None) -> bool:
    """Return whether the locale writes decimals with ``.``, as English does; True with no locale."""
    return locale is None or get_decimal_symbol(locale) == "."


def _is_integer_text(distinct: pd.Series) -> bool:
    """Return whether every value is a whole number that ``Int64`` holds and prints back exactly."""
    if not distinct.str.fullmatch(_INTEGER_RE).all() or distinct.str.fullmatch(_NEGATIVE_ZERO_RE).any():
        return False
    # More than 20 characters can't fit in int64, and int() refuses digit strings over 4,300 characters.
    if (distinct.str.len() > 20).any():
        return False
    # Values longer than 18 digits may not fit in int64, so they are checked exactly.
    long_values = distinct[distinct.str.len() > 18]
    return all(INT64_MIN <= int(value) <= INT64_MAX for value in long_values)


def _decimal_places(distinct: pd.Series) -> int | None:
    """Return the most decimal places of a column of plain decimals, or None if any value is not one.

    A value fails if it has a ``+`` sign, an exponent, an extra leading zero, more than 15
    significant digits, a magnitude below float's normal range (pandas reads such a value as
    0.0), or if writing it back with the column's decimal places changes more
    than its trailing zeros.
    """
    # "-0.0" is allowed, as Float64 keeps the sign and prints it back; a bare "-0" is not, as in the INTEGER rule.
    if not distinct.str.fullmatch(_DECIMAL_RE).all() or distinct.str.fullmatch(r"-0+").any():
        return None
    digits = distinct.str.replace(r"[-.]", "", regex=True).str.lstrip("0")
    if (digits.str.len() > MAX_SIGNIFICANT_DIGITS).any():
        return None
    numbers = [float(value) for value in distinct]
    if any(0 < abs(number) < sys.float_info.min for number in numbers):
        return None
    places = distinct.str.partition(".")[2].str.len()
    most = int(places.max())
    padded = [_pad_decimals(value, most) for value in distinct]
    written = [f"{number:.{most}f}" for number in numbers]
    return most if padded == written else None


def _pad_decimals(value: str, places: int) -> str:
    """Return ``value`` with trailing zeros added up to ``places`` decimal places."""
    if places == 0:
        return value
    whole, _, decimals = value.partition(".")
    return f"{whole}.{decimals.ljust(places, '0')}"


def _datetime_format(distinct: pd.Series, *, locale: Locale | None) -> str | None:
    """Return the one strftime format that reads and prints back every value exactly, or None.

    Candidate formats come from ``guess_datetime_format`` on a sample of values, with and without
    ``dayfirst``, each with every mix of padded and unpadded month, day and hour directives; only
    formats every sampled value allows are kept. Each must then round trip the whole column. Of
    passing formats that differ only in padding, the most padded is kept: ``12/25/1980`` gives
    ``%m/%d/%Y``, and ``1/2/1980`` next to it gives ``%-m/%-d/%Y``. A format that starts with a
    two-digit year is dropped if another format passes, so ``01.02.03`` isn't read as 2001-02-03.
    If a day-first and a month-first format both pass, ``locale`` picks one, and with no locale
    the column stays TEXT.
    """
    sample = _sample(distinct)
    candidates = _candidate_formats(sample)
    # Checked after the sample, so a column no format fits, such as names, skips this full scan.
    if not candidates or distinct.str.fullmatch(r"[0-9]+").any():
        # All-digit values such as 20240115 can't be told from IDs.
        return None
    # A guess comes in up to 32 padding and offset forms; the sample rules out most before the full scan.
    sampled = pd.Series(sample, dtype=object)
    candidates = [fmt for fmt in candidates if _round_trips(sampled, fmt)]
    passing = _prefer_year_last(_most_padded([fmt for fmt in candidates if _round_trips(distinct, fmt)]))
    match passing:
        case [only]:
            return only
        case [first, second] if _is_day_month_swap(first, second):
            return _pick_by_locale(first, second, locale)
        case _:
            return None


def _sample(distinct: pd.Series) -> list[str]:
    """Return up to ``DATETIME_SAMPLE_SIZE`` distinct values, the same ones on every run."""
    if len(distinct) <= DATETIME_SAMPLE_SIZE:
        return list(distinct)
    return random.Random(0).sample(list(distinct), DATETIME_SAMPLE_SIZE)


def _candidate_formats(sample: list[str]) -> list[str]:
    """Return the date formats that every sampled value allows, in a stable order.

    A value pandas guesses no format for, but that looks like a time of day, such as ``11:25:00`` or
    ``9:05 PM``, allows the time-only formats in ``_TIME_OF_DAY_FORMATS``. Any other value pandas
    guesses no format for allows the two-digit-year formats in ``_two_digit_year_formats``.
    """
    common: set[str] | None = None
    with warnings.catch_warnings():
        # pandas warns when dayfirst disagrees with the format it guessed.
        warnings.simplefilter("ignore", UserWarning)
        for value in sample:
            guesses = {guess_datetime_format(value), guess_datetime_format(value, dayfirst=True)} - {None}
            if not guesses and _TIME_OF_DAY_RE.fullmatch(value):
                guesses = set(_TIME_OF_DAY_FORMATS)
            elif not guesses:
                guesses = _two_digit_year_formats(value)
            formats: set[str] = set()
            for fmt in guesses:
                formats.update(_format_variants(fmt))
            common = formats if common is None else common & formats
            if not common:
                return []
    return sorted(fmt for fmt in common or () if not _is_year_day_month(fmt))


def _two_digit_year_formats(value: str) -> set[str]:
    """Return the formats with a two-digit year that read ``value``, such as ``%d.%m.%y`` for ``23.10.55``.

    pandas guesses no format for a two-digit year, whatever the separator. ``actions.dates`` tries
    the day-month-year, month-day-year and year-month-day orders, so ``01.02.03`` allows
    ``%d.%m.%y``, ``%m.%d.%y`` and ``%y.%m.%d``. Its other formats are left to pandas' guesses.
    """
    return {fmt for fmt in maybe_d_str_to_fmt_multiple(value) if "%y" in fmt}


def _prefer_year_last(formats: list[str]) -> list[str]:
    """Drop formats that start with a two-digit year if any other format is left.

    Dates with a two-digit year usually put it last: ``01.02.03`` is read with ``%d.%m.%y`` or
    ``%m.%d.%y``, and the locale picks between those, rather than with ``%y.%m.%d``.
    """
    year_later = [fmt for fmt in formats if not fmt.startswith("%y")]
    return year_later or formats


def _format_variants(fmt: str) -> list[str]:
    """Return ``fmt`` with every mix of padded and unpadded month, day and hour directives.

    pandas guesses ``%m/%d/%Y`` for ``1/2/1980``, which prints ``01/02/1980``; the mix
    ``%-m/%-d/%Y`` prints it back. A format that ends in ``%z`` also comes in its ``%!z`` form,
    which writes offsets as ``+05:00`` or ``Z``.
    """
    with_offsets = [fmt, fmt[:-2] + "%!z"] if fmt.endswith("%z") else [fmt]
    variants = []
    for offset_form in with_offsets:
        # Splitting on a captured directive puts the directives at the odd positions.
        parts = _PADDED_NUMBER_RE.split(offset_form)
        choices = [(part, f"%-{part[1]}") if index % 2 else (part,) for index, part in enumerate(parts)]
        variants.extend("".join(combination) for combination in itertools.product(*choices))
    return variants


def _most_padded(formats: list[str]) -> list[str]:
    """Keep, of formats that differ only in padding, the one with the most padded directives.

    Where every month in a column has two digits, as in ``12/25/1980``, ``%m`` and ``%-m`` both
    print it back; ``%m`` is kept, so a generated January is written ``01``.
    """
    most_padded: dict[str, str] = {}
    for fmt in formats:
        padded = padded_format(fmt)
        if padded not in most_padded or fmt.count("%-") < most_padded[padded].count("%-"):
            most_padded[padded] = fmt
    return list(most_padded.values())


def _is_year_day_month(fmt: str) -> bool:
    """Return whether ``fmt`` puts the year first and the day before the month, as no common locale does.

    ``guess_datetime_format(..., dayfirst=True)`` proposes ``%Y-%d-%m`` for ISO dates such as
    ``2024-01-02``, which would otherwise make every ISO date column with days up to 12 ambiguous.
    """
    year, day, month = (
        _position(fmt, directives) for directives in (_YEAR_DIRECTIVES, _DAY_DIRECTIVES, _MONTH_DIRECTIVES)
    )
    return year is not None and day is not None and month is not None and year < day < month


def _position(fmt: str, directives: tuple[str, ...]) -> int | None:
    """Return the first position of any of ``directives`` in ``fmt``, or None."""
    positions = [fmt.find(directive) for directive in directives if directive in fmt]
    return min(positions) if positions else None


def _round_trips(distinct: pd.Series, fmt: str) -> bool:
    """Return whether ``fmt`` reads every value and prints each one back exactly."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(distinct, format=strptime_pattern(fmt))
        except (ValueError, TypeError, OverflowError):
            return False
    if not pd.api.types.is_datetime64_any_dtype(parsed):
        # Mixed UTC offsets can't share one datetime64 column without losing each value's offset.
        return False
    try:
        return all(strftime_extra(value.to_pydatetime(), fmt) == text for value, text in zip(parsed, distinct))
    except (ValueError, AttributeError):
        return False


def _is_day_month_swap(first: str, second: str) -> bool:
    """Return whether two formats differ only in whether the day or the month comes first."""
    swapped = re.sub(r"%(-?)([dm])", lambda match: f"%{match.group(1)}{'m' if match.group(2) == 'd' else 'd'}", first)
    return swapped == second


def _pick_by_locale(first: str, second: str, locale: Locale | None) -> str | None:
    """Pick the day-first or month-first format the locale writes, or None with no usable locale."""
    month_first = is_month_first(locale)
    if month_first is None:
        return None
    for fmt in (first, second):
        padded = padded_format(fmt)
        if (padded.find("%m") < padded.find("%d")) == month_first:
            return fmt
    return None


def is_month_first(locale: Locale | None) -> bool | None:
    """Return whether the locale's CLDR date formats, such as ``M/d/yy`` for ``en_US``, put the month first.

    The short format decides. When it starts with the year, as ``y-MM-dd`` for ``en_CA`` does, it
    says nothing about how the locale orders day and month without a year in front, so the medium
    and long formats are tried: ``MMM d, y`` makes ``en_CA`` month first, and ``d MMM y`` makes
    ``sv_SE`` day first. Returns None with no locale, or if every format starts with the year, as
    in ``ja_JP``, or has no day or month.
    """
    if locale is None:
        return None
    for width in ("short", "medium", "long"):
        pattern = re.sub(r"'[^']*'", "", get_date_format(width, locale=locale).pattern)
        year, month, day = pattern.find("y"), re.search(r"[ML]", pattern), pattern.find("d")
        if month is None or day < 0 or 0 <= year < min(month.start(), day):
            continue
        return month.start() < day
    return None


def _convert(values: pd.Series, column: ColumnProfile) -> pd.Series:
    """Convert a column's values to the pandas dtype for ``column.value_type``; missing values stay missing."""
    match column.value_type:
        case ValueType.INTEGER:
            return _to_integers(values)
        case ValueType.DECIMAL:
            return _to_decimals(values)
        case ValueType.DATETIME:
            return _to_datetimes(values, column)
        case ValueType.TEXT:
            # Through object first, so a pandas string column's <NA> becomes NaN like every other missing value.
            text = values.astype(object)
            is_missing = text.isna()
            return text.astype(str).astype(object).where(~is_missing, np.nan)
        case ValueType.EMPTY:
            return pd.Series(np.nan, index=values.index, dtype=object)
        case _:
            raise ValueError(f"unknown value type {column.value_type!r}")


def _to_datetimes(values: pd.Series, column: ColumnProfile) -> pd.Series:
    """Parse a DATETIME column with its pattern, warning about values that don't match it."""
    if column.pattern is None:
        return values
    parsed = column.parse_datetimes(values)
    unparsed = int((parsed.isna() & values.notna()).sum())
    if unparsed:
        # Generated records are checked against the pattern, so this means a step wrote dates another way.
        logger.runtime.warning(
            f"{unparsed} values in DATETIME column {column.name!r} don't match its format and are left blank",
            extra={"column": column.name, "count": unparsed},
        )
    return parsed


def _to_integers(values: pd.Series) -> pd.Series:
    """Return ``values`` as ``Int64``, or ``UInt64`` for unsigned values beyond it, reading strings exactly.

    A value that isn't a 64-bit whole number, such as text, becomes missing, as DECIMAL and DATETIME
    columns blank values they can't read. Text inputs were checked at load, so such values come
    from generated or replaced records.
    """
    if pd.api.types.is_integer_dtype(values):
        if pd.api.types.is_unsigned_integer_dtype(values) and values.max() > INT64_MAX:
            # Such as uint64 hashes beyond the int64 range.
            return values.astype("UInt64")
        return values.astype("Int64")
    is_missing = values.isna()
    data = np.zeros(len(values), dtype=np.int64)
    present = values[~is_missing]
    is_float = pd.api.types.is_float_dtype(present)
    # Generated records arrive as Python values; a whole float such as 12.0 next to exact ints is read as an int.
    if (
        not np.all(np.mod(present.astype("float64"), 1) == 0)
        if is_float
        else any(isinstance(value, float) and not value.is_integer() for value in present)
    ):
        # Generated records can hold a fraction in an INTEGER column; keep the numbers rather than truncate them.
        logger.runtime.warning("Non-integer values in an INTEGER column; keeping them as decimals")
        return _to_decimals(values)
    if is_float:
        whole = present.astype("float64")
        if not ((whole >= INT64_MIN) & (whole < 2.0**63)).all():
            # Such as a generated 1e20, which a cast to int64 would silently wrap to a wrong number.
            logger.runtime.warning("Values in an INTEGER column don't fit in Int64; keeping them as decimals")
            return _to_decimals(values)
        data[~is_missing.to_numpy()] = whole.astype(np.int64).to_numpy()
    else:
        numbers = [_whole_number(value) for value in present]
        read = [number for number in numbers if number is not None]
        # Such as generated values of a uint64 input column, beyond the int64 range.
        unsigned = bool(read) and min(read) >= 0 and max(read) > INT64_MAX
        low, high = (0, UINT64_MAX) if unsigned else (INT64_MIN, INT64_MAX)
        fits = np.array([number is not None and low <= number <= high for number in numbers], dtype=bool)
        if not fits.all():
            logger.runtime.warning(
                f"{int((~fits).sum())} values in an INTEGER column aren't 64-bit whole numbers and are left blank"
            )
        positions = np.flatnonzero(~is_missing.to_numpy())
        is_missing = is_missing.to_numpy().copy()
        is_missing[positions[~fits]] = True
        data = np.zeros(len(values), dtype=np.uint64 if unsigned else np.int64)
        data[positions[fits]] = [number for number, fit in zip(numbers, fits, strict=True) if fit]
        return pd.Series(pd.arrays.IntegerArray(data, is_missing), index=values.index)
    return pd.Series(pd.arrays.IntegerArray(data, is_missing.to_numpy()), index=values.index)


def _whole_number(value: object) -> int | None:
    """Return ``value`` as an ``int``, or ``None`` if it isn't a whole number, such as text or a boolean."""
    if isinstance(value, bool | np.bool_):
        return None
    try:
        return int(value)  # ty: ignore[invalid-argument-type] -- anything else raises, and is not a number
    except (ValueError, TypeError, OverflowError):
        return None


def _to_decimals(values: pd.Series) -> pd.Series:
    """Return ``values`` as ``Float64``; values that aren't numbers become missing."""
    return pd.to_numeric(values, errors="coerce").astype("Float64")


def _write_numbers(values: pd.Series, column: ColumnProfile, locale: Locale | None) -> pd.Series:
    """Write an INTEGER or DECIMAL column as text with its pattern, as it was written in a text input.

    A pattern such as ``0.00`` or ``$#,##0.00`` is written by ``format_numbers`` with the locale's
    separators. A column with no pattern, a plain INTEGER column, is written with ``str``. A Parquet
    date or ``Decimal`` column ignores ``locale``: its text, such as ``12.50``, is Python's own, read
    with no locale, so it is written the same way.
    """
    if column.input_dtype in (_DATE_KIND, _DECIMAL_KIND):
        locale = None
    is_missing = values.isna()
    text = pd.Series(np.nan, index=values.index, dtype=object)
    present = values[~is_missing]
    if column.pattern is None:
        text[~is_missing] = [str(value) for value in present]
    else:
        text[~is_missing] = format_numbers(present, column.pattern, locale)
    return text


def _stats(values: pd.Series, value_type: ValueType, text: pd.Series | None = None) -> ColumnStats:
    """Count a converted column's values; spaces are counted in ``text``, the values as written, when given."""
    present = values.dropna()
    counts = present.value_counts()
    written = text if text is not None else present
    is_text = value_type in (ValueType.TEXT, ValueType.DATETIME) and len(written) > 0
    if is_text and pd.api.types.infer_dtype(written, skipna=True) != "string":
        written = written.astype(str)  # a typed datetime column's spaces are counted in its text
    mean_spaces = float(written.str.count(" ").mean()) if is_text else 0.0
    return ColumnStats(
        non_null_count=len(present),
        null_count=len(values) - len(present),
        unique_count=len(counts),
        singleton_count=int((counts == 1).sum()),
        mean_spaces=mean_spaces,
    )
