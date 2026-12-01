# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The dataset profile, and layer 1 of column classification: store each column's values without losing them.

Columns are classified once, at load, and every later step reads the saved ``DatasetProfile``
instead of guessing again. This module holds the profile and its first layer. Each
``ColumnProfile`` starts with what layer 1 decides: the column's ``Dtype``, its pattern and
counts of its values. Later layers add what the column means and how each step treats it.

Layer 1 decides the dtype from the text of the cells. A CSV is read with every cell as text
(``CsvSource.read_text``), and each column is converted on its own. The first rule that
matches wins:

- ``EMPTY``: no non-empty values.
- ``INTEGER``: every value is a whole number with no leading zero or ``+`` sign. Stored as pandas
  ``Int64``, so blanks stay blank and ``12345`` is never written back as ``12345.0``. A ZIP code
  such as ``02054`` fails and stays text.
- ``DECIMAL``: every value is a plain decimal number with at most 15 significant digits. Stored as
  pandas ``Float64``; the most decimal places any value has is saved as the column's pattern, such
  as ``0.00``, so only added trailing zeros can change on output.
- ``DATETIME``: one strftime format reads every value and prints it back exactly, and every value
  has the same UTC offset, or none. Stored as pandas ``datetime64``, with the format saved as the
  column's pattern. ``datetimes_to_text`` writes the values back exactly as they appeared, for the
  steps that read text: PII replacement, preflight, training and output. All-digit values such
  as ``20240115`` never match.
- ``TEXT``: anything else.

Input columns already stored as pandas ``category`` (Parquet files and SDK DataFrames) are
converted to their base type at load, and ``restore_input_dtypes`` turns them back on output.

Example:
    text = CsvSource.load("patients.csv").read_text()
    df, profile = read_columns(text, from_text=True)
    profile["zip"].dtype  # Dtype.TEXT, values such as "02054" kept as written
"""

from __future__ import annotations

import datetime
import decimal
import random
import re
import warnings
from collections.abc import Collection, Mapping
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.api import guess_datetime_format  # ty: ignore[unresolved-import] -- missing from pandas-stubs
from pydantic import BaseModel, Field

from ..config.replace_pii import EntityType
from ..errors import DataError
from ..observability import get_logger
from .actions.dates import strftime_extra

__all__ = [
    "DEFAULT_MISSING_TEXT",
    "ColumnStats",
    "ColumnProfile",
    "DatasetProfile",
    "Dtype",
    "MissingText",
    "apply_dtypes",
    "datetimes_to_text",
    "format_datetimes",
    "format_for_output",
    "missing_text_values",
    "read_columns",
    "restore_input_dtypes",
    "retype_replaced_columns",
    "strptime_pattern",
]

logger = get_logger(__name__)

MAX_DECIMAL_SIGNIFICANT_DIGITS = 15
"""Most significant digits a ``DECIMAL`` value may have; ``Float64`` holds 15 exactly."""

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

_INTEGER_RE = r"-?(?:0|[1-9][0-9]*)"
_DECIMAL_RE = r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?"
_NEGATIVE_ZERO_RE = r"-0+(?:\.0+)?"
_INT64_MIN, _INT64_MAX = np.iinfo(np.int64).min, np.iinfo(np.int64).max
# The strftime codes pandas puts in a guessed format for the day, month and year. They don't parse anything;
# reading where they sit in a guessed format tells day-first from month-first formats, and finds
# year-day-month guesses to drop.
_DAY_DIRECTIVES = ("%d",)
_MONTH_DIRECTIVES = ("%m", "%b", "%B")
_YEAR_DIRECTIVES = ("%Y", "%y")
# CLDR regions whose short date format puts the month before the day; every other region puts the
# day first. Used only to break a day-first versus month-first tie, as for 01/02/2024.
_MONTH_FIRST_REGIONS = frozenset({"US", "PH", "AS", "GU", "MP", "PR", "UM", "VI", "FM", "MH", "PW"})
_TEXT_DTYPES = ("object", "string", "str")
# ``input_dtype`` of an object column of Python dates or Decimals, as Parquet date and decimal columns read.
_DATE_KIND = "object[date]"
_DECIMAL_KIND = "object[decimal]"


class Dtype(StrEnum):
    """How a column's values are stored, decided by layer 1.

    Only a column PII replacement rewrites is read again, by ``retype_replaced_columns``.
    """

    TEXT = "text"
    """Anything else, such as codes, names and free text. Stored as Python strings."""

    INTEGER = "integer"
    """Whole numbers. Stored as pandas ``Int64``."""

    DECIMAL = "decimal"
    """Decimal numbers. Stored as pandas ``Float64``; the pattern says how they are written."""

    DATETIME = "datetime"
    """Dates or date-times that one strftime format reads and prints back exactly. Stored as pandas
    ``datetime64`` when read from text; ``datetimes_to_text`` writes them back with the pattern."""

    EMPTY = "empty"
    """Every value is missing."""


class ColumnStats(BaseModel):
    """Counts layer 1 takes of a column's values; later layers decide what they mean."""

    non_null_count: int = Field(description="Number of non-empty values.")
    null_count: int = Field(description="Number of missing values.")
    unique_count: int = Field(description="Number of distinct non-empty values.")
    singleton_count: int = Field(description="Number of distinct non-empty values that appear exactly once.")
    mean_spaces: float = Field(description="Average number of spaces per non-empty text value; 0 for numbers.")


class ColumnProfile(BaseModel):
    """One column's profile. Holds no data values, so it is safe to save in the workdir.

    Layer 1 fills in ``dtype``, ``pattern``, ``stats``, ``input_dtype`` and ``from_text``. The
    other fields have the shape the design gives them, but nothing fills or reads them yet: layer
    2 (``entity_type``) and layer 4 (``categorical``, ``replace``, ``evaluate_quality``) come in
    later PRs. Until then they keep their defaults.
    """

    name: str = Field(description="Column name.")
    dtype: Dtype = Field(
        description=(
            "How the column's values are stored. Set by layer 1; read again only when PII replacement rewrites "
            "the column."
        )
    )
    entity_type: EntityType = Field(
        default=EntityType.OTHER,
        description=(
            "What the column means, such as 'full_name', 'unique_identifier' or 'gender'; 'other' when no "
            "known meaning applies."
        ),
    )
    categorical: bool = Field(
        default=False,
        description=(
            "Whether generation and evaluation treat the column's values as labels. Set by layer 4 in a "
            "later PR; false until then."
        ),
    )
    replace: bool = Field(
        default=False,
        description="Whether PII replacement replaces the column. Set by layer 4 in a later PR; false until then.",
    )
    evaluate_quality: bool = Field(
        default=True,
        description=("Whether the quality metrics score the column. Set by layer 4 in a later PR; true until then."),
    )
    pattern: str | None = Field(
        default=None,
        description=(
            "How values are written: a strftime format for DATETIME, such as '%m/%d/%Y', and a number pattern "
            "for DECIMAL, such as '0.00' for two decimal places. None when the values carry their own format."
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
        description="Whether the dtype was decided from the text of the cells, rather than taken from the input.",
    )
    stats: ColumnStats = Field(description="Counts of the column's values.")

    @property
    def decimal_places(self) -> int | None:
        """Decimal places of a DECIMAL column's pattern, or None when no pattern was saved."""
        if self.dtype != Dtype.DECIMAL or self.pattern is None:
            return None
        _, _, decimals = self.pattern.partition(".")
        return len(decimals)

    def parse_datetimes(self, values: pd.Series) -> pd.Series:
        """Parse a DATETIME column's text with its pattern into pandas datetimes.

        Values that do not match the pattern become ``NaT``. A pattern that ends in ``%!z`` (an
        ISO 8601 offset such as ``+05:00`` or ``Z``) is read with ``%z``, which accepts both.
        Values that are already datetimes are returned as they are.

        Raises:
            ValueError: If the column is not DATETIME or has no pattern.
        """
        if self.dtype != Dtype.DATETIME or self.pattern is None:
            raise ValueError(f"column {self.name!r} is not a DATETIME column with a pattern")
        if pd.api.types.is_datetime64_any_dtype(values):
            return values
        with warnings.catch_warnings():
            # Mixed offsets, possible only in generated values, warn; they are read as UTC below.
            warnings.simplefilter("ignore", FutureWarning)
            parsed = pd.to_datetime(values, format=strptime_pattern(self.pattern), errors="coerce")
        if not pd.api.types.is_datetime64_any_dtype(parsed):
            parsed = pd.to_datetime(values, format=strptime_pattern(self.pattern), errors="coerce", utc=True)
            if self.utc_offset is not None:
                # The same moments, written with the input's offset, so one generated "Z" doesn't make every value UTC.
                parsed = parsed.dt.tz_convert(self.utc_offset)
        return parsed

    def format_datetimes(self, values: pd.Series) -> pd.Series:
        """Write the column's datetimes as text with its pattern; see ``format_datetimes``."""
        return format_datetimes(values, self.pattern)


def format_datetimes(values: pd.Series, pattern: str | None) -> pd.Series:
    """Write datetimes as text with ``pattern``, a DATETIME column's format; missing values stay missing.

    Text values, such as those of a column with no pattern, are returned as they are.
    """
    if pattern is None or not pd.api.types.is_datetime64_any_dtype(values):
        return values
    is_missing = values.isna()
    text = pd.Series(np.nan, index=values.index, dtype=object)
    text[~is_missing] = [strftime_extra(value.to_pydatetime(), pattern) for value in values[~is_missing]]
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
    """Every column's profile, in input order. Layer 1 fills it in; later layers add their decisions."""

    columns: list[ColumnProfile] = Field(description="One entry per input column, in input order.")
    missing_text: MissingText = Field(
        default_factory=MissingText,
        description=(
            "Cell texts that counted as missing in a CSV input; generated records' cells with these texts count "
            "as missing too. Empty for DataFrame and Parquet inputs."
        ),
    )

    def __getitem__(self, name: str) -> ColumnProfile:
        for column in self.columns:
            if column.name == name:
                return column
        raise KeyError(name)

    def __contains__(self, name: object) -> bool:
        return any(column.name == name for column in self.columns)

    def get(self, name: str) -> ColumnProfile | None:
        """Return the named column's profile, or None when the dataset has no such column."""
        return next((column for column in self.columns if column.name == name), None)

    def save(self, path: Path) -> None:
        """Write the profile to ``path`` as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> DatasetProfile:
        """Read a profile written by ``save``."""
        return cls.model_validate_json(path.read_text())


def missing_text_values(
    na_values: object = None,
    keep_default_na: bool = True,
) -> MissingText:
    """Return the cell texts that count as missing, as ``pd.read_csv`` would treat them.

    The empty string always counts. Strings such as ``N/A``, ``None`` and ``nan`` count too
    unless ``keep_default_na`` is false, as in pandas. A list or set of ``na_values`` adds to
    them in every column, and a mapping such as ``{"age": ["-999"]}`` adds to them in the
    columns it names.

    Args:
        na_values: The ``na_values`` option a user passed to ``pd.read_csv``.
        keep_default_na: The ``keep_default_na`` option a user passed to ``pd.read_csv``.
    """
    missing = set(DEFAULT_MISSING_TEXT) if keep_default_na else set()
    missing.add("")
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
    """Return one ``na_values`` entry, a string or a collection of values, as a set of texts."""
    if isinstance(values, str) or not isinstance(values, Collection):
        return {str(values)}
    return {str(value) for value in values}


def read_columns(
    df: pd.DataFrame,
    *,
    from_text: bool,
    locale: str | None = None,
    missing_values: MissingText | None = None,
) -> tuple[pd.DataFrame, DatasetProfile]:
    """Give every column of ``df`` a dtype and convert it, one column at a time.

    Args:
        df: The input. With ``from_text`` true, every cell must be the string written in the
            file, as ``CsvSource.read_text`` returns. Otherwise it is a DataFrame or Parquet input,
            whose numeric, boolean and datetime columns keep their own types; only its text
            columns are read with the text rules.
        from_text: Whether ``df`` holds the raw text of a CSV.
        locale: The dataset's locale, such as ``"en_US"``. Decides whether ``01/02/2024`` is
            day first or month first; with no locale, such a column stays TEXT.
        missing_values: Cell texts that count as missing in a text input, saved in the profile.
            Defaults to ``missing_text_values()``.

    Returns:
        The converted DataFrame, with the same columns and index as ``df``, and the dataset profile.
        ``df`` itself is not changed.

    Raises:
        DataError: If two columns have the same name.
    """
    if duplicates := sorted({str(name) for name in df.columns[df.columns.duplicated()]}):
        raise DataError(f"Column names must be unique; these appear more than once: {', '.join(duplicates)}")
    missing = missing_values if missing_values is not None else missing_text_values()
    converted: dict[str, pd.Series] = {}
    types: list[ColumnProfile] = []
    for name in df.columns:
        series = df[name]
        if from_text:
            values, column = _read_text_column(
                series, name=str(name), missing=missing.for_column(str(name)), locale=locale
            )
        else:
            values, column = _read_typed_column(series, name=str(name), locale=locale)
        converted[name] = values
        types.append(column)
    result = pd.DataFrame(converted, index=df.index)
    return result, DatasetProfile(columns=types, missing_text=missing if from_text else MissingText())


def apply_dtypes(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """Convert each column of ``df`` to the dtype layer 1 gave it, such as for generated records.

    INTEGER columns become ``Int64`` and DECIMAL columns ``Float64``; a whole-number column read
    back as floats, such as ``12345.0``, becomes ``12345``. DATETIME columns read from text are
    parsed with their pattern into ``datetime64``; a value that doesn't match becomes ``NaT``.
    TEXT columns hold strings. In a column read from a CSV, a cell with a text the input counted
    as missing, such as ``""`` or ``"N/A"``, becomes missing. Columns layer 1 did not see, and
    non-numeric columns whose input types were kept, such as booleans and datetimes, are left as
    they are.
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


def retype_replaced_columns(
    df: pd.DataFrame,
    profile: DatasetProfile,
    replaced: Collection[str],
    *,
    locale: str | None = None,
) -> tuple[pd.DataFrame, DatasetProfile]:
    """Convert PII-replaced records to layer 1 dtypes, re-reading the columns replacement rewrote.

    Replacement can write a column's values another way than the input did, such as ``PT-456503``
    in an INTEGER column or dates in another format. Each column in ``replaced`` is read again
    with the text rules, and its profile takes the dtype and pattern of its new values, which are
    what the model learns and generates. Its counts still describe the input. Every other column
    is converted as ``apply_dtypes`` does.

    Args:
        df: The records PII replacement returned, with dates as text.
        profile: The dataset profile layer 1 made from the input.
        replaced: Names of the columns replacement changed.
        locale: The dataset's locale, as for ``read_columns``.

    Returns:
        The converted records and the profile with the replaced columns' new dtypes and patterns.
    """
    result = apply_dtypes(df.drop(columns=[name for name in replaced if name in df.columns]), profile)
    columns: list[ColumnProfile] = []
    for column in profile.columns:
        if column.name in replaced and column.name in df.columns:
            values = df[column.name]
            text = values.where(values.isna(), values.astype(str))
            converted, reread = _read_text_column(text, name=column.name, missing=frozenset(), locale=locale)
            if (reread.dtype, reread.pattern) != (column.dtype, column.pattern):
                logger.user.info(
                    f"PII replacement changed how column {column.name!r} is written; reading it as "
                    f"{reread.dtype.value} instead of {column.dtype.value}",
                    extra={"column": column.name, "dtype": reread.dtype.value, "pattern": reread.pattern},
                )
            result[column.name] = converted
            column = column.model_copy(
                update={"dtype": reread.dtype, "pattern": reread.pattern, "utc_offset": reread.utc_offset}
            )
        columns.append(column)
    return result[list(df.columns)], profile.model_copy(update={"columns": columns})


def _needs_conversion(values: pd.Series, column: ColumnProfile) -> bool:
    """Return whether ``apply_dtypes`` converts a column.

    Columns read from text always are. A numeric column whose type came from a DataFrame input is
    converted only when its values lost that type, as generated whole numbers read back as floats.
    """
    if column.from_text:
        return True
    if column.dtype == Dtype.INTEGER:
        return not pd.api.types.is_integer_dtype(values)
    if column.dtype == Dtype.DECIMAL:
        return not pd.api.types.is_float_dtype(values)
    return False


def format_for_output(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """Write DECIMAL and DATETIME columns with their patterns, for a text output such as CSV.

    ``12.5`` in a column whose pattern is ``0.00`` is written ``"12.50"``, and a datetime in a
    column whose pattern is ``%m/%d/%Y`` is written ``"01/15/2024"``. Other columns are returned
    unchanged: INTEGER columns are ``Int64`` and print with no ``.0``, and TEXT columns hold the
    text written in the input.
    """
    result = datetimes_to_text(df, profile)
    for name in df.columns:
        column = profile.get(str(name))
        if column is not None and column.decimal_places is not None:
            result[name] = _format_decimals(df[name], column.decimal_places)
    return result


def datetimes_to_text(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """Return ``df`` with every DATETIME column written as text with its pattern.

    Layer 1 stores DATETIME columns as ``datetime64``, but PII replacement, preflight, training and
    the output read dates as text, and pandas would otherwise write them as ``2024-01-15 00:00:00``,
    or as milliseconds since 1970 in JSON. Layer 1 checked that the pattern prints every input
    value back exactly, so the text is what the input held. Other columns, and datetime columns
    of a DataFrame input that have no pattern, are returned as they are.
    """
    result = df.copy(deep=False)
    for name in df.columns:
        column = profile.get(str(name))
        if column is not None and column.dtype == Dtype.DATETIME:
            result[name] = column.format_datetimes(df[name])
    return result


def restore_input_dtypes(df: pd.DataFrame, profile: DatasetProfile) -> pd.DataFrame:
    """Turn each column back into the pandas dtype it had in a DataFrame or Parquet input.

    A ``category`` input column becomes ``category`` again, with its categories taken from the
    values in ``df``, so a value the input lacked is kept rather than turned into a blank. A text
    input column that layer 1 read as numbers is written back as text with its pattern. Other
    columns get their input dtype back when it holds every value, so an ``int64`` column with a
    blank stays ``Int64``. CSV inputs have no input dtypes, so their columns are returned unchanged.
    """
    result = df.copy(deep=False)
    for name in df.columns:
        column = profile.get(str(name))
        if column is not None and column.input_dtype is not None:
            result[name] = _restore_input_dtype(df[name], column, column.input_dtype)
    return result


def _restore_input_dtype(series: pd.Series, column: ColumnProfile, input_dtype: str) -> pd.Series:
    """Return one column in its input dtype, or as it is when that dtype can't hold its values."""
    if column.from_text and column.dtype in (Dtype.INTEGER, Dtype.DECIMAL):
        series = _numbers_to_text(series, column)
    elif column.from_text and column.dtype == Dtype.DATETIME:
        series = column.format_datetimes(series)
    if input_dtype == "category":
        return series.astype("category")
    if input_dtype in (_DATE_KIND, _DECIMAL_KIND):
        return _to_object_kind(series, input_dtype)
    if str(series.dtype) == input_dtype or (input_dtype in _TEXT_DTYPES and column.from_text):
        return series.astype("string") if input_dtype == "string" else series
    if series.isna().any() and not pd.api.types.is_float_dtype(input_dtype):
        # Casting would turn blanks into False or fail, as for bool and int64 inputs.
        return series
    try:
        target = pd.api.types.pandas_dtype(input_dtype)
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


def strptime_pattern(pattern: str) -> str:
    """Return a strftime pattern that ``strptime`` and ``pd.to_datetime`` accept.

    ``strftime_extra``'s ``%!z`` (an ISO 8601 offset written ``+05:00`` or ``Z``) becomes ``%z``,
    which reads both forms.
    """
    return pattern.replace("%!z", "%z")


def _read_text_column(
    text: pd.Series,
    *,
    name: str,
    missing: frozenset[str],
    locale: str | None,
) -> tuple[pd.Series, ColumnProfile]:
    """Apply the text rules to one column whose cells are all strings."""
    is_missing = text.isin(list(missing)) | text.isna()
    present = text[~is_missing].astype(str)
    dtype, pattern = _classify_text(present, locale=locale)
    column = ColumnProfile(name=name, dtype=dtype, pattern=pattern, stats=_empty_stats())
    values = _convert(text.where(~is_missing), column)
    if isinstance(getattr(values.dtype, "tz", None), datetime.tzinfo):
        # Layer 1 keeps a column with mixed offsets as TEXT, so a DATETIME column has one offset.
        column.utc_offset = values.dropna().iloc[0].strftime("%:z")
    return values, column.model_copy(update={"stats": _stats(values, column.dtype, text=present)})


def _read_typed_column(series: pd.Series, *, name: str, locale: str | None) -> tuple[pd.Series, ColumnProfile]:
    """Classify one column of a DataFrame or Parquet input, keeping non-text columns' own types."""
    input_dtype = str(series.dtype)
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = _from_category(series)
    if series.notna().sum() == 0:
        dtype, from_text = Dtype.EMPTY, False
    elif pd.api.types.is_bool_dtype(series) or pd.api.types.infer_dtype(series, skipna=True) == "boolean":
        # Booleans with blanks are an object column; they are kept as booleans, as in a bool column.
        dtype, from_text = Dtype.TEXT, False
        if series.dtype == object:
            series = series.where(series.notna(), np.nan)
    elif pd.api.types.is_integer_dtype(series):
        dtype, from_text = Dtype.INTEGER, False
    elif pd.api.types.is_float_dtype(series):
        dtype, from_text = Dtype.DECIMAL, False
    elif pd.api.types.is_datetime64_any_dtype(series):
        dtype, from_text = Dtype.DATETIME, False
    elif _holds_only_strings(series):
        values, column = _read_text_column(series, name=name, missing=frozenset(), locale=locale)
        return values, column.model_copy(update={"input_dtype": input_dtype})
    elif (kind := _object_kind(series)) is not None:
        # Parquet date and decimal columns read as Python dates and Decimals. Their text, such as
        # "2024-01-15" and "12.50", is read with the text rules; output turns it back into the same kind.
        text = series.map(str, na_action="ignore")
        values, column = _read_text_column(text, name=name, missing=frozenset(), locale=locale)
        return values, column.model_copy(update={"input_dtype": kind})
    else:
        # Mixed values, such as numbers next to strings, are kept as text so every column has one type.
        values = series.where(series.isna(), series.astype(str))
        column = ColumnProfile(
            name=name, dtype=Dtype.TEXT, input_dtype=input_dtype, from_text=False, stats=_empty_stats()
        )
        return values, column.model_copy(update={"stats": _stats(values, Dtype.TEXT)})
    column = ColumnProfile(name=name, dtype=dtype, input_dtype=input_dtype, from_text=from_text, stats=_empty_stats())
    return series, column.model_copy(update={"stats": _stats(series, dtype)})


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


def _holds_only_strings(series: pd.Series) -> bool:
    """Return whether every non-missing value of an object or string column is a ``str``."""
    if str(series.dtype) not in _TEXT_DTYPES and not pd.api.types.is_string_dtype(series):
        return False
    return all(isinstance(value, str) for value in series.dropna().unique())


def _classify_text(present: pd.Series, *, locale: str | None) -> tuple[Dtype, str | None]:
    """Return the first dtype whose rule every non-missing value meets, and the column's pattern."""
    if present.empty:
        return Dtype.EMPTY, None
    distinct = pd.Series(present.unique(), dtype=object)
    # A probe of the first distinct values rejects most non-number columns, such as names, without a full scan.
    probe = distinct.iloc[:RULE_PROBE_SIZE]
    if _is_integer_text(probe) and _is_integer_text(distinct):
        return Dtype.INTEGER, None
    if _decimal_places(probe) is not None and (places := _decimal_places(distinct)) is not None:
        return Dtype.DECIMAL, "0" if places == 0 else "0." + "0" * places
    if (date_format := _datetime_format(distinct, locale=locale)) is not None:
        return Dtype.DATETIME, date_format
    return Dtype.TEXT, None


def _is_integer_text(distinct: pd.Series) -> bool:
    """Return whether every value is a whole number that ``Int64`` holds and prints back exactly."""
    if not distinct.str.fullmatch(_INTEGER_RE).all() or distinct.str.fullmatch(_NEGATIVE_ZERO_RE).any():
        return False
    # Values longer than 18 digits may not fit in int64, so they are checked exactly.
    long_values = distinct[distinct.str.len() > 18]
    return all(_INT64_MIN <= int(value) <= _INT64_MAX for value in long_values)


def _decimal_places(distinct: pd.Series) -> int | None:
    """Return the most decimal places of a column of plain decimals, or None if any value is not one.

    A value fails if it has a ``+`` sign, an exponent, an extra leading zero, more than 15
    significant digits, or if writing it back with the column's decimal places changes more
    than its trailing zeros.
    """
    if not distinct.str.fullmatch(_DECIMAL_RE).all() or distinct.str.fullmatch(_NEGATIVE_ZERO_RE).any():
        return None
    digits = distinct.str.replace(r"[-.]", "", regex=True).str.lstrip("0")
    if (digits.str.len() > MAX_DECIMAL_SIGNIFICANT_DIGITS).any():
        return None
    places = distinct.str.partition(".")[2].str.len()
    most = int(places.max())
    padded = [_pad_decimals(value, most) for value in distinct]
    written = [f"{float(value):.{most}f}" for value in distinct]
    return most if padded == written else None


def _pad_decimals(value: str, places: int) -> str:
    """Return ``value`` with trailing zeros added up to ``places`` decimal places."""
    if places == 0:
        return value
    whole, _, decimals = value.partition(".")
    return f"{whole}.{decimals.ljust(places, '0')}"


def _datetime_format(distinct: pd.Series, *, locale: str | None) -> str | None:
    """Return the one strftime format that reads and prints back every value exactly, or None.

    Candidate formats come from ``guess_datetime_format`` on a sample of values, with and without
    ``dayfirst``; only formats every sampled value allows are kept. Each must then round trip the
    whole column. If a day-first and a month-first format both pass, ``locale`` picks one, and with
    no locale the column stays TEXT.
    """
    candidates = _candidate_formats(_sample(distinct))
    # Checked after the sample, so a column no format fits, such as names, skips this full scan.
    if not candidates or distinct.str.fullmatch(r"[0-9]+").any():
        # All-digit values such as 20240115 can't be told from IDs.
        return None
    passing = [fmt for fmt in candidates if _round_trips(distinct, fmt)]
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
    """Return the date formats that every sampled value allows, in a stable order."""
    common: set[str] | None = None
    with warnings.catch_warnings():
        # pandas warns when dayfirst disagrees with the format it guessed.
        warnings.simplefilter("ignore", UserWarning)
        for value in sample:
            guesses = {guess_datetime_format(value), guess_datetime_format(value, dayfirst=True)} - {None}
            formats: set[str] = set()
            for fmt in guesses:
                formats.update(_format_variants(fmt))
            common = formats if common is None else common & formats
            if not common:
                return []
    return sorted(fmt for fmt in common or () if not _is_year_day_month(fmt))


def _format_variants(fmt: str) -> list[str]:
    """Return ``fmt`` and, if it ends in ``%z``, its ``%!z`` form, which writes offsets as ``+05:00`` or ``Z``."""
    return [fmt, fmt[:-2] + "%!z"] if fmt.endswith("%z") else [fmt]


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
    swapped = first.replace("%d", "\0").replace("%m", "%d").replace("\0", "%m")
    return swapped == second


def _pick_by_locale(first: str, second: str, locale: str | None) -> str | None:
    """Pick the day-first or month-first format the locale writes, or None with no usable locale."""
    region = _locale_region(locale)
    if region is None:
        return None
    month_first = region in _MONTH_FIRST_REGIONS
    for fmt in (first, second):
        if (fmt.find("%m") < fmt.find("%d")) == month_first:
            return fmt
    return None


def _locale_region(locale: str | None) -> str | None:
    """Return the region of a locale such as ``en_US`` or ``de-DE.UTF-8``, or None if it names none."""
    if not locale:
        return None
    parts = re.split(r"[_\-.@]", locale)
    region = parts[1] if len(parts) > 1 else ""
    return region.upper() if len(region) == 2 and region.isalpha() else None


def _convert(values: pd.Series, column: ColumnProfile) -> pd.Series:
    """Convert a column's values to the pandas dtype for ``column.dtype``; missing values stay missing."""
    match column.dtype:
        case Dtype.INTEGER:
            return _to_integers(values)
        case Dtype.DECIMAL:
            return pd.to_numeric(values, errors="coerce").astype("Float64")
        case Dtype.DATETIME:
            return _to_datetimes(values, column)
        case Dtype.TEXT:
            # Through object first, so a pandas string column's <NA> becomes NaN like every other missing value.
            text = values.astype(object)
            is_missing = text.isna()
            return text.astype(str).astype(object).where(~is_missing, np.nan)
        case Dtype.EMPTY:
            return pd.Series(np.nan, index=values.index, dtype=object)
        case _:
            raise ValueError(f"unknown dtype {column.dtype!r}")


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
    """Return ``values`` as ``Int64``, reading strings exactly so IDs beyond 2**53 keep every digit."""
    if pd.api.types.is_integer_dtype(values):
        return values.astype("Int64")
    is_missing = values.isna()
    data = np.zeros(len(values), dtype=np.int64)
    present = values[~is_missing]
    if pd.api.types.is_float_dtype(present):
        whole = present.astype("float64")
        if not np.all(np.mod(whole, 1) == 0):
            # Generated records can hold a fraction in an INTEGER column; keep the numbers rather than truncate them.
            logger.runtime.warning("Non-integer values in an INTEGER column; keeping them as decimals")
            return pd.to_numeric(values, errors="coerce").astype("Float64")
        data[~is_missing.to_numpy()] = whole.astype(np.int64).to_numpy()
    else:
        try:
            data[~is_missing.to_numpy()] = [int(value) for value in present]
        except (ValueError, TypeError, OverflowError):
            # Only generated records stored as text after a Parquet error get here, such as "13.0"; keep them.
            logger.runtime.warning("Values in an INTEGER column aren't 64-bit whole numbers; keeping them as written")
            return values
    return pd.Series(pd.arrays.IntegerArray(data, is_missing.to_numpy()), index=values.index)


def _format_decimals(values: pd.Series, places: int) -> pd.Series:
    """Return a numeric column as text with exactly ``places`` decimal places; missing values stay missing."""
    is_missing = values.isna()
    text = pd.Series(np.nan, index=values.index, dtype=object)
    text[~is_missing] = [f"{float(value):.{places}f}" for value in values[~is_missing]]
    return text


def _numbers_to_text(values: pd.Series, column: ColumnProfile) -> pd.Series:
    """Write an INTEGER or DECIMAL column as text, as it was written in a text input."""
    if column.decimal_places is not None:
        return _format_decimals(values, column.decimal_places)
    is_missing = values.isna()
    text = pd.Series(np.nan, index=values.index, dtype=object)
    text[~is_missing] = [str(value) for value in values[~is_missing]]
    return text


def _stats(values: pd.Series, dtype: Dtype, text: pd.Series | None = None) -> ColumnStats:
    """Count a converted column's values; spaces are counted in ``text``, the values as written, when given."""
    present = values.dropna()
    counts = present.value_counts()
    written = text if text is not None else present
    is_text = dtype in (Dtype.TEXT, Dtype.DATETIME) and len(written) > 0
    if is_text and pd.api.types.infer_dtype(written, skipna=True) != "string":
        written = written.astype(str)  # booleans kept from a DataFrame input are labeled TEXT
    mean_spaces = float(written.str.count(" ").mean()) if is_text else 0.0
    return ColumnStats(
        non_null_count=len(present),
        null_count=len(values) - len(present),
        unique_count=len(counts),
        singleton_count=int((counts == 1).sum()),
        mean_spaces=mean_spaces,
    )


def _empty_stats() -> ColumnStats:
    """Placeholder stats for a column whose values are not converted yet."""
    return ColumnStats(non_null_count=0, null_count=0, unique_count=0, singleton_count=0, mean_spaces=0.0)
