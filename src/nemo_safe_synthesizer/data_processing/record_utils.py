# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Utilities for extracting, validating, and converting JSONL records.

Provides regex-based JSONL extraction, JSON-schema validation (including
time-series interval checks), DataFrame normalization, and JSONL serialization.
"""

from __future__ import annotations

import calendar
import json
import math
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from datetime import time as time_of_day
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import jsonschema
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..observability import get_logger
from .actions.dates import pattern_has_date, strptime_pattern
from .records.json_types import JsonSchema, JsonValue, is_json_object

if TYPE_CHECKING:
    from datasets import Dataset

RECORD_REGEX_PATTERN = r"{.+?}(?:\r?\n|$)"
RECORD_REGEX_PATTERN_LOOKAHEAD = r"{.+?}(?=\r?\n|$)"

logger = get_logger()

_INT64_MIN, _UINT64_MAX = -(2**63), 2**64 - 1
# A day inside pandas' datetime range (1677-09-21 to 2262-04-11), so an offset can't push a value past it.
_DATETIME_MIN = datetime(1677, 9, 22)
_DATETIME_MAX = datetime(2262, 4, 10)
# Errors pyarrow raises for a column it can't store as it is: mixed types, text that isn't valid UTF-8,
# and integers beyond 64 bits.
_PARQUET_ERRORS = (pa.ArrowException, UnicodeError, OverflowError)

_TIME_ONLY_DATE = date(1900, 1, 1)

# A two-digit year (``%y``) reads 00 to 68 as 2000 to 2068 and 69 to 99 as 1969 to 1999, as Python
# does, so a column written with one holds only dates in these years.
TWO_DIGIT_YEARS = (datetime(1969, 1, 1), datetime(2069, 1, 1))
TWO_DIGIT_YEAR_RULE = "two-digit years read 00 to 68 as 2000 to 2068 and 69 to 99 as 1969 to 1999"


def has_two_digit_year(pattern: str | None) -> bool:
    """Return whether ``pattern`` writes the year with two digits (``%y``), as in ``%d.%m.%y``."""
    return pattern is not None and "%y" in pattern and "%Y" not in pattern


"""The placeholder date ``strptime`` gives a value written with a time-only pattern."""

DATETIME_BOUNDS_KEY = "x-nss-datetime-bounds"
"""Key of the validation schema that maps DATETIME columns to their earliest and latest allowed dates.

Each entry is ``[min_value, max_value]`` from ``data.columns``, written in the column's pattern, or
``None`` for no bound. JSON Schema ignores unknown keywords.
"""

DATETIME_PATTERNS_KEY = "x-nss-datetime-patterns"
"""Key of the validation schema that maps DATETIME columns to their strftime patterns.

JSON Schema ignores unknown keywords, so the key affects only ``extract_and_validate_records``.
It is added to the processor's copy of the schema, never to the one sent to structured generation.
"""

RecordDict = dict[str, Any]
RecordMapping = Mapping[str, Any]
RawRecordMapping = Mapping[Any, Any]


@dataclass
class ParsedRecord:
    """A single record extracted from an LLM completion.

    Validity is tracked by the invariant that exactly one of ``parsed``
    and ``error`` is non-``None``: a valid record has ``parsed`` set and
    ``error`` as ``None``, an invalid record has ``error`` set and
    ``parsed`` as ``None``.
    [`is_valid`][nemo_safe_synthesizer.data_processing.record_utils.ParsedRecord.is_valid]
    is the canonical accessor.

    ``text`` and ``token_count`` are captured at extraction time and
    remain invariant even if the record is reclassified later (e.g. by
    group-level checks or data-fidelity filters) via
    [`invalidate`][nemo_safe_synthesizer.data_processing.record_utils.ParsedRecord.invalidate].
    """

    text: str
    """Original regex-matched JSON string (invariant under reclassification)."""

    parsed: RecordDict | None = None
    """Parsed dict when validation succeeded, ``None`` when invalid."""

    error: tuple[str, str] | None = None
    """``(detailed_msg, validator)`` when invalid, ``None`` when valid."""

    token_count: int = 0
    """Number of tokens in ``text``; 0 when no tokenizer was provided."""

    @property
    def is_valid(self) -> bool:
        """Return ``True`` when this record passed validation."""
        return self.error is None

    def invalidate(self, error: tuple[str, str]) -> None:
        """Reclassify this record as invalid.

        ``text`` and ``token_count`` are kept intact; ``parsed`` is
        cleared so downstream consumers don't accidentally use a stale
        dict.

        Args:
            error: ``(detailed_msg, validator)`` tuple describing the
                reason for invalidation.
        """
        self.error = error
        self.parsed = None


@dataclass
class ParsedResponse:
    """Parsed result of a single LLM prompt response.

    Holds a flat list of
    [`ParsedRecord`][nemo_safe_synthesizer.data_processing.record_utils.ParsedRecord]
    objects (in input order) plus aggregated tokenization timing.
    ``valid_records`` / ``invalid_records`` / ``errors`` are convenience
    views that project the record list into the shapes expected by
    downstream aggregation code (parsed dicts, original text,
    ``(msg, validator)`` tuples respectively).
    """

    records: list[ParsedRecord] = field(default_factory=list)
    """Per-record extraction + validation outcomes, in input order."""

    tokenization_time_sec: float = 0.0
    """Wall-clock seconds spent tokenizing records in this response."""

    prompt_number: int | None = None
    """Index of the prompt within the batch (set by the processor call)."""

    @property
    def valid_records(self) -> list[RecordDict]:
        """Parsed dicts for records that passed validation."""
        return [r.parsed for r in self.records if r.is_valid and r.parsed is not None]

    @property
    def invalid_records(self) -> list[str]:
        """Original text for records that failed validation."""
        return [r.text for r in self.records if not r.is_valid]

    @property
    def errors(self) -> list[tuple[str, str]]:
        """``(detailed_msg, validator)`` tuples for each invalid record."""
        return [r.error for r in self.records if r.error is not None]


def is_safe_for_float_conversion(value: JsonValue) -> bool:
    """Check if a value can be safely converted to float64 without overflow.

    Only ``int`` values can cause overflow; all other types are considered safe.

    Args:
        value: The value to check.

    Returns:
        True if the value can be safely converted to float64, False otherwise.
    """
    # not considering Decimal because the input of this validation
    # is coming from converting a jsonl string to JSON object.
    # JSON object only supports int or float for numeric numbers

    # only int could have overflow error
    if isinstance(value, int):
        try:
            float(value)
            return True
        except (OverflowError, ValueError):
            return False
    return True


def check_record_for_large_numbers(record: RecordMapping) -> str | None:
    """Check if a record contains any numbers that would cause float64 or int64 overflow.

    Args:
        record: Dictionary of field names to values.

    Returns:
        An error message describing the first unsafe value found,
        or None if all values are safe.
    """
    for key, value in record.items():
        if not is_safe_for_float_conversion(value):
            # If a column contains a value that is too large to convert to float64,
            # then the entire record is invalid
            return f"Value {value} in field '{key}' is too large to convert to float64"
        if isinstance(value, int) and not isinstance(value, bool) and not _INT64_MIN <= value <= _UINT64_MAX:
            # pandas and Parquet can't store it; the message leaves out the value, so logs carry no data. The
            # unsigned range is allowed for uint64 input columns, such as hashes.
            return f"An integer in field '{key}' is too large to store as a 64-bit integer"

    return None


def check_if_records_are_ordered(records: Sequence[RecordMapping], order_by: str) -> bool:
    """Check if the records are in ascending order based on the given `order_by` column.

    Args:
        records: List of of JSONL records.
        order_by: Column to check for ordering.

    Returns:
        True if the records are ordered by the given column, otherwise False.
    """
    order_by_values = [rec[order_by] for rec in records]
    sorted_values = sorted([rec[order_by] for rec in records])
    return order_by_values == sorted_values


def normalize_record_keys(record: RawRecordMapping) -> RecordDict:
    """Return a record with string keys, matching JSON object semantics."""
    return {str(key): value for key, value in record.items()}


def extract_records_from_jsonl_string(jsonl_string: str) -> list[str]:
    """Extract and return tabular records from the given JSONL string."""
    return re.findall(RECORD_REGEX_PATTERN_LOOKAHEAD, jsonl_string)


def extract_groups_from_jsonl_string(jsonl_string: str, bos: str, eos: str) -> list[str]:
    """Extract groups of records from the given JSONL string.

    This function assumes that the complete group of records
    is enclosed by the given beginning-of-sequence (bos) and
    end-of-sequence (eos) tokens.

    Args:
        jsonl_string: Single JSONL string containing grouped tabular records.
        bos: Beginning-of-sequence token used to identify the start of a group.
        eos: End-of-sequence token used to identify the end of a group.

    Returns:
        Substrings matching complete bos/eos-delimited record groups.
    """
    bos_re = re.escape(rf"{bos}")
    eos_re = re.escape(rf"{eos}")
    return re.findall(rf"{bos_re}\s?(?:{RECORD_REGEX_PATTERN}\s?)+\s?{eos_re}", jsonl_string)


def timed_encode(
    encode: Callable[[str], list[int]] | None,
) -> Callable[[str], tuple[int, float]]:
    """Wrap an encode callable with timing, or return a no-op.

    Returns a function ``timed(text)`` that returns ``(n_tokens,
    elapsed_seconds)``.  When *encode* is ``None`` the returned
    function always returns ``(0, 0.0)``.
    """
    if encode is None:

        def _noop(_text: str) -> tuple[int, float]:
            return 0, 0.0

        return _noop

    def _timed(text: str) -> tuple[int, float]:
        t0 = time.monotonic()
        n = len(encode(text))
        return n, time.monotonic() - t0

    return _timed


def extract_and_validate_records(
    jsonl_string: str,
    schema: JsonSchema,
    encode: Callable[[str], list[int]] | None = None,
) -> ParsedResponse:
    """Extract and validate records from the given JSONL string.

    Each regex-matched JSON string is tokenized (when *encode* is
    provided) before validation so that exact token counts are
    available for every record regardless of later reclassification.

    Args:
        jsonl_string: Single JSONL string containing tabular records.
        schema: JSON schema as a dictionary.
        encode: Optional tokenizer encode callable.  When provided,
            each matched record string is tokenized and its token count
            is stored on the corresponding
            [`ParsedRecord`][nemo_safe_synthesizer.data_processing.record_utils.ParsedRecord].

    Returns:
        A
        [`ParsedResponse`][nemo_safe_synthesizer.data_processing.record_utils.ParsedResponse]
        whose ``records`` list is in input order, with ``parsed`` set
        for valid records and ``error`` set for invalid ones.
    """
    records: list[ParsedRecord] = []
    tokenization_time = 0.0
    timed = timed_encode(encode)

    for matched_json in extract_records_from_jsonl_string(jsonl_string):
        n_tokens, dt = timed(matched_json)
        tokenization_time += dt

        parsed, error = _parse_and_validate_json(matched_json, schema)
        records.append(ParsedRecord(text=matched_json, parsed=parsed, error=error, token_count=n_tokens))

    return ParsedResponse(records=records, tokenization_time_sec=tokenization_time)


def _parse_timestamp_to_seconds(value: object, time_format: str) -> int:
    """Convert a timestamp value to seconds based on the specified format.

    Args:
        value: The timestamp value (can be string, int, or float depending on format).
        time_format: The format of the timestamp. Special value "elapsed_seconds" means
                     the value is already in seconds. Otherwise, it's a strptime format string.

    Returns:
        The timestamp converted to seconds (either elapsed seconds or epoch seconds).

    Raises:
        ValueError: If the timestamp cannot be parsed with the given format.
    """
    if time_format == "elapsed_seconds":
        # Value is already in seconds (int for now and float for future)
        return int(float(str(value)))

    # The column's pattern may write a month with no leading zero (%-m); its padded form reads either.
    time_format = strptime_pattern(time_format)
    dt = datetime.strptime(str(value), time_format)

    # If the format includes date components, return epoch seconds.
    # Otherwise, return seconds since midnight (for time-only formats).
    if pattern_has_date(time_format):
        # Honor timezone if present; otherwise treat naive datetime as UTC.
        if dt.tzinfo is not None:
            return int(dt.timestamp())
        return calendar.timegm(dt.timetuple())
    return dt.hour * 3600 + dt.minute * 60 + dt.second


def _check_datetime_patterns(record: RecordMapping, patterns: object, bounds: object = None) -> tuple[str, str] | None:
    """Return an error if a DATETIME value doesn't parse with its column's pattern, such as February 30.

    ``patterns`` maps column names to strftime patterns, as ``create_processor`` stores them in the
    validation schema under ``DATETIME_PATTERNS_KEY``. The message names the column and pattern but
    not the value, so logs carry no data.

    ``bounds`` maps column names to their earliest and latest allowed dates, as stored under
    ``DATETIME_BOUNDS_KEY``; a date outside them is an error.
    """
    if not isinstance(patterns, Mapping):
        return None
    limits = cast(Mapping[object, object], bounds) if isinstance(bounds, Mapping) else {}
    for column, pattern in patterns.items():
        value = record.get(str(column))
        if value is None:
            continue
        try:
            parsed = datetime.strptime(str(value), strptime_pattern(str(pattern)))
        except ValueError:
            return (f"Value in column {column!r} is not a valid date in the format {pattern!r}", "Invalid date")
        if not _DATETIME_MIN < parsed.replace(tzinfo=None) < _DATETIME_MAX:
            # pandas datetimes span the years 1677 to 2262; a date outside them would be left blank.
            return (f"Value in column {column!r} is a date outside the years 1677 to 2262", "Invalid date")
        if (error := _check_datetime_bounds(column, parsed, str(pattern), limits.get(column))) is not None:
            return error
    return None


def _check_datetime_bounds(column: object, parsed: datetime, pattern: str, bounds: object) -> tuple[str, str] | None:
    """Return an error if ``parsed`` falls before ``min_value`` or after ``max_value`` of ``bounds``."""
    if not isinstance(bounds, Sequence) or len(bounds) != 2:
        return None
    value = parsed.replace(tzinfo=None)
    for bound, is_min in zip(bounds, (True, False)):
        if bound is None:
            continue
        limit = parse_date_bound(str(bound), pattern)
        if limit is None:
            continue
        if (is_min and value < limit) or (not is_min and value > limit):
            side = "earliest" if is_min else "latest"
            kind = "date" if pattern_has_date(pattern) else "time"
            rule = f"; {TWO_DIGIT_YEAR_RULE}" if has_two_digit_year(pattern) else ""
            return (
                f"Value in column {column!r} is a {kind} outside its allowed range ({side} {bound}{rule})",
                "Date range",
            )
    return None


def parse_date_bound(text: str, pattern: str | None, *, keep_offset: bool = False) -> datetime | None:
    """Parse a ``min_value`` or ``max_value`` written in the column's pattern, or as ISO 8601; None if neither reads it.

    A pattern with no date, such as ``%H:%M:%S``, makes the bound a time of day: its ISO 8601 form
    is a time, such as ``07:45:00``, and the result is on 1900-01-01, the date ``strptime`` gives
    such values, so it compares with them. The UTC offset is dropped, so bounds compare with naive
    values, unless ``keep_offset`` is true.
    """
    if pattern is not None and not pattern_has_date(pattern):
        parsers = [lambda: datetime.combine(_TIME_ONLY_DATE, time_of_day.fromisoformat(text))]
    else:
        parsers = [lambda: datetime.fromisoformat(text)]
    if pattern is not None:
        parsers.insert(0, lambda: datetime.strptime(text, strptime_pattern(pattern)))
    for parse in parsers:
        try:
            parsed = parse()
            return parsed if keep_offset else parsed.replace(tzinfo=None)
        except ValueError:
            continue
    return None


def _parse_and_validate_json(matched_json: str, schema: JsonSchema) -> tuple[RecordDict | None, tuple[str, str] | None]:
    """Parse JSON string and validate against schema.

    Args:
        matched_json: JSON string to parse.
        schema: JSON schema for validation.

    Returns:
        Tuple of (parsed_dict, error). If successful, error is None.
        If failed, parsed_dict is None and error is (message, validator).
    """
    try:
        matched_dict = json.loads(matched_json)
        if not isinstance(matched_dict, dict):
            return None, ("Expected a JSON object", "Invalid JSON type")
        if not is_json_object(matched_dict):
            return None, ("Object contains a value that is not valid JSON", "Invalid JSON value")

        jsonschema.validate(matched_dict, schema)

        if date_error := _check_datetime_patterns(
            matched_dict, schema.get(DATETIME_PATTERNS_KEY), schema.get(DATETIME_BOUNDS_KEY)
        ):
            return None, date_error

        error_msg = check_record_for_large_numbers(matched_dict)
        if error_msg:
            return None, (error_msg, "Float Conversion")

        return matched_dict, None

    except json.JSONDecodeError as err:
        return None, (f"Invalid JSON: {err.msg}", "Invalid JSON")
    except jsonschema.exceptions.ValidationError as err:
        return None, (err.message, str(err.validator))


def _extract_timestamp_seconds(
    record: RecordMapping, time_column: str, time_format: str
) -> tuple[int | None, tuple[str, str] | None]:
    """Extract and parse timestamp from a record.

    Args:
        record: The record dict.
        time_column: Column containing the timestamp.
        time_format: Format of the timestamp.

    Returns:
        Tuple of (timestamp_seconds, error). If successful, error is None.
        If failed, timestamp_seconds is None and error is (message, validator).
    """
    timestamp_value = record.get(time_column)
    if timestamp_value is None:
        return None, (f"Missing '{time_column}' required for interval validation", "TimeSeries")

    try:
        timestamp_seconds = _parse_timestamp_to_seconds(timestamp_value, time_format)
        return timestamp_seconds, None
    except (ValueError, TypeError) as e:
        return None, (f"Invalid '{time_column}' value '{timestamp_value}': {e}", "TimeSeries")


def _validate_time_interval(
    timestamp_seconds: int,
    last_absolute_seconds: int | None,
    day_offset: int,
    interval_seconds: int,
    time_column: str,
    allow_rollover: bool,
) -> tuple[int, int, tuple[str, str] | None]:
    """Validate time interval between consecutive records.

    Handles day rollover for time-only formats (e.g., %H:%M:%S) where
    _parse_timestamp_to_seconds returns seconds-since-midnight (0-86399).
    If data crosses midnight (23:00 -> 00:00), raw seconds go from 82800 to 0.
    The day_offset mechanism adds 86400 to keep values monotonically increasing.

    For formats with date components, _parse_timestamp_to_seconds returns epoch
    seconds which are already monotonic, so day_offset stays 0 and rollover is disabled.

    See test_validate_time_interval_cases for examples of expected behavior.

    Args:
        timestamp_seconds: Current timestamp in seconds (from _parse_timestamp_to_seconds).
        last_absolute_seconds: Previous absolute timestamp (with day offset applied).
        day_offset: Current day offset in seconds (multiples of 86400) for handling midnight rollovers.
        interval_seconds: Expected interval between timestamps.
        time_column: Name of time column (for error messages).
        allow_rollover: Whether to allow midnight rollover (True for time-only formats).

    Returns:
        Tuple of (new_absolute_seconds, new_day_offset, error).
        If validation passes, error is None.
    """
    absolute_seconds = timestamp_seconds + day_offset

    if last_absolute_seconds is not None:
        if allow_rollover:
            # Handle day rollover for time-only formats (e.g., 23:00 -> 00:00)
            while absolute_seconds <= last_absolute_seconds:
                day_offset += 24 * 60 * 60
                absolute_seconds = timestamp_seconds + day_offset
        else:
            # For date-inclusive formats, timestamps must be strictly increasing
            if absolute_seconds <= last_absolute_seconds:
                return (
                    absolute_seconds,
                    day_offset,
                    (
                        f"'{time_column}' must be strictly increasing",
                        "TimeSeries",
                    ),
                )

        if absolute_seconds - last_absolute_seconds != interval_seconds:
            error = (
                f"'{time_column}' must advance in {interval_seconds} seconds increments with no gaps",
                "TimeSeries",
            )
            return absolute_seconds, day_offset, error

    return absolute_seconds, day_offset, None


def extract_and_validate_timeseries_records(
    jsonl_string: str,
    schema: JsonSchema,
    time_column: str,
    interval_seconds: int | None,
    time_format: str,
    encode: Callable[[str], list[int]] | None = None,
) -> ParsedResponse:
    """Extract and validate sequential records with time-interval constraints.

    Each regex-matched JSON string is tokenized (when *encode* is
    provided) before validation so that exact token counts are captured
    for both validated and cascade-invalidated records.

    Args:
        jsonl_string: JSONL string containing series data.
        schema: JSON schema describing the records.
        time_column: Column containing the timestamp used for interval
            validation.
        interval_seconds: Expected interval in seconds between
            consecutive timestamps.  When ``None``, no interval check
            is performed.
        time_format: Format of the timestamp column (required).
        encode: Optional tokenizer encode callable.  When provided,
            each matched record string is tokenized and its token count
            is stored on the corresponding
            [`ParsedRecord`][nemo_safe_synthesizer.data_processing.record_utils.ParsedRecord].

    Returns:
        A
        [`ParsedResponse`][nemo_safe_synthesizer.data_processing.record_utils.ParsedResponse]
        in input order. Once a record fails, every subsequent record is
        marked invalid with a cascade error.
    """
    records: list[ParsedRecord] = []
    tokenization_time = 0.0
    timed = timed_encode(encode)

    last_absolute_seconds: int | None = None
    day_offset = 0

    # Allow rollover only for time-only formats (no date components)
    # If time_format is "elapsed_seconds", treat as time-only (allow rollover)
    allow_rollover = time_format == "elapsed_seconds" or not pattern_has_date(time_format)

    all_json_records = list(extract_records_from_jsonl_string(jsonl_string))
    cascade_error = ("Invalid due to previous record error", "TimeSeries")

    for idx, matched_json in enumerate(all_json_records):
        n_tokens, dt = timed(matched_json)
        tokenization_time += dt

        # Step 1: Parse and validate JSON/schema.
        parsed, error = _parse_and_validate_json(matched_json, schema)
        if error or parsed is None:
            records.append(ParsedRecord(text=matched_json, error=error, token_count=n_tokens))
            # Parse/schema errors stop validation without cascading to later records.
            break

        # Step 2: Extract and parse timestamp.
        timestamp_seconds, error = _extract_timestamp_seconds(parsed, time_column, time_format)
        if error or timestamp_seconds is None:
            records.append(ParsedRecord(text=matched_json, error=error, token_count=n_tokens))
            # Missing timestamp stops validation without cascading to later records.
            break

        # Step 3: Validate time interval (if interval_seconds is specified).
        if interval_seconds is not None:
            absolute_seconds, day_offset, error = _validate_time_interval(
                timestamp_seconds,
                last_absolute_seconds,
                day_offset,
                interval_seconds,
                time_column,
                allow_rollover,
            )
            if error:
                records.append(ParsedRecord(text=matched_json, error=error, token_count=n_tokens))
                # Interval errors cascade: mark all remaining records invalid so the
                # caller can report how many were affected.
                for remaining in all_json_records[idx + 1 :]:
                    rem_tokens, rem_dt = timed(remaining)
                    tokenization_time += rem_dt
                    records.append(ParsedRecord(text=remaining, error=cascade_error, token_count=rem_tokens))
                break
            last_absolute_seconds = absolute_seconds

        records.append(ParsedRecord(text=matched_json, parsed=parsed, token_count=n_tokens))

    return ParsedResponse(records=records, tokenization_time_sec=tokenization_time)


def normalize_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return generated records as object columns, with ``NaN`` for every missing value.

    Each value keeps the type it was parsed with, so an ID beyond 2**53 keeps every digit and
    ``"02054"`` stays text. ``apply_value_types`` then gives each column its value type from the dataset
    profile. Characters that aren't valid UTF-8, such as the lone surrogates a model sometimes
    writes, are dropped from text, so the records can be written to a file.

    Args:
        dataframe: DataFrame to normalize.

    Returns:
        DataFrame with missing values normalized.
    """
    result = dataframe.astype(object)
    result = result.where(result.notna(), np.nan)
    for name in result.columns:
        column = result[name]
        if any(isinstance(value, str) for value in column):
            # Built as object directly: map() would re-infer the dtype and turn an int next to a blank into a float.
            result[name] = pd.Series([_valid_utf8(value) for value in column], index=column.index, dtype=object)
    return result


def _valid_utf8(value: object) -> object:
    """Return text without characters that aren't valid UTF-8; other values as they are."""
    return value.encode("utf-8", errors="ignore").decode("utf-8") if isinstance(value, str) else value


def write_parquet(dataframe: pd.DataFrame, path: Path, *, metadata: Mapping[bytes, bytes] | None = None) -> None:
    """Write ``dataframe`` to a Parquet file, keeping each column's type.

    A column Parquet can't hold as it is, such as one that mixes numbers and text, is written
    as text instead. ``metadata`` entries are added to the file's schema metadata, next to the
    pandas entry that keeps nullable, category and time-zone types; read them back with
    ``read_parquet_metadata``.
    """
    try:
        table = pa.Table.from_pandas(dataframe, preserve_index=False)
    except _PARQUET_ERRORS as exc_info:
        logger.warning(
            f"Some values in {path.name} could not be stored with their types; storing those columns as text",
            extra={"error": str(exc_info)},
        )
        table = pa.Table.from_pandas(_with_text_object_columns(dataframe), preserve_index=False)
    if metadata:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
    pq.write_table(table, path)


def read_parquet_metadata(path: Path, key: bytes) -> bytes | None:
    """Return one entry of a Parquet file's schema metadata, reading only the file footer, or None."""
    return (pq.read_schema(path).metadata or {}).get(key)


def read_parquet(source: Path) -> pd.DataFrame:
    """Read a Parquet file written by ``write_parquet``, with ``NaN`` for missing text as a CSV read gives.

    Parquet reads missing values in text columns back as ``None``; they become ``NaN``, so every
    missing value looks the same whether a DataFrame came from a CSV or from Parquet.
    """
    result = pd.read_parquet(source)
    for name in result.select_dtypes(include="object").columns:
        result[name] = result[name].where(result[name].notna(), np.nan)
    return result


_NULLABLE_INTEGERS = {
    pa.int8(): pd.Int8Dtype(),
    pa.int16(): pd.Int16Dtype(),
    pa.int32(): pd.Int32Dtype(),
    pa.int64(): pd.Int64Dtype(),
    pa.uint8(): pd.UInt8Dtype(),
    pa.uint16(): pd.UInt16Dtype(),
    pa.uint32(): pd.UInt32Dtype(),
    pa.uint64(): pd.UInt64Dtype(),
}


def _with_text_object_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return ``dataframe`` with each object column Parquet can't hold written as valid UTF-8 text.

    Columns Parquet can hold keep their values, so one bad text value doesn't turn an integer
    column into text. Missing values stay missing.
    """
    result = dataframe.copy(deep=False)
    for name in dataframe.columns:
        column = dataframe[name]
        if column.dtype == object and not _fits_parquet(column):
            text = column.astype(str).str.encode("utf-8", errors="ignore").str.decode("utf-8")
            result[name] = text.where(column.notna())
    return result


def _fits_parquet(column: pd.Series) -> bool:
    """Return whether Parquet can hold an object column's values as they are."""
    try:
        pa.array(column, from_pandas=True)
    except _PARQUET_ERRORS:
        return False
    return True


def dataset_to_pandas(dataset: Dataset) -> pd.DataFrame:
    """Return a Hugging Face dataset as a DataFrame, keeping integer columns with blanks as integers.

    ``Dataset.to_pandas`` reads an integer column with missing values back as floats, so
    ``12345`` would be written to the model as ``12345.0``. Such columns become the matching
    nullable pandas type, such as ``Int64`` or ``UInt64``; every other column is as
    ``Dataset.to_pandas`` returns it.
    """
    table = dataset.with_format("arrow")[:]
    df = table.to_pandas()
    for name, column in zip(table.column_names, table.columns):
        if pa.types.is_integer(column.type) and column.null_count > 0:
            df[name] = column.to_pandas(types_mapper=_NULLABLE_INTEGERS.get)
    return df


def records_to_jsonl(
    records: pd.DataFrame | list[RawRecordMapping] | RawRecordMapping, json_columns: Collection[str] = ()
) -> str:
    """Convert list of records to a JSONL string.

    Args:
        records: DataFrame, list of records, or dict.
        json_columns: Columns holding JSON text, such as NESTED columns; their values are written as
            the JSON arrays and objects the text holds.

    Returns:
        The JSONL string.
    """
    if isinstance(records, pd.DataFrame):
        frame = records
    elif isinstance(records, list | Mapping):
        # Object columns keep each value's own type, so an integer column with a blank stays [1, None]
        # instead of becoming the floats [1.0, NaN], which would be written as 1.0.
        frame = pd.DataFrame(records, dtype=object)
    else:
        raise ValueError(f"Unsupported type: {type(records)}")
    for name in json_columns:
        if name in frame.columns:
            frame = frame.assign(
                **{
                    name: pd.Series(
                        [json.loads(value) if isinstance(value, str) else value for value in frame[name]],
                        index=frame.index,
                        dtype=object,
                    )
                }
            )
    plain = _plain_jsonl(frame.astype(object))
    return plain if plain is not None else frame.to_json(orient="records", lines=True, force_ascii=False)


def _plain_jsonl(frame: pd.DataFrame) -> str | None:
    r"""Write an object DataFrame of plain JSON values as JSONL, or return None if a value isn't one.

    Floats are written in their shortest exact positional form, such as ``0.123456789012`` and
    ``0.00005``; ``to_json`` keeps only 10 decimal places, or prints binary noise such as
    ``33.329999999999998`` at more. The rest of the text is what ``to_json`` writes: no spaces and
    ``/`` escaped as ``\/``. A value such as a datetime returns None, so the caller falls back to
    ``to_json``.
    """
    keys = [json.dumps(str(name), ensure_ascii=False) for name in frame.columns]
    lines = []
    for row in frame.itertuples(index=False, name=None):
        fields = []
        for key, raw in zip(keys, row):
            value = _json_value(raw)
            if isinstance(value, float):
                text = np.format_float_positional(value, trim="0")
            else:
                try:
                    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                except (TypeError, ValueError):
                    return None
            fields.append(f"{key}:{text}")
        lines.append("{" + ",".join(fields) + "}\n")
    # "/" appears in JSON text only inside strings, where to_json escapes it.
    return "".join(lines).replace("/", "\\/")


def _json_value(value: object) -> object:
    """Return ``value`` with every kind of missing value, and infinities as to_json writes them, as None."""
    if value is None or value is pd.NA or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return value
