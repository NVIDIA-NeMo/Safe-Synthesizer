# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable typed identities for dataframe scalar values."""

from __future__ import annotations

import math
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from numbers import Integral, Real
from uuid import UUID

import numpy as np
import pandas as pd

from ...data_processing.actions.dates import strftime_extra
from ...errors import ParameterError
from .types import CanonicalValue

__all__ = ["canonicalize_scalar", "cell_texts", "is_missing_scalar", "readable_value"]


def is_missing_scalar(value: object) -> bool:
    """Return whether ``value`` is one scalar missing-value marker."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, np.datetime64 | np.timedelta64):
        return bool(np.isnat(value))
    if isinstance(value, Decimal):
        return value.is_nan()
    if isinstance(value, Integral):
        # Integers are never NaN, and float() overflows for very large ones.
        return False
    if isinstance(value, Real):
        return math.isnan(float(value))
    return False


def cell_texts(values: pd.Series, pattern: str | None) -> list[str]:
    """Return each cell of a column as PII replacement reads it as text, missing cells included.

    A DATETIME column holds datetimes, which are written with the column's strftime ``pattern``,
    as the input wrote them: ``01/15/1980`` with ``%m/%d/%Y``, where ``str`` would give
    ``1980-01-15 00:00:00``. Plan validation, generators, free-text matching and the detected
    values all read this text, so a birth date is parsed and written back in its own format.
    Any other column, or a DATETIME column with no pattern, is read with ``str``.
    """
    if pattern is None or not pd.api.types.is_datetime64_any_dtype(values):
        return values.astype(str).tolist()
    return [
        str(value) if is_missing_scalar(value) else strftime_extra(value.to_pydatetime(), pattern)
        for value in values.tolist()
    ]


def readable_value(value: CanonicalValue) -> str:
    """Return the human-readable form of ``value`` used as a data-to-sampler value mapping key.

    Planning and replacement both derive mapping keys through this function, so a key written in a plan
    matches at replacement time. It equals ``normalized_value`` except that timedeltas use pandas'
    string form instead of nanoseconds.
    """
    if value.type_tag == "timedelta_nanoseconds":
        return str(pd.Timedelta(int(value.normalized_value)))
    return value.normalized_value


def canonicalize_scalar(value: object) -> CanonicalValue:
    """Return a deterministic type-tagged identity for a non-missing scalar.

    Python, NumPy, and pandas representations of the same scalar normalize to
    the same identity. Strings remain byte-for-byte unchanged.

    Raises:
        ParameterError: If ``value`` is missing, non-scalar, or unsupported.
    """
    if is_missing_scalar(value):
        raise ParameterError("missing values cannot be canonicalized for PII replacement")
    if isinstance(value, str | np.str_):
        return CanonicalValue("string", str(value))
    if isinstance(value, bool | np.bool_):
        return CanonicalValue("boolean", "true" if bool(value) else "false")
    if isinstance(value, pd.Timestamp | np.datetime64 | datetime):
        return CanonicalValue("datetime", pd.Timestamp(value).isoformat())
    if isinstance(value, date):
        return CanonicalValue("date", value.isoformat())
    if isinstance(value, time):
        return CanonicalValue("time", value.isoformat())
    if isinstance(value, pd.Timedelta | np.timedelta64 | timedelta):
        return CanonicalValue("timedelta_nanoseconds", str(pd.Timedelta(value).value))
    if isinstance(value, Integral):
        return CanonicalValue("integer", str(int(value)))
    if isinstance(value, Decimal):
        return CanonicalValue("decimal", _canonical_decimal(value))
    if isinstance(value, Real):
        number = float(value)
        if not math.isfinite(number):
            raise ParameterError("non-finite numeric values cannot be used for PII replacement")
        # repr() is Python's shortest exact round-trip form, so it is both lossless and readable.
        return CanonicalValue("float", repr(number))
    if isinstance(value, bytes | np.bytes_):
        return CanonicalValue("bytes_hex", bytes(value).hex())
    if isinstance(value, UUID):
        return CanonicalValue("uuid", str(value))
    raise ParameterError(f"unsupported structured scalar type for PII replacement: {type(value).__name__}")


def _canonical_decimal(value: Decimal) -> str:
    normalized = value.normalize()
    if normalized == 0:
        return "0"
    return format(normalized, "f")
