# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stable typed identities for dataframe scalar values."""

from __future__ import annotations

import math
from datetime import datetime
from numbers import Integral, Real

import numpy as np
import pandas as pd

from ...data_processing.actions.dates import strftime_extra
from ...errors import ParameterError
from .types import CanonicalValue

__all__ = ["canonicalize_scalar", "cell_texts", "is_missing_scalar"]


def is_missing_scalar(value: object) -> bool:
    """Return whether ``value`` is one scalar missing-value marker."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, np.datetime64):
        return bool(np.isnat(value))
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


def canonicalize_scalar(value: object) -> CanonicalValue:
    """Return a deterministic type-tagged identity for a non-missing scalar.

    Values come from a frame in the dataset profile's value types, so each is text, an integer,
    a float or a datetime: booleans, timedeltas, Python dates, Decimals and other objects are
    stored as text. Python, NumPy, and pandas representations of the same scalar normalize to the
    same identity, and strings remain byte-for-byte unchanged. ``normalized_value`` is also the
    readable form used as a data-to-sampler value mapping key.

    Raises:
        ParameterError: If ``value`` is missing, non-scalar, or unsupported.
    """
    if is_missing_scalar(value):
        raise ParameterError("missing values cannot be canonicalized for PII replacement")
    if isinstance(value, str | np.str_):
        return CanonicalValue("string", str(value))
    if isinstance(value, pd.Timestamp | np.datetime64 | datetime):
        return CanonicalValue("datetime", pd.Timestamp(value).isoformat())
    if isinstance(value, Integral) and not isinstance(value, bool | np.bool_):
        return CanonicalValue("integer", str(int(value)))
    if isinstance(value, Real) and not isinstance(value, bool | np.bool_):
        number = float(value)
        if not math.isfinite(number):
            raise ParameterError("non-finite numeric values cannot be used for PII replacement")
        # repr() is Python's shortest exact round-trip form, so it is both lossless and readable.
        return CanonicalValue("float", repr(number))
    raise ParameterError(f"unsupported structured scalar type for PII replacement: {type(value).__name__}")
