# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and write Parquet files.

Every helper here keeps each column's pandas type. pyarrow comes only with the ``engine``
extra, so a module that a plain install imports, such as ``dataset_profile``, imports
these helpers inside the functions that use them.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..observability import get_logger

logger = get_logger(__name__)

# Errors pyarrow raises for a column it can't store as it is: mixed types, text that isn't valid UTF-8,
# and integers beyond 64 bits.
_PARQUET_ERRORS = (pa.ArrowException, UnicodeError, OverflowError)


def write_parquet(dataframe: pd.DataFrame, path: Path, *, metadata: Mapping[bytes, bytes] | None = None) -> None:
    """Write ``dataframe`` to a Parquet file, keeping each column's type.

    A column Parquet can't hold as it is, such as one that mixes numbers and text, is written
    as text instead. ``metadata`` entries are added to the file's schema metadata, next to the
    pandas entry that keeps nullable, category and time-zone types; read them back with
    ``read_parquet_metadata``.
    """
    try:
        table = pa.Table.from_pandas(dataframe, preserve_index=False)
    except _PARQUET_ERRORS:
        table = pa.Table.from_pandas(_with_text_object_columns(dataframe, path), preserve_index=False)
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


def _with_text_object_columns(dataframe: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Return ``dataframe`` with each object column Parquet can't hold written as valid UTF-8 text.

    Columns Parquet can hold keep their values, so one bad text value doesn't turn an integer
    column into text. Missing values stay missing. The warning for each column names only the
    column and the error's class, since pyarrow's message quotes the cell value.
    """
    result = dataframe.copy(deep=False)
    for name in dataframe.columns:
        column = dataframe[name]
        if column.dtype != object:
            continue
        try:
            pa.array(column, from_pandas=True)
        except _PARQUET_ERRORS as error:
            logger.warning(
                f"Column {name!r} in {path.name} could not be stored with its types "
                f"({type(error).__name__}); storing it as text"
            )
            text = column.astype(str).str.encode("utf-8", errors="ignore").str.decode("utf-8")
            result[name] = text.where(column.notna())
    return result
