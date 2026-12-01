# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and write Parquet files, and turn Arrow-backed datasets into DataFrames.

Every helper here keeps each column's pandas type. pyarrow comes only with the ``engine``
extra, so a module that a plain install imports, such as ``dataset_profile``, imports
these helpers inside the functions that use them.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa

from ..observability import get_logger

if TYPE_CHECKING:
    from datasets import Dataset

logger = get_logger(__name__)

# Errors pyarrow raises for a column it can't store as it is: mixed types, text that isn't valid UTF-8,
# and integers beyond 64 bits.
_PARQUET_ERRORS = (pa.ArrowException, UnicodeError, OverflowError)


def write_parquet(dataframe: pd.DataFrame, path: Path) -> None:
    """Write ``dataframe`` to a Parquet file, keeping each column's type.

    A column Parquet can't hold as it is, such as one that mixes numbers and text, is written
    as text instead.
    """
    try:
        dataframe.to_parquet(path, index=False)
    except _PARQUET_ERRORS:
        _with_text_object_columns(dataframe, path).to_parquet(path, index=False)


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
