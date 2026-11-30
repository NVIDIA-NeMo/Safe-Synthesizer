# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read and write Parquet files, and turn Arrow-backed datasets into DataFrames.

Every helper here keeps each column's pandas type. pyarrow comes only with the ``engine``
extra, so a module that a plain install imports, such as ``dataset_profile``, imports
these helpers inside the functions that use them.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa

from ..observability import get_logger

if TYPE_CHECKING:
    from datasets import Dataset

logger = get_logger(__name__)


def write_parquet(dataframe: pd.DataFrame, path: Path) -> None:
    """Write ``dataframe`` to a Parquet file, keeping each column's type.

    A column Parquet can't hold as it is, such as one that mixes numbers and text, is written
    as text instead, as ``normalize_dataframe`` does.
    """
    try:
        dataframe.to_parquet(path, index=False)
    except (pa.ArrowException, UnicodeError) as exc_info:
        logger.warning(
            f"Some values in {path.name} could not be stored with their types "
            f"({type(exc_info).__name__}); storing those columns as text",
        )
        _with_text_object_columns(dataframe).to_parquet(path, index=False)


def _parquet_round_trip(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Write ``dataframe`` to Parquet in memory and read it back."""
    buffer = BytesIO()
    dataframe.to_parquet(buffer, index=False)
    buffer.seek(0)
    return read_parquet(buffer)


def read_parquet(source: Path | BytesIO) -> pd.DataFrame:
    """Read a Parquet file written by ``write_parquet``, with ``NaN`` for missing text as a CSV read gives.

    Parquet reads missing values in text columns back as ``None``; they become ``NaN``, so every
    missing value looks the same whether a DataFrame came from a CSV or from Parquet.
    """
    result = pd.read_parquet(source)
    for name in result.select_dtypes(include="object").columns:
        result[name] = result[name].where(result[name].notna(), np.nan)
    return result


def _with_text_object_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Return ``dataframe`` with every object column's values as valid UTF-8 text; missing values stay missing."""
    result = dataframe.copy(deep=False)
    for name in dataframe.columns:
        column = dataframe[name]
        if column.dtype == object:
            text = column.astype(str).str.encode("utf-8", errors="ignore").str.decode("utf-8")
            result[name] = text.where(column.notna())
    return result


def dataset_to_pandas(dataset: Dataset) -> pd.DataFrame:
    """Return a Hugging Face dataset as a DataFrame, keeping integer columns with blanks as integers.

    ``Dataset.to_pandas`` reads an integer column with missing values back as floats, so
    ``12345`` would be written to the model as ``12345.0``. Such columns become pandas ``Int64``;
    every other column is as ``Dataset.to_pandas`` returns it.
    """
    table = dataset.with_format("arrow")[:]
    df = table.to_pandas()
    for name, column in zip(table.column_names, table.columns):
        if pa.types.is_integer(column.type) and column.null_count > 0:
            df[name] = column.to_pandas(types_mapper=lambda _: pd.Int64Dtype())
    return df
