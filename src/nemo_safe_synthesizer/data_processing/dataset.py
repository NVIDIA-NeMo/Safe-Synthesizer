# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""JSON schema inference for training data.

Derives the JSON schema that structured generation uses to validate generated records.
"""

from __future__ import annotations

from contextlib import suppress

import numpy as np
import pandas as pd

from ..config.columns import ValueType
from .dataset_profile import DatasetProfile, build_profile

JSON_TYPES = {
    ValueType.TEXT: ["string"],
    ValueType.INTEGER: ["integer"],
    ValueType.DECIMAL: ["number"],
    ValueType.DATETIME: ["string"],
    ValueType.EMPTY: [],
}
"""The JSON types of each value type's values as training records hold them; dates are text."""

# schema detection parameters
STRING_LENGTH_MULTIPLE = 1.5


def _handle_enum_value(v: object) -> None | int | float | bool | str:
    """Convert a value to a JSON-safe Python scalar for enum schema entries.

    NumPy scalars and other non-builtin types are narrowed to the most
    precise builtin equivalent (``bool`` > ``int`` > ``float`` > ``str``).
    Returns None for NA/NaN values.
    """
    if pd.isna(v):  # ty: ignore[no-matching-overload] -- third-party stub mismatch
        return None

    if isinstance(v, (float, int, bool, str)):
        return v

    # Anything except builtin python types may cause crashes when we work with
    # the schema later, so we convert to bool, float, int, or str.
    if isinstance(v, np.bool_):
        return bool(v)

    with suppress(TypeError, ValueError, OverflowError):
        # Convert to python int if possible, but np.float32 and other float
        # types will be truncated by int(v), so check equality to make sure
        # we haven't lost precision.
        t = int(v)  # ty: ignore[invalid-argument-type] -- third-party stub mismatch
        if t == v:
            return t

    try:
        # Convert to python float if possible
        return float(v)  # ty: ignore[invalid-argument-type] -- third-party stub mismatch
    except (TypeError, ValueError, OverflowError):
        # Otherwise, ensure we're using a python str to avoid json encoding errors.
        return str(v)


def _enum_schema(series: pd.Series) -> dict:
    """Return an enum schema listing every value of ``series``, with ``None`` for a blank, sorted.

    Removed in #861: the generation schema is built from data.columns' allowed values.
    """
    value_counts = series.value_counts(dropna=False)
    return {"enum": [_handle_enum_value(v) for v in value_counts.index.sort_values()]}


def make_json_schema(
    df: pd.DataFrame,
    profile: DatasetProfile,
    string_length_multiple: float = STRING_LENGTH_MULTIPLE,
) -> dict:
    """Generate a JSON schema from the given DataFrame.

    A column the dataset profile marks categorical gets an enum of the values in ``df``, so
    generation accepts only values seen in training. Other columns get the JSON type of their
    value type (``JSON_TYPES``), plus ``null`` when they have blanks, and, without blanks, a
    numeric range or string length bounds. See https://json-schema.org for the schema
    specification.

    Args:
        df: DataFrame to derive a JSON schema from, such as the replaced training split.
        profile: The job's dataset profile, which gives each column's value type and says which
            columns are categorical. Columns it lacks, such as the time-series control columns,
            are profiled from ``df``.
        string_length_multiple: Multiplier applied to observed string lengths
            to set ``minLength`` (divided) and ``maxLength`` (multiplied)
            bounds in the schema.

    Returns:
        A dictionary representing the JSON schema with ``type``, ``properties``,
        and ``required`` keys.
    """
    schema = {"type": "object", "properties": {}, "required": []}
    df, built = build_profile(df, profile)

    for col, column in zip(df.columns, built.columns, strict=True):
        series = df[col]
        col_schema = _enum_schema(series) if column.categorical else {}

        if not col_schema:
            col_types = list(JSON_TYPES[column.value_type])
            if series.isna().any():
                col_types.append("null")

            if set(col_types).issubset(["integer", "number"]):
                col_schema.update(
                    {
                        "type": col_types[0],
                        "minimum": float(series.min()),
                        "maximum": float(series.max()),
                    }
                )
            elif col_types == ["string"]:
                str_length = series.astype(str).apply(len)
                col_schema.update(
                    {
                        "type": "string",
                        "minLength": round(str_length.min() / string_length_multiple),
                        "maxLength": round(string_length_multiple * str_length.max()),
                    }
                )
            else:
                col_schema.update({"type": col_types})

        schema["properties"][col] = col_schema

        if not series.isna().any():
            schema["required"].append(col)

    return schema


def relax_numeric_bounds(schema: dict) -> dict:
    """Return a copy of ``schema`` with float (``number``) range bounds removed.

    ``make_json_schema`` records each numeric column's exact observed
    ``minimum``/``maximum``. Neither structured-generation backend can enforce a
    floating-point range (XGrammar and the regex builder bound integers and
    enums but emit an unconstrained token stream for ``number``), so those bounds
    act purely as a post-generation validation gate. On wide float tables the
    per-field rejections compound and can reject nearly every record even though
    the values are otherwise well-formed. Dropping the ``number`` bounds turns
    that hard rejection into acceptance while leaving integer and enum
    constraints -- which the grammar does enforce -- untouched.

    Only ``number``-typed properties are relaxed; a property whose type list
    includes ``integer`` keeps its (grammar-enforced, whole-number) bounds so the
    XGrammar constraint stays valid.

    Args:
        schema: A JSON schema as produced by ``make_json_schema``.

    Returns:
        A deep-ish copy of ``schema`` with ``minimum``/``maximum`` stripped from
        pure ``number`` properties. The input is not mutated.
    """
    relaxed = dict(schema)
    properties = relaxed.get("properties")
    if not isinstance(properties, dict):
        return relaxed

    new_properties: dict = {}
    for name, prop in properties.items():
        if isinstance(prop, dict):
            types = prop.get("type")
            types = types if isinstance(types, list) else [types]
            # Relax only pure floats; keep integer bounds (grammar-enforced and
            # required to be whole numbers) and enum constraints intact.
            if "number" in types and "integer" not in types:
                prop = {k: v for k, v in prop.items() if k not in ("minimum", "maximum")}
        new_properties[name] = prop
    relaxed["properties"] = new_properties
    return relaxed
