# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""JSON schema inference for training data.

Derives the JSON schema that structured generation uses to validate generated records.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from typing import cast

import numpy as np
import pandas as pd

from ..config.columns import ALLOWED_VALUE_FIELDS, ColumnSettings, ValueType
from ..config.types import AUTO_STR
from .dataset_profile import ColumnProfile, DatasetProfile, build_profile

JSON_TYPES = {
    ValueType.TEXT: ["string"],
    ValueType.INTEGER: ["integer"],
    ValueType.DECIMAL: ["number"],
    ValueType.DATETIME: ["string"],
    ValueType.NESTED: ["array", "object"],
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


def make_json_schema(
    df: pd.DataFrame,
    profile: DatasetProfile | None = None,
    settings: Mapping[str, ColumnSettings] | None = None,
) -> dict:
    """Generate a JSON schema from the given DataFrame.

    A column the dataset profile marks categorical gets an enum of the values in ``df``, so
    generation accepts only values seen in training. Other columns get the JSON type of their
    value type (``JSON_TYPES``), plus ``null`` when they have blanks, and, without blanks, a
    numeric range or string length bounds. See https://json-schema.org for the schema
    specification.

    The enum and bounds are the allowed values in ``settings`` (``data.columns``), where a run
    measured them on the training split (``column_settings.fill_allowed_values``): a list in
    ``enum_values`` is the enum, ``min_value`` and ``max_value`` bound a number column,
    ``min_str_length`` and ``max_str_length`` a text column, and ``null`` drops the bound. Allowed
    values left ``auto``, and columns ``settings`` lacks, such as time-series control columns, are
    measured on ``df`` the same way (``computed_allowed_values``). A DATETIME column's bounds are
    dates, which generation checks against the column's pattern instead (see
    ``record_utils.DATETIME_BOUNDS_KEY``), so its text gets length bounds measured on ``df``.

    Args:
        df: DataFrame to derive a JSON schema from, such as the replaced training split.
        profile: The job's dataset profile, which gives each column's value type and says which
            columns are categorical. Columns it lacks, or every column when it is None, are
            profiled from ``df``.
        settings: The run's resolved ``data.columns``, by column name.

    Returns:
        A dictionary representing the JSON schema with ``type``, ``properties``,
        and ``required`` keys.
    """
    schema = {"type": "object", "properties": {}, "required": []}
    columns = build_profile(df, profile).columns

    settings = settings or {}
    for col, profiled in zip(df.columns, columns, strict=True):
        series = df[col]
        allowed = _allowed_values(series, settings.get(str(col)), profiled)
        if isinstance(allowed["enum_values"], list):
            col_schema: dict = {"enum": list(allowed["enum_values"])}
        else:
            col_schema = _typed_schema(series, allowed, profiled.value_type)
        schema["properties"][col] = col_schema

        if not series.isna().any():
            schema["required"].append(col)

    return schema


def _allowed_values(series: pd.Series, column: ColumnSettings | None, profiled: ColumnProfile) -> dict[str, object]:
    """Return a column's allowed values: those ``column`` holds, measuring on ``series`` the ones left ``auto``."""
    column = column or ColumnSettings()
    held = {name: getattr(column, name) for name in ALLOWED_VALUE_FIELDS}
    if all(value != AUTO_STR for value in held.values()):
        return held
    described = column.model_copy(
        update={
            name: getattr(profiled, name)
            for name in ("value_type", "categorical", "pattern")
            if getattr(column, name) == AUTO_STR
        }
    )
    computed = computed_allowed_values(series, described, profiled.value_type)
    return {name: computed[name] if value == AUTO_STR else value for name, value in held.items()}


def _typed_schema(series: pd.Series, allowed: Mapping[str, object], value_type: ValueType) -> dict:
    """Return a non-enum column's JSON type, from its value type, with the bounds in ``allowed`` that apply.

    A DATETIME column, written as text, gets length bounds measured on ``series``: its allowed
    values are dates, which generation checks against its pattern.
    """
    col_schema: dict[str, object]
    col_types = list(JSON_TYPES[value_type])
    if series.isna().any():
        col_types.append("null")
    if set(col_types).issubset(["integer", "number"]):
        col_schema = {"type": col_types[0]}
        for field, keyword in (("min_value", "minimum"), ("max_value", "maximum")):
            if isinstance(allowed[field], int | float) and not isinstance(allowed[field], bool):
                col_schema[keyword] = float(cast(float, allowed[field]))
        return col_schema
    if col_types == ["string"]:
        col_schema = {"type": "string"}
        if value_type == ValueType.DATETIME:
            lengths = series.astype(str).str.len()
            col_schema["minLength"] = round(int(lengths.min()) / STRING_LENGTH_MULTIPLE)
            col_schema["maxLength"] = round(STRING_LENGTH_MULTIPLE * int(lengths.max()))
            return col_schema
        for field, keyword in (("min_str_length", "minLength"), ("max_str_length", "maxLength")):
            if allowed[field] is not None:
                col_schema[keyword] = int(cast(int, allowed[field]))
        return col_schema
    return {"type": col_types}


def computed_allowed_values(
    values: pd.Series, column: ColumnSettings, value_type: ValueType | None = None
) -> dict[str, object]:
    """Return the allowed values the training ``values`` give a column, in ``column_settings.yaml``'s form.

    A categorical column lists its distinct values, sorted, with ``None`` for a blank. Otherwise an
    INTEGER or DECIMAL column gets its smallest and largest value, a DATETIME column its earliest and
    latest date written with its pattern, and a TEXT column the length bounds generation allows:
    ``STRING_LENGTH_MULTIPLE`` times shorter and longer than any training value. Fields that don't
    apply are ``None``.

    ``value_type`` is how ``values`` are stored now, when replacement changed it, as for an INTEGER ID
    replaced with text; it defaults to ``column.value_type``.
    """
    result: dict[str, object] = dict.fromkeys(ALLOWED_VALUE_FIELDS)
    present = values.dropna()
    stored = value_type or column.value_type
    if column.categorical is True:
        if stored == ValueType.DATETIME and pd.api.types.is_datetime64_any_dtype(values):
            # Generation writes and checks dates as text in the column's pattern, so the enum lists them that way.
            values = _dates_as_text(values, column)
        result["enum_values"] = _enum_values(values)
        return result
    if present.empty:
        return result
    match stored:
        case ValueType.INTEGER:
            result["min_value"], result["max_value"] = int(present.min()), int(present.max())
        case ValueType.DECIMAL:
            result["min_value"], result["max_value"] = float(present.min()), float(present.max())
        case ValueType.DATETIME:
            result["min_value"], result["max_value"] = _date_bounds(present, column)
        case ValueType.TEXT:
            lengths = present.astype(str).str.len()
            result["min_str_length"] = round(int(lengths.min()) / STRING_LENGTH_MULTIPLE)
            result["max_str_length"] = round(STRING_LENGTH_MULTIPLE * int(lengths.max()))
    return result


def _date_bounds(present: pd.Series, column: ColumnSettings) -> tuple[object, object]:
    """Return a DATETIME column's earliest and latest values, written with its pattern."""
    from .actions.dates import strftime_extra, strptime_pattern

    pattern = column.pattern if isinstance(column.pattern, str) else None
    if not pd.api.types.is_datetime64_any_dtype(present):
        parsed = pd.to_datetime(present, format=strptime_pattern(pattern) if pattern else None, errors="coerce")
        present = parsed.dropna()
        if present.empty:
            return None, None
    earliest, latest = present.min(), present.max()
    if pattern is None:
        return earliest.isoformat(), latest.isoformat()
    return strftime_extra(earliest.to_pydatetime(), pattern), strftime_extra(latest.to_pydatetime(), pattern)


def _dates_as_text(values: pd.Series, column: ColumnSettings) -> pd.Series:
    """Return a DATETIME column's values written with its pattern, or as ISO dates without one; blanks stay blank."""
    from .actions.dates import strftime_extra

    pattern = column.pattern if isinstance(column.pattern, str) else None
    present = values.notna()
    text = pd.Series(None, index=values.index, dtype=object)
    text[present] = [
        strftime_extra(value.to_pydatetime(), pattern) if pattern else value.isoformat() for value in values[present]
    ]
    return text


def _enum_values(values: pd.Series) -> list[object]:
    """Return every distinct value of ``values`` as a JSON scalar, sorted, with ``None`` for a blank."""
    counts = values.value_counts(dropna=False)
    try:
        ordered = list(counts.index.sort_values())
    except TypeError:
        ordered = sorted(counts.index, key=str)
    return [_handle_enum_value(value) for value in ordered]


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
