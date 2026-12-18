# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.columns import ColumnSettings
from nemo_safe_synthesizer.data_processing.dataset import make_json_schema, relax_numeric_bounds
from nemo_safe_synthesizer.data_processing.dataset_profile import DatasetProfile, finalize_profile, read_columns
from nemo_safe_synthesizer.errors import InternalError


def test_relax_numeric_bounds_strips_float_bounds():
    schema = {
        "type": "object",
        "properties": {
            "ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
        "required": ["ratio"],
    }
    relaxed = relax_numeric_bounds(schema)
    assert "minimum" not in relaxed["properties"]["ratio"]
    assert "maximum" not in relaxed["properties"]["ratio"]
    assert relaxed["properties"]["ratio"]["type"] == "number"


def test_relax_numeric_bounds_keeps_integer_and_enum_bounds():
    schema = {
        "type": "object",
        "properties": {
            "count": {"type": "integer", "minimum": 1, "maximum": 10},
            "category": {"enum": [1, 2, 3]},
        },
    }
    relaxed = relax_numeric_bounds(schema)
    assert relaxed["properties"]["count"] == {"type": "integer", "minimum": 1, "maximum": 10}
    assert relaxed["properties"]["category"] == {"enum": [1, 2, 3]}


def test_relax_numeric_bounds_handles_type_list_with_null():
    schema = {
        "type": "object",
        "properties": {
            "maybe_float": {"type": ["number", "null"], "minimum": -5.0, "maximum": 5.0},
            "maybe_int": {"type": ["integer", "null"], "minimum": 0, "maximum": 9},
        },
    }
    relaxed = relax_numeric_bounds(schema)
    # A nullable float is still relaxed; a nullable integer keeps its bounds.
    assert "minimum" not in relaxed["properties"]["maybe_float"]
    assert "maximum" not in relaxed["properties"]["maybe_float"]
    assert relaxed["properties"]["maybe_int"]["minimum"] == 0
    assert relaxed["properties"]["maybe_int"]["maximum"] == 9


def test_relax_numeric_bounds_does_not_mutate_input():
    schema = {
        "type": "object",
        "properties": {"ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0}},
    }
    relax_numeric_bounds(schema)
    assert schema["properties"]["ratio"]["minimum"] == 0.0
    assert schema["properties"]["ratio"]["maximum"] == 1.0


def test_relax_numeric_bounds_on_make_json_schema_output(measured_schema):
    df = pd.DataFrame(
        {
            "flt": [0.11, 0.52, 0.93, 0.34, 0.75, 0.16, 0.27, 0.68, 0.49, 0.80, 0.13, 0.94],
            "txt": ["a", "bb", "ccc", "dd", "e", "ff", "g", "hh", "iii", "j", "kk", "l"],
        }
    )
    schema = measured_schema(df)
    assert schema["properties"]["flt"]["type"] == "number"
    assert "maximum" in schema["properties"]["flt"]

    relaxed = relax_numeric_bounds(schema)
    assert "minimum" not in relaxed["properties"]["flt"]
    assert "maximum" not in relaxed["properties"]["flt"]
    # String bounds are untouched.
    assert relaxed["properties"]["txt"].get("maxLength") == schema["properties"]["txt"].get("maxLength")


def test_make_json_schema_types_columns_by_their_value_type(measured_schema):
    """The profile's value type decides the JSON type, not the kinds of values in the split."""
    _, profile = read_columns(pd.DataFrame({"price": ["1.5", "2", "3", "4", "5"]}), from_text=True)
    # The training split holds only whole prices, but the column is DECIMAL.
    split = pd.DataFrame({"price": pd.array([2, 3, 4, 5], dtype="Int64")})

    schema = measured_schema(split, finalize_profile(profile))

    assert schema["properties"]["price"] == {"type": "number", "minimum": 2.0, "maximum": 5.0}


def test_make_json_schema_takes_bounds_from_numbers_written_as_text(measured_schema):
    """Text would put "10" first and "9" last; the bounds come from the numbers."""
    schema = measured_schema(pd.DataFrame({"x": [str(n) for n in [2, 10, 3, 4, 5, 6, 7, 8, 9, 11, 12, 30]]}))

    assert schema["properties"]["x"] == {"type": "integer", "minimum": 2.0, "maximum": 30.0}


def test_columns_with_blanks_keep_their_bounds_and_allow_null():
    from nemo_safe_synthesizer.config.columns import ColumnSettings
    from nemo_safe_synthesizer.data_processing.column_settings import fill_allowed_values

    df = pd.DataFrame({"age": pd.array([30, 31, None], dtype="Int64"), "code": ["ab", None, "abc"]})
    settings = {
        "age": ColumnSettings(categorical=False, max_value=120),
        "code": ColumnSettings(categorical=False, max_str_length=5),
    }

    _, profile = read_columns(df, from_text=False)
    profile = finalize_profile(profile, settings=settings)
    schema = make_json_schema(df, profile, settings=fill_allowed_values(df, settings, profile))

    assert schema["properties"]["age"] == {"type": ["integer", "null"], "minimum": 30.0, "maximum": 120.0}
    assert schema["properties"]["code"]["type"] == ["string", "null"]
    assert schema["properties"]["code"]["maxLength"] == 5
    assert schema["required"] == []


def test_make_json_schema_takes_control_columns_as_given():
    df = pd.DataFrame({"x": [1, 2], "_time_idx": [0, 1]})
    _, profile = read_columns(df[["x"]], from_text=False)
    settings = {
        "x": ColumnSettings(enum_values=None, min_value=1, max_value=2, min_str_length=None, max_str_length=None)
    }
    index = {"type": "integer", "minimum": 0, "maximum": 1}

    schema = make_json_schema(df, finalize_profile(profile), settings, control_columns={"_time_idx": index})

    assert schema["properties"]["_time_idx"] == index
    assert schema["required"] == ["x", "_time_idx"]


def test_make_json_schema_rejects_a_column_it_has_no_profile_for():
    with pytest.raises(InternalError, match="no profile for column 'extra'"):
        make_json_schema(pd.DataFrame({"extra": [1]}), DatasetProfile(columns=[]), {})
