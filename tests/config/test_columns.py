# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the per-column settings model in ``data.columns``."""

from __future__ import annotations

import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from nemo_safe_synthesizer.config.columns import SETTING_FIELDS, ColumnSettings, ValueType, banned_combinations
from nemo_safe_synthesizer.config.data import DataParameters
from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.errors import ParameterError

pytestmark = pytest.mark.unit


def test_every_field_defaults_to_auto():
    settings = ColumnSettings()
    assert all(getattr(settings, name) == "auto" for name in SETTING_FIELDS)
    assert settings.user_set() == frozenset()


def test_a_listed_column_sets_only_the_fields_written():
    settings = DataParameters.model_validate({"columns": {"doctor": {"replace": False}}}).columns["doctor"]
    assert settings.user_set() == {"replace"}
    assert settings.entity_type == "auto"


def test_an_empty_entry_lists_the_column_with_every_field_auto():
    assert DataParameters.model_validate({"columns": {"notes": None}}).columns["notes"] == ColumnSettings()


def test_numeric_column_names_from_yaml_become_text():
    assert list(DataParameters.model_validate({"columns": {1: {"value_type": "text"}}}).columns) == ["1"]


def test_a_yaml_date_bound_is_kept_as_iso_text():
    settings = ColumnSettings.model_validate({"min_value": datetime.date(2024, 1, 31)})
    assert settings.min_value == "2024-01-31"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"categorical": True, "replace": True}, "categorical: true on a replaced column"),
        ({"enum_values": [1, 2], "replace": True}, "enum_values on a replaced column"),
        ({"enum_values": [1, 2], "categorical": False}, "enum_values makes a column categorical"),
        ({"entity_type": "first_name", "value_type": "integer"}, "first_name allows value types empty, text"),
        ({"entity_type": "gender", "replace": True}, "replace: true on a column with entity_type 'gender'"),
        ({"entity_type": "other", "value_type": "text", "pattern": "PT-###"}, "which takes no pattern"),
        ({"value_type": "datetime", "pattern": None}, "pattern: null on a datetime column"),
        ({"entity_type": "phone_number", "depends_on": ["sex"]}, "can't depend on other columns"),
        ({"entity_type": "email", "sampler_values": {"F": ["female"]}}, "which no column can depend on"),
        ({"value_type": "text", "max_value": 120}, "they bound integer, decimal and datetime columns"),
        ({"value_type": "integer", "max_str_length": 3}, "they bound text"),
        ({"categorical": True, "max_value": 5}, "max_value on a categorical column; .*set categorical: false"),
        ({"enum_values": ["a", "b"], "min_str_length": 1}, "min_str_length on a column with enum_values"),
        (
            {"value_type": "datetime", "categorical": False, "evaluate_quality": True},
            r"doesn't score these columns yet \(date metrics are planned, SDGR-150\)",
        ),
    ],
)
def test_banned_combinations_set_by_the_user_are_config_errors(fields: dict[str, object], message: str):
    with pytest.raises((ParameterError, ValidationError), match=message):
        SafeSynthesizerParameters.model_validate({"data": {"columns": {"column": fields}}})


def test_a_rule_that_reads_an_auto_field_is_not_checked_yet():
    # replace is auto, so whether categorical: true is allowed is decided once replace is.
    assert banned_combinations(ColumnSettings(categorical=True)) == []


def test_bounds_on_a_replaced_column_follow_its_value_type():
    # Replacement keeps the value type, so a replaced INTEGER column's bounds are numbers like any other's.
    with pytest.raises(ValidationError, match="min_str_length or max_str_length on a column with value_type integer"):
        ColumnSettings(value_type=ValueType.INTEGER, replace=True, min_str_length=6, max_str_length=9)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"min_str_length": 9, "max_str_length": 3}, "min_str_length is larger"),
        ({"min_value": 9, "max_value": 3}, "min_value is larger"),
        ({"pattern": " "}, "pattern must be non-empty"),
        ({"sampler_values": {"F": ["female"], "f": ["female"]}}, "twice, ignoring case"),
        ({"sampler_values": {"F": []}}, "must list non-empty sampler values"),
        ({"min_value": True}, "not true or false"),
    ],
)
def test_invalid_single_fields_are_rejected(fields: dict[str, object], message: str):
    with pytest.raises((ParameterError, ValidationError), match=message):
        ColumnSettings.model_validate(fields)


def test_unknown_fields_are_rejected_with_their_path():
    with pytest.raises((ParameterError, ValidationError), match="data.columns.zip.repalce"):
        SafeSynthesizerParameters.model_validate({"data": {"columns": {"zip": {"repalce": False}}}})


def test_a_settings_file_is_read_relative_to_the_config_file(tmp_path: Path):
    (tmp_path / "settings").mkdir()
    (tmp_path / "settings" / "column_settings.yaml").write_text("zip:\n  value_type: text\nnotes:\n")
    (tmp_path / "config.yaml").write_text("data:\n  columns: settings/column_settings.yaml\n")

    config = SafeSynthesizerParameters.from_yaml(tmp_path / "config.yaml")

    assert config.data.columns["zip"].value_type == "text"
    assert config.data.columns["notes"] == ColumnSettings()


def test_a_settings_file_rejects_unknown_fields(tmp_path: Path):
    (tmp_path / "column_settings.yaml").write_text("zip:\n  valuetype: text\n")
    with pytest.raises((ParameterError, ValidationError), match="Invalid column settings file.*valuetype"):
        DataParameters.model_validate({"columns": str(tmp_path / "column_settings.yaml")})


def test_a_missing_settings_file_is_a_config_error(tmp_path: Path):
    with pytest.raises((ParameterError, ValidationError), match="could not be read"):
        DataParameters.model_validate({"columns": str(tmp_path / "missing.yaml")})


def test_unset_locale_replaces_pii_in_en_us():
    assert DataParameters().replacement_locale == "en_US"
    assert DataParameters(locale="de_DE").replacement_locale == "de_DE"
