# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for resolving per-column settings: value type overrides, inference of auto fields, and allowed values."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.columns import SETTING_FIELDS, ColumnSettings, ValueType
from nemo_safe_synthesizer.config.replace_pii import EntityType
from nemo_safe_synthesizer.data_processing.column_settings import (
    Classification,
    check_column_names,
    fill_allowed_values,
    replacement_plan,
    resolve_column_settings,
    with_sampler_values,
)
from nemo_safe_synthesizer.data_processing.dataset import computed_allowed_values, make_json_schema
from nemo_safe_synthesizer.data_processing.dataset_profile import DatasetProfile, read_columns
from nemo_safe_synthesizer.data_processing.record_utils import (
    DATETIME_BOUNDS_KEY,
    DATETIME_PATTERNS_KEY,
    _parse_and_validate_json,
)
from nemo_safe_synthesizer.errors import ParameterError

pytestmark = pytest.mark.unit


def _settings(raw: Mapping[str, Mapping[str, object]] | None) -> dict[str, ColumnSettings]:
    return {name: ColumnSettings.model_validate(values) for name, values in (raw or {}).items()}


def _read(columns: Mapping[str, Sequence[object]], raw: Mapping[str, Mapping[str, object]] | None = None):
    """Read CSV-like text columns, blanks as empty strings, honoring ``raw`` settings."""
    text = pd.DataFrame(
        {name: ["" if value is None else str(value) for value in values] for name, values in columns.items()}
    )
    return read_columns(text, from_text=True, settings=_settings(raw))


def _resolve(
    columns: Mapping[str, Sequence[object]],
    raw: Mapping[str, Mapping[str, object]] | None = None,
    *,
    classification: Classification | None = None,
    protected: frozenset[str] = frozenset(),
) -> tuple[pd.DataFrame, dict[str, ColumnSettings], DatasetProfile]:
    df, profile = _read(columns, raw)
    settings, decided = resolve_column_settings(
        profile, _settings(raw), classification=classification, protected_columns=protected
    )
    return df, settings, decided


class TestValueTypeOverrides:
    def test_text_keeps_a_column_of_digits_as_written(self):
        df, profile = _read({"code": ["0012", "12", "7"]}, {"code": {"value_type": "text"}})
        assert profile["code"].value_type == ValueType.TEXT
        assert list(df["code"]) == ["0012", "12", "7"]

    def test_nested_on_a_text_column_is_a_config_error(self):
        with pytest.raises(ParameterError, match=r"notes\.value_type is nested, but the column holds text"):
            _read({"notes": ["a", "b"]}, {"notes": {"value_type": "nested"}})

    def test_a_pii_entity_type_on_a_nested_column_is_a_config_error(self):
        _, profile = read_columns(pd.DataFrame({"turns": [["hi", "there"], ["bye"]]}), from_text=False)
        assert profile["turns"].value_type == ValueType.NESTED
        with pytest.raises(ParameterError, match="full_name"):
            resolve_column_settings(profile, _settings({"turns": {"entity_type": "full_name"}}))
        settings, _ = resolve_column_settings(profile, {})
        assert (settings["turns"].value_type, settings["turns"].entity_type) == (ValueType.NESTED, EntityType.OTHER)
        with pytest.raises(ParameterError, match="replace: true on a column with value_type nested"):
            resolve_column_settings(profile, _settings({"turns": {"replace": True}}))

    def test_a_strftime_pattern_reads_day_first_dates_without_a_locale(self):
        dates = ["03/04/2024", "04/05/2024", "01/02/2024"]  # day first or month first; no locale to tell
        _, detected = _read({"visit": dates})
        assert detected["visit"].value_type == ValueType.TEXT
        _, profile = _read({"visit": dates}, {"visit": {"pattern": "%d/%m/%Y"}})
        assert profile["visit"].value_type == ValueType.DATETIME
        assert profile["visit"].pattern == "%d/%m/%Y"

    def test_an_unpadded_strftime_pattern_reads_dates_without_leading_zeros(self):
        _, profile = _read({"visit": ["1/2/2024", "12/25/2024"]}, {"visit": {"pattern": "%-m/%-d/%Y"}})
        assert profile["visit"].value_type == ValueType.DATETIME
        assert profile["visit"].pattern == "%-m/%-d/%Y"

    def test_a_pattern_that_reads_no_dates_is_a_config_error(self):
        with pytest.raises(ParameterError, match="doesn't read every value of the column as a date"):
            _read({"visit": ["2024-01-02", "soon"]}, {"visit": {"pattern": "%Y-%m-%d"}})

    def test_integer_on_text_values_is_a_config_error(self):
        with pytest.raises(ParameterError, match="value_type is integer, but not every value is a number"):
            _read({"age": ["34", "unknown"]}, {"age": {"value_type": "integer"}})

    def test_integer_on_decimal_values_is_a_config_error(self):
        with pytest.raises(ParameterError, match="some values have decimal places"):
            _read({"age": ["34", "35.5"]}, {"age": {"value_type": "integer"}})

    def test_decimal_on_whole_numbers_reads_them_as_decimals(self):
        _, profile = _read({"price": ["3", "4"]}, {"price": {"value_type": "decimal"}})
        assert profile["price"].value_type == ValueType.DECIMAL

    def test_a_number_pattern_sets_how_numbers_are_written(self):
        _, profile = _read({"price": ["1.5", "2.25"]}, {"price": {"pattern": "$#,##0.00"}})
        assert profile["price"].value_type == ValueType.DECIMAL
        assert profile["price"].pattern == "$#,##0.00"

    def test_a_mask_on_a_text_column_leaves_detection_alone(self):
        _, profile = _read({"id": ["PT-1", "PT-2"]}, {"id": {"pattern": "PT-#"}})
        assert profile["id"].value_type == ValueType.TEXT

    def test_empty_on_a_column_with_values_is_a_config_error(self):
        with pytest.raises(ParameterError, match="value_type is empty"):
            _read({"x": ["a"]}, {"x": {"value_type": "empty"}})

    def test_text_turns_a_typed_dataframe_column_into_text(self):
        df = pd.DataFrame({"zip": [2139, 60614]})
        converted, profile = read_columns(df, from_text=False, settings=_settings({"zip": {"value_type": "text"}}))
        assert profile["zip"].value_type == ValueType.TEXT
        assert list(converted["zip"]) == ["2139", "60614"]

    def test_another_type_on_a_typed_dataframe_column_is_a_config_error(self):
        df = pd.DataFrame({"zip": [2139, 60614]})
        with pytest.raises(ParameterError, match="the input stores the column as int64"):
            read_columns(df, from_text=False, settings=_settings({"zip": {"value_type": "datetime"}}))


NOTES = [f"patient {i} said the visit went well today" for i in range(20)]


class TestResolve:
    def test_every_field_but_sampler_values_and_allowed_values_is_concrete(self):
        _, settings, _ = _resolve({"notes": NOTES, "age": list(range(20))})
        decided = {"value_type", "entity_type", "pattern", "categorical", "replace", "evaluate_quality", "depends_on"}
        for column in settings.values():
            assert {name for name in SETTING_FIELDS if getattr(column, name) != "auto"} == decided

    def test_auto_fields_are_inferred_from_the_fields_the_user_set(self):
        # Listing a column to keep its names leaves its type, entity type and flags inferred.
        names = [f"Ann Lee {i}" for i in range(20)]
        _, settings, profile = _resolve(
            {"doctor": names},
            {"doctor": {"replace": False}},
            classification=Classification(entity_types={"doctor": EntityType.FULL_NAME}),
        )
        assert settings["doctor"].entity_type == EntityType.FULL_NAME
        assert settings["doctor"].replace is False
        assert profile["doctor"].replace is False

    def test_a_user_bound_keeps_the_detected_number_type(self):
        _, settings, _ = _resolve({"age": [str(i) for i in range(30, 50)]}, {"age": {"max_value": 120}})
        assert settings["age"].value_type == ValueType.INTEGER
        assert settings["age"].max_value == 120

    @pytest.mark.parametrize("bound", ["01/31/2024", "2024-01-31"])
    def test_a_date_bound_reads_in_the_pattern_or_as_iso(self, bound: str):
        dates = [f"01/{day:02d}/2024" for day in range(1, 21)]
        _, settings, _ = _resolve({"visit": dates}, {"visit": {"max_value": bound}})
        assert settings["visit"].max_value == bound

    def test_a_date_bound_neither_form_reads_is_a_config_error(self):
        dates = [f"01/{day:02d}/2024" for day in range(1, 21)]
        with pytest.raises(
            ParameterError, match=r"visit\.max_value 'end of January' is not a date written in the column"
        ):
            _resolve({"visit": dates}, {"visit": {"max_value": "end of January"}})

    def test_a_date_min_later_than_max_is_a_config_error(self):
        dates = [f"01/{day:02d}/2024" for day in range(1, 21)]
        with pytest.raises(ParameterError, match="min_value is later than max_value"):
            _resolve({"visit": dates}, {"visit": {"min_value": "2024-02-01", "max_value": "01/31/2024"}})

    def test_an_inferred_entity_type_the_value_type_forbids_becomes_other(self, caplog: pytest.LogCaptureFixture):
        classification = Classification(entity_types={"age": EntityType.FIRST_NAME})
        with caplog.at_level(logging.WARNING):
            _, settings, _ = _resolve({"age": list(range(20))}, classification=classification)
        assert settings["age"].value_type == ValueType.INTEGER
        assert settings["age"].entity_type == EntityType.OTHER
        assert settings["age"].replace is False

    def test_a_set_entity_type_the_detected_value_type_forbids_is_a_config_error(self):
        with pytest.raises(ParameterError, match="first_name.*read the column as integer"):
            _resolve({"age": list(range(20))}, {"age": {"entity_type": "first_name"}})

    def test_a_set_pattern_on_an_inferred_other_column_is_a_config_error(self):
        with pytest.raises(ParameterError, match="takes no pattern.*entity_type was inferred as other"):
            _resolve({"id": [f"A{i}" for i in range(20)]}, {"id": {"pattern": "A##"}})

    def test_replace_follows_the_entity_type(self):
        classification = Classification(
            entity_types={"name": EntityType.FULL_NAME, "sex": EntityType.GENDER},
            depends_on={"name": ["sex"]},
        )
        _, settings, _ = _resolve(
            {"name": [f"Ann Lee {i}" for i in range(20)], "sex": ["F", "M"] * 10}, classification=classification
        )
        assert settings["name"].replace is True
        assert settings["name"].depends_on == ["sex"]
        assert settings["sex"].replace is False
        assert settings["sex"].categorical is True

    def test_the_ordering_column_is_never_replaced_by_default(self):
        classification = Classification(entity_types={"id": EntityType.UNIQUE_IDENTIFIER})
        _, settings, _ = _resolve(
            {"id": [f"A{i}" for i in range(20)]}, classification=classification, protected=frozenset({"id"})
        )
        assert settings["id"].replace is False

    def test_replace_true_on_the_ordering_column_is_a_config_error(self):
        with pytest.raises(ParameterError, match="column that orders records"):
            _resolve(
                {"id": [f"A{i}" for i in range(20)]},
                {"id": {"entity_type": "unique_identifier", "replace": True}},
                protected=frozenset({"id"}),
            )

    def test_text_patterns_come_from_classification_and_date_patterns_from_detection(self):
        classification = Classification(
            entity_types={"id": EntityType.UNIQUE_IDENTIFIER, "dob": EntityType.DATE_OF_BIRTH},
            patterns={"id": "A##", "dob": "%d.%m.%Y"},
        )
        _, settings, profile = _resolve(
            {"id": [f"A{i:02d}" for i in range(20)], "dob": [f"2000-01-{i + 1:02d}" for i in range(20)]},
            classification=classification,
        )
        assert settings["id"].pattern == "A##"
        assert profile["id"].pattern == "A##"
        assert settings["dob"].pattern == "%Y-%m-%d"

    def test_unknown_columns_are_reported_by_name(self):
        with pytest.raises(ParameterError, match=r"\['colour'\]"):
            check_column_names(_settings({"colour": {}}), ["color"])
        with pytest.raises(ParameterError, match="depends_on names columns not in the data"):
            check_column_names(_settings({"name": {"depends_on": ["sexx"]}}), ["name", "sex"])


class TestReplacementPlan:
    def _settings(self) -> dict[str, ColumnSettings]:
        classification = Classification(
            entity_types={
                "name": EntityType.FULL_NAME,
                "sex": EntityType.GENDER,
                "doctor": EntityType.FULL_NAME,
                "phone": EntityType.PHONE_NUMBER,
            },
            depends_on={"name": ["sex"]},
        )
        _, settings, _ = _resolve(
            {
                "name": [f"Ann Lee {i}" for i in range(20)],
                "sex": ["F", "M"] * 10,
                "doctor": ["Dr. A", "Dr. B"] * 10,
                "phone": [f"555-{i:04d}" for i in range(20)],
            },
            {"doctor": {"replace": False}, "sex": {"sampler_values": {"F": ["female"], "M": ["male"]}}},
            classification=classification,
        )
        return with_sampler_values(settings, {})

    def test_lists_exactly_the_replaced_columns_with_their_mapping(self):
        plan = replacement_plan(self._settings())
        assert [spec.column_name for spec in plan.columns_to_replace] == ["name", "phone"]
        assert plan.columns_to_replace[0].depends_on[0].entity_type == EntityType.GENDER
        assert plan.data_to_sampler_value_mapping == {"sex": {"F": ["female"], "M": ["male"]}}

    def test_for_detection_lists_every_pii_column_whatever_its_replace_setting(self):
        plan = replacement_plan(self._settings(), every_pii_column=True)
        assert [spec.column_name for spec in plan.columns_to_replace] == ["name", "doctor", "phone"]

    def test_a_dependency_on_a_kept_name_column_is_a_config_error(self):
        settings = self._settings()
        settings["phone"] = settings["phone"].model_copy(
            update={"entity_type": EntityType.EMAIL, "depends_on": ["doctor"]}
        )
        with pytest.raises(ParameterError, match="data.columns:.*doctor"):
            replacement_plan(settings)

    def test_auto_sampler_values_resolve_to_the_mapping_or_empty(self):
        settings = with_sampler_values(
            _settings({"race": {}, "sex": {"sampler_values": {"F": ["female"]}}}), {"race": {"Asian": ["east asian"]}}
        )
        assert settings["race"].sampler_values == {"Asian": ["east asian"]}
        assert settings["sex"].sampler_values == {"F": ["female"]}


class TestAllowedValues:
    def test_measured_on_the_data_unless_set(self):
        df, settings, profile = _resolve(
            {
                "color": ["red", "green"] * 10,
                "age": [str(i) for i in range(20, 40)],
                "visit": [f"2024-01-{i + 1:02d}" for i in range(20)],
                "code": [f"c{i:03d}" for i in range(20)],
            },
            {"age": {"max_value": 120}},
        )
        filled = fill_allowed_values(df, settings, profile)
        assert filled["color"].enum_values == ["green", "red"]
        assert (filled["age"].min_value, filled["age"].max_value) == (20, 120)
        assert (filled["visit"].min_value, filled["visit"].max_value) == ("2024-01-01", "2024-01-20")
        assert (filled["code"].min_str_length, filled["code"].max_str_length) == (3, 6)
        assert filled["code"].enum_values is None

    def test_a_categorical_date_column_lists_its_dates_in_its_pattern(self):
        df, settings, profile = _resolve({"month": ["01/2024", "02/2024"] * 10}, {"month": {"pattern": "%m/%Y"}})
        assert settings["month"].categorical is True
        assert fill_allowed_values(df, settings, profile)["month"].enum_values == ["01/2024", "02/2024"]

    def test_skipped_columns_stay_auto(self):
        df, settings, profile = _resolve({"code": [f"c{i:03d}" for i in range(20)]})
        assert fill_allowed_values(df, settings, profile, skip={"code"})["code"].max_str_length == "auto"

    def test_a_replaced_column_is_measured_as_its_values_are_stored_now(self):
        column = ColumnSettings(value_type=ValueType.INTEGER, categorical=False)
        computed = computed_allowed_values(pd.Series(["PT-1", "PT-22"]), column, ValueType.TEXT)
        assert (computed["min_str_length"], computed["min_value"]) == (3, None)


class TestGenerationReadsAllowedValues:
    def test_set_bounds_and_enums_replace_the_computed_ones(self):
        df = pd.DataFrame({"rating": [1, 2, 3] * 10, "age": list(range(30)), "code": [f"c{i}" for i in range(30)]})
        settings = _settings(
            {
                "rating": {"enum_values": [1, 2, 3, 4, 5]},
                "age": {"max_value": 120, "min_value": None},
                "code": {"max_str_length": 50},
            }
        )
        schema = make_json_schema(df, settings=settings)
        assert schema["properties"]["rating"] == {"enum": [1, 2, 3, 4, 5]}
        assert schema["properties"]["age"]["maximum"] == 120
        assert "minimum" not in schema["properties"]["age"]
        assert schema["properties"]["code"]["maxLength"] == 50

    def test_null_enum_values_on_a_categorical_column_allows_any_value(self):
        df = pd.DataFrame({"color": ["red", "green"] * 10})
        schema = make_json_schema(df, settings=_settings({"color": {"enum_values": None}}))
        assert "enum" not in schema["properties"]["color"]

    @pytest.mark.parametrize(
        ("value", "accepted"), [("2024-01-15", True), ("2023-12-31", False), ("2024-03-01", False)]
    )
    def test_generated_dates_outside_the_range_are_rejected(self, value: str, accepted: bool):
        schema = {
            "type": "object",
            DATETIME_PATTERNS_KEY: {"visit": "%Y-%m-%d"},
            DATETIME_BOUNDS_KEY: {"visit": ["2024-01-01", "2024-02-28"]},
        }
        record, error = _parse_and_validate_json(json.dumps({"visit": value}), schema)
        assert (error is None) is accepted
        if not accepted:
            assert error is not None and "outside its allowed range" in error[0]
            assert value not in error[0]
