# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for resolving per-column settings: value type overrides, inference of auto fields, and allowed values."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.columns import SETTING_FIELDS, ColumnSettings, ValueType
from nemo_safe_synthesizer.config.replace_pii import EntityType
from nemo_safe_synthesizer.config.types import AUTO_STR
from nemo_safe_synthesizer.data_processing.column_settings import (
    Classification,
    allowed_entity_types,
    check_column_names,
    columns_to_read_as_text,
    fill_allowed_values,
    replacement_plan,
    resolve_column_settings,
    with_sampler_values,
)
from nemo_safe_synthesizer.data_processing.dataset import make_json_schema
from nemo_safe_synthesizer.data_processing.dataset_profile import (
    DatasetProfile,
    finalize_profile,
    read_as_text,
    read_columns,
)
from nemo_safe_synthesizer.data_processing.record_utils import (
    DATETIME_BOUNDS_KEY,
    DATETIME_PATTERNS_KEY,
    _parse_and_validate_json,
    parse_date_bound,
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
    timestamp: str | None = None,
) -> tuple[pd.DataFrame, dict[str, ColumnSettings], DatasetProfile]:
    """Read ``columns`` as ``_read`` does and resolve their settings, as ``resolve_columns`` does."""
    classification = classification or Classification()
    df, profile = _read(columns, raw)
    df, profile = read_as_text(df, profile, columns_to_read_as_text(profile, _settings(raw), classification))
    settings, decided = resolve_column_settings(
        profile,
        _settings(raw),
        data=df,
        classification=classification,
        protected_columns=protected,
        timestamp_column=timestamp,
    )
    return df, settings, decided


class TestValueTypeOverrides:
    def test_text_keeps_a_column_of_digits_as_written(self):
        df, profile = _read({"code": ["0012", "12", "7"]}, {"code": {"value_type": "text"}})
        assert profile["code"].value_type == ValueType.TEXT
        assert list(df["code"]) == ["0012", "12", "7"]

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

    def test_a_time_only_bound_is_a_time_in_the_pattern_or_iso(self):
        times = [f"{hour}:05 PM" for hour in range(1, 12)] * 2
        _, settings, _ = _resolve({"shift": times}, {"shift": {"min_value": "07:45:00", "max_value": "11:05 PM"}})
        assert settings["shift"].pattern == "%-I:%M %p"
        assert str(parse_date_bound("07:45:00", "%-I:%M %p")) == "1900-01-01 07:45:00"

    def test_a_time_only_bound_that_is_not_a_time_never_shows_the_placeholder_date(self):
        times = [f"{hour:02d}:30:00" for hour in range(24)]
        with pytest.raises(ParameterError, match=r"'2024-01-31' is not a time .* such as 07:45:00$") as raised:
            _resolve({"t": times}, {"t": {"min_value": "2024-01-31"}})
        assert "1900" not in str(raised.value)

    def test_time_only_allowed_values_are_times(self):
        times = [f"{hour:02d}:30:00" for hour in range(7, 20)]
        df, settings, profile = _resolve({"t": times})
        filled = fill_allowed_values(df, settings, profile)["t"]
        assert (filled.min_value, filled.max_value) == ("07:30:00", "19:30:00")

    def test_a_time_only_column_classified_as_a_date_of_birth_becomes_text(self):
        times = [f"{hour:02d}:30:00" for hour in range(20)]
        classification = Classification(entity_types={"t": EntityType.DATE_OF_BIRTH})
        df, settings, _ = _resolve({"t": times}, classification=classification)
        assert (settings["t"].value_type, settings["t"].entity_type) == (ValueType.TEXT, EntityType.DATE_OF_BIRTH)
        assert list(df["t"]) == times

    def test_a_time_only_column_set_to_datetime_cant_be_a_date_of_birth(self):
        times = [f"{hour:02d}:30:00" for hour in range(20)]
        with pytest.raises(ParameterError, match=r"needs a date, but the column holds only times of day") as raised:
            _resolve({"t": times}, {"t": {"value_type": "datetime", "entity_type": "date_of_birth"}})
        assert "1900" not in str(raised.value)

    def test_two_digit_year_bounds_round_trip_in_the_pattern(self):
        births = [f"{day:02d}.10.55" for day in range(1, 21)] + ["01.02.71", "15.06.99", "30.11.03"]
        df, settings, profile = _resolve({"dob": births})
        assert settings["dob"].pattern == "%d.%m.%y"
        filled = fill_allowed_values(df, settings, profile)["dob"]
        assert (filled.min_value, filled.max_value) == ("01.02.71", "20.10.55")

    @pytest.mark.parametrize("bound", ["1950-01-01", "2075-12-31"])
    def test_a_two_digit_year_bound_outside_its_years_is_an_error(self, bound: str):
        births = ["23.10.55", "01.02.71", "15.06.99", "30.11.03"] * 5
        with pytest.raises(ParameterError, match=r"is outside 1969 to 2068.*00 to 68 as 2000 to 2068"):
            _resolve({"dob": births}, {"dob": {"categorical": False, "min_value": bound}})

    def test_evaluate_quality_on_an_inferred_date_column_is_an_error(self):
        dates = [f"2024-01-{day:02d}" for day in range(1, 29)]
        with pytest.raises(ParameterError, match=r"evaluate_quality: true on a datetime column .*inferred as datetime"):
            _resolve({"visit": dates}, {"visit": {"evaluate_quality": True}})

    def test_a_null_pattern_on_an_inferred_date_column_is_an_error(self):
        """Training writes dates with the column's pattern, so a date column can't drop it."""
        dates = [f"2024-01-{day:02d}" for day in range(1, 29)]
        with pytest.raises(
            ParameterError, match=r"pattern: null on a datetime column;.*value_type was inferred as datetime"
        ):
            _resolve({"visit": dates}, {"visit": {"pattern": None}})

    def test_a_percent_pattern_is_a_number_pattern_not_a_date(self):
        percents = [f"{i}%" for i in range(1, 21)] + ["100%"]
        _, settings, _ = _resolve({"rate": percents}, {"rate": {"pattern": "0%"}})
        assert (settings["rate"].value_type, settings["rate"].pattern) == (ValueType.DECIMAL, "0%")

    def test_unit_word_numbers_get_number_bounds(self):
        weights = [f"{150 + i}.1 lbs" for i in range(20)]
        df, settings, profile = _resolve({"w": weights}, {"w": {"max_value": 500}})
        assert (settings["w"].value_type, settings["w"].pattern) == (ValueType.DECIMAL, "0.0' lbs'")
        filled = fill_allowed_values(df, settings, profile)["w"]
        assert (filled.min_value, filled.max_value) == (150.1, 500)

    def test_a_column_read_from_text_becomes_text_when_its_entity_type_needs_it(self):
        phones = [str(5551230000 + i) for i in range(20)]
        classification = Classification(entity_types={"phone": EntityType.PHONE_NUMBER})
        df, settings, profile = _resolve(
            {"phone": phones, "zip": ["2139"] * 20}, {"zip": {"entity_type": "zipcode"}}, classification=classification
        )
        for name, written in (("phone", phones), ("zip", ["2139"] * 20)):
            assert (settings[name].value_type, profile[name].value_type) == (ValueType.TEXT, ValueType.TEXT)
            assert list(df[name]) == written
        assert (settings["phone"].entity_type, settings["phone"].replace) == (EntityType.PHONE_NUMBER, True)

    def test_allowed_entity_types_follow_the_value_type_and_how_it_was_read(self):
        frame = pd.DataFrame({"n": ["5551230000", "5551230001"], "t": ["08:30:00", "11:25:00"]})
        _, from_csv = read_columns(frame, from_text=True)
        _, typed = read_columns(pd.DataFrame({"n": [5551230000, 5551230001]}), from_text=False)
        integer_types = {
            EntityType.UNIQUE_IDENTIFIER,
            EntityType.GENDER,
            EntityType.ETHNIC_BACKGROUND,
            EntityType.OTHER,
        }

        assert allowed_entity_types(typed["n"]) == integer_types
        assert allowed_entity_types(from_csv["n"]) == frozenset(EntityType)
        assert allowed_entity_types(from_csv["n"], fixed_value_type=True) == integer_types
        # A time of day read from a CSV is read as text again to be a date of birth, so it may be one.
        assert from_csv["t"].is_time_only()
        assert EntityType.DATE_OF_BIRTH in allowed_entity_types(from_csv["t"])
        assert EntityType.DATE_OF_BIRTH not in allowed_entity_types(from_csv["t"], fixed_value_type=True)

    def test_an_id_or_coded_gender_stays_integer(self):
        classification = Classification(entity_types={"id": EntityType.UNIQUE_IDENTIFIER, "sex": EntityType.GENDER})
        _, settings, _ = _resolve(
            {"id": list(range(20)), "sex": [i % 2 for i in range(20)]}, classification=classification
        )
        assert settings["id"].value_type == settings["sex"].value_type == ValueType.INTEGER

    def test_formatted_numbers_and_blanks_are_read_back_as_written(self):
        text = pd.DataFrame({"phone": ["$1,234", "$56", ""] * 7})
        df, profile = read_columns(text, from_text=True, locale="en_US")
        assert profile["phone"].value_type == ValueType.INTEGER
        df, profile = read_as_text(df, profile, ["phone"])
        assert profile["phone"].value_type == ValueType.TEXT and profile["phone"].pattern is None
        assert df["phone"].tolist()[:2] == ["$1,234", "$56"] and pd.isna(df["phone"].iloc[2])
        assert profile["phone"].stats is not None and profile["phone"].stats.null_count == 7

    def test_a_value_type_the_user_set_is_not_changed(self):
        classification = Classification(entity_types={"phone": EntityType.PHONE_NUMBER})
        with pytest.raises(
            ParameterError, match=r"phone\.value_type is integer\. Set data\.columns\.phone\.value_type to text"
        ):
            _resolve(
                {"phone": [str(5551230000 + i) for i in range(20)]},
                {"phone": {"value_type": "integer"}},
                classification=classification,
            )

    def test_a_replaced_integer_id_takes_a_digits_only_mask(self):
        ids = [str(10000 + i) for i in range(20)]
        _, settings, _ = _resolve({"id": ids}, {"id": {"entity_type": "unique_identifier", "pattern": "######"}})
        assert settings["id"].value_type == ValueType.INTEGER
        assert [(c.column_name, c.pattern) for c in replacement_plan(settings).columns_to_replace] == [("id", "######")]

    def test_a_mask_with_letters_on_a_replaced_integer_id_is_a_config_error(self):
        with pytest.raises(ParameterError, match=r"pattern 'PT-######' writes more than digits.*value_type: text"):
            _resolve(
                {"id": [str(10000 + i) for i in range(20)]},
                {"id": {"entity_type": "unique_identifier", "pattern": "PT-######"}},
            )

    def test_a_typed_column_its_entity_type_forbids_is_a_config_error(self):
        # Falling back to entity type other would skip replacement and leave the real phone numbers in the data.
        _, profile = read_columns(pd.DataFrame({"phone": [5551230000 + i for i in range(20)]}), from_text=False)
        classification = Classification(entity_types={"phone": EntityType.PHONE_NUMBER})
        with pytest.raises(ParameterError, match=r"classified as phone_number.*stores it as int64.*astype\(str\)"):
            columns_to_read_as_text(profile, {}, classification)

    def test_a_set_pattern_on_an_inferred_other_column_is_a_config_error(self):
        with pytest.raises(ParameterError, match="takes no pattern.*entity_type was inferred as other"):
            _resolve({"id": [f"A{i}" for i in range(20)]}, {"id": {"pattern": "A##"}})

    def test_replace_follows_the_entity_type(self):
        classification = Classification(entity_types={"name": EntityType.FULL_NAME, "sex": EntityType.GENDER})
        _, settings, _ = _resolve(
            {"name": [f"Ann Lee {i}" for i in range(20)], "sex": ["F", "M"] * 10}, classification=classification
        )
        assert settings["name"].replace is True
        # The LLM selects dependencies later, on the replacement plan.
        assert settings["name"].depends_on == []
        assert settings["sex"].replace is False
        assert settings["sex"].categorical is True

    def test_the_ordering_column_is_never_replaced_by_default(self):
        classification = Classification(entity_types={"id": EntityType.UNIQUE_IDENTIFIER})
        _, settings, _ = _resolve(
            {"id": [f"A{i}" for i in range(20)]}, classification=classification, protected=frozenset({"id"})
        )
        assert settings["id"].replace is False

    def test_a_bound_on_an_inferred_categorical_column_is_a_config_error(self):
        with pytest.raises(ParameterError, match="min_value on a categorical column.*categorical was inferred as true"):
            _resolve({"rating": [1, 2, 3] * 10}, {"rating": {"min_value": 0}})

    def test_the_time_series_timestamp_column_is_never_inferred_categorical(self):
        # Ten dates repeated in ten groups would be categorical, but the timestamp column's bounds
        # are where generation starts and stops.
        dates = [f"2024-01-{day:02d}" for day in range(1, 11)] * 10
        _, settings, _ = _resolve({"ts": dates}, {"ts": {"min_value": "2024-01-01"}}, timestamp="ts")
        assert settings["ts"].categorical is False
        assert settings["ts"].min_value == "2024-01-01"
        _, settings, _ = _resolve({"ts": dates}, {"ts": {"categorical": True}}, timestamp="ts")
        assert settings["ts"].categorical is True

    def test_replace_true_on_the_ordering_column_is_a_config_error(self):
        with pytest.raises(ParameterError, match="column that orders records"):
            _resolve(
                {"id": [f"A{i}" for i in range(20)]},
                {"id": {"entity_type": "unique_identifier", "replace": True}},
                protected=frozenset({"id"}),
            )

    def test_text_patterns_are_left_to_the_plan_and_date_patterns_come_from_detection(self):
        classification = Classification(
            entity_types={"id": EntityType.UNIQUE_IDENTIFIER, "dob": EntityType.DATE_OF_BIRTH}
        )
        _, settings, _ = _resolve(
            {"id": [f"A{i:02d}" for i in range(20)], "dob": [f"2000-01-{i + 1:02d}" for i in range(20)]},
            classification=classification,
        )
        # The LLM proposes a replaced text column's pattern later, on the replacement plan.
        assert settings["id"].pattern is None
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
            }
        )
        _, settings, _ = _resolve(
            {
                "name": [f"Ann Lee {i}" for i in range(20)],
                "sex": ["F", "M"] * 10,
                "doctor": ["Dr. A", "Dr. B"] * 10,
                "phone": [f"555-{i:04d}" for i in range(20)],
            },
            {
                "name": {"depends_on": ["sex"]},
                "doctor": {"replace": False},
                "sex": {"sampler_values": {"F": ["female"], "M": ["male"]}},
            },
            classification=classification,
        )
        return with_sampler_values(settings, {})

    def test_lists_exactly_the_replaced_columns_with_their_mapping(self):
        plan = replacement_plan(self._settings())
        assert [spec.column_name for spec in plan.columns_to_replace] == ["name", "phone"]
        assert plan.columns_to_replace[0].depends_on[0].entity_type == EntityType.GENDER
        assert plan.data_to_sampler_value_mapping == {"sex": {"F": ["female"], "M": ["male"]}}

    def test_for_detection_also_lists_auto_columns_but_not_kept_ones(self):
        settings = self._settings()
        settings["phone"] = settings["phone"].model_copy(update={"replace": AUTO_STR})
        assert [spec.column_name for spec in replacement_plan(settings).columns_to_replace] == ["name"]
        plan = replacement_plan(settings, include_auto=True)
        assert [spec.column_name for spec in plan.columns_to_replace] == ["name", "phone"]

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

    def test_date_bounds_keep_the_utc_offset(self):
        stamps = [f"2024-01-{day:02d}T10:00:00+05:00" for day in range(1, 21)]
        df, settings, profile = _resolve({"ts": stamps})
        filled = fill_allowed_values(df, settings, profile)["ts"]
        assert (filled.min_value, filled.max_value) == ("2024-01-01T10:00:00+05:00", "2024-01-20T10:00:00+05:00")


def _schema(df: pd.DataFrame, settings: Mapping[str, ColumnSettings]) -> dict:
    """Build the generation schema as a run does: with the allowed values left ``auto`` measured first."""
    _, profile = read_columns(df, from_text=False)
    profile = finalize_profile(profile, settings=settings)
    return make_json_schema(df, profile, settings=fill_allowed_values(df, settings, profile))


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
        schema = _schema(df, settings)
        assert schema["properties"]["rating"] == {"enum": [1, 2, 3, 4, 5]}
        assert schema["properties"]["age"]["maximum"] == 120
        assert "minimum" not in schema["properties"]["age"]
        assert schema["properties"]["code"]["maxLength"] == 50

    def test_null_enum_values_on_a_categorical_column_allows_any_value(self):
        df = pd.DataFrame({"color": ["red", "green"] * 10})
        schema = _schema(df, _settings({"color": {"enum_values": None}}))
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

    @pytest.mark.parametrize(("value", "accepted"), [("23.10.55", True), ("23.10.85", False)])
    def test_generated_two_digit_years_are_checked_in_the_years_they_read_as(self, value: str, accepted: bool):
        schema = {
            "type": "object",
            DATETIME_PATTERNS_KEY: {"dob": "%d.%m.%y"},
            DATETIME_BOUNDS_KEY: {"dob": ["01.01.00", "31.12.68"]},
        }
        _, error = _parse_and_validate_json(json.dumps({"dob": value}), schema)
        assert (error is None) is accepted
        if not accepted:
            assert error is not None and "00 to 68 as 2000 to 2068" in error[0]

    @pytest.mark.parametrize(("value", "accepted"), [("08:15 AM", True), ("06:59 AM", False)])
    def test_generated_times_are_checked_against_time_bounds(self, value: str, accepted: bool):
        schema = {
            "type": "object",
            DATETIME_PATTERNS_KEY: {"shift": "%I:%M %p"},
            DATETIME_BOUNDS_KEY: {"shift": ["07:00:00", "05:00 PM"]},
        }
        _, error = _parse_and_validate_json(json.dumps({"shift": value}), schema)
        assert (error is None) is accepted
        if not accepted:
            assert error is not None and "is a time outside its allowed range (earliest 07:00:00)" in error[0]
            assert value not in error[0]
