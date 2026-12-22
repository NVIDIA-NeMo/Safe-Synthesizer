# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import datetime
import decimal
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from datasets import Dataset

from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.config.columns import ColumnSettings, ValueType
from nemo_safe_synthesizer.config.replace_pii import EntityType
from nemo_safe_synthesizer.data_processing.dataset_profile import (
    ColumnProfile,
    DatasetProfile,
    apply_value_types,
    convert_replaced_columns,
    datetimes_to_text,
    format_for_output,
    missing_text_values,
    read_columns,
    read_saved_profile,
    restore_input_dtypes,
)
from nemo_safe_synthesizer.data_processing.parquet_io import read_parquet, write_parquet
from nemo_safe_synthesizer.data_processing.record_utils import (
    DATETIME_PATTERNS_KEY,
    _parse_and_validate_json,
    extract_and_validate_records,
    records_to_dataframe,
    records_to_jsonl,
)
from nemo_safe_synthesizer.errors import DataError, ParameterError
from nemo_safe_synthesizer.generation.processors import create_processor


def _read_one(values: list[str], *, locale: str | None = None) -> tuple[pd.Series, ValueType, str | None]:
    """Read one text column and return its values, value type and pattern."""
    df, types = read_columns(pd.DataFrame({"c": values}), from_text=True, locale=locale)
    return df["c"], types["c"].value_type, types["c"].pattern


@pytest.mark.unit
class TestValueTypeRules:
    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            (["", "N/A", ""], ValueType.EMPTY),
            (["12345", "", "-7", "0"], ValueType.INTEGER),
            (["02054", "12345"], ValueType.TEXT),  # a leading zero keeps a ZIP code as text
            (["+1", "2"], ValueType.TEXT),
            (["-0", "1"], ValueType.TEXT),
            (["123456789012345678901", "1"], ValueType.TEXT),  # beyond Int64
            (["12.50", "3", ""], ValueType.DECIMAL),
            (["007.5", "1.0"], ValueType.TEXT),
            (["1.5e3", "2.0"], ValueType.TEXT),
            (["1.1234567890123456", "1.0"], ValueType.TEXT),  # 17 significant digits
            (["2024-01-15", "2024-02-28"], ValueType.DATETIME),
            (["20240115", "20240116"], ValueType.INTEGER),  # all digits: never a date
            (["1/2/2024", "3/4/2024"], ValueType.TEXT),  # unpadded: prints back as 01/02/2024
            (["Ann Lee", "Bob"], ValueType.TEXT),
        ],
    )
    def test_first_matching_rule_wins(self, values: list[str], expected: ValueType) -> None:
        assert _read_one(values)[1] == expected

    def test_integer_keeps_blanks_without_floats(self) -> None:
        values, value_type, _ = _read_one(["12345", "", "7"])
        assert value_type == ValueType.INTEGER
        assert str(values.dtype) == "Int64"
        assert values.tolist() == [12345, pd.NA, 7]

    def test_decimal_saves_most_decimal_places_as_pattern(self) -> None:
        values, value_type, pattern = _read_one(["12.50", "12.5", "3"])
        assert (value_type, pattern, str(values.dtype)) == (ValueType.DECIMAL, "0.00", "Float64")

    def test_text_values_are_kept_as_written(self) -> None:
        values, _, _ = _read_one(["02054", "", "10001"])
        assert values.iloc[0] == "02054"
        assert pd.isna(values.iloc[1])

    def test_datetime_is_stored_as_datetime64_and_saves_format(self) -> None:
        values, value_type, pattern = _read_one(["2024-01-15 10:30:00", "2024-02-28 23:59:59", ""])
        assert (value_type, pattern) == (ValueType.DATETIME, "%Y-%m-%d %H:%M:%S")
        assert pd.api.types.is_datetime64_any_dtype(values)
        assert values.iloc[0] == pd.Timestamp("2024-01-15 10:30:00")
        assert pd.isna(values.iloc[2])

    def test_iso_offsets_round_trip_with_extended_z(self) -> None:
        values, value_type, pattern = _read_one(["2024-01-02T10:30:00+05:00", "2024-01-03T11:00:00+05:00"])
        assert (value_type, pattern) == (ValueType.DATETIME, "%Y-%m-%dT%H:%M:%S%!z")
        assert values.iloc[0] == pd.Timestamp("2024-01-02 10:30:00+05:00")

    def test_mixed_utc_offsets_stay_text(self) -> None:
        # One datetime64 column can't keep each value's own offset.
        assert _read_one(["2024-01-02T10:30:00+05:00", "2024-01-02T10:30:00Z"])[1] == ValueType.TEXT

    def test_iso_dates_with_small_days_are_not_ambiguous(self) -> None:
        # pandas also proposes %Y-%d-%m for these; no locale writes dates that way.
        assert _read_one(["2024-01-02", "2024-03-04"])[2] == "%Y-%m-%d"

    @pytest.mark.parametrize(
        ("locale", "value_type", "pattern"),
        [
            (None, ValueType.TEXT, None),
            ("en_US", ValueType.DATETIME, "%m/%d/%Y"),
            ("de_DE", ValueType.DATETIME, "%d/%m/%Y"),
            ("en-GB.UTF-8", ValueType.DATETIME, "%d/%m/%Y"),
            ("en", ValueType.DATETIME, "%m/%d/%Y"),  # CLDR's short date for en is M/d/yy
            # A short date that starts with the year says nothing; the medium date decides.
            ("en_CA", ValueType.DATETIME, "%m/%d/%Y"),  # y-MM-dd, then MMM d, y
            ("sv_SE", ValueType.DATETIME, "%d/%m/%Y"),  # y-MM-dd, then d MMM y
            ("ja_JP", ValueType.TEXT, None),  # every format starts with the year
            ("xx_nope", ValueType.TEXT, None),  # unknown locale: can't tell
        ],
    )
    def test_ambiguous_day_and_month_follow_locale(
        self, locale: str | None, value_type: ValueType, pattern: str | None
    ) -> None:
        assert _read_one(["01/02/2024", "03/04/2024", "12/11/2024"], locale=locale)[1:] == (value_type, pattern)

    def test_unambiguous_day_first_needs_no_locale(self) -> None:
        assert _read_one(["13/02/2024", "01/03/2024"])[1:] == (ValueType.DATETIME, "%d/%m/%Y")

    @pytest.mark.parametrize(
        ("values", "pattern"),
        [
            (["11:25:00", "23:05:00", "07:45:00"], "%H:%M:%S"),
            (["9:05", "13:45"], "%-H:%M"),
            (["9:05 AM", "1:45 PM"], "%-I:%M %p"),
            (["11:25:00.123456", "01:00:00.000000"], "%H:%M:%S.%f"),
            (["12:34", "75:20"], None),  # minutes past 59 hours: not a time of day
            (["11:25:00", "2024-01-02"], None),
        ],
    )
    def test_times_without_a_date_get_a_time_only_pattern(self, values: list[str], pattern: str | None) -> None:
        value_type = ValueType.TEXT if pattern is None else ValueType.DATETIME
        assert _read_one(values)[1:] == (value_type, pattern)

    @pytest.mark.parametrize(
        ("values", "locale", "value_type", "pattern"),
        [
            (["1/2/1980", "12/25/1980", "3/14/1975"], None, ValueType.DATETIME, "%-m/%-d/%Y"),
            # Padded and unpadded formats both print these back; the padded one is kept.
            (["12/25/1980", "11/30/1980"], None, ValueType.DATETIME, "%m/%d/%Y"),
            (["12/5/1980", "11/30/1980"], None, ValueType.DATETIME, "%m/%-d/%Y"),
            (["25/1/1980", "3/12/1980"], None, ValueType.DATETIME, "%-d/%-m/%Y"),
            (["1/2/1980", "3/4/1980"], None, ValueType.TEXT, None),
            (["1/2/1980", "3/4/1980"], "en_US", ValueType.DATETIME, "%-m/%-d/%Y"),
            (["1/2/1980", "3/4/1980"], "en_GB", ValueType.DATETIME, "%-d/%-m/%Y"),
            (["1/2/1980 9:05", "12/25/1980 13:45"], None, ValueType.DATETIME, "%-m/%-d/%Y %-H:%M"),
        ],
    )
    def test_unpadded_dates_get_unpadded_directives(
        self, values: list[str], locale: str | None, value_type: ValueType, pattern: str | None
    ) -> None:
        assert _read_one(values, locale=locale)[1:] == (value_type, pattern)

    @pytest.mark.parametrize(
        ("values", "locale", "value_type", "pattern"),
        [
            (["23.10.55", "01.02.80", "30.12.61"], None, ValueType.DATETIME, "%d.%m.%y"),
            (["10/23/55", "1/2/80"], None, ValueType.DATETIME, "%-m/%-d/%y"),
            (["55-10-23", "80-02-01"], None, ValueType.DATETIME, "%y-%m-%d"),
            # Day and month can swap, so the locale picks; the year-first reading is dropped.
            (["01.02.03", "04.05.06"], None, ValueType.TEXT, None),
            (["01.02.03", "04.05.06"], "de_DE", ValueType.DATETIME, "%d.%m.%y"),
            (["23.10.55", "23.10.1955"], None, ValueType.TEXT, None),
        ],
    )
    def test_two_digit_years_get_a_two_digit_year_directive(
        self, values: list[str], locale: str | None, value_type: ValueType, pattern: str | None
    ) -> None:
        assert _read_one(values, locale=locale)[1:] == (value_type, pattern)

    def test_two_digit_years_follow_pythons_century_rule(self) -> None:
        values, _, _ = _read_one(["14.03.68", "14.03.69"])
        assert values.dt.year.tolist() == [2068, 1969]

    def test_mixed_formats_stay_text(self) -> None:
        assert _read_one(["2024-01-15", "01/15/2024"])[1] == ValueType.TEXT


@pytest.mark.unit
@pytest.mark.unit
class TestJsonText:
    """Lists and dicts, and JSON text in a CSV, are TEXT holding JSON; ``holds_json`` marks them."""

    def test_lists_and_dicts_are_text_holding_json(self) -> None:
        df = pd.DataFrame({"tags": pd.Series([["a", 1], {"k": "v"}, None, np.array([1, 2])], dtype=object)})
        converted, profile = read_columns(df, from_text=False)
        assert profile["tags"].value_type == ValueType.TEXT
        assert profile["tags"].holds_json
        assert converted["tags"].tolist()[:2] == ['["a",1]', '{"k":"v"}']
        assert converted["tags"].iloc[3] == "[1,2]"
        assert pd.isna(converted["tags"].iloc[2])

    def test_a_jsonl_list_column_is_text_holding_json(self, tmp_path: Path) -> None:
        path = tmp_path / "people.jsonl"
        path.write_text('{"tags": ["a", "b"], "n": 1}\n{"tags": {"k": 1}, "n": 2}\n')
        converted, profile = read_columns(pd.read_json(path, lines=True), from_text=False)
        assert profile["tags"].value_type == ValueType.TEXT
        assert profile["tags"].holds_json
        assert converted["tags"].tolist() == ['["a","b"]', '{"k":1}']

    def test_json_text_in_a_csv_is_text_holding_json(self) -> None:
        converted, profile = read_columns(pd.DataFrame({"c": ['["a"]', ' {"k": 1}', ""]}), from_text=True)
        assert profile["c"].value_type == ValueType.TEXT
        assert profile["c"].holds_json
        assert converted["c"].tolist()[:2] == ['["a"]', ' {"k": 1}']

    @pytest.mark.parametrize("values", [['["a"]', "plain"], ['["a"]', '"quoted"'], ['["a"]', "[broken"]])
    def test_json_next_to_other_text_does_not_hold_json(self, values: list[str]) -> None:
        _, profile = read_columns(pd.DataFrame({"c": values}), from_text=True)
        assert profile["c"].value_type == ValueType.TEXT
        assert not profile["c"].holds_json

    def test_lists_next_to_other_values_are_text(self) -> None:
        _, profile = read_columns(pd.DataFrame({"m": pd.Series([[1], "x", None], dtype=object)}), from_text=False)
        assert profile["m"].value_type == ValueType.TEXT
        assert not profile["m"].holds_json

    def test_generated_json_text_stays_text(self) -> None:
        df = pd.DataFrame({"tags": pd.Series([["a"], {"k": "v"}], dtype=object)})
        _, profile = read_columns(df, from_text=False)
        generated = pd.DataFrame({"tags": ['[3,"b"]', '{"z":null}', None]}, dtype=object)
        restored = restore_input_dtypes(apply_value_types(generated, profile), profile)
        assert restored["tags"].tolist()[:2] == ['[3,"b"]', '{"z":null}']
        assert format_for_output(restored, profile)["tags"].tolist()[:2] == ['[3,"b"]', '{"z":null}']


@pytest.mark.unit
class TestFormattedNumbers:
    @pytest.mark.parametrize(
        ("values", "locale", "value_type", "pattern", "numbers"),
        [
            (["$1,234.50", "$5", ""], None, ValueType.DECIMAL, "$#,##0.00", [1234.5, 5.0, pd.NA]),
            (["$1,234,567", "$5"], None, ValueType.INTEGER, "$#,##0", [1234567, 5]),
            (["12%", "5.5%"], None, ValueType.DECIMAL, "0.0%", [0.12, 0.055]),
            (["1.5E3", "2.0E-1"], None, ValueType.DECIMAL, "0.0E0", [1500.0, 0.2]),
            (["1.23E+05", "4.50E-03"], None, ValueType.DECIMAL, "0.00E+00", [123000.0, 0.0045]),
            (["(5.00)", "1,234.00"], None, ValueType.DECIMAL, "#,##0.00;(#,##0.00)", [-5.0, 1234.0]),
            (["1.234", "5"], "de_DE", ValueType.INTEGER, "#,##0", [1234, 5]),
            (["1,5", "2,25"], "de_DE", ValueType.DECIMAL, "0.00", [1.5, 2.25]),
        ],
    )
    def test_formatted_numbers_are_numbers(
        self, values: list[str], locale: str | None, value_type: ValueType, pattern: str, numbers: list[object]
    ) -> None:
        converted, got_value_type, got_pattern = _read_one(values, locale=locale)
        assert (got_value_type, got_pattern) == (value_type, pattern)
        expected = pd.Series(numbers, dtype="Int64" if value_type == ValueType.INTEGER else "Float64", name="c")
        pd.testing.assert_series_equal(converted, expected)

    @pytest.mark.parametrize(
        ("values", "locale"),
        [
            (["1,234", "5,678"], None),  # 1234 in English, 1.234 in German
            (["Q1", "Q2"], None),
            (["1.5", "2.25"], "de_DE"),  # in German, 1.5 is not a number
        ],
    )
    def test_ambiguous_or_coded_values_stay_text(self, values: list[str], locale: str | None) -> None:
        assert _read_one(values, locale=locale)[1] == ValueType.TEXT

    def test_dot_decimal_locale_keeps_plain_decimal_rule(self) -> None:
        assert _read_one(["1.5", "2.25"], locale="en_US")[1:] == (ValueType.DECIMAL, "0.00")


@pytest.mark.unit
class TestMissingValues:
    def test_default_na_strings_count_as_missing(self) -> None:
        values, value_type, _ = _read_one(["1", "N/A", "None", "nan", ""])
        assert value_type == ValueType.INTEGER
        assert values.isna().sum() == 4

    def test_keep_default_na_false_counts_nothing_as_missing(self) -> None:
        # As in pandas, an empty cell is then the value "".
        missing = missing_text_values(keep_default_na=False)
        df, types = read_columns(pd.DataFrame({"c": ["1", "N/A", ""]}), from_text=True, missing_values=missing)
        assert types["c"].value_type == ValueType.TEXT
        assert df["c"].tolist() == ["1", "N/A", ""]

    def test_user_na_values_add_to_defaults(self) -> None:
        missing = missing_text_values(["-"]).for_column("c")
        assert {"-", "N/A"} <= missing

    def test_per_column_na_values_apply_to_their_column(self) -> None:
        missing = missing_text_values({"age": ["-999"]})
        df, profile = read_columns(
            pd.DataFrame({"age": ["30", "-999"], "score": ["5", "-999"]}), from_text=True, missing_values=missing
        )
        assert df["age"].isna().tolist() == [False, True]
        assert df["score"].tolist() == [5, -999]
        assert profile.missing_text.by_column == {"age": ["-999", "-999.0"]}

    def test_generated_missing_texts_count_as_missing(self) -> None:
        _, profile = read_columns(pd.DataFrame({"name": ["Ann", "", "Bo"]}), from_text=True)
        generated = pd.DataFrame({"name": ["", "None", "Cy"]}, dtype=object)
        assert apply_value_types(generated, profile)["name"].isna().tolist() == [True, True, False]


@pytest.mark.unit
class TestStats:
    def test_counts(self) -> None:
        _, types = read_columns(pd.DataFrame({"c": ["a b", "a b", "c", "", "d e f"]}), from_text=True)
        stats = types["c"].stats
        assert stats is not None
        assert (stats.non_null_count, stats.null_count, stats.unique_count, stats.singleton_count) == (4, 1, 3, 2)
        assert stats.mean_spaces == pytest.approx(1.0)


@pytest.mark.unit
class TestTypedInputs:
    def test_category_columns_convert_to_base_type_and_restore(self) -> None:
        df = pd.DataFrame(
            {
                "label": pd.Categorical(["a", "b", "a"]),
                "code": pd.Categorical([1, 2, 1]),
                "digits": pd.Categorical(["1", "2", "3"]),
            }
        )
        converted, types = read_columns(df, from_text=False)
        assert not any(isinstance(dtype, pd.CategoricalDtype) for dtype in converted.dtypes)
        assert [types[name].input_dtype for name in df.columns] == ["category"] * 3
        assert types["digits"].value_type == ValueType.INTEGER
        # A value the input lacked is kept, not turned into a blank.
        synthetic = pd.concat([converted, pd.DataFrame({"label": ["z"], "code": [3], "digits": [4]})])
        restored = restore_input_dtypes(apply_value_types(synthetic, types), types)
        assert all(isinstance(dtype, pd.CategoricalDtype) for dtype in restored.dtypes)
        assert restored["label"].tolist()[-1] == "z"
        assert restored["digits"].tolist() == ["1", "2", "3", "4"]

    def test_numeric_columns_get_nullable_dtypes_and_datetimes_keep_theirs(self) -> None:
        df = pd.DataFrame(
            {
                "n": [1, 2, 3],
                "x": [1.5, np.nan, 2.0],
                "flag": [True, False, True],
                "when": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            }
        )
        converted, types = read_columns(df, from_text=False)
        expected = df.assign(n=df["n"].astype("Int64"), x=df["x"].astype("Float64"), flag=["True", "False", "True"])
        pd.testing.assert_frame_equal(converted, expected)
        assert [types[name].value_type for name in df.columns] == [
            ValueType.INTEGER,
            ValueType.DECIMAL,
            ValueType.TEXT,
            ValueType.DATETIME,
        ]
        pd.testing.assert_frame_equal(restore_input_dtypes(converted, types), df)

    def test_typed_columns_set_to_text_are_written_out_as_text(self) -> None:
        df = pd.DataFrame(
            {
                "phone": [2139, 5551234],
                "code": pd.Categorical([1, 2]),
                "when": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            }
        )
        settings = {name: ColumnSettings(value_type=ValueType.TEXT) for name in df.columns}

        converted, types = read_columns(df, from_text=False, settings=settings)
        restored = restore_input_dtypes(apply_value_types(converted, types), types)

        assert restored["phone"].tolist() == ["2139", "5551234"]
        assert restored["code"].tolist() == ["1", "2"]
        assert isinstance(restored["code"].dtype, pd.CategoricalDtype)
        assert restored["when"].tolist() == ["2024-01-01", "2024-01-02"]

    def test_category_columns_with_blanks_keep_their_values(self) -> None:
        df = pd.DataFrame(
            {
                "code": pd.Categorical([1, 2, None]),
                "flag": pd.Categorical([True, False, None]),
            }
        )
        converted, types = read_columns(df, from_text=False)
        assert types["code"].value_type == ValueType.INTEGER
        assert str(converted["code"].dtype) == "Int64"
        assert converted["flag"].tolist()[:2] == ["True", "False"]
        assert pd.isna(converted["flag"].iloc[2])
        restored = restore_input_dtypes(apply_value_types(converted, types), types)
        assert list(restored["flag"].cat.categories) == [False, True]

    @pytest.mark.parametrize(
        ("flags", "restored_dtype"),
        [
            (pd.Series([True, False, None], dtype=object), "object"),
            (pd.array([True, False, None], dtype="boolean"), "boolean"),
        ],
    )
    def test_booleans_with_blanks_are_text_and_come_back_as_booleans(self, flags: object, restored_dtype: str) -> None:
        converted, types = read_columns(pd.DataFrame({"flag": flags}), from_text=False)
        assert types["flag"].value_type == ValueType.TEXT
        assert converted["flag"].tolist()[:2] == ["True", "False"]
        assert pd.isna(converted["flag"].iloc[2])
        restored = restore_input_dtypes(converted, types)["flag"]
        assert str(restored.dtype) == restored_dtype
        assert restored.tolist()[:2] == [True, False]
        assert pd.isna(restored.iloc[2])

    def test_csv_yes_and_no_stay_as_written(self) -> None:
        converted, types = read_columns(pd.DataFrame({"ok": ["Yes", "No", "true"]}), from_text=True)
        assert types["ok"].value_type == ValueType.TEXT
        assert converted["ok"].tolist() == ["Yes", "No", "true"]

    def test_string_dtype_blanks_become_nan(self) -> None:
        converted, _ = read_columns(pd.DataFrame({"s": pd.array(["x", None], dtype="string")}), from_text=False)
        assert converted["s"].dtype == object
        assert converted["s"].iloc[1] is not pd.NA
        assert pd.isna(converted["s"].iloc[1])

    def test_mixed_object_column_becomes_text(self) -> None:
        converted, types = read_columns(pd.DataFrame({"m": [1, "a", None]}), from_text=False)
        assert types["m"].value_type == ValueType.TEXT
        assert converted["m"].tolist()[:2] == ["1", "a"]

    def test_input_is_not_changed(self) -> None:
        df = pd.DataFrame({"c": ["1", "2"]})
        read_columns(df, from_text=True)
        assert df["c"].tolist() == ["1", "2"]


@pytest.mark.unit
class TestRoundTrips:
    def test_csv_output_matches_input_text(self) -> None:
        text = pd.DataFrame(
            {
                "zip": ["02054", "10001", ""],
                "id": ["12345", "", "7"],
                "price": ["12.50", "3.00", "0.25"],
                "day": ["2024-01-15", "2024-02-28", ""],
            }
        )
        df, types = read_columns(text, from_text=True)
        written = format_for_output(df, types).to_csv(index=False)
        assert written == text.to_csv(index=False)

    @pytest.mark.parametrize(
        ("columns", "locale"),
        [
            (
                {
                    "price": ["$1,234.50", "$5.00", ""],
                    "count": ["1,234,567", "5", "12"],
                    "rate": ["12.5%", "5.0%", "0.1%"],
                    "balance": ["(5.00)", "1,234.00", "0.25"],
                    "weight": ["163.1 lbs", "5.0 lbs", "230.2 lbs"],
                },
                None,
            ),
            (
                {"price": ["1.234,50 €", "5,00 €", ""], "count": ["1.234", "5", "12"], "x": ["1,50", "2,25", ""]},
                "de_DE",
            ),
        ],
    )
    def test_formatted_numbers_written_back(self, columns: dict[str, list[str]], locale: str | None) -> None:
        text = pd.DataFrame(columns)
        df, types = read_columns(text, from_text=True, locale=locale)
        written = format_for_output(df, types).to_csv(index=False)
        assert written == text.to_csv(index=False)

    def test_generated_numbers_written_in_pattern(self) -> None:
        _, types = read_columns(pd.DataFrame({"price": ["$1,234.50", "$5"]}), from_text=True)
        generated = apply_value_types(pd.DataFrame({"price": [98765.4, np.nan]}), types)
        assert format_for_output(generated, types)["price"].tolist()[0] == "$98,765.40"

    def test_text_input_dataframe_gets_its_text_back(self) -> None:
        df = pd.DataFrame({"price": ["1.234,50 €", "5,00 €"]})
        converted, types = read_columns(df, from_text=False, locale="de_DE")
        assert str(converted["price"].dtype) == "Float64"
        restored = restore_input_dtypes(apply_value_types(converted, types), types)
        assert restored["price"].tolist() == ["1.234,50 €", "5,00 €"]

    def test_generated_records_get_input_dtypes(self) -> None:
        _, types = read_columns(
            pd.DataFrame({"id": ["1", ""], "price": ["1.50", "2"], "zip": ["02054", "1"]}), from_text=True
        )
        generated = records_to_dataframe(
            [{"id": 3.0, "price": 2, "zip": "00123"}, {"id": None, "price": 2.5, "zip": None}]
        )
        typed = apply_value_types(generated, types)
        assert str(typed["id"].dtype) == "Int64"
        assert typed["id"].tolist() == [3, pd.NA]
        assert str(typed["price"].dtype) == "Float64"
        assert typed["zip"].iloc[0] == "00123"

    def test_parquet_keeps_dtypes(self, tmp_path: Path) -> None:
        df, _ = read_columns(
            pd.DataFrame({"id": ["1", ""], "price": ["1.5", "2"], "zip": ["02054", ""]}), from_text=True
        )
        write_parquet(df, tmp_path / "split.parquet")
        pd.testing.assert_frame_equal(read_parquet(tmp_path / "split.parquet"), df)

    def test_profile_is_saved_with_the_training_split(self, tmp_path: Path) -> None:
        df, types = read_columns(
            pd.DataFrame({"day": ["2024-01-15", ""], "n": ["N/A", "1"]}), from_text=True, locale="en_US"
        )
        write_parquet(df, tmp_path / "training.parquet", metadata=types.stored_form())
        rebuilt = read_saved_profile(tmp_path / "training.parquet")
        assert rebuilt is not None and rebuilt.locale == "en_US"
        assert rebuilt == types.model_copy(
            update={"columns": [column.model_copy(update={"stats": None}) for column in types.columns]}
        )
        pd.testing.assert_frame_equal(read_parquet(tmp_path / "training.parquet"), df)

    def test_no_saved_profile(self, tmp_path: Path) -> None:
        write_parquet(pd.DataFrame({"c": [1]}), tmp_path / "training.parquet")
        assert read_saved_profile(tmp_path / "training.parquet") is None
        assert read_saved_profile(tmp_path / "missing.parquet") is None

    def test_saved_profile_keeps_entity_types_and_flags(self, tmp_path: Path) -> None:
        text = pd.DataFrame({"day": ["2024-01-15T10:00:00+05:00", "N/A"], "sex": ["F", "M"]})
        df, profile = read_columns(text, from_text=True, missing_values=missing_text_values(["N/A"]))
        decided = profile.model_copy(
            update={
                "columns": [
                    profile["day"].model_copy(update={"evaluate_quality": False}),
                    profile["sex"].model_copy(update={"entity_type": EntityType.GENDER, "categorical": True}),
                ]
            }
        )
        write_parquet(df, tmp_path / "training.parquet", metadata=decided.stored_form())

        rebuilt = read_saved_profile(tmp_path / "training.parquet")

        # Everything comes back as saved but the counts.
        assert rebuilt == decided.model_copy(
            update={"columns": [column.model_copy(update={"stats": None}) for column in decided.columns]}
        )
        assert rebuilt is not None
        assert rebuilt["day"].utc_offset == "+05:00"
        # Parquet reads the fixed offset back as an equal pytz offset, as it did before the metadata.
        pd.testing.assert_frame_equal(read_parquet(tmp_path / "training.parquet"), df, check_dtype=False)

    def test_dates_write_back_as_input_text(self, tmp_path: Path) -> None:
        text = pd.DataFrame({"day": ["01/15/2024", ""], "at": ["2024-01-02T10:30:00Z", "2024-01-03T10:30:00Z"]})
        df, types = read_columns(text, from_text=True, locale="en_US")
        assert datetimes_to_text(df, types).fillna("").equals(text)
        # Parquet keeps the dates and their offset.
        write_parquet(df, tmp_path / "split.parquet")
        assert datetimes_to_text(read_parquet(tmp_path / "split.parquet"), types).fillna("").equals(text)

    def test_unpadded_dates_write_back_as_input_text(self) -> None:
        text = pd.DataFrame({"day": ["1/2/1980", "12/25/1980", ""], "at": ["1/2/1980 9:05", "3/14/1975 13:45", ""]})
        df, types = read_columns(text, from_text=True)
        assert types["day"].pattern == "%-m/%-d/%Y"
        assert format_for_output(df, types).to_csv(index=False) == text.to_csv(index=False)

    def test_two_digit_years_write_back_as_input_text(self) -> None:
        text = pd.DataFrame({"dob": ["23.10.55", "01.02.80", "", "14.03.68"]})
        df, types = read_columns(text, from_text=True)
        assert types["dob"].pattern == "%d.%m.%y"
        assert format_for_output(df, types).to_csv(index=False) == text.to_csv(index=False)

    def test_times_are_given_to_users_as_times_and_written_as_the_input_wrote_them(self) -> None:
        text = pd.DataFrame({"t": ["9:05", "13:45", ""], "day": ["2024-01-02", "2024-01-03", ""]})
        df, types = read_columns(text, from_text=True)
        assert types["t"].is_time_only() and not types["day"].is_time_only()
        restored = restore_input_dtypes(df, types)
        assert restored["t"].tolist() == [datetime.time(9, 5), datetime.time(13, 45), None]
        assert restored["day"].tolist()[0] == pd.Timestamp("2024-01-02")
        assert format_for_output(df, types).to_csv(index=False) == text.to_csv(index=False)

    def test_a_set_unpadded_pattern_reads_and_writes_values(self) -> None:
        column = ColumnProfile(name="at", value_type=ValueType.DATETIME, pattern="%-m/%-d/%Y %-I:%M %p")
        profile = DatasetProfile(columns=[column])
        typed = apply_value_types(pd.DataFrame({"at": ["1/2/1980 9:05 AM", "12/25/1980 12:30 PM", None]}), profile)
        assert typed["at"].tolist()[:2] == [pd.Timestamp("1980-01-02 09:05"), pd.Timestamp("1980-12-25 12:30")]
        assert format_for_output(typed, profile)["at"].tolist()[:2] == ["1/2/1980 9:05 AM", "12/25/1980 12:30 PM"]

    def test_generated_dates_parse_with_pattern(self) -> None:
        _, types = read_columns(pd.DataFrame({"day": ["01/15/2024", "02/28/2024"]}), from_text=True, locale="en_US")
        typed = apply_value_types(pd.DataFrame({"day": ["03/01/2024", "02/30/2024", None]}), types)
        assert typed["day"].iloc[0] == pd.Timestamp("2024-03-01")
        assert typed["day"].iloc[1:].isna().all()  # February 30 can't be read

    def test_datetime_parses_with_pattern(self) -> None:
        df, types = read_columns(pd.DataFrame({"t": ["2024-01-02T10:30:00Z", "2024-01-03T10:30:00Z"]}), from_text=True)
        parsed = types["t"].parse_datetimes(df["t"])
        assert parsed.iloc[0] == pd.Timestamp("2024-01-02 10:30:00", tz="UTC")


@pytest.mark.unit
class TestModelText:
    """Integer columns with blanks reach the model as integers, not as 12345.0."""

    def test_records_to_jsonl_keeps_integers(self) -> None:
        assert records_to_jsonl({"id": [12345, None]}) == '{"id":12345}\n{"id":null}\n'

    def test_schema_types_nullable_integers(self, measured_schema) -> None:
        df = pd.DataFrame({"id": pd.array(list(range(100)) + [None], dtype="Int64")})
        assert measured_schema(df)["properties"]["id"]["type"] == ["integer", "null"]


@pytest.mark.unit
class TestGeneratedDates:
    """Generation rejects a record whose date doesn't parse with its column's pattern."""

    _SCHEMA = {
        "type": "object",
        "properties": {"day": {"type": "string"}},
        DATETIME_PATTERNS_KEY: {"day": "%m/%d/%Y"},
    }

    def test_valid_date_is_kept(self) -> None:
        response = extract_and_validate_records('{"day": "02/28/2024"}\n', self._SCHEMA)
        assert [record.parsed for record in response.records] == [{"day": "02/28/2024"}]

    def test_impossible_date_is_rejected_without_its_value_in_the_error(self) -> None:
        response = extract_and_validate_records('{"day": "02/30/2024"}\n', self._SCHEMA)
        record = response.records[0]
        assert record.parsed is None
        assert record.error is not None
        assert record.error[1] == "Invalid date"
        assert "02/30" not in record.error[0]

    def test_unpadded_pattern_checks_generated_dates(self) -> None:
        schema = {"type": "object", "properties": {"day": {"type": "string"}}}
        processor = create_processor(
            schema, MagicMock(), SafeSynthesizerParameters(), datetime_patterns={"day": "%-m/%-d/%Y"}
        )
        assert processor.schema[DATETIME_PATTERNS_KEY] == {"day": "%m/%d/%Y"}
        response = extract_and_validate_records('{"day": "2/28/2024"}\n{"day": "2/30/2024"}\n', processor.schema)
        assert [record.parsed for record in response.records] == [{"day": "2/28/2024"}, None]

    def test_processor_schema_gets_patterns_but_generation_schema_does_not(self) -> None:
        schema = {"type": "object", "properties": {"day": {"type": "string"}}}
        config = SafeSynthesizerParameters()
        processor = create_processor(schema, MagicMock(), config, datetime_patterns={"day": "%m/%d/%Y"})
        assert processor.schema[DATETIME_PATTERNS_KEY] == {"day": "%m/%d/%Y"}
        assert DATETIME_PATTERNS_KEY not in schema


@pytest.mark.unit
class TestProfileShape:
    """The profile has every field; entity_type and the three flags keep their defaults until code fills them."""

    def test_unfilled_fields_keep_their_defaults(self) -> None:
        _, profile = read_columns(pd.DataFrame({"c": ["a", "b"]}), from_text=True)
        column = profile["c"]
        assert (column.entity_type, column.categorical, column.evaluate_quality) == (EntityType.OTHER, False, True)

    def test_stored_form_leaves_out_only_the_counts(self) -> None:
        _, profile = read_columns(pd.DataFrame({"c": ["1", "2"]}), from_text=True)
        changed = profile.model_copy(
            update={
                "columns": [
                    profile["c"].model_copy(
                        update={"entity_type": EntityType.GENDER, "categorical": True, "holds_json": True}
                    )
                ]
            }
        )
        (stored,) = changed.stored_form().values()
        column = json.loads(stored)["columns"][0]
        assert set(column) == set(ColumnProfile.model_fields) - {"stats"}
        assert (column["entity_type"], column["categorical"], column["holds_json"]) == ("gender", True, True)


@pytest.mark.unit
class TestReplacedColumns:
    """PII replacement never changes a column's value type; the replaced values are read in that type."""

    def _profile(self) -> tuple[pd.DataFrame, DatasetProfile]:
        return read_columns(
            pd.DataFrame(
                {
                    "patient_id": ["10001", "10002", "10003"],
                    "dob": ["11/18/1982", "01/30/1990", "12/25/1975"],
                    "visits": ["1", "2", "3"],
                }
            ),
            from_text=True,
        )

    def _with(self, **columns: list[str]) -> pd.DataFrame:
        return pd.DataFrame({"patient_id": ["1", "2", "3"], "dob": ["11/18/1982"] * 3, "visits": ["1"] * 3} | columns)

    @pytest.mark.parametrize("fakes", [["94333", "99685", "12345"], ["04333", "99685", "12345"]])
    @pytest.mark.parametrize("plan_pattern", ["#####", "1####", None])
    def test_an_integer_column_stays_integer(self, fakes: list[str], plan_pattern: str | None) -> None:
        original, profile = self._profile()
        patterns = {} if plan_pattern is None else {"patient_id": plan_pattern}
        df = convert_replaced_columns(
            self._with(patient_id=fakes), original, profile, {"patient_id"}, plan_patterns=patterns
        )
        assert str(df["patient_id"].dtype) == "Int64"
        assert df["patient_id"].tolist() == [int(fake) for fake in fakes]
        # Untouched columns come from the original frame, not parsed back from replacement's text.
        pd.testing.assert_series_equal(df["dob"], original["dob"])
        pd.testing.assert_series_equal(df["visits"], original["visits"])

    @pytest.mark.parametrize(
        ("fakes", "plan_pattern", "message"),
        [
            (["PT-45650", "PT-00017", "PT-91204"], "PT-#####", "pattern 'PT-#####' wrote values that aren't integer"),
            (["ab", "cd", "ef"], None, "Replacement wrote values that aren't integer"),
        ],
    )
    def test_values_an_integer_column_cant_hold_are_an_error(
        self, fakes: list[str], plan_pattern: str | None, message: str
    ) -> None:
        original, profile = self._profile()
        patterns = {} if plan_pattern is None else {"patient_id": plan_pattern}
        with pytest.raises(ParameterError, match=message):
            convert_replaced_columns(
                self._with(patient_id=fakes), original, profile, {"patient_id"}, plan_patterns=patterns
            )

    @pytest.mark.parametrize(
        ("dob", "plan_patterns"),
        [
            (["1982-11-19", "1990-01-31", "1975-12-26"], {"dob": "%Y-%m-%d"}),
            # Without a plan format, replacement writes ISO 8601 dates.
            (["1982-11-19", "1990-01-31", "1975-12-26"], {}),
            (["11/19/1982", "01/31/1990", "12/26/1975"], {"dob": "%m/%d/%Y"}),
        ],
    )
    def test_dates_are_written_in_the_columns_own_format(self, dob: list[str], plan_patterns: dict[str, str]) -> None:
        original, profile = self._profile()
        df = convert_replaced_columns(self._with(dob=dob), original, profile, {"dob"}, plan_patterns=plan_patterns)
        assert pd.api.types.is_datetime64_any_dtype(df["dob"])
        assert format_for_output(df, profile)["dob"].tolist() == ["11/19/1982", "01/31/1990", "12/26/1975"]

    def test_a_typed_integer_column_gets_its_dtype_back(self) -> None:
        original, profile = read_columns(pd.DataFrame({"id": [104523, 220931]}), from_text=False)
        df = convert_replaced_columns(
            pd.DataFrame({"id": ["045123", "330412"]}), original, profile, {"id"}, plan_patterns={"id": "######"}
        )
        restored = restore_input_dtypes(df, profile)["id"]
        assert (str(restored.dtype), restored.tolist()) == ("int64", [45123, 330412])

    def test_replaced_formatted_numbers_keep_their_pattern(self) -> None:
        df, profile = read_columns(pd.DataFrame({"price": ["1.234,50 €", "2,00 €"]}), from_text=True, locale="de_DE")
        replaced = df.assign(price=pd.Series([4321.5, 7.0], dtype="Float64"))
        converted = convert_replaced_columns(replaced, df, profile, {"price"})
        output = format_for_output(converted, profile)
        assert output["price"].tolist() == ["4.321,50 €", "7,00 €"]


@pytest.mark.unit
class TestGeneratedEdgeCases:
    def test_integers_beyond_64_bits_are_rejected(self) -> None:
        schema = {"type": "object", "properties": {"id": {"type": ["integer", "null"]}}}
        record, error = _parse_and_validate_json(json.dumps({"id": 2**64}), schema)
        assert record is None
        assert error is not None and "64-bit" in error[0]

    def test_one_bad_text_value_leaves_other_columns_typed(self) -> None:
        normalized = records_to_dataframe([{"id": 13.0, "name": "ok"}, {"id": 4.0, "name": "\ud800"}])
        assert normalized["id"].tolist() == [13.0, 4.0]

    def test_text_that_isnt_a_whole_number_becomes_blank_in_an_integer_column(self) -> None:
        _, profile = read_columns(pd.DataFrame({"id": ["1", "2"]}), from_text=True)
        converted = apply_value_types(pd.DataFrame({"id": ["13.0", "4", "oops"]}, dtype=object), profile)
        assert str(converted["id"].dtype) == "Int64"
        assert converted["id"].tolist() == [pd.NA, 4, pd.NA]

    def test_generated_integers_beyond_int64_stay_whole_numbers(self) -> None:
        # Such as hashes in a uint64 input column.
        _, profile = read_columns(pd.DataFrame({"h": pd.array([2**63 + 5, 7], dtype="UInt64")}), from_text=False)
        converted = apply_value_types(pd.DataFrame({"h": [2**63 + 9, 3]}, dtype=object), profile)
        assert str(converted["h"].dtype) == "UInt64"
        assert converted["h"].tolist() == [2**63 + 9, 3]

    def test_a_timedelta_column_is_text_and_restored_on_output(self) -> None:
        df = pd.DataFrame({"wait": pd.to_timedelta(["1 days", None, "2h"])})
        converted, profile = read_columns(df, from_text=False)
        assert profile["wait"].value_type == ValueType.TEXT
        assert converted["wait"].tolist()[0] == "1 days 00:00:00"
        pd.testing.assert_frame_equal(restore_input_dtypes(converted, profile), df)

    @pytest.mark.parametrize(
        ("generated", "expected"),
        [
            (
                ["2024-02-01T09:00:00+05:00", "2024-02-03T09:00:00Z"],
                ["2024-02-01T09:00:00+05:00", "2024-02-03T14:00:00+05:00"],
            ),
            (
                ["2024-02-03T09:00:00Z", "2024-02-04T09:00:00Z"],
                ["2024-02-03T14:00:00+05:00", "2024-02-04T14:00:00+05:00"],
            ),
        ],
    )
    def test_generated_offsets_take_the_input_offset(self, generated: list[str], expected: list[str]) -> None:
        _, profile = read_columns(
            pd.DataFrame({"t": ["2024-02-01T09:00:00+05:00", "2024-02-02T09:00:00+05:00"]}), from_text=True
        )
        assert profile["t"].utc_offset == "+05:00"
        written = format_for_output(apply_value_types(pd.DataFrame({"t": generated}, dtype=object), profile), profile)
        assert written["t"].tolist() == expected

    def test_negative_offset_is_saved(self) -> None:
        _, profile = read_columns(pd.DataFrame({"t": ["2024-02-01T09:00:00-03:30"]}), from_text=True)
        assert profile["t"].utc_offset == "-03:30"

    def test_large_float_in_integer_column_is_kept_as_a_decimal(self) -> None:
        _, profile = read_columns(pd.DataFrame({"n": ["1", "2", ""]}), from_text=True)
        converted = apply_value_types(pd.DataFrame({"n": [1e20, None]}), profile)
        assert converted["n"].tolist()[0] == 1e20

    def test_unsigned_64_bit_integers_are_accepted(self) -> None:
        schema = {"type": "object", "properties": {"h": {"type": "integer"}}}
        record, error = _parse_and_validate_json(json.dumps({"h": 2**63 + 5}), schema)
        assert error is None and record == {"h": 2**63 + 5}

    def test_large_integer_next_to_a_whole_float_stays_exact(self) -> None:
        _, profile = read_columns(pd.DataFrame({"id": ["9007199254740993", "12", ""]}), from_text=True)
        normalized = records_to_dataframe([{"id": 9007199254740993}, {"id": 12.0}, {"id": None}])
        typed = apply_value_types(normalized, profile)
        assert str(typed["id"].dtype) == "Int64"
        assert typed["id"].tolist()[:2] == [9007199254740993, 12]

    def test_dates_outside_the_pandas_range_are_rejected(self) -> None:
        schema = {"type": "object", "properties": {"d": {"type": "string"}}, DATETIME_PATTERNS_KEY: {"d": "%Y-%m-%d"}}
        record, error = _parse_and_validate_json(json.dumps({"d": "2300-01-01"}), schema)
        assert record is None
        assert error is not None and "1677 to 2262" in error[0]

    def test_training_text_keeps_every_decimal_digit(self) -> None:
        jsonl = records_to_jsonl({"x": [0.123456789012, 33.33, 0.00005, None], "d": ["01/02/2024", "a", "b", "c"]})
        assert jsonl.splitlines() == [
            '{"x":0.123456789012,"d":"01\\/02\\/2024"}',
            '{"x":33.33,"d":"a"}',
            '{"x":0.00005,"d":"b"}',
            '{"x":null,"d":"c"}',
        ]


@pytest.mark.unit
class TestParquetObjectColumns:
    def test_dates_and_decimals_are_typed_and_restored(self) -> None:
        df = pd.DataFrame(
            {
                "d": [datetime.date(2024, 1, 15), None, datetime.date(2024, 2, 1)],
                "amt": [decimal.Decimal("12.50"), decimal.Decimal("3.10"), None],
            }
        )
        converted, profile = read_columns(df, from_text=False)
        assert (profile["d"].value_type, profile["d"].pattern) == (ValueType.DATETIME, "%Y-%m-%d")
        assert (profile["amt"].value_type, profile["amt"].pattern) == (ValueType.DECIMAL, "0.00")
        restored = restore_input_dtypes(apply_value_types(converted, profile), profile)
        assert restored["d"].tolist()[::2] == [datetime.date(2024, 1, 15), datetime.date(2024, 2, 1)]
        assert restored["amt"].tolist()[:2] == [decimal.Decimal("12.50"), decimal.Decimal("3.10")]

    def test_decimals_ignore_the_data_locale(self) -> None:
        # Python writes Decimals with a "." in every locale, so de_DE mustn't read 1.234 as 1234.
        df = pd.DataFrame({"amt": [decimal.Decimal("1.234"), decimal.Decimal("5.678"), None]})
        converted, profile = read_columns(df, from_text=False, locale="de_DE")
        assert (profile["amt"].value_type, profile["amt"].pattern) == (ValueType.DECIMAL, "0.000")
        assert converted["amt"].tolist()[:2] == [1.234, 5.678]
        restored = restore_input_dtypes(apply_value_types(converted, profile), profile)
        assert restored["amt"].tolist()[:2] == [decimal.Decimal("1.234"), decimal.Decimal("5.678")]
        written = format_for_output(apply_value_types(converted, profile), profile)
        assert written["amt"].tolist()[:2] == ["1.234", "5.678"]

    def test_duplicate_column_names_raise_a_data_error(self) -> None:
        with pytest.raises(DataError, match="appear more than once: a"):
            read_columns(pd.DataFrame([[1, 2]], columns=["a", "a"]), from_text=False)


@pytest.mark.unit
class TestThirdReviewCases:
    def test_spaces_around_numbers_are_ignored(self) -> None:
        df, profile = read_columns(pd.DataFrame({"n": [" 77516", " 83311"], "x": [" 40.5", " 13.0"]}), from_text=True)
        assert (profile["n"].value_type, profile["x"].value_type) == (ValueType.INTEGER, ValueType.DECIMAL)
        assert df["n"].tolist() == [77516, 83311]

    def test_negative_zero_decimal_stays_decimal(self) -> None:
        values, value_type, _ = _read_one(["-0.5", "0.0", "-0.0", "1.2"])
        assert value_type == ValueType.DECIMAL
        assert (
            format_for_output(
                pd.DataFrame({"c": values}), read_columns(pd.DataFrame({"c": ["-0.0", "1.2"]}), from_text=True)[1]
            )["c"].tolist()[2]
            == "-0.0"
        )

    def test_typed_datetimes_get_formats_and_round_trip(self) -> None:
        df = pd.DataFrame(
            {
                "day": pd.to_datetime(["2024-01-15", "2024-01-16"]),
                "at": pd.to_datetime(["2024-01-15 09:30:00", "2024-01-16 10:00:00"]),
                "utc": pd.to_datetime(["2024-01-15 09:30", "2024-01-16 10:00"]).tz_localize("UTC"),
            }
        )
        converted, profile = read_columns(df, from_text=False)
        assert [profile[name].pattern for name in df.columns] == [
            "%Y-%m-%d",
            "%Y-%m-%d %H:%M:%S",
            "%Y-%m-%d %H:%M:%S%!z",
        ]
        assert datetimes_to_text(converted, profile).iloc[1].tolist() == [
            "2024-01-16",
            "2024-01-16 10:00:00",
            "2024-01-16 10:00:00Z",
        ]
        generated = pd.DataFrame(
            {"day": ["2024-02-01"], "at": ["2024-02-01 08:00:00"], "utc": ["2024-02-01 08:00:00Z"]}
        )
        restored = restore_input_dtypes(apply_value_types(generated, profile), profile)
        assert restored.dtypes.astype(str).tolist() == df.dtypes.astype(str).tolist()

    def test_object_ints_and_datetimes_are_typed(self) -> None:
        df = pd.DataFrame(
            {
                "i": pd.Series([1, None, 3], dtype=object),
                "d": pd.Series(
                    [datetime.datetime(2024, 1, 1, 9), None, datetime.datetime(2024, 1, 2, 9)], dtype=object
                ),
            }
        )
        df["f"] = pd.Series([1.5, None, 2], dtype=object)
        _, profile = read_columns(df, from_text=False)
        assert [profile[name].value_type for name in ("i", "d", "f")] == [
            ValueType.INTEGER,
            ValueType.DATETIME,
            ValueType.DECIMAL,
        ]

    def test_numeric_na_values_match_their_float_spelling(self) -> None:
        missing = missing_text_values([-999])
        df, _ = read_columns(pd.DataFrame({"c": ["1", "-999", "-999.0"]}), from_text=True, missing_values=missing)
        assert df["c"].isna().tolist() == [False, True, True]

    def test_replaced_text_column_stays_text_when_fakes_look_numeric(self) -> None:
        df, profile = read_columns(pd.DataFrame({"phone": ["555-0100", "555-0199"]}), from_text=True)
        replaced = pd.DataFrame({"phone": ["5550142", "5550177"]})
        assert convert_replaced_columns(replaced, df, profile, {"phone"})["phone"].tolist() == ["5550142", "5550177"]


@pytest.mark.unit
class TestFourthReviewCases:
    def test_time_zone_survives_a_blank_in_generated_values(self) -> None:
        df = pd.DataFrame(
            {"t": pd.to_datetime(["2024-03-09 10:00", "2024-03-11 10:00"]).tz_localize("America/New_York")}
        )
        _, profile = read_columns(df, from_text=False)
        generated = pd.DataFrame({"t": ["2024-03-09 10:00:00-05:00", None, "2024-03-11 10:00:00-04:00"]}, dtype=object)
        restored = restore_input_dtypes(apply_value_types(generated, profile), profile)
        assert str(restored["t"].dtype) == "datetime64[ns, America/New_York]"
        assert restored["t"].iloc[2].hour == 10

    def test_training_and_generated_copies_share_dtypes_and_value_keys(self) -> None:
        df = pd.DataFrame({"dose": [2.5, 5.0, np.nan, 5.0], "count": [1, 2, 2, 1], "blank": [np.nan] * 4})
        training, profile = read_columns(df, from_text=False)
        # Generated records arrive from JSON, so blanks are None and numbers are Python values.
        generated = pd.DataFrame({"dose": [5.0, None, 2.5], "count": [2, 1, 1], "blank": [None] * 3}, dtype=object)
        synthetic = apply_value_types(generated, profile)
        assert training.dtypes.astype(str).tolist() == synthetic.dtypes.astype(str).tolist()
        assert set(training["dose"].astype(str)) == set(synthetic["dose"].astype(str)) == {"2.5", "5.0", "<NA>"}
        assert set(training["blank"].astype(str)) == set(synthetic["blank"].astype(str))

    def test_unsigned_integers_beyond_int64_become_uint64(self) -> None:
        df = pd.DataFrame({"h": np.array([2**63 + 5, 1], dtype="uint64")})
        converted, profile = read_columns(df, from_text=False)
        assert str(converted["h"].dtype) == "UInt64"
        assert str(restore_input_dtypes(converted, profile)["h"].dtype) == "uint64"

    def test_unsigned_integers_with_blanks_reach_training_exactly(self) -> None:
        df = pd.DataFrame({"h": pd.array([2**63 + 5, None], dtype="UInt64")})
        assert Dataset.from_pandas(df)["h"][0] == 2**63 + 5

    def test_consume_empties_the_text_table(self) -> None:
        text = pd.DataFrame({"n": ["1", "2"], "s": ["a", "b"]})
        df, _ = read_columns(text, from_text=True, consume=True)
        assert list(text.columns) == []
        assert df["n"].tolist() == [1, 2]


@pytest.mark.unit
class TestFifthReviewCases:
    def test_very_long_digit_strings_are_text(self) -> None:
        _, value_type, _ = _read_one(["1" * 5000, "2"])
        assert value_type == ValueType.TEXT

    def test_far_future_typed_dates_are_text(self) -> None:
        df = pd.DataFrame(
            {"d": pd.Series([datetime.datetime(9999, 12, 31), datetime.datetime(2024, 1, 2)]).astype("datetime64[us]")}
        )
        converted, profile = read_columns(df, from_text=False)
        assert profile["d"].value_type == ValueType.TEXT
        assert converted["d"].tolist() == ["9999-12-31", "2024-01-02"]
        assert restore_input_dtypes(converted, profile)["d"].tolist() == df["d"].tolist()


def test_values_the_input_type_cannot_hold_keep_a_wider_type() -> None:
    """A value such as 700 in an int8 input column keeps a wider type instead of wrapping to -68."""
    _, profile = read_columns(pd.DataFrame({"id": pd.Series([5, 100], dtype="int8")}), from_text=False)
    restored = restore_input_dtypes(pd.DataFrame({"id": [700, 5]}), profile)["id"]
    assert restored.tolist() == [700, 5]
    fitting = restore_input_dtypes(pd.DataFrame({"id": [7, 5]}), profile)["id"]
    assert (str(fitting.dtype), fitting.tolist()) == ("int8", [7, 5])


def test_decimals_below_float_range_stay_text() -> None:
    """Pandas reads 0.000...1 with 310 places as 0.0, so such a column keeps its text."""
    tiny = "0." + "0" * 309 + "1"
    converted, profile = read_columns(pd.DataFrame({"x": [tiny, "0.5"]}), from_text=True)
    assert profile["x"].value_type != ValueType.DECIMAL
    assert converted["x"].tolist()[0] == tiny
