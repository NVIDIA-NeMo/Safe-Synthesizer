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
from nemo_safe_synthesizer.config.replace_pii import EntityType
from nemo_safe_synthesizer.data_processing.dataset import make_json_schema
from nemo_safe_synthesizer.data_processing.dataset_profile import (
    DatasetProfile,
    Dtype,
    apply_dtypes,
    column_as_text,
    datetimes_to_text,
    format_for_output,
    missing_text_values,
    read_columns,
    restore_input_dtypes,
    retype_replaced_columns,
)
from nemo_safe_synthesizer.data_processing.record_utils import (
    DATETIME_PATTERNS_KEY,
    _parse_and_validate_json,
    dataset_to_pandas,
    extract_and_validate_records,
    normalize_dataframe,
    read_parquet,
    records_to_jsonl,
    write_parquet,
)
from nemo_safe_synthesizer.errors import DataError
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
            (None, Dtype.TEXT, None),
            ("en_US", Dtype.DATETIME, "%m/%d/%Y"),
            ("de_DE", Dtype.DATETIME, "%d/%m/%Y"),
            ("en-GB.UTF-8", Dtype.DATETIME, "%d/%m/%Y"),
            ("en", Dtype.DATETIME, "%m/%d/%Y"),  # CLDR's short date for en is M/d/yy
            # A short date that starts with the year says nothing; the medium date decides.
            ("en_CA", Dtype.DATETIME, "%m/%d/%Y"),  # y-MM-dd, then MMM d, y
            ("sv_SE", Dtype.DATETIME, "%d/%m/%Y"),  # y-MM-dd, then d MMM y
            ("ja_JP", Dtype.TEXT, None),  # every format starts with the year
            ("xx_nope", Dtype.TEXT, None),  # unknown locale: can't tell
        ],
    )
    def test_ambiguous_day_and_month_follow_locale(
        self, locale: str | None, value_type: ValueType, pattern: str | None
    ) -> None:
        assert _read_one(["01/02/2024", "03/04/2024", "12/11/2024"], locale=locale)[1:] == (value_type, pattern)

    def test_unambiguous_day_first_needs_no_locale(self) -> None:
        assert _read_one(["13/02/2024", "01/03/2024"])[1:] == (ValueType.DATETIME, "%d/%m/%Y")

    def test_mixed_formats_stay_text(self) -> None:
        assert _read_one(["2024-01-15", "01/15/2024"])[1] == ValueType.TEXT


@pytest.mark.unit
class TestFormattedNumbers:
    @pytest.mark.parametrize(
        ("values", "locale", "dtype", "pattern", "numbers"),
        [
            (["$1,234.50", "$5", ""], None, Dtype.DECIMAL, "$#,##0.00", [1234.5, 5.0, pd.NA]),
            (["$1,234,567", "$5"], None, Dtype.INTEGER, "$#,##0", [1234567, 5]),
            (["12%", "5.5%"], None, Dtype.DECIMAL, "0.0%", [0.12, 0.055]),
            (["1.5E3", "2.0E-1"], None, Dtype.DECIMAL, "0.0E0", [1500.0, 0.2]),
            (["1.23E+05", "4.50E-03"], None, Dtype.DECIMAL, "0.00E+00", [123000.0, 0.0045]),
            (["(5.00)", "1,234.00"], None, Dtype.DECIMAL, "#,##0.00;(#,##0.00)", [-5.0, 1234.0]),
            (["1.234", "5"], "de_DE", Dtype.INTEGER, "#,##0", [1234, 5]),
            (["1,5", "2,25"], "de_DE", Dtype.DECIMAL, "0.00", [1.5, 2.25]),
        ],
    )
    def test_formatted_numbers_are_numbers(
        self, values: list[str], locale: str | None, dtype: Dtype, pattern: str, numbers: list[object]
    ) -> None:
        converted, got_dtype, got_pattern = _read_one(values, locale=locale)
        assert (got_dtype, got_pattern) == (dtype, pattern)
        expected = pd.Series(numbers, dtype="Int64" if dtype == Dtype.INTEGER else "Float64", name="c")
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
        assert _read_one(values, locale=locale)[1] == Dtype.TEXT

    def test_dot_decimal_locale_keeps_plain_decimal_rule(self) -> None:
        assert _read_one(["1.5", "2.25"], locale="en_US")[1:] == (Dtype.DECIMAL, "0.00")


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

    def test_numeric_and_datetime_columns_keep_their_types(self) -> None:
        df = pd.DataFrame(
            {
                "n": [1, 2, 3],
                "x": [1.5, np.nan, 2.0],
                "flag": [True, False, True],
                "when": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
            }
        )
        converted, types = read_columns(df, from_text=False)
        pd.testing.assert_frame_equal(converted, df)
        assert [types[name].value_type for name in df.columns] == [
            ValueType.INTEGER,
            ValueType.DECIMAL,
            ValueType.TEXT,
            ValueType.DATETIME,
        ]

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
        assert converted["flag"].tolist()[:2] == [True, False]
        restored = restore_input_dtypes(apply_value_types(converted, types), types)
        assert list(restored["flag"].cat.categories) == [False, True]

    def test_booleans_with_blanks_stay_booleans(self) -> None:
        converted, types = read_columns(pd.DataFrame({"flag": [True, False, None]}, dtype=object), from_text=False)
        assert types["flag"].value_type == ValueType.TEXT
        assert converted["flag"].tolist()[:2] == [True, False]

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
        written = format_for_output(df, types, locale=locale).to_csv(index=False)
        assert written == text.to_csv(index=False)

    def test_generated_numbers_written_in_pattern(self) -> None:
        _, types = read_columns(pd.DataFrame({"price": ["$1,234.50", "$5"]}), from_text=True)
        generated = apply_dtypes(pd.DataFrame({"price": [98765.4, np.nan]}), types)
        assert format_for_output(generated, types)["price"].tolist()[0] == "$98,765.40"

    def test_text_input_dataframe_gets_its_text_back(self) -> None:
        df = pd.DataFrame({"price": ["1.234,50 €", "5,00 €"]})
        converted, types = read_columns(df, from_text=False, locale="de_DE")
        assert str(converted["price"].dtype) == "Float64"
        restored = restore_input_dtypes(apply_dtypes(converted, types), types, locale="de_DE")
        assert restored["price"].tolist() == ["1.234,50 €", "5,00 €"]

    def test_generated_records_get_input_dtypes(self) -> None:
        _, types = read_columns(
            pd.DataFrame({"id": ["1", ""], "price": ["1.50", "2"], "zip": ["02054", "1"]}), from_text=True
        )
        generated = normalize_dataframe(pd.DataFrame({"id": [3.0, np.nan], "price": [2, 2.5], "zip": ["00123", None]}))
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

    def test_profile_save_and_load(self, tmp_path: Path) -> None:
        _, types = read_columns(pd.DataFrame({"day": ["2024-01-15"]}), from_text=True)
        types.save(tmp_path / "dataset_profile.json")
        assert DatasetProfile.load(tmp_path / "dataset_profile.json") == types

    def test_dates_write_back_as_input_text(self, tmp_path: Path) -> None:
        text = pd.DataFrame({"day": ["01/15/2024", ""], "at": ["2024-01-02T10:30:00Z", "2024-01-03T10:30:00Z"]})
        df, types = read_columns(text, from_text=True, locale="en_US")
        assert datetimes_to_text(df, types).fillna("").equals(text)
        # Parquet keeps the dates and their offset.
        write_parquet(df, tmp_path / "split.parquet")
        assert datetimes_to_text(read_parquet(tmp_path / "split.parquet"), types).fillna("").equals(text)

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

    def test_dataset_to_pandas_keeps_integers(self) -> None:
        df, _ = read_columns(pd.DataFrame({"id": ["12345", ""]}), from_text=True)
        assert str(dataset_to_pandas(Dataset.from_pandas(df))["id"].dtype) == "Int64"

    def test_schema_types_nullable_integers(self) -> None:
        df = pd.DataFrame({"id": pd.array(list(range(100)) + [None], dtype="Int64")})
        assert make_json_schema(df)["properties"]["id"]["type"] == ["integer", "null"]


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
        assert (column.entity_type, column.categorical, column.replace, column.evaluate_quality) == (
            EntityType.OTHER,
            False,
            False,
            True,
        )

    def test_json_round_trip_includes_every_field(self, tmp_path: Path) -> None:
        _, profile = read_columns(pd.DataFrame({"c": ["1", "2"]}), from_text=True)
        changed = profile.model_copy(
            update={
                "columns": [profile["c"].model_copy(update={"entity_type": EntityType.GENDER, "categorical": True})]
            }
        )
        changed.save(tmp_path / "dataset_profile.json")
        loaded = DatasetProfile.load(tmp_path / "dataset_profile.json")
        assert loaded == changed
        assert (loaded["c"].entity_type, loaded["c"].categorical) == (EntityType.GENDER, True)

    def test_older_file_without_later_fields_still_loads(self, tmp_path: Path) -> None:
        _, profile = read_columns(pd.DataFrame({"c": ["1", "2"]}), from_text=True)
        data = profile.model_dump(mode="json")
        for column in data["columns"]:
            for field in ("entity_type", "categorical", "replace", "evaluate_quality"):
                del column[field]
        (tmp_path / "dataset_profile.json").write_text(json.dumps(data))
        assert DatasetProfile.load(tmp_path / "dataset_profile.json") == profile


@pytest.mark.unit
class TestReplacedColumns:
    """PII replacement can write a column another way than the input; the column is read again."""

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

    def test_identifier_pattern_in_integer_column_becomes_text(self) -> None:
        original, profile = self._profile()
        replaced = pd.DataFrame(
            {"patient_id": ["PT-456503", "PT-000017", "PT-912044"], "dob": ["11/18/1982"] * 3, "visits": ["1"] * 3}
        )
        df, new_profile = retype_replaced_columns(replaced, original, profile, {"patient_id"})
        assert new_profile["patient_id"].value_type == ValueType.TEXT
        assert df["patient_id"].tolist()[0] == "PT-456503"
        # Counts still describe the input; the other columns keep their value types.
        assert new_profile["patient_id"].stats == profile["patient_id"].stats
        assert new_profile["visits"].value_type == ValueType.INTEGER
        assert str(df["visits"].dtype) == "Int64"
        # Untouched columns come from the original frame, not parsed back from replacement's text.
        pd.testing.assert_series_equal(df["dob"], original["dob"])

    def test_missing_texts_are_kept(self) -> None:
        df, profile = read_columns(pd.DataFrame({"a": ["1", "N/A", "3"], "name": ["x", "y", "z"]}), from_text=True)
        _, new_profile = retype_replaced_columns(df.assign(name=["p", "q", "r"]), df, profile, {"name"})
        assert new_profile.missing_text == profile.missing_text
        generated = pd.DataFrame({"a": ["N/A"], "name": ["s"]}, dtype=object)
        assert apply_value_types(generated, new_profile)["a"].isna().all()

    def _with_dob(self, dob: list[str]) -> pd.DataFrame:
        return pd.DataFrame({"patient_id": ["10001", "10002", "10003"], "dob": dob, "visits": ["1", "2", "3"]})

    def test_dates_in_the_plans_format_take_that_format(self) -> None:
        original, profile = self._profile()
        replaced = self._with_dob(["1982-11-18", "1990-01-30", "1975-12-25"])
        df, new_profile = retype_replaced_columns(
            replaced, original, profile, {"dob"}, date_patterns={"dob": "%Y-%m-%d"}
        )
        assert new_profile["dob"].pattern == "%Y-%m-%d"
        assert df["dob"].notna().all()
        assert format_for_output(df, new_profile)["dob"].tolist()[0] == "1982-11-18"

    def test_dates_in_the_saved_format_keep_it_even_when_ambiguous(self) -> None:
        # Days of 12 or less would leave day and month order open if the values were read afresh.
        original, profile = self._profile()
        df, new_profile = retype_replaced_columns(
            self._with_dob(["01/02/1975", "03/04/1990", "05/06/1964"]), original, profile, {"dob"}
        )
        assert (new_profile["dob"].value_type, new_profile["dob"].pattern) == (ValueType.DATETIME, "%m/%d/%Y")
        assert df["dob"].notna().all()

    def test_dates_neither_format_fits_become_text(self) -> None:
        original, profile = self._profile()
        _, new_profile = retype_replaced_columns(
            self._with_dob(["1982-11-18", "1990-01-30", "1975-12-25"]), original, profile, {"dob"}
        )
        assert new_profile["dob"].value_type == ValueType.TEXT

    @pytest.mark.parametrize("fakes", [["94333", "99685", "12345"], ["04333", "99685", "12345"]])
    def test_replaced_integer_column_is_always_text(self, fakes: list[str]) -> None:
        # Whether a fake ID has a leading zero doesn't change the outcome.
        original, profile = self._profile()
        replaced = pd.DataFrame({"patient_id": fakes, "dob": ["11/18/1982"] * 3, "visits": ["1", "2", "3"]})
        df, new_profile = retype_replaced_columns(replaced, original, profile, {"patient_id"})
        assert new_profile["patient_id"].value_type == ValueType.TEXT
        assert df["patient_id"].tolist() == fakes

    def test_replaced_numbers_keep_an_ambiguous_pattern(self) -> None:
        # $4,321 alone reads as 4.321 in German, so reading it again would make the column TEXT.
        df, profile = read_columns(pd.DataFrame({"price": ["$1,234,567", "$5", ""]}), from_text=True)
        replaced = df.assign(price=pd.Series([4321, pd.NA, 7], dtype="Int64"))
        df, new_profile = retype_replaced_columns(replaced, profile, {"price"})
        assert (new_profile["price"].dtype, new_profile["price"].pattern) == (Dtype.INTEGER, "$#,##0")
        assert format_for_output(df, new_profile)["price"].tolist() == ["$4,321", np.nan, "$7"]

    def test_numbers_in_a_date_column_become_text(self) -> None:
        df, profile = read_columns(pd.DataFrame({"day": ["2024-01-05", "2024-02-06"]}), from_text=True)
        replaced = df.assign(day=[20240105, 20240206])
        df, new_profile = retype_replaced_columns(replaced, profile, {"day"})
        assert new_profile["day"].dtype == Dtype.TEXT
        assert df["day"].tolist() == ["20240105", "20240206"]

    def test_formatted_numbers_that_become_text_are_written_with_their_pattern(self) -> None:
        df, profile = read_columns(pd.DataFrame({"price": ["1.234,50 €", "2,00 €"]}), from_text=True, locale="de_DE")
        replaced = df.assign(price=["PT-1", "PT-2"])
        _, new_profile = retype_replaced_columns(replaced, profile, {"price"}, locale="de_DE")
        assert new_profile["price"].dtype == Dtype.TEXT
        assert column_as_text(df["price"], profile["price"], "de_DE").tolist() == ["1.234,50 €", "2,00 €"]


@pytest.mark.unit
class TestGeneratedEdgeCases:
    def test_integers_beyond_64_bits_are_rejected(self) -> None:
        schema = {"type": "object", "properties": {"id": {"type": ["integer", "null"]}}}
        record, error = _parse_and_validate_json(json.dumps({"id": 2**64}), schema)
        assert record is None
        assert error is not None and "64-bit" in error[0]

    def test_one_bad_text_value_leaves_other_columns_typed(self) -> None:
        records = pd.DataFrame({"id": [13.0, 4.0], "name": ["ok", "\ud800"]}, dtype=object)
        normalized = normalize_dataframe(records)
        assert normalized["id"].tolist() == [13.0, 4.0]

    def test_text_that_isnt_a_whole_number_is_kept_in_an_integer_column(self) -> None:
        _, profile = read_columns(pd.DataFrame({"id": ["1", "2"]}), from_text=True)
        converted = apply_value_types(pd.DataFrame({"id": ["13.0", "4"]}, dtype=object), profile)
        assert converted["id"].tolist() == ["13.0", "4"]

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
        normalized = normalize_dataframe(pd.DataFrame({"id": [9007199254740993, 12.0, None]}, dtype=object))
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
        assert (profile["amt"].dtype, profile["amt"].pattern) == (Dtype.DECIMAL, "0.000")
        assert converted["amt"].tolist()[:2] == [1.234, 5.678]
        restored = restore_input_dtypes(apply_dtypes(converted, profile), profile, locale="de_DE")
        assert restored["amt"].tolist()[:2] == [decimal.Decimal("1.234"), decimal.Decimal("5.678")]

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
        _, new_profile = retype_replaced_columns(replaced, df, profile, {"phone"})
        assert new_profile["phone"].value_type == ValueType.TEXT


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

    def test_unsigned_integers_with_blanks_reach_training_exactly(self) -> None:
        df = pd.DataFrame({"h": pd.array([2**63 + 5, None], dtype="UInt64")})
        assert dataset_to_pandas(Dataset.from_pandas(df))["h"].tolist()[0] == 2**63 + 5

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
