# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for rule-based classification (``column_classification``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.replace_pii import EntityType
from nemo_safe_synthesizer.data_processing.column_classification import classify_columns, row_counter_columns
from nemo_safe_synthesizer.data_processing.dataset_profile import read_columns

ROWS = 40


def _entity_types(columns: Mapping[str, Sequence[object]], *, group_column: str | None = None) -> dict[str, EntityType]:
    """Classify a CSV-like input whose cells are all text; blanks are None."""
    text = pd.DataFrame({name: [None if v is None else str(v) for v in values] for name, values in columns.items()})
    df, profile = read_columns(text, from_text=True)
    return {name: item.entity_type for name, item in classify_columns(df, profile, group_column=group_column).items()}


@pytest.mark.unit
class TestShapes:
    def test_emails_ips_and_card_numbers_are_found_by_their_values(self):
        found = _entity_types(
            {
                "contact": [f"user{i}@example.com" for i in range(ROWS)],
                "source": [f"10.0.0.{i}" for i in range(ROWS)],
                "host": [f"2001:db8::{i:x}" for i in range(ROWS)],
                "payment": ["4111 1111 1111 1111", "5500-0000-0000-0004", "4012888888881881", "378282246310005"]
                * (ROWS // 4),
            }
        )
        assert found == {
            "contact": EntityType.EMAIL,
            "source": EntityType.IPV4,
            "host": EntityType.IPV6,
            "payment": EntityType.CREDIT_DEBIT_CARD,
        }

    def test_a_few_values_without_the_shape_are_allowed(self):
        emails = [f"user{i}@example.com" for i in range(ROWS - 2)] + ["unknown", "n/a"]
        assert _entity_types({"contact": emails})["contact"] is EntityType.EMAIL

    def test_too_many_values_without_the_shape_are_not(self):
        values = [f"user{i}@example.com" for i in range(ROWS // 2)] + [f"user {i}" for i in range(ROWS // 2)]
        assert _entity_types({"contact": values})["contact"] is EntityType.OTHER

    def test_times_are_not_ipv6(self):
        assert _entity_types({"start": [f"12:{i:02d}:00" for i in range(ROWS)]})["start"] is EntityType.OTHER

    def test_numbers_that_fail_the_luhn_check_are_not_card_numbers(self):
        numbers = [str(4111111111111112 + 10 * i) for i in range(ROWS)]  # every one fails
        assert _entity_types({"amount": numbers})["amount"] is EntityType.OTHER


@pytest.mark.unit
class TestFreeText:
    def test_values_averaging_more_than_two_spaces_are_free_text(self):
        notes = [f"patient {i} said the visit went well" for i in range(ROWS)]
        assert _entity_types({"notes": notes})["notes"] is EntityType.FREE_TEXT

    def test_short_text_is_not(self):
        assert _entity_types({"city": ["New York", "Paris"] * (ROWS // 2)})["city"] is EntityType.OTHER


@pytest.mark.unit
class TestIdentifiers:
    @pytest.mark.parametrize(
        "name", ["patient_id", "patientID", "MRN", "order number", "acct_nbr", "account-key", "csn"]
    )
    def test_unique_values_with_an_id_name_are_ids(self, name: str):
        assert _entity_types({name: [f"PT-{i:05d}" for i in range(ROWS)]})[name] is EntityType.UNIQUE_IDENTIFIER

    def test_unique_integers_with_an_id_name_are_ids(self):
        assert _entity_types({"customer_id": [1000 + 7 * i for i in range(ROWS)]})["customer_id"] is (
            EntityType.UNIQUE_IDENTIFIER
        )

    def test_unique_values_without_an_id_name_are_not(self):
        assert _entity_types({"amount": [f"PT-{i:05d}" for i in range(ROWS)]})["amount"] is EntityType.OTHER

    def test_repeated_values_are_not_ids(self):
        assert _entity_types({"product_id": ["A", "B"] * (ROWS // 2)})["product_id"] is EntityType.OTHER

    def test_a_row_counter_is_not_an_id(self):
        assert _entity_types({"row_id": list(range(ROWS))})["row_id"] is EntityType.OTHER

    def test_in_grouped_data_an_id_may_repeat_within_its_group(self):
        columns = {
            "patient": [i // 4 for i in range(ROWS)],
            "patient_id": [f"PT-{i // 4:05d}" for i in range(ROWS)],
            "visit_code": ["A", "B", "C", "D"] * (ROWS // 4),
        }
        found = _entity_types(columns, group_column="patient")
        assert found["patient_id"] is EntityType.UNIQUE_IDENTIFIER
        assert found["visit_code"] is EntityType.OTHER  # the same code in many groups

    def test_without_the_group_column_a_repeating_id_is_not_unique(self):
        found = _entity_types({"patient_id": [f"PT-{i // 4:05d}" for i in range(ROWS)]})
        assert found["patient_id"] is EntityType.OTHER


@pytest.mark.unit
class TestValueTypes:
    def test_a_date_of_birth_takes_its_pattern_as_the_format(self):
        text = pd.DataFrame({"dob": [f"1980-01-{day:02d}" for day in range(1, 29)], "visit_date": ["2024-02-01"] * 28})
        df, profile = read_columns(text, from_text=True)
        found = classify_columns(df, profile)
        assert found["dob"].entity_type is EntityType.DATE_OF_BIRTH
        assert found["dob"].pattern == "%Y-%m-%d"
        assert found["visit_date"].entity_type is EntityType.OTHER

    def test_json_decimal_and_empty_columns_are_other(self):
        df = pd.DataFrame(
            {
                "tags": [["a", "b"], {"k": "v"}] * (ROWS // 2),
                "price_id": [i + 0.5 for i in range(ROWS)],
                "email": [None] * ROWS,
            }
        )
        df, profile = read_columns(df, from_text=False)
        found = classify_columns(df, profile)
        assert {name: item.entity_type for name, item in found.items()} == {
            "tags": EntityType.OTHER,
            "price_id": EntityType.OTHER,
            "email": EntityType.OTHER,
        }

    def test_a_json_column_of_spaced_distinct_values_is_not_free_text(self):
        text = pd.DataFrame({"notes": [f'{{"note": "visit {i} went well"}}' for i in range(ROWS)]})
        df, profile = read_columns(text, from_text=True)
        assert profile["notes"].holds_json
        assert classify_columns(df, profile)["notes"].entity_type is EntityType.OTHER

    def test_only_the_named_columns_are_classified(self):
        text = pd.DataFrame({"a": ["x"] * 3, "b": ["y"] * 3})
        df, profile = read_columns(text, from_text=True)
        assert list(classify_columns(df, profile, columns=["b"])) == ["b"]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("values", "is_counter"),
    [
        ([3, 0, 2, 1], True),
        ([1.0, 2.0, 3.0, 4.0], True),
        ([0, 1, 3, 4], False),
        ([17, 18, 19, 20], False),
        ([0, 1, 1, 2], False),
        ([True, False, True, False], False),
    ],
)
def test_row_counter_detection_uses_values_only(values: list[object], is_counter: bool) -> None:
    assert (row_counter_columns(pd.DataFrame({"column": values})) == {"column"}) is is_counter
