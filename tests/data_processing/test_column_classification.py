# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for rule-based classification (``column_classification``)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.replace_pii import EntityType
from nemo_safe_synthesizer.data_processing.column_classification import (
    classify_columns,
    column_mask,
    row_counter_columns,
)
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

    def test_mac_addresses_are_ids_not_ipv6(self):
        macs = [f"00:1B:44:11:3A:{i:02X}" for i in range(ROWS)]
        assert _entity_types({"device": macs})["device"] is EntityType.UNIQUE_IDENTIFIER

    def test_times_are_not_ipv6(self):
        assert _entity_types({"start": [f"12:{i:02d}:00" for i in range(ROWS)]})["start"] is EntityType.OTHER

    def test_numbers_that_fail_the_luhn_check_are_not_card_numbers(self):
        numbers = [str(4111111111111112 + 10 * i) for i in range(ROWS)]  # every one fails
        assert _entity_types({"amount": numbers})["amount"] is EntityType.OTHER


@pytest.mark.unit
class TestFreeText:
    def test_notes_are_free_text(self):
        notes = [f"patient {i} said the visit went well" for i in range(ROWS)]
        assert _entity_types({"notes": notes})["notes"] is EntityType.FREE_TEXT

    def test_values_averaging_one_space_are_free_text(self):
        rooms = [f"Room {i}" for i in range(ROWS)]
        assert _entity_types({"location": rooms})["location"] is EntityType.FREE_TEXT

    def test_a_few_long_labels_are_not_free_text(self):
        answers = ["Moderate exercise 3 times a week", "No regular exercise at all", "Daily walks of an hour or more"]
        survey = [answers[i % len(answers)] for i in range(ROWS)]  # 3 labels averaging over 2 spaces
        assert _entity_types({"exercise": survey})["exercise"] is EntityType.OTHER

    def test_many_labels_with_spaces_are_free_text(self):
        labels = [f"Support Ticket {i % 50}" for i in range(ROWS * 5)]  # 50 labels, 4 rows each
        assert _entity_types({"document_type": labels})["document_type"] is EntityType.FREE_TEXT

    @pytest.mark.parametrize(
        "values",
        [
            [f"AB-{1000 + i}" for i in range(ROWS)],  # codes
            [f"{i % 24:02d}:{i % 60:02d}:00" for i in range(ROWS)],  # times of day
            [f"https://example.com/p/{i}" for i in range(ROWS)],  # URLs
        ],
    )
    def test_values_without_spaces_are_not_free_text(self, values: list[str]):
        assert _entity_types({"sku": values})["sku"] is EntityType.OTHER

    def test_short_text_is_not(self):
        assert _entity_types({"label": ["New York", "Paris"] * (ROWS // 2)})["label"] is EntityType.OTHER


@pytest.mark.unit
class TestColumnNames:
    @pytest.mark.parametrize(
        ("name", "entity_type"),
        [
            ("first_name", EntityType.FIRST_NAME),
            ("FirstName", EntityType.FIRST_NAME),
            ("fname", EntityType.FIRST_NAME),
            ("middle_name", EntityType.MIDDLE_NAME),
            ("surname", EntityType.LAST_NAME),
            ("customer_full_name", EntityType.FULL_NAME),
            ("billing_address", EntityType.STREET_ADDRESS),
            ("street", EntityType.STREET_ADDRESS),
            ("national_id", EntityType.NATIONAL_ID),
            ("passport_number", EntityType.NATIONAL_ID),
            ("city", EntityType.CITY),
            ("state", EntityType.STATE),
            ("province", EntityType.STATE),
            ("zip_code", EntityType.ZIPCODE),
            ("country", EntityType.COUNTRY),
            ("passport_country", EntityType.COUNTRY),
            ("sex", EntityType.GENDER),
            ("Gender", EntityType.GENDER),
            ("ethnicity", EntityType.ETHNIC_BACKGROUND),
        ],
    )
    def test_a_name_gives_its_entity_type(self, name: str, entity_type: EntityType):
        assert _entity_types({name: [f"Value{i}" for i in range(ROWS)]})[name] is entity_type

    @pytest.mark.parametrize(
        "name", ["name", "doctor", "patient_name", "order_state", "trace_id_text", "email_address", "ip_address"]
    )
    def test_names_that_are_not_clear_enough_are_other(self, name: str):
        assert _entity_types({name: ["A", "B"] * (ROWS // 2)})[name] is EntityType.OTHER

    def test_the_value_type_must_allow_the_entity_type(self):
        assert _entity_types({"first_name": list(range(100, 100 + ROWS))})["first_name"] is EntityType.OTHER

    def test_a_name_rule_runs_before_the_free_text_rule(self):
        names = [f"Maria del Carmen de la Cruz {i}" for i in range(ROWS)]
        assert _entity_types({"full_name": names})["full_name"] is EntityType.FULL_NAME

    def test_a_name_column_of_people_is_full_name(self):
        names = [f"Ann L{chr(97 + i % 26)}{chr(97 + i // 26)}" for i in range(ROWS)]  # Ann Laa, Ann Lba, ...
        assert _entity_types({"Name": names})["Name"] is EntityType.FULL_NAME

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            ([f"Product {i}" for i in range(ROWS)], EntityType.FREE_TEXT),  # digits
            ([f"Acme {chr(65 + i % 26)}{chr(97 + i // 26)} Inc" for i in range(ROWS)], EntityType.FREE_TEXT),  # firms
            (["Ann Lee", "Bo Chan"] * (ROWS // 2), EntityType.OTHER),  # repeats
        ],
    )
    def test_a_name_column_of_other_values_is_not_full_name(self, values: list[str], expected: EntityType):
        assert _entity_types({"name": values})["name"] is expected

    def test_a_unique_zip_code_is_not_an_id(self):
        assert _entity_types({"zip_code": [f"{10000 + i}" for i in range(ROWS)]})["zip_code"] is EntityType.ZIPCODE

    def test_an_integer_zip_column_needs_three_to_five_digits(self):
        found = _entity_types({"zip": [2139 + i for i in range(ROWS)], "postal_fee": [12] * ROWS})
        assert (found["zip"], found["postal_fee"]) == (EntityType.ZIPCODE, EntityType.OTHER)

    def test_an_integer_national_id_column_needs_nine_digits(self):
        found = _entity_types({"tax_id": [123450000 + i for i in range(ROWS)], "national_id": list(range(ROWS))})
        assert found["tax_id"] is EntityType.NATIONAL_ID
        assert found["national_id"] is not EntityType.NATIONAL_ID

    @pytest.mark.parametrize(
        "values",
        [
            [f"(555) 010-{i:04d}" for i in range(ROWS)],
            [f"+1 555.010.{i:04d}" for i in range(ROWS)],
            [5550100000 + i for i in range(ROWS)],
        ],
    )
    def test_a_phone_column_needs_phone_numbers(self, values: list[object]):
        assert _entity_types({"phone": values})["phone"] is EntityType.PHONE_NUMBER

    def test_a_phone_column_of_other_values_is_other(self):
        assert _entity_types({"phone_model": ["iPhone 15", "Pixel 8"] * (ROWS // 2)})["phone_model"] is EntityType.OTHER

    def test_a_cell_column_of_phone_numbers_is_a_phone_number(self):
        assert _entity_types({"cell": [f"555-010-{i:04d}" for i in range(ROWS)]})["cell"] is EntityType.PHONE_NUMBER

    @pytest.mark.parametrize("values", [["T cell", "B cell"] * (ROWS // 2), list(range(ROWS))])
    def test_a_cell_column_of_other_values_is_other(self, values: list[object]):
        assert _entity_types({"cell_type": values})["cell_type"] is EntityType.OTHER

    @pytest.mark.parametrize("separator", ["-", " ", "."])
    def test_an_ssn_column_holds_nine_digits_split_by_dashes_spaces_or_dots(self, separator: str):
        values = [f"123{separator}45{separator}{i:04d}" for i in range(ROWS)]
        assert _entity_types({"ssn": values})["ssn"] is EntityType.NATIONAL_ID

    def test_an_ssn_column_holds_nine_digits_without_separators(self):
        assert _entity_types({"ssn": [123450000 + i for i in range(ROWS)]})["ssn"] is EntityType.NATIONAL_ID

    @pytest.mark.parametrize(
        "values", [[f"***-**-{i:04d}" for i in range(ROWS)], [f"123-45 {i:04d}" for i in range(ROWS)]]
    )
    def test_an_ssn_column_of_masked_or_mixed_separator_values_is_not_a_national_id(self, values: list[str]):
        assert _entity_types({"ssn": values})["ssn"] is not EntityType.NATIONAL_ID

    def test_an_ssn_column_of_other_values_is_other(self):
        assert _entity_types({"ssn_verified": ["yes", "no"] * (ROWS // 2)})["ssn_verified"] is EntityType.OTHER

    def test_an_api_key_column_needs_keys(self):
        keys = [f"sk-{i:04d}abcdefghijklmnop" for i in range(ROWS)]
        assert _entity_types({"api_key": keys})["api_key"] is EntityType.API_KEY
        assert _entity_types({"token_count_label": ["low", "high"] * (ROWS // 2)})["token_count_label"] is (
            EntityType.OTHER
        )


@pytest.mark.unit
class TestIdentifiers:
    def test_unique_uuids_are_ids_whatever_the_name(self):
        values = [f"123e4567-e89b-12d3-a456-{i:012d}" for i in range(ROWS)]
        assert _entity_types({"ref_token_x": values})["ref_token_x"] is EntityType.UNIQUE_IDENTIFIER
        assert _entity_types({"session": values[:2] * (ROWS // 2)})["session"] is EntityType.OTHER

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

    def test_without_a_group_column_an_id_may_repeat_a_little(self):
        visits = [f"PT-{i // 2:05d}" for i in range(ROWS)]  # half the values are distinct
        assert _entity_types({"patient_id": visits})["patient_id"] is EntityType.UNIQUE_IDENTIFIER

    def test_without_a_group_column_a_code_shared_by_many_rows_is_not_an_id(self):
        wards = [f"W-{i // 4:03d}" for i in range(ROWS)]  # a quarter of the values are distinct
        assert _entity_types({"ward_id": wards})["ward_id"] is EntityType.OTHER

    @pytest.mark.parametrize("name", ["patientunitstayid", "uniquepid", "customerid"])
    def test_run_together_id_names_are_ids(self, name: str):
        assert _entity_types({name: [f"{100000 + i}" for i in range(ROWS)]})[name] is EntityType.UNIQUE_IDENTIFIER

    @pytest.mark.parametrize("name", ["valid", "covid", "android", "paid", "number_of_followers"])
    def test_names_that_only_look_like_ids_are_not_id_names(self, name: str):
        assert _entity_types({name: [f"{100000 + i}" for i in range(ROWS)]})[name] is EntityType.OTHER


@pytest.mark.unit
class TestColumnMask:
    def test_an_id_column_gets_the_mask_its_values_share(self):
        values = [f"CUST-{100000 + i * 7}" for i in range(200)] + ["", None]

        assert column_mask(pd.Series(values)) == "CUST-10[01]###"

    def test_a_phone_column_keeps_its_fixed_digits(self):
        values = []
        for i in range(50):
            values.extend(f"{area}-555-01{i:02d}" for area in ("415", "312"))

        assert column_mask(pd.Series(values)) == "[34]1[25]-555-01[01234]#"

    def test_a_mask_must_match_99_percent_of_the_rows(self):
        values = [f"CUST-{100000 + i}" for i in range(180)] + [f"C-{i}" for i in range(20)]

        assert column_mask(pd.Series(values)) is None

    def test_a_distinct_column_needs_more_mask_values_than_rows(self):
        assert column_mask(pd.Series([f"ID-{i}" for i in range(10)])) is None

    def test_a_column_with_repeats_needs_more_mask_values_than_distinct_values(self):
        values = [f"ID-{i:03d}" for i in range(1000)] * 2 + ["ID.000", "ID.000"]  # ID-### prints 1,000 values
        assert column_mask(pd.Series(values)) is None

    def test_uuids_get_no_mask(self):
        assert column_mask(pd.Series([f"00000000-0000-4000-8000-{i:012d}" for i in range(ROWS)])) is None


@pytest.mark.unit
class TestValueTypes:
    def test_a_date_of_birth_takes_its_pattern_as_the_format(self):
        text = pd.DataFrame({"dob": [f"1980-01-{day:02d}" for day in range(1, 29)], "visit_date": ["2024-02-01"] * 28})
        df, profile = read_columns(text, from_text=True)
        found = classify_columns(df, profile)
        assert found["dob"].entity_type is EntityType.DATE_OF_BIRTH
        assert found["dob"].pattern == "%Y-%m-%d"
        assert found["visit_date"].entity_type is EntityType.OTHER

    def test_a_birth_time_of_day_is_not_a_date_of_birth(self):
        text = pd.DataFrame({"birth_time": [f"{hour:02d}:30" for hour in range(24)]})
        df, profile = read_columns(text, from_text=True)
        assert profile["birth_time"].is_time_only()
        assert classify_columns(df, profile)["birth_time"].entity_type is EntityType.OTHER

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
