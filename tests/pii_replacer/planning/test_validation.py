# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.data import DataParameters
from nemo_safe_synthesizer.config.replace_pii import (
    ENTITY_BY_TYPE,
    ConditioningColumn,
    EntityType,
    PiiColumnPlan,
    PiiReplacementPlan,
)
from nemo_safe_synthesizer.errors import InternalError, ParameterError
from nemo_safe_synthesizer.pii_replacer.planning import validate_plan
from nemo_safe_synthesizer.pii_replacer.planning.patterns import NAME_PART_PLACEHOLDERS


def _validate(df: pd.DataFrame, plan: PiiReplacementPlan, *, data_config: DataParameters) -> None:
    """Validate ``plan`` checking every column's pattern, as for patterns the user set."""
    validate_plan(
        df, plan, data_config=data_config, check_patterns={spec.column_name for spec in plan.columns_to_replace}
    )


@pytest.fixture
def fixture_pii_df() -> pd.DataFrame:
    """Return representative structured PII columns for plan validation."""
    return pd.DataFrame(
        {
            "patient_id": [1, 2],
            "name": ["Ada Lovelace", "Grace Hopper"],
            "email": ["ada@example.com", "grace@example.com"],
            "phone": ["+1-202-555-0101", "+1-303-555-0102"],
            "dob": ["12/10/1815", "12/09/1906"],
        }
    )


@pytest.mark.unit
class TestValidatePlan:
    def test_accepts_valid_dependencies_and_patterns(self, fixture_pii_df: pd.DataFrame) -> None:
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="name",
                    entity_type=EntityType.FULL_NAME,
                    pattern="{First} {Last}",
                ),
                PiiColumnPlan(
                    column_name="email",
                    entity_type=EntityType.EMAIL,
                    pattern="{first}@{domain}",
                    depends_on=[ConditioningColumn(column_name="name", entity_type=EntityType.FULL_NAME)],
                ),
                PiiColumnPlan(
                    column_name="phone",
                    entity_type=EntityType.PHONE_NUMBER,
                    pattern="+1-###-555-####",
                ),
                PiiColumnPlan(
                    column_name="dob",
                    entity_type=EntityType.DATE_OF_BIRTH,
                    pattern="%m/%d/%Y",
                ),
            ]
        )

        _validate(fixture_pii_df, plan, data_config=DataParameters())

    def test_accepts_timezone_bearing_strftime_pattern(self) -> None:
        dataframe = pd.DataFrame({"timestamp": ["2001-02-03+0000", "1999-12-31-0500"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="timestamp",
                    entity_type=EntityType.DATE_OF_BIRTH,
                    pattern="%Y-%m-%d%z",
                )
            ]
        )

        _validate(dataframe, plan, data_config=DataParameters())

    def test_accepts_unpadded_strftime_pattern(self) -> None:
        dataframe = pd.DataFrame({"dob": ["1/2/1980", "12/25/1980"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(column_name="dob", entity_type=EntityType.DATE_OF_BIRTH, pattern="%-m/%-d/%Y")
            ]
        )

        _validate(dataframe, plan, data_config=DataParameters())

    @pytest.mark.parametrize("pattern", ["%m/%d/%Y|%d/%m/%Y", "%d %d"])
    def test_rejects_strftime_pattern_with_repeated_directive(self, fixture_pii_df: pd.DataFrame, pattern: str) -> None:
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="dob",
                    entity_type=EntityType.DATE_OF_BIRTH,
                    pattern=pattern,
                )
            ]
        )

        with pytest.raises(ParameterError, match="is not valid strftime"):
            _validate(fixture_pii_df, plan, data_config=DataParameters())

    @pytest.mark.parametrize(
        ("pattern", "value"),
        [
            ("#", "7"),
            ("^", "A"),
            ("@", "a"),
            ("&", "7"),
            ("%", "a"),
            ("*", "Z"),
            ("[abc]", "b"),
        ],
    )
    def test_accepts_every_documented_character_mask_token(self, pattern: str, value: str) -> None:
        dataframe = pd.DataFrame({"identifier": [value]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="identifier",
                    entity_type=EntityType.UNIQUE_IDENTIFIER,
                    pattern=pattern,
                )
            ]
        )

        _validate(dataframe, plan, data_config=DataParameters())

    @pytest.mark.parametrize("escaped", ["#", "^", "@", "%", "&", "*", "[", "]", "\\"])
    def test_accepts_every_documented_character_mask_escape(self, escaped: str) -> None:
        dataframe = pd.DataFrame({"identifier": [f"{escaped}7"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="identifier",
                    entity_type=EntityType.UNIQUE_IDENTIFIER,
                    pattern=f"\\{escaped}#",
                )
            ]
        )

        _validate(dataframe, plan, data_config=DataParameters())

    @pytest.mark.parametrize("pattern", [r"\d#", r"\s#", "#\\"])
    def test_rejects_unsupported_or_incomplete_character_mask_escape(self, pattern: str) -> None:
        dataframe = pd.DataFrame({"identifier": ["d7"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="identifier",
                    entity_type=EntityType.UNIQUE_IDENTIFIER,
                    pattern=pattern,
                )
            ]
        )

        with pytest.raises(ParameterError, match="unsupported character|trailing"):
            _validate(dataframe, plan, data_config=DataParameters())

    def test_rejects_an_unmatched_closing_bracket_in_a_character_mask(self) -> None:
        dataframe = pd.DataFrame({"identifier": ["ID-011"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(column_name="identifier", entity_type=EntityType.UNIQUE_IDENTIFIER, pattern="ID-01]#")
            ]
        )

        with pytest.raises(ParameterError, match="unmatched"):
            _validate(dataframe, plan, data_config=DataParameters())

    @pytest.mark.parametrize("placeholder", NAME_PART_PLACEHOLDERS)
    def test_accepts_every_documented_name_part_placeholder(self, placeholder: str) -> None:
        definition = NAME_PART_PLACEHOLDERS[placeholder]
        is_email_only = definition.part in {"domain", "organization"}
        pattern = f"x@{placeholder}" if is_email_only else placeholder
        value = "x@example.com" if is_email_only else ("A" if definition.initial else "Ada")
        dataframe = pd.DataFrame({"value": [value]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="value",
                    entity_type=EntityType.EMAIL if is_email_only else EntityType.FULL_NAME,
                    pattern=pattern,
                )
            ]
        )

        _validate(dataframe, plan, data_config=DataParameters())

    def test_rejects_undocumented_name_part_case_variant(self) -> None:
        dataframe = pd.DataFrame({"name": ["Ada"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="name",
                    entity_type=EntityType.FULL_NAME,
                    pattern="{fIrSt}",
                )
            ]
        )

        with pytest.raises(ParameterError, match="unknown placeholder"):
            _validate(dataframe, plan, data_config=DataParameters())

    def test_accepts_email_name_parts_pattern_with_digit_token(self) -> None:
        dataframe = pd.DataFrame({"email": ["ada1@example.com", "grace2@example.com"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="email",
                    entity_type=EntityType.EMAIL,
                    pattern="{first}#@{domain}",
                )
            ]
        )

        _validate(dataframe, plan, data_config=DataParameters())

    def test_accepts_email_organization_placeholder(self) -> None:
        dataframe = pd.DataFrame({"email": ["ada@mail.example.org"]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="email",
                    entity_type=EntityType.EMAIL,
                    pattern="{first}@mail.{organization}.org",
                )
            ]
        )

        _validate(dataframe, plan, data_config=DataParameters())

    def test_allows_replacing_the_group_column(self, fixture_pii_df: pd.DataFrame) -> None:
        plan = PiiReplacementPlan(
            columns_to_replace=[PiiColumnPlan(column_name="patient_id", entity_type=EntityType.UNIQUE_IDENTIFIER)],
        )

        _validate(
            fixture_pii_df,
            plan,
            data_config=DataParameters(group_training_examples_by="patient_id"),
        )

    def test_configured_group_column_must_exist(self, fixture_pii_df: pd.DataFrame) -> None:
        plan = PiiReplacementPlan()

        # With no group column, record-consistent replacement needs no group validation.
        _validate(fixture_pii_df, plan, data_config=DataParameters())

        with pytest.raises(ParameterError, match="group column 'missing_group' is not present"):
            _validate(
                fixture_pii_df,
                plan,
                data_config=DataParameters(group_training_examples_by="missing_group"),
            )

    def test_warns_on_pattern_below_coverage_threshold(
        self, fixture_pii_df: pd.DataFrame, caplog: pytest.LogCaptureFixture
    ) -> None:
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(
                    column_name="phone",
                    entity_type=EntityType.PHONE_NUMBER,
                    pattern="###-###-####",
                )
            ]
        )

        _validate(fixture_pii_df, plan, data_config=DataParameters())

        assert "pattern '###-###-####' covers only 0.0% of non-null values" in caplog.text

    def test_checks_only_the_patterns_it_is_given(self, fixture_pii_df: pd.DataFrame) -> None:
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(column_name="dob", entity_type=EntityType.DATE_OF_BIRTH, pattern="%d %d"),
            ]
        )

        validate_plan(fixture_pii_df, plan, data_config=DataParameters(), check_patterns=set())

    def test_accepts_identifier_mask_even_when_every_value_is_an_original(self) -> None:
        dataframe = pd.DataFrame({"user": [f"USER-{value}" for value in range(10)]})
        plan = PiiReplacementPlan(
            columns_to_replace=[
                PiiColumnPlan(column_name="user", entity_type=EntityType.UNIQUE_IDENTIFIER, pattern="USER-#")
            ]
        )

        _validate(dataframe, plan, data_config=DataParameters())

    def test_missing_matcher_is_an_internal_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        entity = ENTITY_BY_TYPE[EntityType.UNIQUE_IDENTIFIER]
        monkeypatch.setitem(ENTITY_BY_TYPE, EntityType.UNIQUE_IDENTIFIER, replace(entity, pattern_syntax=None))
        dataframe = pd.DataFrame({"identifier": ["7"]})
        plan = PiiReplacementPlan.model_construct(
            columns_to_replace=[
                PiiColumnPlan.model_construct(
                    column_name="identifier",
                    entity_type=EntityType.UNIQUE_IDENTIFIER,
                    pattern="#",
                    depends_on=[],
                )
            ],
        )

        with pytest.raises(InternalError, match="has no matcher"):
            _validate(dataframe, plan, data_config=DataParameters())
