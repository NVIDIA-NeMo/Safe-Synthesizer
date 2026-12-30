# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conditional request preflight rules beyond the RFC examples."""

from __future__ import annotations

import pandas as pd
import pytest

from nemo_safe_synthesizer.errors import DataError, InternalError
from nemo_safe_synthesizer.generation.conditional import (
    ConditionalMode,
    ConditionalRequestError,
    ConditionalRequestIssue,
)

from .conftest import save_model, training_table


def _codes(error: pytest.ExceptionInfo[ConditionalRequestError]) -> list[str]:
    return [issue.code for issue in error.value.issues]


class TestReadingTheRequest:
    def test_csv_and_dataframe_give_the_same_plan_in_any_column_order(self, fixture_sensor_model, fixture_request):
        """R11, R37: CLI paths and SDK dataframes share one plan; request column order does not matter."""
        from_csv = fixture_sensor_model.plan(fixture_request("sensor_type,date\nindoor,2026-01-01\n"))
        from_dataframe = fixture_sensor_model.plan(pd.DataFrame({"date": ["2026-01-01"], "sensor_type": ["indoor"]}))

        assert from_csv == from_dataframe
        assert from_csv.condition_columns == ("date", "sensor_type")

    def test_repeated_csv_header_is_rejected_under_its_renamed_name(self, fixture_customer_model, fixture_request):
        """Pandas reads a repeated CSV header as ``region.1``, which the model was not trained on."""
        with pytest.raises(ConditionalRequestError) as error:
            fixture_customer_model.plan(fixture_request("region,region\nDenver,Austin\n"))

        (issue,) = error.value.issues
        assert (issue.code, issue.column) == ("unknown_column", "region.1")

    def test_repeated_dataframe_column_is_reported(self, fixture_customer_model):
        request = pd.DataFrame([["Denver", "Austin"]], columns=["region", "region"])

        with pytest.raises(ConditionalRequestError) as error:
            fixture_customer_model.plan(request)

        assert _codes(error) == ["duplicate_column"]

    @pytest.mark.parametrize("text", ["", "segment,region\n"], ids=["empty-file", "header-only"])
    def test_request_without_rows_fails(self, fixture_customer_model, fixture_request, text):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_customer_model.plan(fixture_request(text))

        assert _codes(error) == ["empty_request"]

    def test_unknown_columns_are_all_reported(self, fixture_customer_model, fixture_request):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_customer_model.plan(fixture_request("segment,city,zip\npremium,Boulder,80301\n"))

        assert [(issue.code, issue.column) for issue in error.value.issues] == [
            ("unknown_column", "city"),
            ("unknown_column", "zip"),
        ]


class TestSavedModel:
    @pytest.mark.parametrize(
        "request_text",
        ["segment,region\npremium,Denver\n", "date,sensor_type,temp_c,humidity_pct\n2026-01-01,indoor,21.0,46\n"],
        ids=["tabular", "continuation"],
    )
    def test_model_trained_in_fixed_order_fails_for_every_mode(self, fixture_request, request_text):
        """R45: older fixed-order models get a retraining error, including for continuation."""
        if request_text.startswith("segment"):
            model = save_model(training_table("customers.csv"), shuffled=False)
        else:
            model = save_model(
                training_table("sensor_daily.csv"), shuffled=False, is_timeseries=True, timestamp_column="date"
            )

        with pytest.raises(ConditionalRequestError) as error:
            model.plan(fixture_request(request_text))

        (issue,) = error.value.issues
        assert issue.code == "model_not_trained_with_shuffled_order"
        assert "training.use_shuffled_order: true" in issue.remedy

    def test_grouped_model_without_time_series_fails(self, fixture_request):
        """R10, R21 (D02): the old sequential mode trained on whole groups and is not supported."""
        model = save_model(training_table("conversations_grouped.csv"), group_training_examples_by="conversation_id")

        with pytest.raises(ConditionalRequestError) as error:
            model.plan(fixture_request("conversation_id,action\nC101,ask_order_status\n"))

        assert _codes(error) == ["grouped_model_without_time_series"]

    def test_float_outside_the_training_range_fails_whatever_the_generation_settings(self, fixture_request):
        model = save_model(training_table("customers.csv"), enforce_numeric_range=False)

        with pytest.raises(ConditionalRequestError) as error:
            model.plan(fixture_request("monthly_spend\n400.0\n"))

        (issue,) = error.value.issues
        assert (issue.code, issue.column) == ("unsupported_value", "monthly_spend")


class TestModeRules:
    def test_tabular_request_with_every_column_has_nothing_to_generate(self, fixture_customer_model, fixture_request):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_customer_model.plan(
                fixture_request("segment,age,region,account_type,monthly_spend\npremium,42,Denver,checking,95.0\n")
            )

        assert _codes(error) == ["nothing_to_generate"]

    def test_static_request_with_only_a_position_holds_nothing(self, fixture_sensor_model, fixture_request):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_sensor_model.plan(fixture_request("date\n2026-01-01\n"))

        assert _codes(error) == ["no_condition"]

    def test_every_value_column_without_the_position_has_nothing_to_generate(
        self, fixture_sensor_model, fixture_request
    ):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_sensor_model.plan(fixture_request("sensor_type,temp_c,humidity_pct\nindoor,21.0,46\n"))

        (issue,) = error.value.issues
        assert issue.code == "nothing_to_generate"
        assert "add 'date' to continue" in issue.remedy

    def test_trajectory_without_positions_fails(self, fixture_conversation_model, fixture_request):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_conversation_model.plan(fixture_request("action\nask_order_status\nlookup_order\n"))

        assert _codes(error) == ["missing_order_column"]

    def test_grouped_request_needs_the_group_column(self, fixture_grouped_conversation_model, fixture_request):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_grouped_conversation_model.plan(fixture_request("turn,action\n1,ask_order_status\n"))

        assert _codes(error) == ["missing_group_column"]

    def test_row_without_a_group_fails(self, fixture_grouped_conversation_model, fixture_request):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_grouped_conversation_model.plan(
                fixture_request("conversation_id,turn,action\nC101,1,ask_order_status\n,2,lookup_order\n")
            )

        (issue,) = error.value.issues
        assert (issue.code, issue.row) == ("missing_group", 2)


class TestPositions:
    def test_history_that_reaches_the_last_training_day_has_nothing_left(self, fixture_sensor_model, fixture_request):
        request = fixture_request(
            "date,sensor_type,temp_c,humidity_pct\n2026-01-09,indoor,22.6,40\n2026-01-10,indoor,22.8,40\n"
        )

        with pytest.raises(ConditionalRequestError) as error:
            fixture_sensor_model.plan(request)

        (issue,) = error.value.issues
        assert (issue.code, issue.row) == ("sequence_full", 2)

    def test_timestamp_free_trajectory_longer_than_training_sequences_fails(
        self, fixture_untimed_sensor_model, fixture_request
    ):
        request = fixture_request("temp_c\n" + "21.5\n" * 11)

        with pytest.raises(ConditionalRequestError) as error:
            fixture_untimed_sensor_model.plan(request)

        assert _codes(error) == ["sequence_too_long"]

    def test_flexible_history_as_long_as_the_longest_group_has_nothing_left(
        self, fixture_grouped_conversation_model, fixture_request
    ):
        rows = "".join(f"C101,{turn},user,ask_order_status\n" for turn in range(1, 8))

        with pytest.raises(ConditionalRequestError) as error:
            fixture_grouped_conversation_model.plan(fixture_request("conversation_id,turn,role,action\n" + rows))

        assert _codes(error) == ["sequence_full"]

    def test_unparseable_and_missing_positions_fail(self, fixture_sensor_model, fixture_request):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_sensor_model.plan(
                fixture_request("date,sensor_type,temp_c,humidity_pct\nJan 1,indoor,21.0,46\n,indoor,21.2,45\n")
            )

        assert _codes(error) == ["invalid_position", "missing_position"]

    def test_fractional_turn_is_not_a_training_position(self, fixture_conversation_model, fixture_request):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_conversation_model.plan(fixture_request("turn,action\n1.5,lookup_order\n"))

        assert _codes(error) == ["position_not_in_training"]

    def test_out_of_order_positions_fail(self, fixture_conversation_model, fixture_request):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_conversation_model.plan(fixture_request("turn,action\n2,lookup_order\n1,ask_order_status\n"))

        assert _codes(error) == ["position_out_of_order"]

    def test_flexible_model_accepts_irregular_spacing_without_an_asserted_interval(self, fixture_request):
        """Irregular training never implies a fixed interval; positions only need to increase."""
        training = pd.DataFrame(
            {
                "device": ["a"] * 4 + ["b"] * 3,
                "seen_at": [
                    "2026-01-01",
                    "2026-01-03",
                    "2026-01-04",
                    "2026-01-09",
                    "2026-01-02",
                    "2026-01-05",
                    "2026-01-06",
                ],
                "status": ["on", "off", "on", "off", "on", "off", "on"],
                "battery": [90, 80, 75, 60, 95, 85, 70],
            }
        )
        model = save_model(
            training, is_timeseries=True, group_training_examples_by="device", timestamp_column="seen_at"
        )
        timeseries_metadata = model.metadata.timeseries_metadata
        assert timeseries_metadata is not None and timeseries_metadata.flexible is not None

        plan = model.plan(fixture_request("device,seen_at,status\na,2026-01-01,on\na,2026-01-07,off\n"))

        assert plan.mode is ConditionalMode.TRAJECTORY
        assert [row.step for row in plan.rows] == [0, 1]


class TestError:
    def test_error_lists_every_issue_with_location_and_remedy(self):
        error = ConditionalRequestError(
            [
                ConditionalRequestIssue(
                    code="duplicate_position",
                    message="1 repeats the position of row 3.",
                    remedy="Give each row in a sequence its own position.",
                    row=4,
                    column="turn",
                    group="C202",
                ),
                ConditionalRequestIssue(code="empty_request", message="No rows.", remedy="Add rows."),
            ]
        )

        assert isinstance(error, DataError)
        assert str(error) == (
            "The conditional request has 2 problems, so generation did not start.\n"
            "- Row 4, column 'turn', group 'C202': 1 repeats the position of row 3. "
            "Give each row in a sequence its own position.\n"
            "- No rows. Add rows."
        )

    def test_error_needs_an_issue(self):
        with pytest.raises(InternalError, match="at least one issue"):
            ConditionalRequestError([])
