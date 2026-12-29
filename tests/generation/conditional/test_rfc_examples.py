# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The examples from the conditional generation RFC's "Request Format and Examples" tab.

Requests are copied from the RFC. Review-thread IDs (R01 and so on) refer to the
RFC comment ledger; examples that settled a thread name it in their docstring.
"""

from __future__ import annotations

import pytest

from nemo_safe_synthesizer.generation.conditional import ConditionalMode, ConditionalRequestError

from .conftest import save_model, training_table


def _codes(error: pytest.ExceptionInfo[ConditionalRequestError]) -> list[str]:
    return [issue.code for issue in error.value.issues]


class TestTabular:
    def test_segment_and_region_hold_on_six_records(self, fixture_customer_model, fixture_request):
        request = fixture_request(
            "segment,region\npremium,Denver\nstandard,Seattle\npremium,Seattle\n"
            "standard,Denver\npremium,Austin\nstandard,Austin\n"
        )

        plan = fixture_customer_model.plan(request)

        assert plan.mode is ConditionalMode.TABULAR
        assert plan.mode.output_rule == "one generated row per request row"
        assert plan.condition_columns == ("segment", "region")
        assert plan.generated_columns == ("age", "account_type", "monthly_spend")
        assert [dict(row.values) for row in plan.rows][:2] == [
            {"segment": "premium", "region": "Denver"},
            {"segment": "standard", "region": "Seattle"},
        ]
        assert [row.step for row in plan.rows] == [None] * 6

    def test_unseen_category_rejects_the_whole_request(self, fixture_customer_model, fixture_request):
        """R34: an unsupported value rejects the whole input; no row is silently dropped."""
        request = fixture_request("segment,region\npremium,Denver\nstandard,Boston\n")

        with pytest.raises(ConditionalRequestError) as error:
            fixture_customer_model.plan(request)

        (issue,) = error.value.issues
        assert (issue.code, issue.row, issue.column) == ("unsupported_value", 2, "region")
        assert "'Austin', 'Denver', 'Seattle'" in issue.remedy

    def test_new_number_inside_the_training_range_and_new_combination_pass(
        self, fixture_customer_model, fixture_request
    ):
        """R49, R55: numbers may be new inside the training range; new combinations of seen values pass."""
        request = fixture_request("segment,region,account_type,age\nstandard,Denver,savings,40\n")

        plan = fixture_customer_model.plan(request)

        assert dict(plan.rows[0].values) == {
            "segment": "standard",
            "age": 40,
            "region": "Denver",
            "account_type": "savings",
        }

    def test_number_outside_the_training_range_fails(self, fixture_customer_model, fixture_request):
        request = fixture_request("age\n70\n")

        with pytest.raises(ConditionalRequestError) as error:
            fixture_customer_model.plan(request)

        assert _codes(error) == ["unsupported_value"]
        assert "29" in error.value.issues[0].remedy and "62" in error.value.issues[0].remedy

    def test_duplicate_rows_are_separate_work_items(self, fixture_customer_model, fixture_request):
        request = fixture_request("segment,region\npremium,Denver\npremium,Denver\n")

        plan = fixture_customer_model.plan(request)

        assert [row.row for row in plan.rows] == [1, 2]
        assert plan.rows[0].values == plan.rows[1].values


class TestStaticSensor:
    def test_date_and_sensor_type_hold_from_the_first_day(self, fixture_sensor_model, fixture_request):
        """R19, R20 (D03), edge case 1: the static request omits the readings it wants generated."""
        plan = fixture_sensor_model.plan(fixture_request("date,sensor_type\n2026-01-01,indoor\n"))

        assert plan.mode is ConditionalMode.STATIC
        assert plan.mode.output_rule == "each sequence runs until it ends"
        assert plan.position_column == "date"
        assert plan.generated_columns == ("temp_c", "humidity_pct")
        (row,) = plan.rows
        assert (dict(row.values), row.step) == ({"date": "2026-01-01", "sensor_type": "indoor"}, 0)

    def test_start_on_a_later_training_day_is_placed_on_that_day(self, fixture_sensor_model, fixture_request):
        plan = fixture_sensor_model.plan(fixture_request("date,sensor_type\n2026-01-04,indoor\n"))

        assert plan.rows[0].step == 3

    def test_start_not_seen_in_training_fails(self, fixture_sensor_model, fixture_request):
        """R02 (D04): a strict-mode start must be a training timestamp, not an arbitrary new date."""
        with pytest.raises(ConditionalRequestError) as error:
            fixture_sensor_model.plan(fixture_request("date,sensor_type\n2026-01-15,indoor\n"))

        (issue,) = error.value.issues
        assert (issue.code, issue.column) == ("position_not_in_training", "date")
        assert "from 2026-01-01 to 2026-01-10, every 86400 seconds" in issue.remedy

    def test_start_off_the_saved_interval_fails(self, fixture_request):
        """R02 (D04): a strict-mode start must also fall on the saved interval."""
        training = training_table("sensor_daily.csv").assign(minute=[60 * i for i in range(10)]).drop(columns="date")
        model = save_model(training, is_timeseries=True, timestamp_column="minute", timestamp_format="elapsed_seconds")

        with pytest.raises(ConditionalRequestError) as error:
            model.plan(fixture_request("minute,sensor_type\n90,indoor\n"))

        assert _codes(error) == ["position_not_in_training"]


class TestContinuationSensor:
    def test_four_observed_days_continue_from_the_fifth(self, fixture_sensor_model, fixture_request):
        """R23, R28: a full source header is observed history to continue from."""
        request = fixture_request(
            "date,sensor_type,temp_c,humidity_pct\n2026-01-01,indoor,21.0,46\n2026-01-02,indoor,21.2,45\n"
            "2026-01-03,indoor,21.4,44\n2026-01-04,indoor,21.6,43\n"
        )

        plan = fixture_sensor_model.plan(request)

        assert plan.mode is ConditionalMode.CONTINUATION
        assert plan.generated_columns == ()
        assert [row.step for row in plan.rows] == [0, 1, 2, 3]

    def test_one_complete_row_is_enough_history(self, fixture_sensor_model, fixture_request):
        """R29, edge case 1: one complete observation is continuation; no minimum history length."""
        plan = fixture_sensor_model.plan(
            fixture_request("date,sensor_type,temp_c,humidity_pct\n2026-01-01,indoor,21.0,46\n")
        )

        assert plan.mode is ConditionalMode.CONTINUATION
        assert [row.step for row in plan.rows] == [0]


class TestTrajectoryConversation:
    def test_five_turns_hold_their_actions(self, fixture_conversation_model, fixture_request):
        """R22: a multirow subset is a trajectory with one output row per request row."""
        request = fixture_request(
            "turn,action\n1,ask_order_status\n2,lookup_order\n3,ask_delivery_date\n4,share_status\n5,confirm_delivery\n"
        )

        plan = fixture_conversation_model.plan(request)

        assert plan.mode is ConditionalMode.TRAJECTORY
        assert plan.mode.output_rule == "one generated row per request row"
        assert plan.generated_columns == ("role", "topic", "outcome", "channel", "language", "priority", "tier")
        assert [row.step for row in plan.rows] == [0, 1, 2, 3, 4]


class TestEdgeCases:
    def test_1_one_row_conversation_subset_is_static(self, fixture_conversation_model, fixture_request):
        """R07, edge case 1: one constrained turn reads as static; the reason names the one-row rule."""
        plan = fixture_conversation_model.plan(fixture_request("turn,action\n2,lookup_order\n"))

        assert plan.mode is ConditionalMode.STATIC
        assert "one row per sequence" in plan.mode_reason
        assert plan.rows[0].step == 1

    def test_2_missing_action_fails_when_training_had_none(self, fixture_conversation_model, fixture_request):
        """R37, edge case 2: an empty cell requests a missing value; it is not a wildcard."""
        with pytest.raises(ConditionalRequestError) as error:
            fixture_conversation_model.plan(fixture_request("turn,action\n1,ask_order_status\n2,\n"))

        (issue,) = error.value.issues
        assert (issue.code, issue.row, issue.column) == ("unsupported_missing_value", 2, "action")

    def test_2_missing_action_is_kept_when_training_had_missing_actions(self, fixture_request):
        """R37, edge case 2: with missing actions in training, the request keeps a missing action at turn 2."""
        training = training_table("conversation.csv")
        training.loc[2, "action"] = None
        model = save_model(training, is_timeseries=True, timestamp_column="turn", timestamp_interval_seconds=1)

        plan = model.plan(fixture_request("turn,action\n1,ask_order_status\n2,\n"))

        assert plan.mode is ConditionalMode.TRAJECTORY
        assert plan.rows[1].values == {"turn": 2, "action": None}

    def test_3_skipped_turns_fail_with_the_turns_to_add(self, fixture_conversation_model, fixture_request):
        """R06, edge case 3: NSS returns one row per request row and does not insert turns 3 and 4."""
        with pytest.raises(ConditionalRequestError) as error:
            fixture_conversation_model.plan(
                fixture_request("turn,action\n1,ask_order_status\n2,lookup_order\n5,confirm_delivery\n")
            )

        (issue,) = error.value.issues
        assert (issue.code, issue.row, issue.column) == ("position_gap", 3, "turn")
        assert issue.remedy.startswith("Add rows for 3, 4;")

    def test_4_one_bad_group_fails_the_whole_request(self, fixture_grouped_conversation_model, fixture_request):
        """R24, edge case 4: C101 passes, but C202 repeats turn 1, so nothing is generated."""
        request = fixture_request(
            "conversation_id,turn,action\nC101,1,ask_order_status\nC101,2,lookup_order\n"
            "C202,1,request_return\nC202,1,check_policy\n"
        )

        with pytest.raises(ConditionalRequestError) as error:
            fixture_grouped_conversation_model.plan(request)

        (issue,) = error.value.issues
        assert (issue.code, issue.row, issue.column, issue.group) == ("duplicate_position", 4, "turn", "C202")

    @pytest.mark.parametrize(
        ("request_text", "code", "column"),
        [
            pytest.param(
                "conversation_id,turn,action\nC999,1,ask_order_status\n",
                "unknown_group",
                "conversation_id",
                id="unknown-group",
            ),
            pytest.param(
                "conversation_id,turn,action\nC101,1,approve_refund\n",
                "unsupported_value",
                "action",
                id="unseen-action",
            ),
        ],
    )
    def test_4_unknown_group_or_action_fails(
        self, fixture_grouped_conversation_model, fixture_request, request_text, code, column
    ):
        """R18, edge case 4: groups and categories must come from training; new group IDs are future scope."""
        with pytest.raises(ConditionalRequestError) as error:
            fixture_grouped_conversation_model.plan(fixture_request(request_text))

        (issue,) = error.value.issues
        assert (issue.code, issue.column) == (code, column)

    def test_5_mixed_group_lengths_make_every_group_a_trajectory(
        self, fixture_grouped_conversation_model, fixture_request
    ):
        """R01, R05, edge case 5: accepted as one trajectory job, though the RFC text still says reject.

        The review thread settled on run-level routing: C202 has two rows, so the
        whole request is a trajectory, and C101's single row is a one-step trajectory.
        """
        request = fixture_request(
            "conversation_id,turn,action\nC101,1,ask_order_status\nC202,1,request_return\nC202,2,check_policy\n"
        )

        plan = fixture_grouped_conversation_model.plan(request)

        assert plan.mode is ConditionalMode.TRAJECTORY
        assert "group 'C202' has 2 rows" in plan.mode_reason
        assert plan.groups == ("C101", "C202")
        assert [(row.group, row.step) for row in plan.rows] == [("C101", 0), ("C202", 0), ("C202", 1)]

    @pytest.mark.parametrize("column", ["_time_idx", "_is_last_row", "__nss_sequence_id"])
    def test_6_internal_columns_fail(self, fixture_grouped_conversation_model, fixture_request, column):
        """Edge case 6: users supply only original training columns."""
        request = fixture_request(f"conversation_id,turn,action,{column}\nC101,1,ask_order_status,0\n")

        with pytest.raises(ConditionalRequestError) as error:
            fixture_grouped_conversation_model.plan(request)

        (issue,) = error.value.issues
        assert (issue.code, issue.column) == ("internal_column", column)

    def test_6_generated_timestamp_of_a_timestamp_free_series_is_internal(
        self, fixture_untimed_sensor_model, fixture_request
    ):
        with pytest.raises(ConditionalRequestError) as error:
            fixture_untimed_sensor_model.plan(fixture_request("temp_c,elapsed_seconds\n21.1,0\n"))

        assert _codes(error) == ["internal_column"]

    def test_7_history_with_a_partial_last_turn_fails_at_the_blank_cells(
        self, fixture_conversation_model, fixture_request
    ):
        """R29, edge case 7: trailing blanks are observed missing values, never filled or read as a trajectory."""
        with pytest.raises(ConditionalRequestError) as error:
            fixture_conversation_model.plan(fixture_request(_EDGE_7_REQUEST))

        assert [(issue.code, issue.row, issue.column) for issue in error.value.issues] == [
            ("unsupported_missing_value", 5, "topic"),
            ("unsupported_missing_value", 5, "outcome"),
        ]

    def test_7_history_with_a_partial_last_turn_continues_when_blanks_are_supported(self, fixture_request):
        """R29, edge case 7: with missing topics and outcomes in training, the block is history ending at turn 5."""
        training = training_table("conversation.csv")
        training.loc[7, ["topic", "outcome"]] = None
        model = save_model(training, is_timeseries=True, timestamp_column="turn", timestamp_interval_seconds=1)

        plan = model.plan(fixture_request(_EDGE_7_REQUEST))

        assert plan.mode is ConditionalMode.CONTINUATION
        assert [row.step for row in plan.rows] == [0, 1, 2, 3, 4]
        assert plan.rows[4].values["topic"] is None


_EDGE_7_REQUEST = (
    "turn,role,action,topic,outcome,channel,language,priority,tier\n"
    "1,user,ask_order_status,order_status,pending,chat,en,normal,gold\n"
    "2,agent,lookup_order,order_status,pending,chat,en,normal,gold\n"
    "3,agent,share_status,order_status,pending,chat,en,normal,gold\n"
    "4,user,ask_delivery_date,order_status,pending,chat,en,normal,gold\n"
    "5,agent,confirm_delivery,,,chat,en,normal,gold\n"
)


class TestTimestampFreeSeries:
    def test_three_temperatures_are_a_trajectory_from_the_saved_start(
        self, fixture_untimed_sensor_model, fixture_request
    ):
        """R04, R26: a timestamp-free request starts at the saved first position, in input row order."""
        plan = fixture_untimed_sensor_model.plan(fixture_request("temp_c\n21.1\n21.5\n21.9\n"))

        assert plan.mode is ConditionalMode.TRAJECTORY
        assert plan.position_column is None
        assert plan.generated_columns == ("sensor_type", "humidity_pct")
        assert [row.step for row in plan.rows] == [0, 1, 2]

    def test_one_temperature_is_static_from_the_saved_start(self, fixture_untimed_sensor_model, fixture_request):
        """R26: the starting convention also applies to static requests."""
        plan = fixture_untimed_sensor_model.plan(fixture_request("temp_c\n21.1\n"))

        assert plan.mode is ConditionalMode.STATIC
        assert plan.rows[0].step == 0

    def test_full_header_rows_are_history_from_the_saved_start(self, fixture_untimed_sensor_model, fixture_request):
        """R03, R26: history starts at the first position; a later starting offset is future scope."""
        plan = fixture_untimed_sensor_model.plan(
            fixture_request("sensor_type,temp_c,humidity_pct\nindoor,21.0,46\nindoor,21.2,45\n")
        )

        assert plan.mode is ConditionalMode.CONTINUATION
        assert [row.step for row in plan.rows] == [0, 1]
