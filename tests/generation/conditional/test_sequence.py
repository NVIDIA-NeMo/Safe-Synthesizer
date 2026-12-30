# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-step conditions for requested time-series sequences, built from static plans on saved-model stand-ins."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from nemo_safe_synthesizer.errors import GenerationError
from nemo_safe_synthesizer.generation.conditional import ConditionalGenerationError, ConditionalMode
from nemo_safe_synthesizer.generation.conditional.positions import Timeline
from nemo_safe_synthesizer.generation.conditional.sequence import (
    SequenceCondition,
    SequenceProgress,
    grid_seconds,
    sequence_outcome,
    static_sequence_conditions,
    step_position,
)
from nemo_safe_synthesizer.generation.timeseries_prompting import build_record_prefix

from .conftest import SavedModel, save_model

# Grouped, fixed-shape devices: every device has four daily rows from 2026-01-01, and ``note`` is sometimes missing.
_DEVICES = pd.DataFrame(
    {
        "device": ["D1"] * 4 + ["D2"] * 4,
        "date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"] * 2,
        "mode": ["eco"] * 4 + ["boost"] * 4,
        "note": [None, "check", None, "check", "check", None, "check", None],
        "temp_c": [21.0, 21.3, 21.1, 21.6, 24.0, 24.4, 24.2, 24.9],
    }
)


@pytest.fixture
def fixture_device_model() -> SavedModel:
    """Deterministic grouped model on ``_DEVICES``, ordered by ``date``."""
    return save_model(_DEVICES, is_timeseries=True, group_training_examples_by="device", timestamp_column="date")


def _timeline(model: SavedModel) -> Timeline:
    metadata = model.metadata.timeseries_metadata
    assert metadata is not None
    return Timeline.from_artifact(model.config, metadata)


def _columns(model: SavedModel) -> list[str]:
    return list(model.schema["properties"])


def _only(conditions: tuple[SequenceCondition, ...]) -> SequenceCondition:
    assert len(conditions) == 1
    return conditions[0]


class TestStaticSequenceConditions:
    def test_single_series_holds_values_and_starts_at_the_requested_date(self, fixture_sensor_model, fixture_request):
        plan = fixture_sensor_model.plan(fixture_request("date,sensor_type\n2026-01-03,indoor\n"))

        condition = _only(static_sequence_conditions(plan, position_on_first_row=False))

        assert (condition.row, condition.group, condition.start_step) == (1, None, 2)
        assert dict(condition.held) == {"sensor_type": "indoor"}
        assert dict(condition.first_row) == {}

    def test_grouped_series_has_one_condition_per_group_in_request_order(self, fixture_device_model, fixture_request):
        plan = fixture_device_model.plan(
            fixture_request("device,date,mode,note\nD2,2026-01-02,boost,\nD1,2026-01-01,eco,check\n")
        )

        conditions = static_sequence_conditions(plan, position_on_first_row=False)

        assert [(c.row, c.group, c.start_step) for c in conditions] == [(1, "D2", 1), (2, "D1", 0)]
        assert [dict(c.held) for c in conditions] == [
            {"mode": "boost", "note": None},
            {"mode": "eco", "note": "check"},
        ]

    def test_timestamp_free_series_starts_at_the_saved_start(self, fixture_untimed_sensor_model, fixture_request):
        plan = fixture_untimed_sensor_model.plan(fixture_request("sensor_type\nindoor\n"))

        condition = _only(static_sequence_conditions(plan, position_on_first_row=False))

        assert plan.position_column is None
        assert (condition.group, condition.start_step) == (None, 0)
        assert dict(condition.held) == {"sensor_type": "indoor"}

    def test_flexible_series_holds_its_source_timestamp_on_the_first_row_only(
        self, fixture_grouped_conversation_model, fixture_request
    ):
        plan = fixture_grouped_conversation_model.plan(
            fixture_request("conversation_id,turn,action\nC202,2,lookup_order\n")
        )

        condition = _only(static_sequence_conditions(plan, position_on_first_row=True))

        assert (condition.group, condition.start_step) == ("C202", 0)
        assert dict(condition.first_row) == {"turn": 2}
        assert dict(condition.held) == {"action": "lookup_order"}
        assert dict(condition.values_for(0)) == {"turn": 2, "action": "lookup_order"}
        assert dict(condition.values_for(1)) == {"action": "lookup_order"}

    def test_only_static_plans_are_accepted(self, fixture_customer_model):
        plan = fixture_customer_model.plan(pd.DataFrame({"segment": ["premium"]}))

        with pytest.raises(GenerationError, match="Expected a static conditional plan"):
            static_sequence_conditions(plan, position_on_first_row=False)


class TestHeldValues:
    @pytest.fixture
    def fixture_condition(self, fixture_device_model, fixture_request) -> SequenceCondition:
        plan = fixture_device_model.plan(fixture_request("device,date,mode,note\nD2,2026-01-02,boost,\n"))
        return _only(static_sequence_conditions(plan, position_on_first_row=False))

    @pytest.mark.parametrize("step", [1, 2, 3], ids=["first", "middle", "last"])
    def test_every_step_holds_the_same_values_including_a_missing_one(self, fixture_condition, step):
        assert dict(fixture_condition.values_for(step)) == {"mode": "boost", "note": None}

    @pytest.mark.parametrize("step", [1, 2, 3], ids=["first", "middle", "last"])
    @pytest.mark.parametrize("note", [None, math.nan, "absent"], ids=["null", "nan", "absent"])
    def test_rows_keeping_the_values_match_at_every_step(self, fixture_condition, step, note):
        record = {"device": "D2", "date": "2026-01-03", "mode": "boost", "temp_c": 24.1}
        if note != "absent":
            record["note"] = note

        assert fixture_condition.mismatches(step, record) == ()

    @pytest.mark.parametrize("step", [1, 3], ids=["first", "last"])
    def test_rows_that_change_a_value_are_reported(self, fixture_condition, step):
        record = {"device": "D2", "mode": "eco", "note": "check", "temp_c": 24.1}

        assert fixture_condition.mismatches(step, record) == ("mode", "note")

    def test_position_is_not_compared_as_a_held_value(self, fixture_condition):
        assert fixture_condition.mismatches(1, {"date": "2026-01-04", "mode": "boost", "note": None}) == ()


class TestPrefixItems:
    def test_group_and_position_come_first_then_held_values_in_model_order(self, fixture_device_model, fixture_request):
        plan = fixture_device_model.plan(fixture_request("note,mode,date,device\n,boost,2026-01-02,D2\n"))
        condition = _only(static_sequence_conditions(plan, position_on_first_row=False))
        timeline = _timeline(fixture_device_model)
        identity = [("device", "D2"), ("date", step_position(timeline, 2))]

        items = condition.prefix_items(2, identity=identity, columns=_columns(fixture_device_model))

        assert items == [("device", "D2"), ("date", "2026-01-03"), ("mode", "boost"), ("note", None)]
        assert build_record_prefix(items, fixture_device_model.schema) == (
            '{"device":"D2","date":"2026-01-03","mode":"boost","note":null,"'
        )

    def test_flexible_end_marker_is_never_supplied(self, fixture_grouped_conversation_model, fixture_request):
        plan = fixture_grouped_conversation_model.plan(
            fixture_request("conversation_id,turn,action\nC202,2,lookup_order\n")
        )
        condition = _only(static_sequence_conditions(plan, position_on_first_row=True))
        columns = _columns(fixture_grouped_conversation_model)
        identity = [
            ("conversation_id", "C202"),
            ("_time_idx", step_position(_timeline(fixture_grouped_conversation_model), 0)),
        ]

        first = condition.prefix_items(0, identity=identity, columns=columns)
        later = condition.prefix_items(1, identity=[("conversation_id", "C202"), ("_time_idx", 1)], columns=columns)

        assert columns[-1] == "_is_last_row"
        assert first == [("conversation_id", "C202"), ("_time_idx", 0), ("turn", 2), ("action", "lookup_order")]
        assert later == [("conversation_id", "C202"), ("_time_idx", 1), ("action", "lookup_order")]

    def test_a_column_the_model_does_not_have_is_rejected(self):
        condition = SequenceCondition(row=1, group=None, start_step=0, held={"unknown": 1})

        with pytest.raises(GenerationError, match="does not have"):
            condition.prefix_items(0, identity=[("date", "2026-01-01")], columns=["date", "value"])


class TestStepPosition:
    def test_deterministic_positions_advance_from_a_start_that_is_not_the_saved_start(self, fixture_sensor_model):
        timeline = _timeline(fixture_sensor_model)

        assert [step_position(timeline, step) for step in (2, 3, 9)] == ["2026-01-03", "2026-01-04", "2026-01-10"]
        start = grid_seconds(timeline, 2)
        assert start is not None
        assert grid_seconds(timeline, 3) == start + 86400

    def test_timestamp_free_positions_count_elapsed_seconds(self, fixture_untimed_sensor_model):
        timeline = _timeline(fixture_untimed_sensor_model)

        assert [step_position(timeline, step) for step in range(3)] == ["0", "1", "2"]

    def test_flexible_positions_are_the_sequence_index(self, fixture_grouped_conversation_model):
        timeline = _timeline(fixture_grouped_conversation_model)

        assert [step_position(timeline, step) for step in range(3)] == [0, 1, 2]
        assert grid_seconds(timeline, 1) is None


class TestSequenceProgress:
    def test_next_step_counts_accepted_rows_from_the_start_step(self):
        progress = SequenceProgress(SequenceCondition(row=1, group=None, start_step=2, held={"a": 1}))

        progress.accept(1)
        progress.accept(2)

        assert progress.next_step == 5

    def test_failure_reason_names_the_changed_columns_and_how_far_it_got(self):
        progress = SequenceProgress(SequenceCondition(row=1, group="D2", start_step=1, held={}), expected_rows=3)
        progress.accept(1)
        progress.reject(["mode", "note"])

        progress.fail()

        assert progress.failure == "Generation stopped after 1 of 3 rows; the last rejected row changed 'mode', 'note'."

    def test_failure_without_a_mismatch_says_no_candidate_passed(self):
        progress = SequenceProgress(SequenceCondition(row=1, group=None, start_step=0, held={}))

        progress.fail()

        assert progress.failure == "Generation stopped after 0 rows; no candidate for the next row passed the checks."

    def test_outcome_lists_unfulfilled_sequences_in_request_order(self):
        done = SequenceProgress(SequenceCondition(row=1, group="D1", start_step=0, held={}))
        done.finish()
        failed = SequenceProgress(SequenceCondition(row=2, group="D2", start_step=0, held={}))
        failed.fail("every candidate changed 'mode'")

        outcome = sequence_outcome(ConditionalMode.STATIC, [done, failed])

        assert (outcome.requested, outcome.fulfilled, outcome.complete) == (2, 1, False)
        assert str(ConditionalGenerationError(outcome)) == (
            "Conditional generation completed 1 of 2 requested sequences, so no synthetic data was saved.\n"
            "- Row 2, group 'D2': every candidate changed 'mode'"
        )

    def test_outcome_is_complete_when_every_sequence_finished(self, fixture_sensor_model, fixture_request):
        plan = fixture_sensor_model.plan(fixture_request("date,sensor_type\n2026-01-01,indoor\n"))
        conditions = static_sequence_conditions(plan, position_on_first_row=False)
        progress = [SequenceProgress(condition) for condition in conditions]
        for item in progress:
            item.finish()

        assert sequence_outcome(plan.mode, progress).complete
