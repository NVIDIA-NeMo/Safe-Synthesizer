# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tabular conditional generation bookkeeping: prompts, retries, held values, and output order."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.generate import ValidationParameters
from nemo_safe_synthesizer.errors import InternalError
from nemo_safe_synthesizer.generation.batch import Batch
from nemo_safe_synthesizer.generation.conditional import (
    ConditionalMode,
    ConditionalPlan,
    ConditionalRow,
    ConditionValue,
)
from nemo_safe_synthesizer.generation.conditional.tabular import (
    MAX_CANDIDATES_PER_ROW,
    TabularRequest,
    build_row_prefix,
    unheld_columns,
)
from nemo_safe_synthesizer.generation.processors import TabularDataProcessor
from nemo_safe_synthesizer.generation.results import GenerationBatches

from .conftest import SavedModel

_GENERATED = ("age", "account_type", "monthly_spend")


def _plan(*values: Mapping[str, ConditionValue], columns: tuple[str, ...] = ("segment", "region")) -> ConditionalPlan:
    return ConditionalPlan(
        mode=ConditionalMode.TABULAR,
        mode_reason="The model was trained without time series.",
        condition_columns=columns,
        generated_columns=_GENERATED,
        group_column=None,
        position_column=None,
        rows=tuple(
            ConditionalRow(row=number, group=None, values=dict(row_values), step=None)
            for number, row_values in enumerate(values, start=1)
        ),
    )


def _rest(age: int = 42, account_type: str = "checking", monthly_spend: float = 95.0) -> str:
    """Completion text after a ``segment``/``region`` prefix, ending the record the way the model would."""
    return f'age":{age},"account_type":"{account_type}","monthly_spend":{monthly_spend}}}'


@pytest.fixture
def fixture_schema(fixture_customer_model: SavedModel) -> dict:
    """Saved schema of the RFC customer table: ``segment``, ``age``, ``region``, ``account_type``, ``monthly_spend``."""
    return fixture_customer_model.schema


def _batch(schema: dict, texts: list[str]) -> Batch:
    batch = Batch(processor=TabularDataProcessor(schema=schema, config=ValidationParameters()))
    for index, text in enumerate(texts):
        batch.process(index, text)
    return batch


class TestBuildRowPrefix:
    def test_prefix_follows_model_column_order(self, fixture_customer_model):
        plan = fixture_customer_model.plan(pd.DataFrame({"region": ["Denver"], "segment": ["premium"]}))

        assert build_row_prefix(plan.rows[0], plan.condition_columns, fixture_customer_model.schema) == (
            '{"segment":"premium","region":"Denver","'
        )

    def test_values_take_their_schema_types(self, fixture_schema):
        row = ConditionalRow(row=1, group=None, values={"monthly_spend": 95, "age": 40.0}, step=None)

        assert build_row_prefix(row, ("age", "monthly_spend"), fixture_schema) == '{"age":40,"monthly_spend":95.0,"'

    def test_requested_missing_value_is_written_as_null(self):
        schema = {"properties": {"action": {"type": ["string", "null"]}, "turn": {"type": "integer"}}}
        row = ConditionalRow(row=1, group=None, values={"action": None}, step=None)

        assert build_row_prefix(row, ("action",), schema) == '{"action":null,"'


class TestUnheldColumns:
    @pytest.mark.parametrize(
        ("requested", "written"),
        [
            pytest.param("Denver", "Denver", id="same-text"),
            pytest.param(40, 40.0, id="int-as-float"),
            pytest.param(None, float("nan"), id="missing"),
            pytest.param("80202", 80202, id="digit-text-read-as-number"),
            pytest.param("True", True, id="text-read-as-boolean"),
        ],
    )
    def test_value_holds(self, requested, written):
        assert unheld_columns({"column": requested}, {"column": written}) == ()

    @pytest.mark.parametrize(
        ("requested", "written"),
        [
            pytest.param("Denver", "Austin", id="changed-text"),
            pytest.param("02134", 2134, id="leading-zero-dropped"),
            pytest.param(40, 41, id="changed-number"),
            pytest.param(None, "x", id="missing-filled"),
            pytest.param("80202", 80202.0, id="digit-text-read-as-float"),
        ],
    )
    def test_value_does_not_hold(self, requested, written):
        assert unheld_columns({"column": requested}, {"column": written}) == ("column",)


class TestTabularRequest:
    def test_repeated_rows_are_independent_items(self, fixture_schema):
        request = TabularRequest(
            _plan({"segment": "premium", "region": "Denver"}, {"segment": "premium", "region": "Denver"}),
            fixture_schema,
            patience=3,
        )
        first, second = request.items
        batch = _batch(fixture_schema, [first.prefix + _rest(age=42)])

        request.review(batch, [first])

        assert [item.row.row for item in request.items] == [1, 2]
        assert first.prefix == second.prefix
        assert first.fulfilled
        assert request.pending == [second]

    def test_valid_record_holding_the_values_fulfills_its_row(self, fixture_schema):
        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=3)
        (item,) = request.items

        request.review(_batch(fixture_schema, [item.prefix + _rest()]), [item])

        assert item.attempts == 1
        assert item.record == {
            "segment": "premium",
            "region": "Denver",
            "age": 42,
            "account_type": "checking",
            "monthly_spend": 95.0,
        }
        assert request.outcome().complete

    def test_record_that_writes_a_held_column_again_is_rejected(self, fixture_schema):
        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=3)
        (item,) = request.items
        completion = 'age":42,"region":"Austin","account_type":"checking","monthly_spend":95.0}'
        batch = _batch(fixture_schema, [item.prefix + completion])

        request.review(batch, [item])

        assert not item.fulfilled
        assert item.last_rejection == "Changed the requested value in 'region'"
        assert batch.num_valid_records == 0
        assert batch.num_invalid_records == 1

    def test_truncated_completion_has_no_record(self, fixture_schema):
        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=3)
        (item,) = request.items

        request.review(_batch(fixture_schema, [item.prefix + 'age":42,"account_t']), [item])

        assert item.last_rejection == "The completion ended before a complete record."

    @pytest.mark.parametrize(
        ("detailed_errors", "expected"),
        [
            pytest.param(False, "Invalid field value", id="category"),
            pytest.param(True, "'gold' is not one of ['checking', 'savings']", id="detailed"),
        ],
    )
    def test_schema_rejection_is_reported(self, fixture_schema, detailed_errors, expected):
        request = TabularRequest(
            _plan({"segment": "premium", "region": "Denver"}),
            fixture_schema,
            patience=3,
            detailed_errors=detailed_errors,
        )
        (item,) = request.items

        request.review(_batch(fixture_schema, [item.prefix + _rest(account_type="gold")]), [item])

        assert item.last_rejection == expected

    def test_records_after_the_requested_one_are_discarded(self, fixture_schema):
        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=3)
        (item,) = request.items
        another = '{"segment":"standard","region":"Austin",' + '"' + _rest(age=30)
        batch = _batch(fixture_schema, [item.prefix + _rest() + "\n" + another])

        request.review(batch, [item])

        assert item.fulfilled
        assert batch.num_valid_records == 1

    def test_post_processing_that_changes_a_held_value_rejects_the_candidate(self, fixture_schema):
        def data_actions_fn(batch: pd.DataFrame, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
            return batch.assign(region="Austin"), batch.iloc[0:0]

        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=3)
        (item,) = request.items
        batch = _batch(fixture_schema, [item.prefix + _rest()])
        batches = GenerationBatches(target_num_records=1, data_actions_fn=data_actions_fn)

        batches.postprocess_batch(batch, commit_history=False)
        request.review(batch, [item])
        batches.commit_history(batch)

        assert not item.fulfilled
        assert item.last_rejection == "Changed the requested value in 'region'"

    def test_first_passing_candidate_fulfills_the_row_and_later_ones_are_discarded(self, fixture_schema):
        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=3)
        (item,) = request.items
        batch = _batch(
            fixture_schema,
            [item.prefix + _rest(account_type="gold"), item.prefix + _rest(age=31), item.prefix + _rest(age=32)],
        )

        request.review(batch, [item, item, item])

        assert item.record is not None
        assert item.record["age"] == 31
        assert item.attempts == 2
        assert batch.num_valid_records == 1
        assert batch.num_invalid_records == 1
        assert batch.num_prompts == 3

    def test_repeated_rows_take_their_own_candidates_in_round_robin_order(self, fixture_schema):
        row = {"segment": "premium", "region": "Denver"}
        request = TabularRequest(_plan(row, row), fixture_schema, patience=3)
        first, second = request.items
        prefix = first.prefix
        batch = _batch(fixture_schema, [prefix + _rest(age=age) for age in (30, 31, 32, 33)])

        request.review(batch, [first, second, first, second])

        assert first.record is not None
        assert second.record is not None
        assert (first.record["age"], second.record["age"]) == (30, 31)
        assert batch.num_valid_records == 2

    def test_review_needs_one_candidate_per_item(self, fixture_schema):
        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=3)

        with pytest.raises(InternalError, match="can't be matched"):
            request.review(_batch(fixture_schema, []), list(request.items))

    def test_round_shares_the_capacity_evenly_in_round_robin_order(self, fixture_schema):
        request = TabularRequest(
            _plan(
                {"segment": "premium", "region": "Denver"},
                {"segment": "standard", "region": "Austin"},
                {"segment": "premium", "region": "Seattle"},
            ),
            fixture_schema,
            patience=3,
        )
        first, second, third = request.items

        assert request.plan_round(10) == [[first, second, third] * 3]

    def test_round_over_capacity_gives_each_row_one_candidate_across_batches(self, fixture_schema):
        request = TabularRequest(
            _plan(
                {"segment": "premium", "region": "Denver"},
                {"segment": "standard", "region": "Austin"},
                {"segment": "premium", "region": "Seattle"},
            ),
            fixture_schema,
            patience=3,
        )
        first, second, third = request.items

        assert request.plan_round(2) == [[first, second], [third]]

    def test_round_for_the_last_row_is_capped(self, fixture_schema):
        request = TabularRequest(
            _plan({"segment": "premium", "region": "Denver"}, {"segment": "standard", "region": "Austin"}),
            fixture_schema,
            patience=3,
        )
        first, second = request.items
        request.review(_batch(fixture_schema, [first.prefix + _rest()]), [first])

        assert request.plan_round(100) == [[second] * MAX_CANDIDATES_PER_ROW]

    def test_round_is_empty_once_every_row_is_fulfilled(self, fixture_schema):
        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=3)
        (item,) = request.items
        request.review(_batch(fixture_schema, [item.prefix + _rest()]), [item])

        assert request.plan_round(100) == []

    def test_round_needs_positive_capacity(self, fixture_schema):
        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=3)

        with pytest.raises(ValueError, match="capacity must be at least 1"):
            request.plan_round(0)

    def test_sampling_stops_after_patience_rounds_without_progress(self, fixture_schema):
        request = TabularRequest(
            _plan({"segment": "premium", "region": "Denver"}, {"segment": "standard", "region": "Austin"}),
            fixture_schema,
            patience=2,
        )
        first, second = request.items

        request.end_round()
        assert not request.done
        request.review(_batch(fixture_schema, [first.prefix + _rest()]), [first])
        request.end_round()
        assert not request.done
        request.end_round()
        assert not request.done
        request.end_round()

        assert request.done
        assert request.pending == [second]

    def test_sampling_stops_when_every_row_is_fulfilled(self, fixture_schema):
        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=5)
        (item,) = request.items

        request.review(_batch(fixture_schema, [item.prefix + _rest()]), [item])

        assert request.done

    def test_outcome_explains_each_unfulfilled_row(self, fixture_schema):
        request = TabularRequest(
            _plan({"segment": "premium", "region": "Denver"}, {"segment": "standard", "region": "Austin"}),
            fixture_schema,
            patience=1,
        )
        first, second = request.items
        request.review(
            _batch(fixture_schema, [first.prefix + _rest(), second.prefix + _rest(account_type="gold")]),
            [first, second],
        )
        request.review(_batch(fixture_schema, [second.prefix + "age"]), [second])

        outcome = request.outcome()

        assert outcome.requested == 2
        assert outcome.fulfilled == 1
        (unfulfilled,) = outcome.unfulfilled
        assert unfulfilled.row == 2
        assert unfulfilled.group is None
        assert unfulfilled.reason == (
            "No valid record held the requested values in 2 attempts. "
            "Last rejection: The completion ended before a complete record."
        )

    def test_output_follows_request_order(self, fixture_schema):
        request = TabularRequest(
            _plan({"segment": "premium", "region": "Denver"}, {"segment": "standard", "region": "Austin"}),
            fixture_schema,
            patience=3,
        )
        first, second = request.items
        request.review(_batch(fixture_schema, [second.prefix + _rest(age=30)]), [second])
        request.review(_batch(fixture_schema, [first.prefix + _rest(age=50)]), [first])

        df = request.to_dataframe(["segment", "age", "region", "account_type", "monthly_spend"])

        assert df["region"].tolist() == ["Denver", "Austin"]
        assert df["age"].tolist() == [50, 30]
        assert list(df.columns) == ["segment", "age", "region", "account_type", "monthly_spend"]

    def test_output_needs_every_row_fulfilled(self, fixture_schema):
        request = TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=3)

        with pytest.raises(InternalError, match="before every request row is fulfilled"):
            request.to_dataframe(["segment"])

    def test_output_check_catches_values_the_round_trip_changes(self):
        schema = {"properties": {"zip": {"type": "string"}, "spend": {"type": "number"}}, "required": ["zip", "spend"]}
        request = TabularRequest(_plan({"zip": "02134"}, {"zip": "80202"}, columns=("zip",)), schema, patience=3)
        first, second = request.items
        batch = _batch(schema, [first.prefix + 'spend":1.5}', second.prefix + 'spend":2.5}'])
        request.review(batch, [first, second])

        df = request.to_dataframe(["zip", "spend"])
        outcome = request.check_dataframe(df)

        assert df["zip"].tolist() == [2134, 80202]
        assert [item.row for item in outcome.unfulfilled] == [1]
        assert "changes 'zip'" in outcome.unfulfilled[0].reason

    def test_output_check_passes_a_preserved_missing_value(self):
        schema = {
            "properties": {"action": {"type": ["string", "null"]}, "turn": {"type": "integer"}},
            "required": ["action", "turn"],
        }
        request = TabularRequest(_plan({"action": None}, columns=("action",)), schema, patience=3)
        (item,) = request.items
        request.review(_batch(schema, [item.prefix + 'turn":3}']), [item])

        df = request.to_dataframe(["action", "turn"])

        assert df["action"].isna().tolist() == [True]
        assert request.check_dataframe(df).complete

    def test_only_tabular_plans_are_accepted(self, fixture_schema):
        plan = ConditionalPlan(
            mode=ConditionalMode.STATIC,
            mode_reason="",
            condition_columns=("segment",),
            generated_columns=(),
            group_column=None,
            position_column=None,
            rows=(),
        )

        with pytest.raises(InternalError, match="needs a tabular plan"):
            TabularRequest(plan, fixture_schema, patience=3)

    def test_patience_must_be_positive(self, fixture_schema):
        with pytest.raises(ValueError, match="patience must be at least 1"):
            TabularRequest(_plan({"segment": "premium", "region": "Denver"}), fixture_schema, patience=0)
