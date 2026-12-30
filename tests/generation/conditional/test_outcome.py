# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checking requested values on generated records, and reporting unfulfilled request items."""

from __future__ import annotations

import math

import pytest

from nemo_safe_synthesizer.errors import GenerationError
from nemo_safe_synthesizer.generation.conditional import (
    ConditionalGenerationError,
    ConditionalMode,
    ConditionalOutcome,
    UnfulfilledItem,
    mismatched_columns,
)


class TestMismatchedColumns:
    def test_matching_record_has_no_mismatches(self):
        assert mismatched_columns({"region": "Denver", "age": 40}, {"region": "Denver", "age": 40.0, "tier": "x"}) == ()

    def test_changed_values_are_listed_in_request_order(self):
        record = {"region": "Austin", "age": 41, "segment": "premium"}

        assert mismatched_columns({"segment": "premium", "region": "Denver", "age": 40}, record) == ("region", "age")

    @pytest.mark.parametrize("generated", [None, math.nan], ids=["null", "nan"])
    def test_requested_missing_value_matches_a_generated_missing_value(self, generated):
        assert mismatched_columns({"action": None}, {"action": generated}) == ()

    @pytest.mark.parametrize(
        ("requested", "written"),
        [
            pytest.param("Denver", "Denver", id="same-text"),
            pytest.param(40, 40.0, id="int-as-float"),
            pytest.param("80202", 80202, id="digit-text-read-as-number"),
            pytest.param("True", True, id="text-read-as-boolean"),
        ],
    )
    def test_value_holds_after_the_csv_round_trip(self, requested, written):
        assert mismatched_columns({"column": requested}, {"column": written}) == ()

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
        assert mismatched_columns({"column": requested}, {"column": written}) == ("column",)

    def test_absent_column_counts_as_missing(self):
        assert mismatched_columns({"action": None}, {}) == ()
        assert mismatched_columns({"action": "lookup_order"}, {}) == ("action",)


class TestConditionalGenerationError:
    def test_message_lists_each_unfulfilled_item(self):
        outcome = ConditionalOutcome(
            mode=ConditionalMode.STATIC,
            requested=3,
            unfulfilled=(UnfulfilledItem(row=2, group="C202", reason="every candidate changed 'action'"),),
        )

        error = ConditionalGenerationError(outcome)

        assert isinstance(error, GenerationError)
        assert error.outcome.fulfilled == 2
        assert str(error) == (
            "Conditional generation completed 2 of 3 requested sequences, so no synthetic data was saved.\n"
            "- Row 2, group 'C202': every candidate changed 'action'"
        )

    def test_long_lists_are_truncated(self):
        items = tuple(UnfulfilledItem(row=row, group=None, reason="no valid record") for row in range(1, 26))

        error = ConditionalGenerationError(
            ConditionalOutcome(mode=ConditionalMode.TABULAR, requested=30, unfulfilled=items)
        )

        assert str(error).startswith("Conditional generation completed 5 of 30 requested rows")
        assert str(error).endswith("- and 5 more")

    def test_complete_outcome_is_not_an_error(self):
        with pytest.raises(ValueError, match="unfulfilled item"):
            ConditionalGenerationError(ConditionalOutcome(mode=ConditionalMode.TABULAR, requested=1))
