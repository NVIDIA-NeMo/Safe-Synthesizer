# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for ``generation.requests`` config validation and request preparation."""

import re

import jsonschema
import pytest

from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.config.generate import GenerateParameters, GenerationRequest, RequestConstraint
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.generation.regex_manager import build_record_continuation_regex
from nemo_safe_synthesizer.generation.requests import (
    RequestRejected,
    conditioned_first,
    constrain_schema,
    prepare_request,
    reorder_schema,
)

SCHEMA = {
    "type": "object",
    "properties": {
        "workclass": {"type": "string", "enum": ["Private", "State-gov", "?"]},
        "age": {"type": "integer", "minimum": 17, "maximum": 90},
        "hours": {"type": "number", "minimum": 1.0, "maximum": 99.0},
        "children": {"type": "integer", "enum": [0, 1, 2, 3]},
        "sex": {"type": "string", "enum": ["Male", "Female"]},
    },
    "required": ["workclass", "age", "hours", "children", "sex"],
}
COLUMNS = list(SCHEMA["properties"])


def _request(**kwargs) -> GenerationRequest:
    return GenerationRequest.model_validate({"id": "r", "count": 3} | kwargs)


class TestRequestConfig:
    def test_defaults_to_grammar_enforcement(self):
        request = _request(constraints={"sex": {"enum": ["Female"]}})
        assert request.enforce == "grammar"
        assert request.max_attempts is None

    def test_rejects_a_column_in_both_prefix_and_constraints(self):
        with pytest.raises(ValueError, match="both a prefix and a constraint"):
            _request(prefix={"workclass": "Private"}, constraints={"workclass": {"enum": ["?"]}})

    def test_rejection_sampling_needs_max_attempts(self):
        with pytest.raises(ValueError, match="needs max_attempts"):
            _request(constraints={"sex": {"enum": ["Female"]}}, enforce="reject")
        assert _request(constraints={"sex": {"enum": ["Female"]}}, enforce="reject", max_attempts=50).max_attempts == 50

    @pytest.mark.parametrize(
        "constraint",
        [{}, {"enum": []}, {"enum": ["a"], "minimum": 1}, {"minimum": 1}, {"minimum": 5, "maximum": 1}],
    )
    def test_constraint_shapes(self, constraint):
        with pytest.raises(ValueError, match="request"):
            RequestConstraint.model_validate(constraint)

    def test_requests_exclude_condition_and_global_grammar(self):
        requests = [{"id": "a", "count": 1}]
        with pytest.raises(ValueError, match="cannot be combined"):
            GenerateParameters.model_validate({"requests": requests, "condition": {"workclass": "Private"}})
        with pytest.raises(ValueError, match="structured_generation.enabled=False"):
            GenerateParameters.model_validate({"requests": requests, "structured_generation": {"enabled": True}})

    def test_requests_need_unique_ids_and_a_non_empty_list(self):
        with pytest.raises(ValueError, match="unique"):
            GenerateParameters.model_validate({"requests": [{"id": "a", "count": 1}, {"id": "a", "count": 2}]})
        with pytest.raises(ValueError, match="at least one"):
            GenerateParameters.model_validate({"requests": []})

    def test_requests_are_tabular_and_grouped_only(self):
        with pytest.raises(ValueError, match="not supported in time-series mode"):
            SafeSynthesizerParameters.model_validate(
                {
                    "generation": {"requests": [{"id": "a", "count": 1}]},
                    "time_series": {
                        "is_timeseries": True,
                        "timestamp_column": "t",
                        "timestamp_format": "elapsed_seconds",
                    },
                    "data": {"group_training_examples_by": "g", "order_training_examples_by": "t"},
                }
            )

    def test_seed_is_optional(self):
        assert GenerateParameters().seed is None
        assert GenerateParameters(seed=101).seed == 101


class TestPrepareRequest:
    def test_enum_constraint_narrows_the_schema_without_touching_the_input(self):
        prepared = prepare_request(_request(constraints={"sex": {"enum": ["Female"]}}), SCHEMA, COLUMNS)

        assert prepared.schema["properties"]["sex"] == {"enum": ["Female"]}
        assert SCHEMA["properties"]["sex"]["enum"] == ["Male", "Female"]
        assert prepared.prefix is None
        assert prepared.uses_grammar

    def test_unseen_category_is_rejected(self):
        with pytest.raises(RequestRejected, match="not seen in training"):
            prepare_request(_request(constraints={"workclass": {"enum": ["Never-worked"]}}), SCHEMA, COLUMNS)

    def test_unknown_column_is_rejected(self):
        with pytest.raises(RequestRejected, match="not in the trained schema"):
            prepare_request(_request(constraints={"race": {"enum": ["x"]}}), SCHEMA, COLUMNS)

    def test_integer_range_is_clipped_to_the_training_range(self):
        prepared = prepare_request(_request(constraints={"age": {"minimum": 80, "maximum": 120}}), SCHEMA, COLUMNS)

        assert prepared.schema["properties"]["age"] == {"type": "integer", "minimum": 80, "maximum": 90}
        assert prepared.notes == ["column 'age': range clipped to the training range [80, 90]"]

    def test_range_disjoint_from_training_is_rejected(self):
        with pytest.raises(RequestRejected, match="outside the training range"):
            prepare_request(_request(constraints={"age": {"minimum": 95, "maximum": 99}}), SCHEMA, COLUMNS)

    def test_decimal_range_needs_rejection_sampling(self):
        constraints = {"hours": {"minimum": 40.0, "maximum": 60.0}}
        with pytest.raises(RequestRejected, match="decimal ranges"):
            prepare_request(_request(constraints=constraints), SCHEMA, COLUMNS)
        prepared = prepare_request(
            _request(constraints=constraints, enforce="reject", max_attempts=10), SCHEMA, COLUMNS
        )
        assert prepared.schema["properties"]["hours"]["minimum"] == 40.0
        assert not prepared.uses_grammar

    def test_range_on_an_enum_column_becomes_an_enum_subset(self):
        schema, _ = constrain_schema(SCHEMA, {"children": RequestConstraint(minimum=2, maximum=10)})
        assert schema["properties"]["children"] == {"enum": [2, 3]}

    def test_prefix_is_built_and_pins_validation(self):
        prepared = prepare_request(
            _request(prefix={"workclass": "?", "age": 30}, constraints={"sex": {"enum": ["Male"]}}), SCHEMA, COLUMNS
        )

        assert prepared.prefix == '{"workclass":"?","age":30,"'
        assert prepared.schema["properties"]["workclass"] == {"enum": ["?"]}
        assert prepared.schema["properties"]["age"] == {"enum": [30]}

    def test_prefix_must_cover_leading_columns(self):
        with pytest.raises(RequestRejected):
            prepare_request(_request(prefix={"age": 30}), SCHEMA, COLUMNS)


class TestAllowUnseenValues:
    """``allow_unseen_values`` serves prefix values outside the training data, with a note."""

    @pytest.mark.parametrize(("column", "value"), [("workclass", "Never-worked"), ("age", 95)])
    def test_unseen_prefix_values_are_refused_by_default(self, column, value):
        with pytest.raises(RequestRejected):
            prepare_request(_request(prefix={column: value}), SCHEMA, COLUMNS, any_order=True)

    @pytest.mark.parametrize(
        ("column", "value", "prefix"),
        [("workclass", "Never-worked", '{"workclass":"Never-worked","'), ("age", 95, '{"age":95,"')],
    )
    def test_opted_in_prefix_is_served_and_validates_the_requested_value(self, column, value, prefix):
        prepared = prepare_request(_request(prefix={column: value}), SCHEMA, COLUMNS, any_order=True, allow_unseen=True)

        assert prepared.prefix == prefix
        assert prepared.unseen_columns == [column]
        assert prepared.schema["properties"][column] == {"enum": [value]}
        assert "unvalidated extrapolation" in prepared.notes[0]
        record = {"workclass": "Private", "age": 30, "hours": 40.0, "children": 1, "sex": "Male"} | {column: value}
        jsonschema.validate(record, prepared.schema)

    def test_seen_values_are_not_flagged(self):
        prepared = prepare_request(_request(prefix={"age": 30}), SCHEMA, COLUMNS, any_order=True, allow_unseen=True)
        assert prepared.unseen_columns == [] and prepared.notes == []

    def test_constraints_still_refuse_unseen_values(self):
        with pytest.raises(RequestRejected, match="not seen in training"):
            prepare_request(
                _request(constraints={"workclass": {"enum": ["Never-worked"]}}), SCHEMA, COLUMNS, allow_unseen=True
            )

    def test_request_setting_overrides_the_generation_setting(self):
        request = _request(prefix={"age": 95}, allow_unseen_values=False)
        with pytest.raises(RequestRejected):
            prepare_request(request, SCHEMA, COLUMNS, any_order=True, allow_unseen=True)
        opted_in = _request(prefix={"age": 95}, allow_unseen_values=True)
        assert prepare_request(opted_in, SCHEMA, COLUMNS, any_order=True).unseen_columns == ["age"]
        assert GenerateParameters().allow_unseen_values is False


class TestAnyOrder:
    """Adapters trained with ``data.shuffle_column_order`` put each request's columns first."""

    def test_conditioned_first_and_reorder_schema(self):
        assert conditioned_first(COLUMNS, ["sex", "age", "race"]) == ["sex", "age", "workclass", "hours", "children"]
        reordered = reorder_schema(SCHEMA, ["sex", "age", "workclass", "hours", "children"])
        assert list(reordered["properties"]) == ["sex", "age", "workclass", "hours", "children"]
        assert reordered["required"] == ["sex", "age", "workclass", "hours", "children"]
        assert list(SCHEMA["properties"])[0] == "workclass"

    def test_prefix_on_any_column(self):
        request = _request(prefix={"age": 30}, constraints={"sex": {"enum": ["Female"]}})
        with pytest.raises(RequestRejected):
            prepare_request(request, SCHEMA, COLUMNS)
        prepared = prepare_request(request, SCHEMA, COLUMNS, any_order=True)

        assert prepared.prefix == '{"age":30,"'
        assert list(prepared.schema["properties"])[:2] == ["age", "sex"]
        regex = build_record_continuation_regex(prepared.schema, num_prefix_columns=1)
        assert re.fullmatch(regex, 'sex":"Female","workclass":"Private","hours":40.0,"children":1}')
        assert not re.fullmatch(regex, 'workclass":"Private","sex":"Female","hours":40.0,"children":1}')

    def test_grammar_puts_constrained_columns_first(self):
        prepared = prepare_request(_request(constraints={"children": {"enum": [2]}}), SCHEMA, COLUMNS, any_order=True)
        assert list(prepared.schema["properties"])[0] == "children"
        assert prepared.schema["properties"]["children"] == {"enum": [2]}

    @pytest.mark.parametrize(
        "params",
        [
            {"data": {"shuffle_column_order": True}},
            {"data": {"shuffle_column_order": True, "group_training_examples_by": "g"}},
            {
                "data": {"shuffle_column_order": True, "group_training_examples_by": "g"},
                "time_series": {"is_timeseries": True, "timestamp_column": "t"},
            },
        ],
    )
    def test_shuffle_is_allowed_in_every_mode(self, params):
        assert SafeSynthesizerParameters.model_validate(params).data.shuffle_column_order


class TestRecordContinuationRegex:
    def test_matches_only_the_rest_of_a_constrained_record(self):
        prepared = prepare_request(
            _request(prefix={"workclass": "Private"}, constraints={"sex": {"enum": ["Female"]}}), SCHEMA, COLUMNS
        )
        regex = build_record_continuation_regex(prepared.schema, num_prefix_columns=1)

        assert re.fullmatch(regex, 'age":36,"hours":40.5,"children":0,"sex":"Female"}')
        assert not re.fullmatch(regex, 'age":36,"hours":40.5,"children":0,"sex":"Male"}')
        assert not re.fullmatch(regex, '"workclass":"Private","age":36,"hours":40.5,"children":0,"sex":"Female"}')

    def test_rejects_a_prefix_that_covers_every_column(self):
        with pytest.raises(ParameterError, match="nothing to generate"):
            build_record_continuation_regex(SCHEMA, num_prefix_columns=len(COLUMNS))

    def test_rejects_an_optional_first_remaining_column(self):
        schema = SCHEMA | {"required": ["workclass", "hours", "children", "sex"]}
        with pytest.raises(ParameterError, match="optional"):
            build_record_continuation_regex(schema, num_prefix_columns=1)
