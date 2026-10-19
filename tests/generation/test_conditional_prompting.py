# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for conditional-generation prompt construction."""

import pytest

from nemo_safe_synthesizer.data_processing.record_utils import records_to_jsonl
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.generation.conditional_prompting import build_condition_prefix

SCHEMA = {
    "properties": {
        "income": {"enum": ["<=50K", ">50K"]},
        "sex": {"enum": ["Female", "Male"]},
        "age": {"type": "integer", "minimum": 17, "maximum": 90},
        "occupation": {"type": "string"},
    }
}
COLUMNS = list(SCHEMA["properties"])


def test_single_leading_column():
    prefix = build_condition_prefix(columns=COLUMNS, schema=SCHEMA, condition={"income": ">50K"})
    assert prefix == '{"income":">50K","'


def test_prefix_matches_start_of_training_serialization():
    record = {"income": ">50K", "sex": "Female", "age": 40, "occupation": "Tech/Support"}
    prefix = build_condition_prefix(columns=COLUMNS, schema=SCHEMA, condition={"income": ">50K", "sex": "Female"})
    assert records_to_jsonl([record]).startswith(prefix)


def test_coerces_values_to_schema_type():
    schema = {"properties": {"age": {"type": "integer"}, "name": {"type": "string"}}}
    prefix = build_condition_prefix(columns=["age", "name"], schema=schema, condition={"age": "41"})
    assert prefix == '{"age":41,"'


@pytest.mark.parametrize(
    "condition",
    [{"sex": "Female"}, {"sex": "Female", "income": ">50K"}],
    ids=["not_leading", "out_of_order"],
)
def test_rejects_non_leading_columns(condition):
    with pytest.raises(ParameterError, match="leading training columns"):
        build_condition_prefix(columns=COLUMNS, schema=SCHEMA, condition=condition)


def test_rejects_condition_covering_every_column():
    schema = {"properties": {"income": {"enum": [">50K"]}}}
    with pytest.raises(ParameterError, match="at least one column"):
        build_condition_prefix(columns=["income"], schema=schema, condition={"income": ">50K"})


def test_rejects_value_outside_training_enum():
    with pytest.raises(ParameterError, match="not seen in training"):
        build_condition_prefix(columns=COLUMNS, schema=SCHEMA, condition={"income": ">100K"})


def test_rejects_empty_condition():
    with pytest.raises(ParameterError, match="at least one column"):
        build_condition_prefix(columns=COLUMNS, schema=SCHEMA, condition={})
