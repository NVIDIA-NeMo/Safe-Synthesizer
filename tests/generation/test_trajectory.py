# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for trajectory file loading."""

import pandas as pd
import pytest

from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.generation.trajectory import load_trajectories


def _write(tmp_path, rows: list[dict]) -> str:
    path = tmp_path / "trajectory.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return str(path)


def test_groups_keep_first_appearance_and_step_order(tmp_path):
    path = _write(
        tmp_path,
        [
            {"conv": "b", "speaker": "customer", "button": None, "extra": 1},
            {"conv": "a", "speaker": "agent", "button": None, "extra": 2},
            {"conv": "b", "speaker": "action", "button": "pull-up-account", "extra": 3},
        ],
    )

    trajectories = load_trajectories(path, group_column="conv", columns=["speaker", "button"])

    assert list(trajectories) == ["b", "a"]
    assert trajectories["b"] == [
        {"speaker": "customer", "button": None},
        {"speaker": "action", "button": "pull-up-account"},
    ]


def test_numbers_load_as_python_values(tmp_path):
    path = _write(tmp_path, [{"conv": 1, "count": 3, "score": 0.5}])
    steps = load_trajectories(path, group_column="conv", columns=["count", "score"])[1]
    assert steps == [{"count": 3, "score": 0.5}]
    assert type(steps[0]["count"]) is int


def test_missing_columns_are_reported(tmp_path):
    path = _write(tmp_path, [{"conv": "a", "speaker": "agent"}])
    with pytest.raises(ParameterError, match="missing columns"):
        load_trajectories(path, group_column="conv", columns=["speaker", "button"])


def test_rows_without_a_group_are_rejected(tmp_path):
    path = _write(tmp_path, [{"conv": None, "speaker": "agent"}])
    with pytest.raises(ParameterError, match="without a 'conv' value"):
        load_trajectories(path, group_column="conv", columns=["speaker"])


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(ParameterError, match="does not exist"):
        load_trajectories(tmp_path / "nope.csv", group_column="conv", columns=["speaker"])
