# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pandas as pd
import pytest

from nemo_safe_synthesizer.artifacts.base.fields import FieldType
from nemo_safe_synthesizer.evaluation.data_model.evaluation_field import EvaluationField


def _categorical_distance(training: list | pd.Series, synthetic: list | pd.Series) -> float | None:
    field = EvaluationField.from_series(
        name="v", training=pd.Series(training), synthetic=pd.Series(synthetic), field_type=FieldType.CATEGORICAL
    )
    return field.distribution_distance


@pytest.mark.parametrize(
    ("training", "synthetic", "distance"),
    [
        pytest.param([1, 2, 3] * 10, [1.0, 2.0, 3.0] * 10, 0.0, id="1-matches-1.0"),
        pytest.param([-1, -2, -3] * 10, [-1.4, -2.4, -3.4] * 10, 1.0, id="fractions-aren't-rounded"),
        pytest.param(pd.array([1, None] * 10, dtype="Int64"), [1.0, float("nan")] * 10, 0.0, id="blanks-match"),
        pytest.param([1.5, 2.25] * 10, [1.50, 2.250] * 10, 0.0, id="decimals"),
    ],
)
def test_categorical_numbers_are_compared_by_value(training, synthetic, distance):
    assert _categorical_distance(training, synthetic) == pytest.approx(distance)
