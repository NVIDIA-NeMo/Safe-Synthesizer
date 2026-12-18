# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

from nemo_safe_synthesizer.evaluation.components.column_distribution import ColumnDistribution
from nemo_safe_synthesizer.evaluation.data_model.evaluation_datasets import (
    EvaluationDatasets,
)


@pytest.mark.slow
def test_column_distribution(fixture_evaluation_datasets_5k):
    """Statistical analysis on 5k rows - computationally expensive."""
    column_distribution = ColumnDistribution.from_evaluation_datasets(fixture_evaluation_datasets_5k)
    assert column_distribution.name == "Column Distribution Stability"
    assert len(column_distribution.evaluation_fields) == 8


@pytest.mark.slow
def test_column_distribution_text_other(fixture_training_df_5k):
    """Statistical analysis on 5k rows - computationally expensive."""
    evaluation_datasets = EvaluationDatasets.from_dataframes(
        fixture_training_df_5k[["text", "other"]], fixture_training_df_5k[["text", "other"]], None
    )
    column_distribution = ColumnDistribution.from_evaluation_datasets(evaluation_datasets)
    assert column_distribution.score.score is None
    assert column_distribution.score.grade.value == "Unavailable"
    assert column_distribution.score.notes == "No tabular columns detected."


def _distances(training: pd.DataFrame, synthetic: pd.DataFrame) -> dict[str, float | None]:
    evaluation_datasets = EvaluationDatasets.from_dataframes(training, synthetic, enable_sampling=False)
    return {f.name: f.distribution_distance for f in evaluation_datasets.evaluation_fields}


def test_a_column_left_blank_in_the_synthetic_data_scores_by_how_full_the_training_copy_is():
    rows = 60
    distances: dict[int, dict[str, float]] = {}
    for blank_rows in (0, 30, 54):
        training = pd.DataFrame(
            {
                "sex": ["F", "M"] * (rows // 2),
                "code": pd.array([1, 2, 3] * (rows // 3), dtype="Int64"),
                "age": [20 + i % 40 for i in range(rows)],
            }
        )
        training.loc[: blank_rows - 1, ["code", "age"]] = pd.NA
        synthetic = training.assign(code=pd.array([pd.NA] * rows, dtype="Int64"), age=np.nan)
        evaluation_datasets = EvaluationDatasets.from_dataframes(training, synthetic, enable_sampling=False)
        distances[blank_rows] = {
            f.name: distance
            for f in evaluation_datasets.evaluation_fields
            if (distance := f.distribution_distance) is not None
        }
        if blank_rows == 0:
            column_distribution = ColumnDistribution.from_evaluation_datasets(evaluation_datasets)
            assert column_distribution.scored_columns == ["sex", "code", "age"]

    # Blanks are a value of their own, so the distance falls as the training copy gets blanker: all different
    # against a full column, and close against one that is 90% blank. ``code`` has too few values to be
    # categorical at 54 blank rows.
    assert distances[0]["code"] == pytest.approx(1.0)
    assert distances[0]["age"] == pytest.approx(1.0)
    assert distances[30]["code"] == pytest.approx(distances[30]["age"])
    assert distances[0]["age"] > distances[30]["age"] > distances[54]["age"]
    assert distances[54]["age"] < 0.3


def test_blanks_match_whether_they_are_none_nan_or_na():
    rows = 60
    training = pd.DataFrame(
        {
            "sex": pd.Series(["F", "M"] * (rows // 2), dtype=object),
            "code": pd.array([1, 2] * (rows // 2), dtype="Int64"),
        }
    )
    training.loc[:9, "sex"] = None
    training.loc[:9, "code"] = pd.NA
    synthetic = pd.DataFrame({"sex": training["sex"].astype(object), "code": training["code"].astype(object)}).where(
        training.notna(), np.nan
    )

    assert _distances(training, synthetic) == {"sex": 0.0, "code": 0.0}
