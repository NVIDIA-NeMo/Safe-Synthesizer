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


def test_column_distribution_leaves_out_a_column_left_blank_in_the_synthetic_data():
    rows = 60
    training = pd.DataFrame({"sex": ["F", "M"] * (rows // 2), "age": [20 + i % 40 for i in range(rows)]})
    synthetic = training.assign(age=np.nan)
    evaluation_datasets = EvaluationDatasets.from_dataframes(training, synthetic, enable_sampling=False)
    sex_only = EvaluationDatasets.from_dataframes(training[["sex"]], synthetic[["sex"]], enable_sampling=False)

    column_distribution = ColumnDistribution.from_evaluation_datasets(evaluation_datasets)

    assert column_distribution.scored_columns == ["sex"]
    assert column_distribution.score.score == ColumnDistribution.from_evaluation_datasets(sex_only).score.score
