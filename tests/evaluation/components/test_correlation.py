# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import logging

import pandas as pd
import pytest

from nemo_safe_synthesizer.evaluation.components.correlation import (
    Correlation,
)
from nemo_safe_synthesizer.evaluation.data_model.evaluation_datasets import (
    EvaluationDatasets,
)
from nemo_safe_synthesizer.evaluation.data_model.evaluation_field import FieldType
from nemo_safe_synthesizer.evaluation.data_model.evaluation_score import Grade


@pytest.mark.slow
def test_correlation(fixture_training_df_5k, fixture_synthetic_df_5k, fixture_test_df):
    """Correlation matrix computation on 5k rows - computationally expensive."""
    evaluation_datasets = EvaluationDatasets.from_dataframes(
        fixture_training_df_5k, fixture_synthetic_df_5k, fixture_test_df
    )
    correlation = Correlation.from_evaluation_datasets(evaluation_datasets)

    assert correlation.name == "Column Correlation Stability"
    assert correlation.score.raw_score is not None and correlation.score.raw_score > 0
    assert correlation.score.score == 10
    assert correlation.score.grade == Grade.EXCELLENT
    assert correlation.score.notes is None

    # Text and Other columns excluded
    assert correlation.training_correlation is not None
    assert correlation.training_correlation.shape == (6, 6)
    assert ((correlation.training_correlation >= -1) & (correlation.training_correlation <= 1)).all().all()
    assert correlation.synthetic_correlation is not None
    assert correlation.synthetic_correlation.shape == (6, 6)
    assert ((correlation.synthetic_correlation >= -1) & (correlation.synthetic_correlation <= 1)).all().all()
    assert correlation.correlation_difference is not None
    assert correlation.correlation_difference.shape == (6, 6)
    assert ((correlation.correlation_difference >= 0) & (correlation.correlation_difference <= 1)).all().all()


@pytest.mark.slow
def test_correlation_all_numeric(fixture_training_df_5k, fixture_synthetic_df_5k, fixture_test_df):
    """Correlation matrix computation on 5k rows - computationally expensive."""
    # We should still do correlation if no nominal columns
    nominal_columns = ["num_cat", "num_cat_Int64", "small_cat", "boolean"]
    fixture_training_df_5k = fixture_training_df_5k.drop(nominal_columns, axis=1)
    fixture_synthetic_df_5k = fixture_synthetic_df_5k.drop(nominal_columns, axis=1)

    evaluation_datasets = EvaluationDatasets.from_dataframes(
        fixture_training_df_5k, fixture_synthetic_df_5k, fixture_test_df
    )
    correlation = Correlation.from_evaluation_datasets(evaluation_datasets)

    assert correlation.name == "Column Correlation Stability"
    assert correlation.score.raw_score is not None and correlation.score.raw_score > 0
    assert correlation.score.score == 10
    assert correlation.score.grade == Grade.EXCELLENT
    assert correlation.score.notes is None

    assert correlation.training_correlation is not None
    assert correlation.training_correlation.shape == (2, 2)


@pytest.mark.slow
def test_correlation_not_enough_columns(fixture_training_df_5k, fixture_synthetic_df_5k, fixture_test_df, caplog):
    """Correlation matrix computation on 5k rows - computationally expensive."""
    caplog.set_level(logging.INFO)

    # Two columns, one is text. We will not have enough to do correlations.
    fixture_training_df_5k = fixture_training_df_5k[["num_cat", "text"]]
    fixture_synthetic_df_5k = fixture_synthetic_df_5k[["num_cat", "text"]]

    evaluation_datasets = EvaluationDatasets.from_dataframes(
        fixture_training_df_5k, fixture_synthetic_df_5k, fixture_test_df
    )
    correlation = Correlation.from_evaluation_datasets(evaluation_datasets)

    assert correlation.name == "Column Correlation Stability"
    assert correlation.score.raw_score is None
    assert correlation.score.score is None
    assert correlation.score.grade == Grade.UNAVAILABLE
    assert "Less than two correlatable columns found. Skipping correlation calculations." in caplog.text

    assert correlation.training_correlation is None
    assert correlation.synthetic_correlation is None
    assert correlation.correlation_difference is None


def test_correlation_reads_nominal_columns_only_from_the_profile():
    # "reading" holds numbers written as text: the profile reads it as INTEGER, so Correlation never treats it as
    # nominal. One synthetic value isn't a number, so the synthetic copy stays as written and the column is left out.
    rows = 60
    training = pd.DataFrame(
        {
            "sex": ["F", "M"] * (rows // 2),
            "age": [20 + i % 40 for i in range(rows)],
            "reading": [str(1000 + i % 45) for i in range(rows)],
        }
    )
    synthetic = training.copy()
    synthetic.loc[0, "reading"] = "oops"
    evaluation_datasets = EvaluationDatasets.from_dataframes(training, synthetic, enable_sampling=False)
    assert evaluation_datasets.get_columns_of_type({FieldType.NUMERIC}) == ["age", "reading"]

    correlation = Correlation.from_evaluation_datasets(evaluation_datasets)

    assert correlation.training_correlation is not None
    assert list(correlation.training_correlation.columns) == ["sex", "age"]
    assert correlation.scored_columns == ["sex", "age"]
