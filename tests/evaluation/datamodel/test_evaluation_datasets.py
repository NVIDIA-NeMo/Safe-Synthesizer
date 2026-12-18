# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


import pandas as pd
import pytest

from nemo_safe_synthesizer.evaluation.data_model.evaluation_datasets import (
    EvaluationDatasets,
)
from nemo_safe_synthesizer.evaluation.data_model.evaluation_field import FieldType
from nemo_safe_synthesizer.evaluation.statistics.stats import count_memorized_lines


def test_from_dataframes_happy_path(fixture_training_df, fixture_synthetic_df, fixture_test_df):
    evaluation_datasets = EvaluationDatasets.from_dataframes(fixture_training_df, fixture_synthetic_df, fixture_test_df)

    assert evaluation_datasets is not None
    assert len(evaluation_datasets.training) == 100
    assert len(evaluation_datasets.synthetic) == 100
    assert evaluation_datasets.test is not None
    assert len(evaluation_datasets.test) == 100

    assert len(evaluation_datasets.evaluation_fields) == 8
    for f in evaluation_datasets.evaluation_fields:
        if f.name in ["num", "num_Int64"]:
            assert f.training_field_features.type == FieldType.NUMERIC
            assert f.synthetic_field_features.type == FieldType.NUMERIC
            assert f.training_distribution is not None
            assert len(f.training_distribution) > 0
            assert f.distribution_distance is not None
            assert f.distribution_distance > 0.01
        elif f.name in ["num_cat", "num_cat_Int64", "small_cat"]:
            assert f.training_field_features.type == FieldType.CATEGORICAL
            assert f.synthetic_field_features.type == FieldType.CATEGORICAL
            assert f.training_field_features.unique_count < 10
            assert f.training_distribution is not None
            assert len(f.training_distribution) > 0
            assert f.distribution_distance is not None
            assert f.distribution_distance > 0.01
        elif f.name in ["other"]:
            # Text that isn't categorical goes to the text metrics, not the distribution metric.
            assert f.training_field_features.type == FieldType.TEXT
            assert f.synthetic_field_features.type == FieldType.TEXT
            assert f.training_field_features.unique_count > 90
            assert f.training_distribution is None
            assert f.distribution_distance is None
        elif f.name in ["boolean"]:
            # Two values and a blank are at most sqrt(n) distinct values, so the profile marks it categorical.
            assert f.training_field_features.type == FieldType.CATEGORICAL
            assert f.synthetic_field_features.type == FieldType.CATEGORICAL
            assert f.training_field_features.unique_count == 2
            assert f.training_distribution is not None
            assert len(f.training_distribution) > 0
            assert f.distribution_distance is not None
            assert f.distribution_distance > 0.01
        elif f.name in ["text"]:
            assert f.training_field_features.type == FieldType.TEXT
            assert f.synthetic_field_features.type == FieldType.TEXT
            assert f.training_field_features.unique_count > 90
            assert f.training_distribution is None
            assert f.distribution_distance is None


def test_from_dataframes_with_sampling(fixture_training_df_5k, fixture_synthetic_df_5k, fixture_test_df):
    evaluation_datasets = EvaluationDatasets.from_dataframes(
        fixture_training_df_5k, fixture_synthetic_df_5k, fixture_test_df, rows=1000
    )

    assert evaluation_datasets is not None
    assert len(evaluation_datasets.training) == 1000
    assert len(evaluation_datasets.synthetic) == 1000
    assert evaluation_datasets.test is not None
    assert len(evaluation_datasets.test) == 100

    assert len(evaluation_datasets.evaluation_fields) == 8


def test_degenerate_input(fixture_synthetic_df_5k, fixture_test_df):
    with pytest.raises(ValueError):
        EvaluationDatasets.from_dataframes(None, fixture_synthetic_df_5k, fixture_test_df)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError):
        EvaluationDatasets.from_dataframes(pd.DataFrame(), fixture_synthetic_df_5k, fixture_test_df)


def test_column_intersection(fixture_training_df, fixture_synthetic_df, fixture_test_df):
    fixture_training_df = fixture_training_df[["num", "num_cat"]]
    fixture_synthetic_df = fixture_synthetic_df[["num", "other"]]
    fixture_test_df = fixture_test_df[["num", "text"]]
    evaluation_datasets = EvaluationDatasets.from_dataframes(fixture_training_df, fixture_synthetic_df, fixture_test_df)
    assert len(evaluation_datasets.evaluation_fields) == 1
    assert evaluation_datasets.evaluation_fields[0].name == "num"


@pytest.mark.parametrize("target_column_count", [10, 3])
def test_subsample_columns_keeps_training_column_order(target_column_count):
    # Attribute inference picks quasi-identifiers by column order, so the order must not depend on string hashing.
    columns = ["zeta", "alpha", "mu", "beta", "omega", "kappa"]
    training = pd.DataFrame({col: [1, 2] for col in columns})
    synthetic = pd.DataFrame({col: [1, 2] for col in reversed(columns)})
    test = pd.DataFrame({col: [1, 2] for col in sorted(columns)})

    training, synthetic, test = EvaluationDatasets.subsample_columns(
        training, synthetic, test, target_column_count=target_column_count
    )

    selected = list(training.columns)
    assert selected == [col for col in columns if col in selected]
    assert len(selected) == min(target_column_count, len(columns))
    assert list(synthetic.columns) == selected
    assert test is not None
    assert list(test.columns) == [col for col in columns if col in set(test.columns)]


def test_empty_column_intersection(fixture_training_df, fixture_synthetic_df):
    fixture_training_df = fixture_training_df[["num", "num_cat"]]
    fixture_synthetic_df = fixture_synthetic_df[["other", "text"]]
    with pytest.raises(ValueError):
        EvaluationDatasets.from_dataframes(fixture_training_df, fixture_synthetic_df)


def test_empty_testdf_intersection(fixture_training_df, fixture_synthetic_df, fixture_test_df):
    fixture_training_df = fixture_training_df[["num", "num_cat"]]
    fixture_synthetic_df = fixture_synthetic_df[["num", "num_cat"]]
    fixture_test_df = fixture_test_df[["other", "text"]]
    with pytest.raises(ValueError):
        EvaluationDatasets.from_dataframes(fixture_training_df, fixture_synthetic_df, fixture_test_df)


def test_subsample_columns_keeps_holdout_in_sync_with_sampled_columns():
    columns = [f"c{i}" for i in range(10)]
    training = pd.DataFrame([range(10)], columns=columns)
    synthetic = training.copy()
    test = pd.DataFrame([range(11)], columns=[*columns, "holdout_only"])

    training_out, synthetic_out, test_out = EvaluationDatasets.subsample_columns(
        training, synthetic, test, target_column_count=4
    )

    selected = list(training_out.columns)
    assert len(selected) == 4
    assert list(synthetic_out.columns) == selected
    assert test_out is not None
    assert list(test_out.columns) == selected


def test_get_columns_of_type(fixture_training_df):
    dataset = EvaluationDatasets.from_dataframes(fixture_training_df, fixture_training_df, fixture_training_df)
    assert set(dataset.get_tabular_columns()) == set(
        ["num", "num_Int64", "num_cat", "num_cat_Int64", "small_cat", "boolean"]
    )
    assert set(dataset.get_nominal_columns()) == set(["num_cat", "num_cat_Int64", "small_cat", "boolean"])
    assert dataset.get_text_columns() == ["other", "text"]


def test_tabular_columns_leave_out_numbers_whose_synthetic_copy_holds_text():
    # An INTEGER column with a value that isn't a whole number keeps its values as written.
    training = pd.DataFrame({"age": range(40), "income": [i * 100 for i in range(40)]})
    synthetic = training.assign(income=["unknown"] * 40)

    dataset = EvaluationDatasets.from_dataframes(training, synthetic, enable_sampling=False)

    assert dataset.get_numeric_columns() == ["age"]
    assert dataset.get_tabular_columns() == ["age"]


def test_memorized_lines_join_columns_whose_copies_differ_in_kind():
    # Datetimes against their text, and whole numbers against floats.
    training = pd.DataFrame({"when": pd.to_datetime(["2024-01-01", "2024-01-02"]), "count": [1, 2], "name": ["a", "b"]})
    synthetic = pd.DataFrame({"when": ["2024-01-01", "2024-01-02"], "count": [1.0, 2.0], "name": ["a", "b"]})

    # A datetime never equals its text, so no row matches; the count no longer raises.
    assert count_memorized_lines(training, synthetic) == 0
    assert count_memorized_lines(training.drop(columns="when"), synthetic.drop(columns="when")) == 2
