# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

from nemo_safe_synthesizer.config import DataParameters
from nemo_safe_synthesizer.config.autoconfig import AutoConfigResolver
from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.errors import DataError, ParameterError
from nemo_safe_synthesizer.holdout.holdout import (
    HOLDOUT_TOO_SMALL_ERROR,
    INPUT_DATA_TOO_SMALL_ERROR,
    Holdout,
    grouped_train_test_split,
    naive_train_test_split,
)


@pytest.fixture
def df() -> pd.DataFrame:
    np.random.seed(42)
    df = pd.DataFrame(
        {
            "big_cat": np.random.choice(["yes", "no"], size=200),
            "value": np.random.randn(200),
        }
    )

    return df


def test_does_simple_holdout(df):
    holdout = Holdout(SafeSynthesizerParameters.from_params())
    train, test = holdout.train_test_split(df)
    assert len(train) == 190
    assert test is not None
    assert len(test) == 10


def test_does_simple_float_holdout(df):
    holdout = Holdout(SafeSynthesizerParameters.from_params(holdout=0.1))
    train, test = holdout.train_test_split(df)
    assert len(train) == 180
    assert test is not None
    assert len(test) == 20


def test_does_simple_int_holdout(df):
    holdout = Holdout(SafeSynthesizerParameters.from_params(holdout=20))
    train, test = holdout.train_test_split(df)
    assert len(train) == 180
    assert test is not None
    assert len(test) == 20


def test_does_clip_float_holdout(df):
    holdout = Holdout(SafeSynthesizerParameters.from_params(holdout=0.2, max_holdout=10))
    train, test = holdout.train_test_split(df)
    assert len(train) == 190
    assert test is not None
    assert len(test) == 10


def test_does_clip_int_holdout(df):
    holdout = Holdout(SafeSynthesizerParameters.from_params(holdout=20, max_holdout=10))
    train, test = holdout.train_test_split(df)
    assert len(train) == 190
    assert test is not None
    assert len(test) == 10


def test_gt_one_float_holdout(df):
    holdout = Holdout(SafeSynthesizerParameters.from_params(holdout=20.2, max_holdout=30))
    train, test = holdout.train_test_split(df)
    assert len(train) == 180
    assert test is not None
    assert len(test) == 20


def test_zero_holdout(df):
    holdout = Holdout(SafeSynthesizerParameters.from_params(holdout=0, max_holdout=30))
    train, test = holdout.train_test_split(df)
    assert len(train) == 200
    assert test is None


def test_zero_max_holdout(df):
    holdout = Holdout(SafeSynthesizerParameters.from_params(holdout=0.05, max_holdout=0))
    train, test = holdout.train_test_split(df)
    assert len(train) == 200
    assert test is None


def test_naive_train_test_split_zero_int_test_size():
    train, test = naive_train_test_split(200, test_size=0)
    assert train.tolist() == list(range(200))
    assert test is None


def test_split_helpers_pick_the_same_rows_as_splitting_the_frame():
    """Pin the rows and their order that splitting the whole frame picked, so seeded runs keep their split."""
    groups = pd.Series([i // 2 for i in range(20)], name="g")

    train, test = naive_train_test_split(20, test_size=5, random_state=7)
    assert train.tolist() == [0, 18, 6, 13, 19, 10, 14, 8, 16, 9, 12, 7, 3, 4, 15]
    assert test is not None and test.tolist() == [1, 17, 2, 5, 11]

    train, test = grouped_train_test_split(groups, test_size=4, random_state=7)
    assert train.tolist() == [2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 18, 19]
    assert test is not None and test.tolist() == [0, 1, 4, 5, 10, 11, 16, 17]

    train, test = grouped_train_test_split(groups, test_size=0.3, random_state=3)
    assert train.tolist() == [0, 1, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19]
    assert test is not None and test.tolist() == [2, 3, 8, 9, 10, 11]


def test_does_group_by_holdout(df):
    holdout = Holdout(SafeSynthesizerParameters.from_params(group_training_examples_by="big_cat"))
    train, test = holdout.train_test_split(df)
    assert len(train) == 100
    assert test is not None
    assert len(test) == 100


def test_raises_on_group_by_holdout_with_bad_column(df):
    holdout = Holdout(SafeSynthesizerParameters.from_params(group_training_examples_by="dne"))
    with pytest.raises(ParameterError, match="Group by column 'dne' not found"):
        holdout.train_test_split(df)


def test_raises_on_group_by_holdout_with_missing_values(df):
    df_with_missing_group = df.copy()
    df_with_missing_group.loc[0, "big_cat"] = None
    holdout = Holdout(SafeSynthesizerParameters.from_params(group_training_examples_by="big_cat"))
    with pytest.raises(DataError, match="Group by column 'big_cat' has missing values"):
        holdout.train_test_split(df_with_missing_group)


def test_complains_when_training_dataset_is_too_small():
    df = pd.DataFrame({"a": range(199)})
    with pytest.raises(ValueError) as excinfo:
        holdout = Holdout(SafeSynthesizerParameters.from_params(holdout=0.05))
        holdout.train_test_split(df)
    assert str(excinfo.value) == f"{INPUT_DATA_TOO_SMALL_ERROR}"


def test_complains_when_holdout_is_too_small(df):
    # When using integer holdout
    with pytest.raises(ValueError) as excinfo:
        holdout = Holdout(SafeSynthesizerParameters.from_params(holdout=9))
        holdout.train_test_split(df)
    assert str(excinfo.value) == f"{HOLDOUT_TOO_SMALL_ERROR}"

    # When using float holdout
    with pytest.raises(ValueError) as excinfo:
        holdout = Holdout(SafeSynthesizerParameters.from_params(holdout=0.04))
        holdout.train_test_split(df)
    assert str(excinfo.value) == f"{HOLDOUT_TOO_SMALL_ERROR}"


def test_saved_config_random_state_reproduces_holdout_split(df):
    # The SDK builder passes the data section in explicitly; its seed is drawn when it is validated.
    config = SafeSynthesizerParameters(data=DataParameters())
    _, test = Holdout(config).train_test_split(df)

    # Autoconfig rebuilds the config before training saves it.
    resolved = AutoConfigResolver(df, config).resolve()
    saved = SafeSynthesizerParameters.model_validate_json(resolved.model_dump_json())

    assert saved.data.random_state == config.data.random_state
    _, saved_test = Holdout(saved).train_test_split(df)
    assert test is not None and saved_test is not None
    pd.testing.assert_frame_equal(saved_test, test)
