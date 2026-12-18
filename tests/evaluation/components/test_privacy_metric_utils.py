# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch

from nemo_safe_synthesizer.data_processing.dataset_profile import build_profile
from nemo_safe_synthesizer.evaluation.components.privacy_metric_utils import (
    column_roles,
    divide_tabular_text,
    embed_text,
)


@pytest.fixture
def mock_embedder():
    """A mock SentenceTransformer whose .encode() returns deterministic tensors."""
    embedder = MagicMock()

    def _encode(data, **kwargs):
        # Return a distinct but deterministic embedding per string.
        # Use the length of each string as a simple seed for reproducibility.
        return torch.tensor([[float(len(s)), float(len(s)) * 2, float(len(s)) * 3] for s in data], dtype=torch.float32)

    embedder.encode = MagicMock(side_effect=_encode)
    return embedder


def test_divide_tabular_text(fixture_training_df):
    text_fields = ["text", "other"]
    tabular, text = divide_tabular_text(fixture_training_df, text_fields)

    assert "text" not in tabular.columns
    assert "other" not in tabular.columns
    assert set(text.columns) == {"other", "text"}
    assert len(tabular) == len(fixture_training_df)
    assert len(text) == len(fixture_training_df)


def test_embed_text(mock_embedder):
    """Regression test: with 3+ columns the old pairwise-averaging code
    over-weighted later columns. The corrected stack/mean reduction must give
    each column equal weight.
    """
    df = pd.DataFrame(
        {
            "a": ["x"],  # len 1 → embedding [1, 2, 3]
            "b": ["xx"],  # len 2 → embedding [2, 4, 6]
            "c": ["xxxx"],  # len 4 → embedding [4, 8, 12]
        }
    )
    result = embed_text(df, mock_embedder)

    # True mean of [1,2,3], [2,4,6], [4,8,12] across columns:
    # = [(1+2+4)/3, (2+4+8)/3, (3+6+12)/3] = [7/3, 14/3, 21/3]
    expected = np.array([7 / 3, 14 / 3, 7.0])
    assert isinstance(result["embedding"].iloc[0], torch.Tensor)
    np.testing.assert_array_almost_equal(result["embedding"].iloc[0].numpy(), expected)


def test_column_roles_splits_text_numeric_and_label_columns():
    n = 100
    df = pd.DataFrame(
        {
            "note": [f"patient {i} reported mild pain after the visit today" for i in range(n)],
            "amount": [i * 1.5 for i in range(n)],
            "age": list(range(n)),
            "color": ["red", "blue"] * (n // 2),
            "level": [1, 2] * (n // 2),
            "visit_date": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
        }
    )

    text, numeric, label = column_roles(df, build_profile(df)[1])

    assert text == ["note"]
    assert numeric == ["amount", "age"]
    assert label == ["color", "level", "visit_date"]


def test_column_roles_come_from_the_profile():
    rows = 60
    df = pd.DataFrame(
        {
            "rating": [1, 2, 3, 4, 5] * (rows // 5),
            "amount": [round(10.5 + i * 1.25, 2) for i in range(rows)],
            "notes": [f"the patient said the visit number {i} went well" for i in range(rows)],
            "name": [f"Person{i}" for i in range(rows)],
        }
    )

    text, numeric, label = column_roles(df, build_profile(df)[1])

    # A categorical integer is a label, not a number.
    assert (text, numeric, label) == (["notes"], ["amount"], ["rating", "name"])
