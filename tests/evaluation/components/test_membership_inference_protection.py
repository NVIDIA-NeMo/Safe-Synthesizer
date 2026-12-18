# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pandas as pd
import pytest

# Skip all tests in this module if sentence_transformers is not available
pytest.importorskip(
    "sentence_transformers",
    reason="sentence_transformers is required for these tests (install with: uv sync --extra cpu)",
)

import logging

from nemo_safe_synthesizer.config.evaluate import EvaluationParameters
from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.data_processing.dataset_profile import build_profile
from nemo_safe_synthesizer.evaluation.components.membership_inference_protection import MembershipInferenceProtection
from nemo_safe_synthesizer.evaluation.data_model.evaluation_datasets import EvaluationDatasets
from nemo_safe_synthesizer.evaluation.data_model.evaluation_score import EvaluationScore, PrivacyGrade

from ..conftest import profiled_evaluation_datasets

logger = logging.getLogger(__name__)


def _grouped_datasets() -> EvaluationDatasets:
    training_df = pd.DataFrame({"group_id": np.repeat(np.arange(6), 4), "x": np.arange(24, dtype=float)})
    synthetic_df = training_df.sample(frac=1, random_state=0).reset_index(drop=True)
    # "site" exists only in test, as when column subsampling drops it from training and synthetic.
    test_df = pd.DataFrame(
        {"group_id": np.repeat(np.arange(100, 103), 4), "x": np.arange(12, dtype=float), "site": ["a"] * 12}
    )
    return profiled_evaluation_datasets(training_df, synthetic_df, test_df, enable_sampling=False)


def test_mia_excluded_columns_are_dropped_before_attack(monkeypatch: pytest.MonkeyPatch):
    captured: dict[str, pd.DataFrame] = {}

    def fake_mia(training_df, synthetic_df, test_df, dataset_profile, column_name=None, sentence_model=None):
        captured.update(training=training_df, synthetic=synthetic_df, test=test_df)
        return EvaluationScore(score=10.0, grade=PrivacyGrade.EXCELLENT), None, {}, {}

    monkeypatch.setattr(MembershipInferenceProtection, "mia", staticmethod(fake_mia))
    config = SafeSynthesizerParameters(evaluation=EvaluationParameters(mia_excluded_columns=["group_id", "site"]))

    component = MembershipInferenceProtection.from_evaluation_datasets(_grouped_datasets(), config)

    assert component.excluded_columns == ["group_id", "site"]
    for name in ("training", "synthetic", "test"):
        assert list(captured[name].columns) == ["x"]
    assert component.excluded_columns == ["group_id", "site"]


def test_mia_tabular_unit_returns_threshold_counts():
    """Cover the fast tabular MIA path without loading text embedding models."""
    training_df = pd.DataFrame(
        {
            "x": np.arange(24, dtype=float),
            "y": np.arange(24, dtype=float) * 2,
        }
    )
    synthetic_df = training_df.head(6).reset_index(drop=True)
    test_df = pd.DataFrame(
        {
            "x": np.arange(100, 112, dtype=float),
            "y": np.arange(100, 112, dtype=float) * 2,
        }
    )

    score, attack_sum_df, tps_values, fps_values = MembershipInferenceProtection.mia(
        training_df=training_df,
        synthetic_df=synthetic_df,
        test_df=test_df,
        dataset_profile=build_profile(training_df)[1],
    )

    assert score.score is not None
    assert attack_sum_df is not None
    assert "Attack Count" in attack_sum_df
    assert attack_sum_df["Attack Count"].sum() == 360
    assert attack_sum_df["Attack Percentage"].sum() == pytest.approx(100.0)
    assert not all(float(value).is_integer() for value in attack_sum_df["Attack Percentage"])
    expected_percentages = attack_sum_df["Attack Count"] / attack_sum_df["Attack Count"].sum() * 100
    assert attack_sum_df["Attack Percentage"].tolist() == pytest.approx(expected_percentages.tolist())
    assert set(tps_values) == {0.1, 0.2, 0.3, 0.4}
    assert set(fps_values) == {0.1, 0.2, 0.3, 0.4}


@pytest.mark.requires_gpu
def test_membership_inference_protection(fixture_training_df_5k, fixture_synthetic_df_5k, fixture_test_df):
    """Test MIA with tabular-only data (sklearn NearestNeighbors path)."""
    evaluation_datasets = profiled_evaluation_datasets(fixture_training_df_5k, fixture_synthetic_df_5k, fixture_test_df)
    membership_inference_protection = MembershipInferenceProtection.from_evaluation_datasets(evaluation_datasets)

    logger.info(membership_inference_protection.attack_sum_df)
    assert (
        membership_inference_protection.attack_sum_df is not None
        and not membership_inference_protection.attack_sum_df.empty
    )

    logger.info(membership_inference_protection.tps_values)
    assert membership_inference_protection.tps_values is not None
    assert len(membership_inference_protection.tps_values) > 0

    logger.info(membership_inference_protection.fps_values)
    assert membership_inference_protection.fps_values is not None
    assert len(membership_inference_protection.fps_values) > 0


@pytest.mark.requires_gpu
def test_membership_inference_protection_mixed_text_tabular(
    fixture_training_df_mixed_5k, fixture_synthetic_df_mixed_5k, fixture_test_df_mixed
):
    """Test MIA with mixed text+tabular data (hybrid sklearn + sentence-transformers path).

    This test exercises the hybrid nearest neighbor path that combines:
    - sentence-transformers for text column similarity
    - sklearn NearestNeighbors for tabular column similarity
    - weighted hybrid distance calculation
    """
    evaluation_datasets = profiled_evaluation_datasets(
        fixture_training_df_mixed_5k, fixture_synthetic_df_mixed_5k, fixture_test_df_mixed
    )
    membership_inference_protection = MembershipInferenceProtection.from_evaluation_datasets(evaluation_datasets)

    logger.info(f"MIA attack summary: {membership_inference_protection.attack_sum_df}")
    assert membership_inference_protection.attack_sum_df is not None
    assert not membership_inference_protection.attack_sum_df.empty

    # Verify TPR/FPR values were computed
    assert membership_inference_protection.tps_values is not None
    assert membership_inference_protection.fps_values is not None
    assert len(membership_inference_protection.tps_values) > 0
    assert len(membership_inference_protection.fps_values) > 0

    # Verify the protection score was computed
    assert membership_inference_protection.score is not None


@pytest.mark.requires_gpu
def test_membership_inference_protection_text_only(
    fixture_training_df_text_only, fixture_synthetic_df_text_only, fixture_test_df_text_only
):
    """Test MIA with text-only data (sentence-transformers only, no sklearn).

    This test exercises the text-only nearest neighbor path that uses
    only sentence-transformers for semantic similarity search.
    """
    evaluation_datasets = profiled_evaluation_datasets(
        fixture_training_df_text_only, fixture_synthetic_df_text_only, fixture_test_df_text_only
    )
    membership_inference_protection = MembershipInferenceProtection.from_evaluation_datasets(evaluation_datasets)

    logger.info(f"MIA text-only attack summary: {membership_inference_protection.attack_sum_df}")
    assert membership_inference_protection.attack_sum_df is not None
    assert not membership_inference_protection.attack_sum_df.empty

    # Verify TPR/FPR values were computed
    assert membership_inference_protection.tps_values is not None
    assert membership_inference_protection.fps_values is not None
    assert len(membership_inference_protection.tps_values) > 0
    assert len(membership_inference_protection.fps_values) > 0

    # Verify the protection score was computed
    assert membership_inference_protection.score is not None


def test_normalize_encodes_only_the_profile_numeric_columns_as_numbers():
    # "rating" is stored as integers but is categorical, so it is a label, not a number.
    frame = pd.DataFrame({"rating": [1, 2, 3, 4] * 5, "amount": [float(i) for i in range(20)]})

    training, _, _ = MembershipInferenceProtection._normalize(frame, frame.copy(), frame.copy(), ["amount"])

    assert "amount" in training.columns
    assert "rating" not in training.columns  # binary-encoded into rating_0, rating_1, ...
    assert any(column.startswith("rating_") for column in training.columns)
