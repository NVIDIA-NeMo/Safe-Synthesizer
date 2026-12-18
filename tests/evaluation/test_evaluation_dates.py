# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation reads DATETIME columns as datetimes and reports them as the input wrote them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd
import pytest

from nemo_safe_synthesizer.config.evaluate import EvaluationParameters
from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.data_processing.dataset_profile import DatasetProfile, read_columns
from nemo_safe_synthesizer.evaluation.components.attribute_inference_protection import AttributeInferenceProtection
from nemo_safe_synthesizer.evaluation.components.pii_replay import PIIReplay
from nemo_safe_synthesizer.evaluation.data_model.evaluation_datasets import EvaluationDatasets
from nemo_safe_synthesizer.evaluation.reports.multimodal.multimodal_report import MultimodalReport
from nemo_safe_synthesizer.pii_replacer.transform_result import ColumnStatistics

MONTHS = [f"2024-{i % 12 + 1:02d}-01" for i in range(144)]
# Days after the 12th, so each value reads only month first.
BIRTH_DATES = [f"{i % 12 + 1:02d}/{i % 15 + 13:02d}/19{i % 40 + 50}" for i in range(120)]


def _typed(columns: Mapping[str, Sequence[str]]) -> tuple[pd.DataFrame, DatasetProfile]:
    """Read a CSV-like input as a job does at load: DATETIME columns become datetimes."""
    return read_columns(pd.DataFrame(columns), from_text=True)


@pytest.mark.unit
class TestEvaluationReadsDatetimes:
    def test_report_fields_show_dates_as_the_input_wrote_them(self):
        df, profile = _typed({"month": MONTHS})
        assert pd.api.types.is_datetime64_any_dtype(df["month"])
        field = EvaluationDatasets.from_dataframes(df, df.copy(), dataset_profile=profile).evaluation_fields[0]
        # "2024-01-01", not "2024-01-01 00:00:00".
        assert field.training_field_features.avg_str_length == 10
        assert field.synthetic_field_features.avg_str_length == 10

    def test_attribute_inference_treats_datetime_columns_as_labels(self):
        df, profile = _typed(
            {"month": MONTHS, "color": ["red", "green", "blue"] * 48, "age": [str(i % 50 + 20) for i in range(144)]}
        )
        synthetic = df.sample(frac=1, random_state=0).reset_index(drop=True)
        datasets = EvaluationDatasets.from_dataframes(df, synthetic, dataset_profile=profile, enable_sampling=False)
        attribute_inference = AttributeInferenceProtection.from_evaluation_datasets(
            datasets, SafeSynthesizerParameters()
        )
        assert attribute_inference.score.score is not None

    @pytest.mark.xfail(reason="step 6: PII replacement reads datetimes", strict=True)
    def test_pii_replay_matches_dates_as_detection_found_them(self):
        # Detection reads dates as text, so replay compares the synthetic datetimes written the same way.
        training, profile = _typed({"birth_date": BIRTH_DATES})
        synthetic, _ = _typed({"birth_date": BIRTH_DATES[:30] + [f"01/13/18{i % 90 + 10}" for i in range(90)]})
        statistics = {
            "birth_date": ColumnStatistics(
                assigned_type="text",
                assigned_entity="date_of_birth",
                detected_entity_counts={"date_of_birth": len(BIRTH_DATES)},
                detected_entity_values={"date_of_birth": set(BIRTH_DATES)},
            )
        }
        config = SafeSynthesizerParameters(evaluation=EvaluationParameters(mia_enabled=False, aia_enabled=False))
        report = MultimodalReport.from_dataframes(
            training, synthetic, column_statistics=statistics, config=config, dataset_profile=profile
        )
        replay = next(component for component in report.components if isinstance(component, PIIReplay))
        [datum] = replay.pii_replay_data
        assert datum.total_synthetic_data == 30
        assert datum.unique_synthetic_data == 30

    def test_pii_replay_compares_configured_date_columns_as_datetimes(self):
        training, profile = _typed({"birth_date": BIRTH_DATES})
        synthetic, _ = _typed({"birth_date": BIRTH_DATES[:30] + [f"01/13/18{i % 90 + 10}" for i in range(90)]})
        config = SafeSynthesizerParameters(
            evaluation=EvaluationParameters(mia_enabled=False, aia_enabled=False, pii_replay_columns=["birth_date"])
        )
        report = MultimodalReport.from_dataframes(training, synthetic, config=config, dataset_profile=profile)
        replay = next(component for component in report.components if isinstance(component, PIIReplay))
        [datum] = replay.pii_replay_data
        assert datum.total_synthetic_data == 30
        assert datum.unique_synthetic_data == 30


def test_numbers_written_as_text_are_converted_in_every_frame() -> None:
    """A DataFrame passed in directly with numbers as strings is read as INTEGER in training and synthetic alike."""
    training = pd.DataFrame({"n": ["2", "10", "30", "10"], "name": ["a", "b", "c", "d"]})
    synthetic = pd.DataFrame({"n": ["4", "10", "20", "30"], "name": ["e", "f", "g", "h"]})
    datasets = EvaluationDatasets.from_dataframes(training=training, synthetic=synthetic, enable_sampling=False)
    assert datasets.dataset_profile is not None
    assert datasets.dataset_profile["n"].value_type.value == "integer"
    assert datasets.training["n"].tolist() == [2, 10, 30, 10]
    assert str(datasets.synthetic["n"].dtype) == "Int64"
    # The caller's frames are left as they were.
    assert training["n"].tolist() == ["2", "10", "30", "10"]


def test_a_value_that_does_not_convert_becomes_blank() -> None:
    """A synthetic "oops" in a column read as decimals becomes blank, as a job's generated records do."""
    training = pd.DataFrame({"price": ["1.25", "2.50", None, "3.75"], "rate": ["0.5", "1.5", "2.5", "3.5"]})
    synthetic = pd.DataFrame({"price": ["1.25", "oops", None, "3.75"], "rate": ["0.5", None, "2.5", "3.5"]})
    datasets = EvaluationDatasets.from_dataframes(training=training, synthetic=synthetic, enable_sampling=False)
    assert str(datasets.synthetic["price"].dtype) == "Float64"
    assert datasets.synthetic["price"].isna().tolist() == [False, True, True, False]
    assert str(datasets.synthetic["rate"].dtype) == "Float64"
    assert datasets.synthetic["rate"].isna().tolist() == [False, True, False, False]
