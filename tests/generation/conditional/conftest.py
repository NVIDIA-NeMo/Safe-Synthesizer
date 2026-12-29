# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Saved-model stand-ins built from the RFC toy training tables, without training a model.

Each artifact runs the training run's own time-series preprocessing and schema
inference on a toy table, so the resolved configuration, time-series metadata,
group registry, and ``dataset_schema.json`` match what a real run saves.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.data_processing.csv_source import CsvSource
from nemo_safe_synthesizer.data_processing.dataset import make_json_schema
from nemo_safe_synthesizer.defaults import PSEUDO_GROUP_COLUMN
from nemo_safe_synthesizer.generation.conditional import ConditionalPlan, build_conditional_plan
from nemo_safe_synthesizer.llm.metadata import ModelMetadata
from nemo_safe_synthesizer.training.timeseries_preprocessing import process_timeseries_data

FIXTURES = Path(__file__).parent / "fixtures"


@dataclass(frozen=True)
class SavedModel:
    """The parts of a trained run that conditional preflight reads."""

    config: SafeSynthesizerParameters
    metadata: ModelMetadata
    schema: dict

    def plan(self, source: pd.DataFrame | CsvSource) -> ConditionalPlan:
        return build_conditional_plan(source, self.config, self.metadata, self.schema)


def save_model(training_df: pd.DataFrame, *, shuffled: bool = True, **params: object) -> SavedModel:
    """Build what a training run on ``training_df`` with flat config ``params`` would save."""
    config = SafeSynthesizerParameters.from_params(rope_scaling_factor=1, **params)
    data = training_df.copy()
    timeseries_metadata = None
    group_values = None
    if config.time_series.is_timeseries:
        data, config, timeseries_metadata = process_timeseries_data(data, config)
        group_column = config.data.group_training_examples_by
        assert group_column is not None
        group_values = list(dict.fromkeys(data[group_column].tolist()))
    metadata = ModelMetadata.model_construct(
        trained_with_shuffled_order=shuffled,
        timeseries_metadata=timeseries_metadata,
        timeseries_group_values=group_values,
    )
    schema = make_json_schema(data.drop(columns=[PSEUDO_GROUP_COLUMN], errors="ignore"))
    return SavedModel(config=config, metadata=metadata, schema=schema)


def training_table(name: str) -> pd.DataFrame:
    return pd.read_csv(FIXTURES / name)


@pytest.fixture
def fixture_customer_model() -> SavedModel:
    """Tabular model on the RFC customer table (segment, age, region, account_type, monthly_spend)."""
    return save_model(training_table("customers.csv"))


@pytest.fixture
def fixture_sensor_model() -> SavedModel:
    """Deterministic single-series model on the RFC daily sensor table, ordered by ``date``."""
    return save_model(training_table("sensor_daily.csv"), is_timeseries=True, timestamp_column="date")


@pytest.fixture
def fixture_untimed_sensor_model() -> SavedModel:
    """Deterministic single-series model on the RFC sensor table without a source timestamp."""
    return save_model(training_table("sensor_untimed.csv"), is_timeseries=True, timestamp_interval_seconds=1)


@pytest.fixture
def fixture_conversation_model() -> SavedModel:
    """Deterministic single-series model on the RFC conversation table, one ``turn`` at a time."""
    return save_model(
        training_table("conversation.csv"),
        is_timeseries=True,
        timestamp_column="turn",
        timestamp_interval_seconds=1,
    )


@pytest.fixture
def fixture_grouped_conversation_model() -> SavedModel:
    """Flexible model on conversations C101, C202, and C303 of different lengths.

    ``action`` has four values that each repeat, so the saved schema lists them
    as the only supported actions.
    """
    return save_model(
        training_table("conversations_grouped.csv"),
        is_timeseries=True,
        group_training_examples_by="conversation_id",
        timestamp_column="turn",
        timestamp_interval_seconds=1,
    )


@pytest.fixture
def fixture_request(tmp_path: Path) -> Callable[[str], CsvSource]:
    """Write request CSV text to a file and read it the way a path from the CLI would be."""

    def write(text: str) -> CsvSource:
        path = tmp_path / "request.csv"
        path.write_text(text)
        return CsvSource.load(str(path))

    return write
