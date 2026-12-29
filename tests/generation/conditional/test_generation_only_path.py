# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The conditional request through the SDK: set on a generation-only run, rejected on a training run."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from nemo_safe_synthesizer.cli.artifact_structure import Workdir
from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.errors import GenerationError, ParameterError
from nemo_safe_synthesizer.generation.conditional import ConditionalMode, ConditionalRequestError
from nemo_safe_synthesizer.llm.metadata import ModelMetadata
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

from .conftest import SavedModel, training_table


@pytest.fixture
def fixture_trained_run(tmp_path: Path, fixture_customer_model: SavedModel) -> Workdir:
    """A trained run on disk for the RFC customer table: config, metadata, schema, and training split."""
    workdir = Workdir(base_path=tmp_path / "artifacts", config_name="customers", dataset_name="data")
    workdir.ensure_directories()
    workdir.config.parent.mkdir(parents=True, exist_ok=True)
    workdir.config.write_text(fixture_customer_model.config.model_dump_json())
    workdir.metadata_file.parent.mkdir(parents=True, exist_ok=True)
    workdir.metadata_file.write_text("{}")
    workdir.schema_file.write_text(json.dumps(fixture_customer_model.schema))
    training_table("customers.csv").to_csv(workdir.dataset.training, index=False)
    return workdir


@pytest.fixture
def fixture_load_saved_metadata(fixture_customer_model: SavedModel):
    """Make ``load_from_save_path`` read the customer model's metadata."""
    with patch.object(ModelMetadata, "from_metadata_json", return_value=fixture_customer_model.metadata):
        yield


_REQUEST = pd.DataFrame({"segment": ["premium", "standard"], "region": ["Denver", "Seattle"]})


@pytest.mark.usefixtures("fixture_load_saved_metadata")
class TestGenerationOnlyRun:
    def test_valid_request_passes_preflight_and_stops_before_any_backend(self, fixture_trained_run):
        synthesizer = SafeSynthesizer(workdir=fixture_trained_run).with_conditional_dataset(_REQUEST)

        with pytest.raises(GenerationError, match="passed preflight as a tabular request"):
            synthesizer.load_from_save_path().generate()

        assert synthesizer._conditional_plan is not None
        assert synthesizer._conditional_plan.mode is ConditionalMode.TABULAR
        assert not hasattr(synthesizer, "generator")

    def test_invalid_request_fails_before_any_backend(self, fixture_trained_run):
        request = pd.DataFrame({"region": ["Boston"]})
        synthesizer = SafeSynthesizer(workdir=fixture_trained_run).with_conditional_dataset(request)

        with pytest.raises(ConditionalRequestError) as error:
            synthesizer.load_from_save_path().generate()

        assert [issue.code for issue in error.value.issues] == ["unsupported_value"]
        assert not hasattr(synthesizer, "generator")

    def test_config_path_and_sdk_dataframe_give_the_same_plan(self, fixture_trained_run, tmp_path):
        """R11: a CSV path in the configuration, as the CLI passes it, and an SDK dataframe share one plan."""
        request_path = tmp_path / "request.csv"
        _REQUEST.to_csv(request_path, index=False)
        runtime = SafeSynthesizerParameters.model_validate({"generation": {"conditional_dataset": str(request_path)}})

        from_config = SafeSynthesizer(workdir=fixture_trained_run).load_from_save_path(runtime_config=runtime)
        with pytest.raises(GenerationError):
            from_config.generate()
        from_sdk = SafeSynthesizer(workdir=fixture_trained_run).with_conditional_dataset(_REQUEST)
        with pytest.raises(GenerationError):
            from_sdk.load_from_save_path().generate()

        assert from_config._conditional_plan == from_sdk._conditional_plan

    def test_structured_generation_is_rejected_before_any_backend(self, fixture_trained_run):
        runtime = SafeSynthesizerParameters.model_validate({"generation": {"structured_generation": {"enabled": True}}})
        synthesizer = SafeSynthesizer(workdir=fixture_trained_run).with_conditional_dataset(_REQUEST)

        with pytest.raises(ParameterError, match="Structured generation is not supported"):
            synthesizer.load_from_save_path(runtime_config=runtime).generate()

        assert not hasattr(synthesizer, "generator")

    def test_request_set_in_both_places_fails(self, fixture_trained_run, tmp_path):
        runtime = SafeSynthesizerParameters.model_validate({"generation": {"conditional_dataset": "request.csv"}})
        synthesizer = SafeSynthesizer(workdir=fixture_trained_run).with_conditional_dataset(_REQUEST)

        with pytest.raises(ParameterError, match="set twice"):
            synthesizer.load_from_save_path(runtime_config=runtime).generate()


class TestTrainingRun:
    @pytest.mark.parametrize(
        "configure",
        [
            pytest.param(lambda builder: builder.with_conditional_dataset(_REQUEST), id="sdk"),
            pytest.param(lambda builder: builder.with_generate(conditional_dataset="request.csv"), id="config"),
        ],
    )
    def test_training_run_rejects_a_conditional_request(self, tmp_path, configure):
        builder = SafeSynthesizer(save_path=tmp_path).with_data_source(training_table("customers.csv"))

        with pytest.raises(ParameterError, match="training runs do not accept one"):
            configure(builder).process_data()
