# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The conditional request through the SDK: set on a generation-only run, rejected on a training run."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from nemo_safe_synthesizer.cli.artifact_structure import Workdir
from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.errors import GenerationError, ParameterError
from nemo_safe_synthesizer.generation.conditional import (
    ConditionalGenerationError,
    ConditionalMode,
    ConditionalOutcome,
    ConditionalPlan,
    ConditionalRequestError,
    UnfulfilledItem,
)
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


@pytest.fixture
def fixture_vllm_backend() -> Iterator[MagicMock]:
    """A mock ``VllmBackend`` class that ``generate()`` imports in place of the vLLM backends."""
    vllm_backend = MagicMock(name="VllmBackend")
    modules = {
        "nemo_safe_synthesizer.generation.vllm_backend": MagicMock(VllmBackend=vllm_backend),
        "nemo_safe_synthesizer.generation.timeseries_backend": MagicMock(TimeseriesBackend=MagicMock()),
    }
    with patch.dict(sys.modules, modules):
        yield vllm_backend


_REQUEST = pd.DataFrame({"segment": ["premium", "standard"], "region": ["Denver", "Seattle"]})


@pytest.mark.usefixtures("fixture_load_saved_metadata")
class TestGenerationOnlyRun:
    def test_valid_request_reaches_the_backend_with_its_plan(self, fixture_trained_run, fixture_vllm_backend):
        synthesizer = SafeSynthesizer(workdir=fixture_trained_run).with_conditional_dataset(_REQUEST)

        synthesizer.load_from_save_path().generate()

        plan = synthesizer._conditional_plan
        assert plan is not None
        assert plan.mode is ConditionalMode.TABULAR
        assert len(plan.rows) == 2
        fixture_vllm_backend.assert_called_once()
        assert fixture_vllm_backend.call_args.kwargs["conditional_plan"] is plan
        backend = fixture_vllm_backend.return_value
        backend.initialize.assert_called_once_with()
        backend.generate.assert_called_once_with()
        backend.teardown.assert_called_once_with()

    def test_unfulfilled_request_leaves_no_results(self, fixture_trained_run, fixture_vllm_backend):
        outcome = ConditionalOutcome(
            mode=ConditionalMode.TABULAR,
            requested=2,
            unfulfilled=(UnfulfilledItem(row=2, group=None, reason="no valid record"),),
        )
        fixture_vllm_backend.return_value.generate.side_effect = ConditionalGenerationError(outcome)
        synthesizer = SafeSynthesizer(workdir=fixture_trained_run).with_conditional_dataset(_REQUEST)

        with pytest.raises(ConditionalGenerationError, match="completed 1 of 2 requested rows"):
            synthesizer.load_from_save_path().generate()

        fixture_vllm_backend.return_value.teardown.assert_called_once_with()
        assert not synthesizer._generated
        assert not hasattr(synthesizer, "results")

    @pytest.mark.parametrize("mode", [ConditionalMode.CONTINUATION, ConditionalMode.TRAJECTORY])
    def test_continuation_and_trajectory_stop_before_any_backend(self, fixture_trained_run, mode):
        plan = ConditionalPlan(
            mode=mode,
            mode_reason="Every source column is supplied.",
            condition_columns=(),
            generated_columns=(),
            group_column=None,
            position_column=None,
            rows=(),
        )
        synthesizer = SafeSynthesizer(workdir=fixture_trained_run).with_conditional_dataset(_REQUEST)

        with (
            patch("nemo_safe_synthesizer.generation.conditional.build_conditional_plan", return_value=plan),
            pytest.raises(GenerationError, match=f"{mode} requests are not supported in this release"),
        ):
            synthesizer.load_from_save_path().generate()

        assert not hasattr(synthesizer, "generator")

    def test_invalid_request_fails_before_any_backend(self, fixture_trained_run):
        request = pd.DataFrame({"region": ["Boston"]})
        synthesizer = SafeSynthesizer(workdir=fixture_trained_run).with_conditional_dataset(request)

        with pytest.raises(ConditionalRequestError) as error:
            synthesizer.load_from_save_path().generate()

        assert [issue.code for issue in error.value.issues] == ["unsupported_value"]
        assert not hasattr(synthesizer, "generator")

    @pytest.mark.usefixtures("fixture_vllm_backend")
    def test_config_path_and_sdk_dataframe_give_the_same_plan(self, fixture_trained_run, tmp_path):
        """R11: a CSV path in the configuration, as the CLI passes it, and an SDK dataframe share one plan."""
        request_path = tmp_path / "request.csv"
        _REQUEST.to_csv(request_path, index=False)
        runtime = SafeSynthesizerParameters.model_validate({"generation": {"conditional_dataset": str(request_path)}})

        from_config = SafeSynthesizer(workdir=fixture_trained_run).load_from_save_path(runtime_config=runtime)
        from_config.generate()
        from_sdk = SafeSynthesizer(workdir=fixture_trained_run).with_conditional_dataset(_REQUEST)
        from_sdk.load_from_save_path().generate()

        assert from_config._conditional_plan is not None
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
