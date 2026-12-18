# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import re
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from nemo_safe_synthesizer.config import GenerateParameters, SafeSynthesizerParameters
from nemo_safe_synthesizer.config.evaluation_report_data import EvaluationReportData
from nemo_safe_synthesizer.config.inference_environment import InferenceEnvironment
from nemo_safe_synthesizer.config.replace_pii import (
    EntityType,
    LLMConfig,
    PiiColumnPlan,
    PiiReplacementPlan,
    PiiSamplerBackend,
    PiiSamplerConfig,
    ReplacePiiConfig,
)
from nemo_safe_synthesizer.data_processing.dataset_profile import (
    apply_value_types,
    build_profile,
    read_columns,
    restore_input_dtypes,
)
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.evaluation.data_model.evaluation_datasets import EvaluationDatasets
from nemo_safe_synthesizer.evaluation.report_data import build_report_data
from nemo_safe_synthesizer.evaluation.reports.multimodal.multimodal_report import MultimodalReport
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer, _build_telemetry_event, _emit_nss_telemetry
from nemo_safe_synthesizer.telemetry import (
    DeploymentTypeEnum,
    NSSTrainingAndGenerationEvent,
    RunStageEnum,
    TaskStatusEnum,
)

_SMALL_DF = pd.DataFrame({"a": [1, 2, 3]})
_REPORT_HTML = "<html><body>report</body></html>"

PATCH_PREFIX = "nemo_safe_synthesizer.sdk.builder"


def test_safe_synthesizer_builder_sanity(monkeypatch):
    monkeypatch.delenv("NEMO_DEPLOYMENT_TYPE", raising=False)
    monkeypatch.delenv("NEMO_TELEMETRY_ENABLED", raising=False)
    builder = SafeSynthesizer(config=SafeSynthesizerParameters())
    assert builder._emit_telemetry is True
    assert builder._deployment_type == DeploymentTypeEnum.SDK


def test_safe_synthesizer_builder_uses_env_telemetry_setting_when_unset(monkeypatch):
    monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "false")

    builder = SafeSynthesizer()

    assert builder._emit_telemetry is False


def test_safe_synthesizer_builder_config_default_uses_env_telemetry_setting(monkeypatch):
    monkeypatch.setenv("NEMO_TELEMETRY_ENABLED", "false")

    builder = SafeSynthesizer(config=SafeSynthesizerParameters())

    assert builder._emit_telemetry is False


def test_safe_synthesizer_builder_uses_config_telemetry_setting():
    builder = SafeSynthesizer(config=SafeSynthesizerParameters(emit_telemetry=False))
    assert builder._emit_telemetry is False


def test_safe_synthesizer_builder_resolve_preserves_config_telemetry_setting():
    builder = (
        SafeSynthesizer(config=SafeSynthesizerParameters(emit_telemetry=False)).with_data_source(_SMALL_DF).resolve()
    )
    assert builder._nss_config is not None
    assert builder._nss_config.emit_telemetry is False


def test_safe_synthesizer_builder_explicit_telemetry_override_wins():
    builder = SafeSynthesizer(config=SafeSynthesizerParameters(emit_telemetry=False), emit_telemetry=True)
    assert builder._emit_telemetry is True


@pytest.fixture
def fixture_base_builder() -> SafeSynthesizer:
    builder = SafeSynthesizer().with_data_source(pd.DataFrame(data={"name": ["John", "Jane", "Jim"]}))
    return builder


def test_pii_replacer_only_builder_rejects_legacy_config(fixture_base_builder: SafeSynthesizer):
    with pytest.raises(
        ParameterError,
        match="configuration uses the PII replacement v2 schema.*Configure replace_pii.replacement_plan instead",
    ):
        fixture_base_builder.with_replace_pii(config={"globals": {}})


def test_all_builder():
    builder = (
        SafeSynthesizer()
        .with_data_source(pd.DataFrame({"name": ["John", "Jane", "Jim"]}))
        .with_replace_pii(enable=False)
        .resolve()
    )

    assert builder._nss_config is not None
    assert builder._nss_config.replace_pii is None
    assert builder._nss_config.training.num_input_records_to_sample == "auto"


def test_builder_change_training_params_with_dict():
    builder = (
        SafeSynthesizer()
        .with_data_source(pd.DataFrame({"name": ["John", "Jane", "Jim"]}))
        .with_train(
            config={
                "batch_size": 128,
            }
        )
        .resolve()
    )
    assert builder._nss_config is not None
    assert builder._nss_config.replace_pii is not None
    assert builder._nss_config.training.batch_size == 128


def test_builder_change_training_params_with_kwargs():
    builder = (
        SafeSynthesizer()
        .with_data_source(pd.DataFrame(data={"name": ["John", "Jane", "Jim"]}))
        .with_train(num_input_records_to_sample=5000)
        .resolve()
    )

    assert builder._nss_config is not None
    assert builder._nss_config.replace_pii is not None
    assert builder._nss_config.training.num_input_records_to_sample == 5000


def test_builder_change_generation_params_with_object(fixture_base_builder: SafeSynthesizer):
    builder = (
        fixture_base_builder.with_data_source(pd.DataFrame(data={"name": ["John", "Jane", "Jim"]}))
        .with_generate(config=GenerateParameters(num_records=10000))
        .resolve()
    )

    assert builder._nss_config is not None
    assert builder._nss_config.replace_pii is not None
    assert builder._nss_config.training.num_input_records_to_sample == "auto"
    assert builder._nss_config.generation.num_records == 10000


def test_builder_change_generation_params_with_kwargs(fixture_base_builder):
    builder = (
        fixture_base_builder.with_data_source(pd.DataFrame(data={"name": ["John", "Jane", "Jim"]}))
        .with_generate(config=None, num_records=10000, patience=42)
        .resolve()
    )
    assert builder._nss_config is not None
    assert builder._nss_config.replace_pii is not None
    assert builder._nss_config.generation.patience == 42
    assert builder._nss_config.training.num_input_records_to_sample == "auto"
    assert builder._nss_config.generation.num_records == 10000


def test_builder_with_all_parameters_customized():
    """Test builder with all parameters customized (training, generation, PII, data, evaluation)"""
    data = pd.DataFrame(
        {
            "id": range(100),
            "name": [f"Person_{i}" for i in range(100)],
            "value": range(100, 200),
        }
    )

    builder = (
        SafeSynthesizer()
        .with_data_source(data)
        .with_replace_pii(enable=False)
        .with_train(
            batch_size=64,
            learning_rate=0.001,
            num_input_records_to_sample=50,
            validation_ratio=0.2,
        )
        .with_generate(
            num_records=5000,
            temperature=0.8,
            top_p=0.95,
            repetition_penalty=1.2,
        )
        .with_evaluate(
            mia_enabled=False,
            aia_enabled=True,
            sqs_report_rows=1000,
        )
        .resolve()
    )
    config = builder._nss_config
    assert config is not None

    assert config.replace_pii is None

    # Training params
    assert config.training.batch_size == 64
    assert config.training.learning_rate == 0.001
    assert config.training.num_input_records_to_sample == 50
    assert config.training.validation_ratio == 0.2

    # Generation params
    assert config.generation.num_records == 5000
    assert config.generation.temperature == 0.8
    assert config.generation.top_p == 0.95
    assert config.generation.repetition_penalty == 1.2

    # Evaluation params
    assert config.evaluation.mia_enabled is False
    assert config.evaluation.aia_enabled is True
    assert config.evaluation.sqs_report_rows == 1000


def test_builder_with_evaluation_config(fixture_base_builder):
    """Test builder with evaluation configuration"""
    builder = fixture_base_builder.with_evaluate(
        mia_enabled=True,
        aia_enabled=True,
        sqs_report_columns=100,
        sqs_report_rows=2000,
        pii_replay_enabled=True,
        pii_replay_entities=["email", "phone_number"],
    ).resolve()
    assert builder._nss_config is not None
    config = builder._nss_config
    assert config.evaluation.mia_enabled is True
    assert config.evaluation.aia_enabled is True
    assert config.evaluation.sqs_report_columns == 100
    assert config.evaluation.sqs_report_rows == 2000
    assert config.evaluation.pii_replay_enabled is True
    assert config.evaluation.pii_replay_entities == ["email", "phone_number"]


def test_builder_with_data_config():
    """Test builder with data configuration parameters"""
    builder = (
        SafeSynthesizer()
        .with_data_source(pd.DataFrame({"col": range(100)}))
        .with_data(
            holdout=0.1,
            max_holdout=1000,
            random_state=42,
            group_training_examples_by="col",
        )
        .resolve()
    )

    assert builder._nss_config is not None
    config = builder._nss_config
    assert config.data.holdout == 0.1
    assert config.data.max_holdout == 1000
    assert config.data.random_state == 42
    assert config.data.group_training_examples_by == "col"


def _builder_for_telemetry() -> SafeSynthesizer:
    builder = SafeSynthesizer(config=SafeSynthesizerParameters(emit_telemetry=True))
    builder._data_source = _SMALL_DF
    builder._total_start = 0.0
    return builder


_LABEL_RULE = (32, r"[a-z][a-z0-9_-]{0,31}")
# A copy of the maxLength and pattern of the PII fields and failedStage in the
# shared NeMo telemetry schema. The collector rejects the whole event when one
# field breaks its rule, so every event these tests build is checked against them.
_SCHEMA_FIELD_RULES = {
    "failedStage": _LABEL_RULE,
    "piiSamplerBackend": _LABEL_RULE,
    "piiPlanSource": _LABEL_RULE,
    "piiReplacedColumnsBucket": (32, r"undefined|[0-9]+(-[0-9]+|\+)?"),
    "piiPlanningLlmMode": _LABEL_RULE,
    "piiPlanningLlmModel": (
        192,
        r"undefined|local_path|other|([A-Za-z0-9][A-Za-z0-9._-]{0,63}/)?[A-Za-z0-9][A-Za-z0-9._-]{0,126}",
    ),
    "piiLocale": (9, r"undefined|other|[a-z]{2,3}(_[A-Z]{2})?"),
}


def _assert_fields_fit_schema(event: NSSTrainingAndGenerationEvent) -> None:
    payload = event.model_dump(by_alias=True, mode="json")
    for field, (max_length, pattern) in _SCHEMA_FIELD_RULES.items():
        value = payload[field]
        assert len(value) <= max_length, (field, value)
        assert re.fullmatch(pattern, value), (field, value)


def _build_checked_telemetry_event(
    builder: SafeSynthesizer, status: TaskStatusEnum, task: str = "run"
) -> NSSTrainingAndGenerationEvent:
    event = _build_telemetry_event(builder, status, task=task)
    _assert_fields_fit_schema(event)
    return event


class TestTelemetryEmission:
    def test_run_emits_completed_after_save_results(self, monkeypatch, tmp_path: Path):
        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), save_path=tmp_path)
        emitted = []

        def fake_emit(ss, status):
            emitted.append(status)

        def fake_save_results(*, output_file=None):
            emitted.append("save_results")
            return builder

        monkeypatch.setattr("nemo_safe_synthesizer.sdk.library_builder._emit_nss_telemetry", fake_emit)
        builder._data_source = _SMALL_DF
        builder.process_data = MagicMock(return_value=builder)
        builder.train = MagicMock(return_value=builder)
        builder.generate = MagicMock(return_value=builder)
        builder.evaluate = MagicMock(return_value=builder)
        builder.save_results = MagicMock(side_effect=fake_save_results)

        builder.run()

        builder.evaluate.assert_called_once_with()
        assert emitted == ["save_results", TaskStatusEnum.COMPLETED]

    def test_run_emits_error_when_save_results_fails(self, monkeypatch, tmp_path: Path):
        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), save_path=tmp_path)
        emitted = []

        def fake_emit(ss, status):
            emitted.append(status)

        monkeypatch.setattr("nemo_safe_synthesizer.sdk.library_builder._emit_nss_telemetry", fake_emit)
        builder._data_source = _SMALL_DF
        builder.process_data = MagicMock(return_value=builder)
        builder.train = MagicMock(return_value=builder)
        builder.generate = MagicMock(return_value=builder)
        builder.evaluate = MagicMock(return_value=builder)
        builder.save_results = MagicMock(side_effect=RuntimeError("save failed"))

        with pytest.raises(RuntimeError, match="save failed"):
            builder.run()

        builder.evaluate.assert_called_once_with()
        assert emitted == [TaskStatusEnum.ERROR]

    def test_emit_nss_telemetry_enqueues_and_flushes_event(self, monkeypatch):
        handlers = []

        class FakeTelemetryHandler:
            def __init__(self, source_client_version: str) -> None:
                self.source_client_version = source_client_version
                self.events = []
                self.stopped = False
                handlers.append(self)

            def enqueue(self, event) -> None:
                self.events.append(event)

            def stop(self) -> None:
                self.stopped = True

        monkeypatch.setattr("nemo_safe_synthesizer.sdk.library_builder.TelemetryHandler", FakeTelemetryHandler)
        builder = _builder_for_telemetry()

        _emit_nss_telemetry(builder, TaskStatusEnum.COMPLETED)
        _emit_nss_telemetry(builder, TaskStatusEnum.ERROR)

        assert len(handlers) == 2
        assert [handler.stopped for handler in handlers] == [True, True]
        assert [len(handler.events) for handler in handlers] == [1, 1]
        events = [handler.events[0] for handler in handlers]
        assert [event.task for event in events] == ["run", "run"]
        assert [event.task_status for event in events] == [TaskStatusEnum.COMPLETED, TaskStatusEnum.ERROR]
        assert [event.deployment_type for event in events] == [DeploymentTypeEnum.SDK, DeploymentTypeEnum.SDK]

    @pytest.mark.parametrize(
        ("replace_pii", "expected_enabled", "expected_backend"),
        [
            (ReplacePiiConfig(), True, "nemotron-personas"),
            (
                ReplacePiiConfig(sampler=PiiSamplerConfig(backend=PiiSamplerBackend.NEMOTRON_PERSONAS)),
                True,
                "nemotron-personas",
            ),
            (ReplacePiiConfig(sampler=PiiSamplerConfig(backend=PiiSamplerBackend.FAKER)), True, "faker"),
            (None, False, "undefined"),
        ],
        ids=["default", "nemotron-personas", "faker", "disabled"],
    )
    def test_build_telemetry_event_reports_configured_pii_sampler_backend(
        self, replace_pii: ReplacePiiConfig | None, expected_enabled: bool, expected_backend: str
    ):
        builder = _builder_for_telemetry()
        builder._nss_config = SafeSynthesizerParameters(emit_telemetry=True, replace_pii=replace_pii)

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.COMPLETED)

        assert event.replace_pii_enabled is expected_enabled
        assert event.pii_sampler_backend == expected_backend
        assert event.model_dump(by_alias=True, mode="json")["piiSamplerBackend"] == expected_backend

    @pytest.mark.parametrize(
        ("replace_pii", "expected_source", "expected_columns_bucket"),
        [
            (ReplacePiiConfig(), "auto_discovery", "undefined"),
            (ReplacePiiConfig(replacement_plan=PiiReplacementPlan()), "provided", "0"),
            (
                ReplacePiiConfig(
                    replacement_plan=PiiReplacementPlan(
                        columns_to_replace=[
                            PiiColumnPlan(column_name="email", entity_type=EntityType.EMAIL),
                            PiiColumnPlan(column_name="notes", entity_type=EntityType.FREE_TEXT),
                        ]
                    )
                ),
                "provided",
                "1-5",
            ),
        ],
        ids=["auto-discovery", "inline-empty", "inline-with-free-text"],
    )
    def test_build_telemetry_event_reports_pii_plan_source_and_column_bucket(
        self, replace_pii: ReplacePiiConfig, expected_source: str, expected_columns_bucket: str
    ):
        builder = _builder_for_telemetry()
        builder._nss_config = SafeSynthesizerParameters(emit_telemetry=True, replace_pii=replace_pii)

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.COMPLETED)

        assert event.pii_plan_source == expected_source
        assert event.pii_replaced_columns_bucket == expected_columns_bucket

    def test_build_telemetry_event_reports_plan_file_as_provided(self, tmp_path: Path):
        plan_file = tmp_path / "pii_replacement_plan.yaml"
        plan_file.write_text("columns_to_replace:\n  - column_name: email\n    entity_type: email\n")
        builder = _builder_for_telemetry()
        builder._nss_config = SafeSynthesizerParameters(
            emit_telemetry=True, replace_pii=ReplacePiiConfig(replacement_plan=str(plan_file))
        )

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.COMPLETED)

        assert event.pii_plan_source == "provided"
        assert event.pii_replaced_columns_bucket == "1-5"
        assert (event.pii_planning_llm_mode, event.pii_planning_llm_model) == ("none", "undefined")

    def test_build_telemetry_event_prefers_plan_source_recorded_before_resolution(self):
        resolved = ReplacePiiConfig(
            replacement_plan=PiiReplacementPlan(
                columns_to_replace=[PiiColumnPlan(column_name="email", entity_type=EntityType.EMAIL)]
            )
        )
        builder = _builder_for_telemetry()
        builder._nss_config = SafeSynthesizerParameters(emit_telemetry=True, replace_pii=resolved)
        builder._pii_plan_source = "auto_discovery"

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.COMPLETED)

        assert event.pii_plan_source == "auto_discovery"
        assert event.pii_replaced_columns_bucket == "1-5"

    def test_build_telemetry_event_leaves_plan_source_undefined_for_a_saved_config(self):
        # run generate loads a config an earlier run already resolved, so whether its plan was discovered is unknown.
        resolved = ReplacePiiConfig(
            replacement_plan=PiiReplacementPlan(
                columns_to_replace=[PiiColumnPlan(column_name="email", entity_type=EntityType.EMAIL)]
            )
        )
        builder = _builder_for_telemetry()
        builder._nss_config = SafeSynthesizerParameters(emit_telemetry=True, replace_pii=resolved)
        builder._loaded_from_save_path = True

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.COMPLETED)

        assert (event.pii_plan_source, event.pii_planning_llm_mode, event.pii_planning_llm_model) == ("undefined",) * 3
        assert event.pii_replaced_columns_bucket == "1-5"

    @pytest.mark.parametrize(
        ("locale", "expected"),
        [("fr_FR", "fr_FR"), ("/Users/alice/locales/custom", "other")],
        ids=["locale-code", "free-form"],
    )
    def test_build_telemetry_event_reports_sanitized_pii_locale(self, locale: str, expected: str):
        builder = _builder_for_telemetry()
        builder._nss_config = SafeSynthesizerParameters(
            emit_telemetry=True,
            replace_pii=ReplacePiiConfig(locale=locale),
        )

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.COMPLETED)

        assert event.pii_locale == expected

    @pytest.mark.parametrize(
        ("llm", "replacement_plan", "env", "expected_mode", "expected_model"),
        [
            ({}, PiiReplacementPlan(), {}, "none", "undefined"),
            ({}, "auto_discovery", {}, "local", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"),
            ({"model_id": "openai/gpt-oss-120b"}, "auto_discovery", {}, "local", "openai/gpt-oss-120b"),
            ({"model_id": "acme/unbundled-model"}, "auto_discovery", {}, "invalid", "undefined"),
            (
                {"model_id": "openai/gpt-oss-120b"},
                "auto_discovery",
                {"NSS_INFERENCE_ENDPOINT": "https://inference.example.com/v1"},
                "endpoint",
                "openai/gpt-oss-120b",
            ),
            (
                {"model_id": "acme/planner-7b"},
                "auto_discovery",
                {"NSS_INFERENCE_ENDPOINT": "https://inference.example.com/v1"},
                "endpoint",
                "acme/planner-7b",
            ),
            (
                {"model_id": "/srv/alice/models/planner"},
                "auto_discovery",
                {"NSS_INFERENCE_ENDPOINT": "https://inference.example.com/v1"},
                "endpoint",
                "local_path",
            ),
            (
                {"model_id": "o" * 65 + "/planner"},
                "auto_discovery",
                {"NSS_INFERENCE_ENDPOINT": "https://inference.example.com/v1"},
                "endpoint",
                "other",
            ),
            (
                {},
                "auto_discovery",
                {"NSS_INFERENCE_ENDPOINT": "https://inference.example.com/v1"},
                "invalid",
                "undefined",
            ),
            (
                {"model_id": "acme/planner-7b"},
                "auto_discovery",
                {"NSS_INFERENCE_ENDPOINT": "https://[::1/v1"},
                "invalid",
                "undefined",
            ),
        ],
        ids=[
            "user-supplied-plan",
            "local-default",
            "local-bundled",
            "local-unbundled-model",
            "endpoint-bundled-model",
            "endpoint-repo-id-model",
            "endpoint-local-path-model",
            "endpoint-long-org-model",
            "endpoint-without-model",
            "endpoint-malformed-url",
        ],
    )
    def test_build_telemetry_event_reports_pii_planning_llm_mode_and_model(
        self,
        monkeypatch: pytest.MonkeyPatch,
        llm: dict | None,
        replacement_plan: PiiReplacementPlan | str,
        env: dict[str, str],
        expected_mode: str,
        expected_model: str,
    ):
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        builder = _builder_for_telemetry()
        builder._nss_config = SafeSynthesizerParameters(
            emit_telemetry=True,
            replace_pii=ReplacePiiConfig.model_validate({"llm": llm, "replacement_plan": replacement_plan}),
        )

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.COMPLETED)

        assert (event.pii_planning_llm_mode, event.pii_planning_llm_model) == (expected_mode, expected_model)

    def test_build_telemetry_event_reports_the_planning_route_passed_to_the_sdk(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("NSS_INFERENCE_ENDPOINT", raising=False)
        builder = _builder_for_telemetry()
        builder._inference = InferenceEnvironment(endpoint="https://gateway.example/v1", model_id="acme/planner-7b")
        builder._nss_config = SafeSynthesizerParameters(
            emit_telemetry=True, replace_pii=ReplacePiiConfig(replacement_plan="auto_discovery")
        )

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.COMPLETED)

        assert (event.pii_planning_llm_mode, event.pii_planning_llm_model) == ("endpoint", "acme/planner-7b")

    @pytest.mark.parametrize(
        ("model_id", "expected_model"),
        [("acme/planner-7b", "acme/planner-7b"), ("/home/alice/models/planner", "local_path")],
        ids=["repo-id", "local-path"],
    )
    def test_build_telemetry_event_reports_custom_local_profile_model_id_not_served_name(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, model_id: str, expected_model: str
    ):
        profile_path = tmp_path / "private-profile.yaml"
        profile_path.write_text(f"model_id: {model_id}\nrevision: main\nserved_model_name: alice-private-planner\n")
        monkeypatch.setenv("NSS_INFERENCE_LOCAL_PROFILE", str(profile_path))
        builder = _builder_for_telemetry()
        builder._nss_config = SafeSynthesizerParameters(
            emit_telemetry=True, replace_pii=ReplacePiiConfig(llm=LLMConfig())
        )

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.COMPLETED)

        assert (event.pii_planning_llm_mode, event.pii_planning_llm_model) == ("local", expected_model)

    def test_build_telemetry_event_reports_undefined_backend_without_config(self):
        builder = _builder_for_telemetry()
        builder._nss_config = None

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.ERROR, task="replace_pii")

        assert event.task == "replace_pii"
        assert event.replace_pii_enabled is False
        assert event.pii_sampler_backend == "undefined"
        assert event.pii_plan_source == "undefined"
        assert event.pii_replaced_columns_bucket == "undefined"
        assert event.pii_locale == "undefined"
        assert event.pii_planning_llm_mode == "undefined"
        assert event.pii_planning_llm_model == "undefined"

    @pytest.mark.parametrize(
        ("status", "stage", "expected"),
        [
            (TaskStatusEnum.COMPLETED, RunStageEnum.SAVING, "none"),
            (TaskStatusEnum.ERROR, RunStageEnum.PREFLIGHT, "preflight"),
            (TaskStatusEnum.ERROR, RunStageEnum.TRAINING, "training"),
            (TaskStatusEnum.CANCELED, RunStageEnum.GENERATION, "generation"),
            (TaskStatusEnum.ERROR, None, "undefined"),
        ],
        ids=["completed", "preflight-error", "training-error", "canceled-in-generation", "error-before-any-stage"],
    )
    def test_build_telemetry_event_reports_failed_stage(
        self, status: TaskStatusEnum, stage: RunStageEnum | None, expected: str
    ):
        builder = _builder_for_telemetry()
        builder._stage = stage

        event = _build_checked_telemetry_event(builder, status)

        assert event.failed_stage == expected

    @pytest.mark.parametrize("stage", list(RunStageEnum))
    def test_every_run_stage_fits_the_schema(self, stage: RunStageEnum):
        builder = _builder_for_telemetry()
        builder._stage = stage

        event = _build_checked_telemetry_event(builder, TaskStatusEnum.ERROR)

        assert event.model_dump(by_alias=True, mode="json")["failedStage"] == stage.value

    def test_run_reports_the_stage_that_raised(self, monkeypatch, tmp_path: Path):
        builder = SafeSynthesizer(config=SafeSynthesizerParameters(), save_path=tmp_path)
        emitted = []

        def fake_emit(ss, status):
            emitted.append((status, ss._stage))

        def failing_generate():
            builder._stage = RunStageEnum.GENERATION
            raise RuntimeError("generation failed")

        monkeypatch.setattr("nemo_safe_synthesizer.sdk.library_builder._emit_nss_telemetry", fake_emit)
        builder._data_source = _SMALL_DF
        builder.process_data = MagicMock(return_value=builder)
        builder.train = MagicMock(return_value=builder)
        builder.generate = MagicMock(side_effect=failing_generate)

        with pytest.raises(RuntimeError, match="generation failed"):
            builder.run()

        assert emitted == [(TaskStatusEnum.ERROR, RunStageEnum.GENERATION)]

    def test_emit_nss_telemetry_swallows_handler_errors(self, monkeypatch):
        class FailingTelemetryHandler:
            def __init__(self, source_client_version: str) -> None:
                pass

            def enqueue(self, event) -> None:
                pass

            def stop(self) -> None:
                raise RuntimeError("telemetry send failed")

        monkeypatch.setattr("nemo_safe_synthesizer.sdk.library_builder.TelemetryHandler", FailingTelemetryHandler)
        builder = _builder_for_telemetry()

        _emit_nss_telemetry(builder, TaskStatusEnum.ERROR)

        assert builder._emit_telemetry is True

    def test_emit_nss_telemetry_skips_when_disabled(self, monkeypatch):
        handler_cls = MagicMock()
        monkeypatch.setattr("nemo_safe_synthesizer.sdk.library_builder.TelemetryHandler", handler_cls)
        builder = _builder_for_telemetry()
        builder._emit_telemetry = False

        _emit_nss_telemetry(builder, TaskStatusEnum.COMPLETED)

        handler_cls.assert_not_called()
        assert builder._emit_telemetry is False


_METRICS_JSON = '{"timing": {}}'


def _builder_with_mock_results(tmp_path: Path) -> SafeSynthesizer:
    """Create a SafeSynthesizer with mocked results for save_results testing."""
    nss = SafeSynthesizer(save_path=tmp_path / "artifacts")
    nss._dataset_profile = build_profile(_SMALL_DF)[1]
    nss.results = MagicMock()
    nss.results.synthetic_data = _SMALL_DF
    nss.generator = MagicMock()
    nss.generator.gen_results.df = _SMALL_DF
    nss.results.evaluation_report_html = _REPORT_HTML
    nss.results.evaluation_report_data = _report_data()
    nss.results.summary.model_dump_json.return_value = _METRICS_JSON
    return nss


def _report_data() -> EvaluationReportData:
    datasets = EvaluationDatasets.from_dataframes(
        _SMALL_DF, _SMALL_DF, enable_sampling=False, dataset_profile=build_profile(_SMALL_DF)[1]
    )
    return build_report_data(MultimodalReport(evaluation_datasets=datasets, components=[]))


class TestSaveResults:
    """Verify save_results persists CSV, HTML, and evaluation metrics."""

    def test_saves_to_default_workdir(self, tmp_path: Path):
        nss = _builder_with_mock_results(tmp_path)

        nss.save_results()
        assert nss._workdir is not None

        csv_path = nss._workdir.output_file
        report_path = nss._workdir.evaluation_report
        metrics_path = nss._workdir.evaluation_metrics
        assert csv_path.exists()
        assert report_path.exists()
        assert metrics_path.exists()
        assert pd.read_csv(csv_path).equals(_SMALL_DF)
        assert report_path.read_text() == _REPORT_HTML
        assert metrics_path.read_text() == _METRICS_JSON

    def test_output_file_override_writes_csv_to_custom_path(self, tmp_path: Path):
        nss = _builder_with_mock_results(tmp_path)
        custom_csv = tmp_path / "custom" / "output.csv"

        nss.save_results(output_file=custom_csv)

        assert custom_csv.exists()
        assert pd.read_csv(custom_csv).equals(_SMALL_DF)
        # Report still goes to the workdir regardless of output_file
        assert nss._workdir is not None
        assert nss._workdir.evaluation_report.exists()
        assert nss._workdir.evaluation_report.read_text() == _REPORT_HTML

    def test_writes_a_dataframe_inputs_formatted_numbers_once(self, tmp_path: Path):
        # A DataFrame input's "$1,234.50" text column is DECIMAL; evaluate() gives results that text back.
        converted, profile = read_columns(pd.DataFrame({"price": ["$1,234.50", "$7.00"]}), from_text=False)
        nss = _builder_with_mock_results(tmp_path)
        nss._dataset_profile = profile
        nss.generator.gen_results.df = apply_value_types(converted, profile)
        nss.results.synthetic_data = restore_input_dtypes(nss.generator.gen_results.df, profile)
        assert nss.results.synthetic_data["price"].tolist() == ["$1,234.50", "$7.00"]

        nss.save_results()

        assert nss._workdir is not None
        assert pd.read_csv(nss._workdir.output_file, dtype=str)["price"].tolist() == ["$1,234.50", "$7.00"]

    def test_skips_report_when_evaluation_is_skipped(self, tmp_path: Path):
        nss = _builder_with_mock_results(tmp_path)
        nss.results.evaluation_report_html = None
        nss.results.summary.timing.evaluation_time_sec = None

        nss.save_results()
        assert nss._workdir is not None

        assert nss._workdir.output_file.exists()
        assert not nss._workdir.evaluation_report.exists()
        assert not nss._workdir.evaluation_metrics.exists()

    def test_removes_stale_metrics_when_evaluation_is_skipped(self, tmp_path: Path):
        nss = _builder_with_mock_results(tmp_path)
        assert nss._workdir is not None
        metrics_path = nss._workdir.evaluation_metrics
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text('{"previous": "run"}')
        nss.results.evaluation_report_html = None
        nss.results.summary.timing.evaluation_time_sec = None

        nss.save_results()

        assert not metrics_path.exists()

    def test_saves_a_non_ascii_report_as_utf8(self, tmp_path: Path):
        nss = _builder_with_mock_results(tmp_path)
        nss.results.evaluation_report_html = "<html>0.0–10.0</html>"

        nss.save_results()

        assert nss._workdir is not None
        assert nss._workdir.evaluation_report.read_bytes() == "<html>0.0–10.0</html>".encode()

    def test_keeps_metrics_and_removes_stale_report_when_the_report_could_not_be_built(self, tmp_path: Path):
        nss = _builder_with_mock_results(tmp_path)
        assert nss._workdir is not None
        report_path = nss._workdir.evaluation_report
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text("<html>previous run</html>")
        nss.results.evaluation_report_html = None
        nss.results.evaluation_report_data = None

        nss.save_results()

        assert not report_path.exists()
        assert nss._workdir.evaluation_metrics.read_text() == _METRICS_JSON

    def test_saves_report_data_next_to_report(self, tmp_path: Path):
        nss = _builder_with_mock_results(tmp_path)

        nss.save_results()

        assert nss._workdir is not None
        data_path = nss._workdir.evaluation_report_data
        assert data_path.parent == nss._workdir.evaluation_report.parent
        assert EvaluationReportData.model_validate_json(data_path.read_text()) == nss.results.evaluation_report_data

    def test_saves_report_data_as_utf8(self, tmp_path: Path):
        nss = _builder_with_mock_results(tmp_path)
        nss.results.evaluation_report_data = _report_data().model_copy(update={"job_id": "café-ジョブ"})

        nss.save_results()

        assert nss._workdir is not None
        saved = nss._workdir.evaluation_report_data.read_bytes().decode("utf-8")
        assert EvaluationReportData.model_validate_json(saved).job_id == "café-ジョブ"

    def test_removes_stale_report_data_when_evaluation_is_skipped(self, tmp_path: Path):
        nss = _builder_with_mock_results(tmp_path)
        assert nss._workdir is not None
        data_path = nss._workdir.evaluation_report_data
        data_path.parent.mkdir(parents=True, exist_ok=True)
        data_path.write_text("{}")
        nss.results.evaluation_report_data = None

        nss.save_results()

        assert not data_path.exists()

    def test_failed_report_data_write_does_not_fail_save(self, tmp_path: Path):
        nss = _builder_with_mock_results(tmp_path)
        nss.results.evaluation_report_data = MagicMock()
        nss.results.evaluation_report_data.model_dump_json.side_effect = TypeError("boom")

        nss.save_results()

        assert nss._workdir is not None
        assert nss._workdir.evaluation_report.exists()
        assert not nss._workdir.evaluation_report_data.exists()

    def test_failure_to_remove_stale_report_data_fails_save(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        nss = _builder_with_mock_results(tmp_path)
        nss.results.evaluation_report_data = None
        assert nss._workdir is not None
        data_path = nss._workdir.evaluation_report_data
        original_unlink = Path.unlink

        def unlink(path: Path, missing_ok: bool = False) -> None:
            if path == data_path:
                raise PermissionError("read-only")
            original_unlink(path, missing_ok=missing_ok)

        monkeypatch.setattr(Path, "unlink", unlink)

        with pytest.raises(PermissionError, match="read-only"):
            nss.save_results()
