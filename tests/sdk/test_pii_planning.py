# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the standalone column planning and PII replacement SDK interfaces."""

import dataclasses
import subprocess
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import yaml

from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.config.column_classification import ColumnClassificationParameters
from nemo_safe_synthesizer.config.columns import ALLOWED_VALUE_FIELDS, SETTING_FIELDS, ValueType
from nemo_safe_synthesizer.config.data import DataParameters
from nemo_safe_synthesizer.config.inference_environment import InferenceEnvironment
from nemo_safe_synthesizer.config.replace_pii import (
    EntityType,
    PiiColumnPlan,
    PiiReplacementPlan,
    PiiSamplerBackend,
    PiiSamplerConfig,
    ReplacePiiConfig,
)
from nemo_safe_synthesizer.config.types import AUTO_STR
from nemo_safe_synthesizer.data_processing.csv_source import CsvSource
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.pii_replacer import TabularPiiReplacer, TransformResult, planning
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer, _build_telemetry_event
from nemo_safe_synthesizer.telemetry import NSSTrainingAndGenerationEvent, RunStageEnum, TaskStatusEnum


@pytest.fixture(autouse=True)
def fixture_no_telemetry_network(monkeypatch: pytest.MonkeyPatch) -> list[NSSTrainingAndGenerationEvent]:
    """Capture telemetry events instead of sending them; tests read the returned list."""
    events: list[NSSTrainingAndGenerationEvent] = []

    class _CapturingTelemetryHandler:
        def __init__(self, source_client_version: str) -> None:
            pass

        def enqueue(self, event: NSSTrainingAndGenerationEvent) -> None:
            events.append(event)

        def stop(self) -> None:
            pass

    monkeypatch.setattr("nemo_safe_synthesizer.sdk.library_builder.TelemetryHandler", _CapturingTelemetryHandler)
    return events


def test_importing_safe_synthesizer_does_not_load_model_stack() -> None:
    code = (
        "import sys;"
        "from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer;"
        "forbidden = sorted(name for name in ('torch', 'torchao', 'transformers', 'vllm') if name in sys.modules);"
        "print(','.join(forbidden));"
        "sys.exit(1 if forbidden else 0)"
    )

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, (
        "Importing SafeSynthesizer loaded model dependencies that are not required "
        f"for plan-only workflows: {result.stdout.strip()}\nstderr: {result.stderr}"
    )


_RESOLVE_COLUMNS = "nemo_safe_synthesizer.pii_replacer.planning.resolve_columns"
_PLANNING_INFERENCE = "nemo_safe_synthesizer.pii_replacer.local_inference.planning_inference_settings"
_REPLACE_PII_NULL_LINE = (
    "replace_pii: null skips replacement and leaves the replace field in the data.columns section as written."
)


def _config(
    columns: Mapping[str, Mapping[str, object]] | None = None,
    *,
    replace_pii: ReplacePiiConfig | None = ReplacePiiConfig(sampler=PiiSamplerConfig(backend=PiiSamplerBackend.FAKER)),
    use_llm: bool = False,
    **kwargs: Any,
) -> SafeSynthesizerParameters:
    """A configuration with rule-based classification only, so no test starts an LLM, and the Faker sampler."""
    return SafeSynthesizerParameters(
        data=DataParameters.model_validate({"columns": dict(columns or {})}),
        column_classification=ColumnClassificationParameters(use_llm=use_llm),
        replace_pii=replace_pii,
        **kwargs,
    )


def _email_replacement_config(**kwargs: Any) -> SafeSynthesizerParameters:
    return _config({"email": {"entity_type": "email"}}, **kwargs)


def _email_plan() -> PiiReplacementPlan:
    return PiiReplacementPlan(columns_to_replace=[PiiColumnPlan(column_name="email", entity_type=EntityType.EMAIL)])


def _rules_only(real_resolve_columns: Any, *, used_llm: bool | None = None):
    """Return a stand-in for ``resolve_columns`` that runs it with rules only, optionally reporting LLM use."""

    def resolve(*args: Any, **kwargs: Any) -> planning.ResolvedColumns:
        resolved = real_resolve_columns(*args, **{**kwargs, "use_llm": False})
        return resolved if used_llm is None else dataclasses.replace(resolved, used_llm=used_llm)

    return resolve


def test_plan_columns_resolves_the_full_input_without_pipeline_stages(tmp_path: Path) -> None:
    dataframe = pd.DataFrame({"row_id": range(100), "email": [f"person-{i}@example.com" for i in range(100)]})
    nss = SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path).with_data_source(dataframe)

    with (
        patch(_RESOLVE_COLUMNS, wraps=planning.resolve_columns) as resolve_columns,
        patch.object(nss, "process_data") as process_data,
        patch.object(nss, "train") as train,
        patch.object(nss, "generate") as generate,
        patch.object(nss, "evaluate") as evaluate,
    ):
        settings = nss.plan_columns()

    # Planning sees the input as typed at load: the same values, with numbers in nullable dtypes.
    pd.testing.assert_frame_equal(resolve_columns.call_args.args[0], dataframe.astype({"row_id": "Int64"}))
    assert resolve_columns.call_args.kwargs == {"use_llm": None, "inference": None}
    assert list(settings) == ["row_id", "email"]
    assert (settings["email"].entity_type, settings["email"].replace) == (EntityType.EMAIL, True)
    process_data.assert_not_called()
    train.assert_not_called()
    generate.assert_not_called()
    evaluate.assert_not_called()


def test_plan_columns_writes_concrete_column_settings_and_a_config_naming_them(tmp_path: Path) -> None:
    dataframe = pd.DataFrame(
        {"email": [f"person-{i}@example.com" for i in range(20)], "sex": ["F", "M"] * 10, "age": range(20, 40)}
    )
    output_path = tmp_path / "review" / "safe-synthesizer-config.yaml"

    settings = (
        SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path / "artifacts")
        .with_data_source(dataframe)
        .plan_columns(output_path=output_path)
    )

    settings_path = output_path.parent / "column_settings.yaml"
    assert settings_path.read_text().startswith("# Column settings for this dataset")
    written = yaml.safe_load(settings_path.read_text())
    assert list(written) == ["email", "sex", "age"]
    for name, fields in written.items():
        assert list(fields) == list(SETTING_FIELDS)
        # Only a replaced column's allowed values stay auto: real values must not set them.
        auto = {field for field, value in fields.items() if value == AUTO_STR}
        assert auto == (set(ALLOWED_VALUE_FIELDS) if fields["replace"] else set()), name
    assert written["sex"]["enum_values"] == ["F", "M"]
    assert (written["age"]["min_value"], written["age"]["max_value"]) == (20, 39)

    config_text = output_path.read_text()
    assert config_text.startswith("schema_version: 4\n")
    assert yaml.safe_load(config_text)["data"]["columns"] == "column_settings.yaml"
    reloaded = SafeSynthesizerParameters.from_yaml(output_path)
    assert reloaded.data.columns == settings


def test_rerunning_a_planned_config_starts_no_llm(tmp_path: Path) -> None:
    dataframe = pd.DataFrame({"email": [f"person-{i}@example.com" for i in range(20)], "sex": ["F", "M"] * 10})
    output_path = tmp_path / "plan" / "safe-synthesizer-config.yaml"
    first = (
        SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path / "first")
        .with_data_source(dataframe)
        .plan_columns(output_path=output_path)
    )
    saved = SafeSynthesizerParameters.from_yaml(output_path)
    # The rerun leaves LLM classification on, but every column's settings are already in the file.
    saved = saved.model_copy(update={"column_classification": ColumnClassificationParameters(use_llm=True)})
    nss = SafeSynthesizer(config=saved, save_path=tmp_path / "rerun").with_data_source(dataframe)

    with (
        patch(_PLANNING_INFERENCE, side_effect=AssertionError("the rerun started the LLM")) as planning_inference,
        patch.object(planning.LLMPlanEnhancer, "classify_and_plan") as classify,
    ):
        rerun = nss.plan_columns()

    planning_inference.assert_not_called()
    classify.assert_not_called()
    assert rerun == first
    assert nss._pii_plan_source == "provided"


def test_a_reviewed_settings_file_passed_to_with_data_is_used_without_the_llm(tmp_path: Path) -> None:
    dataframe = pd.DataFrame({"email": [f"person-{i}@example.com" for i in range(20)], "sex": ["F", "M"] * 10})
    output_path = tmp_path / "plan" / "safe-synthesizer-config.yaml"
    nss = SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path / "run").with_data_source(dataframe)
    nss.plan_columns(output_path=output_path)
    settings_path = output_path.parent / "column_settings.yaml"
    reviewed = yaml.safe_load(settings_path.read_text())
    reviewed["email"]["replace"] = False
    settings_path.write_text(yaml.safe_dump(reviewed))

    # LLM classification is on, but the reviewed file sets every column's entity type.
    nss = nss.with_column_classification(use_llm=True).with_data(columns=str(settings_path))
    with (
        patch(_PLANNING_INFERENCE, side_effect=AssertionError("the reviewed settings started the LLM")),
        patch.object(planning.LLMPlanEnhancer, "classify_and_plan") as classify,
    ):
        settings = nss.plan_columns()

    classify.assert_not_called()
    assert (settings["email"].entity_type, settings["email"].replace) == (EntityType.EMAIL, False)


def test_with_data_columns_after_planning_changes_only_the_fields_it_sets(tmp_path: Path) -> None:
    dataframe = pd.DataFrame({"email": [f"person-{i}@example.com" for i in range(20)], "age": range(20, 40)})
    nss = SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path).with_data_source(dataframe)
    first = nss.plan_columns()

    second = nss.with_data(columns={"age": {"evaluate_quality": False}}).plan_columns()

    assert second["email"] == first["email"]
    assert second["age"].evaluate_quality is False
    assert second["age"].model_copy(update={"evaluate_quality": first["age"].evaluate_quality}) == first["age"]


def test_changing_only_the_value_type_after_planning_infers_the_columns_bounds_again(tmp_path: Path) -> None:
    dataframe = pd.DataFrame({"code": [str(1000 + i) for i in range(20)], "age": range(20, 40)})
    nss = SafeSynthesizer(config=_config({"code": {"value_type": "text"}}), save_path=tmp_path)
    first = nss.with_data_source(dataframe).plan_columns()
    assert (first["code"].value_type, first["code"].max_str_length) == (ValueType.TEXT, 6)

    # The planned text lengths would bound an integer column; the merge sets them back to auto.
    second = nss.with_data(columns={"code": {"value_type": "integer"}}).plan_columns()

    assert second["code"].value_type == ValueType.INTEGER
    assert (second["code"].min_str_length, second["code"].max_str_length) == (None, None)
    assert (second["code"].min_value, second["code"].max_value) == (1000, 1019)
    assert second["code"].entity_type == first["code"].entity_type


def test_plan_columns_rejects_an_output_path_named_like_the_column_settings_file(tmp_path: Path) -> None:
    nss = SafeSynthesizer(config=_config(), save_path=tmp_path).with_data_source(
        pd.DataFrame({"email": ["a@example.com"]})
    )

    with pytest.raises(ParameterError, match="output_path cannot be named column_settings.yaml"):
        nss.plan_columns(output_path=tmp_path / "column_settings.yaml")


def test_plan_columns_with_replacement_off_keeps_replace_as_written(tmp_path: Path) -> None:
    dataframe = pd.DataFrame(
        {"email": [f"person-{i}@example.com" for i in range(20)], "doctor": ["Dr. Lee", "Dr. Chan"] * 10}
    )
    columns = {"email": {"entity_type": "email"}, "doctor": {"entity_type": "full_name", "replace": False}}

    with patch("nemo_safe_synthesizer.sdk.library_builder.logger") as logger:
        off = (
            SafeSynthesizer(config=_config(columns, replace_pii=None), save_path=tmp_path / "off")
            .with_data_source(dataframe)
            .plan_columns()
        )
    on = SafeSynthesizer(config=_config(columns), save_path=tmp_path / "on").with_data_source(dataframe).plan_columns()

    logged = [call.args[0] for call in logger.user.info.call_args_list]
    assert logged.count(_REPLACE_PII_NULL_LINE) == 1
    # replace keeps its value, so the flags that read it come out as with replacement on.
    assert (off["email"].replace, off["doctor"].replace) == (True, False)
    for name in columns:
        assert (off[name].categorical, off[name].evaluate_quality) == (on[name].categorical, on[name].evaluate_quality)
    # No run chose the dependencies or the value mapping, so a later run that replaces does.
    assert (off["email"].depends_on, off["email"].sampler_values) == ("auto", "auto")
    assert off["doctor"].depends_on == []


def test_replace_pii_resolves_and_writes_the_complete_input(tmp_path: Path) -> None:
    dataframe = pd.DataFrame({"email": ["ada@example.com", "grace@example.com"]})
    data_output = tmp_path / "output" / "pii_replaced.csv"
    config_output = tmp_path / "output" / "safe-synthesizer-config.yaml"
    nss = SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path / "artifacts").with_data_source(
        dataframe
    )

    result = nss.replace_pii(data_output, config_output_path=config_output)

    assert result.replacement_plan == _email_plan()
    assert result.transformed_df["email"].tolist() != dataframe["email"].tolist()
    assert result.transformed_df["email"].str.contains("@").all()
    pd.testing.assert_frame_equal(pd.read_csv(data_output), result.transformed_df)
    saved = SafeSynthesizerParameters.from_yaml(config_output)
    assert saved.replace_pii == result.resolved_config
    assert saved.replace_pii is not None and saved.replace_pii.seed is not None
    assert saved.data.columns["email"].replace is True
    assert nss._column_statistics == result.column_statistics
    assert nss._pii_replacer_time == result.replacement_time_seconds


def test_replace_pii_writes_unchanged_columns_as_in_the_source_csv(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    source.write_text("email,zip,count,note\nada@example.com,02054,7,N/A\n,10001,,None\n")
    data_output = tmp_path / "pii_replaced.csv"
    nss = SafeSynthesizer(
        config=_email_replacement_config(),
        save_path=tmp_path / "artifacts",
    ).with_data_source(str(source))

    result = nss.replace_pii(data_output)

    written = pd.read_csv(data_output, dtype=str, na_filter=False)
    assert written["email"].tolist() == [result.transformed_df.loc[0, "email"], ""]
    assert written["email"][0] != "ada@example.com"
    assert written.drop(columns="email").to_dict("list") == {
        "zip": ["02054", "10001"],
        "count": ["7", ""],
        "note": ["N/A", "None"],
    }


def test_replace_pii_takes_unchanged_cells_from_the_bytes_it_replaced(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    source.write_text("email,zip\nada@example.com,02054\n")
    nss = SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path / "artifacts").with_data_source(
        str(source)
    )
    original_replace = TabularPiiReplacer.replace

    def replace_then_change_the_file(replacer: TabularPiiReplacer, dataframe: pd.DataFrame) -> TransformResult:
        source.write_text("email,zip\nother@example.com,99999\nmore@example.com,11111\n")
        return original_replace(replacer, dataframe)

    with patch.object(TabularPiiReplacer, "replace", replace_then_change_the_file):
        nss.replace_pii(tmp_path / "pii_replaced.csv")

    written = pd.read_csv(tmp_path / "pii_replaced.csv", dtype=str, na_filter=False)
    assert written["zip"].tolist() == ["02054"]


def test_replace_pii_accepts_a_csv_source(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    source.write_text("email;zip\nada@example.com;02054\n")
    nss = SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path / "artifacts").with_data_source(
        CsvSource.load(str(source), {"sep": ";"})
    )

    result = nss.replace_pii(tmp_path / "pii_replaced.csv")

    written = pd.read_csv(tmp_path / "pii_replaced.csv", dtype=str, na_filter=False)
    # The CSV is read as text, so the ZIP code keeps its leading zero in both forms.
    assert result.transformed_df["zip"].tolist() == ["02054"]
    assert written["zip"].tolist() == ["02054"]


def test_replace_pii_keeps_unchanged_columns_of_a_headerless_csv(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    source.write_text("ada@example.com,02054,N/A\n")
    config = _config({"0": {"entity_type": "email"}})
    nss = SafeSynthesizer(config=config, save_path=tmp_path / "artifacts").with_data_source(
        CsvSource.load(str(source), {"header": None})
    )

    nss.replace_pii(tmp_path / "pii_replaced.csv")

    written = pd.read_csv(tmp_path / "pii_replaced.csv", dtype=str, na_filter=False)
    assert written["0"].tolist() != ["ada@example.com"]
    assert written["1"].tolist() == ["02054"]
    assert written["2"].tolist() == ["N/A"]


@pytest.mark.filterwarnings("ignore:Support for nested sequences for 'parse_dates':FutureWarning")
def test_replace_pii_keeps_dates_combined_from_csv_columns(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    source.write_text("email,date,time,zip\nada@example.com,2024-01-02,03:04,02054\n")
    nss = SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path / "artifacts").with_data_source(
        CsvSource.load(str(source), {"parse_dates": {"timestamp": ["date", "time"]}})
    )

    nss.replace_pii(tmp_path / "pii_replaced.csv")

    written = pd.read_csv(tmp_path / "pii_replaced.csv", dtype=str, na_filter=False)
    assert written.columns.tolist() == ["timestamp", "email", "zip"]
    assert written["timestamp"].tolist() == ["2024-01-02 03:04:00"]
    # parse_dates makes pandas type the whole file, so the ZIP code is read as a number.
    assert written["zip"].tolist() == ["2054"]


def test_replace_pii_writes_parquet_output_with_its_column_types(tmp_path: Path) -> None:
    source = tmp_path / "input.parquet"
    pd.DataFrame(
        {
            "email": ["ada@example.com", "grace@example.com"],
            "zip": ["02054", "10001"],
            "visits": pd.array([3, None], dtype="Int64"),
        }
    ).to_parquet(source)
    output = tmp_path / "pii_replaced.parquet"
    nss = SafeSynthesizer(
        config=_email_replacement_config(),
        save_path=tmp_path / "artifacts",
    ).with_data_source(str(source))

    result = nss.replace_pii(output)

    written = pd.read_parquet(output)
    pd.testing.assert_frame_equal(written, result.transformed_df.reset_index(drop=True), check_dtype=False)
    assert written["zip"].tolist() == ["02054", "10001"]
    assert str(written["visits"].dtype) == "Int64"
    assert not set(written["email"]) & {"ada@example.com", "grace@example.com"}


def test_replace_pii_returns_untouched_dataframe_columns_as_given(tmp_path: Path) -> None:
    dataframe = pd.DataFrame(
        {
            "email": ["ada@example.com", "grace@example.com"],
            "code": ["0", "1"],
            "price": ["12.50", "3.5"],
            "seen": pd.to_datetime(["2024-01-01 09:00", "2024-01-02 10:00"]).tz_localize("America/New_York"),
        }
    )
    output = tmp_path / "pii_replaced.parquet"
    nss = SafeSynthesizer(
        config=_email_replacement_config(),
        save_path=tmp_path / "artifacts",
    ).with_data_source(dataframe)

    result = nss.replace_pii(output)

    for frame in (result.transformed_df, pd.read_parquet(output)):
        assert frame["code"].tolist() == ["0", "1"]
        assert frame["price"].tolist() == ["12.50", "3.5"]
        pd.testing.assert_series_equal(frame["seen"], dataframe["seen"])


def test_inference_passed_to_the_sdk_reaches_planning_and_stays_out_of_saved_config(tmp_path: Path) -> None:
    dataframe = pd.DataFrame({"email": [f"person-{i}@example.com" for i in range(10)]})
    inference = InferenceEnvironment(
        endpoint="https://gateway.example/v1",
        model_id="gateway-model",
        api_key="code-key",  # pragma: allowlist secret
    )
    nss = SafeSynthesizer(
        config=_email_replacement_config(use_llm=True), save_path=tmp_path, inference=inference
    ).with_data_source(dataframe)
    config_path = tmp_path / "config.yaml"

    with patch(_RESOLVE_COLUMNS, side_effect=_rules_only(planning.resolve_columns)) as resolve_columns:
        nss.plan_columns(output_path=config_path)

    assert resolve_columns.call_args.kwargs["inference"] is inference
    assert config_path.is_file()
    saved = "".join(path.read_text() for path in tmp_path.iterdir() if path.is_file())
    assert nss._nss_config is not None
    dumped = nss._nss_config.model_dump_json()
    for text in (saved, dumped):
        assert "gateway" not in text
        assert "code-key" not in text


def test_process_data_preflight_receives_the_inference_passed_to_the_sdk(tmp_path: Path) -> None:
    dataframe = pd.DataFrame({"email": [f"person-{i}@example.com" for i in range(200)]})
    inference = InferenceEnvironment(endpoint="https://gateway.example/v1", model_id="gateway-model")
    nss = SafeSynthesizer(
        config=_email_replacement_config(use_llm=True), save_path=tmp_path, inference=inference
    ).with_data_source(dataframe)

    with (
        patch("nemo_safe_synthesizer.preflight.run_preflight", side_effect=RuntimeError("stop")) as run_preflight,
        pytest.raises(RuntimeError, match="stop"),
    ):
        nss.process_data(check_only=True)

    assert run_preflight.call_args.kwargs["inference"] is inference


def test_replace_pii_emits_completed_telemetry_with_sampler_backend(
    tmp_path: Path, fixture_no_telemetry_network: list[NSSTrainingAndGenerationEvent]
) -> None:
    dataframe = pd.DataFrame({"email": ["ada@example.com", "grace@example.com"]})
    nss = SafeSynthesizer(
        config=_email_replacement_config(emit_telemetry=True),
        save_path=tmp_path / "artifacts",
    ).with_data_source(dataframe)

    nss.replace_pii()

    assert len(fixture_no_telemetry_network) == 1
    event = fixture_no_telemetry_network[0]
    assert event.task == "replace_pii"
    assert event.task_status == TaskStatusEnum.COMPLETED
    assert event.replace_pii_enabled is True
    assert event.pii_sampler_backend == "faker"
    assert event.pii_plan_source == "provided"
    assert event.pii_replaced_columns_bucket == "1-5"
    assert event.pii_locale == "en_US"
    assert event.failed_stage == "none"
    assert event.job_duration_sec >= 0.0


def test_replace_pii_emits_error_telemetry_when_pii_is_disabled(
    tmp_path: Path, fixture_no_telemetry_network: list[NSSTrainingAndGenerationEvent]
) -> None:
    nss = SafeSynthesizer(
        config=_config(replace_pii=None, use_llm=True, emit_telemetry=True),
        save_path=tmp_path,
    ).with_data_source(pd.DataFrame({"email": ["a@example.com"]}))

    # Replacement is off, so the run stops before planning would start the classification LLM.
    with patch(_RESOLVE_COLUMNS) as resolve_columns, pytest.raises(ParameterError, match="PII replacement is disabled"):
        nss.replace_pii()

    resolve_columns.assert_not_called()

    assert [(e.task, e.task_status, e.pii_sampler_backend, e.failed_stage) for e in fixture_no_telemetry_network] == [
        ("replace_pii", TaskStatusEnum.ERROR, "undefined", "pii_planning")
    ]


def test_replace_pii_reports_the_replacement_stage_when_replacement_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fixture_no_telemetry_network: list[NSSTrainingAndGenerationEvent],
) -> None:
    nss = SafeSynthesizer(
        config=_email_replacement_config(emit_telemetry=True),
        save_path=tmp_path,
    ).with_data_source(pd.DataFrame({"email": ["ada@example.com", "grace@example.com"]}))

    def failing_replace(self, dataframe, **kwargs):
        raise RuntimeError("replacement failed")

    monkeypatch.setattr("nemo_safe_synthesizer.pii_replacer.TabularPiiReplacer.replace", failing_replace)

    with pytest.raises(RuntimeError, match="replacement failed"):
        nss.replace_pii()

    assert [(e.task_status, e.failed_stage) for e in fixture_no_telemetry_network] == [
        (TaskStatusEnum.ERROR, "pii_replacement")
    ]


def test_plan_columns_does_not_emit_telemetry(
    tmp_path: Path, fixture_no_telemetry_network: list[NSSTrainingAndGenerationEvent]
) -> None:
    nss = SafeSynthesizer(config=_email_replacement_config(emit_telemetry=True), save_path=tmp_path).with_data_source(
        pd.DataFrame({"email": ["a@example.com", "b@example.com"]})
    )

    nss.plan_columns()

    assert fixture_no_telemetry_network == []


def test_plan_columns_records_that_llm_classification_ran(tmp_path: Path) -> None:
    dataframe = pd.DataFrame({"email": ["ada@example.com", "grace@example.com"]})
    nss = SafeSynthesizer(
        config=_email_replacement_config(use_llm=True, emit_telemetry=True), save_path=tmp_path
    ).with_data_source(dataframe)

    with patch(_RESOLVE_COLUMNS, side_effect=_rules_only(planning.resolve_columns, used_llm=True)):
        nss.plan_columns()

    event = _build_telemetry_event(nss, TaskStatusEnum.COMPLETED)
    assert event.pii_plan_source == "auto_discovery"
    assert event.pii_replaced_columns_bucket == "1-5"


def test_process_data_keeps_the_plan_source_when_data_is_already_processed(tmp_path: Path) -> None:
    # run() calls process_data() again after a caller already did; the planning that ran the first time still counts.
    nss = SafeSynthesizer(config=_email_replacement_config(emit_telemetry=True), save_path=tmp_path).with_data_source(
        pd.DataFrame({"email": ["ada@example.com", "grace@example.com"]})
    )
    nss._pii_plan_source = "auto_discovery"
    nss._data_processed = True

    nss.process_data()

    assert nss._pii_plan_source == "auto_discovery"


def test_replace_pii_does_not_report_results_from_an_earlier_run(
    tmp_path: Path, fixture_no_telemetry_network: list[NSSTrainingAndGenerationEvent]
) -> None:
    nss = SafeSynthesizer(
        config=_email_replacement_config(emit_telemetry=True),
        save_path=tmp_path,
    ).with_data_source(pd.DataFrame({"email": ["ada@example.com", "grace@example.com"]}))
    nss.results = MagicMock()
    nss.results.summary.num_valid_records = 100
    nss.results.summary.synthetic_data_quality_score = 8.5
    nss.results.summary.data_privacy_score = 9.0

    nss.replace_pii()

    assert [
        (e.num_records_generated, e.synthetic_quality_score, e.data_privacy_score) for e in fixture_no_telemetry_network
    ] == [(-1, -1.0, -1.0)]


def test_plan_columns_reports_planning_when_the_frame_is_already_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # replace_pii() calls plan_columns() after the frame may be loaded, so a failure there is a planning failure.
    nss = SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path).with_data_source(
        pd.DataFrame({"email": ["ada@example.com"]})
    )

    def failing_resolve(self):
        raise ParameterError("bad planning settings")

    monkeypatch.setattr(SafeSynthesizer, "resolve", failing_resolve)

    with pytest.raises(ParameterError, match="bad planning settings"):
        nss.plan_columns()

    assert nss._stage == RunStageEnum.PII_PLANNING


def test_plan_columns_reports_data_loading_when_the_source_is_not_loaded(tmp_path: Path) -> None:
    nss = SafeSynthesizer(config=_config(), save_path=tmp_path).with_data_source(str(tmp_path / "missing.csv"))

    with pytest.raises(FileNotFoundError):
        nss.plan_columns()

    assert nss._stage == RunStageEnum.DATA_LOADING


def test_replace_pii_writes_csv_for_a_replaced_integer_column_with_blanks(tmp_path: Path) -> None:
    source = tmp_path / "input.csv"
    source.write_text("account,email\n100000001,ada@example.com\n,grace@example.com\n100000003,lin@example.com\n")
    config = _config({"account": {"entity_type": "unique_identifier"}})
    nss = SafeSynthesizer(config=config, save_path=tmp_path / "artifacts").with_data_source(str(source))

    nss.replace_pii(tmp_path / "pii_replaced.csv")

    written = pd.read_csv(tmp_path / "pii_replaced.csv", dtype=str, na_filter=False)
    assert written["account"][1] == ""
    assert written["email"].tolist() == ["ada@example.com", "grace@example.com", "lin@example.com"]


def test_replace_pii_keeps_untouched_far_future_dates(tmp_path: Path) -> None:
    # A 9999-12-31 "no end date" fits microsecond datetimes but not pandas' nanosecond ones.
    source = tmp_path / "input.parquet"
    frame = pd.DataFrame(
        {
            "email": ["ada@example.com", "grace@example.com"],
            "valid_to": pd.Series([datetime(9999, 12, 31), datetime(2024, 1, 2)]).astype("datetime64[us]"),
        }
    )
    frame.to_parquet(source)
    nss = SafeSynthesizer(config=_email_replacement_config(), save_path=tmp_path / "artifacts").with_data_source(
        str(source)
    )

    result = nss.replace_pii(tmp_path / "pii_replaced.parquet")

    for written in (result.transformed_df, pd.read_parquet(tmp_path / "pii_replaced.parquet")):
        assert written["valid_to"].tolist() == frame["valid_to"].tolist()
