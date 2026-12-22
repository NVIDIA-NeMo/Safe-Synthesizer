# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys
from collections.abc import Mapping

import pandas as pd
import pytest
from pydantic import ValidationError

from nemo_safe_synthesizer.config import (
    DataParameters,
    DifferentialPrivacyHyperparams,
    EvaluationParameters,
    GenerateParameters,
    PreflightParameters,
    SafeSynthesizerParameters,
    TrainingHyperparams,
)
from nemo_safe_synthesizer.configurator.parameters import Parameters
from nemo_safe_synthesizer.data_processing.csv_source import CsvSource
from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.sdk.config_builder import ConfigBuilder


@pytest.mark.parametrize("as_mapping", [False, True], ids=["typed", "mapping"])
@pytest.mark.parametrize(
    ("method_name", "model_type", "values", "field", "expected"),
    [
        pytest.param("with_data", DataParameters, {"holdout": 0.2}, "holdout", 0.2, id="data"),
        pytest.param("with_train", TrainingHyperparams, {"batch_size": 4}, "batch_size", 4, id="train"),
        pytest.param("with_generate", GenerateParameters, {"num_records": 12}, "num_records", 12, id="generate"),
        pytest.param(
            "with_data",
            DataParameters,
            {"is_timeseries": True, "timestamp_interval_seconds": 60},
            "is_timeseries",
            True,
            id="time-series",
        ),
        pytest.param(
            "with_differential_privacy",
            DifferentialPrivacyHyperparams,
            {"epsilon": 3.0},
            "epsilon",
            3.0,
            id="privacy",
        ),
        pytest.param(
            "with_evaluate", EvaluationParameters, {"mia_enabled": False}, "mia_enabled", False, id="evaluate"
        ),
    ],
)
def test_builder_methods_accept_typed_and_mapping_sources(
    as_mapping: bool,
    method_name: str,
    model_type: type[Parameters],
    values: dict[str, object],
    field: str,
    expected: object,
):
    source: Parameters | Mapping[str, object] = values if as_mapping else model_type.model_validate(values)

    builder = getattr(ConfigBuilder(), method_name)(config=source)
    section_name = {
        "with_data": "_data_config",
        "with_train": "_training_config",
        "with_generate": "_generation_config",
        "with_differential_privacy": "_privacy_config",
        "with_evaluate": "_evaluation_config",
    }[method_name]
    section = builder
    for name in section_name.split("."):
        section = getattr(section, name)

    assert getattr(section, field) == expected


def test_with_column_classification_sets_the_section():
    builder = ConfigBuilder().with_column_classification(use_llm=False, max_workers=2)
    builder.with_data_source(pd.DataFrame({"value": [1, 2]})).resolve()

    assert builder._nss_config is not None
    assert builder._nss_config.column_classification.use_llm is False
    assert builder._nss_config.column_classification.max_workers == 2


@pytest.mark.parametrize(
    "method_name",
    ["with_data", "with_train", "with_generate", "with_differential_privacy", "with_evaluate"],
)
def test_builder_methods_reject_wrong_typed_model(method_name: str):
    wrong = GenerateParameters() if method_name != "with_generate" else DataParameters()

    with pytest.raises(TypeError, match="Expected"):
        getattr(ConfigBuilder(), method_name)(config=wrong)


def test_builder_rejects_unknown_raw_mapping_keys_by_default():
    with pytest.raises(ParameterError, match="epoch"):
        ConfigBuilder().with_train({"epoch": 1})


def test_builder_ignore_policy_ignores_unknown_raw_mapping_keys():
    builder = ConfigBuilder(unknown_fields="ignore").with_train({"batch_size": 32, "epoch": 1})

    assert builder._effective_unknown_fields == "ignore"
    assert builder._training_config == TrainingHyperparams(batch_size=32)


def test_builder_resolves_and_preserves_unknown_field_policy():
    builder = ConfigBuilder(unknown_fields="ignore").with_data_source(pd.DataFrame({"value": [1]})).resolve()

    assert builder._nss_config is not None
    assert builder._nss_config.unknown_fields == "ignore"


def test_builder_constructor_policy_overrides_seed_config_for_raw_mappings():
    seed = SafeSynthesizerParameters(unknown_fields="ignore")

    with pytest.raises(ParameterError, match="epoch"):
        ConfigBuilder(seed, unknown_fields="reject").with_train({"epoch": 1})


def test_with_generate_validates_raw_config_with_kwargs():
    with pytest.raises(ValidationError, match="patience"):
        ConfigBuilder().with_generate(config={"num_records": 10}, patience=0)


def test_with_generate_validates_typed_config_with_kwargs():
    with pytest.raises(ValidationError, match="patience"):
        ConfigBuilder().with_generate(config=GenerateParameters(num_records=10), patience=0)


def test_with_generate_preserves_sparse_typed_config_fields():
    builder = ConfigBuilder().with_generate(config=GenerateParameters(num_records=10))

    assert builder._generation_config is not None
    assert builder._generation_config.model_fields_set == {"num_records"}


def test_with_generate_marks_typed_config_kwargs_as_explicit_fields():
    builder = ConfigBuilder().with_generate(config=GenerateParameters(num_records=10), patience=7)

    assert builder._generation_config is not None
    assert builder._generation_config.model_fields_set == {"num_records", "patience"}


@pytest.mark.parametrize(
    "call",
    [
        lambda: ConfigBuilder().with_generate(use_structured_generation=True),
        lambda: ConfigBuilder().with_generate(config={"use_structured_generation": True}),
    ],
    ids=["keyword", "mapping"],
)
def test_with_generate_rejects_removed_flat_structured_generation_name(call):
    with pytest.raises(ParameterError, match=r"flat structured-generation fields were removed"):
        call()


@pytest.mark.parametrize(
    ("source", "kwargs"),
    [
        (None, {"temperature": 0.8}),
        ({"temperature": 0.8}, {}),
        (GenerateParameters(temperature=0.8), {}),
    ],
    ids=["keywords", "mapping", "typed"],
)
def test_with_generate_keeps_the_rest_of_the_loaded_section(
    source: GenerateParameters | dict[str, object] | None, kwargs: dict[str, object]
):
    config = SafeSynthesizerParameters.from_config_source({"generation": {"num_records": 5000, "patience": 7}})

    builder = ConfigBuilder(config).with_generate(source, **kwargs)

    assert builder._generation_config.num_records == 5000
    assert builder._generation_config.patience == 7
    assert builder._generation_config.temperature == 0.8
    assert builder._generation_config.model_fields_set == {"num_records", "patience", "temperature"}


def test_with_replace_pii_keywords_keep_the_rest_of_the_loaded_section():
    config = SafeSynthesizerParameters.from_config_source({"replace_pii": {"sampler": {"backend": "faker"}}})

    builder = ConfigBuilder(config).with_replace_pii(seed=7)

    assert builder._replace_pii_config is not None
    assert builder._replace_pii_config.sampler.backend == "faker"
    assert builder._replace_pii_config.seed == 7


def test_with_replace_pii_keywords_after_disabling_start_from_the_defaults():
    builder = ConfigBuilder().with_replace_pii(enable=False).with_replace_pii(seed=7)

    assert builder._replace_pii_config is not None
    assert builder._replace_pii_config.seed == 7
    assert builder._replace_pii_config.sampler.backend == "nemotron-personas"


def test_with_replace_pii_can_be_disabled():
    builder = ConfigBuilder().with_replace_pii(enable=False)
    assert builder._replace_pii_config is None


def test_with_generate_captures_nested_mutation_on_sparse_typed_source():
    source = GenerateParameters()
    source.validation.group_by_fix_unordered_records = True

    builder = ConfigBuilder().with_generate(config=source)

    assert builder._generation_config.model_dump(exclude_unset=True) == {
        "validation": {"group_by_fix_unordered_records": True}
    }


def test_resolve_runs_top_level_validation_for_direct_typed_assembly():
    builder = (
        ConfigBuilder()
        .with_data_source(pd.DataFrame({"value": [1]}))
        .with_data(max_sequences_per_example=2)
        .with_differential_privacy(dp_enabled=True)
    )

    with pytest.raises(ValidationError, match="max_sequences_per_example must be 1"):
        builder.resolve()


def test_resolved_config_is_independent_of_mapping_source():
    columns = ["email"]
    source = {"mia_excluded_columns": columns}

    builder = ConfigBuilder().with_data_source(pd.DataFrame({"value": [1]})).with_evaluate(config=source).resolve()
    columns.append("phone_number")

    assert builder._nss_config is not None
    assert builder._nss_config.evaluation.mia_excluded_columns == ["email"]


def test_resolve_preserves_preflight_from_existing_config():
    config = SafeSynthesizerParameters(preflight=PreflightParameters(disabled_checks=["gpu.vram"]))

    builder = ConfigBuilder(config).with_data_source(pd.DataFrame({"value": [1]})).resolve()

    assert builder._nss_config is not None
    assert builder._nss_config.preflight.disabled_checks == ["gpu.vram"]


@pytest.mark.parametrize(
    ("file_name", "write"),
    [
        ("people.parquet", lambda df, path: df.to_parquet(path)),
        ("people.json", lambda df, path: df.to_json(path, orient="records")),
        ("people.jsonl", lambda df, path: df.to_json(path, orient="records", lines=True)),
    ],
)
def test_typed_file_paths_are_read_with_their_own_reader(tmp_path, file_name, write):
    dataframe = pd.DataFrame({"zip": ["02054", "10001"], "visits": [3, 4]})
    path = tmp_path / file_name
    write(dataframe, path)
    builder = ConfigBuilder().with_data_source(str(path))

    builder._resolve_datasource()

    assert isinstance(builder._data_source, pd.DataFrame)
    assert builder._data_source["visits"].tolist() == [3, 4]
    # JSON is read without type guessing too, so the ZIP code keeps its leading zero in every format.
    assert builder._data_source["zip"].tolist() == ["02054", "10001"]
    assert builder._data_source_csv is None


def test_parquet_paths_keep_their_stored_column_types(tmp_path):
    path = tmp_path / "people.parquet"
    pd.DataFrame({"zip": ["02054", "10001"]}).to_parquet(path)
    builder = ConfigBuilder().with_data_source(str(path))

    builder._resolve_datasource()

    assert isinstance(builder._data_source, pd.DataFrame)
    assert builder._data_source["zip"].tolist() == ["02054", "10001"]


def test_csv_paths_are_still_read_as_csv(tmp_path):
    path = tmp_path / "people.csv"
    path.write_text("zip,visits\n02054,3\n")
    builder = ConfigBuilder().with_data_source(str(path))

    builder._resolve_datasource()

    assert builder._data_source_csv is not None
    assert builder._data_source_csv.read_text()["zip"].tolist() == ["02054"]


def test_typed_file_extensions_ignore_letter_case(tmp_path):
    path = tmp_path / "people.PARQUET"
    pd.DataFrame({"zip": ["02054"]}).to_parquet(path)
    builder = ConfigBuilder().with_data_source(str(path))

    builder._resolve_datasource()

    assert isinstance(builder._data_source, pd.DataFrame)
    assert builder._data_source["zip"].tolist() == ["02054"]


def test_csv_numbers_with_a_decimal_comma_read_through_the_locale(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("price;qty\n1,5;1.000\n2,25;20\n")
    builder = ConfigBuilder().with_data_source(CsvSource.load(str(path), {"sep": ";"})).with_data(locale="de_DE")

    builder.resolve()

    assert builder._data_source is not None
    assert _converted(builder)["price"].tolist() == [1.5, 2.25]
    assert _converted(builder)["qty"].tolist() == [1000, 20]


def _converted(builder: ConfigBuilder) -> pd.DataFrame:
    """Return the builder's input as value type detection converted it."""
    assert isinstance(builder._data_source, pd.DataFrame)
    return builder._data_source


def test_with_data_columns_merges_into_the_current_settings_field_by_field():
    builder = ConfigBuilder().with_data(columns={"a": {"entity_type": "email"}, "b": {"replace": False}})

    builder.with_data(columns={"a": {"replace": True}})

    columns = builder._data_config.columns
    assert (columns["a"].entity_type, columns["a"].replace) == ("email", True)
    assert columns["b"].replace is False
    assert builder._user_column_settings == columns


def test_with_data_checks_an_edit_merged_into_the_current_settings():
    builder = ConfigBuilder().with_data(is_timeseries=True, order_training_examples_by="ts", random_state=42)

    builder.with_data(timestamp_interval_seconds=120)
    builder.with_data(order_training_examples_by="event_time")

    data = builder._data_config
    assert (data.is_timeseries, data.timestamp_interval_seconds) == (True, 120)
    assert data.order_training_examples_by == "event_time"
    assert data.group_training_examples_by is None
    assert data.random_state == 42


def test_with_data_rejects_an_edit_the_merged_settings_break():
    builder = ConfigBuilder().with_data(is_timeseries=True, order_training_examples_by="ts")

    with pytest.raises(ValidationError, match="requires group_training_examples_by"):
        builder.with_data(is_timeseries=False)


def test_a_changed_value_type_reads_the_csv_again_from_its_text(tmp_path):
    path = tmp_path / "codes.csv"
    path.write_text("code\n123\n456\n")
    builder = ConfigBuilder().with_data_source(str(path))
    builder.resolve()
    assert _converted(builder)["code"].tolist() == [123, 456]

    builder.with_data(columns={"code": {"value_type": "text"}}).resolve()

    assert _converted(builder)["code"].tolist() == ["123", "456"]


def test_a_changed_value_type_converts_the_dataframe_as_given_again():
    builder = ConfigBuilder().with_data_source(pd.DataFrame({"code": ["123", "456"]}))
    builder.with_data(columns={"code": {"value_type": "text"}}).resolve()
    assert _converted(builder)["code"].tolist() == ["123", "456"]

    builder.with_data(columns={"code": {"value_type": "integer"}}).resolve()

    assert _converted(builder)["code"].tolist() == [123, 456]


def test_a_changed_locale_reads_the_input_again_and_unchanged_settings_reuse_it():
    builder = ConfigBuilder().with_data_source(pd.DataFrame({"amount": ["1.234,5", "2,5"]}))
    builder.with_data(locale="en_US").resolve()
    assert _converted(builder)["amount"].tolist() == ["1.234,5", "2,5"]

    builder.with_data(locale="de_DE").resolve()
    converted = _converted(builder)
    builder.resolve()

    assert converted["amount"].tolist() == [1234.5, 2.5]
    assert builder._data_source is converted


def test_resolved_column_settings_survive_a_config_rebuild(tmp_path):
    from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

    dataframe = pd.DataFrame({"day": ["01/02/2024", "13/02/2024", "14/02/2024"], "value": ["1", "2", "3"]})
    builder = (
        SafeSynthesizer(save_path=tmp_path)
        .with_data_source(dataframe)
        .with_data(is_timeseries=True, order_training_examples_by="day")
        .with_column_classification(use_llm=False)
        .with_replace_pii(enable=False)
    )
    builder.plan_columns()

    # Later steps call resolve() again, which rebuilds the config from its sections.
    builder.resolve()

    assert builder._nss_config is not None
    day = builder._nss_config.data.columns["day"]
    assert (day.value_type, day.pattern) == ("datetime", "%d/%m/%Y")
    assert builder._nss_config.data.timestamp_column == "day"


def test_csv_na_filter_false_keeps_empty_cells_as_values(tmp_path):
    path = tmp_path / "notes.csv"
    path.write_text("note,n\nhello,1\n,2\n")
    builder = ConfigBuilder().with_data_source(CsvSource.load(str(path), {"na_filter": False}))

    builder._resolve_datasource()

    assert isinstance(builder._data_source, pd.DataFrame)
    assert builder._data_source["note"].tolist() == ["hello", ""]


def test_sdk_imports_without_pyarrow():
    """Pyarrow comes only with the engine extra, so the SDK and the CLI's utilities must import without it."""
    code = (
        "import sys; sys.modules['pyarrow'] = None; "
        "import nemo_safe_synthesizer.sdk.library_builder, nemo_safe_synthesizer.cli.utils"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
