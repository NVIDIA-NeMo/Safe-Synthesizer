# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
import yaml

from nemo_safe_synthesizer.config.columns import SETTING_FIELDS, ColumnSettings
from nemo_safe_synthesizer.config.data import DataParameters
from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.pii_replacer.planning import save_column_settings, save_config


def _resolved(**overrides: object) -> ColumnSettings:
    """Return concrete settings for a kept, categorical text column, with ``overrides`` applied."""
    values: dict[str, object] = {
        "value_type": "text",
        "entity_type": "gender",
        "pattern": None,
        "categorical": True,
        "replace": False,
        "evaluate_quality": True,
        "depends_on": [],
        "sampler_values": {"F": ["female"]},
        "enum_values": ["F", "M", None],
        "min_value": None,
        "max_value": None,
        "min_str_length": None,
        "max_str_length": None,
    }
    return ColumnSettings.model_validate({**values, **overrides})


def _replaced_name() -> ColumnSettings:
    """Return a replaced name column whose allowed values are still ``auto``, as ``--plan-only`` writes it."""
    return ColumnSettings.model_validate(
        {
            "value_type": "text",
            "entity_type": "full_name",
            "pattern": "{First} {Last}",
            "categorical": False,
            "replace": True,
            "evaluate_quality": False,
            "depends_on": ["sex"],
            "sampler_values": {},
        }
    )


def _reloaded(path: Path) -> dict[str, ColumnSettings]:
    return DataParameters.model_validate({"columns": str(path)}).columns


@pytest.mark.unit
class TestColumnSettingsFile:
    def test_save_then_load_round_trip_writes_every_field_in_order(self, tmp_path: Path) -> None:
        settings = {"sex": _resolved(), "Full Name": _replaced_name()}

        path = save_column_settings(settings, tmp_path / "nested" / "column_settings.yaml")

        assert path == tmp_path / "nested" / "column_settings.yaml"
        document = yaml.safe_load(path.read_text())
        assert list(document) == ["sex", "Full Name"]
        assert list(document["sex"]) == list(SETTING_FIELDS)
        assert document["Full Name"]["enum_values"] == "auto"
        assert _reloaded(path) == settings

    def test_header_warns_that_the_file_holds_data_values(self, tmp_path: Path) -> None:
        text = save_column_settings({"sex": _resolved()}, tmp_path / "column_settings.yaml").read_text()

        assert text.startswith("# Column settings for this dataset")
        assert "Keep this file as private as the data itself." in text
        assert "/user-guide/configuration/#per-column-settings" in text

    def test_only_columns_with_auto_allowed_values_get_the_comment(self, tmp_path: Path) -> None:
        text = save_column_settings(
            {"sex": _resolved(), "Full Name": _replaced_name()}, tmp_path / "column_settings.yaml"
        ).read_text()

        lines = text.splitlines()
        name_line = lines.index("Full Name:")
        assert lines[name_line - 1].startswith("# ") and "measured when the data is replaced" in lines[name_line - 1]
        assert not lines[lines.index("sex:") - 1].startswith("# Allowed values")

    def test_empty_settings_load_back_empty(self, tmp_path: Path) -> None:
        path = save_column_settings({}, tmp_path / "column_settings.yaml")

        assert _reloaded(path) == {}


@pytest.mark.unit
class TestSaveConfig:
    def test_saved_config_names_the_settings_file_beside_it(self, tmp_path: Path) -> None:
        config = SafeSynthesizerParameters.model_validate({"data": {"columns": {"sex": _resolved()}}})
        run_dir = tmp_path / "run"

        config_path = save_config(
            config, run_dir / "config.yaml", column_settings_path=run_dir / "column_settings.yaml"
        )

        document = yaml.safe_load(config_path.read_text())
        assert document["data"]["columns"] == "column_settings.yaml"
        assert SafeSynthesizerParameters.from_yaml(config_path).data.columns == config.data.columns

    def test_saved_config_names_a_settings_file_elsewhere_by_its_absolute_path(self, tmp_path: Path) -> None:
        config = SafeSynthesizerParameters.model_validate({"data": {"columns": {"sex": _resolved()}}})
        settings_path = tmp_path / "settings" / "column_settings.yaml"

        config_path = save_config(config, tmp_path / "run" / "config.yaml", column_settings_path=settings_path)

        assert yaml.safe_load(config_path.read_text())["data"]["columns"] == settings_path.as_posix()
        assert SafeSynthesizerParameters.from_yaml(config_path).data.columns == config.data.columns

    def test_without_a_settings_path_the_columns_are_written_inline(self, tmp_path: Path) -> None:
        config = SafeSynthesizerParameters.model_validate({"data": {"columns": {"sex": _resolved()}}})

        config_path = save_config(config, tmp_path / "config.yaml")

        assert list(yaml.safe_load(config_path.read_text())["data"]["columns"]["sex"]) == list(SETTING_FIELDS)
        assert SafeSynthesizerParameters.from_yaml(config_path).data.columns == config.data.columns

    def test_saved_config_starts_with_its_schema_version(self, tmp_path: Path) -> None:
        text = save_config(SafeSynthesizerParameters(), tmp_path / "config.yaml").read_text()

        assert text.startswith("schema_version: 4\n")

    def test_relative_personas_path_survives_saving_the_config_elsewhere(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "configs").mkdir()
        (tmp_path / "configs" / "config.yaml").write_text(
            "replace_pii:\n  sampler:\n    nemotron_personas_path: personas\n"
        )
        monkeypatch.chdir(tmp_path)
        config = SafeSynthesizerParameters.from_yaml(Path("configs") / "config.yaml")
        run_dir = tmp_path / "runs" / "example"

        config_path = save_config(
            config, run_dir / "config.yaml", column_settings_path=run_dir / "column_settings.yaml"
        )

        reloaded = SafeSynthesizerParameters.from_yaml(config_path).replace_pii
        assert reloaded is not None
        assert reloaded.sampler.resolved_nemotron_personas_path() == tmp_path / "configs" / "personas"
