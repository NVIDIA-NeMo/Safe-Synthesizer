# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Save resolved column settings and configurations with comments for review."""

from __future__ import annotations

import json
import textwrap
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

from ...config.columns import ALLOWED_VALUE_FIELDS, SETTING_FIELDS
from ...config.types import AUTO_STR

if TYPE_CHECKING:
    from ...config.columns import ColumnSettings
    from ...config.parameters import SafeSynthesizerParameters

__all__ = ["save_column_settings", "save_config"]

# The published configuration guide, linked from the column settings file header.
_SETTINGS_DOCS_URL = (
    "https://nvidia-nemo.github.io/Safe-Synthesizer/latest/user-guide/configuration/#per-column-settings"
)
_COMMENT_WIDTH = 100
_HEADER = f"""\
# Column settings for this dataset, as Safe Synthesizer resolved them. Every field holds a value, so a run
# that reads this file infers nothing and starts no LLM. Edit a field to change how a column is treated:
# for example, set replace: false to keep a column's real values. A column with a PII entity type and
# replace: false gets a preflight warning.
#
# The allowed values (enum_values, min_value, max_value, and the string lengths) and sampler_values hold
# values from the data. Keep this file as private as the data itself.
#
# Settings: {_SETTINGS_DOCS_URL}
"""
_AUTO_ALLOWED_VALUES_COMMENT = (
    "Allowed values stay auto on a replaced column: only the fake values replacement writes may set "
    "them, and they are measured when the data is replaced."
)


def save_column_settings(settings: Mapping[str, ColumnSettings], path: str | Path) -> Path:
    """Write resolved column settings as YAML, one entry per column with every field in a fixed order.

    The file starts with a header for a person reviewing it. A column whose allowed values are still
    ``auto``, such as a replaced column after ``--plan-only``, gets a comment saying why.

    Args:
        settings: Settings by column name, as ``data.columns`` holds them.
        path: Destination YAML file; parent directories are created.

    Returns:
        The path written.
    """
    settings_path = Path(path)
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    chunks: list[str] = []
    for name, column in settings.items():
        if any(getattr(column, field) == AUTO_STR for field in ALLOWED_VALUE_FIELDS):
            chunks.extend(f"# {line}" for line in textwrap.wrap(_AUTO_ALLOWED_VALUES_COMMENT, _COMMENT_WIDTH - 2))
        chunks.append(yaml.safe_dump({name: _settings_document(column)}, sort_keys=False, allow_unicode=True).rstrip())
    settings_path.write_text(_HEADER + "\n" + ("\n".join(chunks) if chunks else "{}") + "\n")
    return settings_path


def save_config(
    config: SafeSynthesizerParameters,
    path: str | Path,
    *,
    column_settings_path: str | Path | None = None,
) -> Path:
    """Save a complete NSS configuration, with ``schema_version`` first.

    With ``column_settings_path``, ``data.columns`` is written to that file by
    ``save_column_settings``, and the configuration names it by a path relative to the
    configuration's directory when the file is inside it, or by its absolute path otherwise,
    so loading the configuration reads the file back. Otherwise ``data.columns`` is written inline.

    Args:
        config: Configuration to save.
        path: Destination YAML file; parent directories are created.
        column_settings_path: Separate file for ``data.columns``.

    Returns:
        The path written.
    """
    config_path = Path(path)
    config_path.parent.mkdir(parents=True, exist_ok=True)
    document = json.loads(config.model_dump_json(exclude_unset=False))
    if column_settings_path is not None:
        written = save_column_settings(config.data.columns, column_settings_path)
        document["data"]["columns"] = _path_from(config_path.parent, written)
    else:
        document["data"]["columns"] = {name: _settings_document(column) for name, column in config.data.columns.items()}
    config_path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True))
    return config_path


def _settings_document(column: ColumnSettings) -> dict[str, object]:
    """Return one column's settings as YAML data, every field in ``SETTING_FIELDS`` order."""
    values = column.model_dump(mode="json")
    return {name: values[name] for name in SETTING_FIELDS}


def _path_from(directory: Path, path: Path) -> str:
    """Return ``path`` relative to ``directory`` when it is inside it, else absolute, in POSIX form."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(directory.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()
