# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Trajectory files for condition-prefixed time-series generation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from ..errors import ParameterError

__all__ = ["load_trajectories"]


def load_trajectories(
    path: str | Path,
    *,
    group_column: str,
    columns: Sequence[str],
) -> dict[object, list[dict[str, object]]]:
    """Read per-group condition values from a trajectory CSV.

    Args:
        path: CSV with ``group_column`` and every column in ``columns``.
        group_column: Training group column naming each generated group.
        columns: Condition columns, in trained record order.

    Returns:
        Groups in first-appearance order, each mapped to its rows' condition
        values in file order. Empty cells become ``None`` so they serialize as
        JSON ``null``, matching training records.

    Raises:
        ParameterError: If the file is missing, empty, or lacks a required column.
    """
    csv_path = Path(path)
    if not csv_path.is_file():
        raise ParameterError(f"generation.trajectory.path does not exist: {csv_path}")
    df = pd.read_csv(csv_path)
    missing = [column for column in (group_column, *columns) if column not in df.columns]
    if missing:
        raise ParameterError(f"The trajectory file {csv_path} is missing columns {missing}.")
    if df.empty:
        raise ParameterError(f"The trajectory file {csv_path} has no rows.")
    if df[group_column].isna().any():
        raise ParameterError(f"The trajectory file {csv_path} has rows without a {group_column!r} value.")

    trajectories: dict[object, list[dict[str, object]]] = {}
    for group_id, row in zip(df[group_column], df[list(columns)].to_dict(orient="records"), strict=True):
        step = {str(column): None if pd.isna(value) else value for column, value in row.items()}
        trajectories.setdefault(group_id, []).append(step)
    return trajectories
