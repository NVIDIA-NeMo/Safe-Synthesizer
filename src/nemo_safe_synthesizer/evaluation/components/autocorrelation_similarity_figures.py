# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plotly report figures for autocorrelation similarity.

Each builder summarizes the per-pair profiles exported in
``AutocorrelationDetails.profiles``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go

from ...config.evaluation_report_data import AutocorrelationProfile
from ...errors import DataError
from .time_series_common_figures import DIFFERENCE_COLORSCALE, order_columns_by_score

_TRAINING_COLOR = "#3b82f6"
_SYNTHETIC_COLOR = "#f59e0b"
_TRAINING_BAND_COLOR = "rgba(59, 130, 246, 0.2)"
_SYNTHETIC_BAND_COLOR = "rgba(245, 158, 11, 0.2)"
_LAG_DIFFERENCE_COLOR_MAX = 0.5

AUTOCORRELATION_FIGURE_HEIGHT = 300
AUTOCORRELATION_SUMMARY_TRACES_PER_COLUMN = 4


def generate_autocorrelation_summary_figure(profiles: Sequence[AutocorrelationProfile]) -> go.Figure:
    """Plot typical training and synthetic profiles across groups.

    Each value column gets a median profile and an interquartile band for both
    datasets. Columns contribute ``AUTOCORRELATION_SUMMARY_TRACES_PER_COLUMN``
    consecutive traces in ``order_columns_by_score`` order, and only the
    first column is visible so the report can switch columns by trace index.

    Args:
        profiles: Exported profiles from ``AutocorrelationDetails.profiles``.

    Returns:
        A Plotly figure with one visible column at a time.

    Raises:
        DataError: If no profiles are supplied.
    """
    columns = order_columns_by_score(profiles)
    figure = go.Figure()
    for column_index, column in enumerate(columns):
        column_profiles = [item for item in profiles if item.column == column]
        visible = column_index == 0
        for rows, name, line_color, band_color in (
            ([item.training_acf for item in column_profiles], "Training", _TRAINING_COLOR, _TRAINING_BAND_COLOR),
            ([item.synthetic_acf for item in column_profiles], "Synthetic", _SYNTHETIC_COLOR, _SYNTHETIC_BAND_COLOR),
        ):
            lags, lower, median, upper = _profile_quantiles(rows)
            figure.add_trace(
                go.Scatter(
                    x=np.concatenate([lags, lags[::-1]]),
                    y=np.concatenate([upper, lower[::-1]]),
                    fill="toself",
                    fillcolor=band_color,
                    line={"width": 0},
                    name=f"{name} interquartile range",
                    hoverinfo="skip",
                    showlegend=False,
                    visible=visible,
                )
            )
            figure.add_trace(
                go.Scatter(
                    x=lags,
                    y=median,
                    mode="lines+markers",
                    name=f"{name} median ACF",
                    line={"color": line_color},
                    hovertemplate=f"{name} median<br>lag %{{x}}: %{{y:.3f}}<extra></extra>",
                    visible=visible,
                )
            )
    figure.update_layout(
        template="plotly_white",
        height=AUTOCORRELATION_FIGURE_HEIGHT,
        showlegend=False,
        xaxis_title="Lag",
        yaxis_title="Autocorrelation",
        margin={"l": 54, "r": 16, "t": 40, "b": 48},
    )
    figure.update_yaxes(range=[-1.05, 1.05])
    return figure


def generate_autocorrelation_lag_error_figure(profiles: Sequence[AutocorrelationProfile]) -> go.Figure:
    """Plot the mean absolute paired profile difference at each lag.

    Only lags where both profiles of a pair are finite contribute, matching
    the lags used by the pair score. Bars shade from white to red as the
    difference grows, and the y-axis spans at least 0 to 1 so bar heights are
    comparable across reports.

    Args:
        profiles: Exported profiles from ``AutocorrelationDetails.profiles``.

    Returns:
        A Plotly bar figure of mean absolute difference by lag.

    Raises:
        DataError: If no profiles are supplied.
    """
    if not profiles:
        raise DataError("At least one autocorrelation profile is required.")
    training = _profile_matrix([item.training_acf for item in profiles])
    synthetic = _profile_matrix([item.synthetic_acf for item in profiles])
    difference = np.abs(training - synthetic)
    support = np.sum(np.isfinite(difference), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_difference = np.nanmean(difference, axis=0)
    lags = np.arange(1, difference.shape[1] + 1)
    valid = support > 0
    figure = go.Figure(
        go.Bar(
            x=lags[valid],
            y=mean_difference[valid],
            customdata=support[valid],
            marker={
                "color": mean_difference[valid],
                "colorscale": DIFFERENCE_COLORSCALE,
                "cmin": 0.0,
                "cmax": _LAG_DIFFERENCE_COLOR_MAX,
            },
            name="Mean absolute difference",
            hovertemplate="lag %{x}: %{y:.3f}<br>%{customdata} pairs<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=AUTOCORRELATION_FIGURE_HEIGHT,
        showlegend=False,
        xaxis_title="Lag",
        yaxis_title="Mean |ACF difference|",
        margin={"l": 54, "r": 16, "t": 40, "b": 48},
    )
    top = max(1.0, float(np.max(mean_difference[valid], initial=0.0)) * 1.05)
    figure.update_yaxes(range=[0.0, top])
    return figure


def _profile_matrix(rows: Sequence[Sequence[float | None]]) -> np.ndarray:
    """Stack per-lag profiles of different lengths into a NaN-padded lag matrix."""
    width = max(len(row) for row in rows)
    matrix = np.full((len(rows), width), np.nan)
    for index, row in enumerate(rows):
        values = np.array([np.nan if value is None else value for value in row], dtype=float)
        matrix[index, : len(values)] = values
    return matrix


def _profile_quantiles(rows: Sequence[Sequence[float | None]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return lags with finite values and their 25th, 50th, and 75th percentiles."""
    matrix = _profile_matrix(rows)
    valid = np.any(np.isfinite(matrix), axis=0)
    lags = np.arange(1, matrix.shape[1] + 1)[valid]
    if not valid.any():
        empty = np.array([], dtype=float)
        return lags, empty, empty, empty
    lower, median, upper = np.nanpercentile(matrix[:, valid], [25, 50, 75], axis=0)
    return lags, lower, median, upper
