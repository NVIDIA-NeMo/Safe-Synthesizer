# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from nemo_safe_synthesizer.data_processing.actions.dates import (
    fit_and_transform_dates,
    pattern_has_date,
    strftime_extra,
    strptime_extra,
    strptime_pattern,
    transform_dates,
)


@pytest.mark.parametrize(
    ("value", "fmt", "text"),
    [
        (datetime(1980, 1, 2, 9, 5), "%-m/%-d/%Y %-H:%M", "1/2/1980 9:05"),
        (datetime(1980, 12, 25, 0, 30), "%-m/%-d/%Y %-I:%M %p", "12/25/1980 12:30 AM"),
        # "%%" is a literal "%", so "%%-d" is the text "%-d".
        (datetime(1980, 1, 2, 13, 30), "%-m/%-d/%Y %-I:%M %p %%-d", "1/2/1980 1:30 PM %-d"),
    ],
)
def test_unpadded_directives_write_numbers_without_a_leading_zero(value: datetime, fmt: str, text: str) -> None:
    assert strftime_extra(value, fmt) == text
    assert strptime_extra(text, fmt) == value


@pytest.mark.parametrize(
    ("fmt", "has_date"),
    [
        ("%H:%M:%S", False),
        ("%-I:%M %p", False),
        ("%%d %H:%M", False),  # "%%" is a literal "%"
        ("%Y-%m-%d", True),
        ("%-m/%-d %H:%M", True),
        ("%b %e", True),
    ],
)
def test_pattern_has_date(fmt: str, has_date: bool) -> None:
    assert pattern_has_date(fmt) is has_date


def test_strptime_pattern_reads_unpadded_directives_and_iso_offsets_with_standard_ones() -> None:
    assert strptime_pattern("%-m/%-d/%Y %-H:%M%!z") == "%m/%d/%Y %H:%M%z"


def test_fit_and_transform_dates_records_detected_date_column():
    df = pd.DataFrame(
        {
            "event_date": ["2024-01-01", "2024-01-03"],
            "label": ["start", "end"],
        }
    )

    date_columns, transformed = fit_and_transform_dates(df)

    assert date_columns["event_date"]["format"] == "%Y-%m-%d"
    assert date_columns["event_date"]["min"].startswith("2024-01-01")
    assert transformed["event_date"].tolist() == [0.0, 172800.0]
    assert df["event_date"].tolist() == ["2024-01-01", "2024-01-03"]


def test_fit_and_transform_dates_preserves_non_string_column_label():
    df = pd.DataFrame(
        {
            0: ["2024-01-01", "2024-01-03"],
            "label": ["start", "end"],
        }
    )

    date_columns, transformed = fit_and_transform_dates(df)

    assert 0 in date_columns
    assert "0" not in date_columns
    assert transformed[0].tolist() == [0.0, 172800.0]
    assert transform_dates(date_columns, df)[0].tolist() == [0.0, 172800.0]
