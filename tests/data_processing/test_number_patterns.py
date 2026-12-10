# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import random
from decimal import Decimal

import pytest
from babel.numbers import parse_pattern

from nemo_safe_synthesizer.data_processing.number_patterns import (
    babel_locale,
    format_numbers,
)


@pytest.mark.unit
class TestFormatNumber:
    @pytest.mark.parametrize(
        "pattern",
        [
            "0.00",
            "#,##0",
            "$#,##0.00",
            "'USD '#,##0.00",
            "#,##0.00 €",
            "0.0%",
            "#,##0.00;(#,##0.00)",
            "0.00E+00",
            "0E0",
        ],
    )
    @pytest.mark.parametrize("locale", ["en", "de_DE", "fr_FR", "de_CH", "sv_SE", "en_IN"])
    def test_matches_babel(self, pattern: str, locale: str) -> None:
        # Numbers are written without Babel; they must come out exactly as Babel writes them,
        # including halfway values such as 1.015, which both round half to even. Values already on
        # the pattern's decimal grid, such as 12.5 for 0.00, take the faster float path.
        rng = random.Random(0)
        values = [rng.uniform(-1e7, 1e7) for _ in range(300)] + [1.015, 2.5, -0.004, 0.0, -0.0, 1e-5, 123456789012345.0]
        for value in values[:100]:
            values.extend(round(value, places) for places in (0, 2))
        parsed = babel_locale(locale)
        expected = [parse_pattern(pattern).apply(Decimal(repr(value)), parsed) for value in values]
        assert format_numbers(values, pattern, parsed) == expected


@pytest.mark.unit
class TestHelpers:
    @pytest.mark.parametrize(
        ("name", "expected"), [("de-DE.UTF-8", "de_DE"), ("en", "en"), ("xx_nope", None), (None, None)]
    )
    def test_babel_locale(self, name: str | None, expected: str | None) -> None:
        parsed = babel_locale(name)
        assert (str(parsed) if parsed is not None else None) == expected


def test_more_decimal_places_than_float_reaches_are_written_with_decimals() -> None:
    """10.0**310 overflows a float, so a 310-place pattern skips the float shortcut."""
    assert format_numbers([0.5, 1.25], "0." + "0" * 310, None) == ["0.5" + "0" * 309, "1.25" + "0" * 308]
