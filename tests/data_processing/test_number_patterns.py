# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import random
from decimal import Decimal

import numpy as np
import pytest
from babel.numbers import parse_pattern

from nemo_safe_synthesizer.data_processing.number_patterns import (
    babel_locale,
    detect_number_pattern,
    format_numbers,
)


@pytest.mark.unit
class TestDetectNumberPattern:
    @pytest.mark.parametrize(
        ("values", "pattern", "is_integer"),
        [
            (["$1,234.50", "$5"], "$#,##0.00", False),
            (["$5", "$12"], "$0", True),  # no separators: English and German agree
            (["$1,234,567", "$5"], "$#,##0", True),
            (["USD 1,234.50", "USD 5.00"], "'USD '#,##0.00", False),
            (["12%", "5.5%"], "0.0%", False),
            (["(5.00)", "1,234.00"], "#,##0.00;(#,##0.00)", False),
            (["-5.00", "1,234.00"], "#,##0.00", False),
            (["1.5E3", "2.25E-1"], "0.00E0", False),
            (["1.23E+05", "4.50E-03"], "0.00E+00", False),  # as Excel writes it
            (["1.5e3", "2.25e-1"], "0.00e0", False),
            (["1E3", "2E5"], "0E0", False),
            (["1.5E300", "2E1"], "0.0E0", False),
            (["1.5E10", "2.0E12"], "0.0E0", False),  # two-digit exponents aren't padding
            (["1E-307", "2E1"], "0E0", False),  # the smallest size allowed
            (["€5", "€10.25"], "€0.00", False),
            (["163.1 lbs", "5 lbs"], "0.0' lbs'", False),  # a unit
            (["12 kg", "1,234,567 kg"], "#,##0' kg'", True),
            (["3 years", "10 years"], "0' years'", True),
        ],
    )
    def test_english_patterns(self, values: list[str], pattern: str, is_integer: bool) -> None:
        found = detect_number_pattern(values, locale=None)
        assert found is not None
        assert (found.pattern, found.is_integer) == (pattern, is_integer)

    def test_values_map_to_numbers(self) -> None:
        found = detect_number_pattern(["($5.00)", "$1,234.50"], locale=None)
        assert found is not None
        assert found.numbers.to_dict() == {"($5.00)": -5.0, "$1,234.50": 1234.5}

    def test_percent_is_a_fraction(self) -> None:
        found = detect_number_pattern(["12%", "5.5%"], locale=None)
        assert found is not None
        assert found.numbers.to_dict() == {"12%": 0.12, "5.5%": 0.055}

    @pytest.mark.parametrize(
        "values",
        [
            ["Q1", "Q2"],  # a code, not a currency
            ["Room 5", "Room 12"],
            ["12B", "5B"],  # letters right after the number are a code, not a unit
            ["5 lbs", "2 kg"],  # mixed units
            ["5 sq ft", "6 sq ft"],  # more than one word
            ["5 lbs.", "6 lbs."],  # not only letters
            ["1,234", "5,678"],  # 1234 in English, 1.234 in German
            ["$5", "USD 5"],  # mixed formats
            ["1,23", "4"],  # separators don't split thousands
            ["$007", "$5"],  # extra leading zero
            ["$1.1234567890123456"],  # beyond 15 significant digits
            ["1E3", "5"],  # exponent on only some values
            ["1.5E3", "2e1"],  # E next to e
            ["1.5E400", "2E1"],  # too big for a float
            ["1E-400", "2E1"],  # too small for a float
            ["1E999999999999999999999", "2E1"],  # an exponent too long for an int
            ["1E-310", "2E1"],  # a float would drop digits
            ["-$0", "$5"],  # negative zero, as the plain rules reject -0
            ["(0)", "1,000,000"],
            ["lorem 5 end", "ipsum 6 end"],  # text with one number in it
            ["$1,234.50", "$5", "Alice"],  # one value isn't a number
            ["5", "12"],  # plain numbers are the INTEGER rule's
            [],
        ],
    )
    def test_rejected(self, values: list[str]) -> None:
        assert detect_number_pattern(values, locale=None) is None

    def test_numbers_are_read_exactly(self) -> None:
        # pd.to_numeric would read 465623e-23 one float step off, as 4.656230000000001e-18.
        found = detect_number_pattern(["4.65623E-18", "1.035333E152", "1.0E0"], locale=None)
        assert found is not None
        assert found.numbers.tolist() == [4.65623e-18, 1.035333e152, 1.0]

    def test_german_locale(self) -> None:
        found = detect_number_pattern(["1.234,50 €", "5,00 €"], locale=babel_locale("de_DE"))
        assert found is not None
        assert found.pattern == "#,##0.00 €"
        assert found.numbers["1.234,50 €"] == 1234.5

    def test_locale_settles_ambiguous_grouping(self) -> None:
        found = detect_number_pattern(["1,234", "5,678"], locale=babel_locale("en_US"))
        assert found is not None
        assert (found.pattern, found.numbers["1,234"]) == ("#,##0", 1234)


@pytest.mark.unit
class TestFormatNumber:
    @pytest.mark.parametrize(
        ("value", "pattern", "locale", "expected"),
        [
            (Decimal("1234.5"), "$#,##0.00", None, "$1,234.50"),
            (np.float64(1234.5), "$#,##0.00", None, "$1,234.50"),
            (0.1, "0.0", None, "0.1"),
            (np.int64(1234), "#,##0", "de_DE", "1.234"),
            (-5.0, "#,##0.00;(#,##0.00)", None, "(5.00)"),
            (0.12, "0%", None, "12%"),
            (1234.5, "#,##0.00 €", "de_DE", "1.234,50 €"),
            (1500.0, "0.0E0", None, "1.5E3"),
            (123000.0, "0.00E+00", None, "1.23E+05"),
            (0.0015, "0.00E+00", None, "1.50E-03"),
            (1500.0, "0.0e0", None, "1.5e3"),
            (1500.0, "0E0", None, "1.5E3"),  # with no decimal places, every digit is written
            (1234567.0, "#,##,##0", "en_IN", "12,34,567"),  # not a pattern this module builds: Babel writes it
        ],
    )
    def test_writes_pattern(self, value: object, pattern: str, locale: str | None, expected: str) -> None:
        assert format_numbers([value], pattern, babel_locale(locale)) == [expected]

    def test_detected_values_round_trip(self) -> None:
        values = ["$1,234.50", "$5.00", "($0.25)"]
        found = detect_number_pattern(values, locale=None)
        assert found is not None
        assert format_numbers(found.numbers, found.pattern, None) == values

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
