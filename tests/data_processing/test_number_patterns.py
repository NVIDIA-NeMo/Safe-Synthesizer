# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest

from nemo_safe_synthesizer.data_processing.number_patterns import (
    babel_locale,
    detect_number_pattern,
    format_number,
    is_plain_decimal_pattern,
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
            (["€5", "€10.25"], "€0.00", False),
        ],
    )
    def test_english_patterns(self, values: list[str], pattern: str, is_integer: bool) -> None:
        found = detect_number_pattern(values, locale=None)
        assert found is not None
        assert (found.pattern, found.is_integer) == (pattern, is_integer)

    def test_values_map_to_numbers(self) -> None:
        found = detect_number_pattern(["($5.00)", "$1,234.50"], locale=None)
        assert found is not None
        assert found.values == {"($5.00)": Decimal("-5.00"), "$1,234.50": Decimal("1234.50")}

    def test_percent_is_a_fraction(self) -> None:
        found = detect_number_pattern(["12%", "5.5%"], locale=None)
        assert found is not None
        assert found.values == {"12%": Decimal("0.12"), "5.5%": Decimal("0.055")}

    @pytest.mark.parametrize(
        "values",
        [
            ["Q1", "Q2"],  # a code, not a currency
            ["Room 5", "Room 12"],
            ["1,234", "5,678"],  # 1234 in English, 1.234 in German
            ["$5", "USD 5"],  # mixed formats
            ["1,23", "4"],  # separators don't split thousands
            ["$007", "$5"],  # extra leading zero
            ["$1.1234567890123456"],  # beyond 15 significant digits
            ["1E3", "5"],  # exponent on only some values
            ["5", "12"],  # plain numbers are the INTEGER rule's
            [],
        ],
    )
    def test_rejected(self, values: list[str]) -> None:
        assert detect_number_pattern(values, locale=None) is None

    def test_german_locale(self) -> None:
        found = detect_number_pattern(["1.234,50 €", "5,00 €"], locale=babel_locale("de_DE"))
        assert found is not None
        assert found.pattern == "#,##0.00 €"
        assert found.values["1.234,50 €"] == Decimal("1234.50")

    def test_locale_settles_ambiguous_grouping(self) -> None:
        found = detect_number_pattern(["1,234", "5,678"], locale=babel_locale("en_US"))
        assert found is not None
        assert (found.pattern, found.values["1,234"]) == ("#,##0", Decimal("1234"))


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
        ],
    )
    def test_writes_pattern(self, value: object, pattern: str, locale: str | None, expected: str) -> None:
        assert format_number(value, pattern, babel_locale(locale)) == expected

    def test_detected_values_round_trip(self) -> None:
        values = ["$1,234.50", "$5.00", "($0.25)"]
        found = detect_number_pattern(values, locale=None)
        assert found is not None
        assert [format_number(found.values[value], found.pattern, None) for value in values] == values


@pytest.mark.unit
class TestHelpers:
    @pytest.mark.parametrize(("pattern", "plain"), [("0", True), ("0.00", True), ("#,##0", False), ("0%", False)])
    def test_is_plain_decimal_pattern(self, pattern: str, plain: bool) -> None:
        assert is_plain_decimal_pattern(pattern) is plain

    @pytest.mark.parametrize(
        ("name", "expected"), [("de-DE.UTF-8", "de_DE"), ("en", "en"), ("xx_nope", None), (None, None)]
    )
    def test_babel_locale(self, name: str | None, expected: str | None) -> None:
        parsed = babel_locale(name)
        assert (str(parsed) if parsed is not None else None) == expected
