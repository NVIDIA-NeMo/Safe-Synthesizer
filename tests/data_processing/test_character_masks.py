# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from nemo_safe_synthesizer.data_processing.character_masks import compile_character_mask, infer_character_mask


@pytest.mark.unit
class TestInferCharacterMask:
    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            pytest.param([f"CUST-{100000 + i * 7}" for i in range(200)], "CUST-10[01]###", id="prefix-and-class"),
            pytest.param(["ab1", "ab2", "ab3"], "@@#", id="thin-evidence-widens-to-tokens"),
            pytest.param([f"#{i:03d}" for i in range(100)], r"\#0##", id="token-character-is-escaped"),
            pytest.param([f"AB-{i:03d}" for i in range(200)] + ["AB.999"], "AB-[019]##", id="stray-punctuation"),
            pytest.param([f"X{i % 4 + 1}{i:03d}" for i in range(400)] + ["X7999"], "X[12347][01239]##", id="rare-digit-widens"),
        ],
    )  # fmt: skip
    def test_mask(self, values: list[str], expected: str) -> None:
        assert infer_character_mask(values) == expected

    @pytest.mark.parametrize(
        "values",
        [
            pytest.param(["ab-12", "abc12", "ab-13", "abd14"], id="punctuation-and-letters-at-one-position"),
            pytest.param(["A1", "B22", "C333", "D4444", "E5"], id="no-common-length"),
            pytest.param([], id="no-values"),
        ],
    )
    def test_no_mask(self, values: list[str]) -> None:
        assert infer_character_mask(values) is None

    def test_mask_matches_the_values_it_was_read_from(self) -> None:
        values = []
        for i in range(300):
            values.extend(f"pmc-{digit}{i:06d}-{i % 7 + 1}" for digit in "678")
        mask = infer_character_mask(values)
        matcher, _ = compile_character_mask(mask or "")

        assert mask == "pmc-[678]000[012]##-#"
        assert matcher is not None and all(matcher.fullmatch(value) for value in values)
