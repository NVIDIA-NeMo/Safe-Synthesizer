# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from nemo_safe_synthesizer.errors import ParameterError
from nemo_safe_synthesizer.pii_replacer.replacement.canonicalization import canonicalize_scalar, is_missing_scalar


@pytest.mark.unit
class TestCanonicalizeScalar:
    @pytest.mark.parametrize(
        ("python_value", "library_value"),
        [
            (1, np.int64(1)),
            (1.5, np.float64(1.5)),
            (" Ada ", np.str_(" Ada ")),
            (datetime(2020, 1, 2), pd.Timestamp("2020-01-02")),
        ],
    )
    def test_equivalent_python_numpy_and_pandas_scalars_share_identity(
        self,
        python_value: object,
        library_value: object,
    ) -> None:
        assert canonicalize_scalar(python_value) == canonicalize_scalar(library_value)

    def test_type_tag_separates_integer_float_and_string(self) -> None:
        identities = {
            canonicalize_scalar(1),
            canonicalize_scalar(1.0),
            canonicalize_scalar("1"),
        }

        assert len(identities) == 3

    def test_booleans_are_not_integers(self) -> None:
        # The dataset profile stores booleans as "True" and "False" text, so a boolean here is unsupported.
        with pytest.raises(ParameterError, match="unsupported structured scalar type"):
            canonicalize_scalar(True)

    def test_string_content_is_not_cleaned(self) -> None:
        assert canonicalize_scalar(" Ada ").normalized_value == " Ada "
        assert canonicalize_scalar("Ada") != canonicalize_scalar("ada")

    @pytest.mark.parametrize("missing", [None, pd.NA, pd.NaT, np.nan])
    def test_missing_values_are_never_canonicalized(self, missing: object) -> None:
        with pytest.raises(ParameterError, match="missing values cannot be canonicalized"):
            canonicalize_scalar(missing)

    def test_integers_too_large_for_float_are_not_missing(self) -> None:
        huge = 10**400

        assert not is_missing_scalar(huge)
        assert canonicalize_scalar(huge).normalized_value == str(huge)
