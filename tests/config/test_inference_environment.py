# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest

from nemo_safe_synthesizer.config.inference_environment import InferenceEnvironment, InvalidRequestSettingsError


@pytest.mark.unit
class TestInferenceEnvironmentBuiltInCode:
    def test_blank_values_are_unset(self) -> None:
        environment = InferenceEnvironment(endpoint="  ", api_key="", model_id=" served/model ", local_profile=" ")

        assert environment == InferenceEnvironment(model_id="served/model")

    @pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")], ids=["zero", "negative", "inf", "nan"])
    def test_timeout_must_be_positive_and_finite(self, timeout: float) -> None:
        with pytest.raises(InvalidRequestSettingsError, match="positive number of seconds"):
            InferenceEnvironment(timeout_seconds=timeout)

    def test_request_options_must_not_set_fields_nss_manages(self) -> None:
        with pytest.raises(InvalidRequestSettingsError, match="must not set fields NSS manages: model"):
            InferenceEnvironment(request_options={"model": "other", "temperature": 1})
