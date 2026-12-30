# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Conditional requests: check a request against a trained model and plan its generation."""

from __future__ import annotations

from .issues import ConditionalRequestError, ConditionalRequestIssue
from .outcome import ConditionalGenerationError, ConditionalOutcome, UnfulfilledItem, mismatched_columns
from .plan import ConditionalMode, ConditionalPlan, ConditionalRow, ConditionValue
from .preflight import build_conditional_plan

__all__ = [
    "ConditionValue",
    "ConditionalGenerationError",
    "ConditionalMode",
    "ConditionalOutcome",
    "ConditionalPlan",
    "ConditionalRequestError",
    "ConditionalRequestIssue",
    "ConditionalRow",
    "UnfulfilledItem",
    "build_conditional_plan",
    "mismatched_columns",
]
