# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Internal planning module for dataset-specific PII replacement plans."""

from __future__ import annotations

from .io import save_column_settings, save_config
from .llm import LLMPlanEnhancer
from .patterns import pattern_grammar_catalog
from .plan_builder import (
    ColumnClassification,
    DependencyCandidate,
    apply_dependencies,
    derive_dependency_candidates,
    plan_from_classifications,
)
from .resolver import (
    ClassifiedPlan,
    ColumnProfile,
    HeuristicPlanDiscoverer,
    PlanDiscoverer,
    PlanDiscoveryInput,
    PlanEnhancer,
    ResolvedColumns,
    resolve_columns,
)
from .validation import get_protected_columns, validate_plan

__all__ = [
    "ClassifiedPlan",
    "ColumnClassification",
    "ColumnProfile",
    "DependencyCandidate",
    "HeuristicPlanDiscoverer",
    "LLMPlanEnhancer",
    "PlanDiscoverer",
    "PlanDiscoveryInput",
    "PlanEnhancer",
    "apply_dependencies",
    "derive_dependency_candidates",
    "pattern_grammar_catalog",
    "plan_from_classifications",
    "ResolvedColumns",
    "get_protected_columns",
    "resolve_columns",
    "save_column_settings",
    "save_config",
    "validate_plan",
]
