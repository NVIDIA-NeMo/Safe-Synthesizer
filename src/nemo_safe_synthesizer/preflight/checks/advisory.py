# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Advisory-stage data-quality checks. Errors here never gate dependents."""

from __future__ import annotations

from typing_extensions import override

from ...config.replace_pii import ENTITY_BY_TYPE, EntityAction, EntityType, is_columns_to_replace_type
from ...config.types import AUTO_STR
from ...data_processing.column_classification import classify_columns
from ..base import AdvisoryCheck, IssueCollector
from ..types import DataFrameView
from ._helpers import resolved_record_count

__all__ = [
    "KeptPiiCheck",
    "SmallDatasetCheck",
    "OversamplingCheck",
    "UndeclaredPiiCheck",
]


class SmallDatasetCheck(AdvisoryCheck):
    """Advise when the dataset is small but above the hard minimum.

    The hard floor lives in ``DatasetSizeCheck`` (DataFrame stage);
    this check only emits an advisory *warning* between that floor and a
    comfort threshold (``min_rows_warning``).
    """

    name = "dataset.row_count"
    label = "Dataset row count"
    min_rows_warning: int = 1000
    requires = ("dataset.size",)

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        n_rows = len(ctx.data)
        if n_rows < self.min_rows_warning:
            collector.warning(
                "dataset_small",
                f"Training split has {n_rows} rows; consider using more input data (Holdout leaves a fraction aside).",
            )


class OversamplingCheck(AdvisoryCheck):
    """Flag extreme oversampling that risks overfitting."""

    name = "training.oversampling"
    label = "Oversampling"
    oversampling_ratio: float = 5.0

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        n_records = resolved_record_count(ctx)
        if n_records is None:
            return
        n_rows = len(ctx.data)
        data_fraction = n_records / n_rows if n_rows > 0 else 0
        if data_fraction > self.oversampling_ratio:
            collector.warning(
                "extreme_oversampling",
                f"num_input_records_to_sample is {data_fraction:.1f}x the training split size; risk of overfitting.",
            )


class KeptPiiCheck(AdvisoryCheck):
    """Warn about each column whose entity type is PII but whose ``replace`` setting is false.

    Such a column keeps its real values in training, so the model can learn and repeat them.
    Keeping them can be intended, as for doctor names, but it is never the default, so a stale
    ``replace: false`` in an edited ``column_settings.yaml`` is easy to miss. Reads the resolved
    ``data.columns``; a column whose entity type or ``replace`` is still ``auto`` is skipped.
    """

    name = "columns.kept_pii"
    label = "PII columns kept"

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        for name, column in ctx.config.data.columns.items():
            if column.entity_type == AUTO_STR or column.replace is not False:
                continue
            entity_type = EntityType(column.entity_type)
            if is_columns_to_replace_type(entity_type):
                collector.warning(
                    "pii_column_kept",
                    f"{name} ({entity_type.value}) is kept, not replaced: its real values are used for training. "
                    f"Set data.columns.{name}.replace to true or auto to replace it.",
                )


class UndeclaredPiiCheck(AdvisoryCheck):
    """Warn when rule-based classification finds PII in a column ``data.columns`` gives a kept entity type.

    For example, a column of email addresses listed as ``other`` keeps its real values in
    training. Runs the rules, which need no LLM, on the training split once the settings are
    resolved, so it reads each column's entity type whether the user set it or classification
    did. Only types PII replacement replaces whole count as PII here; a column the free-text rule
    matches is not reported, since long names and labels also match it.
    """

    name = "columns.undeclared_pii"
    label = "PII in columns listed as kept"

    @override
    def check(self, ctx: DataFrameView, collector: IssueCollector) -> None:
        declared = {
            name: EntityType(column.entity_type)
            for name, column in ctx.config.data.columns.items()
            if column.entity_type != AUTO_STR
            and ENTITY_BY_TYPE[EntityType(column.entity_type)].action is EntityAction.IDENTIFY_ONLY
            and name in ctx.data.columns
        }
        if not declared:
            return
        found = classify_columns(
            ctx.data, ctx.dataset_profile, group_column=ctx.config.data.group_training_examples_by, columns=declared
        )
        for name, declared_type in declared.items():
            entity_type = found[name].entity_type
            if ENTITY_BY_TYPE[entity_type].action is not EntityAction.REPLACE:
                continue
            collector.warning(
                "undeclared_pii",
                f"{name} looks like {entity_type.value} but data.columns lists it as {declared_type.value}, so it "
                f"is kept, not replaced: its real values are used for training. Set data.columns.{name}.entity_type "
                f"to {entity_type.value} or auto to replace it.",
            )
