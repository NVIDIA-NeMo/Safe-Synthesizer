# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Advisory-stage data-quality checks. Errors here never gate dependents."""

from __future__ import annotations

from typing_extensions import override

from ...config.replace_pii import EntityType
from ...config.types import AUTO_STR
from ...data_processing.dataset_profile import replaced_by_default
from ..base import AdvisoryCheck, IssueCollector
from ..types import DataFrameView
from ._helpers import resolved_record_count

__all__ = [
    "KeptPiiCheck",
    "SmallDatasetCheck",
    "OversamplingCheck",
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
            if replaced_by_default(entity_type):
                collector.warning(
                    "pii_column_kept",
                    f"{name} ({entity_type.value}) is kept, not replaced: its real values are used for training. "
                    f"Set data.columns.{name}.replace to true or auto to replace it.",
                )
