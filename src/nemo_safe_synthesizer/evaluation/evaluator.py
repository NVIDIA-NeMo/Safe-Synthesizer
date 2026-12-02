# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


"""Evaluator entry point for synthetic data evaluation.

Orchestrates metric computation and report assembly by delegating
to ``MultimodalReport`` and collecting timing information.
"""

from __future__ import annotations

import time

import pandas as pd

from ..cli.artifact_structure import Workdir
from ..config import SafeSynthesizerResults, SafeSynthesizerSummary, SafeSynthesizerTiming
from ..config.parameters import SafeSynthesizerParameters
from ..data_processing.dataset_profile import DatasetProfile
from ..generation.results import GenerateJobResults
from ..observability import get_logger
from ..pii_replacer.transform_result import ColumnStatistics
from .reports.multimodal.multimodal_report import MultimodalReport

logger = get_logger(__name__)


class Evaluator:
    """Orchestrates evaluation of synthetic data against training data.

    Computes quality and privacy metrics by delegating to
    ``MultimodalReport``, which assembles individual evaluation
    components (distribution stability, correlation, PCA, text
    similarity, privacy scores, etc.).

    Args:
        config: Pipeline configuration controlling which metrics are enabled.
        generate_results: Synthetic output -- either a ``GenerateJobResults``
            or a raw ``pd.DataFrame``.
        pii_replacer_time: Wall-clock seconds spent on PII replacement, if any.
        column_statistics: Per-column PII entity counts and transform metadata.
        training_df: Training dataframe.
        test_df: Holdout (test) dataframe used by text-similarity and privacy metrics.
        workdir: Working directory for persisting artifacts.
        pii_replay_skipped_reason: Why PII replay could not run, shown in the report, or ``None``.
        dataset_profile: The job's dataset profile, which decides how each column is scored, or
            ``None`` to profile the training data.
    """

    summary: SafeSynthesizerSummary
    report: MultimodalReport
    timing: SafeSynthesizerTiming
    evaluation_time: float
    total_time: float
    results: SafeSynthesizerResults
    workdir: Workdir | None

    def __init__(
        self,
        config: SafeSynthesizerParameters,
        generate_results: GenerateJobResults | pd.DataFrame,
        pii_replacer_time: float | None = None,
        column_statistics: dict[str, ColumnStatistics] | None = None,
        training_df: pd.DataFrame | None = None,
        test_df: pd.DataFrame | None = None,
        workdir: Workdir | None = None,
        pii_replay_skipped_reason: str | None = None,
        dataset_profile: DatasetProfile | None = None,
    ):
        self.config = config
        self.generate_results = generate_results
        self.pii_replacer_time = pii_replacer_time
        self.column_statistics = column_statistics
        self.training_df = training_df
        self.test_df = test_df
        self.workdir = workdir
        self.pii_replay_skipped_reason = pii_replay_skipped_reason
        self.dataset_profile = dataset_profile

    def evaluate(self) -> None:
        """Run all configured evaluation components and store results.

        Populates ``self.report`` with the completed ``MultimodalReport``
        and ``self.evaluation_time`` with the elapsed wall-clock seconds.
        """
        logger.info("Performing Evaluation.")
        evaluation_start = time.monotonic()
        output = self.generate_results if isinstance(self.generate_results, pd.DataFrame) else self.generate_results.df
        report = MultimodalReport.from_dataframes(
            training=self.training_df,  # ty: ignore[invalid-argument-type]
            synthetic=output,
            test=self.test_df,
            config=self.config,
            column_statistics=self.column_statistics,
            pii_replay_skipped_reason=self.pii_replay_skipped_reason,
            dataset_profile=self.dataset_profile,
        )
        evaluation_time_sec = time.monotonic() - evaluation_start
        logger.info("Evaluation complete.")
        self.evaluation_time = evaluation_time_sec
        self.report = report
