# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import random
from typing import Self

import pandas as pd
from pandas.api.types import is_numeric_dtype
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...config.evaluate import DEFAULT_RECORD_COUNT, DEFAULT_SQS_REPORT_COLUMNS
from ...data_processing.dataset_profile import DatasetProfile, apply_value_types, build_profile, format_datetimes
from ...evaluation.data_model.evaluation_field import EvaluationField, FieldType, field_type
from ...evaluation.statistics import stats
from ...observability import get_logger
from ...pii_replacer.transform_result import ColumnStatistics

logger = get_logger(__name__)


class EvaluationDatasets(BaseModel):
    """Training, synthetic, and optionally test dataframes prepared for evaluation.

    On construction the validator computes per-column ``EvaluationField``
    instances, counts memorized lines, and records dataset dimensions. Each
    column's type comes from ``dataset_profile``, never from its values, so
    the training and synthetic copies of a column are always treated alike.
    Use ``from_dataframes`` to build an instance with optional column/row
    subsampling.
    """

    training: pd.DataFrame = Field(default=pd.DataFrame(), description="Training dataframe.")
    synthetic: pd.DataFrame = Field(default=pd.DataFrame(), description="Synthetic dataframe.")
    test: pd.DataFrame | None = Field(
        default=None, description="Optional holdout dataframe for text-similarity and privacy metrics."
    )

    training_rows: int = Field(default=0, ge=0, description="Row count of the training dataframe.")
    training_cols: int = Field(default=0, ge=0, description="Column count of the training dataframe.")
    synthetic_rows: int = Field(default=0, ge=0, description="Row count of the synthetic dataframe.")
    synthetic_cols: int = Field(default=0, ge=0, description="Column count of the synthetic dataframe.")
    memorized_lines: int = Field(
        default=0, ge=0, description="Number of exact row matches between training and synthetic."
    )

    column_statistics: dict[str, ColumnStatistics] | None = Field(
        default=None, description="Per-column PII entity counts and transform metadata."
    )
    dataset_profile: DatasetProfile = Field(
        description=(
            "A profile of every training column, which gives each column's type. The frames hold its value types; "
            "``from_dataframes`` makes both."
        ),
    )
    evaluation_fields: list[EvaluationField] = Field(
        default=list(), description="Per-column evaluation metadata and distribution scores."
    )
    left_out_columns: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Training columns left out of the sampled column table and standard quality metrics, in training "
            "order, with the reason: missing from the synthetic data, or not picked when columns were sampled "
            "down to evaluation.sqs_report_columns."
        ),
    )

    # DataFrame fields make pydantic... le sad panda
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @staticmethod
    def check_dataframe(df: pd.DataFrame | None, df_name: str) -> None:
        """Raise ``ValueError`` if ``df`` is ``None`` or empty."""
        if df is None:
            raise ValueError(f"{df_name} is None!")
        if df.empty:
            raise ValueError(f"{df_name} is empty!")

    def get_columns_of_type(self, types: set[FieldType]) -> list[str]:
        """Return the names of columns whose ``FieldType`` is in ``types``, in training column order."""
        return [f.name for f in self.evaluation_fields if f.training_field_features.type in types]

    def get_tabular_columns(self) -> list[str]:
        """Return the columns the tabular metrics score: categorical columns and ``get_numeric_columns``."""
        numeric = set(self.get_numeric_columns())
        return [
            f.name
            for f in self.evaluation_fields
            if f.training_field_features.type == FieldType.CATEGORICAL or f.name in numeric
        ]

    def get_numeric_columns(self) -> list[str]:
        """Return the ``NUMERIC`` columns whose training and synthetic copies both hold numbers.

        A copy holds other values only in DataFrames passed in directly, such as a synthetic INTEGER
        column with a value that isn't a whole number, which ``profile_frames`` leaves as written.
        No metric can compare such a column as numbers, so the tabular metrics leave it out.
        """
        return [
            f.name
            for f in self.evaluation_fields
            if f.training_field_features.type == FieldType.NUMERIC
            and is_numeric_dtype(self.training[f.name])
            and is_numeric_dtype(self.synthetic[f.name])
        ]

    def get_nominal_columns(self) -> list[str]:
        """Return categorical columns."""
        return self.get_columns_of_type({FieldType.CATEGORICAL})

    def get_text_columns(self) -> list[str]:
        """Return the TEXT columns that aren't categorical, which the text metrics score."""
        return self.get_columns_of_type({FieldType.TEXT})

    @model_validator(mode="after")
    def validate(self) -> Self:
        # Expected raw input data:
        # training
        # synthetic
        # test (optional)
        # column_statistics (optional)

        # Check that df's exist and are not empty
        EvaluationDatasets.check_dataframe(self.training, "Training")
        EvaluationDatasets.check_dataframe(self.synthetic, "Synthetic")

        field_types = {column.name: field_type(column) for column in self.dataset_profile.columns}

        # Make all the evaluation fields.
        column_statistics: dict[str, ColumnStatistics] = self.column_statistics if self.column_statistics else dict()
        evaluation_fields: list[EvaluationField] = []
        for col in self.training.columns:
            # Datetimes are written with the column's pattern, so the report shows values as the input wrote them.
            pattern = self.dataset_profile[str(col)].pattern
            evaluation_fields.append(
                EvaluationField.from_series(
                    name=col,
                    training=format_datetimes(self.training[col], pattern),
                    synthetic=format_datetimes(self.synthetic[col], pattern),
                    field_type=field_types[str(col)],
                    column_statistics=column_statistics.get(col),
                )
            )

        training_rows, training_cols = self.training.shape
        synthetic_rows, synthetic_cols = self.synthetic.shape
        memorized_lines = stats.count_memorized_lines(self.training, self.synthetic)

        self.training_rows = training_rows
        self.training_cols = training_cols
        self.synthetic_rows = synthetic_rows
        self.synthetic_cols = synthetic_cols
        self.memorized_lines = memorized_lines

        self.evaluation_fields = evaluation_fields
        return self

    @staticmethod
    def profile_frames(
        training: pd.DataFrame,
        synthetic: pd.DataFrame,
        test: pd.DataFrame | None,
        dataset_profile: DatasetProfile | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, DatasetProfile]:
        """Profile the training columns ``dataset_profile`` lacks, and give every frame the profile's value types.

        Types come from the training data, as a job's profile comes from its input. The synthetic
        and test frames are converted with the whole profile, as a job converts generated records,
        so all three hold the same value types. A value that doesn't convert, such as ``oops`` in a
        DECIMAL column, becomes blank.

        Returns:
            The training, synthetic and test frames, and a profile of every training column.
        """
        training, profile = build_profile(training, dataset_profile)
        synthetic = apply_value_types(synthetic, profile)
        test = None if test is None else apply_value_types(test, profile)
        return training, synthetic, test, profile

    @staticmethod
    def subsample_columns(
        training: pd.DataFrame,
        synthetic: pd.DataFrame,
        test: pd.DataFrame | None = None,
        target_column_count: int = DEFAULT_SQS_REPORT_COLUMNS,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
        """Reduce dataframes to shared columns, optionally subsampling columns.

        A fixed random seed ensures reproducible column selection across evaluation components.

        Args:
            training: Training dataframe.
            synthetic: Synthetic dataframe.
            test: Optional holdout dataframe.
            target_column_count: Maximum number of columns to keep.

        Returns:
            Tuple of (training, synthetic, test) dataframes restricted to the
            selected column set.

        Raises:
            ValueError: If training and synthetic share no columns.
        """
        # Check and subsample columns. Columns keep the training order: set order follows string hashes, which
        # change between processes, and attribute inference picks its quasi-identifiers by column order.
        synthetic_columns = set(synthetic.columns)
        shared_columns = [col for col in training.columns if col in synthetic_columns]
        if len(shared_columns) == 0:
            raise ValueError(
                "Training and Synthetic dataframes contain no columns in common. Please check dataframes for mismatch."
            )
        if target_column_count < len(shared_columns):
            logger.info(f"Found {len(shared_columns)} shared columns. Sampling down to {target_column_count} columns.")
            # Use a fixed seed for reproducibility. In particular, we want to sample the
            # same columns for correlation and everything else.
            r = random.Random()
            r.seed(2112)
            col_set = set(r.sample(shared_columns, k=target_column_count))
            selected_columns = [col for col in training.columns if col in col_set]
        else:
            # Even without sampling, we only want to use shared columns.
            selected_columns = shared_columns
        training = training.reindex(columns=selected_columns)
        synthetic = synthetic.reindex(columns=selected_columns)

        # Check and subsample test columns, or split out a test set if not provided.
        if test is not None and not test.empty:
            # The test split keeps the training split's columns, which are already sampled, in their order.
            test_columns = set(test.columns)
            test_shared_columns = [col for col in training.columns if col in test_columns]
            if len(test_shared_columns) == 0:
                raise ValueError(
                    "Test dataframe has no columns in common with Training and Synthetic dataframes. Please check dataframes for mismatch."
                )
            else:
                test = test.reindex(columns=test_shared_columns)

        return training, synthetic, test

    @staticmethod
    def subsample_rows(
        training: pd.DataFrame,
        synthetic: pd.DataFrame,
        target_record_count: int = DEFAULT_RECORD_COUNT,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Downsample both dataframes to at most ``target_record_count`` rows."""
        target_record_count = min(target_record_count, training.shape[0], synthetic.shape[0])
        if target_record_count < training.shape[0]:
            logger.info(f"Subsampling training data from {training.shape[0]} records to {target_record_count}.")
            training = training.sample(target_record_count, ignore_index=True, random_state=424242)
        if target_record_count < synthetic.shape[0]:
            logger.info(f"Subsampling synthetic data from {synthetic.shape[0]} records to {target_record_count}.")
            synthetic = synthetic.sample(target_record_count, ignore_index=True, random_state=424242)
        return training, synthetic

    @staticmethod
    def from_dataframes(
        training: pd.DataFrame,
        synthetic: pd.DataFrame,
        test: pd.DataFrame | None = None,
        column_statistics: dict[str, ColumnStatistics] | None = None,
        rows: int = DEFAULT_RECORD_COUNT,
        cols: int = DEFAULT_SQS_REPORT_COLUMNS,
        enable_sampling: bool = True,
        dataset_profile: DatasetProfile | None = None,
    ) -> EvaluationDatasets:
        """Build an ``EvaluationDatasets`` with optional column/row subsampling.

        This is the primary constructor for evaluation. It validates inputs,
        optionally subsamples columns and rows, then delegates to the
        Pydantic model validator which computes per-column evaluation fields.

        Args:
            training: Training dataframe.
            synthetic: Synthetic dataframe.
            test: Optional holdout dataframe for text-similarity and privacy metrics.
            column_statistics: Per-column PII entity metadata.
            rows: Target row count for subsampling.
            cols: Target column count for subsampling.
            enable_sampling: When ``False``, skip all subsampling.
            dataset_profile: The job's dataset profile. Columns it lacks, or every column when it is
                None, are profiled from ``training``.

        Returns:
            A fully initialized ``EvaluationDatasets``.
        """
        # Spot check df's before doing anything.
        EvaluationDatasets.check_dataframe(training, "Training")
        EvaluationDatasets.check_dataframe(synthetic, "Synthetic")
        # Every column's type comes from the profile; columns it lacks are profiled from the training data.
        training, synthetic, test, dataset_profile = EvaluationDatasets.profile_frames(
            training, synthetic, test, dataset_profile
        )

        # Sample while we have config params in hand.
        left_out_columns: dict[str, str] = {}
        if enable_sampling:
            all_training_columns = list(training.columns)
            training, synthetic_sampled, test = EvaluationDatasets.subsample_columns(training, synthetic, test, cols)
            kept = set(training.columns)
            left_out_columns = {
                str(column): (
                    "Not in the synthetic data"
                    if column not in synthetic.columns
                    else "Not picked when columns were sampled down to evaluation.sqs_report_columns"
                )
                for column in all_training_columns
                if column not in kept
            }
            training, synthetic = EvaluationDatasets.subsample_rows(training, synthetic_sampled, rows)

        return EvaluationDatasets(
            training=training,
            synthetic=synthetic,
            test=test,
            column_statistics=column_statistics,
            dataset_profile=dataset_profile,
            left_out_columns=left_out_columns,
        )
