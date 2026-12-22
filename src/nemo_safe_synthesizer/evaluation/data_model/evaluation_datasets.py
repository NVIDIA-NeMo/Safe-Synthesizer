# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import random
from typing import Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...config.evaluate import DEFAULT_RECORD_COUNT, DEFAULT_SQS_REPORT_COLUMNS
from ...data_processing.dataset_profile import DatasetProfile, format_datetimes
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
            "A profile of every training column, which gives each column's type. The frames hold its value types, "
            "as a job's splits and generated records do."
        ),
    )
    evaluation_fields: list[EvaluationField] = Field(
        default=list(), description="Per-column evaluation metadata and distribution scores."
    )
    left_out_columns: list[str] = Field(
        default_factory=list,
        description=(
            "Training columns left out of the sampled column table and standard quality metrics, in training "
            "order: those not picked when columns were sampled down to evaluation.sqs_report_columns."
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
        """Return columns that are categorical or numeric."""
        return self.get_columns_of_type({FieldType.CATEGORICAL, FieldType.NUMERIC})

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
    def subsample_columns(
        training: pd.DataFrame,
        synthetic: pd.DataFrame,
        test: pd.DataFrame | None = None,
        target_column_count: int = DEFAULT_SQS_REPORT_COLUMNS,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
        """Sample the training columns down to ``target_column_count``, and keep the same columns in every frame.

        The synthetic and test frames hold every training column, as ``from_dataframes`` gives them.
        A fixed random seed ensures reproducible column selection across evaluation components.

        Args:
            training: Training dataframe.
            synthetic: Synthetic dataframe.
            test: Optional holdout dataframe.
            target_column_count: Maximum number of columns to keep.

        Returns:
            Tuple of (training, synthetic, test) dataframes restricted to the
            selected column set.
        """
        # Columns keep the training order: set order follows string hashes, which change between processes, and
        # attribute inference picks its quasi-identifiers by column order.
        selected_columns = list(training.columns)
        if target_column_count < len(selected_columns):
            logger.info(f"Found {len(selected_columns)} columns. Sampling down to {target_column_count} columns.")
            # Use a fixed seed for reproducibility. In particular, we want to sample the
            # same columns for correlation and everything else.
            r = random.Random()
            r.seed(2112)
            col_set = set(r.sample(selected_columns, k=target_column_count))
            selected_columns = [col for col in training.columns if col in col_set]
        training = training[selected_columns]
        synthetic = synthetic[selected_columns]
        if test is not None and not test.empty:
            test = test[selected_columns]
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
        *,
        dataset_profile: DatasetProfile,
    ) -> EvaluationDatasets:
        """Build an ``EvaluationDatasets`` with optional column/row subsampling.

        This is the primary constructor for evaluation. It validates inputs,
        optionally subsamples columns and rows, then delegates to the
        Pydantic model validator which computes per-column evaluation fields.

        Args:
            training: Training dataframe.
            synthetic: Synthetic dataframe. A training column it lacks is scored as all blank, as in
                generated data whose records leave the column out.
            test: Optional holdout dataframe for text-similarity and privacy metrics.
            column_statistics: Per-column PII entity metadata.
            rows: Target row count for subsampling.
            cols: Target column count for subsampling.
            enable_sampling: When ``False``, skip all subsampling.
            dataset_profile: The job's dataset profile, with every training column. All three
                frames must hold its value types, as a job's splits and generated records do.

        Returns:
            A fully initialized ``EvaluationDatasets``.

        Raises:
            ValueError: If a frame is empty, or the training and synthetic data share no column.
        """
        # Spot check df's before doing anything.
        EvaluationDatasets.check_dataframe(training, "Training")
        EvaluationDatasets.check_dataframe(synthetic, "Synthetic")
        if training.columns.intersection(synthetic.columns).empty:
            raise ValueError("The training and synthetic data have no columns in common.")
        synthetic = with_training_columns(synthetic, training)
        test = None if test is None else with_training_columns(test, training)
        # Sample while we have config params in hand.
        left_out_columns: list[str] = []
        if enable_sampling:
            all_training_columns = list(training.columns)
            training, synthetic, test = EvaluationDatasets.subsample_columns(training, synthetic, test, cols)
            left_out_columns = [str(column) for column in all_training_columns if column not in training.columns]
            training, synthetic = EvaluationDatasets.subsample_rows(training, synthetic, rows)

        return EvaluationDatasets(
            training=training,
            synthetic=synthetic,
            test=test,
            column_statistics=column_statistics,
            dataset_profile=dataset_profile,
            left_out_columns=left_out_columns,
        )


def with_training_columns(frame: pd.DataFrame, training: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` with every training column first, in training order, and its other columns after them.

    A training column ``frame`` lacks is all blank, in the training column's dtype, as generated data
    holds a column its records leave out. Generated data already holds every training column, so a
    column is missing only from frames a caller passes to evaluation directly. Other columns, such
    as a timestamp column time-series training added, are kept.
    """
    blanks = {
        name: pd.Series(index=frame.index, dtype=training[name].dtype)
        for name in training.columns
        if name not in frame.columns
    }
    if blanks:
        frame = pd.concat([frame, pd.DataFrame(blanks, index=frame.index)], axis=1)
    others = [name for name in frame.columns if name not in training.columns]
    return frame[[*training.columns, *others]]
