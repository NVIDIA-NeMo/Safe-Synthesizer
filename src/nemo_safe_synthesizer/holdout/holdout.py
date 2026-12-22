# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train/test splitting for evaluation holdout.

Provides two splitting strategies -- naive (random) and grouped (preserving
group membership) -- and a ``Holdout`` class that selects the appropriate
strategy based on pipeline configuration.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from ..config.data import MIN_HOLDOUT
from ..config.parameters import SafeSynthesizerParameters
from ..data_processing.validation import check_groupby_column
from ..errors import ParameterError
from ..observability import get_logger

MIN_RECORDS_FOR_TEXT_AND_PRIVACY_METRICS = 200

HOLDOUT_TOO_SMALL_ERROR = (
    f"Holdout dataset must have at least {MIN_HOLDOUT} records. Please increase the holdout or disable holdout."
)
INPUT_DATA_TOO_SMALL_ERROR = (
    f"Dataset must have at least {MIN_RECORDS_FOR_TEXT_AND_PRIVACY_METRICS} records to use holdout."
)

logger = get_logger(__name__)

DataFrameOptionalTuple = tuple[pd.DataFrame, pd.DataFrame | None]
RowPositions = tuple[np.ndarray, np.ndarray | None]


def naive_train_test_split(n_rows: int, test_size: float | int, random_state: int | None = None) -> RowPositions:
    """Pick random training and test rows out of ``n_rows`` rows.

    Uses ``sklearn.model_selection.train_test_split`` on the row positions, which picks
    the same rows in the same order as it would on a table of ``n_rows`` rows.

    Args:
        n_rows: Number of rows to split.
        test_size: Number of rows (int) or fraction (float) to hold out.
        random_state: Seed for reproducibility.

    Returns:
        Tuple of ``(training_positions, test_positions)``, or ``(all_positions, None)``
        when ``test_size`` is 0.
    """
    positions = np.arange(n_rows)
    if test_size == 0:
        return positions, None
    training, test = train_test_split(positions, test_size=test_size, random_state=random_state)
    return training, test


def grouped_train_test_split(
    groups: pd.Series, test_size: float, random_state: int | None = None, setting: str = "data.holdout"
) -> RowPositions:
    """Pick training and test rows so that all rows sharing a group stay on the same side.

    ``GroupShuffleSplit`` holds out ``test_size`` of the groups, rounded up to
    whole groups. Of 20 candidate splits, the one whose row count is closest to
    ``test_size`` of the rows is kept, which matters when groups differ in size.

    Args:
        groups: The group column, one value per row; its name is the column name.
        test_size: Fraction of groups to hold out, in ``(0, 1)``.
        random_state: Seed for reproducibility.
        setting: Config setting that ``test_size`` comes from, named in error messages.

    Returns:
        Tuple of ``(training_positions, test_positions)``, or ``(all_positions, None)``
        if no valid grouped split could be produced.

    Raises:
        ParameterError: If ``test_size`` is not in ``(0, 1)`` or would leave no
            group for training.
        DataError: If ``groups`` contains missing values.
    """
    if not 0 < test_size < 1:
        raise ParameterError(f"{setting} must be a fraction in (0, 1) to split grouped data, got {test_size}.")
    group_by = str(groups.name)
    check_groupby_column(groups.to_frame(name=group_by), group_by)
    n_groups = groups.nunique()
    # GroupShuffleSplit rounds the test groups up and trains on the rest.
    if n_groups - math.ceil(test_size * n_groups) < 1:
        raise ParameterError(
            f"{setting} of {test_size:g} holds out all {n_groups} groups, which leaves no group for training. "
            f"Use a smaller {setting} or data with more groups."
        )

    splitter = GroupShuffleSplit(test_size=test_size, n_splits=20, random_state=random_state)
    aim_num_records = round(len(groups) * test_size)
    best: tuple[np.ndarray, np.ndarray] | None = None
    for train_idx, test_idx in splitter.split(np.zeros(len(groups)), groups=groups):
        if best is None or abs(len(best[1]) - aim_num_records) > abs(len(test_idx) - aim_num_records):
            best = (train_idx, test_idx)
    if best is None or len(best[1]) == 0:
        logger.info("Failed to do grouped train/test split. Proceeding with original dataframe.")
        return np.arange(len(groups)), None
    return best


class Holdout:
    """Config-driven train/test splitter for the evaluation holdout set.

    Reads holdout parameters from the pipeline configuration and delegates
    to either ``naive_train_test_split`` or ``grouped_train_test_split``
    depending on whether a ``group_training_examples_by`` column is set.

    ``holdout`` is a fraction in ``[0, 1)``. Ungrouped data holds out that
    fraction of the rows, rounded down, and must hold out at least
    ``MIN_HOLDOUT`` rows. Grouped data holds out that fraction of the groups,
    rounded up to whole groups.

    Args:
        config: Pipeline parameters providing ``holdout``,
            ``group_training_examples_by``, and ``random_state``.
    """

    def __init__(self, config: SafeSynthesizerParameters):
        self.holdout = config.get("holdout")
        self.group_by = config.get("group_training_examples_by")
        self.random_state = config.get("random_state")

    def train_test_split(self, input_df: pd.DataFrame) -> DataFrameOptionalTuple:
        """Split the input dataframe into training and holdout test sets.

        Returns the full dataframe with no test set when ``holdout`` is 0.

        Args:
            input_df: The full input dataframe to split.

        Returns:
            Tuple of ``(training_df, test_df)``, or ``(training_df, None)`` when
            holdout is disabled or the grouped split fails.

        Raises:
            ValueError: If the input dataframe has fewer than
                ``MIN_RECORDS_FOR_TEXT_AND_PRIVACY_METRICS`` rows or if an
                ungrouped holdout has fewer than ``MIN_HOLDOUT`` rows.
            ParameterError: If the configured ``group_by`` column is missing or
                the holdout would leave no group for training.
            DataError: If the configured ``group_by`` column contains missing
                values.
        """
        holdout_val = self.holdout
        if not holdout_val:
            return input_df, None

        # Check if the input dataset is large enough to hold out
        if len(input_df) < MIN_RECORDS_FOR_TEXT_AND_PRIVACY_METRICS:
            raise ValueError(
                INPUT_DATA_TOO_SMALL_ERROR,
            )

        # Narrow from Unknown (Pydantic descriptor) so ty can check arithmetic.
        holdout: float = holdout_val
        check_groupby_column(input_df, self.group_by)

        if self.group_by:
            training, test = grouped_train_test_split(
                input_df[self.group_by], test_size=holdout, random_state=self.random_state
            )
        else:
            holdout_rows = int(len(input_df) * holdout)
            if holdout_rows < MIN_HOLDOUT:
                raise ValueError(HOLDOUT_TOO_SMALL_ERROR)
            training, test = naive_train_test_split(
                len(input_df), test_size=holdout_rows, random_state=self.random_state
            )

        training_df = input_df.iloc[training].reset_index(drop=True)
        test_df = None if test is None else input_df.iloc[test].reset_index(drop=True)
        return (training_df, test_df)
