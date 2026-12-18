# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Train/test splitting for evaluation holdout.

Provides two splitting strategies -- naive (random) and grouped (preserving
group membership) -- and a ``Holdout`` class that selects the appropriate
strategy based on pipeline configuration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from ..config.data import DEFAULT_HOLDOUT, MIN_HOLDOUT
from ..config.parameters import SafeSynthesizerParameters
from ..data_processing.validation import check_groupby_column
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
    groups: pd.Series, test_size: int | float, random_state: int | None = None
) -> RowPositions:
    """Pick training and test rows so that all rows sharing a group stay on the same side.

    Uses ``GroupShuffleSplit`` with 20 candidate splits and picks the one
    whose test-set size is closest to the requested ``test_size``.  If
    ``test_size`` exceeds the number of groups, equals 0, or equals 1, it
    falls back to ``DEFAULT_HOLDOUT``.

    Args:
        groups: The group column, one value per row; its name is the column name.
        test_size: Desired number of test rows (int) or fraction (float).
        random_state: Seed for reproducibility.

    Returns:
        Tuple of ``(training_positions, test_positions)``, or ``(all_positions, None)``
        if no valid grouped split could be produced.

    Raises:
        DataError: If ``groups`` contains missing values.
    """
    group_by = str(groups.name)
    check_groupby_column(groups.to_frame(name=group_by), group_by)

    n_groups = groups.nunique()
    if test_size > n_groups or test_size == 1 or test_size == 0:
        logger.info(
            f"test_size ({test_size}) is greater than number of groups ({n_groups}) or equals to 0 or 1. Proceeding with default test_size ({DEFAULT_HOLDOUT})."
        )
        test_size = DEFAULT_HOLDOUT
    splitter = GroupShuffleSplit(test_size=test_size, n_splits=20, random_state=random_state)
    if test_size > 1:
        aim_num_records = test_size
    else:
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

    The holdout size is resolved as follows:

      - If ``holdout < 1.0``, it is treated as a fraction of the input rows.
      - If ``holdout >= 1.0``, it is treated as an absolute row count.
      - The result is clamped to ``max_holdout`` and must be at least
        ``MIN_HOLDOUT`` rows.

    Args:
        config: Pipeline parameters providing ``holdout``, ``max_holdout``,
            ``group_training_examples_by``, and ``random_state``.
    """

    def __init__(self, config: SafeSynthesizerParameters):
        self.holdout = config.get("holdout")
        self.max_holdout = config.get("max_holdout")
        self.group_by = config.get("group_training_examples_by")
        self.random_state = config.get("random_state")

    def train_test_split(self, input_df: pd.DataFrame) -> DataFrameOptionalTuple:
        """Split the input dataframe into training and holdout test sets.

        Returns the full dataframe with no test set when holdout is disabled
        (``holdout == 0`` or ``max_holdout == 0``).

        Args:
            input_df: The full input dataframe to split.

        Returns:
            Tuple of ``(training_df, test_df)``, or ``(training_df, None)`` when
            holdout is disabled or the grouped split fails.

        Raises:
            ValueError: If the input dataframe has fewer than
                ``MIN_RECORDS_FOR_TEXT_AND_PRIVACY_METRICS`` rows or if the
                computed holdout is smaller than ``MIN_HOLDOUT``.
            ParameterError: If the configured ``group_by`` column is missing.
            DataError: If the configured ``group_by`` column contains missing
                values.
        """
        if not self.holdout or not self.max_holdout:
            return input_df, None

        # Check if the input dataset is large enough to hold out
        if len(input_df) < MIN_RECORDS_FOR_TEXT_AND_PRIVACY_METRICS:
            raise ValueError(
                INPUT_DATA_TOO_SMALL_ERROR,
            )

        holdout_val = self.holdout
        max_holdout_val = self.max_holdout
        if holdout_val is None or max_holdout_val is None:
            return input_df, None

        # Narrow from Unknown (Pydantic descriptor) so ty can check arithmetic.
        holdout: float | int = holdout_val
        max_holdout: float | int = max_holdout_val

        # Find the number of records to hold out
        if holdout < 1.0:
            final_holdout = len(input_df) * holdout
        else:
            final_holdout = holdout

        # Clip the number of records to hold out as needed. We always want an int at this point, do a cast.
        final_holdout = int(min(final_holdout, max_holdout))

        # Check that the holdout is at least 10 records
        if final_holdout < MIN_HOLDOUT:
            raise ValueError(
                HOLDOUT_TOO_SMALL_ERROR,
            )

        check_groupby_column(input_df, self.group_by)

        if self.group_by:
            training, test = grouped_train_test_split(
                input_df[self.group_by], test_size=final_holdout, random_state=self.random_state
            )
        else:
            training, test = naive_train_test_split(
                len(input_df), test_size=final_holdout, random_state=self.random_state
            )

        training_df = input_df.iloc[training].reset_index(drop=True)
        test_df = None if test is None else input_df.iloc[test].reset_index(drop=True)
        return (training_df, test_df)
