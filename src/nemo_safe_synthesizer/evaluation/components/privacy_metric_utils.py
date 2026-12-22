# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

import pandas as pd
import torch
from tenacity import RetryError, Retrying, before_sleep_log, stop_after_attempt, wait_exponential

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from ...config.columns import ValueType
from ...config.replace_pii import EntityType
from ...data_processing.dataset_profile import DatasetProfile
from ...observability import get_logger

logger = get_logger(__name__)

SENTENCE_MODEL_NAME = "distiluse-base-multilingual-cased-v2"


def load_sentence_model() -> SentenceTransformer | None:
    """Load the sentence model that the text metrics and the privacy attacks embed text with.

    Downloads are retried with exponential backoff. ``MultimodalReport`` wraps this in
    ``functools.cache`` and passes it to each metric, so a report loads the model at most once.

    Returns:
        The model, or ``None`` when ``sentence_transformers`` isn't installed or the download keeps failing.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None

    try:
        for attempt in Retrying(
            # TODO(PLAT-2537): Temporarily increase retries, but we will bundle this model next, so download is not required.
            # Retry: 10 times, start with 1 second and increase by 2x each time, until 120 secs.
            # Retry timings: 1, 2, 4, 8, 16, 32, 64, 120, 120, 120. Total wait max: 367 seconds.
            stop=stop_after_attempt(10),
            wait=wait_exponential(max=120),
            before_sleep=before_sleep_log(logger, logging.WARNING),
        ):
            with attempt:
                return SentenceTransformer(SENTENCE_MODEL_NAME)
    except RetryError:
        return None
    return None


SentenceModelLoader = Callable[[], "SentenceTransformer | None"]


def column_roles(df: pd.DataFrame, dataset_profile: DatasetProfile) -> tuple[list[str], list[str], list[str]]:
    """Return the columns the privacy attacks compare as free text, as numbers and as labels, from the profile.

    Free text is a ``free_text`` column that isn't categorical. Numbers are INTEGER and DECIMAL
    columns that aren't categorical. Every other column, categorical columns and dates included,
    is a label. ``evaluate_quality`` plays no part, because the privacy attacks use every column.
    Every column of ``df`` must be in ``dataset_profile``.

    Returns:
        The free-text, numeric and label columns, each in ``df``'s column order.
    """
    text: list[str] = []
    numeric: list[str] = []
    label: list[str] = []
    for name in df.columns:
        column = dataset_profile[str(name)]
        if column.categorical:
            label.append(name)
        elif column.entity_type == EntityType.FREE_TEXT:
            text.append(name)
        elif column.value_type in (ValueType.INTEGER, ValueType.DECIMAL):
            numeric.append(name)
        else:
            label.append(name)
    return text, numeric, label


def divide_tabular_text(df: pd.DataFrame, text_fields: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``df`` into a tabular-only and a text-only DataFrame.

    Columns present in ``text_fields`` go into the text DataFrame; the
    remaining columns go into the tabular DataFrame.

    Args:
        df: Source DataFrame to split.
        text_fields: Column names to treat as text.

    Returns:
        A ``(tabular_df, text_df)`` tuple where ``tabular_df`` contains only
        the non-text columns and ``text_df`` contains only the text columns.
    """
    tabular_fields = [col for col in df.columns if col not in text_fields]
    return df.filter(tabular_fields), df.filter(text_fields)


def embed_text(df: pd.DataFrame, embedder: SentenceTransformer) -> pd.DataFrame:
    """Embed every text column in ``df`` and return a single averaged embedding per row.

    For each column the ``embedder`` produces a ``(n_rows, embed_dim)`` matrix.
    The per-column matrices are stacked and averaged across columns so that
    every column contributes equally to the final embedding.

    Args:
        df: DataFrame whose columns are all text to be embedded.
        embedder: Sentence-transformer model used to produce embeddings.

    Returns:
        Single-column DataFrame with column ``"embedding"`` whose values are
        1-D tensors of shape ``(embed_dim,)``.
    """
    embeddings = {}
    for col in df.columns:
        data = [str(r) for r in df[col].to_list()]
        embeddings[col] = torch.as_tensor(embedder.encode(data, show_progress_bar=False, convert_to_tensor=True))

    stacked = torch.stack([embeddings[col] for col in df.columns], dim=0)  # shape: (n_cols, n_rows, embed_dim)
    avg_embeddings = torch.mean(stacked, dim=0)  # shape: (n_rows, embed_dim)

    return pd.DataFrame({"embedding": list(avg_embeddings)})
