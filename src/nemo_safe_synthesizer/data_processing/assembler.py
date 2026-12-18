# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
import uuid
import zlib
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from datasets import Dataset, concatenate_datasets
from datasets.exceptions import DatasetGenerationError
from tqdm.auto import tqdm
from transformers import PreTrainedTokenizer

from .. import utils
from ..config.parameters import SafeSynthesizerParameters
from ..data_processing.record_utils import (
    extract_records_from_jsonl_string,
    records_to_jsonl,
)
from ..data_processing.stats import (
    RunningStatistics,
    Statistics,
)
from ..defaults import (
    DEFAULT_CACHE_PREFIX,
    DEFAULT_EXCLUDE_COLUMNS,
    PSEUDO_GROUP_COLUMN,
    TRAIN_SET_SIZE_BUFFER,
)
from ..errors import (
    GenerationError,
    ParameterError,
)
from ..holdout.holdout import grouped_train_test_split, naive_train_test_split
from ..llm.metadata import ModelMetadata, TimeSeriesGroupValue
from ..observability import get_logger
from .budget import NUM_SPECIAL_TOKENS, compute_max_new_tokens
from .prompt_tokens import encode_prompt_token_ids, wrap_sequence_token_ids

logger = get_logger(__name__)


GeneratorType = Generator[dict[str, list], None, None]


def _source_copy_names(columns: Sequence[str], data_columns: Sequence[str]) -> dict[str, str]:
    """Names for the copies of ``data_columns`` that shuffled passes re-serialize from.

    The copies keep tokenizer output and internal columns such as ``input_ids``,
    ``text``, and ``__row_idx`` from overwriting source values. The prefix grows
    until no column in ``columns`` starts with it, so a copy never overwrites a
    source column either.
    """
    prefix = "__nss_source__"
    while any(column.startswith(prefix) for column in columns):
        prefix = f"_{prefix}"
    return {column: f"{prefix}{column}" for column in data_columns}


def _record_fragments(records: Mapping[str, Sequence[object]], columns: Sequence[str]) -> dict[str, list[str]]:
    """The ``"name":value`` JSON fragment of every record for each column, formatted as ``records_to_jsonl`` does."""
    return {
        column: [
            line[1:-1] for line in extract_records_from_jsonl_string(records_to_jsonl({column: list(records[column])}))
        ]
        for column in columns
    }


def shuffled_records_jsonl(
    records: Mapping[str, Sequence[object]],
    columns: Sequence[str],
    seed: int,
    pass_index: int,
    fixed_leading: Sequence[str] = (),
    fixed_trailing: Sequence[str] = (),
) -> list[str]:
    """Serialize records as newline-terminated JSON with a seeded random column order per record.

    Conditional generation prompts the model with the requested values first and
    lets it write the remaining columns. Training on many column orders teaches
    the model to continue a record from any subset of its columns.

    Values are formatted exactly as ``records_to_jsonl`` formats them. Each column
    is serialized on its own, and the ``"name":value`` fragments are joined in the
    record's order. The order depends on the seed, the pass index, and the
    record's content, so it is reproducible and differs between passes.

    Some columns must keep a fixed position because generation depends on it.
    Columns in ``fixed_leading`` always come first, in the given order. Time-series
    training passes the group and timestamp columns here, for example
    ``["sensor_id", "timestamp"]``, because time-series generation starts every
    record with those values. Columns in ``fixed_trailing`` always come last.
    Flexible time-series training passes the end-of-sequence marker here, for
    example ``["_is_last_row"]``, because the model decides whether a sequence ends
    after it has written the rest of the row.

    Args:
        records: Columnar records, keyed by column name.
        columns: Columns to serialize, in their base order before shuffling.
        seed: Base seed for the column orders.
        pass_index: Training pass, so each pass draws new orders.
        fixed_leading: Columns that always come first, in this order.
        fixed_trailing: Columns that always come last, in this order.

    Returns:
        One newline-terminated JSON string per record.
    """
    fragments = _record_fragments(records, columns)
    leading = [column for column in fixed_leading if column in fragments]
    trailing = [column for column in fixed_trailing if column in fragments and column not in leading]
    shuffled = [column for column in columns if column not in leading and column not in trailing]
    num_records = len(fragments[columns[0]]) if columns else 0
    out = []
    for i in range(num_records):
        content = zlib.crc32("\x1f".join(fragments[column][i] for column in columns).encode("utf-8"))
        order = np.random.default_rng([seed, pass_index, content]).permutation(len(shuffled))
        record_columns = [*leading, *(shuffled[j] for j in order), *trailing]
        out.append("{" + ",".join(fragments[column][i] for column in record_columns) + "}\n")
    return out


def _get_max_tokens_action(rope_scaling_factor: float | None) -> str:
    """Build a user-facing suggestion message for resolving token-budget overflows.

    Returns different advice depending on whether the RoPE scaling factor
    can still be increased (<=5) or is already at maximum (6).

    Args:
        rope_scaling_factor: Current RoPE scaling factor, or None (treated as 1).

    Returns:
        Human-readable remediation string describing available options.
    """
    rsf = rope_scaling_factor if rope_scaling_factor is not None else 1
    if rsf <= 5:
        max_tokens_action = (
            "Training this model will require modifying your dataset and/or the model "
            "configuration. Consider increasing the rope_scaling_factor parameter "
            "(currently set to {rsf}, you could start by increasing "
            "to {rsf_plus_1} (must be an integer value between 1 and 6)), "
            "reducing the number of columns in your dataset, shortening the "
            "column names, filtering out rows with long text values, and/or "
            "reducing the number of rows per sequence if you are using the "
            "group_training_examples_by parameter."
        )
        return max_tokens_action.format(
            rsf=rsf,
            rsf_plus_1=rsf + 1,
        )
    else:
        max_tokens_action = (
            "Training this model will require modifying your dataset. "
            "The rope_scaling_factor is currently set to 6, which cannot be increased further. "
            "Consider reducing the number of columns in your dataset, shortening the "
            "column names, filtering out rows with long text values, and/or "
            "reducing the number of rows per sequence if you are using the "
            "group_training_examples_by parameter."
        )
        return max_tokens_action


def _maybe_add_row_indices(dataset: Dataset | None, column: str) -> Dataset | None:
    """Add a row index column to the dataset if it doesn't already exist.

    This function is idempotent - if the column already exists, the dataset
    is returned unchanged to avoid overwriting existing indices.

    Args:
        dataset: The dataset to add indices to, or None.
        column: The name of the column to add.

    Returns:
        The dataset with the index column added, or None if input was None.
    """
    if dataset is None:
        return None
    if column in dataset.column_names:
        return dataset
    return dataset.add_column(column, list(range(len(dataset))))


def _should_flush_example(
    prev_row_idx: int | None,
    row_idx: int,
    current_group_value: str | None,
    record_group: str,
    num_sequences: int,
    max_sequences: int | float,
    token_total: int,
    record_len: int,
    token_budget: int,
) -> bool:
    """Determine if the current example should be flushed.

    Args:
        prev_row_idx: Previous record's row index.
        row_idx: Current record's row index.
        current_group_value: Current example's group value.
        record_group: Current record's group value.
        num_sequences: Number of sequences in current example.
        max_sequences: Maximum sequences allowed per example.
        token_total: Current token count in example.
        record_len: Token count of current record.
        token_budget: Maximum tokens allowed for this example.

    Returns:
        True if example should be flushed before adding this record.
    """
    restart_boundary = prev_row_idx is not None and row_idx < prev_row_idx
    group_boundary = current_group_value is not None and record_group != current_group_value
    would_exceed_seq = num_sequences >= max_sequences
    would_exceed_tokens = token_total + record_len > token_budget

    return restart_boundary or group_boundary or would_exceed_seq or would_exceed_tokens


class Example:
    """A single training example containing a prompt and records.

    A training example consists of a prompt followed by one or more
    sequences of records, where each sequence is (optionally) enclosed
    by the BOS and EOS special tokens. Tokens from the prompt are masked
    with label ``-100`` so they are ignored during loss computation.

    Args:
        prompt: Schema prompt text prepended to every example.
        tokenizer: Tokenizer used to encode the prompt.
        metadata: Model metadata controlling special-token placement.
    """

    def __init__(
        self,
        prompt: str,
        tokenizer: PreTrainedTokenizer,
        metadata: ModelMetadata,
    ):
        self.prompt = prompt
        self.tokenizer = tokenizer
        self.metadata = metadata

        self.input_ids = encode_prompt_token_ids(
            prompt,
            tokenizer=self.tokenizer,
            prompt_config=self.metadata.prompt_config,
        )

        # We use -100 to ignore the prompt tokens when calculating the loss.
        self.labels = [-100] * len(self.input_ids)
        self.attention_mask = [1] * len(self.input_ids)

        self.num_sequences = 0

    @property
    def num_tokens(self) -> int:
        """Total number of tokens in this example (prompt + all sequences)."""
        return len(self.input_ids)

    def add_sequence(self, seq: dict[str, list[int]], add_special_tokens: bool = True) -> None:
        """Add a sequence of records to the example.

        Args:
            seq: Dictionary containing 'input_ids' and 'attention_mask' for the sequence.
            add_special_tokens: Whether to add special tokens to the sequence.

        Raises:
            GenerationError: If the number of tokens in the example exceeds the context length.
        """
        input_ids = (
            wrap_sequence_token_ids(
                seq["input_ids"],
                prompt_config=self.metadata.prompt_config,
                include_eos=True,
            )
            if add_special_tokens
            else seq["input_ids"]
        )
        attention_mask = [1] + seq["attention_mask"] + [1] if add_special_tokens else seq["attention_mask"]
        self.input_ids.extend(input_ids)
        self.attention_mask.extend(attention_mask)
        self.labels.extend(input_ids)
        self.num_sequences += 1

        if self.num_tokens > self.metadata.max_seq_length:
            max_tokens_action = _get_max_tokens_action(self.metadata.rope_scaling_factor)
            msg = f"The number of tokens in an example exceeds the available context length. {max_tokens_action}"
            raise GenerationError(msg)

    def to_dict(self) -> dict[str, list]:
        """Convert the example to a dictionary format suitable for training.

        Returns:
            A dictionary containing ``input_ids``, ``attention_mask``, and ``labels``.
        """
        return {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "labels": self.labels,
        }


@dataclass
class TrainingExamples:
    """Container for managing a dataset of training examples.

    Attributes:
        train: 🤗 Dataset of the training examples.
        stats: Running statistics calculated during example construction.
        test: 🤗 Dataset of the test examples, if available.
    """

    train: Dataset
    stats: dict[str, Statistics]
    test: Dataset | None = None


class TrainingExampleAssembler(ABC):
    """Base class for assembling LLM training examples.

    Subclasses of this class are responsible for converting a dataset into a
    format suitable for training / fine-tuning LLMs.

    Args:
        dataset: Dataset to be processed.
        tokenizer: Tokenizer used for tokenizing the dataset records.
        metadata: Internal training configuration, e.g., prompt template,
            bos/eos tokens, and where to use them.
        keep_columns: List of columns to keep in the tokenized dataset. This is useful
            if you need certain fields for subsequent processing (e.g., grouping).
        test_size: Absolute number of records you want in the test set. If None
            or 0, there will be no test set and hence no evaluation during training.
        cache_file_path: Path to store the cached dataset for efficient data access.
        seed: Seed for the random number generator and train-test split.
        shuffle_column_order: Write every record with its columns in a seeded
            random order, drawn again for each training pass. Columns in
            ``_fixed_leading_columns`` keep their place at the front and columns in
            ``_fixed_trailing_columns`` at the end.
        column_order_seed: Seed for the column orders.
    """

    _fixed_leading_columns: tuple[str, ...] = ()
    """Columns that stay first, in order, when ``shuffle_column_order`` is set."""

    _fixed_trailing_columns: tuple[str, ...] = ()
    """Columns that stay last, in order, when ``shuffle_column_order`` is set."""

    def __init__(
        self,
        dataset: Dataset,
        tokenizer: PreTrainedTokenizer,
        metadata: ModelMetadata,
        keep_columns: list[str] | None = None,
        test_size: int | None = None,
        cache_file_path: str | Path | None = None,
        seed: int | None = None,  # TODO: probably should include with metadata!
        *args,
        shuffle_column_order: bool = False,
        column_order_seed: int | None = None,
        **kwargs,
    ):
        self.shuffle_column_order = shuffle_column_order
        self._column_order_seed = column_order_seed or 0
        self._source_copies: dict[str, str] = {}
        if test_size is not None and test_size > 0 and test_size > len(dataset) - TRAIN_SET_SIZE_BUFFER:
            msg = (
                "The test set size is too large compared to the input dataset. You must "
                f"have `test_set_size < len(dataset) - {TRAIN_SET_SIZE_BUFFER} records`. "
                f"You gave `test_set_size = {test_size}` and `len(dataset) = {len(dataset)}`. "
                "Please reduce the test set size or provide a larger dataset."
            )
            raise ParameterError(msg)

        self.metadata = metadata
        self.tokenizer = tokenizer
        self.stats = defaultdict(RunningStatistics)
        self.stats_val = defaultdict(RunningStatistics)
        # adding this extra instead of "" due to hf datasets being weird about the cache path parent dirs -
        # it's erroring out when we pass an empty string, with a 'filenotfound' error.
        fp = Path(cache_file_path) if cache_file_path else Path.cwd()
        self.cache_file_path = fp / f"{DEFAULT_CACHE_PREFIX}_{uuid.uuid4().hex[:5]}"
        self.test_size = test_size
        self.keep_columns = keep_columns or []
        self.seed = seed
        self._window_rng = None

        self.schema_prompt = utils.create_schema_prompt(
            dataset.column_names,
            instruction=metadata.instruction,
            prompt_template=metadata.prompt_config.template,
        )

        # The prompt IDs attribute does *not* include special tokens.
        self.schema_prompt_ids: list[int] = tokenizer(self.schema_prompt, add_special_tokens=False)["input_ids"]

        self.tokenized_records = self._tokenize_dataset(dataset, keep_columns)
        processed_dataset = self._preprocess_before_splitting(self.tokenized_records)
        self._apply_train_test_split(processed_dataset)

    @abstractmethod
    def _preprocess_before_splitting(self, tokenized_records: Dataset) -> Dataset:
        """Use case-specific processing before splitting the dataset.

        Example processing is ordering and grouping the records before splitting.
        Standard tabular data without any grouping does not need to perform
        any processing before splitting.
        """

    @abstractmethod
    def assemble_training_examples(self, data_fraction: float = 1.0) -> TrainingExamples:
        """Build examples from the tokenized dataset.

        Args:
            data_fraction: Fraction of the dataset to use for example generation.

        Returns:
            TrainingExamples object containing a 🤗 Dataset objects for the train
            and test set of examples, as well as an object with associated statistics.
        """

    @property
    @abstractmethod
    def num_records_train(self) -> int:
        """Number of records in the training split."""
        ...

    @property
    @abstractmethod
    def num_records_validation(self) -> int:
        """Number of records in the validation split."""
        ...

    @property
    def num_records_total(self) -> int:
        """Total number of records across training and validation splits."""
        return self.num_records_train + self.num_records_validation

    @classmethod
    def from_data(
        cls,
        dataset: Dataset,
        tokenizer: PreTrainedTokenizer,
        metadata: ModelMetadata,
        config: SafeSynthesizerParameters,
        test_size: int | None = None,
        seed: int | None = None,
        cache_file_path: str | Path | None = None,
        keep_columns: list[str] | None = None,
        **kwargs,
    ) -> GroupedDataExampleAssembler | TabularDataExampleAssembler | SequentialExampleAssembler:
        """Select and construct the appropriate assembler subclass from config.

        Returns a ``SequentialExampleAssembler`` for time-series data, a
        ``GroupedDataExampleAssembler`` when ``group_training_examples_by``
        is set, or a ``TabularDataExampleAssembler`` otherwise.

        Args:
            dataset: A HuggingFace ``datasets.Dataset`` of tabular records to
                assemble training examples from.
            tokenizer: Tokenizer used for encoding records.
            metadata: Model metadata (prompt config, sequence lengths, etc.).
            config: Full pipeline configuration used to determine the assembler type.
            test_size: Fraction of the dataset to reserve for validation (0 <= test_size < 1).
            seed: Random seed for reproducibility.
            cache_file_path: Path for caching intermediate datasets.
            keep_columns: Columns to preserve through tokenization.
            **kwargs: Forwarded to the chosen assembler constructor.

        Returns:
            An assembler instance appropriate for the data type described by ``config``.
        """
        kwargs = {
            "shuffle_column_order": config.training.use_shuffled_order,
            "column_order_seed": config.training.seed,
            **kwargs,
        }
        if config.time_series.is_timeseries:
            # group_by and order_by should be set by timeseries preprocessing
            # (adds pseudo-group if needed, sets order_by to timestamp column)
            group_by = config.data.group_training_examples_by
            order_by = config.data.order_training_examples_by
            if group_by is None or order_by is None:  # for type checking
                raise RuntimeError("Internal error: group_by and order_by should be set by timeseries preprocessing")

            return SequentialExampleAssembler(
                group_training_examples_by=group_by,
                order_training_examples_by=order_by,
                dataset=dataset,
                tokenizer=tokenizer,
                metadata=metadata,
                config=config,
                test_size=config.training.validation_ratio,
                seed=seed,
                cache_file_path=cache_file_path,
                keep_columns=keep_columns,
                **kwargs,
            )

        if config.data.group_training_examples_by is not None:
            return GroupedDataExampleAssembler(
                group_training_examples_by=config.data.group_training_examples_by,
                order_training_examples_by=config.data.order_training_examples_by,
                dataset=dataset,
                tokenizer=tokenizer,
                metadata=metadata,
                test_size=config.training.validation_ratio,
                seed=seed,
                cache_file_path=cache_file_path,
                keep_columns=keep_columns,
                **kwargs,
            )
        else:
            return TabularDataExampleAssembler(
                dataset=dataset,
                tokenizer=tokenizer,
                metadata=metadata,
                test_size=config.training.validation_ratio,
                seed=seed,
                cache_file_path=cache_file_path,
                keep_columns=keep_columns,
                **kwargs,
            )

    @staticmethod
    def _convert_records_to_jsonl(
        records: dict[str, list],
        exclude_columns: Sequence[str] | None = None,
    ) -> dict[str, list[str]]:
        """Convert columnar records to JSONL and return newline-terminated strings.

        Args:
            records: Dictionary of column names to list of values.
            exclude_columns: Column names to exclude from JSONL output (e.g.,
                internal columns like the pseudo-group column).

        Returns:
            Dictionary with a single ``text`` key mapping to a list of
            newline-terminated JSONL strings, one per record.
        """
        if exclude_columns:
            records = {k: v for k, v in records.items() if k not in exclude_columns}
        jsonl = records_to_jsonl(records)
        return {"text": [f"{r}\n" for r in extract_records_from_jsonl_string(jsonl)]}

    def _apply_train_test_split(self, dataset: Dataset) -> None:
        """Split the dataset into training and test sets."""
        if self.test_size is not None and self.test_size > 0:
            training_df, test_df = naive_train_test_split(
                cast(pd.DataFrame, dataset.to_pandas()), test_size=self.test_size, random_state=self.seed
            )
            self.training_dataset = Dataset.from_pandas(training_df)
            assert test_df is not None
            self.validation_dataset = Dataset.from_pandas(test_df)
            self.validation_dataset.info.description += "is_val"

        else:
            self.training_dataset = dataset
            self.validation_dataset = None

    def _order_records(self, dataset: Dataset, order_by: str) -> Dataset:
        """Order the tokenized records in the dataset by the specified column."""
        logger.info(f"Sorting dataset by '{order_by}'")
        return dataset.sort(order_by)

    def _tokenize_records(self, records: dict[str, list], pass_index: int = 0) -> dict[str, list]:
        """Tokenize the records in the dataset and return as a dict of lists.

        Args:
            records: Columnar batch of records.
            pass_index: Training pass whose shuffled column orders to use. Only
                pass 0 updates ``tokens_per_record``, so re-tokenized passes do
                not count the same records again.
        """
        if len(self.schema_prompt_ids) > self.metadata.max_seq_length:
            max_tokens_action = _get_max_tokens_action(self.metadata.rope_scaling_factor)
            msg = (
                "The dataset schema requires more tokens than the max length of the model. "
                "This likely means that the table is too wide to be used with this model. "
                f"{max_tokens_action}"
            )
            raise GenerationError(msg)
        record_jsonl = self._records_to_text(dict(records), pass_index)
        tokenized = self.tokenizer(record_jsonl["text"], add_special_tokens=False)

        max_new_tokens = compute_max_new_tokens(self.schema_prompt_ids, self.metadata.max_seq_length)
        for ids in tokenized["input_ids"]:
            if len(ids) > max_new_tokens:
                max_tokens_action = _get_max_tokens_action(self.metadata.rope_scaling_factor)
                msg = (
                    "At least one record requires more tokens than fit in the "
                    f"available context length. {max_tokens_action}"
                )
                raise GenerationError(msg)
            if pass_index == 0:
                self.stats["tokens_per_record"].update(len(ids))
        tokenized.update({"text": record_jsonl["text"]})
        return tokenized

    def _records_to_text(self, records: dict[str, list], pass_index: int = 0) -> dict[str, list[str]]:
        """Serialize a batch of columnar records to newline-terminated JSONL strings.

        With ``shuffle_column_order``, pass 0 reads the source columns and later
        passes read the copies kept under reserved names.
        """
        if self.shuffle_column_order:
            source = records if pass_index == 0 else {c: records[copy] for c, copy in self._source_copies.items()}
            return {
                "text": shuffled_records_jsonl(
                    source,
                    list(self._source_copies),
                    seed=self._column_order_seed,
                    pass_index=pass_index,
                    fixed_leading=self._fixed_leading_columns,
                    fixed_trailing=self._fixed_trailing_columns,
                )
            }
        # Exclude pseudo-group column from JSONL so the model never sees it
        return self._convert_records_to_jsonl(records, exclude_columns=DEFAULT_EXCLUDE_COLUMNS)

    def _retokenize_for_pass(self, dataset: Dataset, pass_index: int) -> Dataset:
        """Tokenize the records of ``dataset`` again with the column orders of training pass ``pass_index``."""
        return dataset.map(
            self._tokenize_records,
            batched=True,
            fn_kwargs={"pass_index": pass_index},
            desc=f"Tokenizing records for pass {pass_index + 1}",
            cache_file_name=str(self.cache_file_path.with_suffix(f".pass{pass_index}.tokens.arrow")),
            new_fingerprint=f"{dataset._fingerprint}-column-order-pass{pass_index}",
        )

    def _tokenize_dataset(self, dataset: Dataset, keep_columns: list[str] | None = None) -> Dataset:
        """Tokenize the records in the dataset.

        Args:
            dataset: 🤗 Dataset object to be tokenized.
            keep_columns: List of columns to keep in the dataset. This is useful if
                you need certain fields for subsequent processing (e.g., grouping).

        Returns:
            The tokenized Dataset object.
        """
        keep_columns = keep_columns or []
        logger.info("Tokenizing records")

        # Ensure the cache directory exists, which apparently is required
        # for datasets>=3 ?
        cache_dir = self.cache_file_path.parent
        if "is_val" in dataset.info.description:
            cache_file = str(self.cache_file_path.with_suffix(".val.tokens.arrow"))
        else:
            cache_file = str(self.cache_file_path.with_suffix(".tokens.arrow"))
        os.makedirs(cache_dir, exist_ok=True)

        if self.shuffle_column_order:
            data_columns = [c for c in dataset.column_names if c not in DEFAULT_EXCLUDE_COLUMNS]
            self._source_copies = _source_copy_names(dataset.column_names, data_columns)
            # Copies made before the map keep the source features. Copies returned from the map would
            # take their type from the first batch, which fails later if that batch is all null.
            copies = dataset.select_columns(data_columns).rename_columns(self._source_copies)
            dataset = concatenate_datasets([dataset, copies], axis=1)
            keep_columns = [*keep_columns, *self._source_copies.values()]

        return dataset.map(
            self._tokenize_records,
            batched=True,
            desc="Tokenizing records",
            cache_file_name=cache_file,
            remove_columns=[c for c in dataset.column_names if c not in keep_columns],
        )

    def _run_example_generation(self, generator: Callable, dataset: Dataset, **generator_kwargs: object) -> Dataset:
        """Run a generator function to produce a dataset of training examples.

        Args:
            generator: Generator callable that yields example dicts from a dataset.
            dataset: Input dataset passed to ``generator`` via ``gen_kwargs``.
            **generator_kwargs: Additional keyword arguments passed to ``generator``.

        Returns:
            A dataset built from the yielded example dictionaries.

        Raises:
            GenerationError: If the underlying generator raises ``DatasetGenerationError``.
        """
        try:
            return Dataset.from_generator(
                generator=generator,
                gen_kwargs={"dataset": dataset, **generator_kwargs},
                cache_dir=str(self.cache_file_path),
                # Without a fingerprint, datasets hashes the bound generator, which pickles this
                # assembler and its tokenizer on every call. The cache directory is unique to this
                # assembler, so a fresh ID per call cannot collide with another run's cache.
                fingerprint=uuid.uuid4().hex,
            )
        except DatasetGenerationError as err:
            raise GenerationError("The generator provided for dataset generation ran into errors.") from err


class TabularDataExampleAssembler(TrainingExampleAssembler):
    """Assembler for standard tabular (non-grouped, non-sequential) data.

    Records are shuffled and packed into examples that fill the model's
    context window. Each example contains a single sequence of concatenated
    records enclosed by BOS/EOS tokens.

    With ``shuffle_column_order``, every record is written with its columns in
    a random order, drawn again for each training pass.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def _dataset_for_pass(self, dataset: Dataset, pass_index: int) -> Dataset:
        """The tokenized records for one training pass. Shuffled column orders are drawn again for each pass."""
        if not self.shuffle_column_order or pass_index == 0:
            return dataset
        return self._retokenize_for_pass(dataset, pass_index)

    @property
    def num_records_train(self) -> int:
        """Number of records in the training split."""
        return len(self.training_dataset)

    @property
    def num_records_validation(self) -> int:
        """Number of records in the validation split."""
        return 0 if self.validation_dataset is None else len(self.validation_dataset)

    def _preprocess_before_splitting(self, tokenized_records: Dataset) -> Dataset:
        """Tabular data examples do not require any preprocessing before splitting."""
        return tokenized_records

    def _fill_context_with_records_generator(self, dataset: Dataset) -> GeneratorType:
        """Pack records into examples that fill the available context window.

        Each example consists of a prompt followed by a single sequence of
        concatenated records, enclosed by BOS and EOS special tokens. A new
        example is flushed when adding the next record would exceed the token
        budget or ``max_sequences_per_example`` is reached.

        Args:
            dataset: Tokenized HF dataset to assemble examples from.

        Yields:
            Dictionary with ``input_ids``, ``attention_mask``, and ``labels``
            for one training example.
        """
        num_rows = len(dataset)
        max_new_tokens = self.metadata.max_seq_length - len(self.schema_prompt_ids)
        # Both the prompt and the records are enclosed by special tokens.
        # TODO: 2 * num_special_tokens may not be a valid assumption
        max_new_tokens -= 2 * NUM_SPECIAL_TOKENS
        num_sequences = 0

        i = 0
        num_examples = 0
        update_interval = max(1, num_rows // 20)

        for j in range(1, len(dataset) + 1):
            if j % update_interval == 0:
                logger.info(f"Assembling examples: {j}/{num_rows} records")
            num_sequences += 1
            # If
            # 1) this is the last record or
            # 2) we have already added `max_sequences_per_example` records to the example or
            # 3) adding the next record would exceed the max length
            # the next record would exceed the max length, yield the
            # example.
            if (
                j == len(dataset)
                or num_sequences == self.metadata.max_sequences_per_example
                or (sum(len(ids) for ids in dataset[i : j + 1]["input_ids"]) > max_new_tokens)
            ):
                # Each example will fill the entire available context window.
                example = Example(
                    prompt=self.schema_prompt,
                    tokenizer=self.tokenizer,
                    metadata=self.metadata,
                )
                input_ids = dataset[i:j]["input_ids"]
                attention_mask = dataset[i:j]["attention_mask"]

                example.add_sequence(
                    {
                        "input_ids": list(chain(*input_ids)),
                        "attention_mask": list(chain(*attention_mask)),
                    }
                )
                # Track stats for train and val sets separately, but will only report combined stats
                if "is_val" in dataset.info.description:
                    stats = self.stats_val
                else:
                    stats = self.stats
                stats["records_per_example"].update(len(input_ids))
                stats["tokens_per_example"].update(example.num_tokens)
                yield example.to_dict()

                i = j
                num_examples += 1
                num_sequences = 0

    def _prepare_dataset_for_training(
        self, dataset: Dataset | None, data_fraction: float, rng: np.random.Generator
    ) -> Dataset | None:
        """Prepare a dataset for training by shuffling and potentially duplicating it.

        For training datasets, the data can be duplicated based on ``data_fraction``
        (values > 1 produce multiple shuffled copies). For validation datasets, the
        data is shuffled once without duplication.

        Args:
            dataset: The input dataset to prepare, or None.
            data_fraction: Fraction of the dataset to use. Values > 1 duplicate
                the training data multiple times. Ignored for validation datasets.
            rng: NumPy random generator used for shuffling.

        Returns:
            A dataset of assembled training examples, or None if ``dataset`` is None.
        """
        if dataset is None:
            return None

        ds_list = []
        decimal, integer = math.modf(data_fraction)

        # Build up integer part of shuffled dataset.
        if "is_val" in dataset.info.description:
            # we do not need to duplicate the dataset for test set
            ds_list.append(dataset.shuffle(generator=rng))
        else:
            for pass_index in range(int(integer)):
                ds_list.append(self._dataset_for_pass(dataset, pass_index).shuffle(generator=rng))

            # If there is a decimal part, add shuffled subset of the dataset.
            if decimal > 0:
                partial = self._dataset_for_pass(dataset, int(integer)).shuffle(generator=rng)
                ds_list.append(partial.select(range(math.ceil(decimal * len(dataset)))))

        # Flattening indices rewrites to disk and speeds up subsequent data access.
        processed_dataset = concatenate_datasets(ds_list).flatten_indices()
        res = self._run_example_generation(self._fill_context_with_records_generator, processed_dataset)
        return res

    def assemble_training_examples(self, data_fraction: float = 1.0) -> TrainingExamples:
        """Build examples with randomly shuffled records.

        Args:
            data_fraction: Fraction of the dataset to use for example generation.

        Returns:
            TrainingExamples object containing a 🤗 Dataset objects for the train
            and test set of examples, as well as an object with associated statistics.
        """
        logger.info(
            f"Assembling examples from {data_fraction:.1%} of the input records",
        )

        rng = utils.get_random_number_generator(self.seed)
        # Process both training and test datasets
        training_dataset = self._prepare_dataset_for_training(self.training_dataset, data_fraction, rng)
        validation_dataset = self._prepare_dataset_for_training(self.validation_dataset, 1.0, rng)

        assert training_dataset is not None
        examples = TrainingExamples(
            train=training_dataset,
            test=validation_dataset,
            stats={
                "tokens_per_record": self.stats["tokens_per_record"],
                "tokens_per_example": self.stats["tokens_per_example"],
                "records_per_example": self.stats["records_per_example"],
            },
        )

        utils.log_training_example_stats(examples.stats)

        return examples


class SequentialExampleAssembler(TabularDataExampleAssembler):
    """Assembler for sequential/time series data that preserves record ordering.

    This assembler extends TabularDataExampleAssembler to handle time series and other
    sequential data where record order is semantically meaningful. Unlike the base class
    which shuffles records, this assembler maintains chronological order within groups
    and ensures each training example contains records from only one group.

    Key Concepts:
        - Order Preservation: Records are never shuffled. Within each group, records
          maintain their original order (typically chronological by timestamp).
        - Single-Group Examples: Each training example contains records from exactly
          one group. This ensures the model learns patterns within a group's sequence
          without cross-group contamination.
        - Sequence Continuation: When a group's records span multiple examples, the
          sequence continues naturally across example boundaries. The model sees
          (example1: records 0-99) then (example2: records 100-199) for the same group.
        - Pseudo-Group Handling: When no group column is specified, preprocessing
          adds a PSEUDO_GROUP_COLUMN so ungrouped time series is treated as a single
          group. This unifies the grouped and ungrouped code paths.
        - Group Registry: Typed group values are stored in model metadata so
          generation can initialize one stream per training group without
          copying training records into prompts.

    Processing Flow:
        1. Initialization:
           a. Validate that group and order columns exist in dataset
           b. Reorder columns: group_by first, order_by second, then rest
           c. Build keep_columns list to preserve group/order through tokenization
           d. Override schema_prompt to exclude PSEUDO_GROUP_COLUMN from visible schema

        2. Train/Test Split (_apply_grouped_train_test_split):
           a. Split along group boundaries using GroupShuffleSplit
           b. Entire groups go to train OR validation, never split across
           c. Re-sort after split (GroupShuffleSplit shuffles indices)
           d. Add row indices column for detecting dataset restart boundaries

        3. Dataset Preparation (_prepare_dataset_for_training):
           a. For data_fraction > 1, concatenate multiple passes of the dataset
              (no shuffling, just sequential duplication)
           b. Run example generation via _fill_context_with_records_generator

        4. Example Generation (_fill_context_with_records_generator):
           a. Iterate through records sequentially
           b. Track token budget per example (randomized between MIN/MAX_FILL_RATIO)
           c. Flush example when any boundary condition is met:
              - Group changes (record_group != current_group_value)
              - Dataset restarts (row_idx < prev_row_idx, from duplication wrap)
              - Token budget exceeded
              - Max sequences per example reached
           d. Each flushed example becomes one training sample

    Args:
        dataset: A HuggingFace ``datasets.Dataset`` of tabular records.
            Must contain the columns specified by ``group_training_examples_by``
            and ``order_training_examples_by``.
        tokenizer: Tokenizer used for encoding records.
        metadata: Model metadata containing prompt config, sequence lengths, etc.
        group_training_examples_by: Column to group training examples by.
            For time series without explicit grouping, this is set to
            ``PSEUDO_GROUP_COLUMN`` by the preprocessing step.
        order_training_examples_by: Column to order records within groups.
        keep_columns: Columns to preserve through tokenization.
        **kwargs: Additional arguments forwarded to
            ``TabularDataExampleAssembler``.

    Attributes:
        group_by_column: Column name used to group records. For time series,
            this might be ``device_id``, ``customer_id``, etc. For ungrouped data,
            this is ``PSEUDO_GROUP_COLUMN`` added during preprocessing.
        order_by_column: Column name used to order records within groups.
            Typically a timestamp column for time series data.

    Example:
        For a dataset with 2 groups (A, B) and records ordered by timestamp:

        - Group A: records a1, a2, a3, a4, a5
        - Group B: records b1, b2, b3, b4

        With token budget fitting ~3 records per example, output might be:

        - Example 1: [a1, a2, a3] (group A)
        - Example 2: [a4, a5] (group A, continues sequence)
        - Example 3: [b1, b2, b3] (group B)
        - Example 4: [b4] (group B, continues sequence)

        Note: Examples never mix groups (no [a1, a2, b1]).
    """

    _ROW_INDEX_COLUMN = "__row_idx"
    """Internal column added to track original row positions. Used to detect
    dataset restart boundaries when ``data_fraction > 1`` causes duplication
    (row index wraps from N back to 0)."""

    _MIN_FILL_RATIO = 0.7
    """Minimum token fill ratio for examples. Each example's token budget is
    sampled uniformly between ``_MIN_FILL_RATIO`` and ``_MAX_FILL_RATIO``
    times ``max_new_tokens``."""

    _MAX_FILL_RATIO = 1.0
    """Maximum token fill ratio for examples."""

    def __init__(
        self,
        dataset: Dataset,
        tokenizer: PreTrainedTokenizer,
        metadata: ModelMetadata,
        *,
        group_training_examples_by: str,
        order_training_examples_by: str,
        keep_columns: list[str] | None = None,
        **kwargs,
    ):
        self.group_by_column = group_training_examples_by
        self.order_by_column = order_training_examples_by
        # Time-series prompts start every record with the group and step values.
        self._fixed_leading_columns = tuple(
            column for column in (self.group_by_column, self.order_by_column) if column != PSEUDO_GROUP_COLUMN
        )
        # Flexible routing decides whether a row ends its group after the whole row, so the marker stays last.
        timeseries_metadata = metadata.timeseries_metadata
        if timeseries_metadata is not None and timeseries_metadata.flexible is not None:
            self._fixed_trailing_columns = (timeseries_metadata.flexible.marker_column,)

        dataset = self._reorder_columns(dataset)
        keep_columns = self._build_keep_columns(keep_columns)

        super().__init__(
            dataset=dataset,
            tokenizer=tokenizer,
            metadata=metadata,
            keep_columns=keep_columns,
            **kwargs,
        )

        self._build_schema_prompt_excluding_pseudo_group(dataset, metadata, tokenizer)

    def _reorder_columns(self, dataset: Dataset) -> Dataset:
        """Reorder columns: group_by first, order_by second, then the rest.

        Args:
            dataset: The dataset to reorder.

        Returns:
            Dataset with reordered columns.
        """
        current_columns = list(dataset.column_names)
        self._require_column(current_columns, self.group_by_column, role="Group by")
        self._require_column(current_columns, self.order_by_column, role="Order by")

        reordered_columns = [self.group_by_column]
        current_columns.remove(self.group_by_column)

        if self.order_by_column in current_columns:
            reordered_columns.append(self.order_by_column)
            current_columns.remove(self.order_by_column)

        reordered_columns.extend(current_columns)
        return dataset.select_columns(reordered_columns)

    @staticmethod
    def _require_column(columns: list[str], column: str, *, role: str) -> None:
        """Raise a user-facing error when direct Dataset callers skip preflight."""
        if column not in columns:
            raise ParameterError(f"{role} column '{column}' not found in input dataset columns.")

    def _build_keep_columns(self, keep_columns: list[str] | None) -> list[str]:
        """Build list of columns to preserve through tokenization.

        Args:
            keep_columns: Optional list of columns to keep.

        Returns:
            List with group and order columns added if not present.
        """
        keep_columns = list(keep_columns or [])
        if self.group_by_column not in keep_columns:
            keep_columns.append(self.group_by_column)
        if self.order_by_column not in keep_columns:
            keep_columns.append(self.order_by_column)
        return keep_columns

    def _build_schema_prompt_excluding_pseudo_group(
        self, dataset: Dataset, metadata: ModelMetadata, tokenizer: PreTrainedTokenizer
    ) -> None:
        """Override schema_prompt to exclude PSEUDO_GROUP_COLUMN from the schema.

        Must be called after super().__init__ which sets the initial schema_prompt.

        Args:
            dataset: The dataset with column names.
            metadata: Model metadata with instruction and prompt config.
            tokenizer: Tokenizer for computing prompt IDs.
        """
        self.schema_prompt = utils.create_schema_prompt(
            dataset.column_names,
            instruction=metadata.instruction,
            prompt_template=metadata.prompt_config.template,
            exclude_columns=list(DEFAULT_EXCLUDE_COLUMNS),
        )
        self.schema_prompt_ids = tokenizer(self.schema_prompt, add_special_tokens=False)["input_ids"]

    def _preprocess_before_splitting(self, tokenized_records: Dataset) -> Dataset:
        """No preprocessing needed - sorting is done after split in _apply_grouped_train_test_split."""
        return tokenized_records

    def _sort_dataset_by_group_and_order(self, dataset: Dataset) -> Dataset:
        """Sort records by group and/or order column, preserving original columns."""
        sort_columns = [col for col in (self.group_by_column, self.order_by_column) if col]
        if not sort_columns or len(dataset) <= 1:
            return dataset

        df = dataset.select_columns(sort_columns).to_pandas().copy()
        df["__record_idx__"] = range(len(df))
        df_sorted = df.sort_values(sort_columns + ["__record_idx__"], kind="mergesort")
        sorted_indices = df_sorted["__record_idx__"].to_list()
        return dataset.select(sorted_indices)

    def _count_groups(self, dataset: Dataset | None) -> int:
        """Count unique groups in the dataset.

        Args:
            dataset: The dataset to count groups in, or None (e.g., validation_dataset
                when no validation split is configured).

        Returns:
            Number of unique groups, or 0 if dataset is None.
        """
        if dataset is None:
            return 0
        return len(set(dataset[self.group_by_column]))

    @property
    def num_groups_train(self) -> int:
        """Number of unique groups in the training split."""
        return self._count_groups(self.training_dataset)

    @property
    def num_groups_validation(self) -> int:
        """Number of unique groups in the validation split."""
        return self._count_groups(self.validation_dataset)

    def _get_timeseries_group_values(self) -> list[TimeSeriesGroupValue]:
        """Return distinct typed group values in training-dataset order."""
        if self.training_dataset is None or len(self.training_dataset) == 0:
            return []

        if self.group_by_column not in self.training_dataset.column_names:
            return []

        group_values: list[TimeSeriesGroupValue] = []
        seen_values: set[TimeSeriesGroupValue] = set()
        for raw_value in self.training_dataset[self.group_by_column]:
            value = raw_value.item() if isinstance(raw_value, np.generic) else raw_value
            if not isinstance(value, (str, int, float, bool)) or (
                isinstance(value, float) and not math.isfinite(value)
            ):
                raise ParameterError(
                    f"Time-series group value {value!r} cannot be represented as a finite JSON scalar."
                )
            if value in seen_values:
                continue
            seen_values.add(value)
            group_values.append(value)
        return group_values

    def _apply_train_test_split(self, dataset: Dataset) -> None:
        """Override split logic to preserve record order and split along group boundaries."""
        self._apply_grouped_train_test_split(dataset)

    def _apply_grouped_train_test_split(self, dataset: Dataset) -> None:
        """Split datasets along group boundaries when grouping is enabled.

        With a ``test_size`` of 0 or None, all records go to train and validation is None.
        """
        if len(dataset) == 0:
            self.training_dataset = _maybe_add_row_indices(dataset, self._ROW_INDEX_COLUMN)
            self.validation_dataset = None
            return

        if self.test_size is None or self.test_size == 0:
            sorted_dataset = self._sort_dataset_by_group_and_order(dataset)
            self.training_dataset = _maybe_add_row_indices(sorted_dataset, self._ROW_INDEX_COLUMN)
            self.validation_dataset = None
            return

        group_column = self.group_by_column
        subset = dataset.select_columns([group_column]).to_pandas().copy()
        subset["__record_idx__"] = range(len(subset))
        training_df, test_df = grouped_train_test_split(
            subset,
            group_by=group_column,
            test_size=self.test_size,
            random_state=self.seed,
            setting="training.validation_ratio",
        )

        train_indices = training_df["__record_idx__"].tolist()
        training_dataset = dataset.select(train_indices).flatten_indices()
        # Re-sort needed: GroupShuffleSplit shuffles indices, losing chronological order
        training_dataset = self._sort_dataset_by_group_and_order(training_dataset)
        self.training_dataset = _maybe_add_row_indices(training_dataset, self._ROW_INDEX_COLUMN)

        if test_df is None or len(test_df) == 0:
            self.validation_dataset = None
            return

        test_indices = test_df["__record_idx__"].tolist()
        validation_dataset = dataset.select(test_indices).flatten_indices()
        # Re-sort needed: GroupShuffleSplit shuffles indices, losing chronological order
        validation_dataset = self._sort_dataset_by_group_and_order(validation_dataset)
        validation_dataset.info.description += "is_val"
        self.validation_dataset = _maybe_add_row_indices(validation_dataset, self._ROW_INDEX_COLUMN)

    def _prepare_dataset_for_training(
        self, dataset: Dataset | None, data_fraction: float, rng: np.random.Generator
    ) -> Dataset | None:
        """Prepare a dataset for training by duplicating records sequentially.

        Unlike the tabular assembler, this method never shuffles the records. When additional
        data are required to satisfy ``data_fraction > 1``, it concatenates extra passes over the
        dataset so examples consume the series from the start again.
        """
        self._window_rng = None

        if dataset is None:
            return None

        is_val_dataset = "is_val" in dataset.info.description
        if not is_val_dataset:
            self._window_rng = rng

        ds_list: list[Dataset] = []
        decimal, integer = math.modf(data_fraction)

        if "is_val" in dataset.info.description:
            ds_list.append(dataset)
        else:
            for pass_index in range(int(integer)):
                ds_list.append(self._dataset_for_pass(dataset, pass_index))

            if decimal > 0:
                num_records = math.ceil(decimal * len(dataset))
                if num_records > 0:
                    ds_list.append(self._dataset_for_pass(dataset, int(integer)).select(range(num_records)))

        if not ds_list:
            # data_fraction could be < 1 with decimal == 0 if the dataset is empty; guard accordingly.
            return None

        if len(ds_list) == 1:
            processed_dataset = ds_list[0].flatten_indices()
        else:
            processed_dataset = concatenate_datasets(ds_list).flatten_indices()

        return self._run_example_generation(self._fill_context_with_records_generator, processed_dataset)

    def assemble_training_examples(self, data_fraction: float = 1.0) -> TrainingExamples:
        """Build examples preserving sequential order within groups.

        Args:
            data_fraction: Fraction of the dataset to use for example generation.

        Returns:
            TrainingExamples object containing train/test datasets and statistics
            including examples_per_group distribution.
        """
        logger.info(
            f"Assembling sequential examples from {data_fraction:.1%} of the input records",
        )

        rng = utils.get_random_number_generator(self.seed)
        training_dataset = self._prepare_dataset_for_training(self.training_dataset, data_fraction, rng)
        validation_dataset = self._prepare_dataset_for_training(self.validation_dataset, 1.0, rng)

        assert training_dataset is not None
        examples = TrainingExamples(
            train=training_dataset,
            test=validation_dataset,
            stats={
                "tokens_per_record": self.stats["tokens_per_record"],
                "tokens_per_example": self.stats["tokens_per_example"],
                "records_per_example": self.stats["records_per_example"],
                "examples_per_group": self.stats["examples_per_group"],
            },
        )

        utils.log_training_example_stats(examples.stats)

        return examples

    def _next_token_budget(self, max_new_tokens: int, is_val: bool) -> int:
        """Sample the per-example token budget."""
        if is_val or self._window_rng is None:
            return max_new_tokens
        ratio = float(self._window_rng.uniform(self._MIN_FILL_RATIO, self._MAX_FILL_RATIO))
        budget = int(max_new_tokens * ratio)
        return max(1, min(max_new_tokens, budget))

    def _flush_example(self, dataset: Dataset, start: int, end: int, stats_target: dict) -> dict | None:
        """Create an Example from a range of records and update statistics.

        Args:
            dataset: The dataset containing records.
            start: Start index (inclusive).
            end: End index (exclusive).
            stats_target: Dictionary to update with statistics.

        Returns:
            Example dictionary or None if range is empty.
        """
        if start == end:
            return None
        example = Example(
            prompt=self.schema_prompt,
            tokenizer=self.tokenizer,
            metadata=self.metadata,
        )
        input_ids = dataset[start:end]["input_ids"]
        attention_mask = dataset[start:end]["attention_mask"]
        example.add_sequence(
            {
                "input_ids": list(chain(*input_ids)),
                "attention_mask": list(chain(*attention_mask)),
            }
        )
        stats_target["records_per_example"].update(len(input_ids))
        stats_target["tokens_per_example"].update(example.num_tokens)
        return example.to_dict()

    def _fill_context_with_records_generator(self, dataset: Dataset) -> GeneratorType:
        """Generate ordered examples, flushing at group and dataset boundaries.

        Iterates through records sequentially, accumulating them into examples.
        An example is flushed whenever a group boundary, dataset restart, token
        budget limit, or max-sequences limit is reached. Token budgets are
        randomized between ``_MIN_FILL_RATIO`` and ``_MAX_FILL_RATIO`` for
        training and fixed at maximum for validation.

        Args:
            dataset: Tokenized dataset with row indices and group columns.

        Yields:
            Dictionary with ``input_ids``, ``attention_mask``, and ``labels``
            for one training example.
        """
        if len(dataset) == 0:
            return

        max_new_tokens = self.metadata.max_seq_length - len(self.schema_prompt_ids) - 2 * NUM_SPECIAL_TOKENS
        is_val = "is_val" in dataset.info.description
        stats_target = self.stats_val if is_val else self.stats
        max_sequences = self.metadata.max_sequences_per_example or math.inf
        token_budget = self._next_token_budget(max_new_tokens, is_val)
        group_column = self.group_by_column

        # Iteration indices (0-based positions in current dataset, for slicing):
        #   example_start: start of current example being built
        #   current_idx: current position in iteration
        # Stored row indices (from _ROW_INDEX_COLUMN, persist through dataset duplication):
        #   row_idx/prev_row_idx: original positions, used to detect dataset restart boundaries
        #   when dataset is duplicated (0,1,2,0,1,2...), row_idx < prev_row_idx signals wrap-around
        example_start = 0
        current_idx = 0
        num_sequences = 0
        token_total = 0
        prev_row_idx = None
        current_group_value = None
        num_examples = 0

        # Track examples per group for statistics
        examples_per_group: dict[str, int] = defaultdict(int)

        with tqdm(total=len(dataset), desc="Assembling examples", unit="records") as pbar:
            while current_idx < len(dataset):
                pbar.update(1)
                record = dataset[current_idx]
                row_idx = record[self._ROW_INDEX_COLUMN]
                record_len = len(record["input_ids"])
                record_group = record[group_column]

                # Expand budget if first record is larger than budget (ensures it always fits)
                if token_total == 0 and record_len > token_budget:
                    token_budget = record_len

                # Set group value at start of new example
                if token_total == 0:
                    current_group_value = record_group

                if _should_flush_example(
                    prev_row_idx=prev_row_idx,
                    row_idx=row_idx,
                    current_group_value=current_group_value,
                    record_group=record_group,
                    num_sequences=num_sequences,
                    max_sequences=max_sequences,
                    token_total=token_total,
                    record_len=record_len,
                    token_budget=token_budget,
                ):
                    example_dict = self._flush_example(dataset, example_start, current_idx, stats_target)
                    if example_dict is not None:
                        num_examples += 1
                        assert current_group_value is not None
                        examples_per_group[current_group_value] += 1
                        pbar.set_postfix({"num_examples": num_examples})
                        yield example_dict
                    # Reset state for next example
                    example_start = current_idx
                    num_sequences = 0
                    token_total = 0
                    prev_row_idx = None
                    current_group_value = None
                    token_budget = self._next_token_budget(max_new_tokens, is_val)
                    continue

                token_total += record_len
                num_sequences += 1
                prev_row_idx = row_idx
                current_idx += 1

            # Flush remaining records
            example_dict = self._flush_example(dataset, example_start, len(dataset), stats_target)
            if example_dict is not None:
                num_examples += 1
                if current_group_value is not None:
                    examples_per_group[current_group_value] += 1
                pbar.set_postfix({"num_examples": num_examples})
                yield example_dict

        # Update stats with examples per group
        for count in examples_per_group.values():
            stats_target["examples_per_group"].update(count)


class GroupedDataExampleAssembler(TrainingExampleAssembler):
    """Grouped data example assembler.

    Args:
        group_training_examples_by: Column to group training examples by.
        order_training_examples_by: Column to order training examples by.
        dataset: Dataset to be processed.
        tokenizer: Tokenizer used for tokenizing the dataset records.
        metadata: training configuration, e.g., group by, order by, prompt
            template, bos/eos tokens and where to use them.
        test_size: Fraction of the dataset to use for testing. If None, there will
            be no test set and hence no evaluation during training.
        cache_file_path: Path to store the cached dataset for efficient data access.
        seed: Seed for the random number generator and train-test split.
    """

    def __init__(
        self,
        group_training_examples_by: str,
        order_training_examples_by: str | None,
        dataset: Dataset,
        tokenizer: PreTrainedTokenizer,
        metadata: ModelMetadata,
        test_size: int | float | None = None,
        cache_file_path: str | Path | None = None,
        seed: int | None = None,
        keep_columns: list[str] | None = None,
        *args,
        **kwargs,
    ):
        if group_training_examples_by is None:
            raise ValueError("GroupedDataExampleAssembler created with no groupby columns set")

        self.group_by: list[str] = [group_training_examples_by]
        self.order_by: str | None = order_training_examples_by

        # GroupedDataExampleAssembler needs group_by and order_by columns for its processing.
        # Merge any caller-provided keep_columns with the required columns.
        required_columns = self.group_by.copy()
        if self.order_by is not None:
            required_columns.append(self.order_by)
        if keep_columns:
            required_columns = list(set(required_columns + keep_columns))

        # We need to split the dataset first so that the grouping column is still present when we invoke
        # `utils.grouped_train_test_split`. After the split we tokenize and perform the (potentially expensive) grouping step independently for
        # train and test.
        if test_size is not None and test_size > 0:
            df_dataset = dataset.to_pandas()
            assert isinstance(df_dataset, pd.DataFrame)
            train_raw, test_raw = grouped_train_test_split(
                df_dataset,
                group_by=self.group_by[0],
                test_size=test_size,
                random_state=seed,
                setting="training.validation_ratio",
            )
            train_raw = Dataset.from_pandas(train_raw)
            if isinstance(test_raw, pd.DataFrame):
                test_raw = Dataset.from_pandas(test_raw)
                test_raw.info.description += "is_val"
        else:
            train_raw = dataset
            test_raw = None

        super().__init__(
            dataset=train_raw,
            tokenizer=tokenizer,
            metadata=metadata,
            keep_columns=required_columns,
            test_size=None,  # we already did the split
            cache_file_path=cache_file_path,
            seed=seed,
            **kwargs,
        )

        # tokenize and preprocess the test set if it exists
        if test_raw is not None:
            tokenized_test = self._tokenize_dataset(test_raw, required_columns)
            processed_test = self._preprocess_before_splitting(tokenized_test)
            self.validation_dataset = processed_test
            self.validation_dataset.info.description += "is_val"
        else:
            self.validation_dataset = None

    @property
    def num_records_train(self) -> int:
        """Total number of individual records across all training groups."""
        return sum(self.training_dataset["num_records"])

    @property
    def num_records_validation(self) -> int:
        """Total number of individual records across all validation groups."""
        return 0 if self.validation_dataset is None else sum(self.validation_dataset["num_records"])

    @property
    def num_groups_train(self) -> int:
        """Number of groups in the training split."""
        return len(self.training_dataset)

    @property
    def num_groups_validation(self) -> int:
        """Number of groups in the validation split."""
        return 0 if self.validation_dataset is None else len(self.validation_dataset)

    def _preprocess_before_splitting(self, tokenized_records: Dataset, pass_index: int = 0) -> Dataset:
        """Group and order the tokenized records, recording group statistics only for pass 0."""
        if self.order_by is not None:
            tokenized_records = self._order_records(tokenized_records, self.order_by)

        return self._run_example_generation(
            self._group_tokenized_records_generator, tokenized_records, pass_index=pass_index
        )

    def _group_tokenized_records_generator(self, dataset: Dataset, pass_index: int = 0) -> GeneratorType:
        """Group tokenized records using the specified group_by column.

        Args:
            dataset: Tokenized 🤗 Dataset to be grouped.
            pass_index: Training pass the records belong to. Only pass 0 updates
                the group statistics, so regrouped passes do not count the same
                groups again.

        Yields:
            Dictionary with keys for 'input_ids', 'attention_mask', and
            'num_records' for each group.
        """
        for col in self.group_by:
            if col not in self.keep_columns:
                msg = f"Grouping column '{col}' not found in the `keep_columns` list."
                logger.error(msg)
                raise ParameterError(msg)

        # Pandas complains if group_by is a list of length 1.
        group_by = self.group_by if len(self.group_by) > 1 else self.group_by[0]

        logger.info(
            f"Grouping tokenized records by '{group_by}'",
        )

        grouped = dataset.select_columns(group_by).to_pandas().groupby(group_by)
        update_interval = min(100, grouped.ngroups // 10)

        for _, group_data in tqdm(
            grouped,
            total=grouped.ngroups,
            desc=f"Grouping records by '{group_by}'",
            miniters=update_interval,
        ):
            group_indices = group_data.index.to_list()
            group = dataset.select(group_indices).remove_columns(group_by).to_dict()
            for column in self._source_copies.values():
                group.pop(column, None)
            num_records = len(group["input_ids"])
            group["input_ids"] = list(chain(*group["input_ids"]))
            group["attention_mask"] = list(chain(*group["attention_mask"]))
            if pass_index == 0:
                # Keep train/val group-size stats separate so generation bounds derived
                # from ``records_per_group`` never incorporate holdout groups.
                stats = self.stats_val if "is_val" in dataset.info.description else self.stats
                stats["records_per_group"].update(num_records)
                stats["tokens_per_group"].update(len(group["input_ids"]))
            group.update({"num_records": num_records})
            yield group

    def _dataset_for_pass(self, dataset: Dataset, pass_index: int) -> Dataset:
        """The training groups for one pass. With shuffled column orders, records are re-serialized and regrouped."""
        if not self.shuffle_column_order or pass_index == 0:
            return dataset
        records = self._retokenize_for_pass(self.tokenized_records, pass_index)
        return self._preprocess_before_splitting(records, pass_index)

    def _fill_context_with_groups_generator(self, dataset: Dataset) -> GeneratorType:
        """Pack groups into examples that fill the available context window.

        Each example consists of a prompt followed by multiple group sequences,
        each enclosed by BOS and EOS special tokens. A new example is flushed
        when adding the next group would exceed the token budget or
        ``max_sequences_per_example`` is reached.

        Args:
            dataset: Pre-grouped tokenized HF dataset where each row represents
                one group (with flattened ``input_ids`` and ``attention_mask``).

        Yields:
            Dictionary with ``input_ids``, ``attention_mask``, and ``labels``
            for one training example.
        """
        num_examples = 0
        num_sequences = 0

        num_groups = len(dataset)
        max_new_tokens = self.metadata.max_seq_length - len(self.schema_prompt_ids)
        # The prompt is enclosed by special tokens.
        max_new_tokens -= NUM_SPECIAL_TOKENS
        update_interval = max(min(100, num_groups // 10), 1)
        # Create example for the first group.
        num_records = 0
        example = Example(
            prompt=self.schema_prompt,
            tokenizer=self.tokenizer,
            metadata=self.metadata,
        )

        for i in range(len(dataset)):
            if i % update_interval == 0:
                logger.info(f"Assembling examples: {i}/{num_groups} groups")
            num_sequences += 1
            example.add_sequence(dataset[i])
            num_records += dataset[i]["num_records"]
            # If 1) this is the last group or 2) we have already added
            # max_sequences_per_example groups to the example or 3) adding
            # the next group would exceed the max length, yield the
            # example.
            if (
                i == len(dataset) - 1
                or num_sequences == self.metadata.max_sequences_per_example
                or (
                    # TODO: is this accurate in including special tokens properly?
                    example.num_tokens + len(dataset[i + 1]["input_ids"]) > max_new_tokens
                )
            ):
                yield example.to_dict()

                num_examples += 1
                num_sequences = 0

                # Track stats for train and val sets separately, but will only report combined stats
                if "is_val" in dataset.info.description:
                    stats = self.stats_val
                else:
                    stats = self.stats
                stats["groups_per_example"].update(example.num_sequences)
                stats["tokens_per_example"].update(example.num_tokens)
                stats["records_per_example"].update(num_records)

                # Create new example for the next group.
                num_records = 0
                example = Example(
                    prompt=self.schema_prompt,
                    tokenizer=self.tokenizer,
                    metadata=self.metadata,
                )

    def _prepare_dataset_for_training(
        self, dataset: Dataset | None, data_fraction: float, rng: np.random.Generator
    ) -> Dataset | None:
        """Prepare a grouped dataset for training by shuffling and potentially duplicating it.

        For training datasets, groups can be duplicated based on ``data_fraction``
        (values > 1 produce multiple shuffled copies). The fractional part adds
        groups until the cumulative record count meets the target. For validation
        datasets, groups are shuffled once without duplication.

        Args:
            dataset: The input grouped dataset to prepare, or None.
            data_fraction: Fraction of the dataset to use. Values > 1 duplicate
                the training groups multiple times. Ignored for validation datasets.
            rng: NumPy random generator used for shuffling.

        Returns:
            A dataset of assembled training examples, or None if ``dataset`` is None.
        """
        if dataset is None:
            return None

        ds_list = []
        decimal, integer = math.modf(data_fraction)

        if "is_val" in dataset.info.description:
            # we do not need to duplicate the dataset for test set
            ds_list.append(dataset.shuffle(generator=rng))
        else:
            # Build up integer part of grouped dataset.
            # Each integer part is composed of all the groups.
            for pass_index in range(int(integer)):
                ds_list.append(self._dataset_for_pass(dataset, pass_index).shuffle(generator=rng))

            # If there is a decimal part, add a subset of the grouped dataset.
            # We add groups until the cumulative sum of records is greater than or equal
            # to the number of records needed.
            if decimal > 0:
                num_records_needed = math.ceil(decimal * self.num_records_train)
                group_shuffled = self._dataset_for_pass(dataset, int(integer)).shuffle(generator=rng)
                records_cumsum = np.cumsum(group_shuffled["num_records"])
                # The following condition (`records_cumsum >= num_records_needed`) will always have at least one truthy value:
                # - For small decimal values (e.g., 0.01), the first index of `records_cumsum` usually meets the condition.
                # - For large decimal values (e.g., 0.99), the last index of `records_cumsum` meets the condition because:
                # `records_cumsum[-1] == self.num_records_train`, which is always >= `num_records_needed`.
                where = np.argwhere(records_cumsum >= num_records_needed).flatten()[0]
                # `where` represents the index of the last group to be included, based on `num_records_needed`.
                # We add 1 to the range because indexing starts at 0.
                ds_list.append(group_shuffled.select(range(where + 1)))
        # Flattening indices rewrites to disk and speeds up subsequent data access.
        processed_dataset = concatenate_datasets(ds_list).flatten_indices()

        return self._run_example_generation(self._fill_context_with_groups_generator, processed_dataset)

    def assemble_training_examples(self, data_fraction: float = 1.0) -> TrainingExamples:
        """Build examples with grouped (and optionally ordered) records.

        Args:
            data_fraction: Fraction of the dataset to use for example generation.

        Returns:
            TrainingExamples object containing a 🤗 Dataset objects for the train
            and test set of examples, as well as an object with associated statistics.
        """
        logger.info(
            f"Assembling grouped examples from {data_fraction:.1%} of the input training records",
        )

        rng = utils.get_random_number_generator(self.seed)
        # Process both training and validation datasets
        training_dataset = self._prepare_dataset_for_training(self.training_dataset, data_fraction, rng)
        validation_dataset = self._prepare_dataset_for_training(self.validation_dataset, 1.0, rng)

        assert training_dataset is not None
        examples = TrainingExamples(
            train=training_dataset,
            test=validation_dataset,
            stats={
                "tokens_per_record": self.stats["tokens_per_record"],
                "tokens_per_group": self.stats["tokens_per_group"],
                "tokens_per_example": self.stats["tokens_per_example"],
                "records_per_example": self.stats["records_per_example"],
                "records_per_group": self.stats["records_per_group"],
                "groups_per_example": self.stats["groups_per_example"],
            },
        )

        utils.log_training_example_stats(examples.stats)

        return examples
