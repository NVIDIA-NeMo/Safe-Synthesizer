# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import math
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pandas as pd
import pytest
from datasets import Dataset
from transformers import PretrainedConfig, PreTrainedTokenizer

from nemo_safe_synthesizer.config import SafeSynthesizerParameters
from nemo_safe_synthesizer.data_processing.assembler import (
    Example,
    GroupedDataExampleAssembler,
    SequentialExampleAssembler,
    TabularDataExampleAssembler,
    TrainingExampleAssembler,
    _should_flush_example,
    record_fragments,
    shuffled_records_jsonl,
)
from nemo_safe_synthesizer.data_processing.record_utils import (
    check_if_records_are_ordered,
    extract_records_from_jsonl_string,
    records_to_jsonl,
)
from nemo_safe_synthesizer.defaults import PROMPT_TEMPLATE, PSEUDO_GROUP_COLUMN
from nemo_safe_synthesizer.errors import GenerationError, ParameterError
from nemo_safe_synthesizer.llm.metadata import (
    DEFAULT_MAX_SEQ_LENGTH,
    FlexibleTimeseriesMetadata,
    LLMPromptConfig,
    ModelMetadata,
    TimeseriesMetadata,
)

STUB_PROMPT = "Test prompt"
STUB_SEQUENCE = dict(input_ids=[66, 67], attention_mask=[1, 1])


# Purpose: Session-scoped assembler config pointing at a local SmolLM3 tokenizer directory
# to avoid HuggingFace Hub downloads during tests.
@pytest.fixture(scope="session")
def fixture_assembler_config(fixture_smollm3_tokenizer: str) -> SafeSynthesizerParameters:
    config = SafeSynthesizerParameters.from_params(rope_scaling_factor=1, pretrained_model=fixture_smollm3_tokenizer)
    return config


@pytest.fixture(scope="session")
def fixture_autoconfig() -> PretrainedConfig:
    """Create a PretrainedConfig for testing that passes Pydantic isinstance validation."""
    config = PretrainedConfig()
    config.max_position_embeddings = DEFAULT_MAX_SEQ_LENGTH
    return config


@pytest.fixture(scope="session")
def fixture_llm_metadata(
    fixture_session_cache_dir, fixture_assembler_config: SafeSynthesizerParameters
) -> ModelMetadata:
    metadata = ModelMetadata.from_str_or_path(model_name_or_path=fixture_assembler_config.training.pretrained_model)
    assert metadata is not None
    return metadata


def test_example_with_special_tokens_in_prompt(
    fixture_llm_metadata: ModelMetadata, fixture_tokenizer: PreTrainedTokenizer
):
    fixture_llm_metadata.prompt_config.add_bos_token_to_prompt = True
    fixture_llm_metadata.prompt_config.add_eos_token_to_prompt = True
    example = Example(prompt=STUB_PROMPT, tokenizer=fixture_tokenizer, metadata=fixture_llm_metadata)
    example.add_sequence(STUB_SEQUENCE, add_special_tokens=True)
    assert example.num_tokens == 8
    assert example.input_ids == [128011, 2323, 10137, 128012, 128011, 66, 67, 128012]
    assert example.attention_mask == [1] * 8
    assert example.labels == [-100, -100, -100, -100, 128011, 66, 67, 128012]

    example.add_sequence(STUB_SEQUENCE, add_special_tokens=False)
    assert example.num_sequences == 2
    assert example.num_tokens == 10
    assert example.input_ids == [128011, 2323, 10137, 128012, 128011, 66, 67, 128012, 66, 67]
    assert example.attention_mask == [1] * 10
    assert example.labels == [-100, -100, -100, -100, 128011, 66, 67, 128012, 66, 67]
    assert set(example.to_dict().keys()) == {"input_ids", "attention_mask", "labels"}


def test_example_without_special_tokens_in_prompt(
    fixture_llm_metadata: ModelMetadata, fixture_tokenizer: PreTrainedTokenizer
):
    fixture_llm_metadata.prompt_config.add_bos_token_to_prompt = False
    fixture_llm_metadata.prompt_config.add_eos_token_to_prompt = False
    example = Example(prompt=STUB_PROMPT, tokenizer=fixture_tokenizer, metadata=fixture_llm_metadata)

    example.add_sequence(STUB_SEQUENCE, add_special_tokens=True)
    assert example.num_tokens == 6
    assert example.input_ids == [2323, 10137, 128011, 66, 67, 128012]
    assert example.attention_mask == [1] * 6
    assert example.labels == [-100, -100, 128011, 66, 67, 128012]

    example.add_sequence(STUB_SEQUENCE, add_special_tokens=False)
    assert example.num_tokens == 8
    assert example.input_ids == [2323, 10137, 128011, 66, 67, 128012, 66, 67]
    assert example.attention_mask == [1] * 8
    assert example.labels == [-100, -100, 128011, 66, 67, 128012, 66, 67]


def test_add_sequence_raising_exception(fixture_llm_metadata: ModelMetadata, fixture_tokenizer: PreTrainedTokenizer):
    fixture_llm_metadata.base_max_seq_length = 1
    example = Example(prompt=STUB_PROMPT, tokenizer=fixture_tokenizer, metadata=fixture_llm_metadata)

    with pytest.raises(
        GenerationError,
        match="The number of tokens in an example exceeds the available context length.",
    ):
        example.add_sequence(STUB_SEQUENCE)


def test_example_assembler_test_set_size_exception(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_llm_metadata: ModelMetadata,
    fixture_session_cache_dir: Path,
):
    with pytest.raises(
        ParameterError,
        match="The test set size is too large compared to the input dataset.",
    ):
        _ = TabularDataExampleAssembler(
            dataset=fixture_iris_dataset,
            tokenizer=fixture_tokenizer,
            metadata=fixture_llm_metadata,
            test_size=100,
            cache_file_path=fixture_session_cache_dir,
            seed=1,
        )


def test_tabular_data_assembler(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_assembler_config: SafeSynthesizerParameters,
    fixture_session_cache_dir: str,
):
    metadata = ModelMetadata.from_str_or_path(model_name_or_path=fixture_assembler_config.training.pretrained_model)
    assembler = TabularDataExampleAssembler(
        dataset=fixture_iris_dataset,
        tokenizer=fixture_tokenizer,
        metadata=metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    assert assembler.num_records_total == 150
    assert assembler.num_records_train == 150
    assert assembler.num_records_validation == 0

    examples = assembler.assemble_training_examples()
    assert examples.train.num_rows == 1
    assert examples.test is None


def test_tabular_data_assembler_shorter_context_with_test_split(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_llm_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    fixture_llm_metadata.base_max_seq_length = 512

    assembler = TabularDataExampleAssembler(
        dataset=fixture_iris_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_llm_metadata,
        test_size=0.20,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    assert assembler.num_records_total == 150
    assert assembler.num_records_train == 120
    assert assembler.num_records_validation == 30

    examples = assembler.assemble_training_examples()
    assert examples.test is not None
    assert examples.test.num_rows == 3  # depends on tokenizer/model: we fill context with records for the test set
    assert examples.train.num_rows == 11


@pytest.fixture
def fixture_shuffle_metadata(fixture_llm_metadata: ModelMetadata) -> ModelMetadata:
    """A copy of the session metadata with the default context length, which other tests change."""
    return fixture_llm_metadata.model_copy(update={"base_max_seq_length": DEFAULT_MAX_SEQ_LENGTH})


def test_record_fragments_rebuild_the_default_serialization():
    records = {
        "a": ["x/y", 'q"uote', None, "café 日本"],
        "b": [1.5, float("nan"), 3.0, -0.25],
        "c": [1, 2, 3, 4],
    }
    fragments = record_fragments(records, ["a", "b", "c"])
    rebuilt = ["{" + ",".join(fragments[c][i] for c in ("a", "b", "c")) + "}" for i in range(4)]
    assert rebuilt == extract_records_from_jsonl_string(records_to_jsonl(records))


def test_shuffled_records_keep_values_and_reshuffle_per_pass():
    columns = [f"c{i}" for i in range(8)]
    records = {c: [f"{c}-{row}" for row in range(50)] for c in columns}
    first = shuffled_records_jsonl(records, columns, seed=7, pass_index=0)
    again = shuffled_records_jsonl(records, columns, seed=7, pass_index=0)
    second = shuffled_records_jsonl(records, columns, seed=7, pass_index=1)
    other_seed = shuffled_records_jsonl(records, columns, seed=8, pass_index=0)
    default = extract_records_from_jsonl_string(records_to_jsonl(records))

    assert first == again
    assert all(line.endswith("}\n") for line in first)
    assert [json.loads(line) for line in first] == [json.loads(line) for line in default]
    assert len({tuple(json.loads(line)) for line in first}) > 40
    assert sum(a != b for a, b in zip(first, second, strict=True)) > 40
    assert sum(a != b for a, b in zip(first, other_seed, strict=True)) > 40


def test_shuffled_records_keep_fixed_leading_columns_first():
    columns = ["g", "t", *(f"c{i}" for i in range(6))]
    records = {c: [f"{c}-{row}" for row in range(40)] for c in columns}
    lines = shuffled_records_jsonl(records, columns, seed=3, pass_index=0, fixed_leading=["g", "t"])

    orders = [list(json.loads(line)) for line in lines]
    assert all(order[:2] == ["g", "t"] for order in orders)
    assert len({tuple(order[2:]) for order in orders}) > 30
    assert [json.loads(line) for line in lines] == [
        json.loads(line) for line in extract_records_from_jsonl_string(records_to_jsonl(records))
    ]


def test_shuffled_records_keep_fixed_trailing_columns_last():
    columns = ["g", "t", *(f"c{i}" for i in range(6)), "end"]
    records = {c: [f"{c}-{row}" for row in range(40)] for c in columns}
    lines = shuffled_records_jsonl(
        records, columns, seed=3, pass_index=0, fixed_leading=["g", "t"], fixed_trailing=["end"]
    )

    orders = [list(json.loads(line)) for line in lines]
    assert all(order[:2] == ["g", "t"] and order[-1] == "end" for order in orders)
    assert len({tuple(order[2:-1]) for order in orders}) > 30


def test_tabular_assembler_keeps_fixed_column_order_by_default(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_shuffle_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    assembler = TabularDataExampleAssembler(
        dataset=fixture_iris_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_shuffle_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    columns = fixture_iris_dataset.column_names
    texts = assembler.tokenized_records["text"]

    assert [list(json.loads(t)) for t in texts] == [columns] * len(texts)
    assert assembler._dataset_for_pass(assembler.tokenized_records, 1) is assembler.tokenized_records
    assert assembler.tokenized_records.column_names == ["input_ids", "attention_mask", "text"]


def test_tabular_assembler_shuffles_column_order_per_pass(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_shuffle_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    assembler = TabularDataExampleAssembler(
        dataset=fixture_iris_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_shuffle_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=7,
    )
    columns = fixture_iris_dataset.column_names
    first = assembler.tokenized_records["text"]
    second = assembler._dataset_for_pass(assembler.tokenized_records, 1)["text"]

    assert [list(json.loads(t)) for t in first] != [columns] * len(first)
    assert [json.loads(t) for t in first] == [json.loads(t) for t in second]
    assert sum(a != b for a, b in zip(first, second, strict=True)) > len(first) // 2
    examples = assembler.assemble_training_examples(data_fraction=2.0)
    assert examples.train.num_rows >= 1


def test_shuffled_passes_keep_a_data_column_named_text(
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_shuffle_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    rows = {"text": [f"sentence number {i} ." for i in range(100)], "label": [f"l{i % 5}" for i in range(100)]}
    assembler = TabularDataExampleAssembler(
        dataset=Dataset.from_dict(rows),
        tokenizer=fixture_tokenizer,
        metadata=fixture_shuffle_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=3,
    )
    originals = set(zip(rows["text"], rows["label"], strict=True))
    for pass_index in range(3):
        records = assembler._dataset_for_pass(assembler.tokenized_records, pass_index)
        decoded = [json.loads(cast(str, fixture_tokenizer.decode(ids))) for ids in records["input_ids"]]
        assert all((r["text"], r["label"]) in originals for r in decoded)
    examples = assembler.assemble_training_examples(data_fraction=3.0)
    assert examples.train.num_rows >= 1


def test_shuffled_passes_do_not_double_count_record_tokens(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_shuffle_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    assembler = TabularDataExampleAssembler(
        dataset=fixture_iris_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_shuffle_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=7,
    )
    assembler.assemble_training_examples(data_fraction=3.0)
    assert assembler.stats["tokens_per_record"].count == len(fixture_iris_dataset)


@pytest.mark.parametrize("enabled", [False, True])
def test_from_data_passes_the_shuffle_option_to_the_tabular_assembler(
    enabled: bool,
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_shuffle_metadata: ModelMetadata,
    fixture_session_cache_dir,
    fixture_assembler_config: SafeSynthesizerParameters,
):
    config = fixture_assembler_config.model_copy(deep=True)
    assert config.training.use_shuffled_order is False
    config.training.use_shuffled_order = enabled
    config.data.random_state = 11
    assembler = TrainingExampleAssembler.from_data(
        dataset=fixture_iris_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_shuffle_metadata,
        config=config,
        cache_file_path=fixture_session_cache_dir,
    )
    assert isinstance(assembler, TabularDataExampleAssembler)
    assert assembler.shuffle_column_order is enabled
    assert assembler._column_order_seed == 11


def test_sequential_assembler_keeps_the_flexible_marker_last(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    frame = cast(pd.DataFrame, fixture_chickweight_dataset.to_pandas())
    frame["_is_last_row"] = frame.groupby("Chick")["Time"].transform("max") == frame["Time"]
    metadata = fixture_sequential_metadata.model_copy()
    metadata.timeseries_metadata = TimeseriesMetadata(
        source_columns=tuple(fixture_chickweight_dataset.column_names),
        flexible=FlexibleTimeseriesMetadata(max_records=12),
    )
    assembler = SequentialExampleAssembler(
        dataset=Dataset.from_pandas(frame, preserve_index=False),
        tokenizer=fixture_tokenizer,
        metadata=metadata,
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=5,
    )
    training_dataset = assembler.training_dataset
    assert training_dataset is not None
    for pass_index in (0, 1):
        texts = assembler._dataset_for_pass(training_dataset, pass_index)["text"]
        orders = [list(json.loads(text)) for text in texts]
        assert all(order[:2] == ["Chick", "Time"] and order[-1] == "_is_last_row" for order in orders)
        assert len({tuple(order) for order in orders}) == 2


def test_sequential_assembler_shuffles_columns_after_the_keys(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    assembler = SequentialExampleAssembler(
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=5,
    )
    training_dataset = assembler.training_dataset
    assert training_dataset is not None
    first = training_dataset["text"]
    second = assembler._dataset_for_pass(training_dataset, 1)["text"]
    orders = [list(json.loads(text)) for text in first]

    assert all(order[:2] == ["Chick", "Time"] for order in orders)
    assert len({tuple(order) for order in orders}) == 2
    assert [json.loads(t) for t in first] == [json.loads(t) for t in second]
    assert sum(a != b for a, b in zip(first, second, strict=True)) > len(first) // 4
    assert training_dataset["Chick"] == assembler._dataset_for_pass(training_dataset, 1)["Chick"]
    examples = assembler.assemble_training_examples(data_fraction=2.0)
    assert examples.train.num_rows >= 1


def test_sequential_assembler_does_not_pin_the_pseudo_group(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    dataset = fixture_chickweight_dataset.remove_columns("Chick").add_column(
        PSEUDO_GROUP_COLUMN, [0] * len(fixture_chickweight_dataset)
    )
    assembler = SequentialExampleAssembler(
        dataset=dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        group_training_examples_by=PSEUDO_GROUP_COLUMN,
        order_training_examples_by="Time",
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=5,
    )
    training_dataset = assembler.training_dataset
    assert training_dataset is not None
    orders = [list(json.loads(text)) for text in training_dataset["text"]]

    assert all(PSEUDO_GROUP_COLUMN not in order and order[0] == "Time" for order in orders)


def test_grouped_assembler_reshuffles_records_per_pass(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    assembler = GroupedDataExampleAssembler(
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=5,
    )
    num_groups = assembler.num_groups_train
    first = assembler.training_dataset
    second = assembler._dataset_for_pass(first, 1)

    def decoded(dataset: Dataset) -> list[str]:
        return [cast(str, fixture_tokenizer.decode(ids)) for ids in dataset["input_ids"]]

    assert set(first.column_names) == set(second.column_names)
    assert not set(assembler._source_value_columns) & set(first.column_names)
    assert first["num_records"] == second["num_records"]
    assert sum(a != b for a, b in zip(decoded(first), decoded(second), strict=True)) > num_groups // 2
    assert assembler.stats["records_per_group"].count == num_groups
    examples = assembler.assemble_training_examples(data_fraction=2.0)
    assert examples.train.num_rows >= 1
    assert assembler.stats["records_per_group"].count == num_groups


@pytest.mark.parametrize("column", ["input_ids", "attention_mask"])
def test_shuffled_passes_keep_source_columns_named_like_tokenizer_fields(
    column: str,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_shuffle_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    rows = {column: [i % 7 for i in range(60)], "city": [f"c{i % 3}" for i in range(60)]}
    tabular = TabularDataExampleAssembler(
        dataset=Dataset.from_dict(rows),
        tokenizer=fixture_tokenizer,
        metadata=fixture_shuffle_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=3,
    )
    for pass_index in range(3):
        records = tabular._dataset_for_pass(tabular.training_dataset, pass_index)
        decoded = [json.loads(cast(str, fixture_tokenizer.decode(ids))) for ids in records["input_ids"]]
        assert sorted(r[column] for r in decoded) == sorted(rows[column])

    grouped_rows = {**rows, "acct": [f"a{i // 6}" for i in range(60)]}
    grouped = GroupedDataExampleAssembler(
        group_training_examples_by="acct",
        order_training_examples_by=None,
        dataset=Dataset.from_dict(grouped_rows),
        tokenizer=fixture_tokenizer,
        metadata=fixture_shuffle_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=3,
    )
    groups = grouped._dataset_for_pass(grouped.training_dataset, 1)
    decoded = [
        json.loads(line)
        for ids in groups["input_ids"]
        for line in cast(str, fixture_tokenizer.decode(ids)).splitlines()
        if line.strip()
    ]
    assert sorted(r[column] for r in decoded) == sorted(rows[column])
    assert grouped.assemble_training_examples(data_fraction=2.0).train.num_rows >= 1


def test_shuffled_passes_keep_internal_row_positions_for_a_source_row_idx_column(
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    num_rows = 30
    rows = {
        PSEUDO_GROUP_COLUMN: [0] * num_rows,
        "step": list(range(num_rows)),
        "__row_idx": [7] * num_rows,
        "value": [float(i) for i in range(num_rows)],
    }
    assembler = SequentialExampleAssembler(
        dataset=Dataset.from_dict(rows),
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        group_training_examples_by=PSEUDO_GROUP_COLUMN,
        order_training_examples_by="step",
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=5,
    )
    training_dataset = assembler.training_dataset
    assert training_dataset is not None

    assert training_dataset["__row_idx"] == list(range(num_rows))
    for pass_index in (0, 1):
        texts = assembler._dataset_for_pass(training_dataset, pass_index)["text"]
        assert all(json.loads(text)["__row_idx"] == 7 for text in texts)


def test_shuffled_source_copies_avoid_columns_that_start_with_the_default_prefix(
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_shuffle_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    num_rows = 40
    rows = {
        "x": [0] * num_rows,
        "__nss_source__x": ["A"] * 20 + ["B"] * 20,
        "t": list(reversed(range(num_rows))),
        "__nss_source__t": list(range(num_rows)),
    }
    assembler = GroupedDataExampleAssembler(
        group_training_examples_by="__nss_source__x",
        order_training_examples_by="__nss_source__t",
        dataset=Dataset.from_dict(rows),
        tokenizer=fixture_tokenizer,
        metadata=fixture_shuffle_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=3,
    )

    assert assembler.num_groups_train == 2
    for groups in (assembler.training_dataset, assembler._dataset_for_pass(assembler.training_dataset, 1)):
        for ids in groups["input_ids"]:
            records = [
                json.loads(line) for line in cast(str, fixture_tokenizer.decode(ids)).splitlines() if line.strip()
            ]
            steps = [record["__nss_source__t"] for record in records]
            assert steps == sorted(steps)
            assert {record["x"] for record in records} == {0}


def test_shuffled_fractional_pass_uses_its_own_column_orders(
    fixture_iris_dataset: Dataset,
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_shuffle_metadata: ModelMetadata,
    fixture_sequential_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    def records_seen(examples) -> int:
        stats = examples.stats["records_per_example"]
        return round(stats.mean * stats.count)

    tabular = TabularDataExampleAssembler(
        dataset=fixture_iris_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_shuffle_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=7,
    )
    num_tabular = len(fixture_iris_dataset)
    assert records_seen(tabular.assemble_training_examples(data_fraction=2.5)) == 2 * num_tabular + math.ceil(
        0.5 * num_tabular
    )

    sequential = SequentialExampleAssembler(
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        cache_file_path=fixture_session_cache_dir,
        seed=1,
        shuffle_column_order=True,
        column_order_seed=5,
    )
    num_sequential = len(fixture_chickweight_dataset)
    assert records_seen(sequential.assemble_training_examples(data_fraction=2.5)) == 2 * num_sequential + math.ceil(
        0.5 * num_sequential
    )


def test_from_data_passes_the_shuffle_option_to_sequence_assemblers(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        pretrained_model=fixture_tokenizer.name_or_path,
        num_input_records_to_sample=5000,
        rope_scaling_factor=1,
        use_shuffled_order=True,
    )
    config.data.random_state = 13
    assembler = TrainingExampleAssembler.from_data(
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        config=config,
        cache_file_path=fixture_session_cache_dir,
    )
    assert isinstance(assembler, GroupedDataExampleAssembler)
    assert assembler.shuffle_column_order and assembler._column_order_seed == 13


def test_run_example_generation_passes_a_fresh_fingerprint(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_shuffle_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    """An explicit fingerprint keeps datasets from hashing the assembler and its tokenizer on every call."""
    assembler = TabularDataExampleAssembler(
        dataset=fixture_iris_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_shuffle_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    with patch.object(Dataset, "from_generator") as from_generator:
        assembler._run_example_generation(assembler._fill_context_with_records_generator, fixture_iris_dataset)
        assembler._run_example_generation(assembler._fill_context_with_records_generator, fixture_iris_dataset)

    fingerprints = [call.kwargs["fingerprint"] for call in from_generator.call_args_list]
    assert all(isinstance(fingerprint, str) and fingerprint for fingerprint in fingerprints)
    assert len(set(fingerprints)) == 2


def test_tabular_data_assembler_dp(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_llm_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    # Set max_sequences_per_example=1 for DP mode (1 record per example)
    fixture_llm_metadata.max_sequences_per_example = 1
    assembler = TabularDataExampleAssembler(
        dataset=fixture_iris_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_llm_metadata,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    examples = assembler.assemble_training_examples()
    assert examples.stats["records_per_example"].min == 1
    assert examples.stats["records_per_example"].max == 1


def test_assembler_schema_tokenization_exception(
    fixture_pems_sf_sample_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_llm_metadata,
    fixture_session_cache_dir,
    fixture_assembler_config: SafeSynthesizerParameters,
):
    # Use a small context size so this test exercises the max-token limit (default is 12k for non-tinyllama).
    fixture_llm_metadata.base_max_seq_length = 2048
    with pytest.raises(
        GenerationError,
        match="The dataset schema requires more tokens than the max length of the model.",
    ):
        _ = TrainingExampleAssembler.from_data(
            dataset=fixture_pems_sf_sample_dataset,
            tokenizer=fixture_tokenizer,
            metadata=fixture_llm_metadata,
            config=fixture_assembler_config,
            cache_file_path=fixture_session_cache_dir,
            seed=1,
        )


def test_assembler_max_new_token_tokenization_exception(
    fixture_iris_dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_llm_metadata: ModelMetadata,
    fixture_session_cache_dir,
):
    expected_snippet = "At least one record requires more tokens than fit in the available context length."

    with pytest.raises(GenerationError, match=expected_snippet):
        # deliberately reducing max_seq_length to be very small so that records don't fit
        # even though the schema itself fits (schema is 57 tokens for iris)
        fixture_llm_metadata.base_max_seq_length = 60
        _ = TabularDataExampleAssembler(
            dataset=fixture_iris_dataset,
            metadata=fixture_llm_metadata,
            tokenizer=fixture_tokenizer,
            cache_file_path=fixture_session_cache_dir,
            seed=1,
        )


def test_grouped_data_assembler(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_assembler_config: SafeSynthesizerParameters,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
):
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        pretrained_model=fixture_tokenizer.name_or_path,
        # Provide specific values for auto params as auto param resolution
        # only happens in the skynet or jarvis implementations.
        num_input_records_to_sample=5000,
        rope_scaling_factor=1,
    )
    llm_metadata = ModelMetadata(
        base_max_seq_length=2048,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
        model_name_or_path=fixture_tokenizer.name_or_path,
        autoconfig=fixture_autoconfig,
    )

    assembler = TrainingExampleAssembler.from_data(
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=llm_metadata,
        config=config,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )

    assert assembler.num_records_total == 578
    assert assembler.num_records_train == 578
    assert assembler.num_records_validation == 0

    examples = assembler.assemble_training_examples()
    assert examples.train.num_rows == 7
    assert examples.test is None
    assert round(examples.stats["tokens_per_record"].mean, 4) == 19.0
    assert round(examples.stats["tokens_per_group"].mean, 4) == 219.64
    assert round(examples.stats["tokens_per_example"].mean, 4) == 1628.1429
    assert round(examples.stats["records_per_example"].mean, 4) == 82.5714
    assert round(examples.stats["groups_per_example"].mean, 4) == 7.1429


def test_grouped_data_assembler_training_examples_low_decimal(
    fixture_sample_patient_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
):
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="patient_name",
        order_training_examples_by="timestamp",
        pretrained_model=fixture_tokenizer.name_or_path,
        # Provide specific values for auto params as auto param resolution
        # only happens in the skynet or jarvis implementations.
        num_input_records_to_sample=5000,
        rope_scaling_factor=1,
    )
    llm_metadata = ModelMetadata(
        model_name_or_path=fixture_tokenizer.name_or_path,
        base_max_seq_length=2048,
        autoconfig=fixture_autoconfig,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
    )
    assert llm_metadata is not None
    assembler = TrainingExampleAssembler.from_data(
        dataset=fixture_sample_patient_dataset,
        tokenizer=fixture_tokenizer,
        metadata=llm_metadata,
        config=config,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    assert assembler.num_records_total == 200
    assert assembler.num_records_train == 200
    assert assembler.num_records_validation == 0

    examples = assembler.assemble_training_examples(data_fraction=1.01)
    assert examples.train.num_rows == 3
    assert examples.test is None
    assert round(examples.stats["tokens_per_record"].mean, 4) == 18.88
    assert round(examples.stats["tokens_per_group"].mean, 4) == 314.6667
    assert round(examples.stats["tokens_per_example"].mean, 4) == 1431.3333
    assert round(examples.stats["records_per_example"].mean, 4) == 73.3333
    assert round(examples.stats["groups_per_example"].mean, 4) == 4.3333


def test_grouped_data_assembler_training_examples_high_decimal(
    fixture_sample_patient_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
):
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="patient_name",
        order_training_examples_by="timestamp",
        pretrained_model=fixture_tokenizer.name_or_path,
        # Provide specific values for auto params as auto param resolution
        # only happens in the skynet or jarvis implementations.
        num_input_records_to_sample=5000,
        rope_scaling_factor=1,
    )
    llm_metadata = ModelMetadata(
        base_max_seq_length=2048,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
        model_name_or_path=fixture_tokenizer.name_or_path,
        autoconfig=fixture_autoconfig,
    )
    assembler = TrainingExampleAssembler.from_data(
        dataset=fixture_sample_patient_dataset,
        metadata=llm_metadata,
        tokenizer=fixture_tokenizer,
        config=config,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    assert assembler.num_records_total == 200
    assert assembler.num_records_train == 200
    assert assembler.num_records_validation == 0

    examples = assembler.assemble_training_examples(data_fraction=2.999)
    assert examples.train.num_rows == 7
    assert examples.test is None
    assert round(examples.stats["tokens_per_record"].mean, 4) == 18.88
    assert round(examples.stats["tokens_per_group"].mean, 4) == 314.6667
    assert round(examples.stats["tokens_per_example"].mean, 4) == 1667.5714
    assert round(examples.stats["records_per_example"].mean, 4) == 85.7143
    assert round(examples.stats["groups_per_example"].mean, 4) == 5.1429


def test_grouped_data_assembler_shorter_context_with_test_split(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
):
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        pretrained_model=fixture_tokenizer.name_or_path,
        # Provide specific values for auto params as auto param resolution
        # only happens in the skynet or jarvis implementations.
        num_input_records_to_sample=5000,
        rope_scaling_factor=1,
        validation_ratio=0.2,
    )
    llm_metadata = ModelMetadata(
        base_max_seq_length=512,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
        model_name_or_path=fixture_tokenizer.name_or_path,
        autoconfig=fixture_autoconfig,
    )
    assembler = TrainingExampleAssembler.from_data(
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=llm_metadata,
        config=config,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    assembler = cast(GroupedDataExampleAssembler, assembler)

    assert assembler.num_records_total == 578
    assert assembler.num_records_train == 463
    assert assembler.num_records_validation == 115
    assert assembler.num_groups_train == 40
    assert assembler.num_groups_validation == 10
    assert (
        assembler.num_groups_train + assembler.num_groups_validation
        == cast(pd.DataFrame, fixture_chickweight_dataset.to_pandas())["Chick"].nunique()
    )

    examples = assembler.assemble_training_examples()

    assert examples.train.num_rows == 37
    assert examples.test is not None
    assert examples.test.num_rows == 9
    assert round(examples.stats["tokens_per_record"].mean, 4) == 19.0
    assert round(examples.stats["tokens_per_group"].mean, 4) == 219.925
    assert round(examples.stats["tokens_per_example"].mean, 4) == 284.9189
    assert round(examples.stats["records_per_example"].mean, 4) == 12.5135
    assert round(examples.stats["groups_per_example"].mean, 4) == 1.0811
    # Holdout groups must not inflate the training-derived generation bound.
    assert examples.stats["records_per_group"].count == assembler.num_groups_train
    assert assembler.stats_val["records_per_group"].count == assembler.num_groups_validation


def test_grouped_data_assembler_dp(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
):
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        pretrained_model=fixture_tokenizer.name_or_path,
        # Provide specific values for auto params as auto param resolution
        # only happens in the skynet or jarvis implementations.
        num_input_records_to_sample=5000,
        rope_scaling_factor=1,
        validation_ratio=0.2,
    )
    llm_metadata = ModelMetadata(
        base_max_seq_length=2048,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
        model_name_or_path=fixture_tokenizer.name_or_path,
        autoconfig=fixture_autoconfig,
        # Set max_sequences_per_example=1 for DP mode (1 group per example)
        max_sequences_per_example=1,
    )
    assembler = TrainingExampleAssembler.from_data(
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=llm_metadata,
        config=config,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    assert isinstance(assembler, GroupedDataExampleAssembler)
    examples = assembler.assemble_training_examples()
    assert examples.stats["groups_per_example"].min == 1
    assert examples.stats["groups_per_example"].max == 1


def test_grouped_data_assembler_context_width_exception(
    fixture_dow_jones_index_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
):
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="stock",
        order_training_examples_by="date",
        pretrained_model=fixture_tokenizer.name_or_path,
        # Provide specific values for auto params as auto param resolution
        # only happens in the skynet or jarvis implementations.
        num_input_records_to_sample=5000,
        rope_scaling_factor=1,
    )
    llm_metadata = ModelMetadata(
        # Use a small context so at least one group exceeds it during example generation.
        # Must be large enough for initial tokenization to pass but small enough that
        # the generator hits context limit.
        base_max_seq_length=512,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
        model_name_or_path=fixture_tokenizer.name_or_path,
        autoconfig=fixture_autoconfig,
    )
    assembler = TrainingExampleAssembler.from_data(
        dataset=fixture_dow_jones_index_dataset,
        tokenizer=fixture_tokenizer,
        metadata=llm_metadata,
        config=config,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    with pytest.raises(
        GenerationError,
        match="The generator provided for dataset generation ran into errors.",
    ):
        _ = assembler.assemble_training_examples()


def test_create_tabular_example_assembler(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_assembler_config: SafeSynthesizerParameters,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
):
    llm_metadata = ModelMetadata(
        base_max_seq_length=2048,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
        model_name_or_path=fixture_tokenizer.name_or_path,
        autoconfig=fixture_autoconfig,
    )
    assert isinstance(
        TrainingExampleAssembler.from_data(
            dataset=fixture_iris_dataset,
            tokenizer=fixture_tokenizer,
            metadata=llm_metadata,
            config=fixture_assembler_config,
            cache_file_path=fixture_session_cache_dir,
        ),
        TabularDataExampleAssembler,
    )


def test_create_group_example_assembler(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
):
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="Chick",
        pretrained_model=fixture_tokenizer.name_or_path,
        # Provide specific values for auto params as auto param resolution
        # only happens in the skynet or jarvis implementations.
        num_input_records_to_sample=5000,
        rope_scaling_factor=1,
    )
    llm_metadata = ModelMetadata(
        model_name_or_path=fixture_tokenizer.name_or_path,
        base_max_seq_length=2048,
        autoconfig=fixture_autoconfig,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
    )
    assert isinstance(
        TrainingExampleAssembler.from_data(
            dataset=fixture_chickweight_dataset,
            tokenizer=fixture_tokenizer,
            metadata=llm_metadata,
            config=config,
            cache_file_path=fixture_session_cache_dir,
        ),
        GroupedDataExampleAssembler,
    )


@pytest.fixture
def fixture_sequential_metadata(
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
) -> ModelMetadata:
    """Create ModelMetadata for SequentialExampleAssembler tests."""
    return ModelMetadata(
        base_max_seq_length=2048,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
        model_name_or_path=fixture_tokenizer.name_or_path,
        autoconfig=fixture_autoconfig,
    )


def test_sequential_assembler_reorders_columns(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    """Test that SequentialExampleAssembler puts group and order columns first."""
    assembler = SequentialExampleAssembler(
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    assert assembler.schema_prompt.index("Chick") < assembler.schema_prompt.index("Time")


@pytest.mark.parametrize(
    ("group_by", "order_by", "missing_role"),
    [
        ("nonexistent_group", "Time", "Group by"),
        ("Chick", "nonexistent_order", "Order by"),
    ],
)
def test_sequential_assembler_raises_parameter_error_for_missing_required_columns(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
    group_by: str,
    order_by: str,
    missing_role: str,
):
    """Direct constructor callers should get actionable user-facing errors."""
    with pytest.raises(ParameterError, match=f"{missing_role} column 'nonexistent_"):
        SequentialExampleAssembler(
            dataset=fixture_chickweight_dataset,
            tokenizer=fixture_tokenizer,
            metadata=fixture_sequential_metadata,
            group_training_examples_by=group_by,
            order_training_examples_by=order_by,
            cache_file_path=fixture_session_cache_dir,
            seed=1,
        )


def test_sequential_assembler_excludes_pseudo_group_from_schema(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    """Test that SequentialExampleAssembler excludes PSEUDO_GROUP_COLUMN from schema."""
    df = cast(pd.DataFrame, fixture_iris_dataset.to_pandas())
    df[PSEUDO_GROUP_COLUMN] = 0
    dataset_with_pseudo = Dataset.from_pandas(df)

    assembler = SequentialExampleAssembler(
        dataset=dataset_with_pseudo,
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        group_training_examples_by=PSEUDO_GROUP_COLUMN,
        order_training_examples_by="sepal.length",
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )
    assert PSEUDO_GROUP_COLUMN not in assembler.schema_prompt


def test_sequential_assembler_sorts_records_by_group_and_order(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    """Test that SequentialExampleAssembler sorts records correctly within groups."""
    assembler = SequentialExampleAssembler(
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        cache_file_path=fixture_session_cache_dir,
        seed=42,
    )

    assert assembler.training_dataset is not None
    training_df = cast(pd.DataFrame, assembler.training_dataset.to_pandas())
    for chick_id, group_df in training_df.groupby("Chick"):
        time_values = group_df["Time"].tolist()
        assert time_values == sorted(time_values), f"Time values not sorted for Chick {chick_id}"


def test_sequential_assembler_token_budget(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    """Test that SequentialExampleAssembler token budget sampling works correctly."""
    import numpy as np

    assembler = SequentialExampleAssembler(
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        cache_file_path=fixture_session_cache_dir,
        seed=42,
    )

    max_tokens = 1000
    assembler._window_rng = np.random.default_rng(42)

    budget_train = assembler._next_token_budget(max_tokens, is_val=False)
    assert 700 <= budget_train <= 1000  # Training: 0.7-1.0 of max

    budget_val = assembler._next_token_budget(max_tokens, is_val=True)
    assert budget_val == max_tokens  # Validation: always max


def test_sequential_assembler_group_values(
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_sequential_metadata: ModelMetadata,
):
    """Test that SequentialExampleAssembler returns typed group values in order."""
    # Create a small, controlled dataset with 2 groups and known values
    df = pd.DataFrame(
        {
            "group": ["A", "A", "A", "B", "B"],
            "time": [1, 2, 3, 1, 2],
            "value": [10, 20, 30, 100, 200],
        }
    )
    dataset = Dataset.from_pandas(df)

    assembler = SequentialExampleAssembler(
        dataset=dataset,
        tokenizer=fixture_tokenizer,
        metadata=fixture_sequential_metadata,
        group_training_examples_by="group",
        order_training_examples_by="time",
        cache_file_path=fixture_session_cache_dir,
        seed=42,
    )

    assert assembler._get_timeseries_group_values() == ["A", "B"]


def test_should_flush_example_boundary_conditions():
    """Test _should_flush_example returns correct values for boundary conditions.

    This is a pure function with no side effects, so multiple test cases
    in one method is appropriate.
    """
    # Group boundary triggers flush
    assert (
        _should_flush_example(
            prev_row_idx=1,
            row_idx=2,
            current_group_value="A",
            record_group="B",
            num_sequences=1,
            max_sequences=10,
            token_total=50,
            record_len=10,
            token_budget=100,
        )
        is True
    )

    # Token budget triggers flush
    assert (
        _should_flush_example(
            prev_row_idx=1,
            row_idx=2,
            current_group_value="A",
            record_group="A",
            num_sequences=1,
            max_sequences=10,
            token_total=95,
            record_len=10,
            token_budget=100,
        )
        is True
    )

    # Max sequences triggers flush
    assert (
        _should_flush_example(
            prev_row_idx=1,
            row_idx=2,
            current_group_value="A",
            record_group="A",
            num_sequences=10,
            max_sequences=10,
            token_total=50,
            record_len=10,
            token_budget=100,
        )
        is True
    )

    # No flush when within limits
    assert (
        _should_flush_example(
            prev_row_idx=1,
            row_idx=2,
            current_group_value="A",
            record_group="A",
            num_sequences=1,
            max_sequences=10,
            token_total=50,
            record_len=10,
            token_budget=100,
        )
        is False
    )

    # Row index restart boundary triggers flush
    assert (
        _should_flush_example(
            prev_row_idx=5,
            row_idx=0,  # Went backwards - dataset restart
            current_group_value="A",
            record_group="A",
            num_sequences=1,
            max_sequences=10,
            token_total=50,
            record_len=10,
            token_budget=100,
        )
        is True
    )


def test_sequential_assembler_end_to_end(
    fixture_chickweight_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
):
    """End-to-end test: SequentialExampleAssembler creates valid examples."""
    config = SafeSynthesizerParameters.from_params(
        group_training_examples_by="Chick",
        order_training_examples_by="Time",
        pretrained_model=fixture_tokenizer.name_or_path,
        num_input_records_to_sample=5000,
        rope_scaling_factor=1,
    )
    config.time_series.is_timeseries = True
    max_seq_length = 256
    llm_metadata = ModelMetadata(
        base_max_seq_length=max_seq_length,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
        model_name_or_path=fixture_tokenizer.name_or_path,
        autoconfig=fixture_autoconfig,
    )

    assembler = TrainingExampleAssembler.from_data(
        dataset=fixture_chickweight_dataset,
        tokenizer=fixture_tokenizer,
        metadata=llm_metadata,
        config=config,
        cache_file_path=fixture_session_cache_dir,
        seed=1,
    )

    assert isinstance(assembler, SequentialExampleAssembler)
    assert assembler.num_records_total == 578

    examples = assembler.assemble_training_examples()
    assert examples.train.num_rows > 0

    # All examples should respect max sequence length
    for i in range(examples.train.num_rows):
        num_tokens = len(examples.train[i]["input_ids"])
        assert num_tokens <= max_seq_length

    # Verify each example has records from only one group and Time values are ordered
    for i in range(examples.train.num_rows):
        input_ids = examples.train[i]["input_ids"]
        text = fixture_tokenizer.decode(input_ids, skip_special_tokens=True)
        assert isinstance(text, str)
        record_strings = extract_records_from_jsonl_string(text)
        records = [json.loads(r) for r in record_strings]

        if len(records) > 0:
            # All records in an example should have the same Chick (group) value
            chick_values = [r.get("Chick") for r in records if "Chick" in r]
            if chick_values:
                assert len(set(chick_values)) == 1, f"Example {i} has records from multiple groups: {set(chick_values)}"

            # Time values should be in ascending order within each example
            records_with_time = [r for r in records if "Time" in r]
            if len(records_with_time) > 1:
                assert check_if_records_are_ordered(records_with_time, "Time"), (
                    f"Example {i} has Time values out of order"
                )


def test_sequential_assembler_single_group_with_pseudo_column(
    fixture_iris_dataset: Dataset,
    fixture_tokenizer: PreTrainedTokenizer,
    fixture_session_cache_dir: str,
    fixture_autoconfig: PretrainedConfig,
):
    """Test SequentialExampleAssembler with a single group using pseudo column."""
    # Add pseudo group column to simulate ungrouped time series
    # Adding pseudo group is already tested in test_timeseries_preprocessing.py
    df = cast(pd.DataFrame, fixture_iris_dataset.to_pandas())
    df[PSEUDO_GROUP_COLUMN] = 0  # All records in one group
    df["timestamp"] = range(len(df))  # Add a synthetic timestamp column
    dataset_with_pseudo = Dataset.from_pandas(df)

    max_seq_length = 512
    llm_metadata = ModelMetadata(
        base_max_seq_length=max_seq_length,
        prompt_config=LLMPromptConfig(
            template=PROMPT_TEMPLATE,
            add_bos_token_to_prompt=True,
            add_eos_token_to_prompt=True,
            bos_token="<s>",
            bos_token_id=1,
            eos_token="</s>",
            eos_token_id=2,
        ),
        model_name_or_path=fixture_tokenizer.name_or_path,
        autoconfig=fixture_autoconfig,
    )

    assembler = SequentialExampleAssembler(
        dataset=dataset_with_pseudo,
        tokenizer=fixture_tokenizer,
        metadata=llm_metadata,
        group_training_examples_by=PSEUDO_GROUP_COLUMN,
        order_training_examples_by="timestamp",
        cache_file_path=fixture_session_cache_dir,
        seed=42,
    )

    # Verify pseudo group column is excluded from schema prompt
    assert PSEUDO_GROUP_COLUMN not in assembler.schema_prompt

    # Verify assembler processes all records
    assert assembler.num_records_total == len(fixture_iris_dataset)

    examples = assembler.assemble_training_examples()
    assert examples.train.num_rows > 0

    # All examples should respect max sequence length
    for i in range(examples.train.num_rows):
        num_tokens = len(examples.train[i]["input_ids"])
        assert num_tokens <= max_seq_length

    # Verify timestamp ordering is maintained within each example
    for i in range(examples.train.num_rows):
        input_ids = examples.train[i]["input_ids"]
        text = fixture_tokenizer.decode(input_ids, skip_special_tokens=True)
        assert isinstance(text, str)
        record_strings = extract_records_from_jsonl_string(text)
        records = [json.loads(r) for r in record_strings]

        if len(records) > 1:
            # Timestamp values should be in ascending order
            records_with_timestamp = [r for r in records if "timestamp" in r]
            if len(records_with_timestamp) > 1:
                assert check_if_records_are_ordered(records_with_timestamp, "timestamp"), (
                    f"Example {i} has timestamps out of order"
                )

            # Pseudo group column should not appear in the records (excluded from JSONL)
            for record in records:
                assert PSEUDO_GROUP_COLUMN not in record, f"Pseudo group column found in record: {record}"
