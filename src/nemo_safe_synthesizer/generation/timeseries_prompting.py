# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prompt construction helpers for time-series generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

from ..data_processing.prompt_tokens import EncodeOnlyTokenizer, encode_prompt_token_ids, wrap_sequence_token_ids
from ..data_processing.record_utils import ParsedRecord, records_to_jsonl
from ..defaults import PSEUDO_GROUP_COLUMN
from ..errors import GenerationError, ParameterError
from ..llm.metadata import LLMPromptConfig

__all__ = [
    "build_partial_record_prefix",
    "build_record_history",
    "build_training_compatible_prompt_token_ids",
]


def _schema_types(schema: Mapping[str, object], column: str) -> list[str]:
    """Return the declared JSON types for a schema column.

    Prefix seed values do not always retain their training-data types: group
    IDs become strings when stored as dictionary keys, and configured
    timestamps may be strings even when the schema expects a number. Reading
    and normalizing both scalar and list-valued JSON Schema ``type`` fields
    lets the caller restore those values to the training-compatible JSON type.

    Args:
        schema: Saved JSON schema containing a ``properties`` mapping.
        column: Column whose declared types should be returned.

    Returns:
        Declared type names, or an empty list when the column has no standard
        string or list-valued ``type`` declaration.

    Raises:
        GenerationError: If the schema has no properties mapping or does not
            define the requested column.
    """
    properties_value = schema.get("properties")
    if not isinstance(properties_value, Mapping):
        raise GenerationError("The saved schema has no valid 'properties' mapping.")
    properties = cast(Mapping[str, object], properties_value)
    column_schema_value = properties.get(column)
    if not isinstance(column_schema_value, Mapping):
        raise GenerationError(f"The saved schema has no definition for time-series prefix column {column!r}.")
    column_schema = cast(Mapping[str, object], column_schema_value)
    schema_type = column_schema.get("type")
    if isinstance(schema_type, str):
        return [schema_type]
    if isinstance(schema_type, list) and all(isinstance(item, str) for item in schema_type):
        return cast(list[str], schema_type)
    return []


def _coerce_prefix_value(schema: Mapping[str, object], column: str, value: object) -> object:
    """Coerce a known prefix value to the column's JSON schema type.

    Args:
        schema: Saved JSON schema used to determine the target type.
        column: Prefix column receiving the value.
        value: Group or timestamp value to serialize.

    Returns:
        The value converted to the declared integer, number, or string type.
        For an enum column without a declared type, the enum entry whose text
        matches ``value`` (so a saved ``"0"`` timestamp becomes the training
        ``0``). Other values are returned unchanged.

    Raises:
        GenerationError: If schema lookup fails or a numeric conversion is not
            possible.
    """
    schema_types = _schema_types(schema, column)
    if not schema_types:
        properties = cast(Mapping[str, Mapping[str, object]], schema["properties"])
        enum_values = properties[column].get("enum")
        if isinstance(enum_values, list) and value not in enum_values:
            matches = [entry for entry in enum_values if str(entry) == str(value)]
            if len(matches) == 1:
                return matches[0]
        return value
    try:
        if "integer" in schema_types:
            return int(value)  # ty: ignore[invalid-argument-type]
        if "number" in schema_types:
            return float(value)  # ty: ignore[invalid-argument-type]
    except (TypeError, ValueError) as exc:
        raise GenerationError(
            f"Could not serialize value {value!r} for time-series prefix column {column!r} as {schema_types!r}."
        ) from exc
    if "string" in schema_types and value is not None:
        return str(value)
    return value


def _check_enum_membership(schema: Mapping[str, object], column: str, value: object) -> None:
    """Reject a prefix value that the saved enum for ``column`` never contained.

    Raises:
        ParameterError: If ``column`` is an enum column and ``value`` is not one
            of its training values.
    """
    properties = cast(Mapping[str, Mapping[str, object]], schema["properties"])
    enum_values = properties[column].get("enum")
    if isinstance(enum_values, list) and value not in enum_values:
        raise ParameterError(
            f"Condition value {value!r} for column {column!r} was not seen in training. "
            f"Choose one of the training values for this column."
        )


def _ordered_condition_values(
    *,
    columns: Sequence[str],
    schema: Mapping[str, object],
    condition: Mapping[str, object],
    start: int,
) -> dict[str, object]:
    """Validate and coerce condition values that must occupy ``columns[start:]`` in order.

    Raises:
        ParameterError: If the condition columns are not the columns that follow
            ``start``, cover every remaining column, or use values unseen in training.
    """
    condition_columns = list(condition)
    if not condition_columns:
        raise ParameterError("A condition must name at least one column.")
    expected = list(columns[start : start + len(condition_columns)])
    if expected != condition_columns:
        raise ParameterError(
            f"Condition columns {condition_columns} must be the training columns that follow the "
            f"{start} leading key column(s), in order; the trained schema has {expected} there. "
            "Move the condition columns to the front of the training data and retrain."
        )
    if start + len(condition_columns) >= len(columns):
        raise ParameterError("A condition must leave at least one column for the model to generate.")
    ordered: dict[str, object] = {}
    for column in condition_columns:
        value = _coerce_prefix_value(schema, column, condition[column])
        _check_enum_membership(schema, column, value)
        ordered[column] = value
    return ordered


def build_partial_record_prefix(
    *,
    columns: Sequence[str],
    schema: Mapping[str, object],
    group_column: str,
    group_id: object,
    timestamp_column: str,
    start_timestamp: str | int,
    condition: Mapping[str, object] | None = None,
) -> str:
    """Build an incomplete record matching the training serialization.

    Args:
        columns: Saved JSON schema columns in generation order.
        schema: Saved JSON schema used to coerce known values.
        group_column: Configured group column, including the pseudo-group value.
        group_id: Group value for this generation stream.
        timestamp_column: Configured timestamp column.
        start_timestamp: Timestamp (or sequence index) of the record to generate.
        condition: Optional values for the columns that follow the group and
            timestamp columns, in schema order.

    Returns:
        An incomplete JSON record ending with the opening quote of the next
        field name. Including the training ``,"`` token keeps the standalone
        prefix tokenization identical to the beginning of a complete training
        record. The record begins directly with ``{`` because training places
        the sequence BOS token immediately before the first JSON byte.

    Examples:
        Given columns beginning with ``acct_id``, ``txn_index``, and
        ``cardholder``, a group ID of ``"ACCT-001"``, and a starting transaction
        index of ``1``, the returned prefix is::

            {"acct_id":"ACCT-001","txn_index":1,"

        The model completes the next field name and the rest of the record.

        With ``condition={"cardholder": "Ada"}`` the prefix continues with
        that column::

            {"acct_id":"ACCT-001","txn_index":1,"cardholder":"Ada","

    Raises:
        GenerationError: If the saved artifact cannot support a partial prefix.
        ParameterError: If ``condition`` does not fit the trained column order
            or uses values unseen in training.
    """
    seed_values: dict[str, object] = {}
    # The pseudo-group is internal bookkeeping for an originally ungrouped
    # dataset, so it must not appear in the generated record prefix.
    if group_column != PSEUDO_GROUP_COLUMN:
        seed_values[group_column] = group_id
    seed_values[timestamp_column] = start_timestamp

    prefix_columns = [column for column in columns if column in seed_values]
    expected_prefix_columns = (
        [timestamp_column] if group_column == PSEUDO_GROUP_COLUMN else [group_column, timestamp_column]
    )
    if (
        prefix_columns != expected_prefix_columns
        or list(columns[: len(expected_prefix_columns)]) != expected_prefix_columns
    ):
        raise GenerationError(
            "The saved time-series schema does not begin with the configured group and timestamp columns. "
            "Retrain the model with the current time-series preprocessing before generating."
        )

    ordered_values = {column: _coerce_prefix_value(schema, column, seed_values[column]) for column in prefix_columns}
    if condition is not None:
        ordered_values |= _ordered_condition_values(
            columns=columns, schema=schema, condition=condition, start=len(expected_prefix_columns)
        )
    serialized = records_to_jsonl([ordered_values]).rstrip("\n")
    if not serialized.endswith("}"):
        raise GenerationError("Could not serialize the initial time-series partial record.")
    return f'{serialized[:-1]},"'


def build_record_history(records: Sequence[ParsedRecord]) -> str:
    """Build prompt history from exact model-emitted record text.

    Training inserts the sequence BOS token immediately before the first record,
    with no intervening whitespace. The caller adds that BOS token separately,
    so this helper returns only the exact newline-terminated record bytes.

    Args:
        records: Accepted records in chronological order.

    Returns:
        A sequence of newline-terminated records, or an empty string when no
        records are provided.
    """
    if not records:
        return ""
    return "".join(f"{record.text}\n" for record in records)


def build_training_compatible_prompt_token_ids(
    *,
    tokenizer: EncodeOnlyTokenizer,
    prompt_config: LLMPromptConfig,
    prompt: str,
    record_context: str | Sequence[str],
) -> list[int]:
    """Build the token prefix seen before record continuation during training.

    This mirrors ``Example`` construction: encode the schema prompt without
    tokenizer-defined special tokens, apply the configured prompt BOS/EOS
    tokens, add the sequence BOS token, then append the prefix or history
    record context. Building IDs explicitly is necessary for tokenizers such as
    SmolLM3's, which do not add ``<|im_start|>`` automatically at inference.

    Args:
        tokenizer: Tokenizer used by the generation engine.
        prompt_config: Saved special-token settings.
        prompt: Schema prompt text used during training.
        record_context: Partial first record, or separately encoded history records.
            Encoding history records individually mirrors training, which
            tokenizes each newline-terminated JSON record before concatenation.

    Returns:
        Prompt token IDs whose boundary exactly matches a training example.
    """
    prompt_ids = encode_prompt_token_ids(
        prompt,
        tokenizer=tokenizer,
        prompt_config=prompt_config,
    )

    context_ids: list[int] = []
    context_segments = [record_context] if isinstance(record_context, str) else record_context
    for segment in context_segments:
        context_ids.extend(tokenizer.encode(segment, add_special_tokens=False))
    return [
        *prompt_ids,
        *wrap_sequence_token_ids(
            context_ids,
            prompt_config=prompt_config,
            include_eos=False,
        ),
    ]
