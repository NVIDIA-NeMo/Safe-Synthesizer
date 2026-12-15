# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LLM classification: an OpenAI-compatible LLM revises rule-based classification, and maps sampler values.

The LLM reads each column's value type, pattern and counts from the dataset profile, the entity
type rule-based classification gave it, and a few sample values, and answers with the entity type
it finds and, for an ID or free-text column, whether its values may contain personal
information, which decides whether it is replaced. The same LLM proposes patterns for TEXT
columns, chooses dependencies between replaced columns, and maps dataset values to sampler values.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Literal, TypeVar, cast

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from ...config.column_classification import ColumnClassificationParameters
from ...config.columns import ValueType
from ...config.replace_pii import (
    ALLOWED_DEPENDS_ON,
    ENTITIES,
    ENTITY_BY_TYPE,
    EXCLUSIVE_DEPENDS_ON_GROUPS,
    ConditioningColumn,
    DataToSamplerValueMapping,
    EntityType,
    PiiColumnPlan,
    PiiReplacementPlan,
    is_columns_to_replace_type,
)
from ...data_processing.column_settings import Classification
from ...data_processing.dataset_profile import REPLACED_WHEN_PERSONAL, ColumnProfile, format_datetimes
from ...errors import GenerationError, InternalError, ParameterError
from ...observability import get_logger
from ..llm_client import (
    InferenceSettings,
    InvalidInferenceResponse,
    LLMTransport,
    OpenAICompatibleTransport,
    TransientInferenceError,
    resolve_inference_settings,
)
from ..sampler_catalog import SamplerValueCatalog
from .dependency_mappings import DependencyMappingInput, mapping_inputs
from .patterns import pattern_grammar_catalog
from .resolver import PlanCompletion, PlanDiscoveryInput, PlanEnhancer
from .validation import column_pattern_issue, column_pattern_syntax_issue, identifier_mask_capacity_issue

__all__ = [
    "LLMPlanEnhancer",
]

# Every request is split into batches of at most this many entries (columns
# or dependency targets) and this many bytes of compact JSON evidence.
# Batches are small because a reasoning model restates its instructions before it
# reaches the entries, so a capped thinking budget, such as the local Nemotron
# profile's, covers only the first few. Entries past that point were answered
# without reasoning: person-name columns late in a wide table were missed, and
# dependency targets were linked to the first listed source column. Batches run
# concurrently up to max_workers.
MAX_BATCH_ENTRIES = 8
MAX_BATCH_BYTES = 48 * 1024
MAX_REQUEST_ATTEMPTS = 3
RETRY_BASE_DELAY_SECONDS = 1.0
RETRY_MAX_DELAY_SECONDS = 30.0
MAX_COLUMN_SAMPLES = 8
MAX_COLUMN_SAMPLE_LENGTH = 128
MAX_MAPPING_SOURCE_VALUES = 256
MAX_MAPPING_REQUEST_BYTES = 48 * 1024
# Rows shown with each dependency target. Column samples are drawn per column, so they cannot show whether a
# source column describes the same person as the target; a few aligned rows can.
MAX_ALIGNED_SAMPLES = 3
MAX_ALIGNED_SAMPLE_LENGTH = 64

logger = get_logger(__name__)


class _StructuredResponse(BaseModel):
    """Strict base for LLM-authored response envelopes."""

    model_config = ConfigDict(extra="forbid")


class _ProposedClassification(_StructuredResponse):
    """One LLM entity-type classification; its pattern comes from a separate request.

    ``replace`` answers, for a ``REPLACED_WHEN_PERSONAL`` entity type, whether the column's values
    may contain personal information; it is ignored for other entity types. Strict structured output makes the
    model write it for every column.
    """

    column_name: str
    entity_type: EntityType
    replace: bool | None = None


class _ClassificationResponse(_StructuredResponse):
    classifications: list[_ProposedClassification]


class _ProposedPattern(_StructuredResponse):
    """One LLM pattern proposal before NSS drops a pattern it cannot use.

    An LLM pattern that cannot apply is harmless and unambiguous to drop, so it must not fail the
    whole batch.
    """

    column_name: str
    pattern: str | None


class _PatternResponse(_StructuredResponse):
    patterns: list[_ProposedPattern]


class _PatternRepairResponse(_StructuredResponse):
    pattern: str


class _InvalidStructuredOutputError(GenerationError):
    """Structured output stayed invalid after every allowed attempt."""


class _RejectedResponseError(Exception):
    """A well-formed LLM answer that cannot be used; the message is feedback for the next attempt.

    Only this, invalid JSON, and schema errors are retried, so a bug in NSS's own parsing code fails at once
    instead of being sent back to the model as feedback.
    """


class _LLMValueMappingEntry(_StructuredResponse):
    # Fields are documented with attribute docstrings rather than Field(description=...), because this
    # model's JSON schema is sent to the LLM and descriptions would change the planner's input.
    column_name: str
    """Conditioner column whose value is mapped."""

    source_value: str
    """Value as written in the data, such as ``"F"``."""

    sampler_values: list[str]
    """Sampler values the source value stands for, such as ``["female"]``."""


class _LLMValueMappingResponse(_StructuredResponse):
    mappings: list[_LLMValueMappingEntry]
    """One entry per mapped source value."""


ResponseT = TypeVar("ResponseT", bound=_StructuredResponse)
ResultT = TypeVar("ResultT")
BatchT = TypeVar("BatchT")


def _column_samples(values: pd.Series, column: ColumnProfile) -> tuple[str, ...]:
    """Pick a bounded set of distinct values of one column for LLM classification, as text.

    Dates are written with the column's pattern, as the input wrote them. Nulls are removed,
    values are truncated, and duplicates are collapsed. Content hashes assign each distinct value a
    stable priority, so reordering dataframe rows does not change which values are selected. The
    selected values are returned in dataframe order.
    """
    text = format_datetimes(values.dropna(), column.pattern).astype(str)
    distinct = list(dict.fromkeys(value[:MAX_COLUMN_SAMPLE_LENGTH] for value in text.tolist()))
    # Rank distinct values by content to choose a row-order-independent subset, then present that subset in
    # first-occurrence dataframe order. The hashes select values deterministically; they do not anonymize the
    # returned text.
    selected = set(sorted(distinct, key=lambda value: hashlib.sha256(value.encode()).digest())[:MAX_COLUMN_SAMPLES])
    return tuple(value for value in distinct if value in selected)


def _column_evidence(dataframe: pd.DataFrame, column: ColumnProfile) -> dict[str, object]:
    """Return one column's profile and a few sample values, as the LLM reads them for a pattern.

    Example:
        ``{"column_name": "dob", "value_type": "datetime", "pattern": "%m/%d/%Y", "non_null_count": 98,
        "null_count": 2, "unique_count": 95, "singleton_count": 92, "samples": ["01/15/1980", ...]}``
    """
    payload: dict[str, object] = {"column_name": column.name, "value_type": column.value_type.value}
    if column.pattern is not None:
        payload["pattern"] = column.pattern
    if (stats := column.stats) is not None:
        payload |= {
            "non_null_count": stats.non_null_count,
            "null_count": stats.null_count,
            "unique_count": stats.unique_count,
            "singleton_count": stats.singleton_count,
        }
        if column.value_type == ValueType.TEXT:
            payload["mean_spaces"] = round(stats.mean_spaces, 2)
    payload["samples"] = list(_column_samples(dataframe[column.name], column))
    return payload


def _column_payload(discovery_input: PlanDiscoveryInput, column: ColumnProfile) -> dict[str, object]:
    """Return one column's evidence for LLM classification: ``_column_evidence`` and the rules' entity type.

    ``allowed_entity_types`` is sent only for a column whose value type rules some entity types out,
    such as an ``int64`` DataFrame column, which can't be ``phone_number``.
    """
    payload = _column_evidence(discovery_input.dataframe, column)
    if (allowed := _allowed_entity_types(discovery_input, column)) is not None:
        payload["allowed_entity_types"] = allowed
    if (rule := discovery_input.rule_classifications.get(column.name)) is not None:
        payload["rule_entity_type"] = rule.value
    return payload


def _compact_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _json_bytes(value: object) -> int:
    return len(_compact_json(value).encode())


def _bounded_batches(
    payloads: Sequence[dict[str, object]],
    *,
    kind: str,
    name_key: str,
    max_entries: int,
) -> list[list[dict[str, object]]]:
    """Split request entries into batches within ``max_entries`` and ``MAX_BATCH_BYTES``.

    Args:
        payloads: JSON-ready entries, kept in order.
        max_entries: Most entries in one batch.
        kind: Entry description used in the oversize error, such as ``"Column evidence"``.
        name_key: Payload key naming the entry in the oversize error.

    Returns:
        Consecutive, non-empty batches covering every entry.

    Raises:
        ParameterError: If a single entry exceeds ``MAX_BATCH_BYTES`` on its own.
    """
    batches: list[list[dict[str, object]]] = []
    current: list[dict[str, object]] = []
    for payload in payloads:
        if _json_bytes([payload]) > MAX_BATCH_BYTES:
            raise ParameterError(f"{kind} for {payload[name_key]!r} exceeds the 48 KiB LLM evidence limit")
        candidate = [*current, payload]
        if current and (len(candidate) > max_entries or _json_bytes(candidate) > MAX_BATCH_BYTES):
            batches.append(current)
            current = [payload]
        else:
            current = candidate
    if current:
        batches.append(current)
    return batches


def _column_batches(payloads: Sequence[dict[str, object]]) -> list[list[dict[str, object]]]:
    return _bounded_batches(
        payloads,
        kind="Column evidence",
        name_key="column_name",
        max_entries=MAX_BATCH_ENTRIES,
    )


def _allowed_entity_types(discovery_input: PlanDiscoveryInput, column: ColumnProfile) -> list[str] | None:
    """Return, in catalog order, the entity types ``column`` can hold, or ``None`` when it can hold any."""
    allowed = discovery_input.allowed_entity_types(column)
    if len(allowed) == len(ENTITIES):
        return None
    return [entity.entity_type.value for entity in ENTITIES if entity.entity_type in allowed]


def _entity_type_fit_issue(
    discovery_input: PlanDiscoveryInput, proposed: Mapping[str, _ProposedClassification]
) -> str | None:
    """Name each column given an entity type its value type can't hold, with the entity types it can."""
    problems = []
    for name, item in proposed.items():
        column = discovery_input.profile[name]
        if item.entity_type in discovery_input.allowed_entity_types(column):
            continue
        allowed = _allowed_entity_types(discovery_input, column) or []
        problems.append(
            f"{name!r} is stored as {column.value_type.value}, which can't be {item.entity_type.value}; "
            f"choose one of {', '.join(allowed)}"
        )
    if not problems:
        return None
    return "entity_type must be one of the column's allowed_entity_types: " + "; ".join(problems)


def _entity_catalog() -> list[dict[str, str]]:
    """Return every entity type with its definition."""
    return [{"entity_type": entity.entity_type.value, "description": entity.description} for entity in ENTITIES]


def _pattern_syntax(entity_type: EntityType) -> str | None:
    """Name the pattern grammar ``entity_type`` supports, or ``None`` when it takes no pattern."""
    if (syntax := ENTITY_BY_TYPE[entity_type].pattern_syntax) is None:
        return None
    return syntax.name.lower()


def _exclusive_dependency_rule(targets: Sequence[Mapping[str, object]]) -> str:
    """State the source entity types a target in ``targets`` must not combine, in sentences.

    Nested lists of groups were read as puzzles: a reasoning model spent much of its thinking budget checking
    whether a type listed in two families conflicts with itself. The sentences also say when the rule cannot
    apply, so a target with a single source entity type skips the check.

    Only families that some target could break are stated: those where one target's source_options offer types
    from two or more of the family's groups. When no target could break any family, the rule is omitted and
    this returns an empty string.

    Example:
        With the groups [[first_name, last_name, middle_name], [full_name]], the sentence reads "first_name,
        last_name or middle_name together with full_name".
    """

    def either(group: Set[EntityType]) -> str:
        names = sorted(entity_type.value for entity_type in group)
        return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"

    offered = [
        {EntityType(entity_type) for entity_type in cast(Mapping[str, object], target["source_options"])}
        for target in targets
    ]
    relevant = [
        family
        for family in EXCLUSIVE_DEPENDS_ON_GROUPS
        if any(sum(bool(types & group) for group in family) >= 2 for types in offered)
    ]
    if not relevant:
        return ""
    combinations = [" together with ".join(either(group) for group in family) for family in relevant]
    return (
        "3. Some source entity types must not be combined for one target: "
        + ", and ".join(combinations)
        + ". This only matters when a target's source_options offer more than one source entity type; a target "
        "whose source_options offer a single source entity type cannot break it, so skip this check for it.\n"
    )


def _validation_feedback(exc: Exception) -> str:
    """Render a bounded, input-free description of why a response was rejected.

    Pydantic errors are rendered without their inputs so model-authored text
    and samples are not echoed back. The result is capped because it is
    appended to the next attempt's prompt.
    """
    if isinstance(exc, ValidationError):
        details = exc.errors(include_input=False, include_url=False)[:5]
        rendered = "; ".join(
            f"{'.'.join(str(part) for part in item['loc']) or 'response'}: {item['msg']}" for item in details
        )
    else:
        rendered = str(exc)
    return rendered[:800]


def _quoted(names: Sequence[str]) -> str:
    return ", ".join(repr(name) for name in names)


def _usable_pattern(column_name: str, entity_type: EntityType, pattern: str | None) -> str | None:
    """Return the proposed pattern, or ``None`` when NSS could not use it for this column.

    Entity types without a pattern syntax never take a pattern, so dropping one loses nothing.
    """
    if pattern is None or not pattern.strip() or _pattern_syntax(entity_type) is None:
        if pattern is not None:
            logger.debug("Ignoring an LLM-proposed pattern the column cannot use", extra={"column": column_name})
        return None
    return pattern


def _submitted_names(submitted: Iterable[str], returned: Sequence[str]) -> list[str]:
    """Return ``returned`` with each name spelled as the submitted column it names.

    Models drop or add spaces around column names: a CSV header written as ``url, shares`` names a
    column ``" shares"``, which a model may return as ``"shares"``. A returned name that differs from
    exactly one submitted name only in leading and trailing spaces is replaced by that name. Every
    other name is kept as written, so coverage checks still report it.

    Example:
        With submitted ``["url", " shares"]``, returned ``["url ", "shares"]`` becomes ``["url", " shares"]``.
    """
    exact = set(submitted)
    by_trimmed: dict[str, list[str]] = {}
    for name in exact:
        by_trimmed.setdefault(name.strip(), []).append(name)
    return [
        name if name in exact or len(matches := by_trimmed.get(name.strip(), [])) != 1 else matches[0]
        for name in returned
    ]


def _classification_coverage_issue(
    expected: Sequence[str],
    actual: Sequence[str],
    *,
    key: str = "classifications",
) -> str | None:
    """Name the columns that make ``actual`` differ from exactly one entry per ``expected`` column."""
    counts = Counter(actual)
    expected_names = set(expected)
    problems = [
        f"{label}: {_quoted(names)}"
        for label, names in (
            ("missing", [name for name in expected if name not in counts]),
            ("duplicated", sorted(name for name, count in counts.items() if count > 1)),
            ("not submitted", sorted(set(counts) - expected_names)),
        )
        if names
    ]
    if not problems:
        return None
    return f"{key} must contain every submitted column exactly once; " + "; ".join(problems)


def _classification_messages(
    discovery_input: PlanDiscoveryInput,
    batch: Sequence[Mapping[str, object]],
) -> list[dict[str, str]]:
    """Ask for each column's entity type only, revising the rules' answer; patterns are a separate, smaller request.

    Keeping pattern rules out of this request leaves the model's reasoning for the entity types themselves.
    """
    system = (
        "You are helping NVIDIA NeMo Safe Synthesizer (NSS) describe a table before it is used to train a "
        "synthetic-data model. NSS replaces sensitive values with realistic fake values of the same kind, and uses "
        "what each column means to generate and evaluate it. Your job is to say what kind of data each column "
        "holds and, for IDs and free text, whether its values may contain personal information. NSS decides from the "
        "entity type whether to "
        "replace every other column.\n"
        "\n"
        "Input\n"
        "- columns: one entry per submitted column. value_type is how NSS read the values: text, integer or "
        "datetime. pattern, when present, is how the values are written: a strftime format for a datetime, or a "
        "number pattern such as $#,##0.00. The counts are non_null_count, null_count, unique_count (distinct "
        "values), singleton_count (distinct values that appear once) and, for text, mean_spaces (average spaces per "
        "value). allowed_entity_types, when present, lists the only entity types the column can be, because of how "
        "its values are stored. "
        "rule_entity_type is a first guess from NSS's fixed checks on the column's name, values and counts; other "
        "means no check was sure. "
        "samples are a few of its values. A wide table is split across several requests, so these may be only some "
        "of its columns.\n"
        "- entity_catalog: the entity types you may choose from, each with a short definition.\n"
        "- discovery_context.group_column: the column that groups rows (for example, one patient's events). It is "
        "context for the whole table and may not be one of the submitted columns.\n"
        "\n"
        "For each column\n"
        "1. Decide each column from its values, counts and name. The values are evidence on their own, so a column "
        "can hold personal data even when its name says nothing.\n"
        "2. Keep rule_entity_type when the values fit it. Otherwise set entity_type to the catalog entry that matches "
        "what the values mean, or other if none fits. Change it only on clear evidence; when unsure, keep it. A date "
        "column is date_of_birth only when it holds people's birth dates, not dates of events.\n"
        "3. When a column has allowed_entity_types, choose one of them.\n"
        "4. Set replace for a unique_identifier or free_text column: true when its values may contain personal "
        "information, false only when they can't. An ID may when it belongs to one person, such as a customer ID; it "
        "can't when it names a record or a thing, such as an order number. Free text may when people wrote it or it "
        "is about people, even if the samples show no names; it can't when it only labels or names things, such as "
        "category labels. When unsure, set true. For every other entity type, set replace to null.\n"
        "Classify every submitted column.\n"
        "\n"
        "Output\n"
        "Return a JSON object with one key, classifications: a list with one object per submitted column, in the "
        "same order. Do not skip, repeat, or add columns. Each object has exactly the keys column_name, "
        "entity_type (a catalog value) and replace (true, false or null). Example:\n"
        '{"classifications":[{"column_name":"phone","entity_type":"phone_number","replace":null},'
        '{"column_name":"patient_id","entity_type":"unique_identifier","replace":true},'
        '{"column_name":"receipt_no","entity_type":"unique_identifier","replace":false},'
        '{"column_name":"visit_count","entity_type":"other","replace":null}]}'
    )
    user = _compact_json(
        {
            "discovery_context": {"group_column": discovery_input.group_column},
            "entity_catalog": _entity_catalog(),
            "columns": batch,
        }
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _pattern_messages(columns: Sequence[Mapping[str, object]]) -> list[dict[str, str]]:
    """Ask for the format of classified columns whose entity type has a pattern syntax."""
    system = (
        "You are helping NVIDIA NeMo Safe Synthesizer (NSS) de-identify a table. NSS replaces sensitive values with "
        "realistic fake values of the same kind. Each submitted column has already been classified; your job is "
        "only to describe its format, if it has a fixed one, so the fake values look like the real ones.\n"
        "\n"
        "Input\n"
        "- columns: one entry per column, with its name, value_type, counts and sample values, its entity_type, "
        "and the pattern_syntax that entity type supports.\n"
        "- pattern_grammars: the pattern languages you may use.\n"
        "\n"
        "For each column\n"
        "1. Give a pattern only if the sample values all follow one fixed layout (the same prefix, length, "
        "separators, letter case or date order). Names follow a layout when they share letter case and arrangement, "
        "even though their lengths differ. Otherwise set pattern to null.\n"
        "2. A pattern must use exactly the grammar named by the column's pattern_syntax and describe the whole cell "
        "value. Patterns are not regular expressions. Name placeholders such as {first} or {last} do not require "
        "name columns in the table; NSS fills them with a generated name when no related column exists.\n"
        "\n"
        "Output\n"
        "Return a JSON object with one key, patterns: a list with one object per submitted column, in the same "
        "order. Do not skip, repeat, or add columns. Each object has exactly the keys column_name and pattern (a "
        "string or null). Example:\n"
        '{"patterns":[{"column_name":"phone","pattern":"###-###-####"}]}'
    )
    used_syntaxes = {str(column["pattern_syntax"]) for column in columns}
    user = _compact_json(
        {
            "columns": list(columns),
            "pattern_grammars": {
                name: grammar for name, grammar in pattern_grammar_catalog().items() if name in used_syntaxes
            },
        }
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _pattern_syntax_name(entity_type: EntityType, pattern: str | None) -> str | None:
    return None if pattern is None else _pattern_syntax(entity_type)


DependencyOptions = dict[str, dict[EntityType, list[str]]]
"""Target column -> source entity type -> permitted source columns, in settings order."""

SelectedDependencies = dict[str, list[str]]
"""Target column -> the source columns the LLM selected for it, for targets with at least one.

Removed in #866: plan completion reads dependency sources straight from the plan.
"""


def _dependency_options(
    plan: PiiReplacementPlan, entity_types: Mapping[str, EntityType], targets: Set[str]
) -> DependencyOptions:
    """Return the sources each of ``targets`` may depend on, by source entity type.

    A source has an entity type the target's allows (``ALLOWED_DEPENDS_ON``) and is another
    column; a source whose entity type PII replacement replaces is offered only when it is
    replaced too, so a fake value never follows a real one.
    """
    replaced = {spec.column_name for spec in plan.columns_to_replace}
    options: DependencyOptions = {}
    for spec in plan.columns_to_replace:
        if spec.column_name not in targets:
            continue
        allowed = ALLOWED_DEPENDS_ON.get(spec.entity_type, frozenset())
        for source, entity_type in entity_types.items():
            if source == spec.column_name or entity_type not in allowed:
                continue
            if is_columns_to_replace_type(entity_type) and source not in replaced:
                continue
            options.setdefault(spec.column_name, {}).setdefault(entity_type, []).append(source)
    return options


def _with_dependencies(
    plan: PiiReplacementPlan, selected: Mapping[str, Sequence[str]], entity_types: Mapping[str, EntityType]
) -> PiiReplacementPlan:
    """Return ``plan`` with each target in ``selected`` depending on its selected sources.

    A target without a selection keeps the dependencies ``plan`` gives it, such as those the user
    set. The new plan is validated, so its rules, such as not mixing exclusive source groups,
    reject a selection that breaks them.
    """
    return PiiReplacementPlan(
        columns_to_replace=[
            spec.model_copy(
                update={
                    "depends_on": [
                        ConditioningColumn(column_name=source, entity_type=entity_types[source])
                        for source in selected[spec.column_name]
                    ]
                }
            )
            if spec.column_name in selected
            else spec
            for spec in plan.columns_to_replace
        ],
        data_to_sampler_value_mapping=plan.data_to_sampler_value_mapping,
    )


def _create_response_model(name: str, fields: Mapping[str, tuple[object, object]]) -> type[_StructuredResponse]:
    """Create a strict response model from ``(type, Field(...))`` field definitions.

    ``create_model`` accepts fields only as ``**field_definitions`` typed ``Any``.
    Typed values would also be checked against its own keyword parameters, such
    as ``__doc__`` and ``__module__``, so the definitions cross that boundary as
    ``Any`` here and nowhere else.
    """
    field_definitions: dict[str, Any] = dict(fields)
    return create_model(name, __base__=_StructuredResponse, **field_definitions)


def _dependency_response_model(options: DependencyOptions) -> type[_StructuredResponse]:
    """Build the response schema for one dependency-selection request.

    The response has one object per target column and, inside it, one field per
    permitted source entity type whose value is one permitted source column or
    null. A target therefore cannot select two sources of the same entity type,
    and cannot name a column that is not a candidate; with schema-constrained
    decoding the model cannot even produce such output. Field names are
    positional because column names need not be Python identifiers; aliases
    carry the real names into the schema and the parsed JSON.
    """
    target_fields: dict[str, tuple[object, object]] = {}
    for target_index, (target_column, sources_by_type) in enumerate(options.items()):
        source_fields: dict[str, tuple[object, object]] = {
            f"source_{type_index}": (
                # The permitted columns are only known at runtime, so the Literal is built from them.
                Literal[tuple(source_columns)] | None,  # ty: ignore[invalid-type-form]
                Field(default=None, alias=entity_type.value),
            )
            for type_index, (entity_type, source_columns) in enumerate(sources_by_type.items())
        }
        target_model = _create_response_model(f"_DependencyTarget{target_index}", source_fields)
        target_fields[f"target_{target_index}"] = (
            target_model,
            Field(default_factory=target_model, alias=target_column),
        )
    return _create_response_model("_DependencySelectionResponse", target_fields)


def _selected_dependencies(response: _StructuredResponse, options: DependencyOptions) -> SelectedDependencies:
    selected: SelectedDependencies = {}
    for target_index, (target_column, sources_by_type) in enumerate(options.items()):
        choices = getattr(response, f"target_{target_index}")
        for type_index in range(len(sources_by_type)):
            source_column = getattr(choices, f"source_{type_index}")
            if source_column is not None:
                selected.setdefault(target_column, []).append(source_column)
    return selected


def _aligned_samples(dataframe: pd.DataFrame, columns: Sequence[str]) -> list[dict[str, str | None]]:
    """Return a few rows of ``columns``, with distinct values in the first column, read across one row each.

    The values are chosen by a content hash, as column samples are, so which values are shown does not depend on
    row order. Each value is read from its row with the most other columns filled in, the first such row on a tie.
    Rows are returned in dataframe order.
    """
    columns = list(dict.fromkeys(columns))
    frame = dataframe[columns]
    missing = frame.isna().to_numpy()
    missing_counts = missing.sum(axis=1)
    best_position: dict[str, int] = {}
    for position, value in enumerate(frame[columns[0]].tolist()):
        if missing[position][0]:
            continue
        key = str(value)[:MAX_ALIGNED_SAMPLE_LENGTH]
        # A repeated value, such as one person's many events, may have its sources filled in only on later rows.
        if key not in best_position or missing_counts[position] < missing_counts[best_position[key]]:
            best_position[key] = position
    ranked = sorted(best_position, key=lambda value: hashlib.sha256(value.encode()).digest())
    positions = sorted(best_position[value] for value in ranked[:MAX_ALIGNED_SAMPLES])
    return [
        {
            column: None if missing[position][index] else str(value)[:MAX_ALIGNED_SAMPLE_LENGTH]
            for index, (column, value) in enumerate(zip(columns, frame.iloc[position].tolist(), strict=True))
        }
        for position in positions
    ]


def _dependency_target_payloads(
    plan: PiiReplacementPlan,
    options: DependencyOptions,
    dataframe: pd.DataFrame,
) -> list[dict[str, object]]:
    """Describe each dependency target, its permitted sources, and a few rows showing them side by side."""
    specs = {spec.column_name: spec for spec in plan.columns_to_replace}
    targets: list[dict[str, object]] = []
    for target_column, sources_by_type in options.items():
        # Targets are replacement columns, so read their repaired patterns from the plan.
        spec = specs[target_column]
        targets.append(
            {
                "target_column": target_column,
                "target_entity_type": spec.entity_type.value,
                "target_pattern": spec.pattern,
                "target_pattern_syntax": _pattern_syntax_name(spec.entity_type, spec.pattern),
                "source_options": {
                    entity_type.value: {"columns": source_columns}
                    for entity_type, source_columns in sources_by_type.items()
                },
                "aligned_samples": _aligned_samples(
                    dataframe, [target_column, *itertools.chain.from_iterable(sources_by_type.values())]
                ),
            }
        )
    return targets


def _dependency_selection_messages(targets: Sequence[Mapping[str, object]]) -> list[dict[str, str]]:
    system = (
        "You are helping NVIDIA NeMo Safe Synthesizer (NSS) de-identify a table before it is used to train a "
        "synthetic-data model. NSS replaces sensitive values with realistic fake values. A dependency tells NSS to "
        "generate a target column's fake value using a source column in the same row as context, so related fake "
        "values stay consistent. For example, a fake first name can match the gender in the same row, and a fake "
        "email can be built from the fake first and last name in the same row.\n"
        "\n"
        "Input\n"
        "- dependency_targets: one entry per target column, with its entity type and target_pattern, the format "
        "proposed for its fake values (or null; target_pattern_syntax names its grammar in pattern_grammars). "
        "source_options lists, for each source entity type the target may depend on, the columns of that type. "
        "aligned_samples shows a few rows of the table, each giving the target's value and every source column's "
        "value from that same row. "
        "When the pattern uses a name part such as {first} or {last}, a "
        "source column holding that name part lets the fake value match the fake name in the same row.\n"
        "\n"
        "Rules\n"
        "1. For each target and each source entity type, choose at most one column: the one that describes the "
        "same person or record as the target. Tables can describe several people per row, such as a customer and "
        "a spouse or several children; match each target to its own "
        "person by column name, for example a spouse's first name to the spouse's gender, never to another person's. "
        "Use aligned_samples as evidence too: values of one person agree across a row, for example a first name "
        "that also appears in the full name of the same row, while values of different people do not.\n"
        "2. When a listed column describes the same person or record as the target, choose it, so the fake value "
        "stays consistent with that column. Choose null when no column of that type describes the same person "
        "or record. Null is a normal answer: many targets have no matching source. Choose a column only when the "
        "samples or column names show it describes the same record as the target; if the samples show values that "
        "do not belong together, choose null.\n" + _exclusive_dependency_rule(targets) + "\n"
        "Output\n"
        "Return a JSON object with one key per target column in dependency_targets. Each value is an object with one "
        "key per source entity type listed in that target's source_options, set to one of the listed columns or null. "
        "For example, for a target column email whose source_options are first_name and last_name:\n"
        '{"email":{"first_name":"given_name","last_name":null}}'
    )
    used_syntaxes = {str(target["target_pattern_syntax"]) for target in targets if target["target_pattern_syntax"]}
    user = _compact_json(
        {
            "dependency_targets": list(targets),
            # Only document the grammars that the targets' patterns actually use.
            "pattern_grammars": {
                name: grammar for name, grammar in pattern_grammar_catalog().items() if name in used_syntaxes
            },
        }
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _apply_dependency_selection(
    plan: PiiReplacementPlan, selected: SelectedDependencies, entity_types: Mapping[str, EntityType]
) -> PiiReplacementPlan:
    """Apply selected dependencies, raising ``_RejectedResponseError`` with specific feedback when invalid."""
    try:
        return _with_dependencies(plan, selected, entity_types)
    except (ParameterError, ValidationError) as exc:
        raise _RejectedResponseError(
            "selected dependencies do not form a valid replacement plan: " + _validation_feedback(exc)
        ) from exc


def _pattern_repair_messages(
    column: Mapping[str, object],
    spec: PiiColumnPlan,
    issue: str,
) -> list[dict[str, str]]:
    pattern_syntax = ENTITY_BY_TYPE[spec.entity_type].pattern_syntax
    if pattern_syntax is None:
        raise InternalError(f"entity_type {spec.entity_type.value!r} has a pattern but no pattern syntax")
    system = (
        "Repair only the optional whole-column pattern. Return one non-empty pattern that follows the supplied pattern "
        "grammar exactly and describes the complete cell values represented by the samples. Patterns are not regular "
        "expressions. Do not change the column or entity type. Return a JSON object with one key, pattern, for "
        'example {"pattern":"###-###-####"}.'
    )
    syntax_name = pattern_syntax.name.lower()
    user = _compact_json(
        {
            "column": column,
            "entity_type": spec.entity_type.value,
            "pattern_syntax": syntax_name,
            "pattern_grammar": pattern_grammar_catalog()[syntax_name],
            "invalid_pattern": spec.pattern,
            "validation_issue": issue,
        }
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _dependency_mapping_messages(inputs: Sequence[DependencyMappingInput]) -> list[dict[str, str]]:
    system = (
        "Map every submitted dataset value to one or more sampler values from the sampler value catalog for the same "
        "dependency column. Return exactly one mapping for every submitted column_name/source_value pair. "
        "sampler_values must be a non-empty list containing only values supplied for that column. Select the sampler "
        "values that are reasonable semantic subsets of the dataset value. When no subset is more appropriate than the "
        "others, list every supplied value so NSS does not narrow the sampler for that dataset value. Do not invent "
        "columns, source values, or sampler values."
    )
    payload = [
        {
            "column_name": item.column_name,
            "entity_type": item.entity_type.value,
            "dataset_values": list(item.source_values),
            "sampler_values": list(item.sampler_values),
        }
        for item in inputs
    ]
    return [{"role": "system", "content": system}, {"role": "user", "content": _compact_json(payload)}]


def _mapping_coverage_issue(expected: Sequence[tuple[str, str]], actual: Sequence[tuple[str, str]]) -> str | None:
    """Name the column/value pairs that make ``actual`` differ from one mapping per ``expected`` pair."""
    counts = Counter(actual)
    expected_pairs = set(expected)
    problems = [
        f"{label}: " + ", ".join(f"{column!r}/{value!r}" for column, value in pairs)
        for label, pairs in (
            ("missing", [pair for pair in expected if pair not in counts]),
            ("duplicated", sorted(pair for pair, count in counts.items() if count > 1)),
            ("not submitted", sorted(set(counts) - expected_pairs)),
        )
        if pairs
    ]
    if not problems:
        return None
    return "mappings must contain every submitted column_name/source_value pair exactly once; " + "; ".join(problems)


def _resolved_sampler_values(sampler_values: Sequence[str], supplied: Sequence[str]) -> list[str]:
    """Return ``sampler_values`` in their supplied spelling, or raise ``_RejectedResponseError`` naming invalid ones."""
    if not sampler_values:
        raise _RejectedResponseError("sampler_values must be non-empty")
    available = {sampler_value.casefold(): sampler_value for sampler_value in supplied}
    normalized = [sampler_value.casefold() for sampler_value in sampler_values]
    if duplicates := sorted({sampler_value for sampler_value in normalized if normalized.count(sampler_value) > 1}):
        raise _RejectedResponseError("sampler_values must not repeat values: " + _quoted(duplicates))
    if unknown := sorted(
        {sampler_value for sampler_value in sampler_values if sampler_value.casefold() not in available}
    ):
        raise _RejectedResponseError(
            "sampler_values must come from the values supplied for the column; unknown: " + _quoted(unknown)
        )
    return [available[sampler_value] for sampler_value in normalized]


def _with_feedback(messages: Sequence[Mapping[str, str]], feedback: str | None) -> list[dict[str, str]]:
    result = [dict(message) for message in messages]
    if feedback is not None:
        result.append(
            {
                "role": "user",
                "content": "The previous structured response was invalid. Correct it using this validation feedback: "
                + feedback,
            }
        )
    return result


def _retry_delay(attempt: int, exc: TransientInferenceError) -> float:
    """Return the wait before retrying after transient failure ``attempt``.

    A server-supplied ``Retry-After`` wins. Otherwise the delay doubles per
    attempt with equal jitter, so concurrent batches that failed together do
    not retry in lockstep. Both forms are capped.
    """
    if exc.retry_after is not None:
        return min(exc.retry_after, RETRY_MAX_DELAY_SECONDS)
    ceiling = min(RETRY_BASE_DELAY_SECONDS * 2 ** (attempt - 1), RETRY_MAX_DELAY_SECONDS)
    return ceiling / 2 + random.uniform(0, ceiling / 2)


def _raise_if_invalid_output_exhausted(purpose: str, attempt: int) -> None:
    if attempt == MAX_REQUEST_ATTEMPTS:
        # ``from None`` keeps model-authored output out of the exception chain.
        raise _InvalidStructuredOutputError(
            f"{purpose} returned invalid structured output after {MAX_REQUEST_ATTEMPTS} attempts"
        ) from None


class LLMPlanEnhancer(PlanEnhancer):
    """Classify columns, complete replacement plans and map sampler values through bounded structured requests.

    ``classify`` asks for entity types only. Once NSS has resolved the column settings and built
    the replacement plan from them, ``complete_plan`` asks for the patterns the plan lacks, repairs
    a proposed pattern that doesn't fit the data, and selects dependencies among the candidates
    NSS derives. A separate request maps dependency values to sampler values on demand.

    Args:
        config: Persisted LLM behavior.
        settings: Endpoint, model, key, and request settings; defaults to
            ``resolve_inference_settings(config)``, which reads an explicit
            endpoint from the environment.
        transport: Structured-response transport; defaults to an
            ``OpenAICompatibleTransport`` for ``settings``.
        sleep: Function used to wait between transient retries.

    Attributes:
        settings: Resolved inference settings.

    Raises:
        ParameterError: If the inference settings are invalid.
    """

    def __init__(
        self,
        config: ColumnClassificationParameters,
        *,
        settings: InferenceSettings | None = None,
        transport: LLMTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = resolve_inference_settings(config) if settings is None else settings
        self._transport = transport or OpenAICompatibleTransport(self.settings)
        self._sleep = sleep

    def classify(self, discovery_input: PlanDiscoveryInput) -> Classification:
        """Return each column's entity type, revising the rules' answer, and, for IDs and free text, ``replace``.

        A column's ``replace`` answer is kept only when its entity type is in ``REPLACED_WHEN_PERSONAL``.
        """
        batches = _column_batches(
            [_column_payload(discovery_input, column) for column in discovery_input.columns_to_classify]
        )
        if not batches:
            return Classification()
        classify = partial(self._classify_batch, discovery_input)
        proposed = {name: item for batch in self._map_batches(classify, batches) for name, item in batch.items()}
        return Classification(
            entity_types={name: item.entity_type for name, item in proposed.items()},
            replace={
                name: item.replace
                for name, item in proposed.items()
                if item.replace is not None and item.entity_type in REPLACED_WHEN_PERSONAL
            },
        )

    def complete_plan(self, completion: PlanCompletion) -> PiiReplacementPlan:
        """Return ``completion.plan`` with proposed patterns and selected dependencies.

        Each column in ``completion.propose_patterns`` gets a proposed pattern, repaired or dropped
        when it doesn't fit the data, before dependency selection, so selection sees each target's
        final pattern. Each target in ``completion.select_dependencies`` gets dependencies chosen
        among the candidates its entity type allows; a column may depend on a replaceable column
        only if that column is replaced too.
        """
        plan = self._with_proposed_patterns(completion)
        options = _dependency_options(plan, completion.entity_types, completion.select_dependencies)
        if not options:
            return plan
        return self._select_dependencies(plan, options, completion.entity_types, completion.dataframe)

    def _with_proposed_patterns(self, completion: PlanCompletion) -> PiiReplacementPlan:
        """Return the plan with a proposed pattern for each column in ``propose_patterns``, repaired to fit the data."""
        plan = completion.plan
        wanted = {name: completion.entity_types[name] for name in completion.propose_patterns}
        if not wanted:
            return plan
        columns = {
            column.name: column for column in completion.profile.columns if column.name in completion.propose_patterns
        }
        batches = _column_batches([_column_evidence(completion.dataframe, column) for column in columns.values()])
        propose = partial(self._propose_patterns, entity_types=wanted)
        patterns = {name: pattern for batch in self._map_batches(propose, batches) for name, pattern in batch.items()}
        proposed = plan.model_copy(
            update={
                "columns_to_replace": [
                    spec.model_copy(
                        update={
                            "pattern": _usable_pattern(
                                spec.column_name, spec.entity_type, patterns.get(spec.column_name)
                            )
                        }
                    )
                    if spec.column_name in wanted
                    else spec
                    for spec in plan.columns_to_replace
                ]
            }
        )
        return self._repair_invalid_patterns(completion.dataframe, columns, proposed)

    def discover_data_to_sampler_value_mapping(
        self,
        dataframe: pd.DataFrame,
        plan: PiiReplacementPlan,
        catalog: SamplerValueCatalog,
    ) -> DataToSamplerValueMapping:
        """Map conditioner-column values without a sampler match to values from one sampler catalog.

        Args:
            dataframe: Data whose conditioner-column values need sampler values.
            plan: Replacement plan naming the conditioner columns.
            catalog: Sampler values available for each conditioner entity type.

        Returns:
            Per-column mappings from each dataset value that has no
            case-insensitive sampler match to one or more sampler values. A
            value that fits no narrower set maps to every supplied value, so
            sampling is not narrowed. Returns an empty dict when every value
            already matches.

            For example, with the catalog
            ``{ETHNIC_BACKGROUND: ("east asian", "south asian", "white")}`` and
            a ``race`` column holding ``"Asian"`` and ``"White"``, the result is
            ``{"race": {"Asian": ["east asian", "south asian"]}}``. ``"White"``
            is omitted because it already matches.

        Raises:
            ParameterError: If the mapping request exceeds its size bounds.
        """
        inputs = mapping_inputs(dataframe, plan, catalog)
        if not inputs:
            return {}
        source_value_count = sum(len(item.source_values) for item in inputs)
        messages = _dependency_mapping_messages(inputs)
        if source_value_count > MAX_MAPPING_SOURCE_VALUES or _json_bytes(messages) > MAX_MAPPING_REQUEST_BYTES:
            raise ParameterError(
                "automatic dependency mapping exceeds its bounded request size; provide manual mappings instead"
            )

        expected: dict[tuple[str, str], tuple[str, DependencyMappingInput]] = {}
        for item in inputs:
            for source_value in item.source_values:
                expected[(item.column_name, source_value.casefold())] = (source_value, item)

        def parse(response: _LLMValueMappingResponse) -> DataToSamplerValueMapping:
            columns = _submitted_names(
                {item.column_name for item in inputs}, [item.column_name for item in response.mappings]
            )
            actual = [(column, item.source_value.casefold()) for column, item in zip(columns, response.mappings)]
            if issue := _mapping_coverage_issue(list(expected), actual):
                raise _RejectedResponseError(issue)
            result: DataToSamplerValueMapping = {}
            for (column, _), item in zip(actual, response.mappings):
                source_value, mapping_input = expected[(column, item.source_value.casefold())]
                result.setdefault(column, {})[source_value] = _resolved_sampler_values(
                    item.sampler_values, mapping_input.sampler_values
                )
            return result

        return self._request_structured(
            purpose="PII data-to-sampler value mapping",
            messages=messages,
            response_model=_LLMValueMappingResponse,
            parse=parse,
        )

    def _map_batches(self, request: Callable[[BatchT], ResultT], batches: Sequence[BatchT]) -> list[ResultT]:
        """Run one request per batch, concurrently up to ``max_workers``, preserving batch order."""
        if len(batches) == 1:
            return [request(batches[0])]
        executor = ThreadPoolExecutor(max_workers=min(self.settings.max_workers, len(batches)))
        try:
            return list(executor.map(request, batches))
        finally:
            # On Ctrl-C or a failed batch, drop queued batches instead of waiting for them, so a managed
            # server stops right away; requests already running then fail when it does.
            executor.shutdown(wait=False, cancel_futures=True)

    def _classify_batch(
        self,
        discovery_input: PlanDiscoveryInput,
        batch: list[dict[str, object]],
    ) -> dict[str, _ProposedClassification]:
        """Return the model's answer for each column in the batch."""
        expected = [str(column["column_name"]) for column in batch]

        def parse_types(response: _ClassificationResponse) -> dict[str, _ProposedClassification]:
            actual = _submitted_names(expected, [item.column_name for item in response.classifications])
            if issue := _classification_coverage_issue(expected, actual):
                raise _RejectedResponseError(issue)
            answer = dict(zip(actual, response.classifications))
            if issue := _entity_type_fit_issue(discovery_input, answer):
                misfit.append(answer)
                raise _RejectedResponseError(issue)
            return answer

        # Complete answers rejected only because an entity type doesn't fit the column's value type.
        misfit: list[dict[str, _ProposedClassification]] = []
        try:
            return self._request_structured(
                purpose="PII column classification",
                messages=_classification_messages(discovery_input, batch),
                response_model=_ClassificationResponse,
                parse=parse_types,
            )
        except _InvalidStructuredOutputError:
            if not misfit:
                raise
            # Column settings resolve an entity type that doesn't fit, as for one the rules inferred.
            proposed = misfit[-1]
            logger.user.warning(
                "LLM classification kept giving columns an entity type their value type can't hold; "
                "column settings decide them",
                extra={
                    "columns": [
                        name
                        for name, item in proposed.items()
                        if item.entity_type not in discovery_input.allowed_entity_types(discovery_input.profile[name])
                    ],
                    "attempts": MAX_REQUEST_ATTEMPTS,
                },
            )
            return proposed

    def _propose_patterns(
        self,
        batch: Sequence[Mapping[str, object]],
        entity_types: Mapping[str, EntityType],
    ) -> dict[str, str | None]:
        """Return proposed patterns for the batch's columns whose entity type has a pattern syntax.

        No request is made when no column in the batch can take a pattern.
        """
        columns = [
            {**column, "entity_type": entity_type.value, "pattern_syntax": syntax}
            for column in batch
            if (syntax := _pattern_syntax(entity_type := entity_types[str(column["column_name"])])) is not None
        ]
        if not columns:
            return {}
        eligible = [str(column["column_name"]) for column in columns]

        def parse(response: _PatternResponse) -> dict[str, str | None]:
            actual = _submitted_names(eligible, [item.column_name for item in response.patterns])
            if issue := _classification_coverage_issue(eligible, actual, key="patterns"):
                raise _RejectedResponseError(issue)
            return {name: item.pattern for name, item in zip(actual, response.patterns)}

        return self._request_structured(
            purpose="PII column patterns",
            messages=_pattern_messages(columns),
            response_model=_PatternResponse,
            parse=parse,
        )

    def _select_dependencies(
        self,
        plan: PiiReplacementPlan,
        options: DependencyOptions,
        entity_types: Mapping[str, EntityType],
        dataframe: pd.DataFrame,
    ) -> PiiReplacementPlan:
        batches = _bounded_batches(
            _dependency_target_payloads(plan, options, dataframe),
            kind="Dependency options",
            name_key="target_column",
            max_entries=MAX_BATCH_ENTRIES,
        )
        select = partial(self._select_batch_dependencies, plan, options, entity_types)
        selected: SelectedDependencies = {}
        for batch in self._map_batches(select, batches):
            selected.update(batch)
        try:
            return _with_dependencies(plan, selected, entity_types)
        except (ParameterError, ValidationError) as exc:
            # Every selection rule applies to one target, and the entity catalog's
            # dependency graph is acyclic, so batches valid on their own stay valid together.
            raise InternalError("Dependency batches that were valid individually failed together") from exc

    def _select_batch_dependencies(
        self,
        plan: PiiReplacementPlan,
        options: DependencyOptions,
        entity_types: Mapping[str, EntityType],
        targets: Sequence[Mapping[str, object]],
    ) -> SelectedDependencies:
        batch_options = {str(target["target_column"]): options[str(target["target_column"])] for target in targets}

        def parse(response: _StructuredResponse) -> SelectedDependencies:
            selected = _selected_dependencies(response, batch_options)
            # Validate this batch on its own so retry feedback names its specific conflicts.
            _apply_dependency_selection(plan, selected, entity_types)
            return selected

        return self._request_structured(
            purpose="PII dependency selection",
            messages=_dependency_selection_messages(targets),
            response_model=_dependency_response_model(batch_options),
            parse=parse,
        )

    def _request_structured(
        self,
        *,
        purpose: str,
        messages: Sequence[Mapping[str, str]],
        response_model: type[ResponseT],
        parse: Callable[[ResponseT], ResultT],
    ) -> ResultT:
        """Request, validate, and parse one structured response with bounded retries.

        Every request path shares this loop. Each attempt resends the original
        messages plus feedback describing only the latest invalid response, so
        the prompt does not grow across attempts. A transient failure keeps that
        feedback for the next attempt.

        Args:
            purpose: Human-readable request name used in error messages.
            messages: Original chat messages for every attempt.
            response_model: Strict response envelope to validate against.
            parse: Converts a validated response into the result; raises
                ``_RejectedResponseError`` with specific feedback when the
                response is semantically invalid.

        Returns:
            The value returned by ``parse``.

        Raises:
            ParameterError: Immediately, on permanent configuration or authentication failures.
            GenerationError: When transient failures persist through every attempt.
            _InvalidStructuredOutputError: When every attempt returns invalid output.
        """
        feedback: str | None = None
        for attempt in range(1, MAX_REQUEST_ATTEMPTS + 1):
            try:
                raw = self._transport.complete(
                    messages=_with_feedback(messages, feedback),
                    response_model=response_model,
                )
                return parse(response_model.model_validate_json(raw))
            except ParameterError:
                raise
            except TransientInferenceError as exc:
                # Keep the latest validation feedback: the failed request never reached the model.
                self._wait_before_transient_retry(purpose, attempt, exc)
            except (InvalidInferenceResponse, ValidationError, _RejectedResponseError) as exc:
                _raise_if_invalid_output_exhausted(purpose, attempt)
                feedback = _validation_feedback(exc)
        raise InternalError(f"{purpose} retry loop ended without a result")

    def _wait_before_transient_retry(self, purpose: str, attempt: int, exc: TransientInferenceError) -> None:
        if attempt == MAX_REQUEST_ATTEMPTS:
            raise GenerationError(f"{purpose} failed after {MAX_REQUEST_ATTEMPTS} attempts") from exc
        self._sleep(_retry_delay(attempt, exc))

    def _repair_invalid_patterns(
        self,
        dataframe: pd.DataFrame,
        columns: Mapping[str, ColumnProfile],
        plan: PiiReplacementPlan,
    ) -> PiiReplacementPlan:
        """Repair or drop each proposed pattern, of the columns in ``columns``, that doesn't fit the data.

        Any other pattern, such as one the user set, is checked against the data by plan validation, never
        rewritten.
        """
        repaired_specs: list[PiiColumnPlan] = []
        for spec in plan.columns_to_replace:
            if spec.column_name not in columns or spec.pattern is None:
                repaired_specs.append(spec)
                continue
            issue = column_pattern_issue(dataframe, spec) or identifier_mask_capacity_issue(dataframe, spec)
            if issue is None:
                repaired_specs.append(spec)
                continue
            if column_pattern_syntax_issue(spec) is None:
                # The grammar is fine, but the pattern does not fit the data: too few values
                # match (the column mixes formats), or an identifier mask has too few unused
                # values. Asking again would not help, so replace the column without a pattern.
                logger.user.warning(
                    "Dropping an LLM-proposed pattern that does not fit the column's values",
                    extra={"column": spec.column_name, "reason": issue},
                )
                repaired_specs.append(spec.model_copy(update={"pattern": None}))
                continue
            column = _column_evidence(dataframe, columns[spec.column_name])
            pattern = self._repair_pattern(dataframe, column, spec, issue)
            repaired_specs.append(spec.model_copy(update={"pattern": pattern}))
        return plan.model_copy(update={"columns_to_replace": repaired_specs})

    def _repair_pattern(
        self,
        dataframe: pd.DataFrame,
        column: Mapping[str, object],
        spec: PiiColumnPlan,
        issue: str,
    ) -> str | None:
        """Return a repaired pattern, or ``None`` after repair attempts are exhausted.

        Transient failures that persist still raise ``GenerationError``; only
        invalid repair output drops the optional pattern.
        """

        def parse(response: _PatternRepairResponse) -> str:
            if not response.pattern.strip():
                raise _RejectedResponseError("pattern must be non-empty")
            candidate = spec.model_copy(update={"pattern": response.pattern})
            # Same checks as the first proposal, so a repaired mask also needs a value for every distinct original.
            next_issue = column_pattern_issue(dataframe, candidate) or identifier_mask_capacity_issue(
                dataframe, candidate
            )
            if next_issue is not None:
                raise _RejectedResponseError(next_issue)
            return response.pattern

        try:
            return self._request_structured(
                purpose="PII pattern repair",
                messages=_pattern_repair_messages(column, spec, issue),
                response_model=_PatternRepairResponse,
                parse=parse,
            )
        except _InvalidStructuredOutputError:
            logger.user.warning(
                "Dropping an invalid LLM-proposed pattern after repair attempts",
                extra={"column": spec.column_name, "attempts": MAX_REQUEST_ATTEMPTS},
            )
            return None
