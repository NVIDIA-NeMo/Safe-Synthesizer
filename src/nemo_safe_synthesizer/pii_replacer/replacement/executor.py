# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Plan-driven structured replacement execution."""

from __future__ import annotations

import time
from collections.abc import Callable, Container, Hashable, Mapping
from dataclasses import dataclass, field

import pandas as pd

from ...config.replace_pii import DataToSamplerValueMapping, EntityType, PiiColumnPlan, PiiReplacementPlan
from ...data_processing.dataset_profile import format_datetimes
from ...errors import DataError, GenerationError, InternalError, ParameterError, SafeSynthesizerError
from ...observability import get_logger
from ..phone_numbers import phone_identity, phone_in_layout, phone_region
from ..planning.validation import value_matches_pattern
from ..transform_result import (
    ColumnStatistics,
    ReplacementGenerationStatistics,
    ReplacementMap,
    StructuredReplacementRecord,
)
from .addresses import AddressParts, detect_address_parts
from .canonicalization import canonicalize_scalar, is_missing_scalar, readable_value
from .collisions import IDENTIFIER_ENTITY_TYPES, CandidateChooser, ReplacementOutcome, ReplacementOwners, all_distinct
from .detection import FreeTextDetector
from .free_text import FreeTextColumnStatistics, FreeTextReplacementExecutor
from .generation import ReplacementGenerationRequest, ReplacementGenerator
from .identifier_space import IdentifierAllocator, MaskSpace, NumberSpace, identifier_allocator
from .letter_case import case_insensitive_identity, match_letter_case
from .seeding import derive_seed
from .types import (
    CanonicalValue,
    EffectiveDependencyTuple,
    GroupDependencyDrift,
    GroupMappingKey,
    GroupMappingProvenance,
    MappingScope,
    RecordMappingKey,
    StructuredMappingKey,
)

logger = get_logger(__name__)

__all__ = ["ReplacementExecutionResult", "ReplacementExecutor"]

_MAX_GENERATION_ATTEMPTS = 10
# A grouping column has no fallback, so it gets more attempts to find a value no other group uses.
_MAX_GROUP_GENERATION_ATTEMPTS = 50
_CompiledDataToSamplerValueMapping = dict[str, dict[str, tuple[str, ...]]]
# Identity shared by every column that gets the same replacement for a value: scope, entity type,
# the column's format, and the case-folded original.
_SharedMappingKey = tuple[tuple[str, Hashable], EntityType, tuple[str | None, int | None], CanonicalValue]
# Entity type and format of a column; columns with the same one share replacements.
_FormatKey = tuple[EntityType, tuple[str | None, int | None]]


@dataclass(frozen=True, slots=True)
class ReplacementExecutionResult:
    """Internal structured-execution result returned to the public facade."""

    dataframe: pd.DataFrame
    """Copy of the input with every structured target replaced."""

    column_statistics: dict[str, ColumnStatistics]
    """Per-column replacement metadata, keyed by column name."""

    generation_statistics: ReplacementGenerationStatistics
    """Aggregate generation counts and timing."""

    dependency_drifts: tuple[GroupDependencyDrift, ...]
    """Group mappings reused although their dependency values changed."""

    replacement_map: ReplacementMap | None
    """Per-occurrence original and replacement values when capture was requested, otherwise ``None``."""


@dataclass(frozen=True, slots=True)
class _CachedReplacement:
    value: str = field(repr=False)
    """Replacement reused for every occurrence with the same mapping key."""

    provenance: GroupMappingProvenance | None = field(default=None, repr=False)
    """Dependencies of the group occurrence that generated the value, or ``None`` in record scope."""


class _TakenInEither(Container[str]):
    """Values taken in either of two containers."""

    def __init__(self, first: Container[str], second: Container[str]) -> None:
        self._first = first
        self._second = second

    def __contains__(self, value: object) -> bool:
        return isinstance(value, str) and (value in self._first or value in self._second)


class ReplacementExecutor:
    """Execute a replacement plan's structured and free-text columns in dependency order on a dataframe copy."""

    def __init__(
        self,
        plan: PiiReplacementPlan,
        generator: ReplacementGenerator,
        *,
        group_column: str | None,
        base_seed: int,
        free_text_detector: FreeTextDetector | None = None,
        capture_replacement_map: bool = False,
        find_and_replace: bool = False,
        locale: str = "en_US",
        number_writers: Mapping[str, Callable[[pd.Series], pd.Series]] | None = None,
    ) -> None:
        """Build an executor for ``plan``.

        ``number_writers`` writes each formatted-number column's numbers in the column's pattern, such
        as ``$1,234.50`` for ``1234.5``. Find-and-replace then also searches free text for that spelling.
        """
        self._plan = plan
        self._number_writers = dict(number_writers or {})
        self._generator = generator
        self._group_column = group_column
        self._base_seed = base_seed
        self._locale = locale
        self._phone_region = phone_region(locale)
        self._data_to_sampler_value_mapping = _compile_data_to_sampler_value_mapping(plan.data_to_sampler_value_mapping)
        self._full_name_patterns = _full_name_patterns(plan)
        self._capture_replacement_map = capture_replacement_map
        self._cache: dict[StructuredMappingKey, _CachedReplacement] = {}
        self._detector = free_text_detector
        self._address_parts: dict[str, dict[str, AddressParts]] = {}
        self._free_text = FreeTextReplacementExecutor(
            generator,
            free_text_detector,
            base_seed=base_seed,
            capture_replacement_map=capture_replacement_map,
            find_and_replace=find_and_replace,
            locale=locale,
        )
        self._replacement_records: list[StructuredReplacementRecord] = []
        self._shared: dict[_SharedMappingKey, str] = {}
        # The original each replacement went to in every identifier column, so two originals never share one.
        self._owners_by_column: dict[str, ReplacementOwners] = {}
        # Identifier columns whose originals are all distinct, such as key columns; numeric ranges widen for them.
        self._distinct_columns: set[str] = set()
        self._group_replacements: set[str] = set()
        # The same for every column of a format that an identifier or grouping column has. New values in
        # that column avoid other originals' values, so a value another column shares into it later is not a
        # repeat.
        self._owners_by_format: dict[_FormatKey, ReplacementOwners] = {}
        self._repeated_by_target: dict[str, int] = {}
        self._kept_name_parts_by_target: dict[str, int] = {}
        self._identifier_allocators: dict[str, IdentifierAllocator] = {}
        self._dependency_conflicts: dict[tuple[str, frozenset[EntityType]], int] = {}
        self._generation_elapsed = 0.0
        self._generated_count = 0

    def execute(self, dataframe: pd.DataFrame) -> ReplacementExecutionResult:
        """Return a copy with every structured plan target replaced."""
        self._reset_execution_state()
        free_text_specs = [spec for spec in self._plan.columns_to_replace if spec.entity_type is EntityType.FREE_TEXT]

        working = dataframe.copy(deep=True)
        original_group_identities = self._snapshot_group_identities(dataframe)
        self._seed_reserved_values(dataframe)
        self._prepare_identifier_allocators(dataframe)
        for spec in self._plan.columns_to_replace:
            if spec.column_name in self._owners_by_column or spec.column_name == self._group_column:
                self._owners_by_format.setdefault(self._format_key(spec), ReplacementOwners())
        self._address_parts = detect_address_parts(
            self._detector,
            dataframe,
            [spec for spec in self._plan.columns_to_replace if spec.entity_type is EntityType.STREET_ADDRESS],
        )
        free_text_detections = self._free_text.detect(dataframe, free_text_specs)
        ordered_specs = self._plan.replacement_order()
        for spec in ordered_specs:
            if spec.entity_type is not EntityType.FREE_TEXT:
                self._execute_target(working, spec, original_group_identities)
        free_text_result = self._free_text.execute(
            working,
            free_text_specs,
            original_group_identities,
            free_text_detections,
        )
        _verify_result(dataframe, working, self._plan)
        # Free-text fallbacks are warned about with the structured ones, per column.
        for column_name, free_text_statistics in free_text_result.column_statistics.items():
            if free_text_statistics.kept_name_part_count:
                self._kept_name_parts_by_target[column_name] = free_text_statistics.kept_name_part_count

        for column_name, repeated in sorted(self._repeated_by_target.items()):
            logger.user.warning(
                "Some replacements repeat in a column whose original values are all distinct, because no unused "
                "value was found",
                extra={"column": column_name, "repeated_count": repeated},
            )
        for column_name, kept in sorted(self._kept_name_parts_by_target.items()):
            logger.user.warning(
                "Some full-name replacements keep the original's first or last name because no other name was found",
                extra={"column": column_name, "kept_name_part_count": kept},
            )
        drifts = self._dependency_drift_results()
        for drift in drifts:
            logger.user.warning(
                "Some rows reused their group's first replacement although a column it depends on had a different "
                "value in that row",
                extra=drift.as_log_extra(),
            )
        return ReplacementExecutionResult(
            dataframe=working,
            column_statistics=_column_statistics(
                dataframe,
                working,
                self._plan,
                self._generator.backend.value,
                free_text_result.column_statistics,
                drift_by_target=_drift_counts_by_target(drifts),
                repeated_by_target=self._repeated_by_target,
                kept_name_parts_by_target=self._kept_name_parts_by_target,
            ),
            generation_statistics=ReplacementGenerationStatistics(
                generated_replacement_count=(self._generated_count + free_text_result.generated_replacement_count),
                generator_time_seconds=self._generation_elapsed + free_text_result.generator_time_seconds,
                dependency_drift_count=sum(drift.conflict_count for drift in drifts),
            ),
            dependency_drifts=drifts,
            replacement_map=(
                ReplacementMap(
                    structured=tuple(self._replacement_records),
                    free_text=free_text_result.replacement_records,
                )
                if self._capture_replacement_map
                else None
            ),
        )

    def detect(self, dataframe: pd.DataFrame) -> dict[str, ColumnStatistics]:
        """Return the column statistics ``execute`` reports, without generating or writing any replacement.

        Structured targets report their non-missing original values. Free-text targets report the spans
        ``execute`` would replace: detector spans and, with ``find_and_replace``, matches of known values.
        Each structured value is registered for that matching as its own replacement, so no generator is
        called. The matches are those of ``execute``, except that a full name always contributes its name
        words here, while ``execute`` skips them when the replacement has a different number of words.

        Example:
            With PII replacement off, the pipeline calls this on the training split so PII replay can still
            count which original values reappear in the synthetic data.
        """
        self._reset_execution_state()
        free_text_specs = [spec for spec in self._plan.columns_to_replace if spec.entity_type is EntityType.FREE_TEXT]
        group_identities = self._snapshot_group_identities(dataframe)
        if free_text_specs:
            self._address_parts = detect_address_parts(
                self._detector,
                dataframe,
                [spec for spec in self._plan.columns_to_replace if spec.entity_type is EntityType.STREET_ADDRESS],
            )
            for spec in self._plan.replacement_order():
                if spec.entity_type is not EntityType.FREE_TEXT:
                    self._register_originals(dataframe, spec, group_identities)
        free_text_detections = self._free_text.detect(dataframe, free_text_specs)
        free_text_statistics = self._free_text.detect_statistics(
            dataframe, free_text_specs, group_identities, free_text_detections
        )
        return _column_statistics(
            dataframe,
            dataframe,
            self._plan,
            self._generator.backend.value,
            free_text_statistics,
            drift_by_target={},
            repeated_by_target={},
            kept_name_parts_by_target={},
        )

    def _register_originals(
        self,
        dataframe: pd.DataFrame,
        spec: PiiColumnPlan,
        group_identities: tuple[CanonicalValue, ...] | None,
    ) -> None:
        """Register every original value of a structured target as its own replacement, for free-text matching."""
        column_position = dataframe.columns.get_loc(spec.column_name)
        if not isinstance(column_position, int):
            raise ParameterError(f"replacement column {spec.column_name!r} is duplicated in the dataframe")
        original_texts = format_datetimes(dataframe.iloc[:, column_position], spec.pattern).astype(str).tolist()
        written_texts = self._written_numbers(spec, dataframe.iloc[:, column_position])
        address_parts = self._address_parts.get(spec.column_name, {})
        for row_position in range(len(dataframe)):
            original = dataframe.iat[row_position, column_position]
            if _has_nothing_to_replace(spec, original):
                continue
            key = self._mapping_key(spec, row_position, canonicalize_scalar(original), group_identities)
            text = original_texts[row_position]
            self._free_text.register_structured_mapping(key, spec, text, text, address_parts.get(text))
            written = written_texts[row_position] if written_texts is not None else None
            if written is not None and written != text:
                self._free_text.register_structured_mapping(key, spec, written, written)

    def _reset_execution_state(self) -> None:
        self._cache.clear()
        self._address_parts = {}
        self._free_text.reset()
        self._replacement_records.clear()
        self._shared.clear()
        self._owners_by_column.clear()
        self._distinct_columns.clear()
        self._group_replacements.clear()
        self._owners_by_format.clear()
        self._repeated_by_target.clear()
        self._kept_name_parts_by_target.clear()
        self._identifier_allocators.clear()
        self._dependency_conflicts.clear()
        self._generation_elapsed = 0.0
        self._generated_count = 0

    def _snapshot_group_identities(self, dataframe: pd.DataFrame) -> tuple[CanonicalValue, ...] | None:
        if self._group_column is None:
            return None
        values = dataframe[self._group_column].tolist()
        if missing := sum(1 for value in values if is_missing_scalar(value)):
            raise DataError(
                f"group column {self._group_column!r} has {missing} missing value(s); PII replacement needs a group "
                "identifier on every row so unrelated rows do not share replacements"
            )
        return tuple(canonicalize_scalar(value) for value in values)

    def _seed_reserved_values(self, dataframe: pd.DataFrame) -> None:
        # Two different originals never share a replacement in an identifier column, whether or not its
        # values repeat, as an ID repeats on each of a patient's visit rows. Values are compared in the same
        # text form generators receive and return.
        for spec in self._plan.columns_to_replace:
            if spec.entity_type in IDENTIFIER_ENTITY_TYPES:
                self._owners_by_column[spec.column_name] = ReplacementOwners()
                if all_distinct(_original_texts(dataframe, spec)):
                    self._distinct_columns.add(spec.column_name)

    def _prepare_identifier_allocators(self, dataframe: pd.DataFrame) -> None:
        for spec in self._plan.columns_to_replace:
            if spec.entity_type not in IDENTIFIER_ENTITY_TYPES:
                continue
            originals = _original_texts(dataframe, spec)
            distinct = spec.column_name in self._distinct_columns or spec.column_name == self._group_column
            allocator = identifier_allocator(spec.entity_type, spec.pattern, originals, distinct=distinct)
            if allocator is None:
                continue
            if spec.column_name == self._group_column:
                # Groups are told apart by their exact value, so "a" and "A" are two groups that need two
                # replacements that differ ignoring case.
                allocator = _widen_for_one_to_one(spec.column_name, allocator, len(set(originals)))
            self._identifier_allocators[spec.column_name] = allocator
            longest = max((len(text.split(".", 1)[0]) for text in originals), default=0)
            if isinstance(allocator.space, NumberSpace) and allocator.space.digits > longest:
                logger.user.warning(
                    "Widened replacement identifiers so every distinct value can get its own replacement",
                    extra={
                        "column": spec.column_name,
                        "original_digits": longest,
                        "replacement_digits": allocator.space.digits,
                    },
                )

    def _execute_target(
        self,
        working: pd.DataFrame,
        spec: PiiColumnPlan,
        group_identities: tuple[CanonicalValue, ...] | None,
    ) -> None:
        column_position = working.columns.get_loc(spec.column_name)
        if not isinstance(column_position, int):
            raise ParameterError(f"replacement column {spec.column_name!r} is duplicated in the dataframe")
        # Generators receive the same text form that plan validation checked patterns against, with
        # datetimes written in the column's pattern; the typed canonical identity is kept for cache keys and seeds.
        original_texts = format_datetimes(working.iloc[:, column_position], spec.pattern).astype(str).tolist()
        written_texts = self._written_numbers(spec, working.iloc[:, column_position])
        if working.iloc[:, column_position].notna().any():
            working[spec.column_name] = working[spec.column_name].astype(object)
        address_parts = self._address_parts.get(spec.column_name, {})

        for row_position in range(len(working)):
            original = working.iat[row_position, column_position]
            if _has_nothing_to_replace(spec, original):
                continue
            canonical_original = canonicalize_scalar(original)
            dependencies = _effective_dependencies(working, row_position, spec)
            key = self._mapping_key(spec, row_position, canonical_original, group_identities)
            original_text = original_texts[row_position]
            replacement = _in_occurrence_case(
                spec,
                original_text,
                self._replacement_for(key, spec, original_text, dependencies, address_parts.get(original_text)),
            )
            working.iat[row_position, column_position] = replacement
            if written_texts is not None:
                self._register_written_number(key, spec, original_text, written_texts[row_position], replacement)
            if self._capture_replacement_map:
                self._replacement_records.append(
                    StructuredReplacementRecord(
                        row_position=row_position,
                        column_name=spec.column_name,
                        entity_type=spec.entity_type,
                        scope=MappingScope.RECORD if group_identities is None else MappingScope.GROUP,
                        original_value=original_text,
                        replacement_value=replacement,
                    )
                )

    def _written_numbers(self, spec: PiiColumnPlan, values: pd.Series) -> list[str | None] | None:
        """Return a formatted-number column's values written in its pattern, or None for any other column."""
        write = self._number_writers.get(spec.column_name)
        if write is None:
            return None
        return [text if isinstance(text, str) else None for text in write(values)]

    def _register_written_number(
        self,
        key: StructuredMappingKey,
        spec: PiiColumnPlan,
        original_text: str,
        written: str | None,
        replacement: str,
    ) -> None:
        """Map an original number's written form, such as ``$1,234.50``, to its replacement's, for free text.

        The structured mapping holds the stored number's text, ``1234.5``, which free text rarely contains.
        A replacement that isn't a number has no written form and is left out.
        """
        if written is None or written == original_text:
            return
        # Not Float64: a whole-number replacement longer than 15 digits must keep every digit.
        number = pd.to_numeric(pd.Series([replacement], dtype=object), errors="coerce")
        (written_replacement,) = self._number_writers[spec.column_name](number).tolist()
        if isinstance(written_replacement, str):
            self._free_text.register_structured_mapping(key, spec, written, written_replacement)

    def _mapping_key(
        self,
        spec: PiiColumnPlan,
        row_position: int,
        original: CanonicalValue,
        group_identities: tuple[CanonicalValue, ...] | None,
    ) -> StructuredMappingKey:
        # Values that differ only in letter case share a mapping; each occurrence is written in its own case.
        # So do the ways of writing one phone number; each occurrence keeps its own layout.
        identity = self._phone_identity(spec, original) or case_insensitive_identity(original)
        if group_identities is None:
            return RecordMappingKey(spec.column_name, row_position, identity)
        return GroupMappingKey(spec.column_name, group_identities[row_position], identity)

    def _phone_identity(self, spec: PiiColumnPlan, original: CanonicalValue) -> CanonicalValue | None:
        """Return the mapping identity of a phone number: its E.164 form, or ``None`` for other values.

        Example:
            ``"(555) 123-4567"`` and ``"555.123.4567"`` in ``en_US`` both have identity
            ``CanonicalValue("phone_number", "+15551234567")``.
        """
        if spec.entity_type is not EntityType.PHONE_NUMBER or original.type_tag not in {"string", "integer"}:
            return None
        identity = phone_identity(original.normalized_value, self._phone_region)
        return None if identity is None else CanonicalValue("phone_number", identity)

    def _replacement_for(
        self,
        key: StructuredMappingKey,
        spec: PiiColumnPlan,
        original_text: str,
        dependencies: EffectiveDependencyTuple,
        address_parts: AddressParts | None,
    ) -> str:
        cached = self._cache.get(key)
        if cached is not None:
            self._record_dependency_drift(key, cached, dependencies)
            value = _in_occurrence_layout(spec, original_text, cached.value)
            self._free_text.register_structured_mapping(key, spec, original_text, value, address_parts)
            return value

        provenance = None if isinstance(key, RecordMappingKey) else GroupMappingProvenance(dependencies)
        shared_key = self._shared_key(key, spec)
        shared = self._shared.get(shared_key)
        # Another column of the same type and format already replaced this value in this record or group.
        # A grouping or identifier column reuses it only if the column has not given it to another group or
        # original.
        taken = self._taken_in_column(spec, original_text)
        if shared is not None and (taken is None or shared.casefold() not in taken):
            self._cache[key] = _CachedReplacement(shared, provenance)
            value = _in_occurrence_layout(spec, original_text, shared)
            self._record_used(spec, value, original_text)
            self._free_text.register_structured_mapping(key, spec, original_text, value, address_parts)
            return value
        if address_parts is None:
            replacement = self._generate_fresh(key, spec, original_text, dependencies)
        else:
            # Only the detected street is generated; the original locality text after it is kept as written.
            street = self._generate_fresh(
                key, spec, address_parts.street, dependencies, kept_locality=address_parts.locality
            )
            replacement = street + address_parts.locality
        self._cache[key] = _CachedReplacement(replacement, provenance)
        self._shared.setdefault(shared_key, replacement)
        self._record_used(spec, replacement, original_text)
        self._free_text.register_structured_mapping(key, spec, original_text, replacement, address_parts)
        self._generated_count += 1
        return replacement

    def _record_used(self, spec: PiiColumnPlan, replacement: str, original: str) -> None:
        if (owners := self._owners_by_column.get(spec.column_name)) is not None:
            owners.record(replacement, original)
        if spec.column_name == self._group_column:
            self._group_replacements.add(replacement.casefold())
        if (format_owners := self._owners_by_format.get(self._format_key(spec))) is not None:
            format_owners.record(replacement, original)

    def _taken_in_column(self, spec: PiiColumnPlan, original: str) -> Container[str] | None:
        """Return the case-folded values ``original`` must not get in ``spec``'s column, or ``None`` if any may repeat.

        A grouping column gives every group its own value; an identifier column gives every original its own.
        """
        if spec.column_name == self._group_column:
            return self._group_replacements
        owners = self._owners_by_column.get(spec.column_name)
        return None if owners is None else owners.taken_for(original)

    def _avoided_replacements(self, spec: PiiColumnPlan, original: str) -> Container[str] | None:
        """Return the case-folded values a new replacement for ``original`` should avoid, or ``None``.

        A grouping or identifier column avoids values other originals got in it and in every column it shares
        replacements with. Otherwise a new value could equal one that another column later shares into it.
        When only such values are left, an allocated identifier takes one its own column has not used.

        Example:
            ``parent_id`` must stay distinct. Its row 1 gets new value ``X`` while ``account_id`` already has
            ``X`` in row 2. If row 2's ``parent_id`` equals its ``account_id``, it would share ``X`` and
            repeat it, so row 1 avoids ``X``.
        """
        taken_in_column = self._taken_in_column(spec, original)
        if taken_in_column is None:
            return None
        taken_in_format = self._owners_by_format[self._format_key(spec)].taken_for(original)
        if spec.column_name == self._group_column:
            # Groups such as "a" and "A" are separate, but the format's owners treat them as one original.
            return _TakenInEither(taken_in_column, taken_in_format)
        return taken_in_format

    def _format_key(self, spec: PiiColumnPlan) -> _FormatKey:
        allocator = self._identifier_allocators.get(spec.column_name)
        digits = allocator.space.digits if allocator is not None and isinstance(allocator.space, NumberSpace) else None
        return (spec.entity_type, (spec.pattern, digits))

    def _shared_key(self, key: StructuredMappingKey, spec: PiiColumnPlan) -> _SharedMappingKey:
        """Return the identity under which columns of one entity type and format share replacements.

        Columns share only when their formats match, since one value cannot fit two patterns: an email in
        ``email`` and ``backup_email`` gets one replacement, while phones written as ``(###) ###-####`` and
        ``###.###.####`` are replaced separately.
        """
        scope: tuple[str, Hashable] = (
            ("record", key.row_position)
            if isinstance(key, RecordMappingKey)
            else ("group", key.original_group_identity)
        )
        return (scope, *self._format_key(spec), key.canonical_original_value)

    def _generate_fresh(
        self,
        key: StructuredMappingKey,
        spec: PiiColumnPlan,
        original_text: str,
        dependencies: EffectiveDependencyTuple,
        *,
        kept_locality: str | None = None,
    ) -> str:
        """Generate one replacement for ``original_text`` under the shared collision rules.

        ``kept_locality`` is the original locality written after a generated street; the
        generator then produces only the street, and grouping-column uniqueness is checked on
        the complete address.
        """
        if (allocator := self._identifier_allocators.get(spec.column_name)) is not None:
            return self._allocate_identifier(key, spec, original_text, allocator)
        one_to_one = spec.column_name == self._group_column
        avoid = self._avoided_replacements(spec, original_text)
        chooser = CandidateChooser(
            spec.entity_type,
            original_text,
            spec.pattern,
            used=None if one_to_one else avoid,
            one_to_one=avoid if one_to_one else None,
            written_suffix=kept_locality or "",
            locale=self._locale,
        )
        attempts = _MAX_GROUP_GENERATION_ATTEMPTS if one_to_one else _MAX_GENERATION_ATTEMPTS
        for attempt in range(attempts):
            request = ReplacementGenerationRequest(
                entity_type=spec.entity_type,
                original_value=original_text,
                effective_dependency_tuple=dependencies,
                pattern=spec.pattern,
                seed=derive_seed(self._base_seed, key, purpose="replacement", attempt=attempt),
                resolved_dependency_values=_resolved_dependency_values(
                    spec,
                    dependencies,
                    self._data_to_sampler_value_mapping,
                ),
                full_name_pattern=self._full_name_patterns.get(spec.column_name),
                keep_original_locality=kept_locality is not None,
            )
            started = time.perf_counter()
            try:
                candidate = self._generator.generate(request)
            except SafeSynthesizerError:
                raise
            except Exception as exc:
                # The generator is NSS code, so an unexpected exception from it is a bug, not a data problem.
                raise InternalError(
                    f"PII replacement generation failed for column {spec.column_name!r} "
                    f"at row position {key.row_position if isinstance(key, RecordMappingKey) else 'group'}"
                ) from exc
            finally:
                self._generation_elapsed += time.perf_counter() - started
            if chooser.offer(request, candidate):
                return candidate
        if (fallback := chooser.fallback()) is not None:
            replacement, outcome = fallback
            self._count_fallback(spec.column_name, outcome)
            return replacement
        if one_to_one:
            raise GenerationError(
                f"PII replacement could not give grouping column {spec.column_name!r} a value that no other "
                f"group uses after {attempts} attempts, so two groups would merge; widen the column's pattern in "
                "the plan so it can produce more values, or remove the grouping column from the replacement plan"
            )
        raise GenerationError(
            f"PII replacement could not generate a value that differs from the original for column "
            f"{spec.column_name!r} after {attempts} attempts"
        )

    def _count_fallback(self, column_name: str, outcome: ReplacementOutcome) -> None:
        counters = {
            "repeat": self._repeated_by_target,
            "kept_name_part": self._kept_name_parts_by_target,
        }
        if (counter := counters.get(outcome)) is not None:
            counter[column_name] = counter.get(column_name, 0) + 1

    def _allocate_identifier(
        self,
        key: StructuredMappingKey,
        spec: PiiColumnPlan,
        original_text: str,
        allocator: IdentifierAllocator,
    ) -> str:
        """Take the next usable value from the column's identifier space, starting at a seeded position."""
        started = time.perf_counter()
        seed = derive_seed(self._base_seed, key, purpose="replacement", attempt=0)
        avoid = self._avoided_replacements(spec, original_text)
        allocation = allocator.allocate(seed, original_text, avoid=avoid)
        own = self._taken_in_column(spec, original_text)
        if (allocation is None or allocation[1] != "new") and own is not None:
            # Every value left is used by a column that shares this format; take one this column has not used.
            # A value shared into this column later is then replaced instead of repeated.
            allocation = allocator.allocate(seed, original_text, avoid=own)
        self._generation_elapsed += time.perf_counter() - started
        if allocation is None:
            raise ParameterError(
                f"column {spec.column_name!r}: its identifier format cannot produce any value other than the "
                "original; use a pattern with more generated positions"
            )
        replacement, kind = allocation
        if kind != "new" and spec.column_name == self._group_column:
            raise GenerationError(
                f"grouping column {spec.column_name!r}: its identifier format ran out of unused values, so two "
                "groups would merge; use a pattern with more generated positions"
            )
        if kind != "new":
            self._count_fallback(spec.column_name, kind)
        return replacement

    def _record_dependency_drift(
        self,
        key: StructuredMappingKey,
        cached: _CachedReplacement,
        dependencies: EffectiveDependencyTuple,
    ) -> None:
        if isinstance(key, RecordMappingKey) or cached.provenance is None:
            return
        if cached.provenance.effective_dependency_tuple == dependencies:
            return
        conditioner_types = frozenset(entity_type for entity_type, _ in dependencies)
        drift_key = (key.target_column, conditioner_types)
        self._dependency_conflicts[drift_key] = self._dependency_conflicts.get(drift_key, 0) + 1

    def _dependency_drift_results(self) -> tuple[GroupDependencyDrift, ...]:
        return tuple(
            GroupDependencyDrift(target, conditioner_types, count)
            for (target, conditioner_types), count in sorted(
                self._dependency_conflicts.items(),
                key=lambda item: (item[0][0], sorted(entity.value for entity in item[0][1])),
            )
        )


def _in_occurrence_layout(spec: PiiColumnPlan, occurrence: str, replacement: str) -> str:
    """Write a reused phone replacement in the layout of the occurrence it replaces; return others unchanged.

    Example:
        A replacement ``"(812) 904-3321"`` reused for ``"555.123.4567"`` is written ``"812.904.3321"``.
    """
    if spec.entity_type is not EntityType.PHONE_NUMBER or spec.pattern is not None:
        return replacement
    return phone_in_layout(occurrence, replacement)


def _in_occurrence_case(spec: PiiColumnPlan, occurrence: str, replacement: str) -> str:
    """Write ``replacement`` in the letter case of ``occurrence`` unless that would break the column's pattern.

    Example:
        With pattern ``"[aB]"``, an allocated ``"a"`` replacing ``"B"`` stays ``"a"``: ``"A"`` is not allowed.
    """
    cased = match_letter_case(occurrence, replacement)
    if cased == replacement or spec.pattern is None:
        return cased
    return cased if value_matches_pattern(spec.entity_type, spec.pattern, cased) else replacement


def _widen_for_one_to_one(
    column_name: str,
    allocator: IdentifierAllocator,
    distinct: int,
) -> IdentifierAllocator:
    """Widen a grouping column's mask until it has more values than there are groups.

    Each group then gets its own value that differs from its original.

    Example:
        Pattern ``ID-#`` has 10 values; twelve groups need more, so the mask widens to ``ID-##`` and the
        groups get values such as ``ID-37``.
    """
    space = allocator.space
    if not isinstance(space, MaskSpace):
        return allocator
    widened: MaskSpace | None = space
    final_space = space
    # Each group needs its own value that differs from its original, so the mask needs more values than groups.
    # Values are compared ignoring case, so a mask that allows both cases counts each letter once.
    while widened is not None and widened.folded_size <= distinct:
        widened = widened.widened()
        if widened is not None:
            final_space = widened
            allocator = IdentifierAllocator(widened)
    if final_space is not space:
        logger.user.warning(
            "Widened grouping-column identifiers so every group gets its own replacement",
            extra={
                "column": column_name,
                "original_length": len(space.positions),
                "replacement_length": len(final_space.positions),
            },
        )
    return allocator


def _effective_dependencies(
    dataframe: pd.DataFrame,
    row_position: int,
    spec: PiiColumnPlan,
) -> EffectiveDependencyTuple:
    dependencies: list[tuple[EntityType, CanonicalValue | None]] = []
    for dependency in spec.depends_on:
        column_position = dataframe.columns.get_loc(dependency.column_name)
        if not isinstance(column_position, int):
            raise ParameterError(f"dependency column {dependency.column_name!r} is duplicated in the dataframe")
        value = dataframe.iat[row_position, column_position]
        canonical = None if _is_blank(value) else canonicalize_scalar(value)
        dependencies.append((dependency.entity_type, canonical))
    return tuple(dependencies)


def _full_name_patterns(plan: PiiReplacementPlan) -> dict[str, str]:
    """Return, for each target that depends on a replaced full-name column with a pattern, that pattern."""
    patterns = {spec.column_name: spec.pattern for spec in plan.columns_to_replace}
    full_name_patterns: dict[str, str] = {}
    for spec in plan.columns_to_replace:
        for dependency in spec.depends_on:
            pattern = patterns.get(dependency.column_name)
            if dependency.entity_type is EntityType.FULL_NAME and pattern is not None:
                full_name_patterns[spec.column_name] = pattern
    return full_name_patterns


def _compile_data_to_sampler_value_mapping(
    mappings: DataToSamplerValueMapping,
) -> _CompiledDataToSamplerValueMapping:
    return {
        column_name: {
            source.casefold(): tuple(target.casefold() for target in targets)
            for source, targets in value_mappings.items()
        }
        for column_name, value_mappings in mappings.items()
    }


def _resolved_dependency_values(
    spec: PiiColumnPlan,
    dependencies: EffectiveDependencyTuple,
    mappings: _CompiledDataToSamplerValueMapping,
) -> tuple[tuple[EntityType, tuple[str, ...]], ...]:
    resolved: list[tuple[EntityType, tuple[str, ...]]] = []
    for dependency, (entity_type, value) in zip(spec.depends_on, dependencies, strict=True):
        if value is None:
            continue
        source_mappings = mappings.get(dependency.column_name, {})
        normalized = readable_value(value).casefold()
        resolved.append((entity_type, source_mappings.get(normalized, (normalized,))))
    return tuple(resolved)


def _drift_counts_by_target(drifts: tuple[GroupDependencyDrift, ...]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for drift in drifts:
        counts[drift.target_column] = counts.get(drift.target_column, 0) + drift.conflict_count
    return counts


def _column_statistics(
    original: pd.DataFrame,
    transformed: pd.DataFrame,
    plan: PiiReplacementPlan,
    backend: str,
    free_text_statistics: dict[str, FreeTextColumnStatistics],
    *,
    drift_by_target: Mapping[str, int],
    repeated_by_target: Mapping[str, int],
    kept_name_parts_by_target: Mapping[str, int],
) -> dict[str, ColumnStatistics]:
    statistics: dict[str, ColumnStatistics] = {}
    for spec in plan.columns_to_replace:
        source = original[spec.column_name]
        entity = spec.entity_type.value
        if spec.entity_type is EntityType.FREE_TEXT:
            detected = free_text_statistics.get(spec.column_name, FreeTextColumnStatistics())
            changed = sum(
                not _equal_scalars(before, after)
                for before, after in zip(source.tolist(), transformed[spec.column_name].tolist())
            )
            statistics[spec.column_name] = ColumnStatistics(
                assigned_type="text",
                assigned_entity=entity,
                detected_entity_counts=detected.counts,
                detected_entity_values=detected.values,
                is_transformed=changed > 0,
                transform_functions={backend, *detected.sources} if changed else set(),
                kept_name_part_count=detected.kept_name_part_count,
            )
            continue
        non_missing = [
            text
            for value, text in zip(source.tolist(), format_datetimes(source, spec.pattern).astype(str), strict=True)
            if not _has_nothing_to_replace(spec, value)
        ]
        changed = sum(
            not _equal_scalars(before, after)
            for before, after in zip(source.tolist(), transformed[spec.column_name].tolist())
        )
        statistics[spec.column_name] = ColumnStatistics(
            assigned_type="text" if spec.entity_type is EntityType.FREE_TEXT else "structured",
            assigned_entity=entity,
            detected_entity_counts={entity: len(non_missing)},
            detected_entity_values={entity: set(non_missing)},
            is_transformed=changed > 0,
            transform_functions={"pattern" if spec.pattern is not None else backend} if changed else set(),
            dependency_drift_count=drift_by_target.get(spec.column_name, 0),
            repeated_replacement_count=repeated_by_target.get(spec.column_name, 0),
            kept_name_part_count=kept_name_parts_by_target.get(spec.column_name, 0),
        )
    return statistics


def _equal_scalars(left: object, right: object) -> bool:
    if is_missing_scalar(left) and is_missing_scalar(right):
        return True
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def _verify_result(original: pd.DataFrame, transformed: pd.DataFrame, plan: PiiReplacementPlan) -> None:
    """Defensively verify structural and no-unplanned-edit invariants."""
    if original.shape != transformed.shape:
        raise InternalError("PII replacement changed dataframe shape")
    if not original.index.equals(transformed.index):
        raise InternalError("PII replacement changed dataframe index")
    if not original.columns.equals(transformed.columns):
        raise InternalError("PII replacement changed dataframe column order")

    planned = {spec.column_name for spec in plan.columns_to_replace}
    for column in original.columns:
        if column not in planned and not original[column].equals(transformed[column]):
            raise InternalError(f"PII replacement changed unplanned column {column!r}")
        if column not in planned:
            continue
        missing_before = [is_missing_scalar(value) for value in original[column].tolist()]
        missing_after = [is_missing_scalar(value) for value in transformed[column].tolist()]
        if missing_before != missing_after:
            raise InternalError(f"PII replacement changed missing-value positions in column {column!r}")


def _original_texts(dataframe: pd.DataFrame, spec: PiiColumnPlan) -> list[str]:
    """Return the text forms of the column's original values to replace, as generators receive them."""
    column = dataframe[spec.column_name]
    return [
        text
        for value, text in zip(column.tolist(), format_datetimes(column, spec.pattern).astype(str), strict=True)
        if not _has_nothing_to_replace(spec, value)
    ]


def _has_nothing_to_replace(spec: PiiColumnPlan, value: object) -> bool:
    """Return whether a target cell is left as written: a blank cell, or a phone number without digits.

    A phone value without digits, such as ``"unknown"`` or ``"-"``, is a placeholder rather than a
    number, so replacing it would invent a phone number for someone who gave none.
    """
    if _is_blank(value):
        return True
    return (
        spec.entity_type is EntityType.PHONE_NUMBER
        and isinstance(value, str)
        and not any(character.isdigit() for character in value)
    )


def _is_blank(value: object) -> bool:
    """Return whether a cell holds no value to replace: a missing marker or a blank string.

    A blank string, such as an empty middle name, is left as written rather than replaced with a made-up value.
    """
    return is_missing_scalar(value) or (isinstance(value, str) and not value.strip())
