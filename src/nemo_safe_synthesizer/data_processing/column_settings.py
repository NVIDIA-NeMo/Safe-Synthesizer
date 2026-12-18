# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve every column's settings: the user's ``data.columns``, with each ``auto`` field inferred.

A run decides each column's settings once, before holdout, and every later step reads the result:

1. Value type detection (``dataset_profile.read_columns``) reads the values, honoring a
   ``value_type`` or ``pattern`` the user set.
2. Rule-based classification (``column_classification``) decides the entity type of the
   columns the user left ``auto``, and LLM classification revises it (see
   ``pii_replacer.planning.resolver.resolve_columns``, which runs this module). A column whose
   entity type needs TEXT but whose value type was read from a CSV's text, such as a phone number
   read as INTEGER, is read again as text (``columns_to_read_as_text``), unless the user set its
   ``value_type``.
3. ``resolve_column_settings`` turns those into concrete settings: entity type, pattern,
   ``replace``, ``depends_on`` and the column flags. A field the user set is never changed.
   The resolver then builds the replacement plan from them (``replacement_plan``), and the LLM
   proposes patterns and selects dependencies on that plan.
4. After holdout and PII replacement, ``fill_allowed_values`` measures the allowed values the
   user left ``auto`` on the training split.

Settings are checked against ``config.columns.BANNED_COMBINATIONS``. A combination the user
set fails when the configuration loads. An entity type the value type can't hold, such as
``phone_number`` on an INTEGER column of a typed DataFrame, is a configuration error: falling
back to ``other`` would skip replacement and leave the real values in the data. Any other mix
of a set and an inferred field that breaks a rule is a configuration error naming the inferred value.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass, field
from datetime import datetime
from typing import NoReturn, Self, cast

import pandas as pd
from pydantic import ValidationError

from ..config.columns import (
    ENTITY_VALUE_TYPES,
    ColumnSettings,
    ValueType,
    banned_combinations,
)
from ..config.replace_pii import (
    ENTITY_BY_TYPE,
    ConditioningColumn,
    EntityType,
    PatternSyntax,
    PiiColumnPlan,
    PiiReplacementPlan,
    is_columns_to_replace_type,
)
from ..config.types import AUTO_STR
from ..config.validation import format_pydantic_validation_error
from ..errors import ParameterError
from .actions.dates import pattern_has_date
from .column_classification import MASK_ENTITY_TYPES, ColumnClassification, column_mask
from .dataset import computed_allowed_values
from .dataset_profile import (
    REPLACED_WHEN_PERSONAL,
    ColumnProfile,
    DatasetProfile,
    finalize_profile,
)
from .record_utils import TWO_DIGIT_YEAR_RULE, TWO_DIGIT_YEARS, has_two_digit_year, parse_date_bound

__all__ = [
    "Classification",
    "allowed_entity_types",
    "check_column_names",
    "columns_to_read_as_text",
    "fill_allowed_values",
    "replacement_plan",
    "resolve_column_settings",
    "with_sampler_values",
]


@dataclass(frozen=True)
class Classification:
    """What classification decided for the columns whose ``entity_type`` is ``auto``.

    ``entity_types`` holds rule-based classification's answers, replaced by LLM classification's
    where it ran. ``replace`` holds LLM classification's answer for its ``REPLACED_WHEN_PERSONAL``
    columns: whether the column's values may contain personal information.
    """

    entity_types: Mapping[str, EntityType] = field(default_factory=dict)
    replace: Mapping[str, bool] = field(default_factory=dict)

    @classmethod
    def from_rules(cls, rules: Mapping[str, ColumnClassification]) -> Self:
        """Return the classification rule-based classification (``classify_columns``) made, before any LLM."""
        return cls(entity_types={name: item.entity_type for name, item in rules.items()})


def check_column_names(settings: Mapping[str, ColumnSettings], columns: Iterable[str]) -> None:
    """Raise if ``data.columns`` names a column the data lacks, or ``depends_on`` names one.

    Raises:
        ParameterError: Naming each unknown column.
    """
    known = {str(column) for column in columns}
    if unknown := sorted(set(settings) - known):
        raise ParameterError(
            f"data.columns lists columns that are not in the data: {unknown!r}. Check the spelling; column "
            "names are case sensitive"
        )
    for name, column in settings.items():
        if isinstance(column.depends_on, list):
            if missing := sorted(set(column.depends_on) - known):
                raise ParameterError(f"data.columns.{name}.depends_on names columns not in the data: {missing!r}")
            if name in column.depends_on:
                raise ParameterError(f"data.columns.{name}.depends_on names the column itself")


def columns_to_read_as_text(
    profile: DatasetProfile,
    user_settings: Mapping[str, ColumnSettings],
    classification: Classification,
) -> list[str]:
    """Return the columns to read again as text: those whose entity type needs TEXT, but read as another type.

    Only a column whose value type was read from the text of the cells (``from_text``) and left
    ``auto`` qualifies, such as a CSV column of phone numbers read as INTEGER, or a column of times
    of day, such as ``11:25:00``, classified as ``date_of_birth``. Classification never turns text
    into a number or a date. Any other column whose value type can't hold its entity type raises,
    such as a typed DataFrame or Parquet column, or a ``value_type`` the user set.

    ``resolve_columns`` calls this with the rule answers before LLM classification starts, so a
    typed column the rules call a ZIP code, phone number or national ID, such as an int64 ``zip``,
    stops the run before any LLM call, and again with the final answers. Pass the columns it
    returns to ``dataset_profile.read_as_text`` before ``resolve_column_settings``.

    Raises:
        ParameterError: If a column's entity type needs another value type and the column can't be
            read again as text, saying how to load the column as text.
    """
    names = []
    for column in profile.columns:
        user = user_settings.get(column.name) or ColumnSettings()
        entity_type = _entity_type(column, user, classification)
        if _reads_as_text(column, entity_type, fixed_value_type=user.value_type != AUTO_STR):
            names.append(column.name)
        elif not _fits(column, entity_type):
            _raise_entity_value_type(column, user, entity_type)
    return names


def allowed_entity_types(column: ColumnProfile, *, fixed_value_type: bool = False) -> frozenset[EntityType]:
    """Return the entity types ``column`` can have without an entity-type/value-type error.

    These are the types its value type allows (``ENTITY_VALUE_TYPES``; a time of day is never a date
    of birth), plus, for a column read from text whose value type the user left ``auto``
    (``fixed_value_type`` false), every type that needs TEXT, because ``columns_to_read_as_text``
    reads it as text again. For example, an INTEGER column read from a CSV can be ``phone_number``,
    while an ``int64`` DataFrame column can't.
    """
    return frozenset(
        entity_type
        for entity_type in EntityType
        if _fits(column, entity_type) or _reads_as_text(column, entity_type, fixed_value_type=fixed_value_type)
    )


def _reads_as_text(column: ColumnProfile, entity_type: EntityType, *, fixed_value_type: bool) -> bool:
    """Return whether ``column`` is read again as text because ``entity_type`` needs TEXT and its value type can't hold it."""
    return (
        column.from_text
        and not fixed_value_type
        and not _fits(column, entity_type)
        and ValueType.TEXT in ENTITY_VALUE_TYPES[entity_type]
    )


def _fits(column: ColumnProfile, entity_type: EntityType) -> bool:
    """Return whether a column's value type can hold ``entity_type``; a time of day is never a date of birth."""
    if column.value_type not in ENTITY_VALUE_TYPES[entity_type]:
        return False
    return not (column.is_time_only() and entity_type == EntityType.DATE_OF_BIRTH)


def _entity_type(column: ColumnProfile, user: ColumnSettings, classification: Classification) -> EntityType:
    """Return a column's entity type: the user's, else ``classification``'s, else ``other``."""
    if user.entity_type != AUTO_STR:
        return EntityType(user.entity_type)
    return classification.entity_types.get(column.name, EntityType.OTHER)


def resolve_column_settings(
    profile: DatasetProfile,
    user_settings: Mapping[str, ColumnSettings],
    *,
    data: pd.DataFrame,
    classification: Classification,
    protected_columns: Set[str] = frozenset(),
    timestamp_column: str | None = None,
    replacing: bool = True,
) -> tuple[dict[str, ColumnSettings], DatasetProfile]:
    """Return every column's settings with each ``auto`` field inferred, and the profile that matches them.

    ``value_type`` comes from the profile, which value type detection made honoring the user's
    settings; columns ``columns_to_read_as_text`` names must already be TEXT. For every other
    field the user left ``auto``:

    - ``entity_type``: ``classification``'s, or ``other`` for a column it lacks.
    - ``pattern``: the profile's for a DATETIME, INTEGER or DECIMAL column. For a TEXT column whose
      entity type is an ID, API key, card or phone number, the character mask its values share
      (``column_mask``), when one fits. Otherwise none: LLM classification later proposes one for
      a replaced TEXT column that has none and whose entity type takes a pattern (see
      ``pii_replacer.planning.resolver``).
    - ``replace``: whether PII replacement replaces the entity type by default, except that a
      ``unique_identifier`` or ``free_text`` column takes LLM classification's answer, where it
      gave one, on whether the column's values may contain personal information. Never for the
      time-series timestamp column, the ordering column (``protected_columns``) or an EMPTY column.
      A replaced integer ID's ``pattern`` must be a digits-only mask, such as ``######``.
    - ``depends_on``: none; LLM classification later selects a replaced column's dependencies
      on the replacement plan. With ``replacing`` false a replaced column's ``depends_on`` stays
      ``auto``: no run chose it, and a later run that replaces does.
    - ``categorical`` and ``evaluate_quality``: the column flag rules in
      ``dataset_profile.finalize_profile``; ``timestamp_column`` is never categorical.

    ``sampler_values`` and the allowed values stay as the user set them, ``auto`` included: see
    ``with_sampler_values`` and ``fill_allowed_values``.

    Args:
        profile: The profile value type detection made of the full input.
        user_settings: ``data.columns``, by column name.
        data: The data ``profile`` describes, which masks are read from.
        classification: Rule-based and LLM classification's entity types for the ``auto`` columns.
        protected_columns: Columns that are never replaced unless the user says so.
        timestamp_column: The time-series timestamp column, which is never inferred categorical.
        replacing: Whether this run replaces PII; false for ``replace_pii: null``.

    Returns:
        The settings of every column in the profile, in profile order, and the profile with each
        column's entity type, pattern and flags.

    Raises:
        ParameterError: If a column's entity type needs a value type the column doesn't have, a
            replaced integer ID's pattern writes more than digits, a field the user set and one NSS
            inferred break a rule in ``BANNED_COMBINATIONS``, or the user set ``replace: true`` on a
            protected column.
    """
    partial: dict[str, ColumnSettings] = {}
    for column in profile.columns:
        user = user_settings.get(column.name) or ColumnSettings()
        partial[column.name] = _decide_descriptive_fields(
            column, user, classification, protected_columns, values=data[column.name], replacing=replacing
        )
    decided = finalize_profile(profile, settings=partial, timestamp_column=timestamp_column)
    resolved: dict[str, ColumnSettings] = {}
    for column in decided.columns:
        user = user_settings.get(column.name) or ColumnSettings()
        # A flag the user set is checked as written, so categorical: true on a replaced column is reported.
        settings = partial[column.name].model_copy(
            update={
                "categorical": user.categorical if isinstance(user.categorical, bool) else column.categorical,
                "evaluate_quality": column.evaluate_quality,
            }
        )
        _check_inferred_combinations(column.name, settings, user)
        _check_date_bounds(column.name, settings)
        resolved[column.name] = settings
    return resolved, decided


def _decide_descriptive_fields(
    column: ColumnProfile,
    user: ColumnSettings,
    classification: Classification,
    protected: Set[str],
    *,
    values: pd.Series,
    replacing: bool,
) -> ColumnSettings:
    """Return ``user`` with ``value_type``, ``entity_type``, ``pattern``, ``replace`` and ``depends_on`` decided."""
    name = column.name
    value_type = column.value_type
    entity_type = _entity_type(column, user, classification)
    if not _fits(column, entity_type):
        _raise_entity_value_type(column, user, entity_type)
    if user.pattern != AUTO_STR:
        pattern = user.pattern
    elif value_type in (ValueType.DATETIME, ValueType.INTEGER, ValueType.DECIMAL):
        pattern = column.pattern
    elif value_type == ValueType.TEXT and entity_type in MASK_ENTITY_TYPES:
        pattern = column_mask(values)
    else:
        pattern = None
    if isinstance(user.replace, bool):
        replace = user.replace
        if replace and name in protected:
            raise ParameterError(
                f"data.columns.{name}: replace: true on the column that orders records (the time-series timestamp "
                "or data.order_training_examples_by column); replacing it would scramble the order"
            )
    else:
        replace = is_columns_to_replace_type(entity_type)
        if entity_type in REPLACED_WHEN_PERSONAL:
            replace = classification.replace.get(name, replace)
        replace = replace and name not in protected and value_type != ValueType.EMPTY
    if replace and _is_integer_mask_column(value_type, entity_type) and isinstance(user.pattern, str):
        if user.pattern != AUTO_STR and not _is_digit_mask(user.pattern):
            raise ParameterError(
                f"data.columns.{name}.pattern {user.pattern!r} writes more than digits, but the column is integer, "
                "and PII replacement keeps each column's value type. Give a digits-only mask, such as '######', or "
                f"set data.columns.{name}.value_type: text to replace the values with {user.pattern!r}"
            )
    if isinstance(user.depends_on, list):
        depends_on = list(user.depends_on)
    elif replace and not replacing:
        depends_on = AUTO_STR
    else:
        depends_on = []
    return user.model_copy(
        update={
            "value_type": value_type,
            "entity_type": entity_type,
            "pattern": pattern,
            "replace": replace,
            "depends_on": depends_on,
        }
    )


def _raise_entity_value_type(column: ColumnProfile, user: ColumnSettings, entity_type: EntityType) -> NoReturn:
    """Raise for an entity type the column's value type can't hold, saying how to make the column text."""
    name = column.name
    needs = " or ".join(sorted(v.value for v in ENTITY_VALUE_TYPES[entity_type] - {ValueType.EMPTY}))
    what = (
        f"entity_type is {entity_type.value}"
        if user.entity_type != AUTO_STR
        else f"the column was classified as {entity_type.value}"
    )
    change = "change entity_type" if user.entity_type != AUTO_STR else "set its entity_type"
    if column.is_time_only():
        raise ParameterError(
            f"data.columns.{name}: {what}, which needs a date, but the column holds only times of day, written "
            f"{column.pattern!r}. Set data.columns.{name}.value_type to text; or, if {entity_type.value} is wrong, "
            f"{change} in data.columns"
        )
    if user.value_type != AUTO_STR:
        why = f"data.columns.{name}.value_type is {column.value_type.value}"
        fix = f"Set data.columns.{name}.value_type to text"
    elif column.from_text:
        why = f"value type detection read it as {column.value_type.value}"
        fix = f"Set data.columns.{name}.value_type to text"
    else:
        why = f"the input stores it as {column.input_dtype}"
        fix = (
            f"Set data.columns.{name}.value_type: text, or load the column as text, for example with "
            f"df[{name!r}].astype(str)"
        )
    raise ParameterError(
        f"data.columns.{name}: {what}, which needs value type {needs}, but {why}. "
        f"{fix}; or, if {entity_type.value} is wrong, {change} in data.columns"
    )


def _is_integer_mask_column(value_type: ValueType | str, entity_type: EntityType) -> bool:
    """Return whether a column is INTEGER and its entity type's pattern is a character mask, as for an integer ID."""
    return (
        value_type == ValueType.INTEGER and ENTITY_BY_TYPE[entity_type].pattern_syntax is PatternSyntax.CHARACTER_MASK
    )


def _is_digit_mask(pattern: str) -> bool:
    """Return whether a character mask writes only digits, such as ``######`` or ``10####``."""
    return bool(pattern) and all(character == "#" or character.isdigit() for character in pattern)


def _check_inferred_combinations(name: str, settings: ColumnSettings, user: ColumnSettings) -> None:
    """Raise for a banned combination that mixes a field the user set with one NSS inferred."""
    inferred = sorted(
        field_name
        for field_name in ("value_type", "entity_type", "pattern", "replace", "categorical", "depends_on")
        if getattr(user, field_name) == AUTO_STR
    )
    for broken in banned_combinations(settings):
        involved = [field_name for field_name in broken.rule.fields if field_name in inferred]
        note = (
            " ("
            + ", ".join(
                f"{field_name} was inferred as {_shown(getattr(settings, field_name))}" for field_name in involved
            )
            + ")"
            if involved
            else ""
        )
        raise ParameterError(f"data.columns.{name}: {broken.message}{note}")


def _check_date_bounds(name: str, settings: ColumnSettings) -> None:
    """Raise if a DATETIME column's ``min_value`` or ``max_value`` isn't a date, or ``min_value`` is the later one.

    A bound must be written in the column's pattern or as ISO 8601, as generation reads it; a bound
    neither reads would otherwise be skipped there without a word. For a column of times of day,
    whose pattern has no date, such as ``%H:%M:%S``, a bound is a time, such as ``07:45:00``.

    A column whose pattern has a two-digit year, such as ``%d.%m.%y``, holds only dates from 1969
    through 2068, so a bound outside those years is an error: a birth date written ``23.10.55`` is
    read as 2055-10-23, and a ``max_value`` of 2005-12-31 would reject it in generation.
    """
    if settings.value_type != ValueType.DATETIME:
        return
    pattern = settings.pattern if isinstance(settings.pattern, str) else None
    has_date = pattern is None or pattern_has_date(pattern)
    kind = "date" if has_date else "time"
    parsed: dict[str, datetime] = {}
    for field_name in ("min_value", "max_value"):
        bound = getattr(settings, field_name)
        if not isinstance(bound, str) or bound == AUTO_STR:
            continue
        date = parse_date_bound(bound, pattern)
        if date is None:
            written = f"in the column's pattern {pattern!r} or " if pattern else ""
            example = "" if has_date else ", such as 07:45:00"
            raise ParameterError(
                f"data.columns.{name}.{field_name} {bound!r} is not a {kind} written {written}as ISO 8601{example}"
            )
        if has_two_digit_year(pattern) and not TWO_DIGIT_YEARS[0] <= date < TWO_DIGIT_YEARS[1]:
            raise ParameterError(
                f"data.columns.{name}.{field_name} {bound!r} is outside 1969 to 2068, the only years the column's "
                f"pattern {pattern!r} can write: {TWO_DIGIT_YEAR_RULE}. Give the bound in those years, or drop it"
            )
        parsed[field_name] = date
    if len(parsed) == 2 and parsed["min_value"] > parsed["max_value"]:
        raise ParameterError(f"data.columns.{name}: min_value is later than max_value")


def _shown(value: object) -> str:
    """Return a setting's value as YAML writes it, such as ``true`` or ``integer``."""
    if isinstance(value, bool):
        return str(value).lower()
    return str(getattr(value, "value", value))


def with_sampler_values(
    settings: Mapping[str, ColumnSettings], mappings: Mapping[str, Mapping[str, list[str]]]
) -> dict[str, ColumnSettings]:
    """Return ``settings`` with every ``auto`` ``sampler_values`` set from ``mappings``, or to ``{}``.

    ``mappings`` holds the resolved data-to-sampler value mapping, by conditioning column.
    """
    return {
        name: column
        if column.sampler_values != AUTO_STR
        else column.model_copy(update={"sampler_values": {k: list(v) for k, v in mappings.get(name, {}).items()}})
        for name, column in settings.items()
    }


def replacement_plan(settings: Mapping[str, ColumnSettings], *, every_pii_column: bool = False) -> PiiReplacementPlan:
    """Build the replacement engine's plan from resolved settings.

    The plan lists every column whose ``replace`` is true, in settings order, with its entity type,
    pattern and ``depends_on``. An INTEGER or DECIMAL column's pattern is its number format, so
    it goes to the plan only when it is a digits-only mask, such as ``######`` for an integer ID;
    ``resolve_column_settings`` rejects any other mask on a replaced integer ID, so replacement
    never writes a value the column's value type can't hold. Each column a replaced column depends on gives its entity type and
    its ``sampler_values``, which become the value mapping.

    Args:
        settings: Resolved settings; ``entity_type``, ``replace`` and ``depends_on`` must hold values.
        every_pii_column: List every column whose entity type PII replacement can replace, whatever
            its ``replace`` setting, as PII replay's detection needs.

    Raises:
        ParameterError: If the dependencies break the entity catalog's rules, such as an email that
            depends on a gender column, or a column depends on a name column that is kept.
    """
    entity_types = {name: EntityType(cast(str, column.entity_type)) for name, column in settings.items()}
    targets = [
        name
        for name, column in settings.items()
        if (column.replace is True or every_pii_column) and is_columns_to_replace_type(entity_types[name])
    ]
    specs: list[PiiColumnPlan] = []
    mapping: dict[str, dict[str, list[str]]] = {}
    try:
        for name in targets:
            column = settings[name]
            value_type = column.value_type
            pattern = column.pattern if value_type in (ValueType.TEXT, ValueType.DATETIME) else None
            if _is_integer_mask_column(value_type, entity_types[name]) and _is_digit_mask(column.pattern or ""):
                pattern = column.pattern  # an integer ID's digits-only mask, such as ######
            if pattern is not None and ENTITY_BY_TYPE[entity_types[name]].pattern_syntax is None:
                pattern = None  # a DATETIME column's own date format, for an entity type that takes none
            depends_on = column.depends_on if isinstance(column.depends_on, list) else []
            specs.append(
                PiiColumnPlan(
                    column_name=name,
                    entity_type=entity_types[name],
                    pattern=pattern,
                    depends_on=[
                        ConditioningColumn(column_name=source, entity_type=entity_types[source])
                        for source in depends_on
                    ],
                )
            )
            for source in depends_on:
                values = settings[source].sampler_values
                if isinstance(values, dict) and values:
                    mapping[source] = {key: list(items) for key, items in values.items()}
        return PiiReplacementPlan(columns_to_replace=specs, data_to_sampler_value_mapping=mapping)
    except ValidationError as exc:
        raise ParameterError(f"data.columns: {format_pydantic_validation_error(exc)}") from exc
    except ParameterError as exc:
        raise ParameterError(f"data.columns: {exc}") from exc


def fill_allowed_values(
    df: pd.DataFrame, settings: Mapping[str, ColumnSettings], profile: DatasetProfile
) -> dict[str, ColumnSettings]:
    """Return ``settings`` with each allowed-value field the user left ``auto`` measured on ``df``.

    A field the user set is kept. Columns ``df`` or ``profile`` lacks keep ``auto``. Only the
    replaced training split is measured, never the full input: a value found only in the holdout
    must not constrain generation, and a replaced column's allowed values come from the fake
    values replacement wrote.

    Args:
        df: The replaced training split, in its profile's value types.
        settings: Resolved settings, by column name.
        profile: The resolved profile describing ``df``; it gives each column's value type, pattern and ``categorical``.
    """
    filled: dict[str, ColumnSettings] = {}
    for name, column in settings.items():
        if name not in df.columns:
            filled[name] = column
            continue
        stored = profile.get(name)
        if stored is None:
            filled[name] = column
            continue
        computed = computed_allowed_values(df[name], stored)
        update = {key: value for key, value in computed.items() if getattr(column, key) == AUTO_STR}
        filled[name] = column.model_copy(update=update)
    return filled
