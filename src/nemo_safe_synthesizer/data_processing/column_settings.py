# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve every column's settings: the user's ``data.columns``, with each ``auto`` field inferred.

A run decides each column's settings once, before holdout, and every later step reads the result:

1. Value type detection (``dataset_profile.read_columns``) reads the values, honoring a
   ``value_type`` or ``pattern`` the user set.
2. Rule-based and LLM classification decide the entity type of the columns the user left
   ``auto`` (see ``pii_replacer.planning.resolver.resolve_columns``, which runs this module).
3. ``resolve_column_settings`` turns those into concrete settings: entity type, pattern,
   ``replace``, ``depends_on`` and the column flags. A field the user set is never changed.
4. After holdout and PII replacement, ``fill_allowed_values`` measures the allowed values the
   user left ``auto`` on the training split.

Settings are checked against ``config.columns.BANNED_COMBINATIONS``. A combination the user
set fails when the configuration loads. One that inference produces from a field the user left
``auto``, such as LLM classification calling an INTEGER column ``first_name``, keeps the value
type, sets the entity type to ``other`` and logs a warning; any other mix of a set and an
inferred field that breaks a rule is a configuration error naming the inferred value.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Set
from dataclasses import dataclass, field
from datetime import datetime
from typing import cast

import pandas as pd
from pydantic import ValidationError

from ..config.columns import (
    ALLOWED_VALUE_FIELDS,
    ENTITY_VALUE_TYPES,
    ColumnSettings,
    ValueType,
    banned_combinations,
)
from ..config.replace_pii import (
    ENTITY_BY_TYPE,
    ConditioningColumn,
    EntityType,
    PiiColumnPlan,
    PiiReplacementPlan,
    is_columns_to_replace_type,
)
from ..config.types import AUTO_STR
from ..config.validation import format_pydantic_validation_error
from ..errors import ParameterError
from ..observability import get_logger
from .dataset import STRING_LENGTH_MULTIPLE, _handle_enum_value
from .dataset_profile import (
    ColumnProfile,
    DatasetProfile,
    _rule_entity_type,
    finalize_profile,
    replaced_by_default,
)
from .record_utils import parse_date_bound

__all__ = [
    "Classification",
    "check_column_names",
    "computed_allowed_values",
    "fill_allowed_values",
    "replacement_plan",
    "resolve_column_settings",
    "with_sampler_values",
]

logger = get_logger(__name__)


@dataclass(frozen=True)
class Classification:
    """What LLM classification decided for the columns it saw; empty when it didn't run.

    A column it called no known entity is absent from ``entity_types``, and rule-based
    classification decides it.
    """

    entity_types: Mapping[str, EntityType] = field(default_factory=dict)
    patterns: Mapping[str, str | None] = field(default_factory=dict)
    depends_on: Mapping[str, list[str]] = field(default_factory=dict)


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


def resolve_column_settings(
    profile: DatasetProfile,
    user_settings: Mapping[str, ColumnSettings],
    *,
    classification: Classification | None = None,
    protected_columns: Set[str] = frozenset(),
    replacing: bool = True,
) -> tuple[dict[str, ColumnSettings], DatasetProfile]:
    """Return every column's settings with each ``auto`` field inferred, and the profile that matches them.

    ``value_type`` comes from the profile, which value type detection made honoring the user's
    settings. For every other field the user left ``auto``:

    - ``entity_type``: LLM classification's answer, or else rule-based classification's.
    - ``pattern``: the profile's for a DATETIME, INTEGER or DECIMAL column; for a TEXT column,
      LLM classification's proposal when the entity type takes a pattern, or else none.
    - ``replace``: whether PII replacement replaces the entity type by default; never for the
      time-series timestamp column, the ordering column (``protected_columns``) or an EMPTY column.
    - ``depends_on``: LLM classification's choice for a replaced column, or else none. With
      ``replacing`` false a replaced column's ``depends_on`` stays ``auto``: no run chose it, and a
      later run that replaces does.
    - ``categorical`` and ``evaluate_quality``: the column flag rules in
      ``dataset_profile.finalize_profile``.

    ``sampler_values`` and the allowed values stay as the user set them, ``auto`` included: see
    ``with_sampler_values`` and ``fill_allowed_values``.

    Args:
        profile: The profile value type detection made of the full input.
        user_settings: ``data.columns``, by column name.
        classification: LLM classification's results, if it ran.
        protected_columns: Columns that are never replaced unless the user says so.
        replacing: Whether this run replaces PII; false for ``replace_pii: null``.

    Returns:
        The settings of every column in the profile, in profile order, and the profile with each
        column's entity type, pattern and flags.

    Raises:
        ParameterError: If a field the user set and one NSS inferred break a rule in
            ``BANNED_COMBINATIONS``, or the user set ``replace: true`` on a protected column.
    """
    classification = classification or Classification()
    partial: dict[str, ColumnSettings] = {}
    for column in profile.columns:
        user = user_settings.get(column.name) or ColumnSettings()
        partial[column.name] = _decide_descriptive_fields(
            column, user, classification, protected_columns, replacing=replacing
        )
    decided = finalize_profile(profile, settings=partial)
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
    replacing: bool,
) -> ColumnSettings:
    """Return ``user`` with ``value_type``, ``entity_type``, ``pattern``, ``replace`` and ``depends_on`` decided."""
    name = column.name
    value_type = column.value_type
    if user.entity_type != AUTO_STR:
        entity_type = EntityType(user.entity_type)
        if value_type not in ENTITY_VALUE_TYPES[entity_type]:
            raise ParameterError(
                f"data.columns.{name}: entity_type {entity_type.value!r} needs value type "
                + " or ".join(sorted(v.value for v in ENTITY_VALUE_TYPES[entity_type] - {ValueType.EMPTY}))
                + f", but value type detection read the column as {value_type.value}. Set value_type, or change "
                "entity_type"
            )
    else:
        entity_type = classification.entity_types.get(name) or _rule_entity_type(column)
        if value_type not in ENTITY_VALUE_TYPES[entity_type]:
            logger.user.warning(
                f"Column {name!r} was classified as {entity_type.value}, which a {value_type.value} column can't "
                "be; using entity type other instead. Set its entity_type in data.columns if this is wrong.",
                extra={"column": name, "entity_type": entity_type.value, "value_type": value_type.value},
            )
            entity_type = EntityType.OTHER
    takes_pattern = ENTITY_BY_TYPE[entity_type].pattern_syntax is not None
    if user.pattern != AUTO_STR:
        pattern = user.pattern
    elif value_type in (ValueType.DATETIME, ValueType.INTEGER, ValueType.DECIMAL):
        pattern = column.pattern
    elif value_type == ValueType.TEXT and takes_pattern:
        pattern = classification.patterns.get(name)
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
        replace = replaced_by_default(entity_type) and name not in protected and value_type != ValueType.EMPTY
    if isinstance(user.depends_on, list):
        depends_on = list(user.depends_on)
    elif replace and not replacing:
        depends_on = AUTO_STR
    elif replace:
        depends_on = list(classification.depends_on.get(name, []))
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
    neither reads would otherwise be skipped there without a word.
    """
    if settings.value_type != ValueType.DATETIME:
        return
    pattern = settings.pattern if isinstance(settings.pattern, str) else None
    parsed: dict[str, datetime] = {}
    for field_name in ("min_value", "max_value"):
        bound = getattr(settings, field_name)
        if not isinstance(bound, str) or bound == AUTO_STR:
            continue
        date = parse_date_bound(bound, pattern)
        if date is None:
            written = f"in the column's pattern {pattern!r} or " if pattern else ""
            raise ParameterError(
                f"data.columns.{name}.{field_name} {bound!r} is not a date written {written}as ISO 8601"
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
    pattern (TEXT and DATETIME columns only; an INTEGER or DECIMAL column's pattern is its number
    format) and ``depends_on``. Each column a replaced column depends on gives its entity type and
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
        if (column.replace is True or (every_pii_column and replaced_by_default(entity_types[name])))
        and is_columns_to_replace_type(entity_types[name])
    ]
    specs: list[PiiColumnPlan] = []
    mapping: dict[str, dict[str, list[str]]] = {}
    try:
        for name in targets:
            column = settings[name]
            value_type = column.value_type
            pattern = column.pattern if value_type in (ValueType.TEXT, ValueType.DATETIME) else None
            if pattern is not None and ENTITY_BY_TYPE[entity_types[name]].pattern_syntax is None:
                pattern = None  # a DATETIME column's own date format, for an entity type that takes none
            depends_on = column.depends_on if isinstance(column.depends_on, list) else []
            specs.append(
                PiiColumnPlan(
                    column_name=name,
                    entity_type=entity_types[name],
                    pattern=pattern,
                    depends_on=[
                        ConditioningColumn(
                            column_name=source,
                            entity_type=None if source in targets else entity_types[source],
                        )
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


def computed_allowed_values(
    values: pd.Series, column: ColumnSettings, value_type: ValueType | None = None
) -> dict[str, object]:
    """Return the allowed values the training ``values`` give a column, in ``column_settings.yaml``'s form.

    A categorical column lists its distinct values, sorted, with ``None`` for a blank. Otherwise an
    INTEGER or DECIMAL column gets its smallest and largest value, a DATETIME column its earliest and
    latest date written with its pattern, and a TEXT column the length bounds generation allows:
    ``STRING_LENGTH_MULTIPLE`` times shorter and longer than any training value. Fields that don't
    apply are ``None``.

    ``value_type`` is how ``values`` are stored now, when replacement changed it, as for an INTEGER ID
    replaced with text; it defaults to ``column.value_type``.
    """
    result: dict[str, object] = dict.fromkeys(ALLOWED_VALUE_FIELDS)
    present = values.dropna()
    stored = value_type or column.value_type
    if column.categorical is True:
        if stored == ValueType.DATETIME and pd.api.types.is_datetime64_any_dtype(values):
            # Generation writes and checks dates as text in the column's pattern, so the enum lists them that way.
            values = _dates_as_text(values, column)
        result["enum_values"] = _enum_values(values)
        return result
    if present.empty:
        return result
    match stored:
        case ValueType.INTEGER:
            result["min_value"], result["max_value"] = int(present.min()), int(present.max())
        case ValueType.DECIMAL:
            result["min_value"], result["max_value"] = float(present.min()), float(present.max())
        case ValueType.DATETIME:
            result["min_value"], result["max_value"] = _date_bounds(present, column)
        case ValueType.TEXT:
            lengths = present.astype(str).str.len()
            result["min_str_length"] = round(int(lengths.min()) / STRING_LENGTH_MULTIPLE)
            result["max_str_length"] = round(STRING_LENGTH_MULTIPLE * int(lengths.max()))
    return result


def _date_bounds(present: pd.Series, column: ColumnSettings) -> tuple[object, object]:
    """Return a DATETIME column's earliest and latest values, written with its pattern."""
    pattern = column.pattern if isinstance(column.pattern, str) else None
    if not pd.api.types.is_datetime64_any_dtype(present):
        parsed = pd.to_datetime(present, format=pattern.replace("%!z", "%z") if pattern else None, errors="coerce")
        present = parsed.dropna()
        if present.empty:
            return None, None
    earliest, latest = present.min(), present.max()
    if pattern is None:
        return earliest.isoformat(), latest.isoformat()
    from .actions.dates import strftime_extra

    return strftime_extra(earliest.to_pydatetime(), pattern), strftime_extra(latest.to_pydatetime(), pattern)


def _dates_as_text(values: pd.Series, column: ColumnSettings) -> pd.Series:
    """Return a DATETIME column's values written with its pattern, or as ISO dates without one; blanks stay blank."""
    from .actions.dates import strftime_extra

    pattern = column.pattern if isinstance(column.pattern, str) else None
    present = values.notna()
    text = pd.Series(None, index=values.index, dtype=object)
    text[present] = [
        strftime_extra(value.to_pydatetime(), pattern) if pattern else value.isoformat() for value in values[present]
    ]
    return text


def _enum_values(values: pd.Series) -> list[object]:
    """Return every distinct value of ``values`` as a JSON scalar, sorted, with ``None`` for a blank."""
    counts = values.value_counts(dropna=False)
    try:
        ordered = list(counts.index.sort_values())
    except TypeError:
        ordered = sorted(counts.index, key=str)
    return [_handle_enum_value(value) for value in ordered]


def fill_allowed_values(
    df: pd.DataFrame,
    settings: Mapping[str, ColumnSettings],
    profile: DatasetProfile,
    *,
    skip: Collection[str] = (),
) -> dict[str, ColumnSettings]:
    """Return ``settings`` with each allowed-value field the user left ``auto`` measured on ``df``.

    A field the user set is kept. Columns in ``skip``, and columns ``df`` lacks, keep ``auto``: a
    ``--plan-only`` run skips the replaced columns, because only the fake values replacement writes
    may set their allowed values, and those are measured when the data is replaced.

    Args:
        df: The data to measure, such as the replaced training split, in its profile's value types.
        settings: Resolved settings, by column name.
        profile: The profile describing ``df``; a replaced column's value type there may differ from its settings.
        skip: Columns whose allowed values stay ``auto``.
    """
    filled: dict[str, ColumnSettings] = {}
    for name, column in settings.items():
        if name in skip or name not in df.columns:
            filled[name] = column
            continue
        stored = profile.get(name)
        computed = computed_allowed_values(df[name], column, stored.value_type if stored is not None else None)
        update = {key: value for key, value in computed.items() if getattr(column, key) == AUTO_STR}
        filled[name] = column.model_copy(update=update)
    return filled
