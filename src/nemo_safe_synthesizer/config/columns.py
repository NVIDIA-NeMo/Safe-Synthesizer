# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Column value types, which value type detection sets and the dataset profile records.

This module also holds the per-column settings in ``data.columns``, and the combinations of settings
NSS rejects. Every field of a ``ColumnSettings`` defaults to ``auto``: NSS infers it from the data and
from the fields the user did set, exactly as for a column the user doesn't list. A field the user sets
wins. So a user lists a column to change one field and writes only that field, for example
``doctor: {replace: false}`` to keep real doctor names while the column's value type, entity type
and flags are still inferred.

After a full run resolves the settings, every field holds a concrete value, never ``auto``, and the
resolved settings are written to ``column_settings.yaml`` next to the saved configuration. A
``--plan-only`` run leaves the allowed values ``auto``: each run measures them on its training split.

Example:
    data:
      columns:
        zip: {value_type: text}             # a code, not a number
        visit_date: {pattern: "%d/%m/%Y"}   # read day first
        doctor: {replace: false}            # keep real names
        age: {max_value: 120}               # never generate an older age
"""

from __future__ import annotations

import datetime
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self, TypeAlias, cast

import yaml
from pydantic import Field, field_validator, model_validator

from ..errors import ParameterError
from .base import NSSBaseModel
from .replace_pii import (
    ALLOWED_DEPENDS_ON,
    ENTITY_BY_TYPE,
    EntityAction,
    EntityType,
    check_sampler_values,
    is_columns_to_replace_type,
)
from .types import AUTO_STR, AutoBoolParam, AutoStrL
from .unknown_fields import normalize_unknown_fields

__all__ = [
    "BANNED_COMBINATIONS",
    "BannedCombination",
    "ColumnSettings",
    "ENTITY_VALUE_TYPES",
    "JsonScalar",
    "SETTING_FIELDS",
    "ValueType",
    "banned_combinations",
    "load_column_settings_file",
    "merge_column_settings",
]


class ValueType(StrEnum):
    """How a column's values are stored, set by value type detection.

    PII replacement never changes it. Classification can change it only to TEXT, for a column
    whose value type was read from a CSV's text and whose entity type needs text, such as a
    phone number read as INTEGER.
    """

    TEXT = "text"
    """Anything else, such as codes, names and free text. Stored as Python strings."""

    INTEGER = "integer"
    """Whole numbers, plain or formatted such as ``$1,234``. Stored as pandas ``Int64``."""

    DECIMAL = "decimal"
    """Decimal numbers, plain or formatted such as ``$1,234.50``, ``12%`` or ``163.1 lbs``. Stored as pandas
    ``Float64``; the pattern says how they are written."""

    DATETIME = "datetime"
    """Dates or date-times that one strftime format reads and prints back exactly. Stored as pandas
    ``datetime64`` when read from text; ``datetimes_to_text`` writes them back with the pattern. The
    pattern may use ``%-m``, ``%-d``, ``%-H`` and ``%-I`` for numbers with no leading zero, and may
    hold only a time of day, such as ``%H:%M:%S``; see ``ColumnProfile.is_time_only``."""

    EMPTY = "empty"
    """Every value is missing."""


JsonScalar: TypeAlias = str | int | float | bool | None
"""A value an ``enum_values`` list may hold."""

_Length: TypeAlias = Annotated[int, Field(ge=0)]

Bound: TypeAlias = int | float | str
"""A ``min_value`` or ``max_value``: a number, or for a DATETIME column a date written in the column's pattern."""

ALLOWED_VALUE_FIELDS: tuple[str, ...] = ("enum_values", "min_value", "max_value", "min_str_length", "max_str_length")
"""The fields that hold a column's allowed values, which generation's schema checks records against."""

_TEXT = frozenset({ValueType.TEXT, ValueType.EMPTY})
_TEXT_OR_INTEGER = frozenset({ValueType.TEXT, ValueType.INTEGER, ValueType.EMPTY})
_TEXT_OR_DATETIME = frozenset({ValueType.TEXT, ValueType.DATETIME, ValueType.EMPTY})

ENTITY_VALUE_TYPES: Mapping[EntityType, frozenset[ValueType]] = {
    EntityType.FIRST_NAME: _TEXT,
    EntityType.MIDDLE_NAME: _TEXT,
    EntityType.LAST_NAME: _TEXT,
    EntityType.FULL_NAME: _TEXT,
    EntityType.EMAIL: _TEXT,
    EntityType.PHONE_NUMBER: _TEXT,
    EntityType.DATE_OF_BIRTH: _TEXT_OR_DATETIME,
    EntityType.STREET_ADDRESS: _TEXT,
    EntityType.NATIONAL_ID: _TEXT,
    EntityType.CREDIT_DEBIT_CARD: _TEXT,
    EntityType.API_KEY: _TEXT,
    EntityType.IPV4: _TEXT,
    EntityType.IPV6: _TEXT,
    EntityType.UNIQUE_IDENTIFIER: _TEXT_OR_INTEGER,
    EntityType.FREE_TEXT: _TEXT,
    EntityType.GENDER: _TEXT_OR_INTEGER,
    EntityType.ETHNIC_BACKGROUND: _TEXT_OR_INTEGER,
    EntityType.CITY: _TEXT,
    EntityType.STATE: _TEXT,
    EntityType.ZIPCODE: _TEXT,
    EntityType.COUNTRY: _TEXT,
    EntityType.ORGANIZATION: _TEXT,
    EntityType.OTHER: frozenset(ValueType),
}
"""The value types each entity type allows.

A phone number, national ID, card number or ZIP code is a code, not a quantity, so it is TEXT
even when every value is digits. An ID may be INTEGER, and gender and ethnic background may be
coded as integers. A column whose value type was read from a CSV's text and left ``auto``
becomes TEXT when its entity type needs it (see ``data_processing.column_settings``).
"""


class ColumnSettings(NSSBaseModel):
    """One column's settings in ``data.columns``. Every field defaults to ``auto``, which NSS infers."""

    value_type: AutoStrL | ValueType = Field(
        default=AUTO_STR,
        description=(
            "How the column's values are stored: text, integer, decimal, datetime or empty. auto detects it "
            "from the values: for example, a ZIP code with a leading zero, such as 02139, stays text. Set "
            "text to keep a column of digits, such as a code, from being read as a number."
        ),
    )
    entity_type: AutoStrL | EntityType = Field(
        default=AUTO_STR,
        description=(
            "What the column means, such as full_name, unique_identifier, gender or free_text; other when no "
            "known meaning applies. auto lets rule-based and LLM classification decide. Setting it skips LLM "
            "classification for this column, but its values can still reach the LLM, such as when the LLM "
            "proposes the pattern of a replaced column or PII replacement maps them to sampler values; set "
            "column_classification.use_llm: false to start no LLM."
        ),
    )
    pattern: AutoStrL | str | None = Field(
        default=AUTO_STR,
        description=(
            "How values are written, in a syntax that follows the column: a strftime format for a datetime "
            "column, such as '%d/%m/%Y'; a Unicode (LDML) number pattern for an integer or decimal column, such "
            "as '$#,##0.00'; a name template for a name column, such as '{Last}, {First}'; or a character mask "
            "for an ID, such as 'PT-######'. null means no pattern. auto detects dates and numbers from the "
            "values and lets classification propose the rest."
        ),
    )
    categorical: AutoBoolParam = Field(
        default=AUTO_STR,
        description=(
            "Whether generation and evaluation treat the values as labels: generation allows only the values "
            "in enum_values, and evaluation compares each value's share. A categorical column takes no "
            "bounds, such as min_value. A replaced column is never categorical. auto decides from the "
            "entity type and the counts of distinct values, and never makes the time-series timestamp "
            "column categorical."
        ),
    )
    replace: AutoBoolParam = Field(
        default=AUTO_STR,
        description=(
            "Whether PII replacement replaces the column, or rewrites the PII in a free_text column. auto "
            "follows the entity type: names and contact details are replaced; gender, city, state and other "
            "context columns are kept. For unique_identifier and free_text, LLM classification decides whether "
            "the column's values may contain personal information, and only those are replaced; without the LLM, "
            "all are. "
            "replace_pii: null skips replacement and leaves this field as written."
        ),
    )
    evaluate_quality: AutoBoolParam = Field(
        default=AUTO_STR,
        description=(
            "Whether the quality metrics score the column. auto scores categorical, number and free_text "
            "columns, and skips IDs, names, other short text and dates. true on a datetime column that isn't "
            "categorical is an error: no quality metric scores those columns yet. Changes in #867."
        ),
    )
    depends_on: AutoStrL | list[str] = Field(
        default=AUTO_STR,
        description=(
            "Columns whose values a replaced value must fit, listed on the replaced column: for example, "
            "full_name: {depends_on: [sex]} draws names that match each row's sex, and email: {depends_on: "
            "[full_name]} builds the email from the new name. auto lets LLM classification choose."
        ),
    )
    sampler_values: AutoStrL | dict[str, list[str]] = Field(
        default=AUTO_STR,
        description=(
            "On a column other columns depend on, such as sex or race: the PII sampler's values each dataset "
            "value stands for, such as {F: [female], M: [male]}. Matching ignores case. A dataset value without "
            "an entry is looked up in the sampler as it is. A run adds the common spellings it maps to the "
            "entries set here; auto also asks the LLM for the rest. An integer gender or ethnic_background "
            'column must set it when PII replacement is on, with the codes quoted, such as {"0": [male], "1": '
            '[female]}.'
        ),
    )
    enum_values: AutoStrL | list[JsonScalar] | None = Field(
        default=AUTO_STR,
        description=(
            "Every value generation may write in a categorical column, such as [1, 2, 3, 4, 5] for a rating. "
            "Setting it makes the column categorical, so it is an error with a bound such as min_value; it is "
            "an error on a replaced column, because the values would be real data. null allows any value. "
            "auto lists the values in the training data."
        ),
    )
    min_value: AutoStrL | Bound | None = Field(
        default=AUTO_STR,
        description=(
            "Smallest value generation may write in an integer, decimal or datetime column that isn't "
            "categorical; a date is written in the column's pattern. For the time-series timestamp column, "
            "generation starts here. null means no bound. auto takes the smallest training value, or none for "
            "a categorical column."
        ),
    )
    max_value: AutoStrL | Bound | None = Field(
        default=AUTO_STR,
        description=(
            "Largest value generation may write in an integer, decimal or datetime column that isn't "
            "categorical; a date is written in the column's pattern. For the time-series timestamp column, "
            "generation stops here. null means no bound. auto takes the largest training value, or none for a "
            "categorical column."
        ),
    )
    min_str_length: AutoStrL | _Length | None = Field(
        default=AUTO_STR,
        description=(
            "Shortest text generation may write in a text column that isn't categorical. null means no bound. "
            "auto takes two thirds of the shortest training value's length, or none for a categorical column."
        ),
    )
    max_str_length: AutoStrL | _Length | None = Field(
        default=AUTO_STR,
        description=(
            "Longest text generation may write in a text column that isn't categorical. null means no bound. "
            "auto takes one and a half times the longest training value's length, or none for a categorical "
            "column."
        ),
    )

    @field_validator("min_value", "max_value", mode="before")
    @classmethod
    def _dates_as_text(cls, value: object) -> object:
        """Keep a YAML date such as ``2024-01-31``, which YAML reads as a date, as ISO text; reject booleans."""
        if isinstance(value, bool):
            raise ParameterError("min_value and max_value must be numbers or dates, not true or false")
        if isinstance(value, datetime.date | datetime.datetime):
            return value.isoformat()
        return value

    @field_validator("pattern")
    @classmethod
    def _nonempty_pattern(cls, value: str | None) -> str | None:
        if value is not None and value != AUTO_STR and not value.strip():
            raise ParameterError("pattern must be non-empty; use null for no pattern")
        return value

    @field_validator("sampler_values")
    @classmethod
    def _validate_sampler_values(cls, value: str | dict[str, list[str]]) -> str | dict[str, list[str]]:
        """Reject blank or duplicate values, which ignoring case would otherwise merge silently."""
        if isinstance(value, dict):
            check_sampler_values(value, "sampler_values")
        return value

    @model_validator(mode="after")
    def _reject_banned_combinations(self) -> Self:
        """Reject combinations of fields set here that can never hold, such as a replaced categorical column."""
        for combination in banned_combinations(self):
            raise ParameterError(combination.message)
        if _both_set(self.min_str_length, self.max_str_length) and cast(int, self.min_str_length) > cast(
            int, self.max_str_length
        ):
            raise ParameterError("min_str_length is larger than max_str_length")
        if (
            _both_set(self.min_value, self.max_value)
            and isinstance(self.min_value, int | float)
            and isinstance(self.max_value, int | float)
            and self.min_value > self.max_value
        ):
            raise ParameterError("min_value is larger than max_value")
        return self

    def user_set(self) -> frozenset[str]:
        """Return the names of the fields that hold a value instead of ``auto``."""
        return frozenset(name for name in SETTING_FIELDS if getattr(self, name) != AUTO_STR)

    def may_start_llm(self, *, replacing: bool) -> bool:
        """Return whether resolving this column may start the LLM, when ``column_classification.use_llm`` is true.

        Follows ``pii_replacer.planning.resolve_columns`` from the settings alone, without the data. LLM
        classification decides an ``auto`` ``entity_type``. For a replaced column, the LLM proposes an
        ``auto`` ``pattern`` of a TEXT column whose entity type takes one, and, with PII replacement on
        (``replacing``), selects an ``auto`` ``depends_on``. With PII replacement on, value mapping fills
        an ``auto`` ``sampler_values`` of a column whose entity type can condition others. Where the
        answer depends on the data, such as a ``value_type`` left ``auto``, this says yes.
        """
        if self.entity_type == AUTO_STR:
            return True
        entity_type = EntityType(self.entity_type)
        entity = ENTITY_BY_TYPE[entity_type]
        replaced = self.replace is True or (self.replace == AUTO_STR and is_columns_to_replace_type(entity_type))
        if (
            replaced
            and self.pattern == AUTO_STR
            and entity.pattern_syntax is not None
            and self.value_type in (AUTO_STR, ValueType.TEXT)
        ):
            return True
        if not replacing:
            return False
        return (replaced and self.depends_on == AUTO_STR) or (self.sampler_values == AUTO_STR and entity.can_condition)


SETTING_FIELDS: tuple[str, ...] = tuple(ColumnSettings.model_fields)
"""Every field of ``ColumnSettings``, in the order ``column_settings.yaml`` writes them."""


def _both_set(first: object, second: object) -> bool:
    return first not in (AUTO_STR, None) and second not in (AUTO_STR, None)


@dataclass(frozen=True, slots=True)
class BannedCombination:
    """One rule of settings that can't hold together, such as ``categorical: true`` on a replaced column."""

    fields: tuple[str, ...]
    """The ``ColumnSettings`` fields the rule reads; it is checked only when none of them is ``auto``."""

    applies: Callable[[ColumnSettings], bool]
    """Whether settings whose ``fields`` are all set break the rule."""

    explain: Callable[[ColumnSettings], str]
    """Why such settings are rejected, naming the values."""


@dataclass(frozen=True, slots=True)
class BrokenCombination:
    """A ``BannedCombination`` one column's settings break."""

    rule: BannedCombination
    message: str


_BOUND_FIELDS = ("min_value", "max_value", "min_str_length", "max_str_length")


def _set_bounds(settings: ColumnSettings) -> str:
    """Return the bounds ``settings`` hold, joined for a message, such as ``min_value and max_value``."""
    return " and ".join(name for name in _BOUND_FIELDS if getattr(settings, name) is not None)


def _entity_action(settings: ColumnSettings) -> EntityAction:
    return ENTITY_BY_TYPE[cast(EntityType, settings.entity_type)].action


BANNED_COMBINATIONS: tuple[BannedCombination, ...] = (
    BannedCombination(
        fields=("categorical", "replace"),
        applies=lambda s: s.categorical is True and s.replace is True,
        explain=lambda s: (
            "categorical: true on a replaced column; its values are all fake, so generation has no labels to keep. "
            "Remove categorical: true, or set replace: false"
        ),
    ),
    BannedCombination(
        fields=("evaluate_quality", "value_type", "categorical"),
        applies=lambda s: s.evaluate_quality is True and s.value_type == ValueType.DATETIME and s.categorical is False,
        explain=lambda s: (
            "evaluate_quality: true on a datetime column that isn't categorical; Safe Synthesizer doesn't score "
            "these columns yet (date metrics are planned, SDGR-150). Remove evaluate_quality: true"
        ),
    ),
    BannedCombination(
        fields=("enum_values", "replace"),
        applies=lambda s: isinstance(s.enum_values, list) and s.replace is True,
        explain=lambda s: (
            "enum_values on a replaced column; the values would be real data in the generation schema. "
            "Remove enum_values, or set replace: false"
        ),
    ),
    BannedCombination(
        fields=("enum_values", "categorical"),
        applies=lambda s: isinstance(s.enum_values, list) and s.categorical is False,
        explain=lambda s: "enum_values on a column with categorical: false; enum_values makes a column categorical",
    ),
    BannedCombination(
        fields=("entity_type", "value_type"),
        applies=lambda s: ValueType(cast(str, s.value_type)) not in ENTITY_VALUE_TYPES[cast(EntityType, s.entity_type)],
        explain=lambda s: (
            f"entity_type {cast(EntityType, s.entity_type).value!r} on a column with value_type {cast(str, s.value_type)}; "
            f"{cast(EntityType, s.entity_type).value} allows value types "
            + ", ".join(sorted(v.value for v in ENTITY_VALUE_TYPES[cast(EntityType, s.entity_type)]))
        ),
    ),
    BannedCombination(
        fields=("replace", "entity_type"),
        applies=lambda s: s.replace is True and _entity_action(s) is EntityAction.IDENTIFY_ONLY,
        explain=lambda s: (
            f"replace: true on a column with entity_type {cast(EntityType, s.entity_type).value!r}, which PII "
            "replacement can't generate values for. Set entity_type to what the column holds, such as "
            "unique_identifier, or remove replace: true"
        ),
    ),
    BannedCombination(
        fields=("pattern", "entity_type", "value_type"),
        applies=lambda s: (
            s.value_type == ValueType.TEXT
            and isinstance(s.pattern, str)
            and ENTITY_BY_TYPE[cast(EntityType, s.entity_type)].pattern_syntax is None
        ),
        explain=lambda s: (
            f"pattern {s.pattern!r} on a text column with entity_type {cast(EntityType, s.entity_type).value!r}, "
            "which takes no pattern. Set an entity_type that does, such as unique_identifier for an ID mask, "
            "or remove pattern"
        ),
    ),
    BannedCombination(
        fields=("pattern", "value_type"),
        applies=lambda s: s.value_type == ValueType.DATETIME and s.pattern is None,
        explain=lambda s: (
            "pattern: null on a datetime column; training writes each date with the column's pattern. "
            "Set the pattern, such as '%Y-%m-%d', or leave it auto"
        ),
    ),
    BannedCombination(
        fields=("depends_on", "entity_type"),
        applies=lambda s: bool(s.depends_on) and not ALLOWED_DEPENDS_ON.get(cast(EntityType, s.entity_type)),
        explain=lambda s: (
            f"depends_on on a column with entity_type {cast(EntityType, s.entity_type).value!r}, which can't "
            "depend on other columns"
        ),
    ),
    BannedCombination(
        fields=("sampler_values", "entity_type"),
        applies=lambda s: bool(s.sampler_values) and not ENTITY_BY_TYPE[cast(EntityType, s.entity_type)].can_condition,
        explain=lambda s: (
            f"sampler_values on a column with entity_type {cast(EntityType, s.entity_type).value!r}, which no "
            "column can depend on"
        ),
    ),
    BannedCombination(
        fields=("min_value", "max_value", "value_type"),
        applies=lambda s: (
            (s.min_value is not None or s.max_value is not None)
            and s.value_type not in (ValueType.INTEGER, ValueType.DECIMAL, ValueType.DATETIME)
        ),
        explain=lambda s: (
            f"min_value or max_value on a column with value_type {cast(str, s.value_type)}; they bound integer, decimal and "
            "datetime columns. Set value_type, or use min_str_length and max_str_length for text"
        ),
    ),
    BannedCombination(
        fields=("min_str_length", "max_str_length", "value_type"),
        applies=lambda s: (
            (s.min_str_length is not None or s.max_str_length is not None) and s.value_type != ValueType.TEXT
        ),
        explain=lambda s: (
            f"min_str_length or max_str_length on a column with value_type {cast(str, s.value_type)}; they bound text"
        ),
    ),
    BannedCombination(
        fields=("enum_values", *_BOUND_FIELDS),
        applies=lambda s: isinstance(s.enum_values, list) and bool(_set_bounds(s)),
        explain=lambda s: (
            f"{_set_bounds(s)} on a column with enum_values; enum_values makes the column categorical, and a "
            "categorical column takes no bounds. Remove the bound, or remove enum_values and set categorical: false"
        ),
    ),
    BannedCombination(
        fields=("categorical", *_BOUND_FIELDS),
        applies=lambda s: s.categorical is True and bool(_set_bounds(s)),
        explain=lambda s: (
            f"{_set_bounds(s)} on a categorical column; a categorical column takes no bounds, only the values in "
            "enum_values. Remove the bound, or set categorical: false"
        ),
    ),
)
"""Combinations of column settings that can't hold together.

Each rule is checked once every field it reads holds a value. A combination the user sets in
``data.columns`` is a configuration error. One the automatic steps produce from a field the user
left ``auto`` is handled where it is decided; see ``data_processing.column_settings``.
"""


def banned_combinations(settings: ColumnSettings) -> list[BrokenCombination]:
    """Return the rules in ``BANNED_COMBINATIONS`` that ``settings`` break, skipping rules that read an ``auto`` field.

    The bound rules read a pair of bounds; they run when either bound is set, treating the other as ``null``.
    """
    broken: list[BrokenCombination] = []
    for rule in BANNED_COMBINATIONS:
        required = [name for name in rule.fields if name not in _BOUND_FIELDS]
        bounds = [name for name in rule.fields if name in _BOUND_FIELDS]
        if any(getattr(settings, name) == AUTO_STR for name in required):
            continue
        if bounds and all(getattr(settings, name) == AUTO_STR for name in bounds):
            continue
        view = settings.model_copy(update={name: None for name in bounds if getattr(settings, name) == AUTO_STR})
        if rule.applies(view):
            broken.append(BrokenCombination(rule=rule, message=rule.explain(view)))
    return broken


def load_column_settings_file(path: Path) -> dict[str, object]:
    """Return the ``data.columns`` mapping in a YAML file, keyed by column name, rejecting unknown fields.

    Raises:
        ParameterError: If the file can't be read, isn't YAML, isn't a mapping of column names to
            settings, or a setting has a field ``ColumnSettings`` lacks.
    """
    try:
        raw = yaml.safe_load(path.read_text())
    except OSError as exc:
        raise ParameterError(f"data.columns names the file {str(path)!r}, which could not be read: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ParameterError(f"Invalid YAML in the column settings file {str(path)!r}: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ParameterError(f"The column settings file {str(path)!r} must map column names to settings")
    try:
        return normalize_column_settings(cast(Mapping[object, object], raw))
    except ParameterError as exc:
        raise ParameterError(f"Invalid column settings file {str(path)!r}: {exc}") from exc


def merge_column_settings(
    current: Mapping[str, ColumnSettings], update: Mapping[str, ColumnSettings]
) -> dict[str, ColumnSettings]:
    """Return ``current`` with each column ``update`` names changed field by field.

    A field set in ``update`` replaces that field of the column; the column's other fields, and the
    columns ``update`` doesn't name, keep their settings in ``current``. When ``update`` changes a
    column's ``value_type`` or ``pattern``, the fields written in the old type go back to ``auto``,
    unless ``update`` sets them too, so they are inferred again: the allowed values
    (``ALLOWED_VALUE_FIELDS``), and the ``pattern`` when the value type changed. The column's
    entity type and flags are kept.

    Raises:
        ParameterError: If a merged column's settings are a banned combination.
    """
    merged = dict(current)
    for name, settings in update.items():
        base = current.get(name)
        values = base.model_dump(exclude_unset=True) if base is not None else {}
        given = settings.model_dump(exclude_unset=True)
        if base is not None:
            stale = (
                ("pattern", *ALLOWED_VALUE_FIELDS)
                if _changes(base, given, "value_type")
                else ALLOWED_VALUE_FIELDS
                if _changes(base, given, "pattern")
                else ()
            )
            values.update({field: AUTO_STR for field in stale if field not in given})
        merged[name] = ColumnSettings.model_validate({**values, **given})
    return merged


def _changes(base: ColumnSettings, given: Mapping[str, object], field: str) -> bool:
    """Return whether ``given`` sets ``field`` to something other than ``base`` holds."""
    return field in given and given[field] != getattr(base, field)


def normalize_column_settings(raw: Mapping[object, object]) -> dict[str, object]:
    """Return ``raw`` keyed by text column names, an empty entry as ``{}``, rejecting unknown fields.

    YAML reads a column named ``1`` as a number; it names the column ``"1"``.
    """
    columns: dict[str, object] = {}
    for name, settings in raw.items():
        if settings is None:
            settings = {}
        if isinstance(settings, Mapping):
            settings = normalize_unknown_fields(ColumnSettings, cast(Mapping[str, object], settings), "reject")
        elif not isinstance(settings, ColumnSettings):
            raise ParameterError(f"data.columns.{name}: settings must be a mapping of fields, got {settings!r}")
        columns[str(name)] = settings
    return columns
