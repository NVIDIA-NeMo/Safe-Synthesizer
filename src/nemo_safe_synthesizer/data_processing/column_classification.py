# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rule-based classification: each column's entity type, from rules on its name, values and profile.

Every run classifies every column whose ``entity_type`` the user left ``auto``, whether PII
replacement is on or off. The rules need no LLM, no GLiNER and no ``replace_pii`` settings, so
this module imports neither. LLM classification, when it runs, revises the answers (see
``pii_replacer.planning.resolver.resolve_columns``), and ``finalize_profile`` and
``column_settings.resolve_column_settings`` read them.

The rules favor precision: a rule fires only on clear evidence, and a column no rule is sure of
is ``other``, for LLM classification or the user to decide. The first rule that matches wins:

1. JSON columns (``ColumnProfile.holds_json``: every value is a JSON array or object), EMPTY
   and DECIMAL columns, and columns of times of day, such as a ``birth_time`` of ``08:30``, are
   ``other`` whatever their names (``settled_by_rules``). Any other DATETIME column is
   ``date_of_birth`` when its name says so, such as ``dob`` or ``birth_date``, with its pattern
   as the format, and ``other`` otherwise.
2. Value shapes, from the values alone: at least 90% of a sample of distinct values is an email
   address, an IPv4 or IPv6 address (TEXT columns), or a card number that passes the Luhn check
   (TEXT or INTEGER). A TEXT column of UUIDs or MAC addresses whose values pick out few rows
   (see IDs below) is ``unique_identifier``.
3. Column names (``NAME_RULES``): a name such as ``first_name``, ``street_address``, ``city`` or
   ``gender`` gives that entity type, when the value type allows it. Where values could be
   another kind of number, the values must also have the shape: a ``phone`` column holds phone
   numbers, and an ``ssn`` column 9-digit numbers such as ``123-45-6789`` or ``123 45 6789``. An
   INTEGER column named like a ZIP code needs values of 3 to 5 digits, and one named like a
   national or tax ID values of 9 digits. A column named just ``name`` is ``full_name`` only when
   its values look like people's names and are mostly distinct.
4. IDs: a TEXT or INTEGER column named like an ID, such as ``patient_id``, ``mrn``,
   ``order_number`` or ``patientunitstayid``, is ``unique_identifier`` when its values pick out
   few rows: at least half the non-empty values are distinct, or, in grouped data, each value
   belongs to one group, as a patient's ID repeats across their records. A row counter, such as
   ``Unnamed: 0``, is never an ID.
5. Free text: any other TEXT column whose values average at least 1 space and that doesn't have
   few distinct values (``few_distinct_values``), such as notes, reviews, or names and addresses
   in columns whose names the rules don't know. A label column with a few long values, such as
   survey answers like ``Moderate exercise 3 times a week``, has few distinct values, so it stays
   ``other``, and so do codes, times and numbers stored as text, such as ``AB-1042`` or
   ``11:25:00``, which have no spaces.
6. Otherwise ``other``.

``column_mask`` reads the character mask a column's values share, such as ``CUST-10[01]###``.
``column_settings.resolve_column_settings`` gives it to every TEXT column whose entity type, from
the rules, LLM classification or the user, is one of ``MASK_ENTITY_TYPES``, so its replacements
keep the column's format.

Column names are read as lowercase words, split at separators and camelCase, so ``patientID``
is the words ``patient`` and ``id``, and ``name`` below means those words joined by ``_``.

Example:
    df, profile = read_columns(text, from_text=True)
    classify_columns(df, profile)["email"].entity_type  # EntityType.EMAIL
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

from ..config.columns import ValueType
from ..config.replace_pii import (
    ENTITIES,
    MIN_PATTERN_COVERAGE,
    EntityType,
    PatternSyntax,
    validate_pattern_eligibility,
)
from .character_masks import infer_character_mask, mask_capacity_shortfall, mask_coverage
from .dataset_profile import ColumnProfile, DatasetProfile, few_distinct_values
from .value_shapes import is_ipv4, is_ipv6, is_luhn_valid

__all__ = [
    "FREE_TEXT_MIN_MEAN_SPACES",
    "MASK_ENTITY_TYPES",
    "column_mask",
    "NAME_RULES",
    "ColumnClassification",
    "RuleClassification",
    "NameRule",
    "classify_columns",
    "row_counter_columns",
    "settled_by_rules",
]

FREE_TEXT_MIN_MEAN_SPACES = 1
"""Average spaces per value a free-text column needs, so codes, times and numbers stored as text aren't free text."""

ID_MIN_DISTINCT_SHARE = 0.5
"""Share of an ungrouped ID column's non-empty values that must be distinct."""

SHAPE_SAMPLE_SIZE = 1000
"""Distinct values the shape rules check, and the most a character mask is read from."""

MASK_ENTITY_TYPES = frozenset(
    entity.entity_type for entity in ENTITIES if entity.pattern_syntax is PatternSyntax.CHARACTER_MASK
)
"""Entity types whose TEXT columns get a character mask read from their values (``column_mask``): those
whose patterns are character masks, such as IDs, API keys, card and phone numbers."""

SHAPE_MIN_SHARE = 0.9
"""Share of the sampled values that must have a shape for the column to get its entity type."""

ID_NAME_WORDS = frozenset({"code", "csn", "guid", "id", "identifier", "key", "mrn", "ref", "uuid"})
"""Words in a column name that make it an ID, when its values also pick out few rows."""

LAST_ID_NAME_WORDS = frozenset({"nbr", "number"})
"""Words that make a column name an ID only as its last word: ``order_number``, not ``number_of_followers``."""

NOT_ID_WORDS = frozenset(
    {
        "afraid", "android", "avoid", "braid", "candid", "covid", "druid", "fluid", "frigid", "horrid",
        "humid", "hybrid", "insipid", "intrepid", "invalid", "liquid", "livid", "lucid", "morbid", "orchid",
        "postpaid", "prepaid", "pyramid", "rabid", "rapid", "rigid", "solid", "splendid", "squid", "stupid",
        "tepid", "timid", "torrid", "unpaid", "valid", "vivid",
    }
)  # fmt: skip
"""Words that end in ``id`` but don't name an ID, unlike run-together names such as ``customerid``."""

ORGANIZATION_WORDS = frozenset(
    {
        "associates", "bank", "center", "centre", "clinic", "co", "company", "corp", "corporation",
        "foundation", "group", "hospital", "inc", "institute", "llc", "ltd", "partners", "services",
        "store", "university",
    }
)  # fmt: skip
"""Words that make a value an organization's name rather than a person's."""

BIRTH_NAME_WORDS = frozenset({"birth", "birthdate", "birthday", "dob"})
"""Words in a DATETIME column's name that make it a date of birth."""

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
_CARD_RE = re.compile(r"(?:\d[ -]?){12,18}\d")
_NON_DIGIT_RE = re.compile(r"\D")
_MAC_RE = re.compile(r"[0-9A-Fa-f]{2}(?:[:-][0-9A-Fa-f]{2}){5}")
_PERSON_NAME_RE = re.compile(r"[A-Z][A-Za-z'.\-]*(?: [A-Z][A-Za-z'.\-]*){1,3}")
_UUID_RE = re.compile(r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}")
_PHONE_RE = re.compile(r"\+?[\d\s\-.()]+")
_SSN_RE = re.compile(r"\d{3}([-. ]?)\d{2}\1\d{4}")
_API_KEY_RE = re.compile(r"[A-Za-z0-9_\-]{20,}")
_API_KEY_PREFIXES = (
    "sk-",
    "pk-",
    "rk-",
    "ak-",
    "ghp_",
    "gho_",
    "github_pat_",
    "xoxb-",
    "xoxp-",
    "AKIA",
    "ASIA",
    "AIza",
)
_NAME_SPLIT_RE = re.compile(r"[^a-z0-9]+")


class ColumnClassification(BaseModel):
    """One column's entity type, from rule-based or LLM classification, and its format when the type takes one.

    ``entity_type`` is None only in LLM classification's answer for a column it found no entity in.
    Changes in #866.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    column_name: str
    entity_type: EntityType | None
    pattern: str | None = None

    @model_validator(mode="after")
    def _validate_pattern_eligibility(self) -> Self:
        validate_pattern_eligibility(self.entity_type, self.pattern)
        return self


class RuleClassification(ColumnClassification):
    """One column's answer from rule-based classification, whose entity type is always set: ``other`` if no rule matched.

    Changes in #866.
    """

    entity_type: EntityType


def classify_columns(
    df: pd.DataFrame,
    profile: DatasetProfile,
    *,
    group_column: str | None = None,
    columns: Collection[str] | None = None,
) -> dict[str, RuleClassification]:
    """Return each column's entity type from the rules in this module's docstring.

    Args:
        df: The data, in the value types ``profile`` gives it.
        profile: The profile value type detection made of ``df``; its counts are read when present.
        group_column: ``data.group_training_examples_by``, if set. An ID's values may then repeat
            within a group, but not across groups.
        columns: The columns to classify; every column of ``profile`` when None.

    Returns:
        One classification per classified column, by column name, in profile order. Every entity
        type is set; ``other`` means no rule matched.
    """
    wanted = None if columns is None else set(columns)
    group = group_column if group_column is not None and group_column in df.columns else None
    counters = row_counter_columns(df, group_column=group)
    result: dict[str, RuleClassification] = {}
    for column in profile.columns:
        if (wanted is not None and column.name not in wanted) or column.name not in df.columns:
            continue
        entity_type, pattern = _classify(df, column, group=group, is_row_counter=column.name in counters)
        result[column.name] = RuleClassification(column_name=column.name, entity_type=entity_type, pattern=pattern)
    return result


def _classify(
    df: pd.DataFrame, column: ColumnProfile, *, group: str | None, is_row_counter: bool
) -> tuple[EntityType, str | None]:
    value_type = column.value_type
    ordered = _name_words(column.name)
    words, name = frozenset(ordered), "_".join(ordered)
    if settled_by_rules(column):
        return EntityType.OTHER, None
    if value_type == ValueType.DATETIME:
        if words & BIRTH_NAME_WORDS:
            return EntityType.DATE_OF_BIRTH, column.pattern
        return EntityType.OTHER, None
    values = df[column.name]
    sample = _sample(values)
    if shape := _shape(sample, value_type):
        return shape, None
    if (
        value_type == ValueType.TEXT
        and (_share(sample, _is_uuid) or _share(sample, _is_mac_address))
        and _picks_out_few_rows(df, column, group=group)
    ):
        return EntityType.UNIQUE_IDENTIFIER, None
    for rule in NAME_RULES:
        if value_type in rule.value_types and rule.matches_name(name, words):
            shapes = (rule.shape, rule.integer_shape if value_type == ValueType.INTEGER else None)
            if all(shape is None or _share(sample, shape) for shape in shapes) and (
                not rule.mostly_distinct or _picks_out_few_rows(df, column, group=None)
            ):
                return rule.entity_type, None
    if _has_id_name(ordered) and not is_row_counter and _picks_out_few_rows(df, column, group=group):
        return EntityType.UNIQUE_IDENTIFIER, None
    if value_type == ValueType.TEXT and _is_free_text(column):
        return EntityType.FREE_TEXT, None
    return EntityType.OTHER, None


def settled_by_rules(column: ColumnProfile) -> bool:
    """Return whether the rules make a column ``other`` whatever its name, from its profile alone.

    That is a JSON column (``ColumnProfile.holds_json``), which is never free text, an EMPTY
    column, which has no values to read, a DECIMAL column, which only ``other`` allows, and a
    column of times of day (``ColumnProfile.is_time_only``), which is never a date of birth.
    """
    return column.holds_json or column.value_type in (ValueType.EMPTY, ValueType.DECIMAL) or column.is_time_only()


def column_mask(values: pd.Series) -> str | None:
    """Return the character mask a TEXT column's values share, or None when no mask fits them.

    The mask is read (``infer_character_mask``) from a fixed random sample of the distinct values,
    so values sorted by ID don't all share a prefix the rest of the column lacks. It must match at
    least ``MIN_PATTERN_COVERAGE`` of the non-empty values and be able to print more values than
    the column has distinct non-blank values, so each gets its own replacement, even when rows
    repeat. A column of UUIDs gets none, since replacement writes a random UUID for each.

    Example:
        ``column_mask(pd.Series(["CUST-100000", "CUST-100007", ...]))`` is ``"CUST-10[01]###"``
        for 200 such IDs.
    """
    present = values.dropna().astype(str)
    if _share(_sample(values), _is_uuid):
        return None  # replacement already writes a random UUID for each
    # Blank values are left unreplaced, so plan validation doesn't count them against the pattern.
    text = present[present.str.strip() != ""]
    if text.empty:
        return None
    distinct = pd.Series(pd.unique(text))
    sample = distinct.sample(n=min(len(distinct), SHAPE_SAMPLE_SIZE), random_state=0).tolist()
    mask = infer_character_mask(sample)
    if mask is None:
        return None
    coverage = mask_coverage(mask, text)
    if coverage is None or coverage < MIN_PATTERN_COVERAGE or mask_capacity_shortfall(mask, text) is not None:
        return None
    return mask


def _has_id_name(words: tuple[str, ...]) -> bool:
    """Return whether a column name says ID.

    It does with a word such as ``id`` or ``mrn``, a last word such as ``number`` in ``order_number``,
    or a run-together word such as ``uniquepid``.
    """
    return (
        bool(ID_NAME_WORDS.intersection(words))
        or bool(words and words[-1] in LAST_ID_NAME_WORDS)
        or any(len(word) >= 5 and word.endswith("id") and word not in NOT_ID_WORDS for word in words)
    )


def _is_free_text(column: ColumnProfile) -> bool:
    """Return whether a TEXT column no earlier rule labeled is free text; see rule 5 in this module's docstring.

    A column without counts, as in a profile rebuilt from a saved run, is never free text here.
    """
    stats = column.stats
    return stats is not None and stats.mean_spaces >= FREE_TEXT_MIN_MEAN_SPACES and not few_distinct_values(column)


def _name_words(name: str) -> tuple[str, ...]:
    """Return a column name's lowercase words, split at separators and camelCase: ``patientID`` is patient, id."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    spaced = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", spaced)
    return tuple(word for word in _NAME_SPLIT_RE.split(spaced.lower()) if word)


def _sample(values: pd.Series) -> list[str]:
    """Return up to ``SHAPE_SAMPLE_SIZE`` distinct non-empty values as stripped text, in order of appearance."""
    distinct = pd.unique(values.dropna().astype(str).str.strip())
    return [value for value in distinct[:SHAPE_SAMPLE_SIZE] if value]


def _shape(sample: list[str], value_type: ValueType) -> EntityType | None:
    """Return the entity type whose shape at least ``SHAPE_MIN_SHARE`` of the sampled values have, or None."""
    for entity_type, matches in _SHAPES.get(value_type, ()):
        if _share(sample, matches):
            return entity_type
    return None


def _share(sample: list[str], matches: Callable[[str], bool]) -> bool:
    """Return whether at least ``SHAPE_MIN_SHARE`` of the sampled values have the shape ``matches`` checks."""
    return bool(sample) and sum(1 for value in sample if matches(value)) >= SHAPE_MIN_SHARE * len(sample)


def _is_email(value: str) -> bool:
    return _EMAIL_RE.fullmatch(value) is not None


def _is_card_number(value: str) -> bool:
    """Return whether ``value`` is 13 to 19 digits, optionally grouped by spaces or dashes, that pass the Luhn check."""
    if _CARD_RE.fullmatch(value) is None:
        return False
    digits = _NON_DIGIT_RE.sub("", value)
    return 13 <= len(digits) <= 19 and is_luhn_valid(digits)


def _is_uuid(value: str) -> bool:
    return _UUID_RE.fullmatch(value) is not None


def _is_mac_address(value: str) -> bool:
    """Return whether ``value`` is six pairs of hex digits joined by colons or dashes, such as ``00:1B:44:11:3A:B7``."""
    return _MAC_RE.fullmatch(value) is not None


def _is_person_name(value: str) -> bool:
    """Return whether ``value`` is 2 to 4 capitalized words of letters, such as ``Ann Lee``, and no organization word."""
    if _PERSON_NAME_RE.fullmatch(value) is None:
        return False
    return not any(word.strip(".").lower() in ORGANIZATION_WORDS for word in value.split())


def _is_phone_number(value: str) -> bool:
    """Return whether ``value`` is 7 to 15 digits, optionally with ``+``, spaces, dashes, dots or parentheses."""
    if _PHONE_RE.fullmatch(value) is None:
        return False
    return 7 <= len(_NON_DIGIT_RE.sub("", value)) <= 15


def _is_ssn(value: str) -> bool:
    """Return whether ``value`` is 9 digits, as ``123456789`` or split 3-2-4 by one of ``-``, space or ``.``."""
    return _SSN_RE.fullmatch(value) is not None


def _is_nine_digits(value: str) -> bool:
    """Return whether ``value`` is 9 digits, as a national or tax ID stored as a number is."""
    return len(value) == 9 and value.isdigit()


def _is_zip_digits(value: str) -> bool:
    """Return whether ``value`` is 3 to 5 digits, as a ZIP code stored as a number, its leading zeros lost, is."""
    return 3 <= len(value) <= 5 and value.isdigit()


def _is_api_key(value: str) -> bool:
    """Return whether ``value`` starts with a known key prefix, or is 20 or more letters and digits with both."""
    if value.startswith(_API_KEY_PREFIXES):
        return True
    return (
        _API_KEY_RE.fullmatch(value) is not None and any(c.isdigit() for c in value) and any(c.isalpha() for c in value)
    )


_SHAPES: dict[ValueType, tuple[tuple[EntityType, Callable[[str], bool]], ...]] = {
    ValueType.TEXT: (
        (EntityType.EMAIL, _is_email),
        (EntityType.IPV4, is_ipv4),
        (EntityType.IPV6, is_ipv6),
        (EntityType.CREDIT_DEBIT_CARD, _is_card_number),
    ),
    ValueType.INTEGER: ((EntityType.CREDIT_DEBIT_CARD, _is_card_number),),
}
"""The shapes each value type's columns are checked for, in order."""

_TEXT = frozenset({ValueType.TEXT})
_TEXT_OR_INTEGER = frozenset({ValueType.TEXT, ValueType.INTEGER})


@dataclass(frozen=True)
class NameRule:
    """A column-name rule: the column gets ``entity_type`` when its name and value type match.

    The name matches when it has a word in ``words``, equals one of ``names``, or contains one of
    ``contains``, and contains none of ``excludes``. With ``shape``, at least ``SHAPE_MIN_SHARE``
    of the sampled values must also have that shape; ``integer_shape`` applies the same test to
    INTEGER columns only, so a number column needs more than its name. With ``mostly_distinct``, at
    least half the non-empty values must be distinct, as for a column of people's names.
    """

    entity_type: EntityType
    value_types: frozenset[ValueType]
    words: frozenset[str] = frozenset()
    names: frozenset[str] = frozenset()
    contains: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()
    shape: Callable[[str], bool] | None = None
    integer_shape: Callable[[str], bool] | None = None
    mostly_distinct: bool = False

    def matches_name(self, name: str, words: frozenset[str]) -> bool:
        """Return whether a column name, as ``_``-joined lowercase words and as a set of them, matches."""
        if any(part in name for part in self.excludes):
            return False
        return bool(words & self.words) or name in self.names or any(part in name for part in self.contains)


NAME_RULES: tuple[NameRule, ...] = (
    NameRule(
        EntityType.FIRST_NAME, _TEXT, names=frozenset({"fname"}), contains=("first_name", "firstname", "given_name")
    ),
    NameRule(EntityType.MIDDLE_NAME, _TEXT, names=frozenset({"mname"}), contains=("middle_name", "middlename")),
    NameRule(
        EntityType.LAST_NAME,
        _TEXT,
        names=frozenset({"lname"}),
        contains=("last_name", "lastname", "surname", "family_name"),
    ),
    NameRule(EntityType.FULL_NAME, _TEXT, contains=("full_name", "fullname")),
    NameRule(
        EntityType.FULL_NAME, _TEXT, names=frozenset({"name", "names"}), shape=_is_person_name, mostly_distinct=True
    ),
    NameRule(
        EntityType.STREET_ADDRESS,
        _TEXT,
        words=frozenset({"addr"}),
        contains=("address", "street"),
        excludes=("ip_address", "ipaddress", "email", "mac_address", "web_address"),
    ),
    NameRule(
        EntityType.PHONE_NUMBER,
        _TEXT_OR_INTEGER,
        words=frozenset({"phone", "mobile", "cell", "telephone", "fax"}),
        shape=_is_phone_number,
    ),
    NameRule(
        EntityType.NATIONAL_ID,
        _TEXT_OR_INTEGER,
        words=frozenset({"ssn"}),
        contains=("social_security", "socialsecurity"),
        shape=_is_ssn,
    ),
    NameRule(
        EntityType.NATIONAL_ID,
        _TEXT_OR_INTEGER,
        contains=("national_id", "nationalid", "passport_number", "passport_no", "passport_id", "tax_id", "taxid"),
        integer_shape=_is_nine_digits,
    ),
    NameRule(
        EntityType.API_KEY,
        _TEXT,
        words=frozenset({"token"}),
        contains=("api_key", "apikey", "secret_key", "access_key"),
        shape=_is_api_key,
    ),
    NameRule(EntityType.CITY, _TEXT, words=frozenset({"city", "town"})),
    NameRule(EntityType.STATE, _TEXT, names=frozenset({"state"}), words=frozenset({"province"})),
    NameRule(
        EntityType.ZIPCODE,
        _TEXT_OR_INTEGER,
        words=frozenset({"zip", "zipcode", "postcode", "postal"}),
        integer_shape=_is_zip_digits,
    ),
    NameRule(EntityType.COUNTRY, _TEXT, words=frozenset({"country"})),
    NameRule(EntityType.GENDER, _TEXT_OR_INTEGER, names=frozenset({"sex"}), words=frozenset({"gender"})),
    NameRule(EntityType.ETHNIC_BACKGROUND, _TEXT_OR_INTEGER, words=frozenset({"race", "ethnicity", "ethnic"})),
)
"""The column-name rules, checked in order after the value shapes and before the free-text rule."""


def _picks_out_few_rows(df: pd.DataFrame, column: ColumnProfile, *, group: str | None) -> bool:
    """Return whether a column's values pick out few rows, as an ID's do.

    Without a group column: at least ``ID_MIN_DISTINCT_SHARE`` of the non-empty values are
    distinct, so an ID may repeat, as a patient's ID does across visits, but a code shared by many
    rows, such as a ward or product number, doesn't count. With a group column: each value belongs
    to one group.
    """
    if group is not None:
        if column.name == group:
            return True
        pairs = df[[column.name, group]].dropna(subset=[column.name])
        if pairs.empty:
            return False
        return bool(pairs.groupby(column.name, sort=False)[group].nunique(dropna=False).max() <= 1)
    if column.stats is not None:
        non_null, distinct = column.stats.non_null_count, column.stats.unique_count
    else:
        present = df[column.name].dropna()
        non_null, distinct = len(present), int(present.nunique())
    return non_null > 0 and distinct >= ID_MIN_DISTINCT_SHARE * non_null


def row_counter_columns(df: pd.DataFrame, *, group_column: str | None = None) -> frozenset[str]:
    """Return columns whose values number the rows, which classification never treats as IDs.

    A row counter holds unique, non-missing integers that are exactly ``0`` to
    ``n - 1`` or ``1`` to ``n`` for ``n`` rows, in any order. Examples include
    the ``Unnamed: 0`` column pandas writes for a saved index, and plain
    ``row_id`` or ``event_id`` sequences. Detection uses the values only, not
    the column name. The grouping column is never a row counter: it identifies
    the entity each row belongs to.

    Example:
        A column holding ``3, 0, 2, 1`` in a four-row dataframe is a row
        counter; ``0, 1, 3, 4`` and ``17, 18, 19, 20`` are not.
    """
    return frozenset(str(column) for column in df.columns if column != group_column and _is_row_counter(df[column]))


def _is_row_counter(values: pd.Series) -> bool:
    if len(values) < 2 or values.isna().any():
        return False
    if pd.api.types.is_bool_dtype(values) or not pd.api.types.is_numeric_dtype(values):
        return False
    numbers = values.to_numpy(dtype="float64")
    if not np.array_equal(numbers, np.floor(numbers)):
        return False
    start = numbers.min()
    return start in (0.0, 1.0) and numbers.max() - start + 1 == len(numbers) and len(np.unique(numbers)) == len(numbers)
