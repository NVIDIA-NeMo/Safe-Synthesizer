# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical descriptions of the supported PII replacement pattern grammars."""

from __future__ import annotations

import re
import string
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from random import Random
from types import MappingProxyType
from typing import Literal

from ...config.replace_pii import ENTITY_BY_TYPE, EntityType, PatternSyntax
from ...data_processing.actions.dates import strftime_extra
from ...errors import InternalError, ParameterError

__all__ = [
    "CHARACTER_MASK_ESCAPABLE_CHARACTERS",
    "CHARACTER_MASK_TOKENS",
    "NAME_PART_PLACEHOLDERS",
    "CharacterMaskPart",
    "CharacterMaskToken",
    "NamePartPlaceholder",
    "NamePatternPart",
    "compile_character_mask",
    "compile_name_pattern",
    "describe_pattern",
    "extract_name_components",
    "parse_character_mask",
    "parse_name_pattern",
    "pattern_grammar_catalog",
    "render_character_mask",
    "render_name_pattern",
]


@dataclass(frozen=True, slots=True)
class CharacterMaskToken:
    """Regex, generated characters, and user-facing description for one character-mask token."""

    regex: str
    """Regex that validates one character produced by the token."""

    choices: str
    """Characters the token can generate."""

    description: str
    """Short description shown in prompts and error messages."""


CHARACTER_MASK_TOKENS: Mapping[str, CharacterMaskToken] = MappingProxyType(
    {
        "#": CharacterMaskToken(regex=r"\d", choices=string.digits, description="digit 0-9"),
        "^": CharacterMaskToken(regex="[A-Z]", choices=string.ascii_uppercase, description="uppercase letter A-Z"),
        "@": CharacterMaskToken(regex="[a-z]", choices=string.ascii_lowercase, description="lowercase letter a-z"),
        "&": CharacterMaskToken(
            regex="[A-Z0-9]", choices=string.digits + string.ascii_uppercase, description="digit or uppercase letter"
        ),
        "%": CharacterMaskToken(
            regex="[a-z0-9]", choices=string.digits + string.ascii_lowercase, description="digit or lowercase letter"
        ),
        "*": CharacterMaskToken(
            regex="[A-Za-z0-9]", choices=string.digits + string.ascii_letters, description="digit or letter"
        ),
    }
)
_CHARACTER_MASK_ESCAPE_ORDER = (*CHARACTER_MASK_TOKENS, "[", "]", "\\")
CHARACTER_MASK_ESCAPABLE_CHARACTERS = frozenset(_CHARACTER_MASK_ESCAPE_ORDER)


@dataclass(frozen=True, slots=True)
class NamePartPlaceholder:
    """Meaning and presentation of one accepted name-part placeholder."""

    part: Literal["first", "middle", "last", "domain", "organization"]
    """Name or email part the placeholder renders."""

    capitalization: Literal["lower", "title", "upper"] | None
    """Case applied to the rendered part, or ``None`` to keep it as generated."""

    initial: bool
    """Whether only the part's first character is rendered."""

    description: str
    """Short description shown in prompts and error messages."""


NAME_PART_PLACEHOLDERS: Mapping[str, NamePartPlaceholder] = MappingProxyType(
    {
        "{first}": NamePartPlaceholder("first", "lower", False, "first name"),
        "{middle}": NamePartPlaceholder("middle", "lower", False, "middle name"),
        "{last}": NamePartPlaceholder("last", "lower", False, "last name"),
        "{f}": NamePartPlaceholder("first", "lower", True, "first-name initial"),
        "{m}": NamePartPlaceholder("middle", "lower", True, "middle-name initial"),
        "{l}": NamePartPlaceholder("last", "lower", True, "last-name initial"),
        "{F}": NamePartPlaceholder("first", "upper", True, "uppercase first-name initial"),
        "{M}": NamePartPlaceholder("middle", "upper", True, "uppercase middle-name initial"),
        "{L}": NamePartPlaceholder("last", "upper", True, "uppercase last-name initial"),
        "{First}": NamePartPlaceholder("first", "title", False, "title-case first name"),
        "{Middle}": NamePartPlaceholder("middle", "title", False, "title-case middle name"),
        "{Last}": NamePartPlaceholder("last", "title", False, "title-case last name"),
        "{FIRST}": NamePartPlaceholder("first", "upper", False, "uppercase first name"),
        "{MIDDLE}": NamePartPlaceholder("middle", "upper", False, "uppercase middle name"),
        "{LAST}": NamePartPlaceholder("last", "upper", False, "uppercase last name"),
        "{domain}": NamePartPlaceholder("domain", None, False, "email domain; email entities only"),
        "{organization}": NamePartPlaceholder(
            "organization",
            None,
            False,
            "organization dependency normalized as an email DNS label",
        ),
    }
)


@dataclass(frozen=True, slots=True)
class CharacterMaskPart:
    """One parsed literal or generated character in a character mask."""

    literal: str | None = None
    """Character copied unchanged, or ``None`` for a generated position."""

    choices: str | None = None
    """Characters a generated position may produce, or ``None`` for a literal."""


@dataclass(frozen=True, slots=True)
class NamePatternPart:
    """One parsed literal or placeholder in a name/email pattern."""

    literal: str | None = None
    """Text copied unchanged, or ``None`` for a placeholder."""

    placeholder: NamePartPlaceholder | None = None
    """Placeholder rendered from generated name parts, or ``None`` for a literal."""


_EMAIL_ONLY_NAME_PARTS = frozenset({"domain", "organization"})
_NAME_PART_PATTERN = re.compile(r"\{([^{}]+)\}")
_NAME_COMPONENT_TYPES = {
    "first": EntityType.FIRST_NAME,
    "middle": EntityType.MIDDLE_NAME,
    "last": EntityType.LAST_NAME,
}


def parse_character_mask(pattern: str) -> tuple[tuple[CharacterMaskPart, ...] | None, str | None]:
    """Parse the character-mask grammar used by validation and generation."""
    parts: list[CharacterMaskPart] = []
    has_variable = False
    index = 0
    while index < len(pattern):
        character = pattern[index]
        if character == "\\":
            if index + 1 >= len(pattern):
                return None, "ends with a trailing '\\'"
            index += 1
            escaped = pattern[index]
            if escaped not in CHARACTER_MASK_ESCAPABLE_CHARACTERS:
                allowed = " ".join(sorted(CHARACTER_MASK_ESCAPABLE_CHARACTERS))
                return None, f"escapes unsupported character {escaped!r}; only {allowed} may be escaped"
            parts.append(CharacterMaskPart(literal=escaped))
        elif token := CHARACTER_MASK_TOKENS.get(character):
            parts.append(CharacterMaskPart(choices=token.choices))
            has_variable = True
        elif character == "[":
            choices, end, error = _parse_character_class(pattern, index)
            if error is not None:
                return None, error
            parts.append(CharacterMaskPart(choices=choices))
            has_variable = True
            index = end
        elif character == "]":
            return None, "has an unmatched ']'; escape it as '\\]' to write it literally"
        else:
            parts.append(CharacterMaskPart(literal=character))
        index += 1
    if not has_variable:
        return None, "has no variable placeholder"
    return tuple(parts), None


def _parse_character_class(pattern: str, start: int) -> tuple[str | None, int, str | None]:
    choices: list[str] = []
    index = start + 1
    while index < len(pattern):
        character = pattern[index]
        if character == "]":
            if not choices:
                return None, index, "has an empty '[]' character class"
            return "".join(choices), index, None
        if character == "\\":
            if index + 1 >= len(pattern):
                return None, index, "ends with a trailing '\\'"
            index += 1
            character = pattern[index]
            if character not in CHARACTER_MASK_ESCAPABLE_CHARACTERS:
                allowed = " ".join(sorted(CHARACTER_MASK_ESCAPABLE_CHARACTERS))
                return None, index, f"escapes unsupported character {character!r}; only {allowed} may be escaped"
        choices.append(character)
        index += 1
    return None, index, "has an unclosed '[' character class"


def compile_character_mask(pattern: str) -> tuple[re.Pattern[str] | None, str | None]:
    """Compile a character mask using the same parse tree used for rendering."""
    parts, error = parse_character_mask(pattern)
    if error is not None or parts is None:
        return None, error
    expression = "".join(
        re.escape(part.literal) if part.literal is not None else f"[{re.escape(part.choices or '')}]" for part in parts
    )
    return re.compile(expression), None


def render_character_mask(pattern: str, rng: Random) -> str:
    """Render one deterministic value from a valid character mask."""
    parts, error = parse_character_mask(pattern)
    if error is not None or parts is None:
        raise ParameterError(error or "invalid character mask")
    return "".join(part.literal if part.literal is not None else rng.choice(part.choices or "") for part in parts)


def parse_name_pattern(
    entity_type: EntityType,
    pattern: str,
) -> tuple[tuple[NamePatternPart, ...] | None, str | None]:
    """Parse the shared whole-name and email pattern grammar."""
    matches = list(_NAME_PART_PATTERN.finditer(pattern))
    if not matches:
        return None, "has no name-part placeholder"
    unmatched = _NAME_PART_PATTERN.sub("", pattern)
    if "{" in unmatched or "}" in unmatched:
        return None, "has an unmatched '{' or '}'"

    parts: list[NamePatternPart] = []
    cursor = 0
    for match in matches:
        if literal := pattern[cursor : match.start()]:
            parts.append(NamePatternPart(literal=literal))
        placeholder = NAME_PART_PLACEHOLDERS.get(match.group(0))
        if placeholder is None:
            return None, f"uses unknown placeholder {match.group(0)!r}"
        if placeholder.part in _EMAIL_ONLY_NAME_PARTS and entity_type is not EntityType.EMAIL:
            return None, f"uses {match.group(0)} outside an email pattern"
        parts.append(NamePatternPart(placeholder=placeholder))
        cursor = match.end()
    if literal := pattern[cursor:]:
        parts.append(NamePatternPart(literal=literal))
    if entity_type is EntityType.EMAIL and "@" not in pattern:
        return None, "does not contain '@'"
    return tuple(parts), None


def compile_name_pattern(
    entity_type: EntityType,
    pattern: str,
) -> tuple[re.Pattern[str] | None, str | None]:
    """Compile a name/email pattern using the shared parser."""
    parts, error = parse_name_pattern(entity_type, pattern)
    if error is not None or parts is None:
        return None, error
    expression: list[str] = []
    for part in parts:
        if part.literal is not None:
            expression.append(_name_literal_regex(part.literal, entity_type))
            continue
        placeholder = part.placeholder
        if placeholder is None:
            raise InternalError("parsed name pattern part has no literal or placeholder")
        expression.append(_name_placeholder_regex(placeholder, entity_type))
    return re.compile("".join(expression), re.UNICODE), None


def extract_name_components(
    entity_type: EntityType,
    pattern: str,
    value: str,
) -> tuple[tuple[EntityType, str], ...]:
    """Extract semantically named parts from a value matching a validated name pattern.

    The explicit placeholders provide the semantic alignment; this helper does
    not infer first, middle, or last names from arbitrary token positions.
    A pattern with two placeholders next to each other and no literal between
    them returns no components, because the boundary between them would be a
    guess: ``{First}{Last}`` could split ``AdaLovelace`` into ``AdaLovelac``
    and ``e``.
    """
    if entity_type is not EntityType.FULL_NAME:
        return ()
    parts, error = parse_name_pattern(entity_type, pattern)
    if error is not None or parts is None or _has_adjacent_placeholders(parts):
        return ()

    expression: list[str] = []
    groups: list[tuple[str, EntityType]] = []
    for part in parts:
        if part.literal is not None:
            expression.append(re.escape(part.literal))
            continue
        placeholder = part.placeholder
        if placeholder is None or placeholder.part in _EMAIL_ONLY_NAME_PARTS:
            return ()
        group_name = f"part_{len(groups)}"
        expression.append(f"(?P<{group_name}>{_name_placeholder_regex(placeholder, entity_type)})")
        groups.append((group_name, _NAME_COMPONENT_TYPES[placeholder.part]))

    match = re.fullmatch("".join(expression), value, re.UNICODE)
    if match is None:
        return ()
    return tuple((component_type, match.group(group_name)) for group_name, component_type in groups)


def _has_adjacent_placeholders(parts: tuple[NamePatternPart, ...]) -> bool:
    """Return whether any two consecutive parsed parts are both placeholders."""
    return any(
        previous.placeholder is not None and current.placeholder is not None for previous, current in pairwise(parts)
    )


def _name_literal_regex(literal: str, entity_type: EntityType) -> str:
    if entity_type is not EntityType.EMAIL:
        return re.escape(literal)
    return "".join(r"\d" if character == "#" else re.escape(character) for character in literal)


def _name_placeholder_regex(placeholder: NamePartPlaceholder, entity_type: EntityType) -> str:
    """Return the shared matcher for one parsed name-pattern placeholder."""
    if placeholder.part in _EMAIL_ONLY_NAME_PARTS:
        return r"[^@\s]+"
    if placeholder.initial:
        return r"[^\W\d_]"
    if entity_type is EntityType.EMAIL:
        return r"[^@\s.]+"
    return r"[^@\s]+"


def render_name_pattern(
    entity_type: EntityType,
    pattern: str,
    values: Mapping[str, str],
    rng: Random,
) -> str:
    """Render a valid name/email pattern from normalized component values.

    In an email, each run of whitespace inside a name part becomes one dot, so the last name ``De La Cruz`` renders
    ``{first}.{last}@{domain}`` as ``kyle.de.la.cruz@example.com`` rather than an address containing spaces.
    """
    parts, error = parse_name_pattern(entity_type, pattern)
    if error is not None or parts is None:
        raise ParameterError(error or "invalid name pattern")
    rendered: list[str] = []
    for part in parts:
        if part.literal is not None:
            literal = part.literal
            if entity_type is EntityType.EMAIL:
                literal = "".join(str(rng.randrange(10)) if character == "#" else character for character in literal)
            rendered.append(literal)
            continue
        placeholder = part.placeholder
        if placeholder is None:
            raise InternalError("parsed name pattern part has no literal or placeholder")
        component = values.get(placeholder.part, "")
        if placeholder.initial:
            component = component[:1]
        if placeholder.capitalization == "upper":
            component = component.upper()
        elif placeholder.capitalization == "title":
            component = component.title()
        elif placeholder.capitalization == "lower":
            component = component.lower()
        if entity_type is EntityType.EMAIL and placeholder.part not in _EMAIL_ONLY_NAME_PARTS:
            component = ".".join(component.split())
        rendered.append(component)
    return "".join(rendered)


def pattern_grammar_catalog() -> dict[str, dict[str, object]]:
    """Return structured grammar documentation keyed by pattern syntax name."""
    return {
        PatternSyntax.NAME_PARTS.name.lower(): {
            "description": "Whole-value templates composed of literals and name-part placeholders.",
            "placeholders": {
                placeholder: definition.description for placeholder, definition in NAME_PART_PLACEHOLDERS.items()
            },
            "rules": [
                "Literal separators and punctuation are preserved.",
                "{domain} may only be used for email.",
                "{organization} may only be used for email.",
                "Email patterns must contain @.",
                "In email patterns, # emits one digit.",
            ],
            "examples": ["{First} {Last}", "{f}.{last}@{domain}", "{first}@mail.{organization}.org"],
        },
        PatternSyntax.CHARACTER_MASK.name.lower(): {
            "description": "One generated character per variable token; all other characters are literal.",
            "tokens": {
                **{token: definition.description for token, definition in CHARACTER_MASK_TOKENS.items()},
                "[abc]": "one literal character from the brackets",
                "\\x": r"literal escaped special character; for example, \# matches #",
            },
            "rules": [
                "Bracket contents are literal choices, not ranges.",
                "Only " + ", ".join(_CHARACTER_MASK_ESCAPE_ORDER) + " may follow an escape character.",
                "The pattern must contain at least one variable token.",
            ],
            "examples": ["pmc-#######-#", "CUST-10[01]###", r"literal-\#-###"],
        },
        PatternSyntax.STRFTIME.name.lower(): {
            "description": "Python strftime/strptime format describing the complete datetime value.",
            "examples": ["%m/%d/%Y", "%Y-%m-%d"],
        },
    }


# Date shown for a strftime pattern; every field differs so each format code is visible.
_STRFTIME_EXAMPLE = datetime(1987, 6, 25, 14, 30, 5)


def describe_pattern(entity_type: EntityType, pattern: str) -> tuple[tuple[str, str], ...]:
    """Return each symbol in a valid ``pattern`` with its meaning, in order of first use.

    Character masks list their tokens and bracket choices, and name patterns their placeholders, using the
    descriptions in ``CHARACTER_MASK_TOKENS`` and ``NAME_PART_PLACEHOLDERS``. A strftime pattern uses Python's
    format codes, so it is described by an example date written in it.

    Example:
        ``describe_pattern(EntityType.PHONE_NUMBER, "1-###")`` returns ``(("#", "digit 0-9"),)``, and
        ``describe_pattern(EntityType.DATE_OF_BIRTH, "%Y-%m-%d")`` returns
        ``(("%Y-%m-%d", "a date such as 1987-06-25"),)``.
    """
    syntax = ENTITY_BY_TYPE[entity_type].pattern_syntax
    if syntax is PatternSyntax.STRFTIME:
        return ((pattern, f"a date such as {strftime_extra(_STRFTIME_EXAMPLE, pattern)}"),)
    symbols: dict[str, str] = {}
    if syntax is PatternSyntax.NAME_PARTS:
        for match in _NAME_PART_PATTERN.finditer(pattern):
            if (placeholder := NAME_PART_PLACEHOLDERS.get(match.group(0))) is not None:
                symbols.setdefault(match.group(0), placeholder.description)
        if entity_type is EntityType.EMAIL and "#" in _NAME_PART_PATTERN.sub("", pattern):
            symbols.setdefault("#", CHARACTER_MASK_TOKENS["#"].description)
    elif syntax is PatternSyntax.CHARACTER_MASK:
        index = 0
        while index < len(pattern):
            character = pattern[index]
            if character == "\\":
                index += 2
                continue
            if character == "[" and (end := pattern.find("]", index + 1)) > index:
                symbols.setdefault(pattern[index : end + 1], f"one of {', '.join(pattern[index + 1 : end])}")
                index = end + 1
                continue
            if (token := CHARACTER_MASK_TOKENS.get(character)) is not None:
                symbols.setdefault(character, token.description)
            index += 1
    return tuple(symbols.items())
