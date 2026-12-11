# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The character-mask pattern of an ID, API key, phone or card column: parse, match and render it.

A mask such as ``CUST-10[01]###`` prints one character per token: ``#`` a digit, ``^`` an
uppercase letter, ``[01]`` one of the listed characters, and any other character as written.
``data.columns`` patterns of entity types that take a mask use this grammar.
"""

from __future__ import annotations

import re
import string
from collections.abc import Mapping
from dataclasses import dataclass
from random import Random
from types import MappingProxyType

from ..errors import ParameterError

__all__ = [
    "CHARACTER_MASK_ESCAPABLE_CHARACTERS",
    "CHARACTER_MASK_ESCAPE_ORDER",
    "CHARACTER_MASK_TOKENS",
    "CharacterMaskPart",
    "CharacterMaskToken",
    "compile_character_mask",
    "parse_character_mask",
    "render_character_mask",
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
CHARACTER_MASK_ESCAPE_ORDER = (*CHARACTER_MASK_TOKENS, "[", "]", "\\")
CHARACTER_MASK_ESCAPABLE_CHARACTERS = frozenset(CHARACTER_MASK_ESCAPE_ORDER)


@dataclass(frozen=True, slots=True)
class CharacterMaskPart:
    """One parsed literal or generated character in a character mask."""

    literal: str | None = None
    """Character copied unchanged, or ``None`` for a generated position."""

    choices: str | None = None
    """Characters a generated position may produce, or ``None`` for a literal."""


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
