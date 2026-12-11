# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The character-mask pattern of an ID, API key, phone or card column: parse, match and render it.

A mask such as ``CUST-10[01]###`` prints one character per token: ``#`` a digit, ``^`` an
uppercase letter, ``[01]`` one of the listed characters, and any other character as written.
``data.columns`` patterns of entity types that take a mask use this grammar, and
``infer_character_mask`` reads one from a column's values.
"""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from random import Random
from types import MappingProxyType

from ..errors import ParameterError

__all__ = [
    "MASK_CLASS_MAX",
    "MASK_MIN_EVIDENCE",
    "MASK_RARE_SHARE",
    "CHARACTER_MASK_ESCAPABLE_CHARACTERS",
    "CHARACTER_MASK_ESCAPE_ORDER",
    "CHARACTER_MASK_TOKENS",
    "CharacterMaskPart",
    "CharacterMaskToken",
    "compile_character_mask",
    "infer_character_mask",
    "mask_capacity_shortfall",
    "mask_coverage",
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


def mask_coverage(mask: str, values: Iterable[str]) -> float | None:
    """Return the share of the non-blank values ``mask`` matches, or None when every value is blank.

    Blank values are left unreplaced, so they don't count against the mask.

    Example:
        ``mask_coverage("ID-##", ["ID-01", "ID-02", "ID-3", ""])`` is ``2 / 3``.

    Raises:
        ParameterError: If ``mask`` is not a valid character mask.
    """
    matcher, error = compile_character_mask(mask)
    if error is not None or matcher is None:
        raise ParameterError(error or "invalid character mask")
    text = [value for value in values if value.strip()]
    if not text:
        return None
    return sum(matcher.fullmatch(value) is not None for value in text) / len(text)


def mask_capacity_shortfall(mask: str, values: Iterable[str]) -> tuple[int, int] | None:
    """Return the mask's size and the count of distinct values when the mask is too small for them, else ``None``.

    Each distinct non-blank value needs its own replacement, which also differs from it, so the mask
    must print more values than there are distinct values, whether or not rows repeat. Both are
    counted ignoring letter case, as replacements are compared.

    Example:
        ``mask_capacity_shortfall("ID-#", ["ID-0", ..., "ID-9", "ID-0"])`` is ``(10, 10)``: ``ID-#``
        prints 10 values, too few for 10 distinct IDs.

    Raises:
        ParameterError: If ``mask`` is not a valid character mask.
    """
    parts, error = parse_character_mask(mask)
    if error is not None or parts is None:
        raise ParameterError(error or "invalid character mask")
    size = math.prod(len({character.casefold() for character in part.choices}) for part in parts if part.choices)
    distinct = len({value.casefold() for value in values if value.strip()})
    return (size, distinct) if size <= distinct else None


MASK_CLASS_MAX = 6
"""Most characters an inferred mask lists at one position, such as ``[68]``, before it uses a token such as ``#``."""

MASK_MIN_EVIDENCE = 4
"""Values a position needs per character it holds before an inferred mask writes it as is or as a class.

With fewer, three values that happen to share a digit would pin it, so the position takes the
smallest token that covers its characters instead. A class needs this many values per character
in total, not for each character: ``[AB]`` from 7 values of ``A`` and 1 of ``B`` is allowed.
"""

MASK_RARE_SHARE = 0.01
"""Share of the values below which a character at a position is a stray that doesn't decide what the position is.

A stray letter where the other values have a dash doesn't stop the dash being written as is. A
rare letter or digit where the others also have letters or digits still widens the position's
characters, since it may repeat across many rows.
"""


def infer_character_mask(values: Sequence[str]) -> str | None:
    """Return the mask the values of the most common length share, or ``None`` if they share none.

    Each position of those values becomes, in this order:

    - a separator or other punctuation, written as is; a position where values hold different
      punctuation, or punctuation and letters, means the values don't line up, and there is no mask
    - one character, written as is, when it is the only one there and ``MASK_MIN_EVIDENCE``
      values back it
    - a class such as ``[68]`` for up to ``MASK_CLASS_MAX`` characters, when the position has
      ``MASK_MIN_EVIDENCE`` times as many values as the class has characters
    - otherwise the smallest token covering its characters: ``#``, ``^``, ``@``, ``&``, ``%`` or ``*``

    Characters at a position in under ``MASK_RARE_SHARE`` of the values don't decide whether it
    holds punctuation, but a position of letters and digits covers all of them. The mask need not
    match every value, so callers check how many it matches.

    Args:
        values: A column's values, as text.

    Returns:
        The mask, or ``None`` when fewer than three values or half the distinct values have the
        most common length, the values don't line up, or every position is fixed.

    Example:
        ``["pmc-612345", "pmc-812901", ...]``, with enough values, gives ``"pmc-[68]#####"``.
    """
    distinct = list(dict.fromkeys(values))
    if not distinct:
        return None
    length = Counter(len(value) for value in distinct).most_common(1)[0][0]
    same = [value for value in distinct if len(value) == length]
    if length == 0 or len(same) < max(3, len(distinct) / 2):
        return None
    tokens = [_mask_token([value[index] for value in same]) for index in range(length)]
    if any(token is None for token in tokens):
        return None
    mask = "".join(token for token in tokens if token is not None)
    parts, error = parse_character_mask(mask)
    return mask if error is None and parts is not None else None


def _mask_token(characters: list[str]) -> str | None:
    """Return the mask token for one position's characters, or ``None`` if the values don't line up there."""
    counts = Counter(characters)
    total = len(characters)
    kept = {character for character, count in counts.items() if count / total >= MASK_RARE_SHARE}
    if not kept:
        kept = {counts.most_common(1)[0][0]}
    if any(not character.isalnum() for character in kept):
        return _literal(next(iter(kept))) if len(kept) == 1 else None
    kept = {character for character in counts if character.isalnum()}
    if len(kept) == 1 and total >= MASK_MIN_EVIDENCE:
        return _literal(next(iter(kept)))
    if 1 < len(kept) <= MASK_CLASS_MAX and total >= MASK_MIN_EVIDENCE * len(kept):
        return "[" + "".join(sorted(kept)) + "]"
    return next((token for token, definition in CHARACTER_MASK_TOKENS.items() if kept <= set(definition.choices)), None)


def _literal(character: str) -> str:
    """Return ``character`` as a mask literal, escaped when it is a token or bracket."""
    return "\\" + character if character in CHARACTER_MASK_ESCAPABLE_CHARACTERS else character
