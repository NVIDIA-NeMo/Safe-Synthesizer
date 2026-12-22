# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Faker-backed structured PII replacement generator adapter."""

from __future__ import annotations

from random import Random
from typing import TYPE_CHECKING, ClassVar
from uuid import UUID

from faker import Faker

from ....config.replace_pii import EntityType, PiiSamplerBackend, PiiSamplerConfig
from ....data_processing.character_masks import (
    CharacterMaskPart,
    compile_character_mask,
    parse_character_mask,
    render_character_mask,
)
from ....errors import GenerationError, InternalError, ParameterError
from ....observability import get_logger
from ...phone_numbers import kept_phone_digit_count, phone_in_layout, phone_region
from ...planning.patterns import render_name_pattern
from ...sampler_catalog import PERSONA_SEX_VALUES
from ..birth_dates import random_birth_date, shift_birth_date
from ..national_ids import national_id_check
from ._common import (
    NAME_ENTITY_TYPES,
    default_email_pattern,
    dependency_values,
    email_domain,
    name_values,
    normalize_organization_domain,
    render_luhn_pattern,
    render_name,
    required_pattern_values,
    resolve_dependency_values,
    shape_preserving_value,
    with_name_affixes,
)

if TYPE_CHECKING:
    from ..generation import ReplacementGenerationRequest

__all__ = ["FakerReplacementGenerator"]

logger = get_logger(__name__)


class FakerReplacementGenerator:
    """Generate structured replacements using Faker.

    Args:
        sampler: Sampler configuration; its backend must be Faker.
        locale: Faker locale for generated values.

    """

    backend: ClassVar[PiiSamplerBackend] = PiiSamplerBackend.FAKER

    def __init__(self, *, sampler: PiiSamplerConfig, locale: str) -> None:
        backend = sampler.backend
        if backend is not self.backend:
            raise InternalError(
                f"{type(self).__name__} requires the {self.backend.value} sampler backend, got {backend.value}"
            )
        self._locale = locale
        self._phone_region = phone_region(locale)
        self._warned_generation_fallbacks: set[str] = set()
        # Building a Faker takes most of a value's generation time, so one instance is reseeded per value.
        self._fake: Faker | None = None

    def generate(self, request: ReplacementGenerationRequest) -> str:
        """Generate a Faker-backed replacement for ``request``."""
        rng = Random(request.seed)
        entity_type = request.entity_type
        if entity_type is EntityType.PHONE_NUMBER:
            return _phone_number(request.original_value, request.pattern, rng, self._phone_region)
        if entity_type is EntityType.DATE_OF_BIRTH:
            return self._birth_date(request, rng)
        if entity_type is EntityType.CREDIT_DEBIT_CARD and request.pattern is not None:
            return render_luhn_pattern(request.pattern, rng)
        if entity_type in {EntityType.API_KEY, EntityType.UNIQUE_IDENTIFIER} and (
            shaped := _shaped_identifier(request, rng)
        ):
            return shaped

        fake = self._faker(request.seed)
        dependencies = dependency_values(request.effective_dependency_tuple)
        if entity_type in NAME_ENTITY_TYPES:
            gender_value = dependencies.get(EntityType.GENDER)
            gender_values = (
                resolve_dependency_values(request, EntityType.GENDER, gender_value)
                if gender_value is not None
                else None
            )
            values = name_values(
                dependencies,
                _faker_name_values(fake, _select_dependency_value(gender_values, request.seed)),
                locale=self._locale,
                full_name_pattern=request.full_name_pattern,
            )
            name = render_name(entity_type, request.pattern, rng, values, locale=self._locale)
            if entity_type is EntityType.FULL_NAME:
                return with_name_affixes(request.original_value, name, locale=self._locale, pattern=request.pattern)
            return name
        if entity_type is EntityType.EMAIL:
            return self._generate_email(request, fake, rng, dependencies)
        if entity_type is EntityType.STREET_ADDRESS:
            # Some locales, such as en_GB, put a flat or unit on its own line.
            return fake.street_address().replace("\n", ", ")
        if entity_type is EntityType.NATIONAL_ID:
            return _national_id(request.original_value, self._locale, fake, rng)
        if entity_type is EntityType.CREDIT_DEBIT_CARD:
            return fake.credit_card_number()
        if entity_type in {EntityType.API_KEY, EntityType.UNIQUE_IDENTIFIER}:
            if entity_type is EntityType.UNIQUE_IDENTIFIER and _is_uuid(request.original_value):
                return str(fake.uuid4())
            fallback = str(fake.uuid4()).replace("-", "")
            return fallback if entity_type is EntityType.UNIQUE_IDENTIFIER else f"key-{fallback}"
        if entity_type is EntityType.IPV4:
            return fake.ipv4()
        if entity_type is EntityType.IPV6:
            return fake.ipv6()
        raise GenerationError(f"entity type {entity_type.value!r} is not supported by structured replacement")

    def _faker(self, seed: int) -> Faker:
        """Return this generator's Faker, reseeded with ``seed``; reseeding gives the same values as a new one."""
        if self._fake is None:
            try:
                self._fake = Faker(self._locale)
            except Exception as exc:
                raise GenerationError("PII replacement could not initialize Faker for the configured locale") from exc
        self._fake.seed_instance(seed)
        return self._fake

    def _generate_email(
        self,
        request: ReplacementGenerationRequest,
        fake: Faker,
        rng: Random,
        dependencies: dict[EntityType, str],
    ) -> str:
        pattern = request.pattern or default_email_pattern(dependencies, locale=self._locale)
        if pattern is None:
            return fake.email()

        required = required_pattern_values(EntityType.EMAIL, pattern)
        values = name_values(
            dependencies,
            _faker_name_values(fake, None),
            locale=self._locale,
            full_name_pattern=request.full_name_pattern,
        )
        original_domain = email_domain(request.original_value)
        if original_domain is None and "domain" in required:
            self._warn_generation_fallback("unresolved_email_domain")
        values["domain"] = original_domain or fake.domain_name()
        organization = dependencies.get(EntityType.ORGANIZATION)
        organization_domain = normalize_organization_domain(organization or "")
        if not organization_domain and "organization" in required:
            self._warn_generation_fallback("unresolved_email_organization")
        values["organization"] = organization_domain or fake.domain_word()
        return render_name_pattern(EntityType.EMAIL, pattern, values, rng)

    def _birth_date(self, request: ReplacementGenerationRequest, rng: Random) -> str:
        shifted = shift_birth_date(request.original_value, request.pattern, rng, locale=self._locale)
        if shifted is not None:
            return shifted
        self._warn_generation_fallback("unparseable_birth_date")
        return random_birth_date(request.pattern, rng)

    def _warn_generation_fallback(self, reason: str) -> None:
        if reason in self._warned_generation_fallbacks:
            return
        self._warned_generation_fallbacks.add(reason)
        logger.user.warning(
            "PII replacement used a deterministic generated fallback",
            extra={"reason": reason},
        )


def _faker_name_values(fake: Faker, gender: str | None) -> dict[str, str]:
    return {
        "first": _faker_first_name(fake, gender),
        "middle": _faker_first_name(fake, gender),
        "last": fake.last_name(),
    }


def _phone_number(original: str, pattern: str | None, rng: Random, region: str | None) -> str:
    """Return ``original`` with random digits after its country code and area code.

    The country code and area code are kept, so the number still looks like one from the same country,
    network, or city; see ``kept_phone_digit_count``. Without a pattern, every other character is kept,
    so the replacement is written like the original, including any extension, whose digits are replaced
    too. With a character mask, the mask's fixed characters are written, the area code fills the
    placeholders under it, and the other placeholders are random. An original written in another layout
    has its replacement's digits moved into the mask's layout, if they fit the mask; otherwise it gets a
    random value of the mask. When nothing after the kept digits could change, as in ``"+44"``, every
    digit is random. Callers leave values without digits unchanged instead of calling this.

    Example:
        ``"(415) 555-2671"`` becomes a value such as ``"(415) 830-4417"``, and ``"+44 20 7946 0958"`` one
        such as ``"+44 20 2604 9135"``. With mask ``"555-01##"``, ``"555-0123"`` becomes one such as
        ``"555-0187"``, and with mask ``"(###) ###-####"``, ``"415.555.2671"`` one such as
        ``"(415) 830-4417"``.
    """
    kept = kept_phone_digit_count(original, region)
    if pattern is None:
        replacement = _with_random_digits(original, kept, rng)
        return replacement if replacement != original else _with_random_digits(original, 0, rng)
    expression, error = compile_character_mask(pattern)
    parts, _ = parse_character_mask(pattern)
    if error is not None or expression is None or parts is None:
        raise ParameterError(error or "invalid character mask")
    if expression.fullmatch(original) is None:
        random_value = render_character_mask(pattern, rng)
        moved = phone_in_layout(random_value, _phone_number(original, None, rng, region))
        return moved if expression.fullmatch(moved) is not None and moved != original else random_value
    replacement = _in_phone_mask(original, parts, kept, rng)
    return replacement if replacement != original else _in_phone_mask(original, parts, 0, rng)


def _with_random_digits(original: str, kept: int, rng: Random) -> str:
    """Return ``original`` with each digit after its first ``kept`` digits replaced at random."""
    written: list[str] = []
    seen = 0
    for character in original:
        if character.isdigit():
            written.append(character if seen < kept else str(rng.randrange(10)))
            seen += 1
        else:
            written.append(character)
    return "".join(written)


def _in_phone_mask(original: str, parts: tuple[CharacterMaskPart, ...], kept: int, rng: Random) -> str:
    """Fill a mask that ``original`` follows, copying its first ``kept`` digits into the placeholders under them."""
    written: list[str] = []
    seen = 0
    for part, character in zip(parts, original, strict=True):
        keep = character.isdigit() and seen < kept
        seen += character.isdigit()
        if part.literal is not None:
            written.append(part.literal)
        else:
            written.append(character if keep else rng.choice(part.choices or ""))
    return "".join(written)


def _select_dependency_value(sampler_values: tuple[str, ...] | None, seed: int) -> str | None:
    if sampler_values is None:
        return None
    return sampler_values[seed % len(sampler_values)]


def _faker_first_name(fake: Faker, gender: str | None) -> str:
    # Nemotron-Personas falls back to Faker with its own sex value, such as "femme" in fr_FR.
    normalized = PERSONA_SEX_VALUES.get(gender.casefold(), "") if gender else ""
    if normalized == "female":
        return fake.first_name_female()
    if normalized == "male":
        return fake.first_name_male()
    return fake.first_name()


def _shaped_identifier(request: ReplacementGenerationRequest, rng: Random) -> str | None:
    """Return a masked or shape-preserving identifier, or ``None`` to generate one with Faker.

    A shape-preserving draw can repeat the original, such as ``"1.5"`` for ``"1.5"``. It is still returned:
    the caller rejects an unchanged value and asks again with a new seed, so the layout is kept. Only a
    symbol-only value, such as ``"--"``, is generated with Faker.
    """
    if request.pattern is not None:
        return render_character_mask(request.pattern, rng)
    if request.entity_type is EntityType.UNIQUE_IDENTIFIER and _is_uuid(request.original_value):
        return None
    if not any(character.isdigit() or character.isalpha() for character in request.original_value):
        return None
    return shape_preserving_value(request.original_value, rng)


_FAKER_NATIONAL_ID_LOCALES = frozenset(
    {"en_CA", "en_US", "fr_FR", "it_IT", "ko_KR", "nl_NL", "pl_PL", "pt_BR", "sv_SE", "zh_CN"}
)
"""Locales whose personal national ID Faker's ``ssn()`` generates.

Faker returns a US SSN for many other locales, such as ``de_DE`` and ``ja_JP``, so those are left out. Some
``en_CA``, ``zh_CN``, and ``ko_KR`` values Faker generates fail python-stdnum's check.
"""


def _national_id(original: str, locale: str, fake: Faker, rng: Random) -> str:
    """Return a national ID for ``original``: the locale's own ID when ``original`` is one, else the same layout.

    When ``original`` passes python-stdnum's check for the locale's national ID, Faker generates a new one,
    written in the original's layout when both have as many letters and digits. Any other value keeps its
    layout, with every letter and digit replaced, since national IDs include driver's licenses, tax IDs, and
    other countries' IDs.

    Example:
        In ``en_US``, ``"123-45-6789"`` becomes another SSN and ``"123456789"`` another SSN without dashes.
        ``"D1234567"`` becomes a value such as ``"Q8051937"`` in every locale.
    """
    is_national_id = national_id_check(locale, loose=True) if locale in _FAKER_NATIONAL_ID_LOCALES else None
    if is_national_id is not None and is_national_id(original):
        generated = _in_layout(fake.ssn(), original)
        if generated.casefold() != original.casefold():
            return generated
    return shape_preserving_value(original, rng)


def _in_layout(generated: str, original: str) -> str:
    """Return ``generated``'s letters and digits in ``original``'s layout, or ``generated`` if their counts differ.

    Example:
        ``_in_layout("258 032 739", "317-280-675")`` is ``"258-032-739"``.
    """
    characters = [character for character in generated if character.isalnum()]
    if len(characters) != sum(character.isalnum() for character in original):
        return generated
    fill = iter(characters)
    return "".join(next(fill) if character.isalnum() else character for character in original)


def _is_uuid(value: str) -> bool:
    """Return whether ``value`` is a UUID written in its canonical hyphenated form, in either letter case."""
    try:
        parsed = UUID(value)
    except ValueError:
        return False
    return str(parsed) == value.casefold()
