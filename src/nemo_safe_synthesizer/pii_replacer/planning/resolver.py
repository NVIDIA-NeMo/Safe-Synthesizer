# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve every column's settings, running rule-based and LLM classification, and the replacement plan."""

from __future__ import annotations

import secrets
from abc import ABC, abstractmethod
from collections.abc import Mapping
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import pandas as pd

from ...config.column_classification import ColumnClassificationParameters
from ...config.columns import ENTITY_VALUE_TYPES, ColumnSettings, ValueType
from ...config.data import DataParameters
from ...config.inference_environment import InferenceEnvironment
from ...config.replace_pii import (
    ENTITY_BY_TYPE,
    DataToSamplerValueMapping,
    EntityType,
    PiiReplacementPlan,
    PiiSamplerBackend,
    ReplacePiiConfig,
    is_columns_to_replace_type,
)
from ...config.types import AUTO_STR
from ...data_processing.column_classification import ColumnClassification, classify_columns, row_counter_columns
from ...data_processing.column_settings import (
    Classification,
    check_column_names,
    columns_to_read_as_text,
    replacement_plan,
    resolve_column_settings,
    with_sampler_values,
)
from ...data_processing.dataset_profile import REPLACED_WHEN_PERSONAL, ColumnProfile, DatasetProfile, read_as_text
from ...errors import ParameterError
from ...observability import get_logger
from .dependency_mappings import (
    built_in_value_mappings,
    conditioner_columns,
    mapping_inputs,
    unmatched_dependency_values,
    validate_data_to_sampler_value_mapping,
    without_non_categorical_dependencies,
)
from .validation import get_protected_columns, validate_plan

logger = get_logger(__name__)

if TYPE_CHECKING:
    from ...config.parameters import SafeSynthesizerParameters
    from .llm import LLMPlanEnhancer

__all__ = [
    "ClassifiedPlan",
    "PlanDiscoveryInput",
    "PlanEnhancer",
    "ResolvedColumns",
    "resolve_columns",
]

REVISABLE_VALUE_TYPES = frozenset(
    value_type
    for entity_type, value_types in ENTITY_VALUE_TYPES.items()
    if entity_type is not EntityType.OTHER
    for value_type in value_types
) - {ValueType.EMPTY}
"""Value types LLM classification revises: those some entity type besides ``other`` allows, except EMPTY.

A DECIMAL or NESTED column can only be ``other``, and an EMPTY column has no values to read, so
these keep the rules' answer. So does a column of times of day (``ColumnProfile.is_time_only``):
a DATETIME column may otherwise only be ``date_of_birth``, which a time never is.
"""

CODED_ENTITY_TYPES = frozenset({EntityType.GENDER, EntityType.ETHNIC_BACKGROUND})
"""Entity types whose integer values are codes, such as 0 and 1, that only the user can map to sampler values."""


@dataclass(frozen=True, slots=True)
class PlanDiscoveryInput:
    """Data and deterministic preparation supplied to discovery adapters.

    ``group_column`` is the runtime consistency signal: a configured column
    means replacements remain consistent within each group; ``None`` means
    each record is replaced independently. This derived choice is intentionally
    not part of the reusable replacement plan.

    ``profile`` describes every column: its value type, pattern and counts. LLM classification
    revises ``rule_classifications``, rule-based classification's answers, for the columns in
    ``classify``; the others have an entity type the user set, given in
    ``fixed_classifications``. ``fixed_patterns`` names the columns whose pattern the user set,
    which are never proposed or repaired. ``kept_columns`` are never replacement targets, as
    for ``replace: false``, and ``replaced_columns`` have ``replace: true``, so LLM classification's
    answer on whether they hold personal information doesn't keep them. A target in ``fixed_dependencies``
    keeps the ``depends_on`` the user set. With ``select_dependencies`` false, as when PII
    replacement is off, no dependencies are chosen.
    """

    dataframe: pd.DataFrame
    profile: DatasetProfile
    group_column: str | None
    protected_columns: frozenset[str]
    rule_classifications: Mapping[str, ColumnClassification] = field(default_factory=dict)
    classify: frozenset[str] | None = None
    fixed_classifications: tuple[ColumnClassification, ...] = ()
    fixed_patterns: frozenset[str] = frozenset()
    kept_columns: frozenset[str] = frozenset()
    replaced_columns: frozenset[str] = frozenset()
    fixed_dependencies: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    select_dependencies: bool = True

    @property
    def columns_to_classify(self) -> tuple[ColumnProfile, ...]:
        """The profiles of the columns LLM classification revises, every column when ``classify`` is None."""
        if self.classify is None:
            return tuple(self.profile.columns)
        return tuple(column for column in self.profile.columns if column.name in self.classify)


@dataclass(frozen=True, slots=True)
class ClassifiedPlan:
    """Every column's classification and the replacement plan built from them.

    ``replace`` holds, for each ``REPLACED_WHEN_PERSONAL`` column LLM classification classified,
    whether the column's values may contain personal information, and so should be replaced.
    """

    classifications: tuple[ColumnClassification, ...]
    plan: PiiReplacementPlan
    replace: Mapping[str, bool] = field(default_factory=dict)


class PlanEnhancer(ABC):
    """Internal seam for LLM classification; ``LLMPlanEnhancer`` is the real one, and tests pass fakes."""

    @abstractmethod
    def classify_and_plan(self, discovery_input: PlanDiscoveryInput) -> ClassifiedPlan:
        """Return every column's classification and the replacement plan built from them."""


class DependencyMappingDiscoverer(Protocol):
    """Discover sampler-specific mappings for dependency-column values."""

    def discover_data_to_sampler_value_mapping(
        self,
        dataframe: pd.DataFrame,
        plan: PiiReplacementPlan,
        catalog: Mapping[EntityType, tuple[str, ...]],
    ) -> DataToSamplerValueMapping:
        """Return sparse mappings for non-identity dependency values."""


@dataclass(frozen=True, slots=True)
class ResolvedColumns:
    """Every column's resolved settings, the profile that matches them, and what PII replacement needs."""

    settings: dict[str, ColumnSettings]
    """Every input column's settings with each field concrete, except the allowed values the user left ``auto``."""

    profile: DatasetProfile
    """The dataset profile with each column's entity type, pattern and flags."""

    plan: PiiReplacementPlan
    """The replacement engine's plan: the columns whose ``replace`` is true, with the value mapping."""

    replace_pii: ReplacePiiConfig | None
    """``replace_pii`` with its sampler and seed resolved, or None when replacement is off."""

    used_llm: bool
    """Whether LLM classification ran."""

    df: pd.DataFrame
    """The input, with each column classification made TEXT read as text; see ``columns_to_read_as_text``."""


class _LLMSession:
    """Start the planning LLM the first time a step needs it, and only once per resolution."""

    def __init__(
        self, stack: ExitStack, config: ColumnClassificationParameters, inference: InferenceEnvironment | None
    ):
        self._stack = stack
        self._config = config
        self._inference = inference
        self._enhancer: LLMPlanEnhancer | None = None

    def enhancer(self) -> LLMPlanEnhancer:
        if self._enhancer is None:
            from ..local_inference import planning_inference_settings
            from .llm import LLMPlanEnhancer

            settings = self._stack.enter_context(planning_inference_settings(self._config, inference=self._inference))
            self._enhancer = LLMPlanEnhancer(self._config, settings=settings)
        return self._enhancer


def resolve_columns(
    df: pd.DataFrame,
    profile: DatasetProfile,
    config: SafeSynthesizerParameters,
    *,
    use_llm: bool | None = None,
    enhancer: PlanEnhancer | None = None,
    mapping_discoverer: DependencyMappingDiscoverer | None = None,
    sampler_value_catalog: Mapping[EntityType, tuple[str, ...]] | None = None,
    check_pattern_coverage: bool = True,
    inference: InferenceEnvironment | None = None,
) -> ResolvedColumns:
    """Resolve every column's settings from ``data.columns``, classification and the data.

    1. Rule-based classification (``data_processing.column_classification``) for the columns whose
       ``entity_type`` is ``auto``, on every run, then LLM classification, which revises the rules'
       answers, unless ``use_llm`` is false. LLM classification reads each column's value type,
       pattern and counts from ``profile``, the rules' entity type and a few sample values. It
       skips columns whose value type isn't in ``REVISABLE_VALUE_TYPES``, and columns of times of
       day. Its answer wins where it differs, except that a row counter, such as ``Unnamed: 0``,
       keeps the rule answer, so it is never replaced as an ID. For a ``unique_identifier`` or
       ``free_text`` column whose ``replace`` is ``auto``, LLM classification also answers whether
       its values may contain personal information, and that answer is its ``replace``; without LLM
       classification such columns are replaced. A debug log line names which source decided each
       column's entity type: the user, the rules or the LLM.
    2. A column read from text whose entity type needs TEXT, such as a phone number read as
       INTEGER, is read as text again (``columns_to_read_as_text``), and
       ``data_processing.column_settings.resolve_column_settings`` decides every other field. An
       ID, API key, card or phone number column gets the character mask its values share, when one
       fits, over LLM classification's pattern.
    3. With PII replacement on, an INTEGER gender or ethnic_background column must have the
       ``sampler_values`` the user set, before any mapping is asked for. Then the plan is checked
       against the data, the sampler is chosen
       (Faker with a warning when ``replace_pii.sampler`` is unset and the Nemotron-Personas data
       for the locale is missing), and each conditioning column's ``sampler_values`` left ``auto``
       gets built-in entries for common spellings and, with the LLM, entries for the rest. With
       replacement off, no dependencies are selected and no mapping is asked for: ``depends_on`` of
       replaced columns and ``sampler_values`` left ``auto`` stay ``auto`` for a later run that replaces.

    The LLM starts at most once, the first time a step needs it, and stops before this returns.

    Args:
        df: The full input, in the profile's value types.
        profile: The profile value type detection made of ``df``.
        config: The run's configuration; ``data.columns`` holds the user's settings.
        use_llm: Whether LLM classification may run; defaults to ``column_classification.use_llm``.
            A ``--validate`` run passes false.
        enhancer: LLM classification seam; defaults to the LLM ``column_classification`` configures.
        mapping_discoverer: Value-mapping seam; defaults to the same LLM.
        sampler_value_catalog: Sampler values per entity type; loaded from the sampler when omitted.
        check_pattern_coverage: Require each pattern to cover at least 99% of ``df``'s values.
        inference: Inference settings passed in code, in place of the ``NSS_INFERENCE_*`` variables.

    Raises:
        ParameterError: If ``data.columns`` names a column the data lacks, settings break a banned
            combination, the plan doesn't fit the data, an INTEGER gender or ethnic_background column
            leaves ``sampler_values`` ``auto`` with PII replacement on, or a conditioning value has no
            sampler match.
    """
    data_config = config.data
    user = data_config.columns
    check_column_names(user, [column.name for column in profile.columns])
    protected = get_protected_columns(data_config)
    llm_allowed = config.column_classification.use_llm if use_llm is None else use_llm
    auto_columns = frozenset(
        column.name for column in profile.columns if data_config.settings_for(column.name).entity_type == AUTO_STR
    )
    replacing = config.replace_pii is not None
    group_column = data_config.group_training_examples_by
    rules = classify_columns(df, profile, group_column=group_column, columns=auto_columns)
    revised = frozenset(
        name
        for name in auto_columns
        if profile[name].value_type in REVISABLE_VALUE_TYPES and not profile[name].is_time_only()
    )
    with ExitStack() as stack:
        session = _LLMSession(stack, config.column_classification, inference)
        classification = Classification.from_rules(rules)
        used_llm = bool(llm_allowed and revised)
        if used_llm:
            classifier = enhancer or session.enhancer()
            classified = classifier.classify_and_plan(
                _discovery_input(df, profile, data_config, protected, rules, revised, select_dependencies=replacing)
            )
            classification = _classification(df, classified, revised, group_column, classification)
        elif not llm_allowed and auto_columns:
            logger.user.info(
                "LLM classification is off; entity types come from rules and data.columns",
                extra={"columns": len(auto_columns)},
            )
        _log_classification_sources(profile, auto_columns, Classification.from_rules(rules), classification)
        if replacing and (
            kept := sorted(
                name
                for name, value in classification.replace.items()
                if not value and not isinstance(data_config.settings_for(name).replace, bool)
            )
        ):
            logger.user.info(
                "LLM classification found ID or free-text columns whose values hold no personal information, so "
                "they aren't replaced; set replace: true in data.columns to replace one",
                extra={"columns": kept},
            )
        if as_text := columns_to_read_as_text(profile, user, classification):
            logger.user.info(
                f"Reading columns {as_text!r} as text, because their entity types are codes rather than numbers "
                "or dates, such as phone numbers or ZIP codes",
                extra={"columns": as_text},
            )
            df, profile = read_as_text(df, profile, as_text, locale=data_config.locale)
        settings, decided = resolve_column_settings(
            profile,
            user,
            data=df,
            classification=classification,
            protected_columns=protected,
            replacing=replacing,
        )
        plan = replacement_plan(settings)
        replace_pii = config.replace_pii
        if replace_pii is None:
            return ResolvedColumns(
                settings=settings, profile=decided, plan=plan, replace_pii=None, used_llm=used_llm, df=df
            )

        _require_sampler_values_for_codes(settings)
        validate_plan(
            df,
            plan,
            data_config=data_config,
            check_pattern_coverage=check_pattern_coverage,
            warn_on_low_pattern_coverage=True,
        )
        locale = data_config.replacement_locale
        replace_pii, sampler_name = _with_available_sampler(replace_pii, locale, plan)
        if sampler_value_catalog is None and conditioner_columns(plan):
            from ..sampler_catalog import load_sampler_value_catalog

            sampler_value_catalog = load_sampler_value_catalog(replace_pii.sampler, locale)
        catalog = dict(sampler_value_catalog or {})
        plan = without_non_categorical_dependencies(df, plan, catalog)
        settings = _with_plan_dependencies(settings, plan)
        auto_mapping = {name for name, column in settings.items() if column.sampler_values == AUTO_STR}
        built_in = built_in_value_mappings(df, plan, catalog)
        # Built-in entries for common spellings come first, so neither the LLM nor the user has to map them;
        # entries the user set are kept as written.
        plan = _with_value_mapping(plan, _merged_value_mappings(built_in, plan.data_to_sampler_value_mapping))
        discovered: DataToSamplerValueMapping = {}
        if llm_allowed and auto_mapping and mapping_inputs(df, plan, catalog):
            discoverer = mapping_discoverer or session.enhancer()
            found = discoverer.discover_data_to_sampler_value_mapping(df, plan, catalog)
            discovered = {column: values for column, values in found.items() if column in auto_mapping}
        resolved_plan = _with_value_mapping(
            plan, _merged_value_mappings(plan.data_to_sampler_value_mapping, discovered)
        )
    validate_data_to_sampler_value_mapping(resolved_plan, catalog, sampler_name=sampler_name)
    if unmatched := unmatched_dependency_values(df, resolved_plan, catalog):
        columns = ", ".join(f"{column!r} ({count})" for column, count in sorted(unmatched.items()))
        raise ParameterError(
            "Some values of columns that replaced columns depend on match no value of the "
            f"{sampler_name} sampler and have no sampler_values entry, counted by column: {columns}. Set "
            "sampler_values on each such column in data.columns, listing the sampler values each dataset value "
            "may match, or list every sampler value to allow any match"
        )
    mappings = {
        column: values
        for column, values in _merged_value_mappings(built_in, discovered).items()
        if column in auto_mapping
    }
    settings = with_sampler_values(settings, mappings)
    if replace_pii.seed is None:
        # A fixed default seed would let anyone holding replaced data test guesses for the originals.
        # The drawn seed is saved with the resolved configuration, so the run can be reproduced.
        replace_pii = replace_pii.model_copy(update={"seed": secrets.randbits(63)})
    return ResolvedColumns(
        settings=settings, profile=decided, plan=resolved_plan, replace_pii=replace_pii, used_llm=used_llm, df=df
    )


def _require_sampler_values_for_codes(settings: Mapping[str, ColumnSettings]) -> None:
    """Raise when an INTEGER gender or ethnic_background column leaves ``sampler_values`` ``auto``.

    Integer codes such as 0 and 1 don't say which sampler value they stand for, so neither the
    built-in spellings nor the LLM may guess them. Only the value type matters, not the values, and
    the check holds whether or not a replaced column depends on the column. A TEXT column, such as
    one holding F and M, still gets built-in entries and LLM entries.

    Raises:
        ParameterError: Naming each such column and how to set its ``sampler_values``.
    """
    columns = [
        name
        for name, column in settings.items()
        if column.entity_type in CODED_ENTITY_TYPES
        and column.value_type == ValueType.INTEGER
        and column.sampler_values == AUTO_STR
    ]
    if columns:
        raise ParameterError(
            f"data.columns: {', '.join(map(repr, columns))} hold integer codes for gender or ethnic background, "
            "whose meaning can't be inferred. Set sampler_values on each such column, mapping every code to the "
            'sampler values it stands for, such as sampler_values: {"0": [male], "1": [female]}. Quote the '
            "codes, since sampler_values keys are text."
        )


def _discovery_input(
    df: pd.DataFrame,
    profile: DatasetProfile,
    data_config: DataParameters,
    protected: frozenset[str],
    rules: Mapping[str, ColumnClassification],
    revised: frozenset[str],
    *,
    select_dependencies: bool,
) -> PlanDiscoveryInput:
    """Return LLM classification's input: the profile, the rules' answers and the settings the user fixed."""
    user = data_config.columns
    fixed: list[ColumnClassification] = []
    for name, settings in user.items():
        if settings.entity_type == AUTO_STR:
            continue
        entity_type = EntityType(settings.entity_type)
        pattern = settings.pattern if isinstance(settings.pattern, str) and settings.pattern != AUTO_STR else None
        column = profile.get(name)
        if pattern is not None and (
            ENTITY_BY_TYPE[entity_type].pattern_syntax is None
            or (column and column.value_type not in _PATTERN_VALUE_TYPES)
        ):
            pattern = None
        fixed.append(ColumnClassification(column_name=name, entity_type=entity_type, pattern=pattern))
    return PlanDiscoveryInput(
        dataframe=df,
        profile=profile,
        group_column=data_config.group_training_examples_by,
        protected_columns=protected,
        rule_classifications=rules,
        classify=revised,
        fixed_classifications=tuple(fixed),
        fixed_patterns=frozenset(name for name, settings in user.items() if settings.pattern != AUTO_STR),
        kept_columns=frozenset(name for name, settings in user.items() if settings.replace is False),
        replaced_columns=frozenset(name for name, settings in user.items() if settings.replace is True),
        fixed_dependencies={
            name: tuple(settings.depends_on) for name, settings in user.items() if isinstance(settings.depends_on, list)
        },
        select_dependencies=select_dependencies,
    )


_PATTERN_VALUE_TYPES = frozenset({ValueType.TEXT, ValueType.DATETIME})


def _classification(
    df: pd.DataFrame,
    classified: ClassifiedPlan,
    revised: frozenset[str],
    group_column: str | None,
    rules: Classification,
) -> Classification:
    """Return ``rules`` with LLM classification's answer for each column in ``revised``, except for row counters.

    LLM classification's answer wins wherever it differs from the rules', ``other`` included. A row
    counter keeps the rule answer when LLM classification gives it a replaced entity type. Its
    ``replace`` answer is kept for each revised column whose final entity type is in
    ``REPLACED_WHEN_PERSONAL``.
    """
    counters = row_counter_columns(df, group_column=group_column)
    entity_types = {
        item.column_name: item.entity_type for item in classified.classifications if item.column_name in revised
    }
    if skipped := sorted(
        name for name in counters if name in entity_types and is_columns_to_replace_type(entity_types[name])
    ):
        logger.user.info("Skipping row-counter columns in LLM classification", extra={"columns": skipped})
        for name in skipped:
            del entity_types[name]
    entity_types = {**rules.entity_types, **entity_types}
    patterns: dict[str, str | None] = {item.column_name: item.pattern for item in classified.classifications}
    depends_on: dict[str, list[str]] = {}
    for spec in classified.plan.columns_to_replace:
        patterns[spec.column_name] = spec.pattern
        depends_on[spec.column_name] = [dependency.column_name for dependency in spec.depends_on]
    replace = {
        name: value
        for name, value in classified.replace.items()
        if name in revised and entity_types.get(name) in REPLACED_WHEN_PERSONAL
    }
    return Classification(entity_types=entity_types, patterns=patterns, depends_on=depends_on, replace=replace)


def _log_classification_sources(
    profile: DatasetProfile, auto_columns: frozenset[str], rules: Classification, final: Classification
) -> None:
    """Log at debug level which source decided each column's entity type: ``user``, ``rules`` or ``llm``.

    ``llm`` means LLM classification changed the rules' answer; where it agreed, or didn't run, the
    source is ``rules``. An entity type the column's value type can't hold makes a column read from
    text be read as text again (``columns_to_read_as_text``), or else raises. Where LLM
    classification answered whether an ID or free-text column may contain personal information,
    the line also gives that answer as ``llm_replace``.
    """
    for column in profile.columns:
        name = column.name
        if name not in auto_columns:
            logger.debug("Column entity type set by the user", extra={"column": name, "source": "user"})
            continue
        rule = rules.entity_types.get(name, EntityType.OTHER)
        entity_type = final.entity_types.get(name, EntityType.OTHER)
        logger.debug(
            "Column entity type decided",
            extra={
                "column": name,
                "entity_type": entity_type.value,
                "source": "rules" if entity_type is rule else "llm",
                "rule_entity_type": rule.value,
                **({"llm_replace": final.replace[name]} if name in final.replace else {}),
            },
        )


def _with_plan_dependencies(
    settings: Mapping[str, ColumnSettings], plan: PiiReplacementPlan
) -> dict[str, ColumnSettings]:
    """Return ``settings`` whose replaced columns' ``depends_on`` match ``plan``, which may have dropped some."""
    kept = {
        spec.column_name: [dependency.column_name for dependency in spec.depends_on] for spec in plan.columns_to_replace
    }
    return {
        name: column.model_copy(update={"depends_on": kept[name]})
        if name in kept and kept[name] != column.depends_on
        else column
        for name, column in settings.items()
    }


def _with_available_sampler(
    config: ReplacePiiConfig, locale: str, plan: PiiReplacementPlan
) -> tuple[ReplacePiiConfig, str]:
    """Return ``config`` using Faker when its unset sampler has no Nemotron-Personas data, and the sampler's name.

    When ``replace_pii.sampler`` is not set, a missing dataset switches it to
    Faker with a warning instead of failing, and the resolved configuration
    records the switch. A plan that maps ethnicity values needs
    Nemotron-Personas, so it fails instead. A sampler that is set is kept and
    fails later if its data is missing.

    Raises:
        ParameterError: If the plan maps ethnicity values and the Nemotron-Personas data is missing.
    """
    from ..sampler_catalog import nemotron_personas_dataset_path

    sampler = config.sampler
    name = f"{sampler.backend.value} (locale {locale})"
    if "sampler" in config.model_fields_set or sampler.backend is not PiiSamplerBackend.NEMOTRON_PERSONAS:
        return config, name
    path = nemotron_personas_dataset_path(sampler, locale)
    if path.is_file():
        return config, name
    if ethnicity_columns := _ethnicity_mapping_columns(plan):
        raise ParameterError(
            f"sampler_values maps ethnicity values for {', '.join(map(repr, ethnicity_columns))}, "
            f"which need Nemotron-Personas, but no Nemotron-Personas data for locale {locale!r} was found at "
            f"{path}. Download the Nemotron-Personas dataset and point replace_pii.sampler.nemotron_personas_path "
            "or NSS_NEMOTRON_PERSONAS_PATH at it, or remove those entries"
        )
    logger.user.warning(
        f"Using the Faker sampler because no Nemotron-Personas data for locale {locale!r} was found at {path}. "
        "To use Nemotron-Personas, download its dataset and point replace_pii.sampler.nemotron_personas_path or "
        "NSS_NEMOTRON_PERSONAS_PATH at it."
    )
    return (
        config.with_sampler_backend(PiiSamplerBackend.FAKER),
        f"faker (locale {locale}, used because no Nemotron-Personas data was found at {path})",
    )


def _ethnicity_mapping_columns(plan: PiiReplacementPlan) -> list[str]:
    """Return the columns whose value mapping targets ethnicity values."""
    columns = conditioner_columns(plan)
    return [
        column_name
        for column_name in plan.data_to_sampler_value_mapping
        if columns.get(column_name) is EntityType.ETHNIC_BACKGROUND
    ]


def _with_value_mapping(plan: PiiReplacementPlan, mapping: DataToSamplerValueMapping) -> PiiReplacementPlan:
    """Return ``plan`` with ``mapping`` as its value mapping, validated, keeping its other fields."""
    fields = {name: getattr(plan, name) for name in PiiReplacementPlan.model_fields}
    return PiiReplacementPlan.model_validate({**fields, "data_to_sampler_value_mapping": mapping})


def _merged_value_mappings(*mappings: DataToSamplerValueMapping) -> DataToSamplerValueMapping:
    """Combine value mappings column by column; a later mapping's entry replaces an earlier one for the same key."""
    merged: DataToSamplerValueMapping = {}
    for mapping in mappings:
        for column_name, value_mappings in mapping.items():
            merged.setdefault(column_name, {}).update(value_mappings)
    return merged
