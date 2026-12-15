# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve every column's settings, running rule-based and LLM classification, and the replacement plan."""

from __future__ import annotations

import secrets
from abc import ABC, abstractmethod
from collections.abc import Mapping, Set
from contextlib import ExitStack
from dataclasses import dataclass, field
from functools import cache
from typing import TYPE_CHECKING, Protocol, cast

import pandas as pd

from ...config.columns import ColumnSettings, ValueType
from ...config.inference_environment import InferenceEnvironment
from ...config.replace_pii import (
    ENTITY_BY_TYPE,
    DataToSamplerValueMapping,
    EntityType,
    PiiReplacementPlan,
    PiiSamplerBackend,
    ReplacePiiConfig,
)
from ...config.types import AUTO_STR
from ...data_processing.column_classification import (
    classify_columns,
    row_counter_columns,
    settled_by_rules,
)
from ...data_processing.column_settings import (
    Classification,
    allowed_entity_types,
    check_column_names,
    columns_to_read_as_text,
    replacement_plan,
    resolve_column_settings,
    with_sampler_values,
)
from ...data_processing.dataset_profile import ColumnProfile, DatasetProfile, read_as_text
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
    "PlanCompletion",
    "PlanDiscoveryInput",
    "PlanEnhancer",
    "ResolvedColumns",
    "resolve_columns",
]

CODED_ENTITY_TYPES = frozenset({EntityType.GENDER, EntityType.ETHNIC_BACKGROUND})
"""Entity types whose integer values are codes, such as 0 and 1, that only the user can map to sampler values."""


@dataclass(frozen=True, slots=True)
class PlanDiscoveryInput:
    """The columns LLM classification sees.

    ``profile`` describes every column: its value type, pattern and counts. LLM classification
    revises ``rule_classifications``, rule-based classification's answers, for the columns in
    ``classify``, or every column when it is None; ``fixed_value_types`` names the columns whose
    value type the user set. ``group_column`` is context for the whole table: a configured column
    means replacements stay consistent within each group.
    """

    dataframe: pd.DataFrame
    profile: DatasetProfile
    group_column: str | None
    protected_columns: frozenset[str]
    rule_classifications: Mapping[str, EntityType] = field(default_factory=dict)
    classify: frozenset[str] | None = None
    fixed_value_types: frozenset[str] = frozenset()

    @property
    def columns_to_classify(self) -> tuple[ColumnProfile, ...]:
        """The profiles of the columns LLM classification revises, every column when ``classify`` is None."""
        if self.classify is None:
            return tuple(self.profile.columns)
        return tuple(column for column in self.profile.columns if column.name in self.classify)

    def allowed_entity_types(self, column: ColumnProfile) -> frozenset[EntityType]:
        """Return the entity types ``column`` can have, as ``column_settings.allowed_entity_types`` says.

        For example, an INTEGER column read from a CSV can be ``phone_number``, unless the user set its
        value type, while an ``int64`` column of a DataFrame can't.
        """
        return allowed_entity_types(column, fixed_value_type=column.name in self.fixed_value_types)


@dataclass(frozen=True, slots=True)
class PlanCompletion:
    """The replacement plan built from the resolved settings, and what the LLM may still add to it.

    The LLM proposes a pattern for each column in ``propose_patterns``, repairs a proposal that
    doesn't fit the data, and selects the dependencies of each target in ``select_dependencies``.
    Every other pattern and dependency in ``plan`` is kept as it is.
    """

    dataframe: pd.DataFrame
    plan: PiiReplacementPlan
    entity_types: Mapping[str, EntityType]
    """Every column's resolved entity type, which gives the dependency candidates."""
    profile: DatasetProfile
    """The dataset profile, which describes the columns in ``propose_patterns``."""
    propose_patterns: frozenset[str] = frozenset()
    select_dependencies: frozenset[str] = frozenset()


class PlanEnhancer(ABC):
    """Internal seam for LLM classification; ``LLMPlanEnhancer`` is the real one, and tests pass fakes."""

    @abstractmethod
    def classify(self, discovery_input: PlanDiscoveryInput) -> Classification:
        """Return LLM classification's answers for the columns in ``discovery_input.classify``.

        That is each column's entity type, ``other`` when none fits, and, for an ID or free-text
        column, whether its values may contain personal information (``Classification.replace``).
        """

    @abstractmethod
    def complete_plan(self, completion: PlanCompletion) -> PiiReplacementPlan:
        """Return ``completion.plan`` with the patterns and dependencies ``completion`` asks for."""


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

    replace_pii: ReplacePiiConfig | None
    """``replace_pii`` with its sampler and seed resolved, or None when replacement is off."""

    used_llm: bool
    """Whether LLM classification ran."""

    df: pd.DataFrame
    """The input, with each column classification made TEXT read as text; see ``columns_to_read_as_text``."""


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
       answers, unless ``use_llm`` is false. Before LLM classification starts, a typed column whose
       rule answer its value type can't hold, such as an int64 ``zip``, raises
       (``columns_to_read_as_text``). LLM classification reads each column's value type, pattern
       and counts from ``profile``, the rules' entity type and a few sample values, and its answer
       wins where it differs. It skips the columns the rules settle from the profile alone
       (``settled_by_rules``: decimal, JSON, empty and time-of-day columns), and row counters, such
       as ``Unnamed: 0``, which keep the rule answer, so a row counter is never replaced as an ID.
       For a ``unique_identifier`` or ``free_text`` column whose ``replace`` is ``auto``, LLM
       classification also answers whether its values may contain personal information, and column
       settings take that answer as its ``replace``; without LLM classification such columns are
       replaced. A debug log line names which source decided each column's entity type: the user,
       the rules or the LLM.
    2. A column read from text whose entity type needs TEXT, such as a phone number read as
       INTEGER, is read as text again (``columns_to_read_as_text``), and
       ``data_processing.column_settings.resolve_column_settings`` decides every other field. An
       ID, API key, card or phone number TEXT column gets the character mask its values share, when
       one fits, so the LLM proposes no pattern for it.
    3. The replacement plan is built once from those settings (``replacement_plan``). When the LLM
       is allowed, even with every entity type set, the LLM then proposes a pattern for each
       replaced TEXT column that lacks one and takes one, repairs a proposal that doesn't fit the
       data, and, with PII replacement on, selects the dependencies of the replaced columns whose ``depends_on`` is
       ``auto``. The settings take the patterns and dependencies the plan ends with.
    4. With PII replacement on, an INTEGER gender or ethnic_background column must have the
       ``sampler_values`` the user set, before any mapping is asked for. Then the plan is checked
       against the data, the sampler is chosen
       (Faker with a warning when ``replace_pii.sampler`` is unset and the Nemotron-Personas data
       for the locale is missing), and each conditioning column's ``sampler_values`` gets
       built-in entries for common spellings, keeping any entry the user set for the same value,
       and, when left ``auto``, entries the LLM maps for the rest. With replacement off, no
       dependencies are selected and no mapping is asked for: ``depends_on`` of replaced columns
       and ``sampler_values`` left ``auto`` stay ``auto`` for a later run that replaces.

    The settings are the only source of the plan: ``replacement_plan(settings)`` gives the plan
    replacement runs.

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
    auto_columns = data_config.columns_to_classify(column.name for column in profile.columns)
    replacing = config.replace_pii is not None
    group_column = data_config.group_training_examples_by
    rules = classify_columns(df, profile, group_column=group_column, columns=auto_columns)
    classification = Classification(rules)
    columns_to_read_as_text(profile, user, classification)  # raises for a typed column the rules make text
    with ExitStack() as stack:

        @cache
        def llm() -> LLMPlanEnhancer:
            """Start the planning LLM the first time a step needs it, and only once per resolution."""
            from ..local_inference import planning_inference_settings
            from .llm import LLMPlanEnhancer

            settings = stack.enter_context(
                planning_inference_settings(config.column_classification, inference=inference)
            )
            return LLMPlanEnhancer(config.column_classification, settings=settings)

        classify = (
            frozenset(name for name in auto_columns if not settled_by_rules(profile[name]))
            - row_counter_columns(df, group_column=group_column)
            if llm_allowed
            else frozenset()
        )
        used_llm = bool(classify)
        if used_llm:
            answers = (enhancer or llm()).classify(
                PlanDiscoveryInput(
                    dataframe=df,
                    profile=profile,
                    group_column=group_column,
                    protected_columns=protected,
                    rule_classifications=rules,
                    classify=classify,
                    fixed_value_types=frozenset(
                        name for name, settings in user.items() if settings.value_type != AUTO_STR
                    ),
                )
            )
            classification = Classification(
                entity_types={
                    **classification.entity_types,
                    **{name: entity_type for name, entity_type in answers.entity_types.items() if name in classify},
                },
                replace={name: value for name, value in answers.replace.items() if name in classify},
            )
        elif not llm_allowed and auto_columns:
            logger.user.info(
                "LLM classification is off; entity types come from rules and data.columns",
                extra={"columns": len(auto_columns)},
            )
        _log_classification_sources(profile, auto_columns, Classification(rules), classification)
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
            df, profile = read_as_text(df, profile, as_text)
        settings, decided = resolve_column_settings(
            profile,
            user,
            data=df,
            classification=classification,
            protected_columns=protected,
            timestamp_column=data_config.timestamp_column,
            replacing=replacing,
        )
        if replacing:
            _require_sampler_values_for_codes(settings)
        plan = replacement_plan(settings)
        if llm_allowed and (completion := _plan_completion(df, decided, settings, user, plan, replacing=replacing)):
            plan = (enhancer or llm()).complete_plan(completion)
            settings = _with_plan_patterns(settings, plan, completion.propose_patterns)
            if replacing:
                settings = _with_plan_dependencies(settings, plan)
        replace_pii = config.replace_pii
        if replace_pii is None:
            return ResolvedColumns(settings=settings, profile=decided, replace_pii=None, used_llm=used_llm, df=df)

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
            discoverer = mapping_discoverer or llm()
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
    # The built-in spellings go into the settings too, so the plan they give is the plan that runs.
    settings = with_sampler_values(settings, resolved_plan.data_to_sampler_value_mapping)
    if replace_pii.seed is None:
        # A fixed default seed would let anyone holding replaced data test guesses for the originals.
        # The drawn seed is saved with the resolved configuration, so the run can be reproduced.
        replace_pii = replace_pii.model_copy(update={"seed": secrets.randbits(63)})
    return ResolvedColumns(settings=settings, profile=decided, replace_pii=replace_pii, used_llm=used_llm, df=df)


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


def _plan_completion(
    df: pd.DataFrame,
    profile: DatasetProfile,
    settings: Mapping[str, ColumnSettings],
    user: Mapping[str, ColumnSettings],
    plan: PiiReplacementPlan,
    *,
    replacing: bool,
) -> PlanCompletion | None:
    """Return what the LLM adds to ``plan``, or None when there is nothing to add.

    A replaced TEXT column whose ``pattern`` the user left ``auto`` gets a proposed pattern when its
    entity type takes one and rules found none; an explicit ``pattern: null`` stays null. With
    ``replacing``, a replaced column whose ``depends_on`` the user left ``auto`` gets its dependencies
    selected.
    """
    targets = {spec.column_name for spec in plan.columns_to_replace}
    propose = frozenset(
        name
        for name in targets
        if settings[name].value_type == ValueType.TEXT
        and settings[name].pattern is None
        and (user.get(name) or ColumnSettings()).pattern == AUTO_STR
        and ENTITY_BY_TYPE[EntityType(cast(str, settings[name].entity_type))].pattern_syntax is not None
    )
    select = frozenset(
        name for name in targets if replacing and (user.get(name) or ColumnSettings()).depends_on == AUTO_STR
    )
    if not propose and not select:
        return None
    return PlanCompletion(
        dataframe=df,
        plan=plan,
        entity_types={name: EntityType(cast(str, column.entity_type)) for name, column in settings.items()},
        profile=profile,
        propose_patterns=propose,
        select_dependencies=select,
    )


def _with_plan_patterns(
    settings: Mapping[str, ColumnSettings], plan: PiiReplacementPlan, columns: Set[str]
) -> dict[str, ColumnSettings]:
    """Return ``settings`` with the pattern ``plan`` gives each of ``columns``, as the LLM proposed it."""
    patterns = {spec.column_name: spec.pattern for spec in plan.columns_to_replace if spec.column_name in columns}
    return {
        name: column.model_copy(update={"pattern": patterns[name]}) if name in patterns else column
        for name, column in settings.items()
    }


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
