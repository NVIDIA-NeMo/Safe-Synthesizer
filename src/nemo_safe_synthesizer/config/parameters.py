# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import warnings
from collections.abc import Mapping
from types import MappingProxyType
from typing import ClassVar, Literal, Self, TypeAlias, cast

from pydantic import Field, field_validator, model_validator
from typing_extensions import override

from ..configurator.parameter_paths import (
    ParameterPath,
    ParameterSchema,
)
from ..configurator.parameters import Parameters
from ..errors import ParameterError
from ..observability import get_logger
from ..telemetry import _telemetry_enabled
from .column_classification import ColumnClassificationParameters
from .data import DataParameters
from .differential_privacy import DifferentialPrivacyHyperparams
from .evaluate import EvaluationParameters
from .generate import GenerateParameters
from .patch import CompiledConfigPatch, PatchAssignment
from .preflight import PreflightParameters
from .replace_pii import ReplacePiiConfig
from .training import TrainingHyperparams
from .types import AUTO_STR
from .unknown_fields import (
    DEFAULT_UNKNOWN_FIELDS,
    UnknownFieldBehavior,
    normalize_unknown_fields,
    validate_unknown_fields,
)

ConfigPatch: TypeAlias = Mapping[str, object]

CONFIG_SCHEMA_VERSION = 4
"""Version of the configuration schema this release reads and writes."""

__all__ = ["CONFIG_SCHEMA_VERSION", "ConfigPatch", "SafeSynthesizerParameters"]


logger = get_logger(__name__)


class SafeSynthesizerParameters(Parameters):
    """Main configuration class for the Safe Synthesizer pipeline.

    This is the top-level configuration class that orchestrates all aspects of
    synthetic data generation including training, generation, privacy, evaluation,
    and data handling. It provides validation to ensure parameter compatibility.

    ``schema_version`` is 4 for this release and is written into every saved configuration. It
    continues the numbering of the earlier ``replace_pii.schema_version``, which was 3.
    Configurations that use settings moved in version 4, such as ``replace_pii.replacement_plan``
    or ``time_series``, are rejected with an error naming each setting's new place.
    """

    removed_legacy_fields: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            "time_series": (
                "the top-level time_series section moved into data: set data.is_timeseries and "
                "data.timestamp_interval_seconds; the timestamp column is data.order_training_examples_by"
            )
        }
    )

    schema_version: Literal[4] = Field(
        default=CONFIG_SCHEMA_VERSION,
        description=(
            "Version of the configuration schema. Optional; defaults to the current version, 4, and NSS writes "
            "it into every saved configuration. Configurations from earlier versions are rejected, not translated."
        ),
    )

    data: DataParameters = Field(
        description="Configuration controlling how input data is grouped and split for training and evaluation.",
        default_factory=DataParameters,
    )

    evaluation: EvaluationParameters = Field(
        description="Parameters for evaluating the quality of generated synthetic data.",
        default_factory=EvaluationParameters,
    )

    training: TrainingHyperparams = Field(
        description="Hyperparameters for model training such as learning rate, batch size, and LoRA adapter settings.",
        default_factory=TrainingHyperparams,
    )

    generation: GenerateParameters = Field(
        description="Parameters governing synthetic data generation including temperature, top-p, and number of records to produce.",
        default_factory=GenerateParameters,
    )

    privacy: DifferentialPrivacyHyperparams = Field(
        description=(
            "Differential-privacy settings. ``privacy.dp_enabled`` turns DP on and off; the other fields default "
            "to the recommended values when DP is on."
        ),
        default_factory=DifferentialPrivacyHyperparams,
    )

    column_classification: ColumnClassificationParameters = Field(
        description=(
            "How NSS decides what each column means: rule-based classification, then LLM classification "
            "unless use_llm is false. Runs whether PII replacement is on or off."
        ),
        default_factory=ColumnClassificationParameters,
    )

    replace_pii: ReplacePiiConfig | None = Field(
        description=(
            "How PII replacement generates new values. Which columns are replaced is each column's replace "
            "setting in data.columns. When ``None``, replacement is skipped and every replace setting is left "
            "as written."
        ),
        default_factory=ReplacePiiConfig,
    )

    preflight: PreflightParameters = Field(
        description="Preflight validation overrides, including checks to skip via ``disabled_checks``.",
        default_factory=PreflightParameters,
    )

    emit_telemetry: bool = Field(
        default_factory=_telemetry_enabled,
        description=(
            "Whether to emit anonymous Safe Synthesizer telemetry events. "
            "Defaults from NEMO_TELEMETRY_ENABLED when unset."
        ),
    )

    unknown_fields: UnknownFieldBehavior = Field(
        default=DEFAULT_UNKNOWN_FIELDS,
        description=(
            "How unknown configuration keys are handled recursively. "
            "Use 'ignore' only for compatibility with stale configurations and notebooks "
            "or mismatched client and service versions."
        ),
    )

    @classmethod
    def _unknown_fields_from_input(cls, source: object) -> UnknownFieldBehavior:
        """Resolve the policy declared by a complete configuration input."""
        if isinstance(source, cls):
            return source.unknown_fields
        if isinstance(source, Mapping):
            mapping = cast(Mapping[str, object], source)
            return validate_unknown_fields(mapping.get("unknown_fields", DEFAULT_UNKNOWN_FIELDS))
        return DEFAULT_UNKNOWN_FIELDS

    @model_validator(mode="before")
    @classmethod
    def _validate_schema_version(cls, value: object) -> object:
        """Reject a schema version other than 4 before validating the rest, with a clear message."""
        if not isinstance(value, Mapping) or "schema_version" not in value:
            return value
        version = cast(Mapping[str, object], value)["schema_version"]
        if type(version) is not int or version != CONFIG_SCHEMA_VERSION:
            raise ParameterError(
                f"schema_version {version!r} is unsupported; this NSS release reads configuration schema_version "
                f"{CONFIG_SCHEMA_VERSION}, and earlier configurations are not translated. See "
                "docs/user-guide/configuration.md#per-column-settings."
            )
        return value

    @field_validator("privacy", mode="before")
    @classmethod
    def _reject_null_privacy(cls, value: object) -> object:
        """``dp_enabled`` is the only off switch, so ``privacy: null`` names it instead of failing on the type."""
        if value is None:
            raise ParameterError(
                "privacy: null is no longer accepted in configuration schema_version 4; set "
                "privacy.dp_enabled: false to turn differential privacy off."
            )
        return value

    @model_validator(mode="before")
    @classmethod
    def _normalize_unknown_field_policy(cls, value: object) -> object:
        """Apply the declared policy before the model tree is validated."""
        if not isinstance(value, Mapping):
            return value
        mapping = cast(Mapping[str, object], value)
        unknown_fields = cls._unknown_fields_from_input(mapping)
        return normalize_unknown_fields(cls, mapping, unknown_fields)

    @model_validator(mode="after")
    def _validate_and_resolve_data_params(self) -> Self:
        """Validate that DP-enabled configs have compatible data settings.

        When DP is enabled, enforces that ``max_sequences_per_example``
        is ``1`` (or ``"auto"``, which is resolved to ``1``) to bound
        per-example contribution. When DP is disabled but
        ``max_sequences_per_example`` is ``"auto"``, defaults it to
        ``10`` -- or to ``None`` in time-series mode, so each example
        fills the context window.

        DP and time-series mode are mutually exclusive: combining them
        would force ``max_sequences_per_example=1``, which collapses
        the temporal structure time-series mode is designed to
        preserve.

        Raises:
            ParameterError: If DP and time-series are both enabled, or
                if DP is enabled and ``max_sequences_per_example`` is
                not ``1``.
        """
        dp_enabled = self.privacy.dp_enabled
        is_timeseries = self.data.is_timeseries

        if self.evaluation.enabled and self.evaluation.time_series.enabled is True and not is_timeseries:
            raise ParameterError(
                "Time-series evaluation requires data.is_timeseries=True. "
                "Set evaluation.time_series.enabled=False or enable time-series mode."
            )

        if dp_enabled and is_timeseries:
            raise ParameterError(
                "Differential privacy is not supported in time-series mode. "
                "Set data.is_timeseries=False or privacy.dp_enabled=False."
            )

        max_seq = self.data.max_sequences_per_example

        if dp_enabled:
            match max_seq:
                case "auto" | None:
                    logger.info("Setting max_sequences_per_example to 1 because DP is enabled.")
                    self.data.max_sequences_per_example = 1
                case 1:
                    pass
                case invalid:
                    raise ParameterError(
                        f"When enabling DP, max_sequences_per_example must be 1, 'auto', or None. Received: {invalid!r}"
                    )
            return self

        if max_seq != AUTO_STR:
            return self

        if is_timeseries:
            logger.info(
                "Setting max_sequences_per_example to None for time-series mode "
                "so each example fills the context window."
            )
            self.data.max_sequences_per_example = None
        else:
            logger.debug("Setting max_sequences_per_example to the default of 10.")
            self.data.max_sequences_per_example = 10
        return self

    @model_validator(mode="after")
    def check_timeseries_group_column(self) -> Self:
        if self.data.is_timeseries:
            if self.data.group_training_examples_by is None:
                warnings.warn(
                    "is_timeseries=True without group_training_examples_by: "
                    "an internal __nss_sequence_id column will be added automatically.",
                    stacklevel=2,
                )
        return self

    @property
    def time_series_evaluation_enabled(self) -> bool:
        """Whether time-series metrics run, resolving an unset gate from ``data.is_timeseries``."""
        if not self.evaluation.enabled:
            return False
        enabled = self.evaluation.time_series.enabled
        return self.data.is_timeseries if enabled is None else enabled

    @classmethod
    @override
    def from_params(cls, **kwargs: object) -> "SafeSynthesizerParameters":
        """Construct parameters from resolved keyword names.

        Names may be top-level fields, canonical dotted paths, unique bare
        names, or supported legacy aliases. Ambiguous bare names raise an error
        that lists the canonical dotted alternatives.

        Args:
            **kwargs: Values keyed by a supported parameter name.

        Returns:
            A validated configuration with unspecified fields defaulted.

        Example:
            >>> from nemo_safe_synthesizer.config import SafeSynthesizerParameters
            >>> SafeSynthesizerParameters.from_params(num_records=2000)
        """
        schema = ParameterSchema.from_model(cls)
        assignments: list[PatchAssignment] = []
        resolved_paths: set[ParameterPath] = set()
        for name, value in kwargs.items():
            if (path := schema.require(name)) in resolved_paths:
                raise ParameterError(f"Duplicate parameter path {str(path)!r}.")
            resolved_paths.add(path)
            assignments.append(PatchAssignment(path, value, f"parameter {name!r}", 0))

        return CompiledConfigPatch.from_paths(cls, assignments).apply()

    @classmethod
    @override
    def from_config_source(
        cls,
        source: Parameters | Mapping[str, object] | None = None,
        **kwargs: object,
    ) -> Self:
        """Normalize a source using its effective unknown-field policy."""
        if "unknown_fields" in kwargs:
            unknown_field_behavior = validate_unknown_fields(kwargs["unknown_fields"])
        else:
            unknown_field_behavior = cls._unknown_fields_from_input(source)
        return cast(
            Self,
            super().from_config_source(
                source,
                unknown_field_behavior=unknown_field_behavior,
                **kwargs,
            ),
        )

    @classmethod
    def from_config_patch(cls, patch: ConfigPatch) -> Self:
        """Validate a sparse top-level config patch as a full configuration."""
        normalized = ParameterSchema.from_model(cls).normalize_aliases(patch)
        unknown_fields = cls._unknown_fields_from_input(normalized)
        return CompiledConfigPatch.from_mapping(
            cls, normalized, origin="config patch", precedence=0, unknown_fields=unknown_fields
        ).apply()

    def with_config_patch(self, patch: ConfigPatch) -> Self:
        """Apply a sparse top-level config patch and revalidate the result.

        Only fields explicitly set on ``self`` are carried into the merge before
        applying ``patch``. This preserves file/CLI precedence while keeping
        default values implicit for future ``exclude_unset`` dumps.

        The holdout seed (``data.random_state``) is always carried, so the rebuilt config splits
        the data as ``self`` did. A ``data`` section left at its default is not in the dump, so the
        seed drawn for it would be lost. Only the seed is carried from such a section, and the
        section stays unset in the result: other values it resolved, such as an ``auto``
        ``max_sequences_per_example``, are resolved again for each patched config.
        """
        model_type = type(self)
        values = self.model_dump(exclude_unset=True)
        data_left_default = "data" not in values
        values.setdefault("data", {}).setdefault("random_state", self.data.random_state)
        base = CompiledConfigPatch.from_mapping(
            model_type,
            values,
            origin="base config",
            precedence=0,
            unknown_fields="reject",
        )
        normalized = ParameterSchema.from_model(model_type).normalize_aliases(patch)
        unknown_fields = (
            validate_unknown_fields(normalized["unknown_fields"])
            if "unknown_fields" in normalized
            else self.unknown_fields
        )
        override = CompiledConfigPatch.from_mapping(
            model_type,
            normalized,
            origin="config patch",
            precedence=1,
            unknown_fields=unknown_fields,
        )
        result = base.combine(override).apply()
        if data_left_default and "data" not in normalized:
            # Keep the section unset, as in self, so dumps stay sparse; its seed is still recorded as set.
            result.model_fields_set.discard("data")
        return result

    def with_runtime_overrides(self, runtime: SafeSynthesizerParameters) -> "SafeSynthesizerParameters":
        """Apply supported resume-time overrides onto a copy of self.

        ``self`` is the saved training-run config. Only explicitly-set
        ``generation`` and ``evaluation`` fields from ``runtime`` are merged in,
        plus ``emit_telemetry`` and ``unknown_fields`` when the caller set them.
        Training, data, privacy, and other sections are preserved so training
        provenance survives a generate-only resume.

        Args:
            runtime: Config carrying resume-time CLI/SDK overrides. Typically
                sparse -- only the fields the caller set are applied.

        Returns:
            A new ``SafeSynthesizerParameters`` with overrides applied. The
            result is fully independent of ``self``: sections that are not
            overridden are deep-copied, so later mutation of either object does
            not affect the other.
        """
        updates: dict[str, object] = {}

        def _add_section(name: str, section: Parameters) -> None:
            if (materialized := section.explicit_patch().materialize()) or name in runtime.model_fields_set:
                updates[name] = materialized

        _add_section("generation", runtime.generation)
        _add_section("evaluation", runtime.evaluation)
        if "emit_telemetry" in runtime.model_fields_set:
            updates["emit_telemetry"] = runtime.emit_telemetry
        if "unknown_fields" in runtime.model_fields_set:
            updates["unknown_fields"] = runtime.unknown_fields
        patch = CompiledConfigPatch.from_mapping(
            type(self),
            updates,
            origin="runtime override",
            precedence=1,
            unknown_fields="reject",
        )
        return self.apply_patch(patch)
