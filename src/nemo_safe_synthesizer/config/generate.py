# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Mapping
from typing import Annotated, Any, ClassVar, Literal, Self

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from ..configurator.parameter_paths import ParameterSchema
from ..configurator.parameters import (
    Parameters,
)
from ..configurator.validators import (
    ValueValidator,
    range_validator,
)
from ..errors import ParameterError

StructuredGenerationSchemaMethod = Literal["auto", "regex", "json_schema", "structural_tag"]
ResolvedStructuredGenerationSchemaMethod = Literal["regex", "json_schema", "structural_tag"]
StructuredGenerationBackend = Literal["auto", "xgrammar", "guidance", "outlines", "lm-format-enforcer"]
ConditionValue = str | int | float | bool

STRUCTURAL_TAG_COMPATIBLE_BACKENDS = frozenset({"auto", "xgrammar"})

__all__ = [
    "ConditionValue",
    "GenerateParameters",
    "GenerationRequest",
    "RequestConstraint",
    "ResolvedStructuredGenerationSchemaMethod",
    "StructuredGenerationParameters",
    "StructuredGenerationBackend",
    "StructuredGenerationSchemaMethod",
    "STRUCTURAL_TAG_COMPATIBLE_BACKENDS",
    "TrajectoryParameters",
    "ValidationParameters",
    "resolve_structured_generation_schema_method",
    "structural_tag_backend_error_message",
]


def resolve_structured_generation_schema_method(
    schema_method: StructuredGenerationSchemaMethod,
    backend: StructuredGenerationBackend | str,
) -> ResolvedStructuredGenerationSchemaMethod:
    """Resolve ``auto`` schema method from the configured structured-output backend.

    ``auto`` picks ``structural_tag`` on xgrammar-capable backends and ``regex``
    elsewhere, preserving legacy behavior for outlines/guidance configs that omit
    an explicit schema method.
    """
    if schema_method != "auto":
        return schema_method
    if backend in STRUCTURAL_TAG_COMPATIBLE_BACKENDS:
        return "structural_tag"
    return "regex"


def structural_tag_backend_error_message(backend: str) -> str | None:
    """Return an error message when *backend* cannot serve ``structural_tag``.

    vLLM only supports XGrammar Structural Tag constraints when the guided
    decoding backend is ``xgrammar`` or ``auto`` (which selects xgrammar for
    this schema method).
    """
    if backend in STRUCTURAL_TAG_COMPATIBLE_BACKENDS:
        return None
    return (
        "Invalid structured generation configuration: "
        "`schema_method='structural_tag'` requires "
        f"`backend` to be 'xgrammar' or 'auto', got {backend!r}."
    )


class ValidationParameters(Parameters, BaseModel):
    """Configuration for record and sequence validation.

    These parameters control the validation and automatic fixes when going
    from LLM output to tabular data.
    """

    group_by_accept_no_delineator: Annotated[
        bool,
        Field(
            title="group_by_accept_no_delineator",
            description="Whether to accept completions without both beginning and end of sequence delineators as a single sequence.",
        ),
    ] = False

    group_by_ignore_invalid_records: Annotated[
        bool,
        Field(
            title="group_by_ignore_invalid_records",
            description="Whether to ignore invalid records in a sequence and proceed with the valid records.",
        ),
    ] = False

    group_by_fix_non_unique_value: Annotated[
        bool,
        Field(
            title="group_by_fix_non_unique_value",
            description="Whether to automatically fix non-unique group-by values in a sequence by using the first unique value for all records.",
        ),
    ] = False

    group_by_fix_unordered_records: Annotated[
        bool,
        Field(
            title="group_by_fix_unordered_records",
            description="Whether to automatically fix unordered records in a sequence by sorting the records.",
        ),
    ] = False

    enforce_numeric_range: Annotated[
        bool,
        Field(
            title="enforce_numeric_range",
            description=(
                "When True, reject floats outside the training-observed min/max. "
                "Set False to skip float range checks (integers/enums still enforced)."
            ),
        ),
    ] = True


class StructuredGenerationParameters(Parameters, BaseModel):
    """Configuration for vLLM structured generation.

    These parameters control whether generation is constrained to schema-shaped
    output, which backend enforces the constraint, and how the constraint schema
    is built.
    """

    enabled: Annotated[
        bool,
        Field(
            title="enabled",
            description="Whether to use structured generation for better format control.",
        ),
    ] = False

    backend: Annotated[
        StructuredGenerationBackend,
        Field(
            title="backend",
            description=(
                "The backend used by vLLM when structured generation is enabled. "
                "Supported backends: 'outlines', 'guidance', 'xgrammar', 'lm-format-enforcer'. "
                "'auto' will allow vLLM to choose the backend."
            ),
        ),
    ] = "auto"

    schema_method: Annotated[
        StructuredGenerationSchemaMethod,
        Field(
            title="schema_method",
            description=(
                "The method used to generate the schema from your dataset and pass it to the generation backend. "
                "'auto' picks 'structural_tag' on xgrammar-capable backends and 'regex' otherwise. "
                "'regex' uses a custom regex construction method that tends to be more comprehensive "
                "than 'json_schema' at the cost of speed. 'structural_tag' uses XGrammar Structural Tag "
                "to compose schema-constrained JSONL output."
            ),
        ),
    ] = "auto"

    use_single_sequence: Annotated[
        bool,
        Field(
            title="use_single_sequence",
            description="Whether to use a regex that matches exactly one sequence or record if ``max_sequences_per_example`` is 1.",
        ),
    ] = False

    max_records_per_sequence: Annotated[
        int | None,
        ValueValidator(value_func=lambda v: v is None or v >= 1),
        Field(
            title="max_records_per_sequence",
            description=(
                "Max records per grouped sequence under structured generation. "
                "None uses the largest training group size. Must be None or >= 1."
            ),
        ),
    ] = None

    @model_validator(mode="after")
    def _validate_structural_tag_backend(self) -> Self:
        if not self.enabled:
            return self
        if self.schema_method != "structural_tag":
            return self
        if message := structural_tag_backend_error_message(self.backend):
            raise ParameterError(message)
        return self


class RequestConstraint(BaseModel):
    """Allowed values for one column of a generation request: an enum set or an inclusive range."""

    enum: list[ConditionValue] | None = None
    minimum: float | None = None
    maximum: float | None = None

    @model_validator(mode="after")
    def _validate_shape(self) -> Self:
        has_range = self.minimum is not None or self.maximum is not None
        if (self.enum is None) == (not has_range):
            raise ParameterError("A request constraint sets either enum or minimum/maximum, not both or neither.")
        if self.enum is not None and not self.enum:
            raise ParameterError("A request constraint enum must not be empty.")
        if has_range and (self.minimum is None or self.maximum is None or self.minimum > self.maximum):
            raise ParameterError("A request range constraint needs minimum <= maximum.")
        return self


class GenerationRequest(Parameters, BaseModel):
    """One conditional generation request in ``generation.requests``.

    ``prefix`` fixes exact values of the leading training columns, prompted as a
    partial first record (option 2). ``constraints`` restrict other columns; with
    ``enforce="grammar"`` they are compiled into the structured-output grammar
    (option 1, or a continuation grammar after the prefix), and with
    ``enforce="reject"`` generation is unconstrained and records outside them are
    rejected (rejection sampling). Every output record carries ``request_id``.
    """

    id: Annotated[str, Field(title="id", min_length=1, description="Identifier copied to the request_id column.")]
    count: Annotated[
        int, ValueValidator(value_func=lambda v: v >= 1), Field(title="count", description="Records to generate.")
    ]
    prefix: Annotated[
        dict[str, ConditionValue],
        Field(title="prefix", description="Exact values for the leading training columns, in order."),
    ] = {}
    constraints: Annotated[
        dict[str, RequestConstraint],
        Field(title="constraints", description="Per-column enum sets or inclusive ranges."),
    ] = {}
    enforce: Annotated[
        Literal["grammar", "reject"],
        Field(title="enforce", description="Apply constraints by grammar, or by rejecting non-matching records."),
    ] = "grammar"
    max_attempts: Annotated[
        int | None,
        ValueValidator(value_func=lambda v: v is None or v >= 1),
        Field(
            title="max_attempts",
            description="Stop after this many attempted records, valid or not. Required for rejection sampling.",
        ),
    ] = None
    allow_unseen_values: Annotated[
        bool | None,
        Field(
            title="allow_unseen_values",
            description=(
                "Override ``generation.allow_unseen_values`` for this request. None uses the generation setting."
            ),
        ),
    ] = None

    @model_validator(mode="after")
    def _validate_columns(self) -> Self:
        overlap = sorted(set(self.prefix) & set(self.constraints))
        if overlap:
            raise ParameterError(f"Request {self.id!r} sets both a prefix and a constraint for {overlap}.")
        if self.enforce == "reject" and self.constraints and self.max_attempts is None:
            raise ParameterError(f"Request {self.id!r} uses rejection sampling, which needs max_attempts.")
        return self


class TrajectoryParameters(Parameters, BaseModel):
    """Per-group condition values for time-series generation.

    Each group listed in the trajectory file is generated once. With
    ``every_step`` the condition values of step ``k`` prefix the group's
    ``k``-th record, so the file also fixes the group's length. Otherwise only
    the first row's values prefix the first record and generation continues
    freely, like ``generation.condition``.
    """

    path: Annotated[
        str,
        Field(
            title="path",
            description=(
                "CSV with the training group column and the condition columns, one row per step, "
                "rows of a group in step order."
            ),
        ),
    ]

    columns: Annotated[
        list[str],
        Field(
            title="columns",
            min_length=1,
            description=(
                "Condition columns to prefix. They must follow the group and sequence-index columns in "
                "the trained record layout, in order."
            ),
        ),
    ]

    every_step: Annotated[
        bool,
        Field(
            title="every_step",
            description=(
                "Prefix every record with its step's values and stop each completion after one record. "
                "Requires automatically routed (flexible) time-series training."
            ),
        ),
    ] = True

    history_window: Annotated[
        int | None,
        ValueValidator(value_func=lambda v: v is None or v >= 1),
        Field(
            title="history_window",
            description="Accepted records kept in the rolling prompt history. None keeps the whole group so far.",
        ),
    ] = 3

    samples_per_step: Annotated[
        int,
        ValueValidator(value_func=lambda v: 1 <= v <= 10),
        Field(
            title="samples_per_step",
            description=(
                "Per-step mode: completions sampled for each record; the first acceptable one is kept "
                "and the rest are discarded. A round with no acceptable sample is retried, up to "
                "generation.patience consecutive times. Must be in [1, 10]."
            ),
        ),
    ] = 1


class GenerateParameters(Parameters, BaseModel):
    """Configuration parameters for synthetic data generation.

    These parameters control how synthetic data is generated after the model is trained.
    They affect the quality, diversity, and validity of the generated synthetic records.
    """

    num_records: Annotated[
        int,
        Field(
            title="num_records",
            description="Number of records to generate.",
        ),
    ] = 1000

    temperature: Annotated[
        float,
        Field(
            title="temperature",
            description="Sampling temperature for controlling randomness (higher = more random).",
        ),
    ] = 0.9

    repetition_penalty: Annotated[
        float,
        ValueValidator(value_func=lambda v: v > 0),
        Field(
            title="repetition_penalty",
            description="The value used to control the likelihood of the model repeating the same token. Must be > 0.",
        ),
    ] = 1.0

    top_p: Annotated[
        float,
        ValueValidator(value_func=lambda v: 0 < v <= 1),
        Field(
            title="top_p",
            description="Nucleus sampling probability for token selection. Must be in (0, 1].",
        ),
    ] = 1.0

    patience: Annotated[
        int,
        ValueValidator(value_func=lambda v: v >= 1),
        Field(
            title="patience",
            description=(
                "Number of consecutive generations where the ``invalid_fraction_threshold`` "
                "is reached before stopping generation. Must be >= 1."
            ),
        ),
    ] = 3

    invalid_fraction_threshold: Annotated[
        float,
        ValueValidator(lambda p: range_validator(p, lambda v: 0 <= v <= 1)),
        Field(
            title="invalid_fraction_threshold",
            description=(
                "The fraction of invalid records that will stop generation after the ``patience`` limit is reached. "
                "Must be in [0, 1]."
            ),
        ),
    ] = 0.8

    max_tokens_multiplier: Annotated[
        float,
        ValueValidator(value_func=lambda v: math.isfinite(v) and v > 0),
        Field(
            title="max_tokens_multiplier",
            description=(
                "Multiplier on the longest training example when sizing per-sample "
                "max_tokens. Must be a finite value > 0. Default 1.2."
            ),
        ),
    ] = 1.2  # mirrors llm.metadata.GENERATION_MAX_TOKENS_SAFETY_MULTIPLIER (kept a literal to avoid a config->llm import cycle)

    structured_generation: StructuredGenerationParameters = Field(
        description="Structured generation parameters controlling schema-constrained output.",
        default_factory=StructuredGenerationParameters,
    )

    condition: Annotated[
        dict[str, ConditionValue] | None,
        Field(
            title="condition",
            description=(
                "Column values every generated record must start with, as a mapping or JSON object "
                '(for example ``{"state": "CA"}``). The columns must be the leading training '
                "columns, in order. Tabular generation emits one record per completion; grouped "
                "generation prefixes the first record of each group. Not compatible with structured "
                "generation or time-series mode."
            ),
        ),
    ] = None

    trajectory: TrajectoryParameters | None = Field(
        default=None,
        description="Per-group, optionally per-step, condition values for time-series generation.",
    )

    requests: list[GenerationRequest] | None = Field(
        default=None,
        description=(
            "Conditional generation requests run in one engine session, each with its own prefix, "
            "constraints, and count. Output records carry a request_id column. Tabular and grouped modes only."
        ),
    )

    allow_unseen_values: Annotated[
        bool,
        Field(
            title="allow_unseen_values",
            description=(
                "Let a request's prefix use values never seen in training: an unseen category, or a number "
                "outside the training range. The request is served with a warning, because the outputs are "
                "unvalidated extrapolation, at the user's own risk. Constraints (grammar or rejection) still "
                "refuse such values, because the grammar only lists training values."
            ),
        ),
    ] = False

    seed: Annotated[
        int | None,
        Field(
            title="seed",
            description="Seed for the vLLM engine's sampling random number generator. None keeps vLLM's default.",
        ),
    ] = None

    cap_record_tokens: Annotated[
        bool,
        Field(
            title="cap_record_tokens",
            description=(
                "Cap completions that hold a single record (tabular ``condition`` and per-step "
                "``trajectory`` generation) at the longest training record times ``max_tokens_multiplier``."
            ),
        ),
    ] = True

    # TODO: We will merge this with `timestamp_validation_mode` described in the MR !5153
    enforce_timeseries_fidelity: Annotated[
        bool,
        Field(
            title="enforce_timeseries_fidelity",
            description="Enforce time-series fidelity by enforcing order, intervals, start and end times of the records.",
        ),
    ] = False

    validation: ValidationParameters = Field(
        description="Validation parameters controlling validation logic and automatic fixes when parsing LLM output and converting to tabular data.",
        default_factory=ValidationParameters,
    )

    attention_backend: Annotated[
        str | None,
        Field(
            title="attention_backend",
            description=(
                "The attention backend for the vLLM engine. Common values: 'FLASHINFER', "
                "'FLASH_ATTN', 'TRITON_ATTN', 'FLEX_ATTENTION'. "
                "If ``None`` or 'auto', vLLM will auto-select the best available backend."
            ),
        ),
    ] = "auto"

    parameter_aliases: ClassVar[Mapping[str, str]] = {
        "use_structured_generation": "structured_generation.enabled",
        "structured_generation_backend": "structured_generation.backend",
        "structured_generation_schema_method": "structured_generation.schema_method",
        "structured_generation_use_single_sequence": "structured_generation.use_single_sequence",
    }

    @model_validator(mode="before")
    @classmethod
    def _migrate_legacy_structured_generation_fields(cls, data: Any) -> Any:
        if not isinstance(data, Mapping):
            return data
        return ParameterSchema.from_model(cls).normalize_aliases(data)

    @field_validator("condition", mode="before")
    @classmethod
    def _parse_condition_json(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"generation.condition must be a JSON object, got {value!r}") from exc

    @model_validator(mode="after")
    def _validate_condition(self) -> Self:
        if self.condition is None:
            return self
        if not self.condition:
            raise ParameterError("generation.condition must name at least one column, or be omitted.")
        if self.structured_generation.enabled:
            raise ParameterError(
                "generation.condition is not compatible with structured generation. "
                "Set generation.structured_generation.enabled=False."
            )
        return self

    @model_validator(mode="after")
    def _validate_trajectory(self) -> Self:
        if self.trajectory is not None and self.condition is not None:
            raise ParameterError(
                "generation.trajectory and generation.condition cannot both be set. "
                "Put static condition columns in the trajectory file instead."
            )
        return self

    @model_validator(mode="after")
    def _validate_requests(self) -> Self:
        if self.requests is None:
            return self
        if not self.requests:
            raise ParameterError("generation.requests must contain at least one request, or be omitted.")
        if self.condition is not None or self.trajectory is not None:
            raise ParameterError("generation.requests cannot be combined with generation.condition or trajectory.")
        if self.structured_generation.enabled:
            raise ParameterError(
                "generation.requests sets enforcement per request; leave structured_generation.enabled=False."
            )
        ids = [request.id for request in self.requests]
        if len(ids) != len(set(ids)):
            raise ParameterError("generation.requests ids must be unique.")
        return self

    @property
    def use_structured_generation(self) -> bool:
        """Deprecated flat alias for ``structured_generation.enabled``."""
        warnings.warn(
            "use_structured_generation is deprecated; use structured_generation.enabled instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.structured_generation.enabled

    @use_structured_generation.setter
    def use_structured_generation(self, value: bool) -> None:
        warnings.warn(
            "use_structured_generation is deprecated; use structured_generation.enabled instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.structured_generation.enabled = value

    @property
    def structured_generation_backend(self) -> StructuredGenerationBackend:
        """Deprecated flat alias for ``structured_generation.backend``."""
        warnings.warn(
            "structured_generation_backend is deprecated; use structured_generation.backend instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.structured_generation.backend

    @structured_generation_backend.setter
    def structured_generation_backend(self, value: StructuredGenerationBackend) -> None:
        warnings.warn(
            "structured_generation_backend is deprecated; use structured_generation.backend instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.structured_generation.backend = value

    @property
    def structured_generation_schema_method(self) -> StructuredGenerationSchemaMethod:
        """Deprecated flat alias for ``structured_generation.schema_method``."""
        warnings.warn(
            "structured_generation_schema_method is deprecated; use structured_generation.schema_method instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.structured_generation.schema_method

    @structured_generation_schema_method.setter
    def structured_generation_schema_method(self, value: StructuredGenerationSchemaMethod) -> None:
        warnings.warn(
            "structured_generation_schema_method is deprecated; use structured_generation.schema_method instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.structured_generation.schema_method = value

    @property
    def structured_generation_use_single_sequence(self) -> bool:
        """Deprecated flat alias for ``structured_generation.use_single_sequence``."""
        warnings.warn(
            "structured_generation_use_single_sequence is deprecated; use structured_generation.use_single_sequence instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.structured_generation.use_single_sequence

    @structured_generation_use_single_sequence.setter
    def structured_generation_use_single_sequence(self, value: bool) -> None:
        warnings.warn(
            "structured_generation_use_single_sequence is deprecated; use structured_generation.use_single_sequence instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        self.structured_generation.use_single_sequence = value
