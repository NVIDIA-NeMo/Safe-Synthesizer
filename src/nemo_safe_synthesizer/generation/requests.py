# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validation and schema constraints for ``generation.requests``."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..config.generate import GenerationRequest, RequestConstraint
from ..errors import GenerationError, ParameterError
from .conditional_prompting import build_condition_prefix
from .timeseries_prompting import _coerce_prefix_value

__all__ = [
    "PreparedRequest",
    "RequestRejected",
    "conditioned_first",
    "constrain_schema",
    "prepare_request",
    "reorder_schema",
]


class RequestRejected(ValueError):
    """A request that cannot be served by the trained artifact; ``reason`` is reported, not raised."""


@dataclass
class PreparedRequest:
    """A validated request: its constrained schema and optional prefix."""

    request: GenerationRequest
    schema: dict[str, Any]
    prefix: str | None
    notes: list[str] = field(default_factory=list)
    unseen_columns: list[str] = field(default_factory=list)
    """Prefix columns whose value was never seen in training (served with ``allow_unseen_values``)."""

    @property
    def uses_grammar(self) -> bool:
        return self.request.enforce == "grammar" and bool(self.request.constraints)


def _types(column_schema: Mapping[str, Any]) -> list[str]:
    value = column_schema.get("type")
    if isinstance(value, str):
        return [value]
    return list(value) if isinstance(value, list) else []


def _constrain_enum(column: str, column_schema: dict[str, Any], values: list[Any]) -> dict[str, Any]:
    existing = column_schema.get("enum")
    if isinstance(existing, list):
        allowed = [
            candidate
            for candidate in existing
            if any(candidate == value or str(candidate) == str(value) for value in values)
        ]
        unseen = [
            value
            for value in values
            if not any(candidate == value or str(candidate) == str(value) for candidate in existing)
        ]
        if unseen:
            raise RequestRejected(f"column {column!r}: values {unseen} were not seen in training")
        return {"enum": allowed}
    types = _types(column_schema)
    if "integer" in types or "number" in types:
        low, high = column_schema.get("minimum"), column_schema.get("maximum")
        coerced = [float(value) if "number" in types else int(value) for value in values]
        outside = [
            value for value in coerced if (low is not None and value < low) or (high is not None and value > high)
        ]
        if outside:
            raise RequestRejected(f"column {column!r}: values {outside} are outside the training range [{low}, {high}]")
        return {"enum": coerced}
    return {"enum": [str(value) for value in values]}


def _constrain_range(
    column: str, column_schema: dict[str, Any], constraint: RequestConstraint, enforce: str
) -> tuple[dict[str, Any], list[str]]:
    assert constraint.minimum is not None and constraint.maximum is not None
    notes: list[str] = []
    existing = column_schema.get("enum")
    if isinstance(existing, list):
        numeric = [value for value in existing if isinstance(value, int | float) and not isinstance(value, bool)]
        kept = [value for value in numeric if constraint.minimum <= value <= constraint.maximum]
        if not kept:
            raise RequestRejected(
                f"column {column!r}: no training value lies in [{constraint.minimum}, {constraint.maximum}]"
            )
        return {"enum": kept}, notes
    types = _types(column_schema)
    if not ("integer" in types or "number" in types):
        raise RequestRejected(f"column {column!r}: range constraints need a numeric column")
    low, high = column_schema.get("minimum"), column_schema.get("maximum")
    new_low: float = constraint.minimum if low is None else max(constraint.minimum, low)
    new_high: float = constraint.maximum if high is None else min(constraint.maximum, high)
    if "integer" in types:
        new_low, new_high = math.ceil(new_low), math.floor(new_high)
    if new_low > new_high:
        raise RequestRejected(
            f"column {column!r}: [{constraint.minimum}, {constraint.maximum}] is outside the training range [{low}, {high}]"
        )
    if (new_low, new_high) != (constraint.minimum, constraint.maximum):
        notes.append(f"column {column!r}: range clipped to the training range [{new_low}, {new_high}]")
    if "integer" not in types and enforce == "grammar":
        raise RequestRejected(f"column {column!r}: decimal ranges cannot be enforced by grammar; use enforce='reject'")
    constrained = {key: value for key, value in column_schema.items() if key not in {"minimum", "maximum"}}
    return constrained | {"minimum": new_low, "maximum": new_high}, notes


def constrain_schema(
    schema: Mapping[str, Any], constraints: Mapping[str, RequestConstraint], enforce: str = "grammar"
) -> tuple[dict[str, Any], list[str]]:
    """Return a copy of ``schema`` narrowed by ``constraints``.

    Raises:
        RequestRejected: If a constraint names an unknown column, an unseen
            category, a range disjoint from the training range, or a decimal
            range under grammar enforcement.
    """
    constrained = copy.deepcopy(dict(schema))
    properties = constrained["properties"]
    notes: list[str] = []
    for column, constraint in constraints.items():
        if column not in properties:
            raise RequestRejected(f"column {column!r} is not in the trained schema")
        if constraint.enum is not None:
            properties[column] = _constrain_enum(column, properties[column], list(constraint.enum))
        else:
            properties[column], column_notes = _constrain_range(column, properties[column], constraint, enforce)
            notes += column_notes
    return constrained, notes


def conditioned_first(columns: list[str], first: list[str]) -> list[str]:
    """``columns`` reordered so the known columns of ``first`` lead, in that order."""
    lead = [column for column in dict.fromkeys(first) if column in columns]
    return [*lead, *(column for column in columns if column not in lead)]


def reorder_schema(schema: Mapping[str, Any], columns: list[str]) -> dict[str, Any]:
    """A copy of ``schema`` whose properties (and required list) follow ``columns``."""
    reordered = copy.deepcopy(dict(schema))
    properties = reordered["properties"]
    reordered["properties"] = {column: properties[column] for column in columns if column in properties}
    if "required" in reordered:
        required = set(reordered["required"])
        reordered["required"] = [column for column in reordered["properties"] if column in required]
    return reordered


def prepare_request(
    request: GenerationRequest,
    schema: Mapping[str, Any],
    columns: list[str],
    *,
    any_order: bool = False,
    allow_unseen: bool = False,
) -> PreparedRequest:
    """Validate a request against the trained schema and build its prefix and constrained schema.

    Args:
        request: The request.
        schema: The trained schema.
        columns: Training column order.
        any_order: The adapter was trained on shuffled column orders, so the
            request's columns are moved first: prefix columns, then constrained
            columns. The prefix, grammar, and validation all follow that order.
        allow_unseen: Default for ``request.allow_unseen_values``. Prefix values
            never seen in training are then served with a note instead of
            rejected, and validation accepts exactly the requested value.

    Raises:
        RequestRejected: With the reason, if the artifact cannot serve the request.
    """
    if request.allow_unseen_values is not None:
        allow_unseen = request.allow_unseen_values
    if any_order:
        columns = conditioned_first(columns, [*request.prefix, *request.constraints])
        schema = reorder_schema(schema, columns)
    constrained, notes = constrain_schema(schema, request.constraints, request.enforce)
    prefix = None
    unseen_columns: list[str] = []
    if request.prefix:
        try:
            prefix = build_condition_prefix(
                columns=columns, schema=schema, condition=request.prefix, allow_unseen=allow_unseen
            )
        except (ParameterError, GenerationError) as exc:
            raise RequestRejected(str(exc)) from exc
        # Validation also checks the prefixed columns against their fixed values.
        for column, value in request.prefix.items():
            try:
                constrained["properties"][column] = _constrain_enum(column, constrained["properties"][column], [value])
            except RequestRejected as exc:
                if not allow_unseen:
                    raise
                constrained["properties"][column] = {"enum": [_coerce_prefix_value(schema, column, value)]}
                unseen_columns.append(column)
                notes.append(f"{exc}; served with allow_unseen_values, so the outputs are unvalidated extrapolation")
    return PreparedRequest(
        request=request, schema=constrained, prefix=prefix, notes=notes, unseen_columns=unseen_columns
    )
