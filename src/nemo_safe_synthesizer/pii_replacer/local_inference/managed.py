# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve where LLM-assisted PII planning runs, and scope a managed local vLLM server to one planning pass."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from urllib.parse import urlparse

from ...config.column_classification import ColumnClassificationParameters
from ...config.inference_environment import ENDPOINT_ENV, KEY_ENV, LOCAL_PROFILE_ENV, InferenceEnvironment, nonblank
from ...defaults import DEFAULT_NSS_INFERENCE_LOCAL_MODEL
from ...errors import ParameterError
from ...observability import get_logger
from ..llm_client import (
    InferenceSettings,
    configured_model_id,
    endpoint_inference_settings,
    is_loopback_host,
    merge_request_options,
)
from .profile import LocalVllmProfile, bundled_profile_for_model, bundled_profile_names, load_profile
from .server import DEFAULT_HOST, LocalVllmServer

logger = get_logger(__name__)

__all__ = [
    "LOCAL_PROFILE_ENV",
    "InvalidLocalServerSettingsError",
    "LocalServerRequest",
    "planning_inference_settings",
    "resolve_planning_inference",
]


class InvalidLocalServerSettingsError(ParameterError):
    """The managed local server's profile, address, or model settings are invalid."""


@dataclass(frozen=True, slots=True)
class LocalServerRequest:
    """Validated settings for one managed local server launch and the planner that calls it."""

    profile: LocalVllmProfile
    """Model and engine settings to serve."""

    host: str
    """Loopback host the server binds."""

    port: int | None
    """Port from ``NSS_INFERENCE_ENDPOINT``, or ``None`` to choose a free port."""

    timeout_seconds: float
    """Per-request planner timeout: ``NSS_INFERENCE_TIMEOUT``, else the profile's ``request_timeout_seconds``."""

    request_options: Mapping[str, object] = field(default_factory=dict)
    """Chat-completions fields: the profile's, overridden field by field by ``NSS_INFERENCE_REQUEST_OPTIONS``."""


def _managed_address(endpoint: str | None) -> tuple[str, int | None]:
    """Return the host and port the managed server listens on.

    An unset endpoint selects a free loopback port. A set endpoint must be a
    plain-HTTP loopback URL with an explicit port and the ``/v1`` path that
    vLLM serves.
    """
    if endpoint is None:
        return DEFAULT_HOST, None
    expected_form = "an http:// loopback URL with a port and /v1 path, such as http://127.0.0.1:8000/v1"
    try:
        parsed = urlparse(endpoint)
        host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        # Raised for malformed bracketed IPv6 hosts and non-numeric ports.
        raise InvalidLocalServerSettingsError(
            f"With {LOCAL_PROFILE_ENV}, NSS_INFERENCE_ENDPOINT must be {expected_form}"
        ) from exc
    if parsed.scheme != "http" or host is None or not is_loopback_host(host):
        raise InvalidLocalServerSettingsError(
            f"{LOCAL_PROFILE_ENV} starts the PII inference server on this machine, so "
            f"NSS_INFERENCE_ENDPOINT must be unset or {expected_form}"
        )
    has_extras = parsed.username or parsed.password or parsed.params or parsed.query or parsed.fragment
    if port is None or parsed.path.rstrip("/") != "/v1" or has_extras:
        raise InvalidLocalServerSettingsError(
            f"With {LOCAL_PROFILE_ENV}, NSS_INFERENCE_ENDPOINT must be {expected_form}"
        )
    # vLLM listens on IPv4 for "localhost", but name resolution may list ::1 first, which would make the
    # port-in-use check probe the wrong address.
    return ("127.0.0.1" if host.casefold() == "localhost" else host), port


def _check_model_names(
    config: ColumnClassificationParameters, environment: InferenceEnvironment, profile: LocalVllmProfile
) -> None:
    served = profile.served_name
    conflicts: list[str] = []
    configured = nonblank(config.model_id)
    if configured is not None and configured != served:
        conflicts.append(f"column_classification.model_id is {configured!r}")
    env_model = environment.model_id
    if env_model is not None and env_model != served:
        conflicts.append(f"NSS_INFERENCE_MODEL is {env_model!r}")
    if conflicts:
        raise InvalidLocalServerSettingsError(
            f"The local inference profile serves {served!r}, but {' and '.join(conflicts)}. "
            "Remove the conflicting model setting or set it to the served name."
        )


def _explicit_profile(reference: str) -> LocalVllmProfile:
    try:
        return load_profile(reference)
    except ParameterError as exc:
        raise InvalidLocalServerSettingsError(str(exc)) from exc


def _bundled_profile(config: ColumnClassificationParameters, environment: InferenceEnvironment) -> LocalVllmProfile:
    """Return the bundled profile for the configured model, or for the default local model."""
    model_id = configured_model_id(config, environment) or DEFAULT_NSS_INFERENCE_LOCAL_MODEL
    profile = bundled_profile_for_model(model_id)
    if profile is None:
        served = ", ".join(sorted(load_profile(name).served_name for name in bundled_profile_names()))
        raise InvalidLocalServerSettingsError(
            f"No inference endpoint is set, so NSS runs {model_id!r} in a local vLLM server, but no bundled "
            f"profile serves it (bundled: {served}). Set NSS_INFERENCE_ENDPOINT to a service that serves the "
            f"model, or set {LOCAL_PROFILE_ENV} to a profile YAML for it."
        )
    return profile


def _settings_to_resolve(
    config: ColumnClassificationParameters,
    environ: Mapping[str, str] | None,
    inference: InferenceEnvironment | None,
) -> tuple[ColumnClassificationParameters, InferenceEnvironment]:
    """Return the settings to resolve: ``inference`` when passed in code, else the ``NSS_INFERENCE_*`` variables.

    A model passed in code wins over ``config.model_id``, because it has to be one the endpoint passed with it
    serves.
    """
    if inference is None:
        return config, InferenceEnvironment.from_environ(environ)
    if inference.model_id is None:
        return config, inference
    return config.model_copy(update={"model_id": None}), inference


def resolve_planning_inference(
    config: ColumnClassificationParameters,
    *,
    environ: Mapping[str, str] | None = None,
    inference: InferenceEnvironment | None = None,
) -> LocalServerRequest | InferenceSettings:
    """Resolve where LLM-assisted planning runs, without launching anything.

    Preflight and plan discovery both call this, and it reads the
    ``NSS_INFERENCE_*`` settings through ``InferenceEnvironment``. An explicit
    ``NSS_INFERENCE_LOCAL_PROFILE`` always selects a managed server, and any
    configured model must match it. Without a profile, an explicit
    ``NSS_INFERENCE_ENDPOINT`` selects that endpoint and no managed server.
    With neither, the configured model (``column_classification.model_id``, then
    ``NSS_INFERENCE_MODEL``, then ``DEFAULT_NSS_INFERENCE_LOCAL_MODEL``)
    selects the bundled profile to run. Settings passed as ``inference``
    follow the same rules in place of the variables, except that a model
    named there wins over ``column_classification.model_id``.

    Args:
        config: Persisted LLM behavior from ``column_classification``.
        environ: Environment mapping to read; defaults to ``os.environ``.
        inference: Settings passed in code. With them, no ``NSS_INFERENCE_*``
            variable is read.

    Returns:
        A ``LocalServerRequest`` for a managed local server, or the
        ``InferenceSettings`` for an explicit endpoint.

    Raises:
        InvalidRequestSettingsError: If ``NSS_INFERENCE_TIMEOUT`` or
            ``NSS_INFERENCE_REQUEST_OPTIONS`` is invalid.
        InvalidLocalServerSettingsError: If the profile is invalid,
            ``NSS_INFERENCE_ENDPOINT`` is not a usable loopback address, a
            configured model differs from an explicit profile, or no bundled
            profile serves the model.
        MissingInferenceModelError: If an explicit endpoint has no model ID.
        ParameterError: If an explicit endpoint is invalid.
    """
    return _planning_inference(*_settings_to_resolve(config, environ, inference))


def _planning_inference(
    config: ColumnClassificationParameters, environment: InferenceEnvironment
) -> LocalServerRequest | InferenceSettings:
    """Resolve where planning runs from already-read settings; see ``resolve_planning_inference``."""
    reference = environment.local_profile
    if reference is None and environment.endpoint is not None:
        return endpoint_inference_settings(config, environment)
    if reference is not None:
        profile = _explicit_profile(reference)
        _check_model_names(config, environment, profile)
    else:
        profile = _bundled_profile(config, environment)
    host, port = _managed_address(environment.endpoint)
    timeout = environment.timeout_seconds
    return LocalServerRequest(
        profile=profile,
        host=host,
        port=port,
        timeout_seconds=profile.request_timeout_seconds if timeout is None else timeout,
        request_options=merge_request_options(profile.request_options, environment.request_options),
    )


def _log_external_destination(endpoint_url: str) -> None:
    """Tell the user where planning sends column samples when an endpoint is set.

    The endpoint is already validated, so it has no credentials; only its host
    and port are logged.
    """
    parsed = urlparse(endpoint_url)
    if is_loopback_host(parsed.hostname):
        logger.user.info(f"PII planning sends column samples to the local server at {parsed.netloc}")
    else:
        logger.user.info(f"PII planning sends column samples to {parsed.netloc}")


@contextmanager
def planning_inference_settings(
    config: ColumnClassificationParameters,
    *,
    environ: Mapping[str, str] | None = None,
    inference: InferenceEnvironment | None = None,
) -> Iterator[InferenceSettings]:
    """Yield the inference settings for one LLM planning pass.

    For an explicit endpoint (see ``resolve_planning_inference``), this
    yields its settings. Otherwise it starts a ``LocalVllmServer``, yields
    settings that point at that server, and stops the server when the block
    exits. The server therefore never outlives planning, and its GPU memory is
    free before replacement or training.

    Args:
        config: Persisted LLM behavior from ``column_classification``.
        environ: Environment mapping to read, and the environment a managed
            server starts in; defaults to ``os.environ``.
        inference: Settings passed in code. With them, no ``NSS_INFERENCE_*``
            variable is read; a managed server still starts in ``environ``.

    Yields:
        Settings the planner sends its requests with.

    Raises:
        ParameterError: If the inference settings are invalid, or the managed
            server cannot run on this machine.
        GenerationError: If the managed server fails to start.
    """
    runtime_env = os.environ if environ is None else environ
    config, environment = _settings_to_resolve(config, runtime_env, inference)
    planning = _planning_inference(config, environment)
    if isinstance(planning, InferenceSettings):
        _log_external_destination(planning.endpoint_url)
        yield planning
        return
    if environment.api_key is not None:
        logger.user.warning(
            f"{KEY_ENV} is set, but PII planning runs in a local vLLM server, which uses its own key, so it is "
            f"ignored. Set {ENDPOINT_ENV} to send planning requests to a remote service instead."
        )
    logger.user.info(
        f"PII planning runs {planning.profile.served_name!r} in a local vLLM server; "
        "column samples stay on this machine"
    )
    with LocalVllmServer(
        planning.profile,
        host=planning.host,
        port=planning.port,
        environ=runtime_env,
        request_options=planning.request_options,
    ) as server:
        yield server.inference_settings(max_workers=config.max_workers, timeout_seconds=planning.timeout_seconds)
