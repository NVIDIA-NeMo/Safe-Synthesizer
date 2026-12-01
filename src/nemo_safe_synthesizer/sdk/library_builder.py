# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Executable pipeline for Safe Synthesizer."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import pandas as pd

from ..cli.artifact_structure import Workdir, _DatasetDir
from ..config import (
    SafeSynthesizerParameters,
)
from ..config.evaluation_report_data import EvaluationReportData
from ..config.inference_environment import InferenceEnvironment
from ..config.unknown_fields import UnknownFieldBehavior, normalize_unknown_fields
from ..configurator.parameters import Parameters
from ..data_processing.dataset_profile import (
    ColumnProfile,
    DatasetProfile,
    Dtype,
    apply_dtypes,
    column_as_text,
    datetimes_to_text,
    format_for_output,
    restore_input_dtypes,
    retype_replaced_columns,
    strptime_pattern,
)
from ..defaults import PII_REPLACEMENT_PLAN_FILENAME, RESOLVED_CONFIG_FILENAME
from ..errors import InternalError, ParameterError
from ..llm.utils import get_device_name
from ..observability import LogCategory, configure_logging_from_workdir, get_logger, initialize_observability, traced
from ..package_info import __version__
from ..telemetry import (
    DeploymentTypeEnum,
    NSSTrainingAndGenerationEvent,
    RunStageEnum,
    TaskStatusEnum,
    TelemetryHandler,
    _deployment_type,
    _telemetry_enabled,
    bucket_columns,
    bucket_records,
    sanitize_locale_for_telemetry,
    sanitize_model_for_telemetry,
)
from .config_builder import ConfigBuilder

logger = get_logger(__name__)

if TYPE_CHECKING:
    from ..config.replace_pii import ReplacePiiConfig
    from ..evaluation.evaluator import Evaluator
    from ..generation.backend import GeneratorBackend
    from ..llm.metadata import ModelMetadata
    from ..pii_replacer import TransformResult
    from ..preflight import PreflightReport
    from ..results import SafeSynthesizerResults
    from ..training.backend import TrainingBackend


def _direct_parameter_values(params: Parameters) -> Iterator[tuple[str, object]]:
    for item in params._iter_parameters(recursive=False):
        yield next(iter(item.items()))


def _default_drift_paths(saved_model: Parameters, default_model: Parameters, prefix: str = "") -> list[str]:
    paths: list[str] = []
    default_values = dict(_direct_parameter_values(default_model))
    for field_name, saved_value in _direct_parameter_values(saved_model):
        default_value = default_values[field_name]
        field_path = f"{prefix}.{field_name}" if prefix else field_name

        saved_attr = saved_model.__dict__[field_name]
        default_attr = default_model.__dict__[field_name]
        if isinstance(saved_attr, Parameters) and isinstance(default_attr, Parameters):
            paths.extend(_default_drift_paths(saved_attr, default_attr, field_path))
        elif saved_value != default_value:
            paths.append(field_path)
    return paths


def _warn_for_saved_default_drift(saved_config: SafeSynthesizerParameters) -> None:
    """Warn when saved materialized values differ from current defaults."""
    current_defaults = SafeSynthesizerParameters()
    for path in _default_drift_paths(saved_config, current_defaults):
        logger.user.warning(
            f"Saved run config value at {path} is non-default; preserving saved value.",
            extra={"config_path": path},
        )


def _migrate_saved_holdout_count(saved_config_input: Any, dataset_dir: _DatasetDir) -> Any:
    """Replace a saved row-count ``data.holdout`` with the fraction the cached split holds out.

    Runs trained before ``data.holdout`` became a fraction can save a row count
    such as 500, which no longer validates. Evaluation reads the cached split,
    so those runs can still resume. Without the cached split, the data would be
    split again with a row count, so the load is rejected.
    """
    if not isinstance(saved_config_input, dict) or not isinstance(data := saved_config_input.get("data"), dict):
        return saved_config_input
    holdout = data.get("holdout")
    if isinstance(holdout, bool) or not isinstance(holdout, int | float) or holdout < 1:
        return saved_config_input
    if dataset_dir.training.exists():
        # Imported here: pyarrow comes only with the engine extra.
        import pyarrow.parquet as pq

        n_train = pq.ParquetFile(dataset_dir.training).metadata.num_rows
        n_test = pq.ParquetFile(dataset_dir.test).metadata.num_rows if dataset_dir.test.exists() else 0
    elif dataset_dir.legacy_training.exists():
        legacy_test = dataset_dir.legacy_test
        n_train = len(pd.read_csv(dataset_dir.legacy_training, usecols=[0]))
        n_test = (
            len(pd.read_csv(legacy_test, usecols=[0])) if legacy_test.exists() and legacy_test.stat().st_size > 0 else 0
        )
    else:
        raise ParameterError(
            f"The saved run config sets data.holdout to the row count {holdout:g}, and the cached train/test split "
            "is missing, so the data would have to be split again. Holdout row counts are no longer supported, "
            "so retrain with a fraction such as 0.05."
        )
    fraction = n_test / (n_train + n_test)
    logger.user.warning(
        f"Saved run config sets data.holdout to the row count {holdout:g}, which is no longer supported. "
        f"Resuming with the cached train/test split, which holds out {fraction:.4g} of the records.",
        extra={"config_path": "data.holdout"},
    )
    return {**saved_config_input, "data": {**data, "holdout": fraction}}


def _pii_plan_source(config: ReplacePiiConfig) -> str:
    """Return whether the PII replacement plan is auto-discovered or user-supplied.

    Call this before planning: resolution replaces ``"auto_discovery"`` with the
    discovered plan. A plan file is loaded into an inline plan when the config is
    validated, so files and inline plans are both ``"provided"``.
    """
    return "auto_discovery" if config.is_auto_discovery else "provided"


def _pii_planning_llm_usage(
    config: ReplacePiiConfig, plan_source: str, inference: InferenceEnvironment | None
) -> tuple[str, str]:
    """Return the telemetry ``(mode, model)`` labels for LLM-assisted PII planning.

    Resolves where planning runs the same way plan discovery does, including
    settings passed as ``SafeSynthesizer(inference=...)``, without launching a
    server. The model goes through the same
    ``sanitize_model_for_telemetry`` check as ``training.pretrained_model``, so
    local model paths are reported as ``"local_path"``, and a repo ID the
    telemetry schema does not accept is reported as ``"other"``. A local server reports
    its profile's ``model_id`` rather than its served name, which can be any label.
    """
    if plan_source != "auto_discovery":
        return "none", "undefined"

    from ..pii_replacer.local_inference import LocalServerRequest, resolve_planning_inference

    try:
        resolved = resolve_planning_inference(config.llm, inference=inference)
    except ValueError:
        # ParameterError is a ValueError; a malformed endpoint URL raises a plain ValueError from urlparse.
        return "invalid", "undefined"
    if isinstance(resolved, LocalServerRequest):
        return "local", sanitize_model_for_telemetry(resolved.profile.model_id)
    return "endpoint", sanitize_model_for_telemetry(resolved.model_id)


def _build_telemetry_event(
    ss: SafeSynthesizer, status: TaskStatusEnum, task: str = "run"
) -> NSSTrainingAndGenerationEvent:
    """Build a telemetry event from the current pipeline state."""
    cfg = ss._nss_config

    duration = time.monotonic() - ss._total_start if ss._total_start is not None else -1.0

    num_records = -1
    sqs = -1.0
    dps = -1.0
    # Only run() sets results, so a replace_pii() event must not report results left by an earlier run().
    if task != "replace_pii" and hasattr(ss, "results") and ss.results is not None:
        summary = ss.results.summary
        if summary.num_valid_records is not None:
            num_records = summary.num_valid_records
        if summary.synthetic_data_quality_score is not None:
            sqs = summary.synthetic_data_quality_score
        if summary.data_privacy_score is not None:
            dps = summary.data_privacy_score

    replace_pii_config = cfg.replace_pii if cfg is not None else None
    replace_pii = replace_pii_config is not None
    pii_sampler_backend = "undefined"
    pii_plan_source = "undefined"
    pii_columns_bucket = "undefined"
    pii_locale = "undefined"
    pii_planning_llm_mode = "undefined"
    pii_planning_llm_model = "undefined"
    if replace_pii_config is not None:
        pii_sampler_backend = replace_pii_config.sampler.backend.value
        if replace_pii_config.inline_plan is not None:
            pii_columns_bucket = bucket_columns(len(replace_pii_config.inline_plan.columns_to_replace))
        pii_locale = sanitize_locale_for_telemetry(replace_pii_config.locale)
        # Planning rewrites replacement_plan to the resolved inline plan, so prefer the source recorded beforehand.
        # A config loaded from a save path was already resolved by an earlier run, so its source is unknown.
        if ss._pii_plan_source is not None or not ss._loaded_from_save_path:
            pii_plan_source = ss._pii_plan_source or _pii_plan_source(replace_pii_config)
            pii_planning_llm_mode, pii_planning_llm_model = _pii_planning_llm_usage(
                replace_pii_config, pii_plan_source, ss._inference
            )
    dp_enabled = cfg is not None and cfg.privacy is not None and cfg.privacy.dp_enabled
    ts_enabled = cfg is not None and cfg.time_series.is_timeseries
    group_by = cfg is not None and cfg.data.group_training_examples_by is not None
    model = sanitize_model_for_telemetry(cfg.training.pretrained_model if cfg is not None else None)

    records_bucket = "undefined"
    columns_bucket = "undefined"
    if isinstance(ss._data_source, pd.DataFrame):
        records_bucket = bucket_records(len(ss._data_source))
        columns_bucket = bucket_columns(len(ss._data_source.columns))

    if status == TaskStatusEnum.COMPLETED:
        failed_stage = "none"
    else:
        failed_stage = ss._stage.value if ss._stage is not None else "undefined"

    gpu = get_device_name()

    return NSSTrainingAndGenerationEvent(
        task=task,
        task_status=status,
        failed_stage=failed_stage,
        deployment_type=ss._deployment_type,
        job_duration_sec=duration,
        num_records_generated=num_records,
        replace_pii_enabled=replace_pii,
        pii_sampler_backend=pii_sampler_backend,
        pii_plan_source=pii_plan_source,
        pii_replaced_columns_bucket=pii_columns_bucket,
        pii_locale=pii_locale,
        pii_planning_llm_mode=pii_planning_llm_mode,
        pii_planning_llm_model=pii_planning_llm_model,
        differential_privacy_enabled=dp_enabled,
        time_series_enabled=ts_enabled,
        group_by_enabled=group_by,
        input_records_bucket=records_bucket,
        input_columns_bucket=columns_bucket,
        synthetic_quality_score=sqs,
        data_privacy_score=dps,
        model=model,
        gpu=gpu,
    )


def _emit_nss_telemetry(ss: SafeSynthesizer, status: TaskStatusEnum, task: str = "run") -> None:
    """Enqueue and immediately flush a single telemetry event. Never raises."""
    try:
        if not ss._emit_telemetry:
            return
        event = _build_telemetry_event(ss, status, task)
        handler = TelemetryHandler(source_client_version=__version__)
        handler.enqueue(event)
        handler.stop()  # Flushes the queue and sends
    except Exception:  # noqa: BLE001
        pass  # Telemetry is best-effort; never disrupt the pipeline


def _has_input_shape(dataframe: pd.DataFrame, source_text: pd.DataFrame) -> bool:
    """Return whether ``source_text`` has the columns and row count of ``dataframe``."""
    return list(source_text.columns) == list(dataframe.columns) and len(source_text) == len(dataframe)


def _restore_unchanged_text(
    original: pd.DataFrame,
    transformed: pd.DataFrame,
    source_text: pd.DataFrame,
) -> pd.DataFrame:
    """Return ``transformed`` with every cell that replacement left unchanged taken from ``source_text``.

    Columns are matched by name. A column ``source_text`` lacks keeps its transformed values, such as a
    date the typed read combined from separate date and time columns with ``parse_dates``.

    Example:
        A ZIP code column read as integers holds ``2054`` for the file's ``"02054"``. Replacement
        leaves it unchanged, so the output gets ``"02054"`` back, while replaced cells keep their
        new values.
    """
    text = source_text.set_axis(original.index)
    text_names = text.columns.tolist()
    output = transformed.copy()
    for position, name in enumerate(original.columns):
        if text_names.count(name) != 1:
            continue
        before = original.iloc[:, position]
        after = transformed.iloc[:, position]
        # Nullable dtypes compare missing values as NA, which counts as changed until filled.
        unchanged = before.eq(after).astype("boolean").fillna(False) | (before.isna() & after.isna())
        merged = after.astype(object).where(~unchanged, text.iloc[:, text_names.index(name)])
        output.isetitem(position, merged.to_numpy(dtype=object))
    return output


class SafeSynthesizer(ConfigBuilder):
    """Fluent builder and runner for Safe Synthesizer workflows.

    Extends ``ConfigBuilder`` with artifact management and stepwise
    pipeline execution.  Run all at once via ``run()``, or step by
    step::

        builder = SafeSynthesizer().with_data_source(df)
        builder.process_data().train().generate().evaluate()
        builder.save_results()
        results = builder.results

    ``train()`` uses ``HuggingFaceBackend``. ``generate()`` chooses
    ``TimeseriesBackend`` when ``config.time_series.is_timeseries`` is true and
    ``VllmBackend`` otherwise. Stepwise callers must call ``save_results()``
    themselves after ``evaluate()``; ``run()`` does this automatically.

    Args:
        config: Optional pre-built parameters that seed every
            config section.
        workdir: Explicit artifact directory layout.  When ``None``
            a default ``Workdir`` is created under ``save_path``.
        save_path: Root directory for artifacts when ``workdir``
            is not provided.  Defaults to
            ``"safe-synthesizer-artifacts"``.
        inference: PII planning inference settings. When given, they
            replace every ``NSS_INFERENCE_*`` environment variable, and
            a model named there wins over ``replace_pii.llm.model_id``.
            They are never saved to configuration or artifacts.

    Example::

        builder = (
            SafeSynthesizer()
            .with_data_source(df)
            .with_replace_pii()
            .with_train(learning_rate=0.0001)
            .with_generate(num_records=10000)
        )
        builder.run()
        results = builder.results
    """

    _workdir: Workdir | None
    """Artifact directory layout, always set to a ``Workdir`` instance after ``__init__``."""

    trainer: TrainingBackend
    """Training backend instance, populated after ``train()``."""

    generator: GeneratorBackend
    """Generation backend instance, populated after ``generate()``."""

    evaluator: Evaluator | None
    """Evaluator instance, populated after ``evaluate()`` when evaluation is enabled."""

    results: SafeSynthesizerResults
    """Final pipeline results, populated after ``evaluate()`` or ``run()``."""

    _emit_telemetry: bool
    _deployment_type: DeploymentTypeEnum

    def __init__(
        self,
        config: SafeSynthesizerParameters | None = None,
        workdir: Workdir | None = None,
        save_path: Path | str | None = None,
        emit_telemetry: bool | None = None,
        deployment_type: DeploymentTypeEnum | None = None,
        unknown_fields: UnknownFieldBehavior | None = None,
        inference: InferenceEnvironment | None = None,
    ):
        super().__init__(config=config, unknown_fields=unknown_fields)
        self._inference = inference
        self._workdir = workdir
        if self._workdir is None:
            # Create a default workdir when none provided
            # Use "default" for config_name and "data" for dataset_name as fallbacks
            self._workdir = Workdir(
                base_path=Path(save_path) if save_path else Path("safe-synthesizer-artifacts"),
                config_name="default",
                dataset_name="data",
            )
        # Initialize state for pipeline stages
        self._training_df: pd.DataFrame | None = (
            None  # The active training df that might go through transformation, eg. pii replacement
        )
        self._original_training_df: pd.DataFrame | None = (
            None  # The original training df that we save for evaluation at the end
        )
        self._test_df: pd.DataFrame | None = None
        self._column_statistics: dict | None = None
        self._pii_replacer_time: float | None = None
        # Why PII replay could not run, shown in the evaluation report; None when it ran or was turned off.
        self._pii_replay_skipped_reason: str | None = None
        self._pii_plan_source: str | None = None
        # The stage in progress, reported as failedStage when a run errors or is canceled.
        self._stage: RunStageEnum | None = None
        self._llm_metadata: ModelMetadata | None = None
        self._total_start: float | None = None
        self._loaded_from_save_path: bool = False
        self.preflight_report: PreflightReport | None = None
        self._data_processed: bool = False
        self._preflight_config_path: Path | None = None
        self._emit_telemetry: bool = emit_telemetry if emit_telemetry is not None else self._config_emit_telemetry()
        self._deployment_type: DeploymentTypeEnum = (
            deployment_type if deployment_type is not None else _deployment_type()
        )

    def _config_emit_telemetry(self) -> bool:
        """Return the current config's telemetry setting, defaulting on before resolution."""
        return _telemetry_enabled() if self._nss_config is None else self._nss_config.emit_telemetry

    def _ensure_observability(self) -> None:
        """Initialize structured logging when running via the SDK.

        The CLI path calls ``initialize_observability()`` during
        ``common_setup``.  When the SDK is used directly, the structlog
        processor chain (including table rendering) is never installed,
        so log messages that carry data in ``extra["ctx"]`` render as
        empty lines.  This method mirrors the CLI setup --
        ``configure_logging_from_workdir`` followed by
        ``initialize_observability`` -- and is idempotent: both the
        env-var configuration and the logging initialization are
        skipped on subsequent calls.
        """
        from ..observability import _INITIALIZED_OBSERVABILITY

        if _INITIALIZED_OBSERVABILITY:
            return
        assert self._workdir is not None
        configure_logging_from_workdir(self._workdir)
        initialize_observability()

    @traced("SafeSynthesizer.load_from_save_path", category=LogCategory.RUNTIME)
    def load_from_save_path(self, runtime_config: SafeSynthesizerParameters | None = None) -> SafeSynthesizer:
        """Load the Safe Synthesizer configuration from the save path.

        Loads the configuration from the source run directory's config file.
        When resuming from a trained model for generation, the source paths
        point to the parent workdir that contains the trained adapter.
        Optional ``runtime_config`` values for generation, evaluation,
        telemetry, and the unknown-field policy are applied without mutating
        the persisted train config. An explicitly set ``unknown_fields`` policy
        also controls validation of the saved config itself so legacy fields
        can be ignored for version-skew compatibility.

        Always prefers cached train/test splits from the training run to ensure
        evaluation metrics are consistent and privacy guarantees are maintained.
        Falls back to with_data_source() data only if cached files are missing.

        Returns:
            Self for method chaining.
        """
        from ..llm.metadata import ModelMetadata

        self._stage = RunStageEnum.DATA_LOADING
        self._ensure_observability()
        assert self._workdir is not None
        # Use source paths which point to parent workdir when resuming for generation
        config_file = self._workdir.source_config

        with config_file.open() as file:
            saved_config_input = json.load(file)
        saved_config_input = _migrate_saved_holdout_count(saved_config_input, self._workdir.source_dataset)
        unknown_fields_override = self._unknown_fields_override
        if runtime_config is not None and "unknown_fields" in runtime_config.model_fields_set:
            unknown_fields_override = runtime_config.unknown_fields
        if unknown_fields_override is None:
            saved_config = SafeSynthesizerParameters.model_validate(saved_config_input)
        else:
            normalized_input = (
                normalize_unknown_fields(
                    SafeSynthesizerParameters,
                    saved_config_input,
                    unknown_fields_override,
                )
                if isinstance(saved_config_input, Mapping)
                else saved_config_input
            )
            saved_config = SafeSynthesizerParameters.model_validate(normalized_input)
            saved_config = saved_config.with_config_patch({"unknown_fields": unknown_fields_override})
        _warn_for_saved_default_drift(saved_config)
        if runtime_config is not None:
            saved_config = saved_config.with_runtime_overrides(runtime_config)
        self._nss_config = saved_config
        self._unknown_fields_override = None
        self._generation_config = self._nss_config.generation
        self._evaluation_config = self._nss_config.evaluation
        self._emit_telemetry_config = self._nss_config.emit_telemetry

        # Load model metadata from the saved file (including the time-series
        # group registry) rather than creating new metadata from config.
        metadata_file = self._workdir.metadata_file
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
        logger.info(f"Loading model metadata from: {metadata_file}")
        self._llm_metadata = ModelMetadata.from_metadata_json(metadata_file, workdir=self._workdir)

        # Always prefer cached train/test splits to preserve the exact split from training.
        # This ensures evaluation metrics are consistent and privacy guarantees are maintained.
        # Only fall back to with_data_source() data if cached files are missing.
        source_dataset = self._workdir.source_dataset
        if source_dataset.training.exists() or source_dataset.legacy_training.exists():
            logger.info("Loading cached train/test split from training run")
            # The training split persists the original training split for evaluation.
            self._original_training_df, self._test_df, self._dataset_profile = _read_cached_splits(source_dataset)
            if self._test_df is None:
                logger.info("No test split loaded (holdout was disabled for this run)")
            # Mark that we have fully loaded from the saved run, including cached splits.
            self._loaded_from_save_path = True
        elif self._data_source is not None:
            logger.warning(
                "Cached dataset not found, will use provided data source. "
                "Note: A new train/test split will be created which may differ from the original training split."
            )
            # process_data() will handle the split using self._data_source
        else:
            raise ValueError(
                "Cached train/test split not found and no data source provided. "
                "Call with_data_source() before load_from_save_path(), or ensure the cached dataset exists."
            )
        return self

    @traced("SafeSynthesizer.plan_pii_replacement", category=LogCategory.RUNTIME)
    def plan_pii_replacement(self, output_path: Path | str | None = None) -> ReplacePiiConfig:
        """Resolve a PII plan and its dependency mappings from the full input dataframe.

        This plan-only workflow does not split the input or enter model
        metadata, training, generation, replacement, or evaluation stages.
        When ``output_path`` is provided, the complete NSS configuration is
        written there, and its ``replace_pii.replacement_plan``, the part to
        review, is written to ``pii_replacement_plan.yaml`` in the same directory;
        the configuration names that file, so either can be reused.

        Args:
            output_path: Optional destination for the reusable NSS configuration YAML.

        Returns:
            The dataframe-aware resolved PII replacement configuration.

        Raises:
            ParameterError: If PII replacement is disabled, no dataframe data source is
                configured, or ``output_path`` is named ``pii_replacement_plan.yaml``.
        """
        if output_path is not None and Path(output_path).name == PII_REPLACEMENT_PLAN_FILENAME:
            raise ParameterError(
                f"output_path cannot be named {PII_REPLACEMENT_PLAN_FILENAME}; NSS writes the replacement plan to that "
                "file next to the configuration"
            )
        # process_data() calls this after the frame is loaded; only a standalone call still has data to load.
        if isinstance(self._data_source, pd.DataFrame):
            self._stage = RunStageEnum.PII_PLANNING
        else:
            self._stage = RunStageEnum.DATA_LOADING
        self._ensure_observability()
        self.resolve()
        self._stage = RunStageEnum.PII_PLANNING

        config = self._nss_config
        dataframe = self._data_source
        if config is None or not isinstance(dataframe, pd.DataFrame):
            raise ParameterError("PII replacement planning requires a configured dataframe data source")
        replace_pii = config.replace_pii
        if replace_pii is None:
            raise ParameterError("PII replacement is disabled; configure replace_pii before planning")
        self._pii_plan_source = _pii_plan_source(replace_pii)

        from ..pii_replacer.planning import resolve_replacement_config

        resolved = resolve_replacement_config(
            self._with_text_dates(dataframe),
            replace_pii,
            config.data,
            config.time_series,
            inference=self._inference,
        )
        self._nss_config = config.model_copy(update={"replace_pii": resolved})
        self._replace_pii_config = resolved
        if output_path is not None:
            from ..pii_replacer.planning.io import save_config

            config_path = Path(output_path)
            plan_path = config_path.parent / PII_REPLACEMENT_PLAN_FILENAME
            save_config(self._nss_config, config_path, plan_path=plan_path)
        return resolved

    @traced("SafeSynthesizer.replace_pii", category=LogCategory.RUNTIME)
    def replace_pii(
        self,
        output_path: Path | str | None = None,
        *,
        config_output_path: Path | str | None = None,
        source_text: pd.DataFrame | None = None,
    ) -> TransformResult:
        """Replace PII in the complete configured input dataframe.

        This standalone workflow resolves planning and sampler mappings against
        the full input and replaces that same dataframe. The end-to-end
        pipeline instead resolves against the full input and replaces only its
        training split after holdout creation.

        When telemetry is enabled, emits one anonymous event with task
        ``replace_pii`` and the final status, including on failure.

        Args:
            output_path: Optional destination for the replaced data, written as
                Parquet when it ends in ``.parquet`` and as CSV otherwise.
                Parquet keeps the dataframe's column types; CSV keeps unchanged
                cells as they appeared in a CSV input (see ``source_text``).
            config_output_path: Optional destination for the complete reusable
                configuration. Its ``replace_pii.replacement_plan``, with its
                comments, is also written to
                ``pii_replacement_plan.yaml`` beside it; see
                ``plan_pii_replacement``.
            source_text: Optional copy of the input with every cell as the
                text in its source file, such as ``pd.read_csv(path, dtype=str,
                na_filter=False)``. The replaced CSV takes every cell that
                replacement left unchanged from it, so values such as ZIP code
                ``"02054"`` and ``"N/A"`` are written exactly as they appeared
                instead of as ``2054`` and an empty cell. Defaults to a text
                parse of the same bytes the input was read from when
                ``with_data_source`` was given a CSV path, URL, or ``CsvSource``.

        Returns:
            The replacement result, including aggregate statistics and the
            transformed dataframe.

        Raises:
            ParameterError: If PII replacement is disabled or invalid, no
                dataframe data source is configured, or ``source_text`` does
                not have the input's columns and row count.

        Example::

            nss = (
                SafeSynthesizer()
                .with_data_source("patients.csv")
                .with_replace_pii(
                    replacement_plan={"columns_to_replace": [{"column_name": "email", "entity_type": "email"}]},
                )
            )
            # Both paths are optional; without them nothing is written and only the result is returned.
            result = nss.replace_pii(
                "patients_pii_replaced.csv",
                config_output_path="safe-synthesizer-config.yaml",
            )
            result.transformed_df  # Emails replaced; other columns unchanged.
            result.generation_statistics.generated_replacement_count  # Distinct replacements generated.
            result.resolved_config  # The plan and sampler mappings written to the YAML file.
        """
        self._ensure_observability()
        self._total_start = time.monotonic()
        self._pii_plan_source = None
        self._stage = None
        try:
            result = self._replace_full_input_pii(output_path, config_output_path, source_text)
            _emit_nss_telemetry(self, TaskStatusEnum.COMPLETED, task="replace_pii")
        except KeyboardInterrupt:
            _emit_nss_telemetry(self, TaskStatusEnum.CANCELED, task="replace_pii")
            raise
        except Exception:
            _emit_nss_telemetry(self, TaskStatusEnum.ERROR, task="replace_pii")
            raise
        return result

    def _replace_full_input_pii(
        self,
        output_path: Path | str | None,
        config_output_path: Path | str | None,
        source_text: pd.DataFrame | None,
    ) -> TransformResult:
        # Imported here: parquet_io needs pyarrow, which only the engine extra installs.
        from ..data_processing.parquet_io import write_parquet

        resolved = self.plan_pii_replacement(output_path=config_output_path)

        config = self._nss_config
        dataframe = self._data_source
        if config is None or not isinstance(dataframe, pd.DataFrame):
            raise InternalError("PII replacement planning finished without a dataframe data source")
        if source_text is not None and not _has_input_shape(dataframe, source_text):
            raise ParameterError("source_text must have the same columns and row count as the data source")
        from ..pii_replacer import TabularPiiReplacer

        self._stage = RunStageEnum.PII_REPLACEMENT
        # Replacement reads and writes dates as text; the replaced data is an output, so its dates stay text.
        text_input = self._with_text_dates(dataframe)
        result = TabularPiiReplacer(
            resolved,
            data_config=config.data,
            time_series=config.time_series,
        ).replace(text_input)
        self._nss_config = config.model_copy(update={"replace_pii": result.resolved_config})
        self._replace_pii_config = result.resolved_config
        self._column_statistics = result.column_statistics
        self._pii_replacer_time = result.replacement_time_seconds
        typed, profile = self._replaced_with_profile(result)
        # Columns replacement left alone come back in the input's own types, with dates as text.
        in_input_types = typed
        if profile is not None:
            # Only dates read from text go back to text; a DataFrame's datetime columns keep their type.
            from_text = profile.model_copy(
                update={"columns": [column for column in profile.columns if column.from_text]}
            )
            in_input_types = datetimes_to_text(restore_input_dtypes(typed, profile), from_text)

        self._stage = RunStageEnum.SAVING
        if output_path is not None and Path(output_path).suffix.lower() == ".parquet":
            # Parquet stores column types, so the replaced frame is written in the input's types.
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            write_parquet(in_input_types, Path(output_path))
            logger.info(f"Saved PII-replaced data to {output_path}")
        elif output_path is not None:
            replacement_output_path = Path(output_path)
            replacement_output_path.parent.mkdir(parents=True, exist_ok=True)
            # The text form is parsed only now, from the bytes the input was read from, so it costs no
            # memory during planning and cannot disagree with the input if the file has since changed.
            if source_text is None and self._data_source_csv is not None:
                # Column names become text as in ``_resolve_datasource``, so a headerless file's ``0`` matches ``"0"``.
                source_text = self._data_source_csv.read_text().rename(columns=str)
                # The text read can lack columns the typed read derived, such as combined dates, but has every row.
                if len(source_text) != len(dataframe):
                    raise InternalError("the text read of the CSV data source has a different row count")
            output = (
                (typed if profile is None else format_for_output(typed, profile))
                if source_text is None
                else _restore_unchanged_text(text_input, result.transformed_df, source_text)
            )
            output.to_csv(replacement_output_path, index=False)
            logger.info(f"Saved PII-replaced data to {replacement_output_path}")
        result.transformed_df = in_input_types
        return result

    def _replaced_with_profile(self, result: TransformResult) -> tuple[pd.DataFrame, DatasetProfile | None]:
        """Return standalone replacement's records in their profile's dtypes, and the profile that describes them.

        Columns replacement rewrote get dtypes as in ``process_data``; the saved profile is not
        changed, since a standalone run trains nothing.
        """
        if self._dataset_profile is None:
            return result.transformed_df, None
        return retype_replaced_columns(
            result.transformed_df,
            self._dataset_profile,
            _replaced_columns(result),
            date_patterns=_plan_date_patterns(result),
        )

    @overload
    def _with_text_dates(self, df: pd.DataFrame) -> pd.DataFrame: ...

    @overload
    def _with_text_dates(self, df: None) -> None: ...

    def _with_text_dates(self, df: pd.DataFrame | None) -> pd.DataFrame | None:
        """Return ``df`` with its DATETIME columns written as text in the input's format.

        DATETIME columns are stored as datetimes. PII replacement, preflight, autoconfig,
        training and evaluation read dates as text, so each gets this view.
        """
        if df is None or self._dataset_profile is None:
            return df
        return datetimes_to_text(df, self._dataset_profile)

    def _with_profile_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return ``df``, such as replaced or generated records, with the dtype the profile gives each column."""
        if self._dataset_profile is None:
            return df
        return apply_dtypes(df, self._dataset_profile)

    def _with_replaced_dtypes(self, result: TransformResult) -> pd.DataFrame:
        """Return PII-replaced records in their profile's dtypes, deciding the replaced columns' dtypes by rule.

        Replacement writes dates as text, and can write a column another way than the input, such
        as ``PT-456503`` in an INTEGER column. The profile takes the replaced columns' new dtypes and
        patterns (see ``retype_replaced_columns``), so generation checks and writes them as the model
        learned them.
        """
        df = result.transformed_df
        if self._dataset_profile is None:
            return df
        before = self._dataset_profile
        df, self._dataset_profile = retype_replaced_columns(
            df, before, _replaced_columns(result), date_patterns=_plan_date_patterns(result)
        )
        for column in before.columns:
            if self._dataset_profile[column.name].dtype != column.dtype:
                # The column became TEXT. The original splits still hold the input's dtype; write them as the
                # input did, so evaluation compares text with text.
                self._original_training_df = _with_column_as_text(self._original_training_df, column)
                self._test_df = _with_column_as_text(self._test_df, column)
        return df

    def _for_output(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return ``df`` as it is written to a CSV file: dates and decimals in the input's formats."""
        if self._dataset_profile is None:
            return df
        return format_for_output(df, self._dataset_profile)

    def _use_profile_timestamp_format(self) -> None:
        """Give time series the timestamp format found at load, unless the user set one.

        The dataset profile saves a DATETIME column's strftime format after checking that it reads and prints
        back every value, so time series no longer guesses the format from the first timestamp.
        """
        config = self._nss_config
        if config is None or self._dataset_profile is None:
            return
        time_series = config.time_series
        if not time_series.is_timeseries or time_series.timestamp_format is not None:
            return
        column = self._dataset_profile.get(time_series.timestamp_column or "")
        if column is None or column.dtype != Dtype.DATETIME or column.pattern is None:
            return
        timestamp_format = strptime_pattern(column.pattern)
        logger.info(f"Using timestamp format {timestamp_format!r} for time-series column {column.name!r}")
        self._nss_config = config.model_copy(
            update={"time_series": time_series.model_copy(update={"timestamp_format": timestamp_format})}
        )
        # The time-series section too: ``resolve()``, as PII planning calls it, rebuilds the config from the sections.
        self._time_series_config = self._time_series_config.model_copy(update={"timestamp_format": timestamp_format})

    def _detect_pii_for_replay(self, training_df: pd.DataFrame) -> None:
        """Detect PII in the training split without replacing it, so PII replay can run with replacement off.

        Runs just before evaluation, so a run that never evaluates never starts the planning LLM. Detection
        resolves a plan with the default ``replace_pii`` settings and leaves the training data unchanged. A
        failure only skips PII replay: the run continues with a warning, and the report says why.
        """
        from ..config.replace_pii import ReplacePiiConfig
        from ..pii_replacer import TabularPiiReplacer

        if TYPE_CHECKING:
            assert self._nss_config is not None
        logger.user.info("PII replacement is off; detecting PII in the training data for the PII replay check")
        try:
            result = TabularPiiReplacer(
                ReplacePiiConfig(),
                data_config=self._nss_config.data,
                time_series=self._nss_config.time_series,
                inference=self._inference,
            ).detect(training_df, check_pattern_coverage=False)
        # PII replay is an optional evaluation check, so no detection failure may stop a run without replacement.
        except Exception as exc:
            self._pii_replay_skipped_reason = f"PII could not be detected in the training data ({exc})"
            logger.user.warning(
                "Skipping PII replay because PII could not be detected in the training data. Set "
                "evaluation.pii_replay_enabled to false to skip detection.",
                extra={"error": str(exc)},
            )
            return
        self._column_statistics = result.column_statistics

    @traced("SafeSynthesizer.process_data", category=LogCategory.RUNTIME)
    def process_data(self, check_only: bool = False) -> SafeSynthesizer:
        """Perform train/test split, auto-config resolution, and optional PII replacement.

        Validates configured grouping/ordering columns against the input
        dataset, splits the data via ``Holdout``, runs
        ``AutoConfigResolver`` to resolve ``"auto"`` parameters, applies
        PII replacement to the training set when enabled, and persists the
        splits to the workdir.

        When ``check_only`` is ``True`` (the ``--validate`` path), PII
        replacement is intentionally skipped and CSV writes are elided; a
        resolved config YAML is written instead. Preflight therefore sees
        the *pre-replacement* training split, which is a known gap: PII
        replacement can change token lengths, so a clean ``--validate``
        does not guarantee a full run will pass token-budget checks. See
        the "``--validate`` is best-effort" callout in
        ``docs/user-guide/running.md``.

        Args:
            check_only: If ``True``, run preflight checks only (validation mode).

        Returns:
            Self for method chaining.
        """
        # Imported here: parquet_io needs pyarrow, which only the engine extra installs.
        from ..config.autoconfig import AutoConfigResolver
        from ..data_processing.parquet_io import write_parquet
        from ..holdout.holdout import Holdout
        from ..llm.metadata import ModelMetadata
        from ..preflight import PreflightStage, run_preflight

        self._total_start = time.monotonic()
        self._stage = RunStageEnum.DATA_LOADING
        if not os.environ.get("NSS_PHASE"):
            os.environ["NSS_PHASE"] = "process_data"

        self._ensure_observability()

        if self._loaded_from_save_path or getattr(self, "_data_processed", False):
            # Resume path or already-processed data in this builder instance; nothing to do.
            # The plan source recorded when the data was processed still describes this config.
            return self

        self._pii_plan_source = None

        self._resolve_nss_config()
        self._resolve_datasource()
        self._use_profile_timestamp_format()
        workdir = self._workdir
        if workdir is None:
            raise InternalError("SafeSynthesizer workdir is unavailable")

        if TYPE_CHECKING:
            assert self._nss_config is not None
            assert isinstance(self._data_source, pd.DataFrame)

        # Run the config/dataframe stages before holdout so invalid column
        # settings produce structured preflight issues instead of downstream
        # pandas/sklearn errors. The later full preflight run still uses the
        # final training split and real metadata for split-dependent checks.
        self._stage = RunStageEnum.PREFLIGHT
        preflight = run_preflight(
            self._with_text_dates(self._data_source),
            self._nss_config,
            ModelMetadata.stub(self._nss_config),
            stages=frozenset({PreflightStage.CONFIG, PreflightStage.DATAFRAME}),
            inference=self._inference,
        )
        self.preflight_report = preflight
        if preflight.errors:
            summary = "\n".join(f"  {e.code}: {e.message}" for e in preflight.errors)
            raise ParameterError(f"Pre-flight check failed with {len(preflight.errors)} error(s):\n{summary}")

        # Plan-only and pipeline runs inspect the same full input. Replacement
        # itself is deferred until after holdout and applies only to training.
        if not check_only and self._nss_config.replace_pii is not None:
            workdir.ensure_directories()
            self.plan_pii_replacement(output_path=workdir.run_dir / RESOLVED_CONFIG_FILENAME)

        self._stage = RunStageEnum.DATA_PROCESSING
        holdout = Holdout(self._nss_config)
        original_training_df, self._test_df = holdout.train_test_split(self._data_source)

        self._original_training_df = (
            original_training_df  # The original training df that we use for evaluation at the end
        )
        self._training_df = original_training_df  # The active training df that might go through transformation
        self._column_statistics = None
        self._pii_replay_skipped_reason = None

        resolver = AutoConfigResolver(self._with_text_dates(self._training_df), self._nss_config)
        resolved_config = resolver()
        self._nss_config = resolved_config

        if not check_only and self._nss_config.replace_pii is not None:
            from ..pii_replacer import TabularPiiReplacer

            self._stage = RunStageEnum.PII_REPLACEMENT
            # Pattern coverage was checked against the full input during planning; the training split is a
            # subset and can fall just below the 99% threshold.
            replacement_result = TabularPiiReplacer(
                self._nss_config.replace_pii,
                data_config=self._nss_config.data,
                time_series=self._nss_config.time_series,
            ).replace(self._with_text_dates(original_training_df), check_pattern_coverage=False)
            self._training_df = self._with_replaced_dtypes(replacement_result)
            self._column_statistics = replacement_result.column_statistics
            self._pii_replacer_time = replacement_result.replacement_time_seconds
            self._nss_config = self._nss_config.model_copy(update={"replace_pii": replacement_result.resolved_config})
            self._replace_pii_config = replacement_result.resolved_config
            from ..pii_replacer.planning.io import save_config

            # Rewrite both files with the resolved plan and the sampler used.
            save_config(
                self._nss_config,
                workdir.run_dir / RESOLVED_CONFIG_FILENAME,
                plan_path=workdir.run_dir / PII_REPLACEMENT_PLAN_FILENAME,
            )
            self._stage = RunStageEnum.DATA_PROCESSING

        # The training model's metadata is loaded for preflight's token budget checks, so a missing or
        # unloadable model is reported as a preflight failure.
        self._stage = RunStageEnum.PREFLIGHT
        # Only create new metadata if not already loaded (e.g., from load_from_save_path)
        metadata_for_preflight = self._llm_metadata
        if metadata_for_preflight is None:
            if check_only:
                try:
                    metadata_for_preflight = ModelMetadata.from_config(self._nss_config, workdir=self._workdir)
                    self._llm_metadata = metadata_for_preflight
                except Exception:
                    logger.user.warning(
                        "Could not load model metadata (network/cache); token budget checks will be skipped."
                    )
                    metadata_for_preflight = ModelMetadata.stub(self._nss_config)
            else:
                metadata_for_preflight = ModelMetadata.from_config(self._nss_config, workdir=self._workdir)
                self._llm_metadata = metadata_for_preflight

        # Persist the resolved config before running preflight so that on
        # preflight failure the CLI error report can still point at the
        # config YAML.  ``_preflight_config_path`` is set here (not after
        # ``run_preflight``) so the error path has a valid location.
        if check_only:
            assert self._workdir is not None
            self._workdir.ensure_directories()
            config_path = self._workdir.run_dir / RESOLVED_CONFIG_FILENAME
            from ..pii_replacer.planning.io import save_config

            save_config(self._nss_config, config_path)
            self._preflight_config_path = config_path

        preflight = run_preflight(
            self._with_text_dates(self._training_df),
            self._nss_config,
            metadata_for_preflight,
            inference=self._inference,
        )
        self.preflight_report = preflight
        for issue in preflight.warnings:
            logger.user.warning(issue.message, extra={"preflight_code": issue.code, "preflight_check": issue.check})
        if preflight.errors:
            summary = "\n".join(f"  {e.code}: {e.message}" for e in preflight.errors)
            raise ParameterError(f"Pre-flight check failed with {len(preflight.errors)} error(s):\n{summary}")

        # If we're in check-only mode, we don't need to process the data further and we'll end the program.
        # ``_data_processed`` is intentionally *not* set here: the validate →
        # full-run pattern calls ``process_data(check_only=True)`` followed
        # by ``process_data()`` on the same instance, and the second call
        # must rebuild real metadata and apply PII replacement (see
        # ``TestProcessDataMetadataLifecycle.test_check_only_stub_metadata_not_persisted_for_followup_run``).
        # Callers who repeat ``process_data(check_only=True)`` pay the
        # (cheap) preflight cost twice on purpose.
        if check_only:
            return self

        self._data_processed = True
        self._stage = RunStageEnum.DATA_PROCESSING

        # Always persist the original training split -- this is the version
        # reloaded by load_from_save_path and used for evaluation metrics.
        assert self._workdir is not None
        self._workdir.ensure_directories()
        # ``training.parquet`` is the canonical persisted original training split. Parquet keeps
        # each column's dtype from the dataset profile, so resuming reads the same values back.
        write_parquet(self._original_training_df, self._workdir.dataset.training)
        if not self._training_df.equals(self._original_training_df):
            # The transformed (e.g. PII-replaced) training data is saved for
            # inspection only -- we don't need it in the generation or evaluation phase.
            write_parquet(self._training_df, self._workdir.dataset.transformed_training)
        if self._test_df is not None:
            write_parquet(self._test_df, self._workdir.dataset.test)
        if self._dataset_profile is not None:
            self._dataset_profile.save(self._workdir.dataset.dataset_profile)
        return self

    @traced("SafeSynthesizer.train", category=LogCategory.RUNTIME)
    def train(self) -> SafeSynthesizer:
        """Fine-tune the base model on the processed training data.

        Creates the HuggingFace training backend, loads the base model,
        and runs fine-tuning.  Requires ``process_data()`` to have been
        called first.

        Returns:
            Self for method chaining.

        Raises:
            RuntimeError: If called after ``load_from_save_path()`` or
                before ``process_data()``.
        """
        from datasets import Dataset

        from ..training.huggingface_backend import HuggingFaceBackend

        if self._loaded_from_save_path:
            raise RuntimeError(
                "train() cannot be called after load_from_save_path(). "
                "The resume path is for generation and evaluation only: "
                ".load_from_save_path().generate().evaluate()"
            )

        # these are for ty
        if TYPE_CHECKING:
            assert self._training_df is not None
            assert self._nss_config is not None
            assert self._llm_metadata is not None

        self._stage = RunStageEnum.TRAINING
        if self._total_start is None:
            self._total_start = time.monotonic()
        if not os.environ.get("NSS_PHASE"):
            os.environ["NSS_PHASE"] = "train"

        self.trainer = HuggingFaceBackend(
            params=self._nss_config,
            model_metadata=self._llm_metadata,
            # The model learns each date written in the input's own format.
            training_dataset=Dataset.from_pandas(self._with_text_dates(self._training_df)),
            action_executor=None,
            verbose_logging=True,
            maybe_split_dataset=True,
            artifact_path=None,
            workdir=self._workdir,
        )
        self.trainer.load_model()
        self.trainer.train()

        # Propagate config changes from training (e.g., inferred timestamp_format) to generation
        self._nss_config = self.trainer.params

        return self

    @traced("SafeSynthesizer.generate", category=LogCategory.RUNTIME)
    def generate(self) -> SafeSynthesizer:
        """Generate synthetic data using the trained model.

        Selects the appropriate backend (``VllmBackend`` or
        ``TimeseriesBackend``), initializes it, and generates
        synthetic records.

        Returns:
            Self for method chaining.
        """
        from ..generation.timeseries_backend import TimeseriesBackend
        from ..generation.vllm_backend import VllmBackend

        self._stage = RunStageEnum.GENERATION
        if not os.environ.get("NSS_PHASE"):
            os.environ["NSS_PHASE"] = "generate"
        if TYPE_CHECKING:
            assert self._nss_config is not None
            assert self._llm_metadata is not None
        if self._total_start is None:
            self._total_start = time.monotonic()

        # Clean up trainer model if it exists (only present when train->generate in same session)
        trainer = getattr(self, "trainer", None)
        if trainer is not None:
            trainer.teardown()

        assert self._workdir is not None
        # Select backend based on time_series configuration
        if self._nss_config.time_series and self._nss_config.time_series.is_timeseries:
            self.generator = TimeseriesBackend(
                config=self._nss_config, model_metadata=self._llm_metadata, workdir=self._workdir
            )
        else:
            self.generator = VllmBackend(
                config=self._nss_config, model_metadata=self._llm_metadata, workdir=self._workdir
            )

        try:
            self.generator.initialize()
            self.generator.generate()
        finally:
            self.generator.teardown()
        gen_results = self.generator.gen_results
        if gen_results is not None and isinstance(gen_results.df, pd.DataFrame):
            # Generated records are read from JSON; give each column the dtype the profile gives the input.
            gen_results.df = self._with_profile_dtypes(gen_results.df)
        self._generated = True
        return self

    @traced("SafeSynthesizer.evaluate", category=LogCategory.RUNTIME)
    def evaluate(self) -> SafeSynthesizer:
        """Run quality and privacy evaluations and populate ``results``.

        Returns:
            Self for method chaining.
        """
        from ..evaluation.evaluator import Evaluator
        from ..results import make_nss_results

        self._stage = RunStageEnum.EVALUATION
        if not os.environ.get("NSS_PHASE"):
            os.environ["NSS_PHASE"] = "evaluate"
        if TYPE_CHECKING:
            assert self._nss_config is not None
            assert self._original_training_df is not None
            assert self._test_df is not None
            assert self._total_start is not None
            if self._nss_config.replace_pii is not None:
                assert self._pii_replacer_time is not None
                assert self._column_statistics is not None

        evaluation_time = None
        report = None
        if self._nss_config.evaluation.enabled:
            if (
                self._nss_config.replace_pii is None
                and self._nss_config.evaluation.pii_replay_enabled
                and self._column_statistics is None
                and self._pii_replay_skipped_reason is None
            ):
                self._detect_pii_for_replay(self._with_text_dates(self._original_training_df))
            # Evaluation reads dates as text, as it did before dates were stored as datetimes.
            self.evaluator = Evaluator(
                config=self._nss_config,
                generate_results=self._with_text_dates(self.generator.gen_results.df),
                pii_replacer_time=self._pii_replacer_time,
                column_statistics=self._column_statistics,
                training_df=self._with_text_dates(self._original_training_df),
                test_df=self._with_text_dates(self._test_df),
                workdir=self._workdir,
                pii_replay_skipped_reason=self._pii_replay_skipped_reason,
            )
            self.evaluator.evaluate()
            evaluation_time = self.evaluator.evaluation_time
            report = self.evaluator.report
        else:
            logger.info("Evaluation disabled; skipping evaluation.")
            self.evaluator = None

        training_time = None
        if trainer := getattr(self, "trainer", {}):
            if res := getattr(trainer, "results", None):
                training_time = res.elapsed_time
        generation_time = None
        if generator := getattr(self, "generator", {}):
            if res := getattr(generator, "gen_results", None):
                generation_time = res.elapsed_time

        self.results = make_nss_results(
            total_time=time.monotonic() - self._total_start,
            pii_replacer_time=self._pii_replacer_time,
            training_time=training_time,
            generation_time=generation_time,
            evaluation_time=evaluation_time,
            report=report,
            generate_results=self.generator.gen_results,
        )
        if self._dataset_profile is not None and isinstance(self.results.synthetic_data, pd.DataFrame):
            # Columns that were pandas category, or text read as numbers, in a DataFrame input get that dtype back.
            self.results.synthetic_data = restore_input_dtypes(self.results.synthetic_data, self._dataset_profile)
        return self

    def run(self, output_file: Path | str | None = None) -> None:
        """Run the full pipeline and save results.

        Executes ``process_data`` -> ``train`` -> ``generate`` ->
        ``evaluate`` -> ``save_results``.  For step-by-step control,
        call the individual methods instead.

        Args:
            output_file: Explicit output path for the synthetic data CSV.
                Falls back to ``workdir.output_file`` when ``None``.

        Raises:
            RuntimeError: If called after ``load_from_save_path()``.
                Use ``.generate().evaluate()`` for the resume path.
        """
        if self._loaded_from_save_path:
            raise RuntimeError(
                "run() cannot be called after load_from_save_path(). "
                "The resume path is for generation and evaluation only: "
                ".load_from_save_path().generate().evaluate()"
            )

        if TYPE_CHECKING:
            assert self._nss_config is not None
            assert isinstance(self._data_source, pd.DataFrame)

        try:
            self.process_data().train().generate().evaluate()
            self.save_results(output_file=output_file)
            _emit_nss_telemetry(self, TaskStatusEnum.COMPLETED)
        except KeyboardInterrupt:
            _emit_nss_telemetry(self, TaskStatusEnum.CANCELED)
            raise
        except Exception:
            _emit_nss_telemetry(self, TaskStatusEnum.ERROR)
            raise

    @traced("SafeSynthesizer.save_results", category=LogCategory.RUNTIME, level="INFO")
    def save_results(self, output_file: Path | str | None = None) -> SafeSynthesizer:
        """Save synthetic data, evaluation report, and metrics to the workdir.

        Writes ``synthetic_data.csv``, ``evaluation_report.html`` and
        ``evaluation_report_data.json`` (when available), and
        ``evaluation_metrics.json`` (when evaluation ran) into the generate
        directory, removing a previous run's report and metrics files when
        there are none.
        A failure to write the report data is logged and does not fail the run,
        but a failure to remove a previous run's report data does.
        Called automatically by ``run()``.  Call explicitly after stepwise
        execution (``process_data().train().generate().evaluate()``).

        Args:
            output_file: Explicit output path for the CSV.  Falls back
                to ``workdir.output_file`` when ``None``.
        """
        self._stage = RunStageEnum.SAVING
        if TYPE_CHECKING:
            assert self.results is not None
            assert isinstance(self.results.synthetic_data, pd.DataFrame)

        workdir = self._workdir
        if workdir is None:
            raise InternalError("SafeSynthesizer workdir is unavailable")
        match output_file:
            case Path() as p:
                output_file = p
            case str() as s:
                output_file = Path(s)
            case _:
                output_file = workdir.output_file

        output_file.parent.mkdir(parents=True, exist_ok=True)
        # DECIMAL columns are written with the input's decimal places, so 12.5 is written 12.50, and
        # DATETIME columns with the input's date format.
        self._for_output(self.results.synthetic_data).to_csv(str(output_file), index=False)
        logger.info(f"Saved synthetic data to {output_file}")

        report_path = workdir.evaluation_report
        if self.results.evaluation_report_html:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(self.results.evaluation_report_html, encoding="utf-8")
            logger.info(f"Saved evaluation report to {report_path}")
        else:
            report_path.unlink(missing_ok=True)

        metrics_path = workdir.evaluation_metrics
        if self.results.summary.timing.evaluation_time_sec is not None:
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(self.results.summary.model_dump_json(indent=2))
            logger.info(f"Saved evaluation metrics and runtimes to {metrics_path}")
        else:
            metrics_path.unlink(missing_ok=True)

        self._save_report_data(workdir.evaluation_report_data, self.results.evaluation_report_data)
        return self

    @staticmethod
    def _save_report_data(data_path: Path, report_data: EvaluationReportData | None) -> None:
        """Write the evaluation report data, or remove a previous run's file when there is none or writing fails.

        Raises:
            OSError: If a previous run's file cannot be removed, so stale results are never left in place.
        """
        if report_data is not None:
            try:
                data_path.parent.mkdir(parents=True, exist_ok=True)
                data_path.write_text(report_data.model_dump_json(), encoding="utf-8")
                logger.info(f"Saved evaluation report data to {data_path}")
                return
            except Exception:
                logger.exception(f"Failed to save evaluation report data to {data_path}; continuing without it.")
        data_path.unlink(missing_ok=True)


def _replaced_columns(result: TransformResult) -> set[str]:
    """Return the names of the columns PII replacement changed."""
    return {name for name, stats in result.column_statistics.items() if stats.is_transformed}


def _plan_date_patterns(result: TransformResult) -> dict[str, str]:
    """Return the replacement plan's strftime pattern for each column it writes dates in."""
    plan = result.resolved_config.inline_plan
    if plan is None:
        return {}
    return {
        column.column_name: column.pattern
        for column in plan.columns_to_replace
        if column.pattern is not None and "%" in column.pattern
    }


@overload
def _with_column_as_text(df: pd.DataFrame, column: ColumnProfile) -> pd.DataFrame: ...
@overload
def _with_column_as_text(df: None, column: ColumnProfile) -> None: ...
def _with_column_as_text(df: pd.DataFrame | None, column: ColumnProfile) -> pd.DataFrame | None:
    """Return ``df`` with one column written as text the way the input wrote it."""
    if df is None or column.name not in df.columns:
        return df
    return df.assign(**{column.name: column_as_text(df[column.name], column)})


def _read_cached_splits(dataset_dir: _DatasetDir) -> tuple[pd.DataFrame, pd.DataFrame | None, DatasetProfile | None]:
    """Read a training run's cached training and test splits and its dataset profile.

    Runs from before the dataset profile was saved cached their splits as CSV and have no column
    types; their splits are read with pandas' type inference, as they were then. The test
    split is missing, or an empty CSV in older runs, when holdout was disabled.
    """
    # Imported here: parquet_io needs pyarrow, which only the engine extra installs.
    from ..data_processing.parquet_io import read_parquet

    if dataset_dir.training.exists():
        training = read_parquet(dataset_dir.training)
        test = read_parquet(dataset_dir.test) if dataset_dir.test.exists() else None
        types_path = dataset_dir.dataset_profile
        return training, test, DatasetProfile.load(types_path) if types_path.exists() else None
    training = pd.read_csv(dataset_dir.legacy_training)
    legacy_test = dataset_dir.legacy_test
    test = pd.read_csv(legacy_test) if legacy_test.exists() and legacy_test.stat().st_size > 0 else None
    return training, test, None
