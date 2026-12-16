# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Builder-pattern configuration layer for Safe Synthesizer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Self, TypeAlias, TypeVar

import pandas as pd

from ..cli.datasets import DatasetInfo, file_extension
from ..config import (
    DataParameters,
    DifferentialPrivacyHyperparams,
    EvaluationParameters,
    GenerateParameters,
    PreflightParameters,
    ReplacePiiConfig,
    SafeSynthesizerParameters,
    TrainingHyperparams,
)
from ..config.column_classification import ColumnClassificationParameters
from ..config.columns import ColumnSettings, merge_column_settings
from ..config.unknown_fields import (
    DEFAULT_UNKNOWN_FIELDS,
    UnknownFieldBehavior,
    validate_unknown_fields,
)
from ..configurator.parameters import Parameters
from ..data_processing.csv_source import CsvSource
from ..data_processing.dataset_profile import DatasetProfile, MissingText, missing_text_values, read_columns
from ..telemetry import _telemetry_enabled

DataSource = pd.DataFrame | str | CsvSource
# File formats read with their own pandas reader instead of as CSV.
_TYPED_FILE_EXTENSIONS = frozenset({"parquet", "json", "jsonl"})
_SectionT = TypeVar("_SectionT", bound=Parameters)
RawConfig: TypeAlias = Mapping[str, object]
# What value type detection reads from the configuration: data.locale, and each column's value_type and pattern.
_ReadSettings: TypeAlias = tuple[str | None, dict[str, tuple[object, object]]]


class ConfigBuilder:
    """Fluent builder for assembling Safe Synthesizer configuration.

    Accumulates per-section configuration objects (data, training,
    generation, evaluation, privacy, PII replacement, and time-series)
    via ``with_*`` methods.  Call ``resolve()`` (or let
    ``SafeSynthesizer`` do it) to collapse them into a single
    ``SafeSynthesizerParameters``.

    Each ``with_*`` method accepts an optional sparse typed config or raw
    mapping, plus ``**kwargs`` overrides. Keyword arguments take precedence
    over fields in the source. All ``with_*`` methods return ``Self`` so
    subclasses preserve their concrete type through fluent chains.

    Args:
        config: Optional pre-built parameters.  When supplied, the
            individual ``_*_config`` attributes are seeded from its
            sections.
        unknown_fields: Optional SDK-wide override for raw mapping validation.
            Set it at construction time so every section uses the same policy.
    """

    def __init__(
        self,
        config: SafeSynthesizerParameters | None = None,
        *,
        unknown_fields: UnknownFieldBehavior | None = None,
    ) -> None:
        self._nss_config = config.model_copy(deep=True) if config is not None else None
        self._unknown_fields_override = validate_unknown_fields(unknown_fields) if unknown_fields is not None else None
        if self._nss_config is not None:
            self._emit_telemetry_config = self._nss_config.emit_telemetry
            self._evaluation_config = self._nss_config.evaluation
            self._replace_pii_config = self._nss_config.replace_pii
            self._preflight_config = self._nss_config.preflight
            self._privacy_config: DifferentialPrivacyHyperparams = self._nss_config.privacy
            self._training_config = self._nss_config.training
            self._generation_config = self._nss_config.generation
            self._data_config = self._nss_config.data
            self._column_classification_config = self._nss_config.column_classification
        else:
            self._data_config: DataParameters = DataParameters()
            self._evaluation_config: EvaluationParameters = EvaluationParameters()
            self._generation_config: GenerateParameters = GenerateParameters()
            self._replace_pii_config: ReplacePiiConfig | None = ReplacePiiConfig()
            self._preflight_config = PreflightParameters()
            self._privacy_config: DifferentialPrivacyHyperparams = DifferentialPrivacyHyperparams()
            self._training_config: TrainingHyperparams = TrainingHyperparams()
            self._column_classification_config = ColumnClassificationParameters()
            self._emit_telemetry_config = _telemetry_enabled()

        self._data_source: DataSource | None = None
        self._data_source_csv: CsvSource | None = None
        self._dataset_profile: DatasetProfile | None = None
        # A DataFrame or Parquet input as it was given, so standalone PII replacement returns its untouched
        # columns unchanged, and so a change to how columns are read converts it again; None for a CSV,
        # whose cells are read as text again from its bytes.
        self._input_frame: pd.DataFrame | None = None
        # The settings the input was last converted with; None until it is.
        self._read_with: _ReadSettings | None = None
        # The user's data.columns, before resolution fills in every field; None until set or first resolved.
        self._user_column_settings: dict[str, ColumnSettings] | None = None
        self._hf_token_secret: str | None = None

    @property
    def _effective_unknown_fields(self) -> UnknownFieldBehavior:
        if self._unknown_fields_override is not None:
            return self._unknown_fields_override
        if self._nss_config is not None:
            return self._nss_config.unknown_fields
        return DEFAULT_UNKNOWN_FIELDS

    def _overlay_section(
        self,
        model_type: type[_SectionT],
        current: _SectionT | None,
        config: _SectionT | RawConfig | None,
        kwargs: Mapping[str, object],
    ) -> _SectionT:
        """Overlay a section source and keyword overrides on the section's current values.

        Only fields that ``config`` or ``kwargs`` set change, so a base configuration passed to the builder keeps
        its other values, and the result stays sparse. ``current`` is ``None`` for a disabled optional section,
        which then starts from the defaults.
        """
        update = model_type.from_config_source(
            config,
            unknown_field_behavior=self._effective_unknown_fields,
            **kwargs,
        )
        if current is None:
            return update
        return update.explicit_patch().apply(current)

    def with_data_source(self, df_source: DataSource) -> Self:
        """Set the data source for synthetic data generation.

        Args:
            df_source: Training dataset as a pandas DataFrame, a path or URL
                to a CSV, Parquet, JSON, or JSONL file, or a ``CsvSource``
                already read from a CSV file.

        Returns:
            This builder instance with the data source configured.
        """
        self._data_source = df_source
        self._data_source_csv = None
        self._dataset_profile = None
        self._input_frame = None
        self._read_with = None
        return self

    def with_data(self, config: DataParameters | RawConfig | None = None, **kwargs: object) -> Self:
        """Configure data processing settings.

        ``columns``, a mapping or the path of a ``column_settings.yaml``, changes the current column
        settings field by field: a field it sets replaces that field, and the fields and columns it
        leaves out keep their current settings. After ``plan_columns()``, those are the settings it
        resolved, so a reviewed file, or an edit to one field, is used as it is, and the merged
        settings are what later column planning starts from.

        Args:
            config: Data configuration object or raw mapping. Fields that neither it
                nor ``kwargs`` set keep their current values.
            **kwargs: Field-level overrides (e.g. ``holdout_size``).

        Returns:
            This builder instance with data processing settings applied.
        """
        update = DataParameters.from_config_source(
            config, unknown_field_behavior=self._effective_unknown_fields, **kwargs
        )
        if "columns" in update.model_fields_set:
            columns = merge_column_settings(self._data_config.columns, update.columns)
            update = update.model_copy(update={"columns": columns})
            self._user_column_settings = columns
        self._data_config = update.explicit_patch().apply(self._data_config)
        return self

    def with_train(self, config: TrainingHyperparams | RawConfig | None = None, **kwargs: object) -> Self:
        """Configure training hyperparameters.

        Args:
            config: Training configuration object or raw mapping. Fields that neither it
                nor ``kwargs`` set keep their current values.
            **kwargs: Field-level overrides (e.g. ``learning_rate``).

        Returns:
            This builder instance with training hyperparameters applied.
        """
        self._training_config = self._overlay_section(TrainingHyperparams, self._training_config, config, kwargs)
        return self

    def with_generate(self, config: GenerateParameters | RawConfig | None = None, **kwargs: object) -> Self:
        """Configure generation settings.

        Args:
            config: Generation configuration object or raw mapping. Fields that neither it
                nor ``kwargs`` set keep their current values.
            **kwargs: Field-level overrides (e.g. ``num_records``).

        Returns:
            This builder instance with generation settings applied.
        """
        self._generation_config = self._overlay_section(GenerateParameters, self._generation_config, config, kwargs)
        return self

    def with_column_classification(
        self, config: ColumnClassificationParameters | RawConfig | None = None, **kwargs: object
    ) -> Self:
        """Configure how NSS decides each column's entity type.

        Args:
            config: Column classification configuration object or raw mapping. Fields that neither it
                nor ``kwargs`` set keep their current values.
            **kwargs: Field-level overrides (e.g. ``use_llm=False`` for rule-based classification only).

        Returns:
            This builder instance with column classification settings applied.
        """
        self._column_classification_config = self._overlay_section(
            ColumnClassificationParameters, self._column_classification_config, config, kwargs
        )
        return self

    def with_differential_privacy(
        self, config: DifferentialPrivacyHyperparams | RawConfig | None = None, **kwargs: object
    ) -> Self:
        """Configure differential privacy settings.

        Args:
            config: DP configuration object or raw mapping. Fields that neither it
                nor ``kwargs`` set keep their current values.
            **kwargs: Field-level overrides (e.g. ``epsilon``).

        Returns:
            This builder instance with differential privacy settings applied.
        """
        self._privacy_config = self._overlay_section(
            DifferentialPrivacyHyperparams, self._privacy_config, config, kwargs
        )
        return self

    def with_replace_pii(
        self, config: ReplacePiiConfig | RawConfig | None = None, *, enable: bool = True, **kwargs: object
    ) -> Self:
        """Request or disable PII replacement.

        Which columns are replaced is each column's ``replace`` setting in ``data.columns``
        (see :meth:`with_data`); this section sets how new values are generated. Pass
        ``enable=False`` to set ``replace_pii=None`` and run the synthesis pipeline without
        replacement; every column's ``replace`` setting is then left as written.

        Args:
            config: PII replacement configuration object or raw mapping. Fields that neither it
                nor ``kwargs`` set keep their current values, or their defaults when replacement was
                disabled.
            enable: When ``False``, disables PII replacement entirely
                and clears any previously set config.
            **kwargs: Field-level replacement configuration overrides.

        Returns:
            This builder instance with PII replacement configured.

        Raises:
            ValueError: If ``config`` is not a ``ReplacePiiConfig``,
                raw mapping, or ``None``.

        Example::

            builder = SafeSynthesizer().with_data_source(your_dataframe).with_replace_pii(config=custom_pii_config)
        """
        if not enable:
            self._replace_pii_config = None
            return self

        if config is not None and not isinstance(config, ReplacePiiConfig | Mapping):
            raise ValueError(f"Config must be a ReplacePiiConfig, raw mapping, or None, got {config!r}")
        self._replace_pii_config = self._overlay_section(ReplacePiiConfig, self._replace_pii_config, config, kwargs)
        return self

    def with_evaluate(self, config: EvaluationParameters | RawConfig | None = None, **kwargs: object) -> Self:
        """Configure evaluation settings.

        Args:
            config: Evaluation configuration object or raw mapping. Fields that neither it
                nor ``kwargs`` set keep their current values.
            **kwargs: Field-level overrides (e.g. ``enabled``).

        Returns:
            This builder instance with evaluation settings applied.
        """
        self._evaluation_config = self._overlay_section(EvaluationParameters, self._evaluation_config, config, kwargs)
        return self

    def resolve(self) -> Self:
        """Finalize configuration and data source.

        Assembles the individual ``_*_config`` sections into a single
        ``SafeSynthesizerParameters`` and converts the data source
        (URL string or DataFrame) into a ``DataFrame``.

        Returns:
            This builder instance with all configuration sections finalized.
        """
        self._resolve_nss_config()
        self._resolve_datasource()
        return self

    def _resolve_nss_config(self) -> None:
        """Assemble per-section configs into a ``SafeSynthesizerParameters``.

        Constructs the unified config from already-normalized typed sections.
        """
        config_values: dict[str, object] = {
            "data": self._data_config,
            "evaluation": self._evaluation_config,
            "training": self._training_config,
            "generation": self._generation_config,
            "privacy": self._privacy_config,
            "column_classification": self._column_classification_config,
            "replace_pii": self._replace_pii_config,
            "preflight": self._preflight_config,
            "emit_telemetry": self._emit_telemetry_config,
            "unknown_fields": self._effective_unknown_fields,
        }
        self._nss_config = SafeSynthesizerParameters.model_validate(config_values)

    def _resolve_datasource(self, **kwargs) -> None:
        """Load the data source and give every column a value type (value type detection).

        A CSV path, URL or ``CsvSource`` is read with every cell as text, and each column is
        converted with the rules in ``data_processing.dataset_profile``, so values such as ZIP code
        ``"02054"`` are kept as written. The ``CsvSource`` is kept so the standalone PII
        replacement output can write unchanged cells exactly as they appear in the same bytes. A
        string ending in ``.parquet``, ``.json``, or ``.jsonl`` is read with the matching pandas
        reader, as the CLI does. A DataFrame, and a Parquet or JSON file, keeps its numeric
        and datetime columns' own types, and its boolean columns become ``"True"`` and ``"False"``;
        only its text columns are read with the rules, and ``category`` columns are converted to
        their base type. Non-string column names
        become strings. Later calls keep the converted input unless ``data.locale`` or a column's
        ``value_type`` or ``pattern`` changed; then the input as given is converted again: a DataFrame
        or typed file from ``_input_frame``, a CSV from its bytes.

        Args:
            **kwargs: Forwarded to the pandas reader when loading from a path or URL.

        Raises:
            ValueError: If ``_data_source`` is not a DataFrame, string, or ``CsvSource``.
        """
        data_config = self._nss_config.data if self._nss_config is not None else self._data_config
        settings = self._user_column_settings if self._user_column_settings is not None else data_config.columns
        read_with: _ReadSettings = (
            data_config.locale,
            {name: (column.value_type, column.pattern) for name, column in settings.items()},
        )
        if self._dataset_profile is not None and read_with == self._read_with:
            return
        frame, missing_values = self._load_input(**kwargs)
        if not all(isinstance(column, str) for column in frame.columns):
            # Configurations and PII plans name columns as text, so a column named 0 would never match "0".
            frame = frame.rename(columns=str)
        from_text = missing_values is not None
        self._input_frame = None if from_text else frame
        self._data_source, self._dataset_profile = read_columns(
            frame,
            from_text=from_text,
            locale=data_config.locale,
            missing_values=missing_values,
            settings=settings,
            # A CSV's text read has no other user, so each column's text is freed once it is converted.
            consume=from_text,
        )
        self._read_with = read_with

    def _load_input(self, **kwargs) -> tuple[pd.DataFrame, MissingText | None]:
        """Return the input as given, and a CSV's missing texts; see ``_resolve_datasource``.

        Raises:
            ValueError: If ``_data_source`` is not a DataFrame, string, or ``CsvSource``.
        """
        if self._input_frame is not None:
            return self._input_frame, None
        if self._data_source_csv is not None:
            return _read_csv_text(self._data_source_csv)
        source = self._data_source
        if isinstance(source, str) and file_extension(source) in _TYPED_FILE_EXTENSIONS:
            source = DatasetInfo(name=source, url=source, load_args=kwargs or None).fetch()
        elif isinstance(source, str):
            # A file of any other extension is read as CSV.
            source = CsvSource.load(source, kwargs)
        match source:
            case pd.DataFrame() as frame:
                return frame, None
            case CsvSource():
                self._data_source_csv = source
                return _read_csv_text(source)
            case _:
                raise ValueError("Data source must be a pandas DataFrame or a URL")


def _read_csv_text(source: CsvSource) -> tuple[pd.DataFrame, MissingText | None]:
    """Read a CSV for value type detection: as text with the cells that count as missing, or typed if the user asked.

    A load option that tells pandas how to type or read values, such as ``dtype``,
    ``parse_dates`` or ``decimal=","``, makes pandas type the columns, so the file is then read
    with it and the result treated like a DataFrame input, with ``None`` for the missing values.
    A text read would ignore ``decimal`` and ``thousands``, reading ``1,5`` as text. ``na_values``
    and ``keep_default_na`` set which cells count as missing, and ``na_filter=False`` counts none,
    as in pandas.
    """
    if _asks_for_typed_read(source.load_args):
        return source.read(), None
    if source.load_args.get("na_filter", True) is False:
        return source.read_text(), MissingText()
    missing_values = missing_text_values(
        source.load_args.get("na_values"),
        keep_default_na=bool(source.load_args.get("keep_default_na", True)),
    )
    return source.read_text(), missing_values


def _asks_for_typed_read(load_args: Mapping[str, Any]) -> bool:
    """Return whether CSV load options set how pandas types or reads values, which a text read ignores.

    Removed in #861: CSV load options that make pandas type values are rejected.
    """
    if any(option in load_args for option in ("dtype", "converters", "parse_dates", "true_values", "false_values")):
        return True
    return load_args.get("decimal", ".") != "." or load_args.get("thousands") is not None
