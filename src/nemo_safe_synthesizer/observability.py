# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observability for Safe Synthesizer.

Provides structured logging with category support for batch/CLI operations.

Log categories:

  - RUNTIME: internal operational details (memory, timings, debug info)
  - USER: user-relevant progress and results
  - SYSTEM: system-level events (startup, shutdown, config)
  - BACKEND: logs from dependencies

Configure via environment variables:

  - ``NSS_LOG_FORMAT``: ``"json"`` or ``"plain"`` (default: auto-detect from tty)
  - ``NSS_LOG_LEVEL``: ``"INFO"``, ``"WARNING"``, ``"ERROR"``, ``"CRITICAL"``,
    ``"DEBUG_DEPENDENCIES"``, or ``"DEBUG"`` (default: ``"INFO"``)
  - ``NSS_LOG_FILE``: path to file for JSON logs (optional)
  - ``OTEL_SERVICE_NAME``: OpenTelemetry service name
    (default: ``"nemo-safe-synthesizer"``)

Logging is NOT auto-initialized on import. Entry points (CLI, scripts) must
call ``initialize_observability()`` first. When used as a library,
``get_logger()`` returns basic stdlib loggers that integrate with the parent
application's logging configuration.
"""

from __future__ import annotations

import contextlib
import contextvars
import inspect
import logging
import os
import sys
import threading
import time
import warnings
from collections.abc import Callable, Generator, Mapping, MutableMapping
from datetime import datetime
from enum import Enum
from functools import wraps
from io import StringIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, ParamSpec, TypeVar, cast

import colorama
from structlog.types import BindableLogger, Processor

if TYPE_CHECKING:
    from .cli.artifact_structure import Workdir
import structlog
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings
from rich import box
from rich.console import Console
from rich.table import Table
from structlog.typing import EventDict

P = ParamSpec("P")
R = TypeVar("R")


__all__ = [
    "NSSObservabilitySettings",
    "NSS_LOG_LEVELS",
    "NSS_LOG_FORMATS",
    "LogCategory",
    "CategoryLogger",
    "CategoryFilter",
    "initialize_observability",
    "configure_logging_from_workdir",
    "get_logger",
    "log_table",
    "TracedContext",
    "traced",
    "traced_user",
    "traced_runtime",
    "traced_system",
    "traced_backend",
    "heartbeat",
    "NvmlPeakSampler",
    "read_loadavg",
]


verbosity_mapping = {
    "ERROR": (logging.ERROR, logging.ERROR),
    "CRITICAL": (logging.CRITICAL, logging.CRITICAL),
    "WARNING": (logging.WARNING, logging.ERROR),
    "INFO": (logging.INFO, logging.WARNING),
    "DEBUG": (logging.DEBUG, logging.INFO),
    "DEBUG_DEPENDENCIES": (logging.DEBUG, logging.DEBUG),
}

#: Valid values for the ``NSS_LOG_LEVEL`` environment variable. Derived
#: from ``verbosity_mapping`` so the validator set stays in sync with
#: the levels the runtime actually knows how to handle.
NSS_LOG_LEVELS: frozenset[str] = frozenset(verbosity_mapping.keys())

#: Valid values for the ``NSS_LOG_FORMAT`` environment variable.
NSS_LOG_FORMATS: frozenset[str] = frozenset({"json", "plain"})

PACKAGES_TO_SET_TO_WARN = [
    "accelerate",
    "arrow",
    "bitsandbytes",
    "datasets",
    "httpx",
    "matplotlib",
    "nvidia",
    "numba",
    "peft",
    "torch",
    "torch.distributed",
    "torchao",
    "transformers",
    "vllm",
    "wandb",
]


class NSSObservabilitySettings(BaseSettings):
    """Logging configuration read from environment variables or CLI flags."""

    # NSS-specific settings
    nss_log_format: Literal["json", "plain"] | None = None
    nss_log_level: Literal["INFO", "WARNING", "ERROR", "CRITICAL", "DEBUG_DEPENDENCIES", "DEBUG"] = "INFO"
    nss_log_file: str | None = Field(default=None, validation_alias="NSS_LOG_FILE")
    nss_log_color: bool = True
    otel_service_name: str = "nemo-safe-synthesizer"
    model_config = {"env_prefix": "", "env_file": ".env", "extra": "ignore"}

    @field_validator("nss_log_format", mode="before")
    @classmethod
    def set_log_format_default(cls, value: str | None) -> str:
        """Set nss_log_format default based on whether stdout is a tty or notebook."""
        match value:
            case str():
                return value.lower()
            case _ if sys.stdout.isatty():
                return "plain"
            case _:
                try:
                    from IPython import get_ipython

                    if get_ipython().__class__.__name__ == "ZMQInteractiveShell":
                        return "plain"
                except (ImportError, AttributeError):
                    pass
                return "json"

    @field_validator("nss_log_color", mode="before")
    @classmethod
    def set_log_color_default(cls, value: str | bool | None) -> bool:
        """Set nss_log_color default based on whether stdout is a tty at instantiation time."""
        match value:
            case str():
                return value.lower() == "true"
            case bool():
                return value
            case _:
                return sys.stdout.isatty()


with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    SETTINGS: NSSObservabilitySettings = NSSObservabilitySettings()


class LogCategory(str, Enum):
    """Categories for log messages."""

    RUNTIME = "runtime"  # Internal operational details (memory, timings, debug)
    USER = "user"  # User-relevant progress and results
    SYSTEM = "system"  # System-level events (startup, shutdown, config)
    BACKEND = "backend"  # logs from dependencies


# Contextvar to pass category from LoggerAdapter to processor without going through 'extra'
_current_log_category: contextvars.ContextVar[str | None]
_current_log_category = contextvars.ContextVar("_current_log_category", default=None)


def _category_log_processor(logger: logging.Logger, method_name: str, event_dict: EventDict) -> EventDict:
    """Ensures all logs have a category, defaulting to RUNTIME."""
    # Read category from contextvar (set by _CategoryLogAdapter)
    category = _current_log_category.get()
    if category is not None:
        event_dict["category"] = category
        # Reset the contextvar after use
        _current_log_category.set(None)
    elif "category" not in event_dict:
        event_dict["category"] = LogCategory.RUNTIME.value
    return event_dict


def _move_category_for_column(logger: logging.Logger, method_name: str, event_dict: EventDict) -> EventDict:
    """Move category to a render-only key so it doesn't appear in the default column output."""
    # Pop 'category' and store in '_category_display' for the column to use
    # This ensures 'category' won't be rendered by the default column
    category = event_dict.pop("category", LogCategory.RUNTIME.value)
    event_dict["_category_display"] = category
    return event_dict


def _format_table_value(key: str, value: object) -> str:
    """Format values for user-facing Rich tables."""
    if isinstance(value, float):
        is_fraction = key.endswith("_fraction") or (
            0 < value < 1 and key not in ("loss", "eval_loss") and not key.endswith(("_sec", "_seconds", "_per_second"))
        )
        return f"{value:.2%}" if is_fraction else f"{value:.2f}"
    if isinstance(value, Mapping):
        return ", ".join(f"{mapping_key}: {value[mapping_key]}" for mapping_key in sorted(value))
    return str(value)


def _render_rich_table(data: dict, title: str | None = None) -> str:
    """Render a dictionary as a Rich ASCII table string."""
    table = Table(title=title, box=box.ASCII)

    # Check if this is nested stats data (e.g., {"col1": {"min": 1, "max": 2, ...}})
    first_value = next(iter(data.values()), None)
    if isinstance(first_value, dict):
        # Nested format: render as a statistics table
        table.add_column("", style="bold")
        for key in data.keys():
            table.add_column(key.replace("_", " ").title(), justify="right")

        # Get all stat keys from the first item
        stat_keys = list(first_value.keys()) if first_value else []
        for stat_key in stat_keys:
            row_values = [str(data[col].get(stat_key, "")) for col in data.keys()]
            table.add_row(stat_key, *row_values)  # ty: ignore[invalid-argument-type] -- rich stub mismatch
    else:
        # Flat format: render as key-value pairs
        table.add_column("Metric", style="bold")
        table.add_column("Value")
        for key, value in data.items():
            display_key = key.replace("_", " ").title()
            display_value = _format_table_value(key, value)
            table.add_row(display_key, display_value)

    return _convert_rich_table_to_string(table)


def _convert_rich_table_to_string(rich_table: Table) -> str:
    """Convert a Rich Table to a string."""
    string_io = StringIO()
    console = Console(file=string_io, force_terminal=False, no_color=True, width=120)
    console.print(rich_table)
    return string_io.getvalue()


def _render_table_data_for_console(logger: logging.Logger, method_name: str, event_dict: EventDict) -> EventDict:
    """Processor that renders table data keys as Rich tables for console output.

    For each table found in structured context, renders the data as a Rich ASCII
    table and appends it to the message.
    Creates a filtered copy of extra (without table keys) for console display,
    preserving the original extra dict for JSON logging.

    This processor should only be used for console/plain output, not JSON.
    """
    tables_to_render = []
    rendered_keys: list[str] = list()
    ctx = event_dict.get("context", {})

    match ctx:
        case {"rich_table": rich_table, **__} if isinstance(rich_table, Table):
            tables_to_render.append(_convert_rich_table_to_string(rich_table))
        case {"render_table": True, "tabular_data": tabular_data, "title": title, **__}:
            tables_to_render.append(_render_rich_table(tabular_data, title=title))
            rendered_keys.extend(list(tabular_data.keys()))
        case {"render_table": True, "tabular_data": tabular_data, **__}:
            tables_to_render.append(_render_rich_table(tabular_data, title="Table Data"))
            rendered_keys.extend(list(tabular_data.keys()))
        case _:
            pass

    if tables_to_render:
        # merge the message with the table
        event_dict["event"] = f"{event_dict.get('event', '')}\n\n" + "\n".join(tables_to_render)
        # Don't set _extra_display when we've rendered a table - the table is the display
        # The original 'extra' dict (with ctx) is preserved for JSON logging
        return event_dict

    # Structured context is retained for JSON but not repeated in plain output.
    # Other extra values remain available for the compact console suffix.
    # Keep the original extra intact for JSON logging
    extra = event_dict.get("extra", {})
    if extra:
        filtered_extra = {k: v for k, v in extra.items() if k != "ctx" and k not in rendered_keys}
        if filtered_extra:
            event_dict["_extra_display"] = filtered_extra
    return event_dict


def _canonicalize_log_event(logger: logging.Logger, method_name: str, event_dict: EventDict) -> EventDict:
    """Give native and foreign records the same structured context field."""
    extra = event_dict.get("extra")
    context = event_dict.pop("ctx", None)
    if context is None and isinstance(extra, Mapping):
        context = extra.get("ctx")
    if context is not None:
        event_dict["context"] = context
    if isinstance(extra, Mapping) and "ctx" in extra:
        remaining_extra = {key: value for key, value in extra.items() if key != "ctx"}
        if remaining_extra:
            event_dict["extra"] = remaining_extra
        else:
            event_dict.pop("extra", None)
    return event_dict


def _ensure_log_schema(logger: logging.Logger, method_name: str, event_dict: EventDict) -> EventDict:
    """Populate the canonical JSON fields when a source omits optional metadata."""
    event_dict.setdefault("timestamp", datetime.now().isoformat(timespec="milliseconds"))
    event_dict.setdefault("category", LogCategory.RUNTIME.value)
    event_dict.setdefault("context", {})
    event_dict.setdefault("logger", getattr(logger, "name", None))
    event_dict.setdefault("filename", None)
    event_dict.setdefault("lineno", None)
    event_dict.setdefault("qual_name", None)
    return event_dict


class DiscardSensitiveMessages(logging.Filter):
    """Discards messages marked as sensitive via the `sensitive` flag."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not getattr(record, "sensitive", False)


class CategoryFilter(logging.Filter):
    """Filter logs by category."""

    def __init__(self, include_categories: set[LogCategory] | None = None):
        super().__init__()
        self.include_categories = include_categories

    def filter(self, record: logging.LogRecord) -> bool:
        if self.include_categories is None:
            return True
        category = getattr(record, "category", LogCategory.RUNTIME.value)
        return category in {c.value for c in self.include_categories}


def _prepare_file_logging(shared_processors: list[Processor]) -> logging.Handler | None:
    """Prepare file logging for JSON logs."""
    if SETTINGS and SETTINGS.nss_log_file:
        file_formatter = structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared_processors,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.EventRenamer(to="message"),
                structlog.processors.JSONRenderer(),
            ],
        )
        Path(SETTINGS.nss_log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(SETTINGS.nss_log_file, mode="a", encoding="utf-8")
        file_handler.setFormatter(file_formatter)
        file_handler.addFilter(DiscardSensitiveMessages())
        return file_handler
    return None


def _get_console_columns() -> list:
    """Get the column configuration for console rendering. This is the place to modify the console logging format."""
    global SETTINGS

    if SETTINGS and SETTINGS.nss_log_color:
        dim_white = colorama.Style.DIM + colorama.Fore.LIGHTWHITE_EX
        bright_white = colorama.Style.BRIGHT + colorama.Fore.WHITE
        reset_all = colorama.Style.RESET_ALL
    else:
        dim_white = ""
        bright_white = ""
        reset_all = ""

    timestamp_column = structlog.dev.Column(
        "timestamp",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            value_style=dim_white,
            reset_style=reset_all,
            value_repr=str,
            postfix=dim_white + " | Nemo Safe Synthesizer | ",
        ),
    )
    category_column = structlog.dev.Column(
        "_category_display",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            postfix=dim_white + " | ",
            value_style=dim_white,
            reset_style=reset_all,
            value_repr=str,
            width=len(LogCategory.RUNTIME.value),
        ),
    )

    level_column = structlog.dev.Column(
        "level",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            value_style=dim_white,
            reset_style=reset_all,
            value_repr=str,
            postfix=dim_white + " | ",
            width=5,
        ),
    )
    filename_column = structlog.dev.Column(
        "filename",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            value_style=dim_white,
            reset_style=reset_all,
            value_repr=str,
            postfix=dim_white + ":",
        ),
    )
    qual_name_column = structlog.dev.Column(
        "qual_name",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            value_style=dim_white,
            reset_style=reset_all,
            value_repr=str,
            postfix=dim_white + ":",
        ),
    )
    lineno_column = structlog.dev.Column(
        "lineno",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            value_style=dim_white,
            reset_style=reset_all,
            value_repr=str,
            postfix=dim_white + "",
        ),
    )
    message_column = structlog.dev.Column(
        "message",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            value_style=bright_white,
            reset_style=reset_all,
            value_repr=str,
            prefix="\n",
        ),
    )

    extra_display_column = structlog.dev.Column(
        "_extra_display",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            value_style=dim_white,
            reset_style=reset_all,
            value_repr=str,
            prefix=dim_white + ": ",
        ),
    )
    # Suppress structured context. Table data is rendered separately by
    # _render_table_data_for_console.
    context_suppress_column = structlog.dev.Column(
        "context",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            value_style="",
            reset_style=reset_all,
            value_repr=lambda _: "",  # Render nothing
        ),
    )
    # Suppress "extra" - the actual extra content is rendered via _extra_display above
    extra_suppress_column = structlog.dev.Column(
        "extra",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            value_style="",
            reset_style=reset_all,
            value_repr=lambda _: "",  # Render nothing
        ),
    )
    # Default formatter for all keys not explicitly mentioned.
    default_column = structlog.dev.Column(
        "",
        structlog.dev.KeyValueColumnFormatter(
            key_style=None,
            value_style="",
            reset_style=reset_all,
            value_repr=lambda _: "",
        ),
    )
    return [
        timestamp_column,
        category_column,
        level_column,
        filename_column,
        qual_name_column,
        lineno_column,
        message_column,
        extra_display_column,
        context_suppress_column,
        extra_suppress_column,
        default_column,
    ]


def _remove_category_before_render(logger: logging.Logger, method_name: str, event_dict: EventDict) -> EventDict:
    """Remove category from event_dict right before rendering to prevent duplicate display."""
    event_dict.pop("category", None)
    return event_dict


def _prepare_console_logging(
    shared_processors: list[Processor],
    renderer: Processor,
    is_plain: bool = False,
) -> logging.Handler:
    # Console handler formatter
    # For plain format, add a processor to remove 'category' right before the renderer
    # since it's already displayed in the column header
    final_processors: list[Processor] = [
        structlog.stdlib.ProcessorFormatter.remove_processors_meta,
    ]
    if is_plain:
        final_processors.extend(
            [
                _render_table_data_for_console,
                _move_category_for_column,
                _remove_category_before_render,
            ]
        )
    final_processors.append(structlog.processors.EventRenamer(to="message"))
    final_processors.append(renderer)

    console_formatter = structlog.stdlib.ProcessorFormatter(
        # foreign_pre_chain is for logs from non-structlog loggers  - this gives a unified interface for all logs
        # It should NOT include wrap_for_formatter
        foreign_pre_chain=shared_processors,
        processors=final_processors,
    )
    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setFormatter(console_formatter)
    console_handler.addFilter(DiscardSensitiveMessages())
    return console_handler


def _prepare_common_processors() -> tuple[list, Any]:
    global SETTINGS
    if SETTINGS and SETTINGS.nss_log_format == "json":
        renderer = structlog.processors.JSONRenderer()
        timestamp_processor: Processor = structlog.processors.TimeStamper(fmt="iso")
    else:
        renderer = structlog.dev.ConsoleRenderer(
            columns=_get_console_columns(),
        )

        def _stamper(event_dict: EventDict) -> EventDict:
            event_dict["timestamp"] = datetime.now().isoformat(timespec="milliseconds")
            return event_dict

        timestamp_processor = structlog.processors.TimeStamper()
        timestamp_processor._stamper = _stamper

    # Shared processors enrich native and foreign events without changing their
    # representation for a particular handler. Handler renderers own display-only
    # transformations such as Rich tables and category columns.
    shared_processors = [
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.CallsiteParameterAdder(
            {
                structlog.processors.CallsiteParameter.FILENAME,
                structlog.processors.CallsiteParameter.LINENO,
                structlog.processors.CallsiteParameter.QUAL_NAME,
            },
            # Ignore our logging wrappers so callsite shows the actual caller
            # without this you get every log line wrapped in our logging wrappers
            additional_ignores=["nemo_safe_synthesizer.observability"],
        ),
        structlog.stdlib.ExtraAdder(),
        structlog.stdlib.PositionalArgumentsFormatter(),
        _category_log_processor,
        _canonicalize_log_event,
        timestamp_processor,
        _ensure_log_schema,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    return shared_processors, renderer


def _clear_loggers() -> None:
    logging.getLogger().handlers.clear()


class _CategoryLogAdapter(logging.LoggerAdapter):
    """Adapter that injects category into all log records."""

    def __init__(self, logger: logging.Logger, category: LogCategory):
        super().__init__(logger, {})
        self.category = category

    def process(self, msg: str, kwargs: MutableMapping[str, Any]) -> tuple[str, MutableMapping[str, Any]]:
        # Set category via contextvar to avoid it appearing in ExtraAdder output
        _current_log_category.set(self.category.value)
        return msg, kwargs


class CategoryLogger(logging.Logger):
    """Logger wrapper that adds category support.

    Usage::

        logger = get_logger(__name__)

        # Runtime logs (internal details)
        logger.runtime.debug("Memory allocated", extra={"bytes": 1024})
        logger.runtime.info("Cache hit rate", extra={"rate": 0.95})

        # User-relevant logs (progress, results)
        logger.user.info("Training started", extra={"epochs": 10})
        logger.user.info("Generation complete", extra={"records": 1000})

        # Backend logs
        logger.backend.info("Configuration loaded")

        # Default (runtime)
        logger.info("Some message")
    """

    def __init__(self, base_logger: logging.Logger):
        self._logger = base_logger
        self.runtime = _CategoryLogAdapter(base_logger, LogCategory.RUNTIME)
        self.user = _CategoryLogAdapter(base_logger, LogCategory.USER)
        self.system = _CategoryLogAdapter(base_logger, LogCategory.SYSTEM)
        self.backend = _CategoryLogAdapter(base_logger, LogCategory.BACKEND)
        self.default = self.runtime
        # Assign standard log methods as direct aliases to self.default rather than
        # wrapping them in delegation methods. A delegation method in this class would
        # add an observability.py frame to the call stack, which confuses both
        # Python's stdlib findCaller() (used for pre-init foreign logs) and structlog's
        # CallsiteParameterAdder. Using aliases means logger.info() calls
        # LoggerAdapter.info() directly -- a logging-module frame that is already
        # skipped by both mechanisms -- so the reported callsite is the real caller.
        self.__dict__.update(
            log=self.default.log,
            debug=self.default.debug,
            info=self.default.info,
            warning=self.default.warning,
            error=self.default.error,
            exception=self.default.exception,
            critical=self.default.critical,
        )

    @property
    def name(self) -> str:
        return self._logger.name

    def isEnabledFor(self, level: int) -> bool:
        return self._logger.isEnabledFor(level)


def _initialize_logging() -> None:
    """Initialize logging for Safe Synthesizer. Note that this is to be called only by initialize_observability()."""
    SETTINGS.__init__()
    program_level, dependencies_level = verbosity_mapping[SETTINGS.nss_log_level.upper()]
    _clear_loggers()
    shared_processors, renderer = _prepare_common_processors()
    is_plain = SETTINGS.nss_log_format == "plain"
    console_handler = _prepare_console_logging(shared_processors, renderer, is_plain=is_plain)

    # Attach handlers to root logger so ALL loggers use the configured formatters
    root_logger = logging.getLogger()
    root_logger.addHandler(console_handler)
    file_handler = _prepare_file_logging(shared_processors)
    if file_handler:
        root_logger.addHandler(file_handler)

    root_logger.setLevel(program_level)

    # Configure structlog to use stdlib logging as its backend
    # This ensures structlog.get_logger() returns loggers that go through stdlib
    # Note: wrap_for_formatter IS needed here for native structlog logging
    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=cast(type[BindableLogger], structlog.stdlib.BoundLogger),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    # Quiet verbose loggers
    for package in PACKAGES_TO_SET_TO_WARN:
        logging.getLogger(package).setLevel(dependencies_level)


_INITIALIZED_OBSERVABILITY = False


def initialize_observability() -> None:
    """Initialize observability for Safe Synthesizer.

    Central entry point for all observability setup -- currently initializes
    logging only. Must be called explicitly by entry points (CLI, scripts);
    not called automatically on import. Idempotent.
    """
    global _INITIALIZED_OBSERVABILITY
    if _INITIALIZED_OBSERVABILITY:
        return

    _initialize_logging()
    _INITIALIZED_OBSERVABILITY = True


def configure_logging_from_workdir(
    workdir: "Workdir",
    log_level: Literal["INFO", "WARNING", "ERROR", "CRITICAL", "DEBUG_DEPENDENCIES", "DEBUG"] = "INFO",
    log_format: Literal["json", "plain"] | None = None,
    log_color: bool = True,
) -> Path:
    """Configure observability settings from a Workdir before initialization.

    This should be called BEFORE initialize_observability() to set the log file path
    and other settings based on the workdir structure. The workdir's log_file path
    will be used for file logging.

    Args:
        workdir: The Workdir that defines artifact paths
        log_level: Log level (default: INFO)
        log_format: Log format - 'json' or 'plain' (default: auto-detect from tty)
        log_color: Whether to colorize console output (default: True)

    Returns:
        The configured log file path

    Example:
        workdir = Workdir(base_path=Path("artifacts"), config_name="default", dataset_name="mydata")
        log_file = configure_logging_from_workdir(workdir, log_level="DEBUG")
        initialize_observability()
        logger = get_logger(__name__)
        logger.info("Logs will be written to", extra={"log_file": str(log_file)})
    """
    # Import here to avoid circular imports
    from .cli.artifact_structure import Workdir as WS

    if not isinstance(workdir, WS):
        raise TypeError(f"Expected Workdir, got {type(workdir)}")

    # Ensure the logs directory exists
    log_file = workdir.log_file
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # Configure via environment variables (read by NSSObservabilitySettings)
    os.environ["NSS_LOG_FILE"] = str(log_file)
    os.environ["NSS_LOG_LEVEL"] = log_level
    if log_format:
        os.environ["NSS_LOG_FORMAT"] = log_format
    if not log_color:
        os.environ["NSS_LOG_COLOR"] = "false"

    return log_file


def get_logger(name: str | None = None) -> CategoryLogger:
    """Return a category logger for structured logging.

    Always pass ``__name__`` as the argument. After
    ``initialize_observability()`` is called, returns a structlog-based
    logger with full formatting. Before initialization (e.g. when imported
    as a library), returns a basic stdlib logger that integrates with the
    parent application's logging configuration.
    """
    if _INITIALIZED_OBSERVABILITY:
        return CategoryLogger(structlog.get_logger(name))

    # Return basic stdlib logger when logging hasn't been initialized
    # This allows the package to be used as a library without taking over
    # the parent application's logging configuration
    return CategoryLogger(logging.getLogger(name))


def log_table(logger: CategoryLogger, data: Mapping[str, object], title: str, *, debug: bool = False) -> None:
    """Log ``data`` as a titled table through ``logger.user``, at info level or, with ``debug``, at debug level.

    The console renders it as a Rich ASCII table; JSON logs keep the key/value pairs.
    """
    log = logger.user.debug if debug else logger.user.info
    log("", extra={"ctx": {"render_table": True, "tabular_data": data, "title": title}})


class TracedContext:
    """Traced context usable as both a decorator and a context manager.

    As a decorator::

        @traced("operation_name", category=LogCategory.USER)
        def my_function(): ...

    As a context manager::

        with traced("operation_name", category=LogCategory.USER):
            ...
    """

    def __init__(
        self,
        name: str | None,
        category: LogCategory = LogCategory.RUNTIME,
        log_entry: bool = True,
        log_exit: bool = True,
        record_duration: bool = True,
        logger: CategoryLogger | None = None,
        level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "DEBUG",
    ):
        if not name:
            raise ValueError("TracedContext name is required")
        self.name: str = name
        self.category = category
        self.log_entry = log_entry
        self.log_exit = log_exit
        self.record_duration = record_duration
        self._start_time: float | None = None
        self._log_adapter: _CategoryLogAdapter | None = None
        self.level = level

    def __call__(self, func: Callable[P, R]) -> Callable[P, R]:
        """Use as a decorator."""
        operation_name = self.name if self.name else getattr(func, "__qualname__", getattr(func, "__name__", "unknown"))

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            func_logger = get_logger(func.__module__)
            log_adapter = getattr(func_logger, self.category.value)

            if self.log_entry:
                getattr(log_adapter, self.level.lower())(f"Entering {operation_name}")

            start_time = time.time()
            try:
                result = func(*args, **kwargs)

                duration = time.time() - start_time
                if self.log_exit:
                    extra = {"duration_ms": duration * 1000} if self.record_duration else {}
                    getattr(log_adapter, self.level.lower())(f"Exiting {operation_name}", extra=extra)

                return result

            except Exception as e:
                log_adapter.error(f"Error in {operation_name}: {e}", extra={"error_type": type(e).__name__})
                raise

        return wrapper

    def __enter__(self) -> "TracedContext":
        """Enter the context manager."""
        operation_name = self.name

        # Get the caller's module for the logger
        frame = inspect.currentframe()
        caller_frame = frame.f_back if frame else None
        module_name = caller_frame.f_globals.get("__name__", __name__) if caller_frame else __name__

        logger = get_logger(module_name)
        self._log_adapter = getattr(logger, self.category.value)

        if self.log_entry:
            self._log_adapter.debug(f"Entering {operation_name}")

        self._start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Exit the context manager."""
        operation_name = self.name or "unnamed_operation"

        if exc_type is not None and self._log_adapter is not None:
            self._log_adapter.error(
                f"Error in {operation_name}: {exc_val}",
                extra={"error_type": exc_type.__name__},
            )
            from .cli.wandb_setup import log_failure_to_wandb

            phase = os.getenv("NSS_PHASE", "unknown")
            log_failure_to_wandb(exc_val, phase)
            return False  # Don't suppress the exception

        if self.log_exit and self._log_adapter is not None:
            duration = time.time() - self._start_time if self._start_time else 0
            extra = {"duration_ms": duration * 1000} if self.record_duration else {}
            self._log_adapter.debug(f"Exiting {operation_name}", extra=extra)

        return False


def traced(
    name: str | None = None,
    category: LogCategory = LogCategory.RUNTIME,
    log_entry: bool = True,
    log_exit: bool = True,
    record_duration: bool = True,
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "DEBUG",
) -> TracedContext:
    """Create a traced context for logging operation entry/exit.

    Args:
        name: Operation name (defaults to function qualname when used as
            a decorator).
        category: Log category for entry/exit messages.
        log_entry: Whether to log function entry.
        log_exit: Whether to log function exit.
        record_duration: Whether to record duration in the exit log.
        level: Log level for entry/exit messages.

    Example::
        # Usage as a decorator
        @traced("training.epoch", category=LogCategory.USER)
        def train_epoch(self, epoch_num: int): ...


        @traced(category=LogCategory.RUNTIME)  # Internal operation
        def _compute_gradients(self): ...


        # Usage as a context manager
        with traced("data_loading", category=LogCategory.USER):
            data = load_data()
            process(data)
    """
    return TracedContext(
        name=name,
        category=category,
        log_entry=log_entry,
        log_exit=log_exit,
        record_duration=record_duration,
        level=level,
    )


def traced_user(name: str | None = None, **kwargs) -> TracedContext:
    """Log a user-relevant operation (progress, results)."""
    return traced(name=name, category=LogCategory.USER, **kwargs)


def traced_runtime(name: str | None = None, **kwargs) -> TracedContext:
    """Log a runtime/internal operation."""
    return traced(name=name, category=LogCategory.RUNTIME, **kwargs)


def traced_system(name: str | None = None, **kwargs) -> TracedContext:
    """Log a system-level operation."""
    return traced(name=name, category=LogCategory.SYSTEM, **kwargs)


def traced_backend(name: str | None = None, **kwargs) -> TracedContext:
    """Log a backend operation."""
    return traced(name=name, category=LogCategory.BACKEND, **kwargs)


@contextlib.contextmanager
def heartbeat(
    message: str,
    interval: float = 60.0,
    *,
    logger_name: str | None = None,
    progress_note: str | None = None,
    **extra_fields,
) -> Generator[None, None, None]:
    """Context manager that logs a periodic heartbeat during a long-running operation.

    Args:
        message: Description of the operation (e.g. "Model loading", "Generation").
        interval: Seconds between heartbeat log messages.
        logger_name: Logger name (pass ``__name__`` so heartbeat logs attribute
            to the calling module).
        progress_note: Optional sentence appended only to periodic ``... in progress``
            lines (so ``message`` can stay short for ``... complete`` / ``... failed``).
        **extra_fields: Additional structured fields passed to the logger
            (e.g. ``model="SmolLM3"``).
    """
    if interval <= 0:
        raise ValueError(f"heartbeat interval must be positive, got {interval}")
    _logger = get_logger(logger_name or __name__)
    stop = threading.Event()
    start = time.monotonic()

    def _extra() -> dict:
        return {"elapsed_seconds": round(time.monotonic() - start, 1), **extra_fields}

    def _run() -> None:
        while not stop.wait(timeout=interval):
            event = f"{message} in progress"
            if progress_note:
                event = f"{event}. {progress_note}"
            _logger.info(event, extra={"ctx": _extra()})

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    exc: BaseException | None = None
    try:
        yield
    except BaseException as e:
        exc = e
        raise
    finally:
        stop.set()
        thread.join(timeout=1)
        if exc is not None:
            ctx = {**_extra(), "error_type": type(exc).__name__}
            _logger.error(f"{message} failed", extra={"ctx": ctx})
        else:
            _logger.info(f"{message} complete", extra={"ctx": _extra()})


# ---------------------------------------------------------------------------
# Hardware sampling primitives (shared across training + generation backends)
# ---------------------------------------------------------------------------

#: Plain stdlib logger for the degraded-mode hardware-sampling primitives.
#: Avoids reentrancy with the structlog machinery this module configures.
_hw_logger = logging.getLogger(__name__)


def _default_nvml_device_index() -> int:
    """Physical NVML index of the first CUDA-visible device.

    NVML's ``nvmlDeviceGetHandleByIndex`` enumerates *physical* GPUs and
    ignores ``CUDA_VISIBLE_DEVICES``, whereas the workload (single-GPU here)
    runs on CUDA logical device 0 -- which the env var may remap to a different
    physical GPU. Returns the physical index of the first visible device so the
    sampler tracks the GPU the workload actually uses.

    Falls back to ``0`` when ``CUDA_VISIBLE_DEVICES`` is unset, empty, or not a
    plain integer list (e.g. ``GPU-<uuid>`` / ``MIG-...`` specs this does not
    decode) -- degraded mode, consistent with the rest of this primitive.
    """
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not raw:
        return 0
    first = raw.split(",")[0].strip()
    try:
        return int(first)
    except ValueError:
        return 0


class NvmlPeakSampler:
    """Daemon-thread sampler tracking peak device VRAM via NVML.

    Use as a context manager wrapping the work whose peak VRAM you want::

        with NvmlPeakSampler() as vram:
            ...  # build engine / run training / generate
        peak_gb = vram.peak_gb  # float | None

    Returns ``None`` from :attr:`peak_gb` when NVML isn't available (driver
    missing, pynvml import failed, device index invalid). Reads at the driver
    layer, so it sees allocations made by worker subprocesses regardless of
    which process holds the torch handle. Reports device-wide VRAM -- on a
    dedicated host that equals the workload's allocation; on a shared GPU it
    includes other process allocations.

    ``device_index`` defaults to the first ``CUDA_VISIBLE_DEVICES`` entry (see
    :func:`_default_nvml_device_index`) so the sampler follows the workload's
    GPU on multi-GPU hosts instead of always reading physical GPU 0. Pass an
    explicit index to override.
    """

    def __init__(self, device_index: int | None = None, interval_seconds: float = 0.25) -> None:
        self._device_index = _default_nvml_device_index() if device_index is None else device_index
        self._interval = interval_seconds
        self._stop = threading.Event()
        self._peak_bytes = 0
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._handle: Any = None
        self._pynvml: Any = None

    def __enter__(self) -> NvmlPeakSampler:
        try:
            import pynvml  # noqa: PLC0415 -- soft dep, no top-level cost
        except ImportError:
            _hw_logger.debug("nvml-sampler: pynvml unavailable; peak VRAM will be None")
            return self
        try:
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self._device_index)
        except pynvml.NVMLError as exc:  # driver missing, bad index, etc. -- degraded mode
            _hw_logger.warning("nvml-sampler: init failed; peak VRAM will be None: %s", exc)
            if self._pynvml is not None:
                try:
                    self._pynvml.nvmlShutdown()
                except self._pynvml.NVMLError:
                    _hw_logger.debug("nvml-sampler: nvmlShutdown failed after init error", exc_info=True)
            self._pynvml = None
            return self
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"nvml-sampler[{self._device_index}]")
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except self._pynvml.NVMLError:  # shutdown is best-effort; init already succeeded
                _hw_logger.debug("nvml-sampler: nvmlShutdown failed", exc_info=True)

    @property
    def peak_gb(self) -> float | None:
        """Peak device-wide VRAM (GiB) observed during sampling; ``None`` if NVML unavailable."""
        if self._pynvml is None:
            return None
        with self._lock:
            return self._peak_bytes / (1024**3)

    def _run(self) -> None:
        """Poll loop. Tolerates transient NVML errors without dying."""
        assert self._pynvml is not None
        while not self._stop.is_set():
            try:
                info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                used = int(info.used)
                with self._lock:
                    if used > self._peak_bytes:
                        self._peak_bytes = used
            except self._pynvml.NVMLError:  # transient driver hiccup -- keep sampling
                pass
            self._stop.wait(self._interval)


def read_loadavg() -> tuple[float, float, float] | None:
    """Return ``/proc/loadavg`` as a (1m, 5m, 15m) triple; ``None`` when unavailable.

    Linux-only. Cheap (one syscall). Safe to call from any process -- the read
    is host-scoped, not process-scoped. Designed to bracket a workload: caller
    reads pre + post, the pair is informative about whether host load drifted
    during the run.
    """
    try:
        with open("/proc/loadavg", encoding="utf-8") as f:
            parts = f.read().split()
        return (float(parts[0]), float(parts[1]), float(parts[2]))
    except (OSError, ValueError, IndexError):
        return None
