# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dataset loading utilities for the CLI.

This module provides the DatasetInfo dataclass for loading datasets from
URLs or file paths.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Any, Self
from urllib.parse import urlparse

import pandas as pd
import yaml
from pydantic import BaseModel, Field

from ..data_processing.csv_source import CsvSource, redact_url
from ..errors import ParameterError
from ..observability import get_logger

logger = get_logger(__name__)


# Compression and archive suffixes pandas recognizes in a file name and undoes while reading.
_ARCHIVE_EXTENSIONS = frozenset({"gz", "bz2", "xz", "zst", "zip", "tar"})

# pd.read_json guesses types by default: "02054" becomes 2054, and numbers in a column named like a date
# become datetimes. JSON is read without guessing, so its strings go through the text rules as a CSV's cells do.
_JSON_TEXT_READ_ARGS: dict[str, Any] = {"dtype": False, "convert_dates": False}
_JSON_TYPES = "Set the column's value_type in data.columns instead."
_JSON_DATES = "Set the column's value_type: datetime, and its pattern for the date format, in data.columns instead."
_TYPED_READ_JSON_ARGS: dict[str, str] = {
    "convert_dates": _JSON_DATES,
    "date_unit": _JSON_DATES,
    "dtype": _JSON_TYPES,
    "dtype_backend": _JSON_TYPES,
    "keep_default_dates": _JSON_DATES,
}
"""``pd.read_json`` options that make pandas type values, each with what replaces it."""


def file_extension(url: str) -> str:
    """Return the lowercase extension of a path or URL, without the dot, ignoring any query string.

    Compression and ``tar`` suffixes are skipped, so the result names the format inside the archive.

    Example:
        ``"people.PARQUET"`` and ``"https://host/people.parquet?token=abc"`` both return ``"parquet"``,
        and ``"people.csv.gz"`` and ``"people.csv.tar.gz"`` return ``"csv"``.
    """
    suffixes = [suffix.lower().lstrip(".") for suffix in PurePosixPath(urlparse(url).path.replace("\\", "/")).suffixes]
    while len(suffixes) > 1 and suffixes[-1] in _ARCHIVE_EXTENSIONS:
        suffixes.pop()
    return suffixes[-1] if suffixes else ""


def _require_dataframe(value: object, *, url: str) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value
    raise TypeError(f"Expected dataset reader for {url} to return a pandas DataFrame, got {type(value).__name__}")


def _dynamic_callable(value: object) -> Any:
    """Widen a typed pandas reader callable to ``Any``.

    ty raises ``invalid-argument-type`` when a union of overloaded pandas reader
    callables is dispatched with ``**kwargs``. Erasing the callable type here
    keeps the runtime behavior unchanged while avoiding that diagnostic.
    """
    return value


class DatasetInfo(BaseModel):
    """Entry in the dataset registry."""

    name: str = Field(description=("Short name of the dataset. Used to fetch the dataset from the registry by name."))

    url: str = Field(
        description=(
            "URL or path to the dataset. "
            "If a relative path, it is joined with the base_url from the registry if present."
        )
    )

    overrides: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Config overrides for this dataset. "
            "These overrides take precedence over the values from the config file in "
            "the CLI, but are themselves overridden by any CLI args specifying config "
            "parameters."
        ),
    )

    load_args: dict[str, Any] | None = Field(
        default=None,
        description="Extra arguments needed by the data reader for this dataset.",
    )

    _registry: DatasetRegistry | None = None
    """Private attribute to keep a reference to an associated registry.

    Pydantic does not include this in the model schema, it is not serialized or
    deserialized, etc., so we manually manage it in the DatasetRegistry class.
    """

    def get_url(self) -> str:
        """Get url for the dataset with base_url from registry added if appropriate.

        If self.url is a relative path, it is joined with the base_url from the registry if present.
        Otherwise, self.url is returned as is.

        Returns:
            The realized url for the dataset.
        """
        # pathlib.Path will collapse double slashes, so we need to check for
        # http(s) urls explicitly and not always use Path. For this reason we
        # also return a string instead of a Path object.
        if self.url.startswith(("http://", "https://")):
            # URLs are absolute, so we return them as is.
            return self.url

        url = Path(self.url)
        if self._registry and self._registry.base_url and not url.is_absolute():
            if self._registry.base_url.startswith(("http://", "https://")):
                return self._registry.base_url.rstrip("/") + "/" + str(url)
            else:
                return str(Path(self._registry.base_url) / url)

        return self.url

    def fetch(self) -> pd.DataFrame:
        """Fetch the dataset and return a pandas DataFrame.

        Infers the file format from the URL extension and merges any ``load_args`` on top of per-format defaults.
        JSON and JSONL are read without type guessing (``dtype=False, convert_dates=False``): a string such
        as ``"02054"`` stays a string, for value type detection to type, while JSON numbers stay numbers.

        Returns:
            The dataset as a DataFrame.

        Raises:
            ParameterError: If a JSON or JSONL dataset's ``load_args`` has an option that makes pandas type
                values, such as ``dtype`` or ``convert_dates``; the message names what replaces each one.
            ValueError: If the file extension is not supported.
        """
        url = self.get_url()

        logger.info(f"Reading dataset from {redact_url(url)}")

        # Determine the file extension and appropriate reader
        reader: Any
        extension = file_extension(url)
        match extension:
            case "csv" | "txt":
                reader = _dynamic_callable(pd.read_csv)
                default_load_args: dict[str, Any] = {}
            case "json":
                reader = _dynamic_callable(pd.read_json)
                default_load_args = dict(_JSON_TEXT_READ_ARGS)
                _reject_typed_json_read(self.load_args)
            case "jsonl":
                reader = _dynamic_callable(pd.read_json)
                default_load_args = {**_JSON_TEXT_READ_ARGS, "lines": True}
                _reject_typed_json_read(self.load_args)
            case "parquet":
                reader = _dynamic_callable(pd.read_parquet)
                default_load_args = {}
            case _:
                if not extension:
                    extension = f"<no extension found on url '{redact_url(url)}'>"
                raise ValueError(f"Unsupported file extension: {extension}")

        # Merge load args: user-provided args override defaults
        final_load_args = {**default_load_args, **(self.load_args or {})}

        loggable_url = redact_url(url)
        try:
            return _require_dataframe(reader(url, **final_load_args), url=loggable_url)
        except Exception as e:
            # The error is raised again for the caller to report. The logged copy leaves out the traceback and
            # replaces the URL, since either can carry a signed URL's access token.
            message = str(e).replace(url, loggable_url)
            logger.error(f"Error reading dataset from {loggable_url}: {type(e).__name__}: {message}")
            raise

    def fetch_csv_source(self) -> CsvSource | None:
        """Read a CSV or TXT dataset's bytes once, to be parsed as text.

        ``CsvSource.read_text`` keeps every cell as the file wrote it, such as ``"02054"`` and
        ``"N/A"``, where ``fetch`` would type the columns; value type detection types each column
        from that text, and unchanged cells are written back out exactly as they appeared.

        Returns:
            The file's bytes with this dataset's ``load_args``, or ``None`` for formats other
            than CSV and TXT.

        Raises:
            ParameterError: If ``load_args`` has an option that makes pandas type values; see ``CsvSource.load``.
        """
        url = self.get_url()
        if file_extension(url) not in {"csv", "txt"}:
            return None
        logger.info(f"Reading dataset from {redact_url(url)}")
        return CsvSource.load(url, self.load_args)


def _reject_typed_json_read(load_args: dict[str, Any] | None) -> None:
    """Raise when ``load_args`` would make ``pd.read_json`` type values; column types come from ``data.columns``."""
    if typed := [name for name in _TYPED_READ_JSON_ARGS if name in (load_args or {})]:
        reasons = " ".join(f"{name}: {_TYPED_READ_JSON_ARGS[name]}" for name in typed)
        raise ParameterError(
            f"JSON load options {typed!r} aren't supported: Safe Synthesizer reads JSON without type guessing "
            f'and types each column itself, so a ZIP code such as "02054" stays as written. {reasons}'
        )


class DatasetRegistry(BaseModel):
    """Registry of datasets for easy reference by name.

    Datasets can be looked up by name via ``get_dataset``. If the name is
    not in the registry, a new ``DatasetInfo`` is created on-the-fly treating
    the name as a literal URL or path.

    When constructed, the DatasetRegistry automatically adds back-references to each entry in ``self.datasets`` so the
    ``DatasetInfo`` instances can resolve ``base_url``.
    """

    datasets: list[DatasetInfo] = Field(default_factory=list, description="List of datasets in the registry.")

    base_url: str | None = Field(
        default=None,
        description=(
            "Base URL for the registry. Any relative paths will be prepended with the base_url before "
            "attempting to load the dataset. This only applies to the datasets in the registry which have "
            "a relative url."
        ),
    )

    def __init__(self, **data):
        super().__init__(**data)
        for dataset in self.datasets:
            dataset._registry = self

    def get_dataset(self, url: str) -> DatasetInfo:
        """Look up a dataset by name, creating an ad-hoc entry if not found.

        When ``url`` matches a registered name the corresponding entry is
        returned. Otherwise a new ``DatasetInfo`` is created with the raw
        ``url`` as both name and path (without a registry back-reference, so
        relative paths resolve against the working directory).

        Args:
            url: Dataset name, URL, or file path.

        Returns:
            Matching or newly created ``DatasetInfo``.
        """
        for dataset in self.datasets:
            if dataset.name == url:
                return dataset

        # If the dataset is not already in the registry, create and add a new
        # DatasetInfo object to the registry. Deliberately do NOT set the
        # registry reference for this new dataset, this ensures its relative
        # paths resolve against the current working directory, not the
        # registry's base_url (if set).
        new_dataset = DatasetInfo(name=url, url=url, overrides=None, load_args=None)
        self.datasets.append(new_dataset)
        return new_dataset

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        """Load a ``DatasetRegistry`` from a YAML file.

        Args:
            path: Path to the YAML file.

        Returns:
            Parsed registry with back-references set on each dataset.

        Raises:
            FileNotFoundError: If ``path`` does not exist.
        """
        if not Path(path).exists():
            raise FileNotFoundError(f"File {path} does not exist")
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls.model_validate(data)
