# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A CSV file read once and parsed as text, so every cell keeps the text the file wrote."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, TypeAlias
from urllib.parse import urlparse
from urllib.request import url2pathname

import pandas as pd

from ..errors import DataError, ParameterError

__all__ = ["TEXT_READ_EXCLUDED_LOAD_ARGS", "CsvSource"]

TEXT_READ_EXCLUDED_LOAD_ARGS = frozenset({"keep_default_na", "na_filter", "na_values"})
"""The missing-value options of ``pd.read_csv``, dropped from the text read, which keeps every cell.

The caller reads which cells count as missing from them; see ``dataset_profile.missing_text_values``.
"""

_TYPES = "Set the column's value_type in data.columns instead."
_NUMBER_FORMAT = "Set data.locale to a locale that writes numbers this way, such as de_DE for 1.234,5, instead."
_TYPED_READ_LOAD_ARGS: Mapping[str, str] = {
    "converters": _TYPES,
    "decimal": _NUMBER_FORMAT,
    "dtype": _TYPES,
    "false_values": _TYPES,
    "parse_dates": "Set the column's value_type: datetime, and its pattern for the date format, in data.columns instead.",
    "thousands": _NUMBER_FORMAT,
    "true_values": _TYPES,
}
"""``pd.read_csv`` options that make pandas type values, each with what replaces it.

Any of them would make pandas type the whole file, which changes the other columns too, such as
ZIP code ``02054`` to ``2054``, so ``CsvSource.load`` rejects them.
"""

# The extensions pandas uses to infer compression from a file name, in the order it checks them.
_Compression: TypeAlias = Literal["tar", "gzip", "bz2", "zip", "xz", "zstd"]
_COMPRESSION_BY_EXTENSION: tuple[tuple[str, _Compression], ...] = (
    (".tar", "tar"),
    (".tar.gz", "tar"),
    (".tar.bz2", "tar"),
    (".tar.xz", "tar"),
    (".gz", "gzip"),
    (".bz2", "bz2"),
    (".zip", "zip"),
    (".xz", "xz"),
    (".zst", "zstd"),
)
# Options that only apply when pandas opens the location itself; memory_map needs a real file descriptor.
_LOCATION_ONLY_LOAD_ARGS = frozenset({"compression", "memory_map", "storage_options"})


@dataclass(frozen=True, slots=True)
class CsvSource:
    """A CSV location and its raw bytes, read once.

    ``read_text`` parses the bytes with every cell kept as the text in the
    file, so a ZIP code ``"02054"`` stays ``"02054"`` and ``"N/A"`` stays
    ``"N/A"``. Value type detection then types each column. Keeping the bytes
    rather than a dataframe means each parse costs no memory until it is
    needed, and the file can change on disk in between without two parses
    disagreeing.

    Local paths, ``file://`` URLs, and ``http(s)`` URLs are read once with
    ``load``. Other locations, such as ``s3://`` URLs, keep no bytes:
    ``read_text`` lets pandas open the location each time.

    Example:
        source = CsvSource.load("patients.csv.gz", {"sep": ";"})
        text = source.read_text()
    """

    location: str
    """Path or URL the file was read from."""

    content: bytes | None = field(repr=False)
    """Raw file bytes, or ``None`` when pandas reads ``location`` directly."""

    load_args: Mapping[str, Any] = field(default_factory=dict)
    """Extra ``pd.read_csv`` options: parsing options such as ``sep``, and which cells count as missing."""

    @classmethod
    def load(cls, location: str, load_args: Mapping[str, Any] | None = None) -> CsvSource:
        """Read the raw bytes of ``location`` once.

        HTTP(S) URLs are fetched with ``httpx``, following redirects, and a
        ``storage_options`` mapping is sent as request headers, as pandas does.

        Args:
            location: Local path, ``file://`` URL, or other URL that pandas can read.
            load_args: Extra ``pd.read_csv`` options, such as ``sep``, ``encoding`` or ``na_values``.

        Raises:
            ParameterError: If ``load_args`` has an option that makes pandas type values, such as
                ``dtype``, ``parse_dates`` or ``decimal``; the message names what replaces each one.
            FileNotFoundError: If a local ``location`` does not exist.
            DataError: If an HTTP(S) request fails or returns an error status. The message names the
                URL without its credentials or query string (see ``redact_url``).
        """
        args = dict(load_args or {})
        if typed := [name for name in _TYPED_READ_LOAD_ARGS if name in args]:
            reasons = " ".join(f"{name}: {_TYPED_READ_LOAD_ARGS[name]}" for name in typed)
            raise ParameterError(
                f"CSV load options {typed!r} aren't supported: Safe Synthesizer reads every cell as text and "
                f"types each column itself, and a typed read would change the other columns too, such as "
                f"ZIP code 02054 to 2054. {reasons}"
            )
        return cls(location, _read_bytes(location, args.get("storage_options")), args)

    def read_text(self) -> pd.DataFrame:
        """Parse the file with every cell as the string written in it, including blanks and ``"N/A"``.

        Options in ``TEXT_READ_EXCLUDED_LOAD_ARGS`` are dropped; separators,
        encodings, and other parsing options still apply.
        """
        args = {key: value for key, value in self.load_args.items() if key not in TEXT_READ_EXCLUDED_LOAD_ARGS}
        return self._read_csv({**args, "dtype": str, "na_filter": False})

    def _read_csv(self, load_args: Mapping[str, Any]) -> pd.DataFrame:
        """Parse ``content``, or let pandas open ``location`` when no bytes were kept."""
        if self.content is None:
            return pd.read_csv(self.location, **load_args)
        args = {key: value for key, value in load_args.items() if key not in _LOCATION_ONLY_LOAD_ARGS}
        compression = load_args.get("compression", "infer")
        if compression == "infer":
            compression = _infer_compression(self.location)
        return pd.read_csv(BytesIO(self.content), compression=compression, **args)


def redact_url(url: str) -> str:
    """Return ``url`` without credentials, query string, or fragment, which can hold an access token.

    Example:
        ``"https://host/people.parquet?token=abc"`` returns ``"https://host/people.parquet"``.
    """
    if "://" not in url:
        return url
    parsed = urlparse(url)
    return parsed._replace(netloc=parsed.netloc.rpartition("@")[2], query="", fragment="").geturl()


def _read_bytes(location: str, storage_options: object) -> bytes | None:
    """Return the bytes at a local path or HTTP(S) URL, or ``None`` for locations pandas must open itself."""
    parsed = urlparse(location)
    if parsed.scheme in {"http", "https"}:
        import httpx

        headers = (
            {str(key): str(value) for key, value in storage_options.items()}
            if isinstance(storage_options, Mapping)
            else None
        )
        redacted = redact_url(location)
        try:
            # Like pandas, set no read timeout: large files over slow links must not fail midway.
            response = httpx.get(
                location, headers=headers, follow_redirects=True, timeout=httpx.Timeout(None, connect=30)
            )
            response.raise_for_status()
        # httpx puts the request URL, which a signed URL's token is part of, in its error messages, so they
        # are replaced without chaining.
        except httpx.HTTPStatusError as exc:
            status = f"{exc.response.status_code} {exc.response.reason_phrase}".strip()
            raise DataError(f"Could not read dataset from {redacted}: HTTP {status}") from None
        except httpx.HTTPError as exc:
            raise DataError(f"Could not read dataset from {redacted}: {type(exc).__name__}") from None
        return response.content
    if parsed.scheme == "file":
        return Path(url2pathname(parsed.path)).read_bytes()
    # A one-letter scheme is a Windows drive letter, as in "C:\data.csv".
    if len(parsed.scheme) <= 1:
        return Path(location).expanduser().read_bytes()
    return None


def _infer_compression(location: str) -> _Compression | None:
    """Return the compression pandas would infer from the file name of ``location``."""
    parsed = urlparse(location)
    lowered = (parsed.path if parsed.scheme in {"http", "https"} else location).lower()
    return next((method for extension, method in _COMPRESSION_BY_EXTENSION if lowered.endswith(extension)), None)
