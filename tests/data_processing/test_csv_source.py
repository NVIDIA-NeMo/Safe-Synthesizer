# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import gzip
from pathlib import Path

import httpx
import pytest

from nemo_safe_synthesizer.data_processing.csv_source import CsvSource
from nemo_safe_synthesizer.errors import DataError, ParameterError

_CSV = "zip,note\n02054,N/A\n10001,\n"


@pytest.mark.unit
class TestCsvSource:
    def test_text_read_parses_the_bytes_read_at_load(self, tmp_path: Path) -> None:
        path = tmp_path / "input.csv"
        path.write_text(_CSV)

        source = CsvSource.load(str(path))
        path.write_text("zip,note\n1,changed\n")

        assert source.read_text().to_dict("list") == {"zip": ["02054", "10001"], "note": ["N/A", ""]}

    @pytest.mark.parametrize(
        ("option", "value", "replacement"),
        [
            ("dtype", {"zip": int}, "value_type in data.columns"),
            ("converters", {"zip": int}, "value_type in data.columns"),
            ("parse_dates", ["visit"], "value_type: datetime, and its pattern"),
            ("true_values", ["yes"], "value_type in data.columns"),
            ("false_values", ["no"], "value_type in data.columns"),
            ("decimal", ",", "data.locale"),
            ("thousands", ".", "data.locale"),
        ],
    )
    def test_options_that_type_values_are_rejected(
        self, tmp_path: Path, option: str, value: object, replacement: str
    ) -> None:
        path = tmp_path / "input.csv"
        path.write_text(_CSV)

        with pytest.raises(ParameterError, match=rf"\['{option}'\] aren't supported") as error:
            CsvSource.load(str(path), {option: value})

        assert f"{option}: Set " in str(error.value) and replacement in str(error.value)

    def test_missing_value_and_parsing_options_are_kept(self, tmp_path: Path) -> None:
        path = tmp_path / "input.csv"
        path.write_text(_CSV.replace(",", ";"))

        source = CsvSource.load(str(path), {"sep": ";", "na_values": ["N/A"], "keep_default_na": False})

        assert source.read_text().to_dict("list") == {"zip": ["02054", "10001"], "note": ["N/A", ""]}

    def test_memory_map_is_ignored_when_parsing_retained_bytes(self, tmp_path: Path) -> None:
        path = tmp_path / "input.csv"
        path.write_text(_CSV)

        source = CsvSource.load(str(path), {"memory_map": True})

        assert source.read_text()["zip"].tolist() == ["02054", "10001"]

    def test_compression_is_inferred_from_the_file_name(self, tmp_path: Path) -> None:
        path = tmp_path / "input.csv.gz"
        path.write_bytes(gzip.compress(_CSV.encode()))

        source = CsvSource.load(str(path))

        assert source.read_text()["zip"].tolist() == ["02054", "10001"]

    def test_file_url_is_read_once(self, tmp_path: Path) -> None:
        path = tmp_path / "input.csv"
        path.write_text(_CSV)

        source = CsvSource.load(path.as_uri())

        assert source.content == _CSV.encode()

    def test_http_url_is_fetched_once_with_storage_options_as_headers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        requests: list[httpx.Request] = []

        def fake_get(url: str, *, headers: dict[str, str] | None, **kwargs: object) -> httpx.Response:
            request = httpx.Request("GET", url, headers=headers)
            requests.append(request)
            return httpx.Response(200, content=gzip.compress(_CSV.encode()), request=request)

        monkeypatch.setattr(httpx, "get", fake_get)

        source = CsvSource.load(
            "https://example.test/data/input.csv.gz?version=2", {"storage_options": {"Authorization": "token"}}
        )

        assert source.read_text()["zip"].tolist() == ["02054", "10001"]
        assert [request.headers["Authorization"] for request in requests] == ["token"]

    @pytest.mark.parametrize("status", [403, None])
    def test_failed_http_fetch_does_not_expose_url_credentials(
        self, monkeypatch: pytest.MonkeyPatch, status: int | None
    ) -> None:
        url = "https://user:secret@example.test/data/input.csv?token=abc"  # pragma: allowlist secret

        def fake_get(url: str, **kwargs: object) -> httpx.Response:
            request = httpx.Request("GET", url)
            if status is None:
                raise httpx.ConnectError(f"cannot connect to {url}", request=request)
            return httpx.Response(status, request=request)

        monkeypatch.setattr(httpx, "get", fake_get)

        with pytest.raises(DataError) as raised:
            CsvSource.load(url)

        assert "https://example.test/data/input.csv" in str(raised.value)
        assert "secret" not in str(raised.value)
        assert "token" not in str(raised.value)
        assert raised.value.__cause__ is None
        assert raised.value.__suppress_context__

    def test_other_url_schemes_are_left_to_pandas(self) -> None:
        source = CsvSource.load("s3://bucket/input.csv")

        assert source.content is None
