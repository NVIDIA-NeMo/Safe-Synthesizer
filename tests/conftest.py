# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Root-level pytest fixtures and hooks for the Safe Synthesizer test suite.

Provides directory-path fixtures, stub-dataset loaders, and mock processors
shared across unit, smoke, and e2e tests.
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest
from datasets import Dataset, load_dataset

from nemo_safe_synthesizer.config.inference_environment import INFERENCE_ENV_VARS

pytest_plugins = ("pytester",)


def _pytest_live_logging_requested(config: pytest.Config) -> bool:
    """Return whether pytest is configured to stream test logs live."""
    return config.getoption("capture", default=None) in {"no", "tee-sys"}


def _xdist_option_was_explicit() -> bool:
    """Return whether the command line explicitly selected an xdist worker count."""
    return any(arg in {"-n", "--numprocesses"} or arg.startswith(("-n", "--numprocesses=")) for arg in sys.argv[1:])


def _disable_default_xdist_for_live_logging(config: pytest.Config) -> None:
    """Let ``pytest -s`` stream logs by running tests in the current process."""
    if _xdist_option_was_explicit():
        return
    if hasattr(config.option, "numprocesses"):
        config.option.numprocesses = 0
    if hasattr(config.option, "dist"):
        config.option.dist = "no"


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Route NSS logs to stdout for local live-output pytest runs."""
    if not _pytest_live_logging_requested(config):
        return

    _disable_default_xdist_for_live_logging(config)

    os.environ.setdefault("NSS_LOG_FORMAT", "plain")
    os.environ.setdefault("NSS_LOG_COLOR", "false")
    os.environ.setdefault("NSS_LOG_LEVEL", "INFO")

    from nemo_safe_synthesizer.observability import initialize_observability

    initialize_observability()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Auto-mark test categories and skip GPU tests when CUDA is unavailable."""
    category_markers = {"unit", "e2e", "smoke"}
    gpu_items = []

    for item in items:
        marker_names = {marker.name for marker in item.iter_markers()}
        path_str = str(item.fspath)

        if "requires_gpu" in marker_names:
            gpu_items.append(item)

        if "/e2e/" in path_str:
            if "e2e" not in marker_names:
                item.add_marker(pytest.mark.e2e)
                marker_names.add("e2e")

        if "/smoke/" in path_str:
            if "smoke" not in marker_names:
                item.add_marker(pytest.mark.smoke)
                marker_names.add("smoke")

        if not marker_names.intersection(category_markers):
            item.add_marker(pytest.mark.unit)

    if not gpu_items:
        return

    require_cuda = os.environ.get("NSS_REQUIRE_CUDA") == "1"

    try:
        import torch
    except ImportError:
        if require_cuda:
            raise pytest.UsageError(
                "GPU CI requires PyTorch with CUDA support, but PyTorch could not be imported."
            ) from None
        raise

    if torch.cuda.is_available():
        return

    if require_cuda:
        raise pytest.UsageError("GPU CI requires CUDA, but torch.cuda.is_available() returned false.")

    skip_marker = pytest.mark.skip(reason="CUDA is not available")
    for item in gpu_items:
        item.add_marker(skip_marker)


@pytest.fixture(autouse=True)
def fixture_isolate_pii_inference(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep developer inference settings out of tests and block accidental vLLM launches.

    Without an endpoint, LLM-assisted PII planning starts a local vLLM server.
    Only ``requires_gpu`` tests may launch one; other tests fake the launch.
    """
    for name in INFERENCE_ENV_VARS:
        # ``delenv`` restores only a variable that was set, so set it first: a value the test or the CLI
        # writes later is then removed at teardown instead of leaking into later tests.
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    if request.node.get_closest_marker("requires_gpu") is not None:
        return

    def refuse_launch(*args: object, **kwargs: object) -> None:
        raise AssertionError("Unit tests must not launch a real vLLM server; set NSS_INFERENCE_ENDPOINT or fake it")

    monkeypatch.setattr("nemo_safe_synthesizer.pii_replacer.local_inference.server._launch", refuse_launch)


@pytest.fixture(autouse=True)
def fixture_isolate_deployment_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests opt into deployment type instead of inheriting process state."""
    monkeypatch.delenv("NEMO_DEPLOYMENT_TYPE", raising=False)


@pytest.fixture()
def fixture_yaml_config_str() -> str:
    """Return a representative YAML config string covering all SafeSynthesizerParameters sections."""
    return """
data:
  group_training_examples_by: null
  holdout: 0.05
  max_holdout: 2000
  max_sequences_per_example: 2
  order_training_examples_by: null
  random_state: 872602
evaluation:
  aia_enabled: true
  enabled: true
  mia_enabled: true
  pii_replay_enabled: true
  quasi_identifier_count: 3
  sqs_report_columns: 250
  sqs_report_rows: 5000
generation:
  invalid_fraction_threshold: 0.8
  num_records: 1000
  patience: 1
  repetition_penalty: 1.0
  structured_generation:
    enabled: false
  temperature: 0.9
  top_p: 1.0
privacy:
  delta: auto
  dp_enabled: false
  epsilon: 1.0
  per_sample_max_grad_norm: 1.0
replace_pii: null
training:
  batch_size: 1
  gradient_accumulation_steps: 8
  learning_rate: 0.0005
  lora_alpha_over_r: 1.0
  lora_r: 32
  lora_target_modules:
  - q_proj
  - k_proj
  - v_proj
  - o_proj
  lr_scheduler: cosine
  num_input_records_to_sample: auto
  pretrained_model: HuggingFaceTB/SmolLM3-3B
  rope_scaling_factor: auto
  validation_ratio: 0.0
  validation_steps: 15
  warmup_steps: 0.05
  weight_decay: 0.01
"""


@pytest.fixture(scope="session")
def tests_dir(request) -> Path:
    """Return the path to the tests directory; ``request`` is a built-in pytest fixture."""
    return Path(request.config.rootdir / "tests")


@pytest.fixture(scope="session")
def stub_datasets_dir(tests_dir) -> Path:
    """Path to the stub CSV/Parquet/JSON datasets used by test fixtures."""
    return tests_dir / "stub_datasets"


@pytest.fixture(scope="session")
def test_data_dir(tests_dir) -> Path:
    """Path to the ``tests/test_data/`` directory (tokenizers, PII data, etc.)."""
    return tests_dir / "test_data"


@pytest.fixture(scope="session")
def tokenizers_dir(test_data_dir) -> Path:
    """Path to the directory containing tokenizer fixtures."""
    return test_data_dir / "tokenizers"


@pytest.fixture(scope="session")
def stub_tokenizer_dir(tests_dir) -> Path:
    """Path to a minimal stub tokenizer used for fast unit tests."""
    return tests_dir / "stub_tokenizer"


@pytest.fixture(scope="session")
def e2e_config_dir(tests_dir) -> Path:
    """Path to YAML configs required by end-to-end tests."""
    return tests_dir / "e2e" / "required_configs"


@pytest.fixture(scope="session")
def fixture_session_cache_dir(tmp_path_factory) -> Path:
    """Create and return a session-scoped temporary directory for test caches."""
    dir = tmp_path_factory.mktemp("nss_pytest_cache")
    return dir


@pytest.fixture
def model_files_factory():
    """Return a helper that writes minimal Transformers-style model artifacts."""

    def write_model_files(
        path: Path, files: tuple[str, ...] = ("config.json", "tokenizer.json", "model.safetensors")
    ) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        for name in files:
            target = path / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("cached")
        return path

    return write_model_files


@pytest.fixture
def hf_cached_snapshot_factory(tmp_path: Path, model_files_factory):
    """Return a helper that writes a minimal Hugging Face cache snapshot.

    The directory shape intentionally follows HF Hub internals so cache-specific
    tests fail loudly if those internals change.
    """

    def write_cached_snapshot(
        repo_id: str = "nvidia/Nemotron-Mini-4B-Instruct",
        *,
        cache_root: Path | None = None,
        revision: str = "main",
        commit: str = "abc123",
        files: tuple[str, ...] = ("config.json", "tokenizer.json", "model.safetensors"),
    ) -> tuple[Path, Path]:
        resolved_cache_root = tmp_path / "hf-cache" if cache_root is None else cache_root
        repo_cache = resolved_cache_root / f"models--{repo_id.replace('/', '--')}"
        snapshot = repo_cache / "snapshots" / commit
        model_files_factory(snapshot, files)
        refs = repo_cache / "refs"
        refs.mkdir(parents=True, exist_ok=True)
        (refs / revision).write_text(commit)
        return resolved_cache_root, snapshot

    return write_cached_snapshot


@pytest.fixture
def hf_weight_index_factory():
    """Return a helper that writes an HF-style sharded weight index.

    The JSON shape intentionally mirrors Transformers sharded-weight metadata.
    """

    def write_weight_index(snapshot: Path, *, shards: tuple[str, ...]) -> None:
        weight_map = {f"layer_{idx}.weight": shard for idx, shard in enumerate(shards)}
        (snapshot / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))

    return write_weight_index


def load_test_dataset(
    dataset_file_name: str,
    datasets_dir: Path,
    data_format: str = "csv",
) -> Dataset:
    """Load a stub dataset file as a HuggingFace ``Dataset``.

    Args:
        dataset_file_name: Filename relative to *datasets_dir*.
        datasets_dir: Directory containing the dataset file.
        data_format: Format passed to ``load_dataset`` (default ``"csv"``).

    Returns:
        The train split of the loaded dataset.

    Raises:
        ValueError: If the loaded object is not a ``Dataset``.
    """
    dataset_path = datasets_dir / dataset_file_name
    data = load_dataset(data_format, data_files=str(dataset_path), cache_dir=None)["train"]
    if isinstance(data, Dataset):
        return data
    raise ValueError(f"Unsupported data type: {type(data)}")


def load_test_dataframe(filename: str, datasets_dir: Path) -> pd.DataFrame:
    """Load a stub dataset file as a pandas ``DataFrame``.

    Dispatches on the file extension: ``.csv``, ``.parquet``, ``.json``, and
    ``.jsonl`` are supported.

    Args:
        filename: Filename relative to *datasets_dir*.
        datasets_dir: Directory containing the dataset file.

    Returns:
        The loaded DataFrame.

    Raises:
        ValueError: If the file extension is not recognized.
    """
    dataset_path = datasets_dir / filename
    match dataset_path.suffix:
        case ".csv":
            return pd.read_csv(str(dataset_path))
        case ".parquet":
            return pd.read_parquet(dataset_path)

        case ".json":
            return pd.read_json(str(dataset_path))
        case ".jsonl":
            return pd.read_json(str(dataset_path), lines=True)

        case _:
            raise ValueError(f"Unknown dataset format: {dataset_path.suffix}")


@pytest.fixture(scope="session")
def fixture_smollm3_tokenizer(tokenizers_dir) -> str:
    """Return the path to the SmolLM3 tokenizer directory."""
    return str(tokenizers_dir / "smollm3b")


@pytest.fixture
def fixture_iris_dataset(stub_datasets_dir) -> Dataset:
    """Return the Iris dataset."""
    return load_test_dataset("iris.csv", stub_datasets_dir)


@pytest.fixture
def fixture_chickweight_dataset(stub_datasets_dir) -> Dataset:
    """Return the ChickWeight dataset."""
    return load_test_dataset("chickweight.csv", stub_datasets_dir)


@pytest.fixture
def fixture_dow_jones_index_dataset(stub_datasets_dir) -> Dataset:
    """Dow Jones Index dataset (group size 8) for group-by / order-by tests."""
    return load_test_dataset("dow_jones_index_group_size_8.csv", stub_datasets_dir)


@pytest.fixture
def fixture_sample_patient_dataset(stub_datasets_dir) -> Dataset:
    """Sample patient-events dataset (12 groups, 200 records) for grouped tests."""
    return load_test_dataset("sample-patient-events-12groups-200-records.csv", stub_datasets_dir)


@pytest.fixture
def fixture_sample_patient_dataframe(stub_datasets_dir) -> pd.DataFrame:
    """Sample patient-events dataset as a DataFrame."""
    return load_test_dataframe("sample-patient-events-12groups-200-records.csv", stub_datasets_dir)


@pytest.fixture
def fixture_sample_patient_redacted_dataframe(
    fixture_sample_patient_dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Patient-events DataFrame with the ``patient_name`` column replaced by ``"REDACTED"``."""
    redacted = fixture_sample_patient_dataframe.copy()
    redacted["patient_name"] = "REDACTED"
    return redacted


@pytest.fixture
def fixture_pems_sf_sample_dataset(stub_datasets_dir) -> Dataset:
    """PEMS-SF traffic-sensor sample for time-series-like tests."""
    return load_test_dataset("pems_sf_sample.csv", stub_datasets_dir)


@pytest.fixture
def fixture_embedded_carriage_return_dataframe(stub_datasets_dir) -> pd.DataFrame:
    """DataFrame with embedded carriage returns for serialization / regex edge-case tests."""
    return load_test_dataframe("embedded_carriage_return.parquet", stub_datasets_dir)


@pytest.fixture()
def fixture_mock_processor():
    """Mock processor returning a ``ParsedResponse`` with 3 valid and 1 invalid record."""
    stub_valid_records = [
        dict(some="value0", other=1),
        dict(some="value1", other=2),
        dict(some="value2", other=pd.NA),
    ]
    from unittest.mock import MagicMock

    from nemo_safe_synthesizer.generation.processors import ParsedRecord, ParsedResponse

    mock_processor = MagicMock()
    mock_processor.return_value = ParsedResponse(
        records=[
            *(ParsedRecord(text=str(r), parsed=r) for r in stub_valid_records),
            ParsedRecord(
                text="invalidjson",
                error=("some error msg", "some error msg"),
            ),
        ],
        prompt_number=1,
    )
    return mock_processor


@pytest.fixture()
def fixture_mock_processor_without_valid_records():
    """Mock processor returning a ``ParsedResponse`` with zero valid records."""
    from unittest.mock import MagicMock

    from nemo_safe_synthesizer.generation.processors import ParsedRecord, ParsedResponse

    mock_processor = MagicMock()
    mock_processor.return_value = ParsedResponse(
        records=[
            ParsedRecord(text="invalidjson", error=("some error msg", "some error msg")),
        ],
        prompt_number=1,
    )
    return mock_processor


@pytest.fixture
def fixture_lmsys_chat_non_english_dataset(stub_datasets_dir) -> pd.DataFrame:
    """LMSYS chat sample with non-English conversations, with its lists and dicts as JSON text, as a job stores them."""
    from nemo_safe_synthesizer.data_processing.dataset_profile import read_columns

    stored, _ = read_columns(
        load_test_dataframe("lmsys_chat_non_english_sample.jsonl", stub_datasets_dir), from_text=False
    )
    return stored


@pytest.fixture
def fixture_doc_summaries_dataset(stub_datasets_dir) -> pd.DataFrame:
    """Document-summaries dataset for free-text generation tests."""
    return load_test_dataframe("doc_summaries.csv", stub_datasets_dir)


@pytest.fixture
def fixture_clinc_oos_dataset(stub_datasets_dir) -> pd.DataFrame:
    """CLINC OOS (out-of-scope) intent dataset for free-text tests."""
    return load_test_dataframe("clinc_oos.csv", stub_datasets_dir)


@pytest.fixture
def fixture_tokenizer(fixture_smollm3_tokenizer):
    """Load the SmolLM3 tokenizer via ``AutoTokenizer``.

    Skips the requesting test if ``transformers`` is not installed.
    """
    transformers = pytest.importorskip(
        "transformers", reason="transformers is required (install with: uv sync --extra cpu)"
    )
    return transformers.AutoTokenizer.from_pretrained(fixture_smollm3_tokenizer)


def measured_schema(df: pd.DataFrame, profile: object = None) -> dict:
    """Return ``df``'s generation schema, with allowed values measured on ``df`` as a run's settings hold them.

    Columns ``profile`` lacks, or every column without one, are profiled from ``df`` first.
    """
    from nemo_safe_synthesizer.config.columns import ColumnSettings
    from nemo_safe_synthesizer.data_processing.dataset import computed_allowed_values, make_json_schema
    from nemo_safe_synthesizer.data_processing.dataset_profile import build_profile

    typed, built = build_profile(df, profile)  # ty: ignore[invalid-argument-type] -- None or a DatasetProfile
    settings = {
        column.name: ColumnSettings(**computed_allowed_values(typed[column.name], column))  # ty: ignore[invalid-argument-type] -- allowed-value fields
        for column in built.columns
    }
    return make_json_schema(typed, built, settings)


@pytest.fixture(name="measured_schema")
def fixture_measured_schema():
    """Return ``measured_schema``, which builds a DataFrame's generation schema as a run does."""
    return measured_schema


@pytest.fixture
def fixture_lmsys_dataset_jsonl_and_schema(
    fixture_lmsys_chat_non_english_dataset,
) -> tuple[str, dict]:
    """LMSYS non-English chat dataset serialized as JSONL with its inferred JSON schema."""
    from nemo_safe_synthesizer.data_processing.record_utils import records_to_jsonl

    return records_to_jsonl(fixture_lmsys_chat_non_english_dataset), measured_schema(
        fixture_lmsys_chat_non_english_dataset
    )


@pytest.fixture
def fixture_valid_iris_dataset_jsonl_and_schema(
    fixture_iris_dataset,
) -> tuple[str, dict]:
    """First 5 Iris rows as JSONL with inferred JSON schema for processor / regex tests."""
    from io import StringIO

    sample_df = pd.DataFrame(fixture_iris_dataset[:5])
    str_buffer = StringIO()
    sample_df.to_json(str_buffer, orient="records", lines=True)
    return str_buffer.getvalue(), measured_schema(sample_df)
