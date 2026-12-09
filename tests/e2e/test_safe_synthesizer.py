# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Basic e2e tests for NeMo Safe Synthesizer package.

WARNING: Tests are not currently hermetic and require internet access for:
- fetching the financial transactions dataset from github
- loading model weights from huggingface hub
"""

# ruff: noqa: E402
import importlib
import sys

import pytest

# Skip all tests in this module if sentence_transformers is not available
pytest.importorskip(
    "sentence_transformers",
    reason=(
        "sentence_transformers and a GPU are required for these tests "
        "(install with: mise run bootstrap-nss cu129 or cu130)"
    ),
)

# Skip all tests in this module if vllm is not properly available.
vllm = pytest.importorskip(
    "vllm",
    reason=("vllm with GPU support is required for these tests (install with: mise run bootstrap-nss cu129 or cu130)"),
)

try:
    importlib.import_module("vllm")
except ImportError:
    skip_reason = (
        "vllm with GPU support is required for these tests (install with: mise run bootstrap-nss cu129 or cu130)"
    )
    pytest.skip(skip_reason, allow_module_level=True)  # ty: ignore[invalid-argument-type,too-many-positional-arguments]


from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.observability import get_logger
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

logger = get_logger(__name__)

E2E_PRETRAINED_MODELS = [
    pytest.param("mistralai/Mistral-7B-Instruct-v0.3", id="mistral"),
    pytest.param("HuggingFaceTB/SmolLM3-3B", id="smollm3"),
    pytest.param("TinyLlama/TinyLlama-1.1B-Chat-v1.0", id="tinyllama"),
]


def _assert_evaluation_report_rendered(report_html: str | None) -> None:
    assert report_html is not None
    assert "Synthetic Quality Score" in report_html
    assert "Text Semantic Similarity" in report_html


@pytest.mark.e2e
@pytest.mark.requires_gpu
@pytest.mark.timeout(1800)
@pytest.mark.skipif(sys.platform == "darwin", reason="Not applicable on macOS")
@pytest.mark.parametrize("pretrained_model", E2E_PRETRAINED_MODELS)
def test_train_and_generate_dp(fixture_financial_transactions_dataset, fixture_save_path, pretrained_model):
    df = fixture_financial_transactions_dataset
    config = SafeSynthesizerParameters.from_params(
        replace_pii=None,
        use_llm=False,
        num_input_records_to_sample=1500,
        pretrained_model=pretrained_model,
        dp_enabled=True,
        epsilon=100.0,
        num_records=100,
        structured_generation={
            "enabled": True,
        },
    )
    logger.info(f"Running DP test with config: {config}")

    nss = SafeSynthesizer(config=config, save_path=fixture_save_path).with_data_source(df)
    nss.run()
    result = nss.results

    assert result.synthetic_data is not None
    assert result.synthetic_data.shape == (config.generation.num_records, df.shape[1])
    assert result.summary.timing.training_time_sec is not None and result.summary.timing.training_time_sec > 0
    assert result.summary.timing.generation_time_sec is not None and result.summary.timing.generation_time_sec > 0
    assert result.summary.timing.evaluation_time_sec is not None and result.summary.timing.evaluation_time_sec > 0
    _assert_evaluation_report_rendered(result.evaluation_report_html)


@pytest.mark.e2e
@pytest.mark.requires_gpu
@pytest.mark.timeout(1800)
@pytest.mark.skipif(sys.platform == "darwin", reason="Not applicable on macOS")
@pytest.mark.parametrize("pretrained_model", E2E_PRETRAINED_MODELS)
def test_train_and_generate_defaults(fixture_financial_transactions_dataset, fixture_save_path, pretrained_model):
    df = fixture_financial_transactions_dataset
    config = SafeSynthesizerParameters.from_params(
        replace_pii=None,
        use_llm=False,
        num_input_records_to_sample=5000,
        pretrained_model=pretrained_model,
    )
    logger.info(f"Running test_train_and_generate_defaults with config: {config}")

    nss = SafeSynthesizer(config=config, save_path=fixture_save_path).with_data_source(df)
    nss.run()
    result = nss.results

    assert result.synthetic_data is not None
    assert result.synthetic_data.shape == (config.generation.num_records, df.shape[1])
    assert result.summary.timing.training_time_sec is not None and result.summary.timing.training_time_sec > 0
    assert result.summary.timing.generation_time_sec is not None and result.summary.timing.generation_time_sec > 0
    assert result.summary.timing.evaluation_time_sec is not None and result.summary.timing.evaluation_time_sec > 0
    _assert_evaluation_report_rendered(result.evaluation_report_html)
