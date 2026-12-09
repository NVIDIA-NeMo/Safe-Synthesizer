# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU timeseries smoke test -- TimeseriesBackend train + generate with inline stub."""

import sys

import pytest
import torch

from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.errors import GenerationError
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

pytestmark = [
    pytest.mark.requires_gpu,
    pytest.mark.vllm,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    pytest.mark.skipif(sys.platform == "darwin", reason="Not applicable on macOS"),
]


@pytest.mark.usefixtures("_patch_attn_eager")
def test_nss_timeseries_train_and_generate(fixture_local_tinyllama_dir, fixture_preflight_timeseries_df, tmp_path):
    """Train and generate through the TimeseriesBackend with inline stub data."""
    config = SafeSynthesizerParameters.from_params(
        replace_pii=None,
        use_llm=False,
        pretrained_model=str(fixture_local_tinyllama_dir),
        num_input_records_to_sample=10,
        num_records=5,
        lora_r=8,
        holdout=0,
        max_holdout=0,
        is_timeseries=True,
        timestamp_column="timestamp",
        timestamp_interval_seconds=60,
        group_training_examples_by="group_id",
        order_training_examples_by="timestamp",
    )
    nss = SafeSynthesizer(config=config, save_path=tmp_path)
    nss.with_data_source(fixture_preflight_timeseries_df).process_data().train()
    try:
        nss.generate()
    except GenerationError as exc:
        assert "generation stopped prematurely" in str(exc).lower(), f"Unexpected GenerationError: {exc}"

    # Verify TimeseriesBackend was used
    from nemo_safe_synthesizer.generation.timeseries_backend import TimeseriesBackend

    assert isinstance(nss.generator, TimeseriesBackend)
    assert nss.generator._group_prefixes
    assert all(
        prefix.startswith('{"group_id":') and ',"timestamp":' in prefix and prefix.endswith(',"')
        for prefix in nss.generator._group_prefixes.values()
    )
