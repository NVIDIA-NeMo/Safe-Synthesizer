# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU smoke test -- a static conditional request on a tiny time-series model trained with shuffled column order."""

from __future__ import annotations

import sys

import pandas as pd
import pytest
import torch

from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.generation.conditional import ConditionalGenerationError, ConditionalMode
from nemo_safe_synthesizer.generation.timeseries_backend import TimeseriesBackend
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

from .conftest import train_with_sdk

pytestmark = [
    pytest.mark.requires_gpu,
    pytest.mark.vllm,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    pytest.mark.skipif(sys.platform == "darwin", reason="Not applicable on macOS"),
]


@pytest.fixture
def fixture_device_readings_df() -> pd.DataFrame:
    """Four fixed-shape devices, 50 readings each a minute apart; each device keeps one ``mode``."""
    start = pd.Timestamp("2024-01-01 00:00:00")
    rows = []
    for group_idx in range(4):
        for i in range(50):
            rows.append(
                {
                    "group_id": f"group_{group_idx:02d}",
                    "timestamp": start + pd.Timedelta(seconds=60 * i),
                    "mode": "boost" if group_idx % 2 else "eco",
                    "value": group_idx * 1000 + i,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.usefixtures("_patch_attn_eager")
def test_static_request_holds_its_value_on_every_generated_row(
    fixture_local_tinyllama_dir, fixture_device_readings_df, tmp_path
):
    """Train with shuffled column order, then generate one requested device holding ``mode``.

    A randomly initialized tiny model rarely completes a whole sequence, so the
    job may fail. A failed job must publish no data; a completed one must hold
    the requested value on every row of the requested group only.
    """
    config = SafeSynthesizerParameters.from_params(
        replace_pii=None,
        pretrained_model=str(fixture_local_tinyllama_dir),
        num_input_records_to_sample=10,
        num_records=5,
        lora_r=8,
        holdout=0,
        is_timeseries=True,
        timestamp_column="timestamp",
        timestamp_interval_seconds=60,
        group_training_examples_by="group_id",
        order_training_examples_by="timestamp",
        use_shuffled_order=True,
    )
    trained = train_with_sdk(config, fixture_device_readings_df, tmp_path)
    request = pd.DataFrame({"group_id": ["group_01"], "mode": ["boost"]})

    nss = SafeSynthesizer(config=None, workdir=trained._workdir).with_conditional_dataset(request)
    nss.load_from_save_path()
    try:
        nss.generate()
    except ConditionalGenerationError as exc:
        assert exc.outcome.mode is ConditionalMode.STATIC
        assert exc.outcome.requested == 1
        assert isinstance(nss.generator, TimeseriesBackend)
        assert not hasattr(nss.generator, "gen_results")
        return

    assert isinstance(nss.generator, TimeseriesBackend)
    assert nss.generator._group_prefixes == {
        "group_01": '{"group_id":"group_01","timestamp":"2024-01-01 00:00:00","mode":"boost","'
    }
    generated = nss.generator.gen_results.df
    assert not generated.empty
    assert set(generated["group_id"]) == {"group_01"}
    assert (generated["mode"] == "boost").all()
