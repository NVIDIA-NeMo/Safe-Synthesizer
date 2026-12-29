# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU smoke test for a tabular conditional request: train with shuffled columns, then generate from the saved run."""

from __future__ import annotations

import sys

import pandas as pd
import pytest
import torch

from nemo_safe_synthesizer.config.parameters import SafeSynthesizerParameters
from nemo_safe_synthesizer.generation.conditional import ConditionalGenerationError
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

from .conftest import train_with_sdk

pytestmark = [
    pytest.mark.requires_gpu,
    pytest.mark.vllm,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    pytest.mark.skipif(sys.platform == "darwin", reason="Not applicable on macOS"),
]


@pytest.mark.usefixtures("_patch_attn_eager")
def test_tabular_request_returns_one_held_row_per_request_row(
    fixture_local_tinyllama_dir, fixture_gpu_smoke_df, tmp_path
):
    """Run a tabular request through the generation-only SDK path on a model trained with shuffled columns.

    The tiny random model rarely writes a valid record, so the request can
    fail. A failure must report every request row and leave no results. A
    success must return one row per request row, in request order, holding the
    requested labels, even though ``num_records`` asks for a different count.
    """
    config = SafeSynthesizerParameters.from_params(
        replace_pii=None,
        pretrained_model=str(fixture_local_tinyllama_dir),
        num_input_records_to_sample=10,
        num_records=5,
        lora_r=8,
        holdout=0.05,
        use_shuffled_order=True,
        patience=1,
    )
    workdir = train_with_sdk(config, fixture_gpu_smoke_df, tmp_path)._workdir
    assert workdir is not None
    labels = pd.read_csv(workdir.dataset.training)["label"].head(2).tolist()
    request = pd.DataFrame({"label": [labels[0], labels[1], labels[0]]})

    synthesizer = SafeSynthesizer(config=None, workdir=workdir).with_conditional_dataset(request)
    try:
        synthesizer.load_from_save_path().generate()
    except ConditionalGenerationError as exc:
        assert exc.outcome.requested == len(request)
        assert {item.row for item in exc.outcome.unfulfilled} <= {1, 2, 3}
        assert not synthesizer._generated
        assert not hasattr(synthesizer.generator, "gen_results")
        return

    synthetic_df = synthesizer.generator.gen_results.df
    assert len(synthetic_df) == len(request)
    assert synthetic_df["label"].tolist() == request["label"].tolist()
