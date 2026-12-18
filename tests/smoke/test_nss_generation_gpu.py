# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""GPU SDK generation smoke tests -- full chain train+generate + manual VllmBackend."""

import sys

import pytest
import torch

from nemo_safe_synthesizer.data_processing.dataset_profile import DatasetProfile
from nemo_safe_synthesizer.errors import GenerationError
from nemo_safe_synthesizer.sdk.library_builder import SafeSynthesizer

pytestmark = [
    pytest.mark.requires_gpu,
    pytest.mark.vllm,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
    pytest.mark.skipif(sys.platform == "darwin", reason="Not applicable on macOS"),
]


@pytest.fixture(scope="class")
def fixture_trained_nss(_patch_attn_eager, fixture_base_smoke_config, fixture_gpu_smoke_df, tmp_path_factory):
    """Train once per class; both SDK chain and manual VllmBackend tests consume this."""
    save_path = tmp_path_factory.mktemp("gen-smoke")
    nss = SafeSynthesizer(config=fixture_base_smoke_config, save_path=save_path)
    nss.with_data_source(fixture_gpu_smoke_df).process_data().train()
    return nss


class TestNSSGenerationGPU:
    """GPU generation tests sharing a single training run via the fixture_trained_nss fixture."""

    def test_nss_full_chain_train_and_generate(self, fixture_trained_nss):
        """Train and generate through the full SDK chain.

        The tiny random model produces garbage output, so GenerationError
        (no valid records) is acceptable -- we just exercise the code path.
        """
        try:
            fixture_trained_nss.generate()
        except GenerationError as exc:
            assert "generation stopped prematurely" in str(exc).lower(), f"Unexpected GenerationError: {exc}"

    def test_manual_vllm_backend_with_local_model(self, fixture_trained_nss, fixture_local_tinyllama_dir):
        """Manually construct VllmBackend and generate with the saved adapter."""
        from nemo_safe_synthesizer.generation.vllm_backend import VllmBackend
        from nemo_safe_synthesizer.llm.metadata import ModelMetadata

        workdir = fixture_trained_nss._workdir
        config = fixture_trained_nss._nss_config
        metadata = ModelMetadata.from_metadata_json(workdir.metadata_file, workdir=workdir)
        backend = VllmBackend(
            config=config, model_metadata=metadata, workdir=workdir, dataset_profile=DatasetProfile(columns=[])
        )
        backend.initialize()
        backend.prepare_params(temperature=0.9, top_p=1.0, max_new_tokens=64)
        try:
            backend.generate()
        except GenerationError as exc:
            assert "generation stopped prematurely" in str(exc).lower(), f"Unexpected GenerationError: {exc}"


def test_nss_generates_with_a_loftq_adapter(
    _patch_attn_eager, fixture_base_smoke_config, fixture_gpu_smoke_df, tmp_path
):
    """VLLM loads the saved LoftQ adapter, of rank ``2 * lora_r``, on the unquantized model."""
    config = fixture_base_smoke_config.with_config_patch(
        {"training": {"quantization": "bnb-4bit", "peft_implementation": "loftq"}}
    )
    assert config.training.adapter_rank == 2 * config.training.lora_r
    nss = SafeSynthesizer(config=config, save_path=tmp_path)
    nss.with_data_source(fixture_gpu_smoke_df).process_data().train()
    try:
        nss.generate()
    except GenerationError as exc:
        assert "generation stopped prematurely" in str(exc).lower(), f"Unexpected GenerationError: {exc}"
