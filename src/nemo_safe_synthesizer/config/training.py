# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import StrEnum
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Self,
)

from pydantic import Field, field_validator, model_validator

from ..configurator.parameters import (
    Parameters,
)
from ..configurator.validators import (
    ValueValidator,
    range_validator,
)
from ..errors import ParameterError
from .base import LRScheduler
from .types import (
    AUTO_STR,
    AutoFloatParam,
    AutoIntParam,
    OptionalAutoInt,
)

if TYPE_CHECKING:
    from transformers.utils.quantization_config import QuantizationConfigMixin

__all__ = [
    "PeftImplementation",
    "Quantization",
    "TrainingHyperparams",
]


class Quantization(StrEnum):
    """How the base model's weights are stored during training.

    The adapter always trains in bf16; this only changes the frozen base weights. Members are string values so
    they serialize cleanly through pydantic and JSON configs. Only bitsandbytes schemes are offered, because
    transformers can train LoRA adapters only on bitsandbytes-quantized models.

    - ``none``: load the base model in bf16.
    - ``bnb-4bit``: bitsandbytes NF4 with double quantization (QLoRA). Required by LoftQ.
    - ``bnb-8bit``: bitsandbytes int8.
    """

    NONE = "none"
    BNB_4BIT = "bnb-4bit"
    BNB_8BIT = "bnb-8bit"

    @property
    def bits(self) -> int:
        """Bits per base-model weight, for memory estimates."""
        return {Quantization.NONE: 16, Quantization.BNB_4BIT: 4, Quantization.BNB_8BIT: 8}[self]

    def to_transformers_config(self) -> QuantizationConfigMixin | None:
        """Build the transformers ``quantization_config`` for this scheme, or ``None`` for ``none``."""
        if self is Quantization.NONE:
            return None
        import torch
        from transformers import BitsAndBytesConfig

        if self is Quantization.BNB_8BIT:
            return BitsAndBytesConfig(load_in_8bit=True)
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )


class PeftImplementation(StrEnum):
    """How the LoRA adapter's weights start.

    - ``lora``: standard LoRA, with the adapter starting at zero. With a ``bnb-4bit`` base this is QLoRA.
    - ``loftq``: LoftQ. Starts the adapter at the low-rank part of the gap between the original and the
      4-bit-quantized weights, so training starts closer to the original model. Requires
      ``quantization: bnb-4bit``.
    """

    LORA = "lora"
    LOFTQ = "loftq"


ValueGTZero = ValueValidator(lambda p: range_validator(p, lambda v: v >= 0))


def is_valid_warmup(value: float) -> bool:
    """Whether a warmup setting is a usable ratio or step count.

    Mirrors how transformers interprets ``warmup_steps``: ``0`` disables warmup,
    values below 1 are a ratio of total training steps, and values of 1 or more
    are an absolute step count. Fractional values of 1 or more are rejected
    because transformers truncates them (``1.5`` silently becomes ``1``), and
    non-finite values are rejected because they raise ``OverflowError`` once
    converted to an integer.
    """
    return math.isfinite(value) and value >= 0 and (value < 1 or float(value).is_integer())


class TrainingHyperparams(Parameters):
    """Hyperparameters that control the training process behavior.

    This class contains all the fine-tuning hyperparameters that control how the model
    learns, including learning rates, batch sizes, LoRA configuration, and optimization
    settings. These parameters directly affect training performance and quality.
    """

    removed_legacy_fields: ClassVar[frozenset[str]] = frozenset({"warmup_ratio", "quantization_bits"})
    removed_legacy_fields_message: ClassVar[str] = (
        "warmup_ratio and quantization_bits were removed in NSS 0.2.0. Use training.warmup_steps instead of "
        "warmup_ratio (a value in (0, 1) is read as a ratio of total training steps), and "
        "training.quantization (bnb-4bit or bnb-8bit) instead of quantization_bits."
    )
    moved_legacy_fields: ClassVar[Mapping[str, str]] = MappingProxyType(
        {
            name: (
                "training.quantize_model and training.quantization_scheme became training.quantization: none, "
                "bnb-4bit or bnb-8bit"
            )
            for name in ("quantize_model", "quantization_scheme")
        }
    )

    @field_validator("peft_implementation", mode="before")
    @classmethod
    def _reject_qlora(cls, value: object) -> object:
        """Name the replacement for the retired ``QLORA`` value instead of listing the valid ones."""
        if isinstance(value, str) and value.lower() == "qlora":
            raise ParameterError(
                "training.peft_implementation 'QLORA' was removed in configuration schema_version 4: set "
                "peft_implementation: lora. QLORA didn't quantize by itself, so set training.quantization "
                "separately: none if quantize_model was false or unset, else the quantization_scheme it used "
                "(bnb-8bit if unset)."
            )
        return value

    @model_validator(mode="after")
    def _check_loftq_quantization(self) -> Self:
        """LoftQ starts the adapter from the 4-bit quantization error, so it needs a 4-bit base."""
        if self.peft_implementation is PeftImplementation.LOFTQ and self.quantization is not Quantization.BNB_4BIT:
            raise ParameterError(
                "training.peft_implementation: loftq requires training.quantization: bnb-4bit; "
                f"got {self.quantization.value}."
            )
        return self

    @model_validator(mode="after")
    def _check_lora_alpha(self) -> Self:
        """A LoRA alpha of 0 scales the adapter to nothing, and LoftQ's starting weights to inf and NaN."""
        if self.lora_alpha == 0:
            raise ParameterError(
                f"training.lora_alpha_over_r {self.lora_alpha_over_r} times lora_r {self.lora_r} gives a LoRA alpha "
                "of 0, which leaves nothing to train; raise lora_r or lora_alpha_over_r so their product is at least 1."
            )
        return self

    num_input_records_to_sample: Annotated[
        AutoIntParam,
        ValueGTZero,
        Field(
            title="num_input_records_to_sample",
            description=(
                "Number of records the model will see during training. This parameter is a "
                "proxy for training time. For example, if its value is the same size as the "
                "input dataset, this is like training for a single epoch. If its value "
                "is larger, this is like training for multiple (possibly fractional) epochs. "
                "If its value is smaller, this is like training for a fraction of an epoch. "
                "Supports 'auto' where a reasonable value is chosen based on other config "
                "params and data."
            ),
        ),
    ] = AUTO_STR

    batch_size: Annotated[
        int,
        ValueValidator(value_func=lambda v: v >= 1),
        Field(
            title="batch_size",
            description="The batch size per device for training. Must be >= 1.",
        ),
    ] = 1

    gradient_accumulation_steps: Annotated[
        int,
        ValueValidator(value_func=lambda v: v >= 1),
        Field(
            title="gradient_accumulation_steps",
            description=(
                "Number of update steps to accumulate the gradients for, before "
                "performing a backward/update pass. This technique increases "
                "the effective batch size that will fit into GPU memory. Must be >= 1."
            ),
        ),
    ] = 8

    weight_decay: Annotated[
        float,
        ValueValidator(value_func=lambda v: 0 < v < 1),
        Field(
            title="weight_decay",
            description=(
                "The weight decay to apply to all layers except all bias and "
                "LayerNorm weights in the AdamW optimizer. Must be in (0, 1)."
            ),
        ),
    ] = 0.01

    warmup_steps: Annotated[
        float,
        ValueValidator(value_func=is_valid_warmup),
        Field(
            title="warmup_steps",
            description=(
                "Linear warmup from 0 to the learning rate. "
                "A whole number of 1 or more sets the exact number of warmup steps; "
                "a float in (0, 1) is treated as a ratio of total training steps; "
                "0 disables warmup. "
                "Must be finite and >= 0, and cannot be fractional at or above 1."
            ),
        ),
    ] = 0.05

    lr_scheduler: Annotated[
        str,
        Field(
            title="lr_scheduler",
            description=(
                "The scheduler type to use. See the HuggingFace documentation of ``SchedulerType`` for all possible values."
            ),
        ),
    ] = LRScheduler.COSINE.value

    learning_rate: Annotated[
        AutoFloatParam,
        ValueValidator(lambda p: range_validator(p, lambda v: 0 < v < 1)),
        Field(
            title="learning_rate",
            description=(
                "The initial learning rate for `AdamW` optimizer. Must be in (0, 1). "
                "Setting to 'auto' uses a model-specific default if one exists."
            ),
        ),
    ] = AUTO_STR

    lora_r: Annotated[
        int,
        ValueValidator(value_func=lambda v: v > 0),
        Field(
            title="lora_r",
            description=(
                "The rank of the LoRA update matrices. "
                "Lower rank results in smaller update matrices with fewer trainable parameters. "
                "Must be > 0."
            ),
        ),
    ] = 32

    lora_alpha_over_r: Annotated[
        float,
        ValueValidator(value_func=lambda v: (v >= 0.5) and (v <= 3)),
        Field(
            title="lora_alpha_over_r",
            description=(
                "The ratio of the LoRA scaling factor (alpha) to the LoRA rank. "
                "Empirically, this parameter works well when set to 0.5, 1, or 2. "
                "Must be in [0.5, 3]."
            ),
        ),
    ] = 1.0

    lora_target_modules: Annotated[
        list[str],
        Field(
            title="lora_target_modules",
            description=(
                "The list of transformer modules to apply LoRA to. Possible modules: "
                "'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'."
            ),
        ),
    ] = ["q_proj", "k_proj", "v_proj", "o_proj"]

    rope_scaling_factor: Annotated[
        OptionalAutoInt,
        ValueValidator(lambda p: range_validator(p, lambda v: v >= 1)),
        Field(
            title="rope_scaling_factor",
            description="Scale the base LLM's context length by this factor using RoPE scaling. Must be >= 1 or 'auto'.",
        ),
    ] = AUTO_STR

    validation_ratio: Annotated[
        float,
        ValueValidator(value_func=lambda v: 0 <= v <= 1),
        Field(
            title="validation_ratio",
            description=(
                "The fraction of the training data used for validation. Must be in [0, 1]. "
                "If set to 0, no validation will be performed. "
                "If set larger than 0, validation loss will be computed and reported "
                "throughout training."
            ),
        ),
    ] = 0.0

    validation_steps: Annotated[
        int,
        ValueValidator(value_func=lambda v: v > 0),
        Field(
            title="validation_steps",
            description="The number of steps between validation checks for the HF Trainer arguments. Must be > 0.",
        ),
    ] = 15

    pretrained_model: Annotated[
        str,
        Field(
            title="pretrained_model",
            description=(
                "Pretrained model to use for fine-tuning. Defaults to SmolLM3. "
                "May be a Hugging Face model ID (loaded from the Hugging Face Hub or cache) "
                "or a local path. See security note in docs before using untrusted sources."
            ),
        ),
    ] = "HuggingFaceTB/SmolLM3-3B"

    quantization: Annotated[
        Quantization,
        Field(
            title="quantization",
            description=(
                "How the base model's weights are stored during training: ``none`` (bf16), ``bnb-4bit`` "
                "(bitsandbytes NF4, as in QLoRA), or ``bnb-8bit`` (bitsandbytes int8). Quantizing reduces GPU "
                "memory and may reduce quality. Generation always loads the unquantized model."
            ),
        ),
    ] = Quantization.NONE

    peft_implementation: Annotated[
        PeftImplementation,
        Field(
            title="peft_implementation",
            description=(
                "How the LoRA adapter's weights start: ``lora`` starts them at zero; ``loftq`` starts them at the "
                "low-rank part of the 4-bit quantization error, so training starts closer to the original model. "
                "``loftq`` requires ``quantization: bnb-4bit`` and saves an adapter of twice ``lora_r``."
            ),
        ),
    ] = PeftImplementation.LORA

    max_vram_fraction: Annotated[
        float,
        ValueValidator(value_func=lambda v: 0 <= v <= 1),
        Field(
            title="max_vram_fraction",
            description="The fraction of the total VRAM to use for training. Modify this to allow longer sequences. Must be in [0, 1].",
        ),
    ] = 0.80

    attn_implementation: Annotated[
        str,
        Field(
            title="attn_implementation",
            description=(
                "The attention implementation to use for model loading. "
                "Default uses 'sdpa' (PyTorch scaled dot product attention) for broad compatibility. "
                "Other common values: 'flash_attention_2' (requires flash-attn pip package), "
                "'flash_attention_3' (requires flash-attn-3 support), 'eager' (standard PyTorch). "
                "Custom HuggingFace Kernels Hub paths (e.g. 'kernels-community/flash-attn2') are also supported."
            ),
        ),
    ] = "sdpa"

    @property
    def effective_batch_size(self) -> int:
        """Effective batch size = ``batch_size * gradient_accumulation_steps``.

        This is the number of examples that contribute to each optimizer
        update (the "global" batch seen by the loss curve). Canonical
        source for any caller that needs this product -- used by preflight
        checks and logged by the training callbacks.
        """
        return self.batch_size * self.gradient_accumulation_steps

    @property
    def lora_alpha(self) -> int:
        """The LoRA scaling factor: ``lora_alpha_over_r * lora_r``, rounded down to a whole number."""
        return int(self.lora_alpha_over_r * self.lora_r)

    @property
    def adapter_rank(self) -> int:
        """Rank of the saved adapter: ``lora_r``, or twice that for LoftQ.

        A LoftQ adapter is trained on the 4-bit model, but generation loads the unquantized one, so the saved
        adapter also undoes the starting LoftQ weights, which doubles its rank.
        """
        return 2 * self.lora_r if self.peft_implementation is PeftImplementation.LOFTQ else self.lora_r
