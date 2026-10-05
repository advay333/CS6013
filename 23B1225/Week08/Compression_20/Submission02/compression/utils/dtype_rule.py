"""The dtype rule for every tensor stored uncompressed.

Everything is bf16 except the Gated-DeltaNet decay parameter `A_log`, which is
fp32. The base checkpoint stores A_log in fp32, and vLLM allocates it in fp32
regardless of the serve dtype, so the decay the model computes from it is only
exact if we store it exactly. The error would otherwise compound once per token
across a 32K thinking chain. Cost: 24 tensors of 32 values, 1,536 extra bytes.

Techniques call `raw_dtype_for` when they keep a tensor; validation checks every
raw entry against it; the restorer applies the same rule on the way out.
"""

from __future__ import annotations

import fnmatch

import torch

FP32_PATTERNS = ("*linear_attn.A_log",)


def raw_dtype_for(name: str) -> torch.dtype:
    if any(fnmatch.fnmatch(name, p) for p in FP32_PATTERNS):
        return torch.float32
    return torch.bfloat16
