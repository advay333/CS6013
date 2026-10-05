"""Decoder for the grouped integer codec with a per-input-channel pre-scale.

    W = affine_int_decode(qweight, scales, zeros) / pre_scale

The stored codes describe W * diag(pre_scale); dividing each input channel by
its pre-scale restores an approximation of W itself. Dequantisation is in
float32; the restorer casts once to the final dtype.

Mirrors `compression/codecs/affine_int_awq.py` by NAME, FIELDS and
REQUIRED_PARAMS and imports nothing from `compression/`.
"""

from __future__ import annotations

import sys

import torch

from . import affine_int
from ._common import check_payload

NAME = "affine_int_awq"
FIELDS = ("qweight", "scales", "zeros", "pre_scale")
REQUIRED_PARAMS = ("shape", "bits", "group_size", "pad")
ALLOWED_DTYPES = {
    "qweight": (torch.uint8,),
    "scales": (torch.float16,),
    "zeros": (torch.uint8,),
    "pre_scale": (torch.float16,),
}

_SELF = sys.modules[__name__]


@torch.no_grad()
def decode(tensors: dict, params: dict) -> torch.Tensor:
    check_payload(_SELF, tensors, params)
    w = affine_int.decode({k: tensors[k] for k in affine_int.FIELDS}, params)
    s = tensors["pre_scale"].to(torch.float32)
    if s.dim() != 1 or s.numel() != w.shape[-1]:
        raise ValueError(f"affine_int_awq: pre_scale has shape {tuple(s.shape)}, "
                         f"expected [{w.shape[-1]}]")
    if not torch.isfinite(s).all() or bool((s <= 0).any()):
        raise ValueError("affine_int_awq: pre_scale must be finite and positive")
    return w / s
