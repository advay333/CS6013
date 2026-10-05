"""Decoder for the grouped symmetric ternary codec.

    w' = (code - 1) * scale,  code in {0, 1, 2} packed 5 per byte

Dequantisation is in float32; the restorer casts once to the final dtype.
Mirrors `compression/codecs/ternary.py` by NAME, FIELDS and REQUIRED_PARAMS
and imports nothing from `compression/`.
"""

from __future__ import annotations

import sys
from math import prod

import torch

from ._common import check_payload
from .packing import unpack_trits

NAME = "ternary"
FIELDS = ("qweight", "scales")
REQUIRED_PARAMS = ("shape", "group_size", "pad")
ALLOWED_DTYPES = {
    "qweight": (torch.uint8,),
    "scales": (torch.float16,),
}

_SELF = sys.modules[__name__]


@torch.no_grad()
def decode(tensors: dict, params: dict) -> torch.Tensor:
    check_payload(_SELF, tensors, params)
    shape = list(params["shape"])
    gs, pad = int(params["group_size"]), int(params["pad"])
    scales = tensors["scales"].to(torch.float32)
    rows, groups = scales.shape
    exp_rows = prod(shape[:-1]) if len(shape) > 1 else 1
    if not shape or exp_rows != rows or shape[-1] + pad != groups * gs or not 0 <= pad < gs:
        raise ValueError(f"ternary geometry mismatch: shape {shape}, pad {pad}, "
                         f"group_size {gs}, stored {rows} x {groups}")
    n = rows * groups * gs
    if tensors["qweight"].numel() != -(-n // 5):
        raise ValueError(f"ternary packed size {tensors['qweight'].numel()}, "
                         f"expected {-(-n // 5)}")
    # A valid byte packs 5 trits: at most 2 * (1 + 3 + 9 + 27 + 81) = 242.
    # unpack_trits takes every digit mod 3, so a larger byte would decode to
    # plausible-looking wrong codes - check the bytes themselves.
    if bool((tensors["qweight"] > 242).any()):
        raise ValueError("ternary: packed byte > 242 is not 5 trits - corrupt payload")
    codes = unpack_trits(tensors["qweight"], n)
    t = codes.reshape(rows, groups, gs).to(torch.float32) - 1
    w = (t * scales.reshape(rows, groups, 1)).reshape(rows, groups * gs)
    if pad:
        w = w[:, : w.shape[1] - pad]
    return w.reshape(shape)
