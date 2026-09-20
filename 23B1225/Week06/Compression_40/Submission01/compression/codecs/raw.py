"""Passthrough codec: the tensor stored as-is in a chosen float dtype.

Used for everything a recipe keeps (norms, DeltaNet control parameters, small
tensors) and for the vision tower. The dtype is a parameter, not a default, so
the caller decides the dtype rule and the artifact records it.
"""

from __future__ import annotations

import sys

import torch

from ._common import check_payload

NAME = "raw"
FIELDS = ("w",)
REQUIRED_PARAMS = ("shape", "dtype")
ALLOWED_DTYPES = {"w": (torch.bfloat16, torch.float32, torch.float16)}

_SELF = sys.modules[__name__]

DTYPE_NAMES = {
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
    torch.float16: "float16",
}


@torch.no_grad()
def encode(t: torch.Tensor, dtype: torch.dtype) -> tuple[dict, dict]:
    """Store `t` in `dtype`. Returns (tensors, params)."""
    if dtype not in DTYPE_NAMES:
        raise ValueError(f"codec 'raw' cannot store dtype {dtype}; "
                         f"allowed {list(DTYPE_NAMES.values())}")
    w = t.detach().to(device="cpu", dtype=dtype).contiguous().clone()
    tensors = {"w": w}
    params = {"shape": list(w.shape), "dtype": DTYPE_NAMES[dtype]}
    check_payload(_SELF, tensors, params)
    return tensors, params


@torch.no_grad()
def dequantize(tensors: dict, params: dict) -> torch.Tensor:
    """Compression-side decode, used by techniques that need the stored value
    back (the decompression mirror is what validation uses)."""
    check_payload(_SELF, tensors, params)
    w = tensors["w"]
    if DTYPE_NAMES[w.dtype] != params["dtype"] or list(w.shape) != list(params["shape"]):
        raise ValueError(
            f"raw payload is {DTYPE_NAMES[w.dtype]} {list(w.shape)}, params say "
            f"{params['dtype']} {list(params['shape'])}")
    return w
