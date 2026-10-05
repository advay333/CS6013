"""Decoder for the passthrough codec: returns the stored tensor unchanged."""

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
def decode(tensors: dict, params: dict) -> torch.Tensor:
    check_payload(_SELF, tensors, params)
    w = tensors["w"]
    if DTYPE_NAMES[w.dtype] != params["dtype"] or list(w.shape) != list(params["shape"]):
        raise ValueError(
            f"raw payload is {DTYPE_NAMES[w.dtype]} {list(w.shape)}, params say "
            f"{params['dtype']} {list(params['shape'])}")
    return w
