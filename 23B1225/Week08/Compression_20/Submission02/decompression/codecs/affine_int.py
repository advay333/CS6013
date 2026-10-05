"""Decoder for the grouped asymmetric integer codec.

    w' = (code - zero) * scale

Dequantisation is done in float32; the restorer casts once to the final dtype,
so the target dtype costs nothing in arithmetic accuracy. Ported unchanged from
the Week05 `dequantize.rtn_dequantize`, with geometry checks added so metadata
that does not match the stored tensors fails here instead of scrambling weights.
"""

from __future__ import annotations

import sys
from math import prod

import torch

from ._common import check_payload
from .packing import unpack_bits

NAME = "affine_int"
FIELDS = ("qweight", "scales", "zeros")
REQUIRED_PARAMS = ("shape", "bits", "group_size", "pad")
ALLOWED_DTYPES = {
    "qweight": (torch.uint8,),
    "scales": (torch.float16,),
    "zeros": (torch.uint8,),
}

_SELF = sys.modules[__name__]


@torch.no_grad()
def decode(tensors: dict, params: dict) -> torch.Tensor:
    check_payload(_SELF, tensors, params)
    shape = list(params["shape"])
    bits, gs, pad = int(params["bits"]), int(params["group_size"]), int(params["pad"])

    scales = tensors["scales"].to(torch.float32)
    rows, groups = scales.shape
    _check_geometry(shape, rows, groups, gs, pad)
    numel = rows * groups * gs

    expect_q = (numel * bits + 7) // 8
    expect_z = (rows * groups * bits + 7) // 8
    if tensors["qweight"].numel() != expect_q or tensors["zeros"].numel() != expect_z:
        raise ValueError(
            f"affine_int packed sizes: qweight {tensors['qweight'].numel()} "
            f"(expected {expect_q}), zeros {tensors['zeros'].numel()} "
            f"(expected {expect_z})")

    codes = unpack_bits(tensors["qweight"], bits, numel).reshape(rows, groups, gs).float()
    zeros = unpack_bits(tensors["zeros"], bits, rows * groups).reshape(rows, groups, 1).float()

    w = (codes - zeros) * scales.reshape(rows, groups, 1)
    w = w.reshape(rows, groups * gs)
    if pad:
        w = w[:, : w.shape[1] - pad]
    return w.reshape(shape)


def _check_geometry(shape, rows: int, groups: int, gs: int, pad: int) -> None:
    if not shape:
        raise ValueError("affine_int needs a tensor of at least one dimension")
    exp_rows = prod(shape[:-1]) if len(shape) > 1 else 1
    if exp_rows != rows or shape[-1] + pad != groups * gs or not 0 <= pad < gs:
        raise ValueError(
            f"affine_int geometry mismatch: shape {shape}, pad {pad}, group_size {gs} "
            f"imply {exp_rows} rows x {(shape[-1] + pad) / gs} groups, "
            f"stored {rows} x {groups}")
