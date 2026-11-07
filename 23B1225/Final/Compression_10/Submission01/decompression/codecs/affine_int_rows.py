"""Decoder for the grouped integer codec over a subset of rows.

    out = fill broadcast to (rows x cols);  out[row_ids] = affine_int decode

The stored codes describe only the kept rows; every other row is the stored
float16 fill vector. The decoded tensor has the FULL shape recorded in the
params, so the restored checkpoint is shaped exactly like the base model.
Dequantisation is in float32; the restorer casts once to the final dtype.

Mirrors `compression/codecs/affine_int_rows.py` by NAME, FIELDS and
REQUIRED_PARAMS and imports nothing from `compression/`.
"""

from __future__ import annotations

import sys

import torch

from . import affine_int
from ._common import check_payload

NAME = "affine_int_rows"
FIELDS = ("qweight", "scales", "zeros", "row_ids", "fill")
REQUIRED_PARAMS = ("shape", "bits", "group_size", "pad")
ALLOWED_DTYPES = {
    "qweight": (torch.uint8,),
    "scales": (torch.float16,),
    "zeros": (torch.uint8,),
    "row_ids": (torch.int32,),
    "fill": (torch.float16,),
}

_SELF = sys.modules[__name__]


@torch.no_grad()
def decode(tensors: dict, params: dict) -> torch.Tensor:
    check_payload(_SELF, tensors, params)
    shape = list(params["shape"])
    if len(shape) != 2:
        raise ValueError(f"affine_int_rows: expected a 2-D shape, got {shape}")
    rows, cols = shape
    ids = tensors["row_ids"].to(torch.int64).reshape(-1)
    k = ids.numel()
    if not 0 < k < rows:
        raise ValueError(f"affine_int_rows: {k} kept rows for a {rows}-row tensor")
    if not bool((ids[1:] > ids[:-1]).all()) or int(ids[0]) < 0 or int(ids[-1]) >= rows:
        raise ValueError("affine_int_rows: row ids must be strictly increasing and in range")
    fill = tensors["fill"].to(torch.float32)
    if fill.dim() != 1 or fill.numel() != cols:
        raise ValueError(f"affine_int_rows: fill has shape {tuple(fill.shape)}, expected [{cols}]")
    if not torch.isfinite(fill).all():
        raise ValueError("affine_int_rows: fill is not finite")
    kept = affine_int.decode({f: tensors[f] for f in affine_int.FIELDS},
                             {**params, "shape": [k, cols]})
    out = fill.expand(rows, cols).clone()
    out[ids] = kept
    return out
