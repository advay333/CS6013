"""Grouped symmetric ternary codec: every weight is -s, 0 or +s.

Built for the 10% target, where the budget is ~1.85 bits per parameter for
everything (WEEK07_PLAN.md section 5.3). A weight of shape [..., in_features]
is flattened to [rows, in_features], padded on the right to whole groups, and
each group of `group_size` columns in a row gets one scale:

    code = t + 1, t in {-1, 0, +1}
    w'   = t * scale

Stored fields, and the only dtypes allowed for them:
    qweight  uint8    codes {0, 1, 2} packed 5 per byte (3**5 = 243 <= 256):
                      ceil(rows * groups * gs / 5) bytes, 1.6 bits per weight
    scales   float16  [rows, groups]

Params: shape, group_size, pad. No zero point: the grid is symmetric by
construction, so zero is always a level (the int2 grid has to force one of
its four levels onto zero and wastes range - Run 2A: ternary beat int2 on
every MLP unit).

Round-to-nearest uses TWN (Li & Liu 2016): threshold 0.7 x mean|w| per group,
scale = mean |w| of the weights above it, rounded to the fp16 that is stored.
That is exactly the ternary quantiser the Run 2A sensitivity sweep measured
(evaluation/sensitivity_sweep.py ternary_qdq), so a tensor the referee leaves
at RTN loses what the sweep said it would. GPTQ chooses codes against the same
grid (gptqv2.gptqv2_quantize, grid="ternary").

Track 2: a symmetric 3-level grid with one scale per group is what BitNet
b1.58-style kernels consume; unpacking 5 trits from a byte is a 256-entry
table lookup per byte in registers, element-parallel, no serial dependency.
"""

from __future__ import annotations

import sys
from math import prod

import torch

from ._common import check_payload
from .affine_int import SCALE_FLOOR, effective_group_size
from .packing import pack_trits, unpack_trits

NAME = "ternary"
FIELDS = ("qweight", "scales")
REQUIRED_PARAMS = ("shape", "group_size", "pad")
ALLOWED_DTYPES = {
    "qweight": (torch.uint8,),
    "scales": (torch.float16,),
}
TWN_THRESHOLD = 0.7

_SELF = sys.modules[__name__]


@torch.no_grad()
def group_scale(g: torch.Tensor) -> torch.Tensor:
    """TWN scale per group, reducing over the LAST dimension, as the float32
    value of the float16 that will be stored (floored so it never stores 0)."""
    a = g.to(torch.float32).abs()
    keep = a > TWN_THRESHOLD * a.mean(-1, keepdim=True)
    s = (a * keep).sum(-1, keepdim=True) / keep.sum(-1, keepdim=True).clamp(min=1)
    return s.clamp(min=SCALE_FLOOR).to(torch.float16).to(torch.float32)


def _grouped(w: torch.Tensor, group_size: int):
    orig_shape = list(w.shape)
    w32 = w.reshape(-1, orig_shape[-1]).to(torch.float32)
    gs = effective_group_size(w32.shape[-1], group_size)
    pad = (-w32.shape[-1]) % gs
    if pad:
        w32 = torch.nn.functional.pad(w32, (0, pad))
    rows, cols = w32.shape
    return orig_shape, w32.reshape(rows, cols // gs, gs), gs, pad


@torch.no_grad()
def encode_rtn(w: torch.Tensor, group_size: int) -> tuple[dict, dict]:
    """TWN round-to-nearest. Returns (tensors, params)."""
    orig_shape, g, gs, pad = _grouped(w, group_size)
    s = group_scale(g)
    a = g.abs()
    keep = a > TWN_THRESHOLD * a.mean(-1, keepdim=True)
    t = torch.sign(g) * keep
    rows = g.shape[0]
    return encode_codes(t + 1, s.reshape(rows, -1), shape=orig_shape, group_size=gs, pad=pad)


@torch.no_grad()
def encode_codes(codes: torch.Tensor, scales: torch.Tensor, *, shape, group_size: int,
                 pad: int) -> tuple[dict, dict]:
    """Pack codes {0, 1, 2} a technique has already chosen, row-major over
    rows * groups * group_size. `scales` is [rows, groups]."""
    rows, groups = scales.shape
    if codes.numel() != rows * groups * group_size:
        raise ValueError(f"{codes.numel()} codes for {rows} rows x {groups} groups "
                         f"x {group_size}")
    _check_geometry(shape, rows, groups, group_size, pad)
    flat = codes.reshape(-1)
    if flat.numel() and (flat.min() < 0 or flat.max() > 2):
        raise ValueError("ternary codes outside {0, 1, 2}")
    tensors = {"qweight": pack_trits(flat.to(torch.int16).cpu()),
               "scales": scales.to(torch.float16).cpu()}
    params = {"shape": [int(s) for s in shape], "group_size": int(group_size), "pad": int(pad)}
    check_payload(_SELF, tensors, params)
    return tensors, params


@torch.no_grad()
def dequantize(tensors: dict, params: dict, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Compression-side decode. GPTQ writes this back into the live model."""
    check_payload(_SELF, tensors, params)
    shape = list(params["shape"])
    gs, pad = int(params["group_size"]), int(params["pad"])
    scales = tensors["scales"].to(torch.float32)
    rows, groups = scales.shape
    _check_geometry(shape, rows, groups, gs, pad)
    n = rows * groups * gs
    t = unpack_trits(tensors["qweight"], n).reshape(rows, groups, gs).to(torch.float32) - 1
    w = (t * scales.reshape(rows, groups, 1)).reshape(rows, groups * gs)
    if pad:
        w = w[:, : w.shape[1] - pad]
    return w.reshape(shape).to(dtype)


def _check_geometry(shape, rows: int, groups: int, gs: int, pad: int) -> None:
    shape = list(shape)
    if not shape:
        raise ValueError("ternary needs a tensor of at least one dimension")
    exp_rows = prod(shape[:-1]) if len(shape) > 1 else 1
    if exp_rows != rows or shape[-1] + pad != groups * gs or not 0 <= pad < gs:
        raise ValueError(
            f"ternary geometry mismatch: shape {shape}, pad {pad}, group_size {gs} "
            f"imply {exp_rows} rows x {(shape[-1] + pad) / gs} groups, "
            f"stored {rows} x {groups}")
