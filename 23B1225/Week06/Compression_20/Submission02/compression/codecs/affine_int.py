"""Grouped asymmetric integer codec, the layout RTN and GPTQ both emit.

A weight of shape [..., in_features] is flattened to [rows, in_features],
padded on the right to a whole number of groups, and each group of
`group_size` columns in a row gets its own scale and zero point:

    code = clamp(round(w / scale + zero), 0, 2**bits - 1)
    w'   = (code - zero) * scale

Stored fields, and the only dtypes allowed for them:
    qweight  uint8    codes, bit-packed, ceil(rows * groups * gs * bits / 8) bytes
    scales   float16  [rows, groups]
    zeros    uint8    zero points, bit-packed, ceil(rows * groups * bits / 8) bytes

Params: shape, bits, group_size, pad.

Two properties every group has, which the Week04/early-Week05 quantiser lacked:

  * Its range always includes zero. The zero point is stored in `bits` bits,
    so it must land in [0, 2**bits - 1]. A group whose weights are all positive
    (or all negative) would otherwise need a zero point outside that range; it
    got clamped, the grid slid away from the weights, and the whole group
    decoded wrong. Including zero guarantees the zero point fits.

  * Codes are chosen against the scale AS STORED, i.e. after rounding to fp16.
    The decoder only ever sees the fp16 scale, so choosing codes against the
    fp32 one let encoder and decoder disagree at rounding boundaries. The scale
    is floored at the smallest normal fp16 value, so it can never round to zero
    and silently zero out a group.

The decoder is unchanged: these are encoder-side choices within the same layout.
"""

from __future__ import annotations

import sys
from math import prod

import torch

from ._common import check_payload
from .packing import pack_bits, unpack_bits

NAME = "affine_int"
FIELDS = ("qweight", "scales", "zeros")
REQUIRED_PARAMS = ("shape", "bits", "group_size", "pad")
ALLOWED_DTYPES = {
    "qweight": (torch.uint8,),
    "scales": (torch.float16,),
    "zeros": (torch.uint8,),
}

_SELF = sys.modules[__name__]

SCALE_FLOOR = torch.finfo(torch.float16).smallest_normal


def effective_group_size(in_features: int, group_size: int) -> int:
    """Never group wider than the axis itself: padding a short axis up to a
    full group wastes budget and quantises mostly zeros."""
    gs = group_size if group_size > 0 else in_features
    return min(gs, in_features)


@torch.no_grad()
def group_params(g: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale and zero point per group, reducing over the LAST dimension.

    Works on [rows, groups, gs] (RTN) and on [rows, gs] (one GPTQ group).
    The returned scale is float32 but holds exactly the fp16 value that will be
    stored, so codes chosen against it decode to exactly what the decoder sees.
    """
    qmax = (1 << bits) - 1
    g = g.to(torch.float32)
    lo = g.amin(dim=-1, keepdim=True).clamp(max=0.0)
    hi = g.amax(dim=-1, keepdim=True).clamp(min=0.0)
    scale = ((hi - lo) / qmax).clamp(min=SCALE_FLOOR)
    scale = scale.to(torch.float16).to(torch.float32)
    zero = torch.round(-lo / scale).clamp(0, qmax)
    return scale, zero


@torch.no_grad()
def encode_rtn(w: torch.Tensor, bits: int, group_size: int) -> tuple[dict, dict]:
    """Round-to-nearest. Returns (tensors, params)."""
    orig_shape = list(w.shape)
    w32 = w.reshape(-1, orig_shape[-1]).to(torch.float32)
    gs = effective_group_size(w32.shape[-1], group_size)
    pad = (-w32.shape[-1]) % gs
    if pad:
        w32 = torch.nn.functional.pad(w32, (0, pad))
    rows, cols = w32.shape
    g = w32.reshape(rows, cols // gs, gs)

    qmax = (1 << bits) - 1
    scale, zero = group_params(g, bits)
    codes = torch.round(g / scale + zero).clamp(0, qmax)

    return encode_codes(codes, scale.reshape(rows, -1), zero.reshape(rows, -1),
                        shape=orig_shape, bits=bits, group_size=gs, pad=pad)


@torch.no_grad()
def encode_codes(codes: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
                 *, shape, bits: int, group_size: int, pad: int) -> tuple[dict, dict]:
    """Pack codes a technique has already chosen. Returns (tensors, params).

    `codes` holds rows * groups * group_size integers in [0, 2**bits), in
    row-major order; `scales` and `zeros` are [rows, groups].
    """
    qmax = (1 << bits) - 1
    rows, groups = scales.shape
    if tuple(zeros.shape) != (rows, groups):
        raise ValueError(f"zeros shape {tuple(zeros.shape)} != scales shape {(rows, groups)}")
    if codes.numel() != rows * groups * group_size:
        raise ValueError(f"{codes.numel()} codes for {rows} rows x {groups} groups "
                         f"x {group_size}")
    _check_geometry(shape, rows, groups, group_size, pad)

    codes_f = codes.reshape(-1)
    if codes_f.numel() and (codes_f.min() < 0 or codes_f.max() > qmax):
        raise ValueError(f"codes outside [0, {qmax}] for {bits}-bit")

    tensors = {
        "qweight": pack_bits(codes_f.to(torch.uint8).cpu(), bits),
        "scales": scales.to(torch.float16).cpu(),
        "zeros": pack_bits(zeros.reshape(-1).to(torch.uint8).cpu(), bits),
    }
    params = {"shape": [int(s) for s in shape], "bits": int(bits),
              "group_size": int(group_size), "pad": int(pad)}
    check_payload(_SELF, tensors, params)
    return tensors, params


@torch.no_grad()
def dequantize(tensors: dict, params: dict, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Compression-side decode. GPTQ writes this back into the live model."""
    check_payload(_SELF, tensors, params)
    shape = list(params["shape"])
    bits, gs, pad = int(params["bits"]), int(params["group_size"]), int(params["pad"])

    scales = tensors["scales"].to(torch.float32)
    rows, groups = scales.shape
    _check_geometry(shape, rows, groups, gs, pad)
    numel = rows * groups * gs

    codes = unpack_bits(tensors["qweight"], bits, numel).reshape(rows, groups, gs).float()
    zeros = unpack_bits(tensors["zeros"], bits, rows * groups).reshape(rows, groups, 1).float()

    w = (codes - zeros) * scales.reshape(rows, groups, 1)
    w = w.reshape(rows, groups * gs)
    if pad:
        w = w[:, : w.shape[1] - pad]
    return w.reshape(shape).to(dtype)


def _check_geometry(shape, rows: int, groups: int, gs: int, pad: int) -> None:
    """Metadata must describe the stored tensors exactly, or decode scrambles."""
    shape = list(shape)
    if not shape:
        raise ValueError("affine_int needs a tensor of at least one dimension")
    exp_rows = prod(shape[:-1]) if len(shape) > 1 else 1
    if exp_rows != rows or shape[-1] + pad != groups * gs or not 0 <= pad < gs:
        raise ValueError(
            f"affine_int geometry mismatch: shape {shape}, pad {pad}, group_size {gs} "
            f"imply {exp_rows} rows x {(shape[-1] + pad) / gs} groups, "
            f"stored {rows} x {groups}")
