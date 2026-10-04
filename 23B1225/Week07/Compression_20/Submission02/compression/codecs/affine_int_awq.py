"""Grouped asymmetric integer codec with a per-input-channel pre-scale.

This is `affine_int` applied to W * diag(s) instead of W, with s stored next
to the codes so decode can undo it:

    stored   codes, scales, zeros    for  W' = W * s        (exactly affine_int)
             pre_scale               s, one float16 per input channel
    decode   W = affine_int_decode(W') / s

The pre-scale is chosen by an activation-aware search (AWQ): channels that
carry large activations are scaled UP before quantisation, so they take a
larger share of each group's range and lose less precision, and scaled back
down on decode. The function the restored checkpoint computes is W x, as
before; only the rounding error is redistributed toward channels that matter
less.

Stored fields, and the only dtypes allowed for them:
    qweight    uint8    codes, bit-packed, exactly as affine_int
    scales     float16  [rows, groups], exactly as affine_int
    zeros      uint8    zero points, bit-packed, exactly as affine_int
    pre_scale  float16  [in_features]

Params: shape, bits, group_size, pad - the same as affine_int.

Why the scale is STORED rather than folded into the preceding RMSNorm, which
is the usual AWQ deployment: Qwen3.5's input/post-attention norms are
zero-centred (`out * (1 + weight)`), so folding means rewriting a pinned,
sensitive tensor as (1 + w)/s - 1 in bf16; o_proj and the DeltaNet out_proj have
no foldable predecessor at all because their input is head-shaped. Storing s
costs one float16 per input channel - about 1.5 MB over the whole model, 0.018
points of the size budget - and works on every Linear uniformly.

As with `affine_int`'s group scale, the pre-scale is rounded to float16 BEFORE
it is used to encode, so the encoder quantises against exactly the value the
decoder will divide by. The encoder never sees the float32 s.

Track 2: dividing by s is a per-input-channel scale on the activations, which
a dequantise-and-GEMM kernel applies in registers or fuses into the previous
op. The restored checkpoint is ordinary dense bf16.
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

# Bounds on the pre-scale. Comfortably inside float16's normal range, and wide
# enough that no sensible AWQ scale is ever clipped.
PRE_SCALE_MIN = 1e-3
PRE_SCALE_MAX = 1e3


def as_stored(s: torch.Tensor) -> torch.Tensor:
    """The pre-scale exactly as it will be stored and decoded: clamped,
    rounded to float16, returned as float32 holding that float16 value."""
    s = s.to(torch.float32).clamp(PRE_SCALE_MIN, PRE_SCALE_MAX)
    if not torch.isfinite(s).all():
        raise ValueError("pre_scale has non-finite values")
    return s.to(torch.float16).to(torch.float32)


@torch.no_grad()
def encode_codes(codes: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor,
                 pre_scale: torch.Tensor, *, shape, bits: int, group_size: int,
                 pad: int) -> tuple[dict, dict]:
    """Pack codes already chosen for W' = W * pre_scale.

    `pre_scale` must be the value returned by `as_stored` - the one W' was
    actually built with - or encode and decode will disagree.
    """
    shape = [int(s) for s in shape]
    if pre_scale.dim() != 1 or pre_scale.numel() != shape[-1]:
        raise ValueError(f"pre_scale has shape {tuple(pre_scale.shape)}, expected "
                         f"[{shape[-1]}] (one per input channel)")
    stored = pre_scale.to(torch.float16)
    if not torch.equal(stored.to(torch.float32), pre_scale.to(torch.float32)):
        raise ValueError("pre_scale is not exactly representable in float16; "
                         "pass it through as_stored() before building W'")
    tensors, params = affine_int.encode_codes(codes, scales, zeros, shape=shape,
                                              bits=bits, group_size=group_size, pad=pad)
    tensors = {**tensors, "pre_scale": stored.cpu().contiguous()}
    check_payload(_SELF, tensors, params)
    return tensors, params


@torch.no_grad()
def encode_rtn(w: torch.Tensor, pre_scale: torch.Tensor, bits: int,
               group_size: int) -> tuple[dict, dict]:
    """Round-to-nearest on W * pre_scale. `pre_scale` should already be
    `as_stored`; it is re-applied here so the caller cannot get it wrong."""
    s = as_stored(pre_scale).to(w.device)
    t, p = affine_int.encode_rtn(w.to(torch.float32) * s, bits, group_size)
    tensors = {**t, "pre_scale": s.to(torch.float16).cpu().contiguous()}
    check_payload(_SELF, tensors, p)
    return tensors, p


def wrap(tensors: dict, params: dict, pre_scale: torch.Tensor) -> tuple[dict, dict]:
    """Turn an affine_int payload for W' = W * pre_scale - for instance one GPTQ
    produced - into an affine_int_awq payload. `pre_scale` must be exactly the
    float16 value W' was built with."""
    missing = [f for f in affine_int.FIELDS if f not in tensors]
    if missing:
        raise ValueError(f"not an affine_int payload: missing {missing}")
    shape = list(params["shape"])
    if pre_scale.dim() != 1 or pre_scale.numel() != shape[-1]:
        raise ValueError(f"pre_scale has shape {tuple(pre_scale.shape)}, expected [{shape[-1]}]")
    stored = pre_scale.to(torch.float16)
    if not torch.equal(stored.to(torch.float32), pre_scale.to(torch.float32)):
        raise ValueError("pre_scale is not exactly representable in float16")
    out = {**{k: tensors[k] for k in affine_int.FIELDS},
           "pre_scale": stored.cpu().contiguous()}
    check_payload(_SELF, out, params)
    return out, dict(params)


@torch.no_grad()
def dequantize(tensors: dict, params: dict, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Compression-side decode: affine_int, then divide each input channel by
    its pre-scale. The decompression mirror is what validation uses."""
    check_payload(_SELF, tensors, params)
    base = {k: tensors[k] for k in affine_int.FIELDS}
    w = affine_int.dequantize(base, params, torch.float32)
    s = tensors["pre_scale"].to(device=w.device, dtype=torch.float32)
    if s.numel() != w.shape[-1]:
        raise ValueError(f"pre_scale has {s.numel()} entries for {w.shape[-1]} input channels")
    return (w / s).to(dtype)
