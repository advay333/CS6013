"""Decoder for `rot_ecsq`: rotated, entropy-coded scalar quantisation (Track 1).

FINAL_PLAN.md M-B1 + M-B2, chosen by E3 (results/fin_e3_rate_distortion.md):
in every weight family, a Hadamard rotation plus a per-row uniform step with
unbounded, entropy-coded integer codes had 0.30-0.72x the error of GPTQ int g128
at the same entropy-coded bits.

    W' = (code - offset) * step[row]        the weight in the ROTATED basis
    W  = W' Q                                Q = blockdiag(Hadamard_b) . diag(signs)

Q is orthogonal, so W' = W Q^T and back. The compressor quantised W' with
GPTQ(v2) on the rotated Hessian Q H Q^T; the dense bf16 weight this restores is
an ordinary weight, so the rotation costs no runtime and no stored bytes beyond
the signs.

Stored:
    rans_words, rans_states, rans_freq   the codes (offset to >= 0), rANS-coded
                                         exactly as in rans.py
    steps   float16 [rows]               the per-row step
    signs   uint8   [ceil(cols / 8)]     the random signs, one bit each, LSB first
                                         (stored, not regenerated: no RNG dependence)
Params: shape (2-D), offset, block (the Hadamard block, a power of two
dividing cols), rans_n, rans_lanes, rans_prob_bits.

Imports nothing from `compression/`.
"""

from __future__ import annotations

import sys
from math import sqrt

import numpy as np
import torch

from . import rans
from ._common import check_payload

NAME = "rot_ecsq"
FIELDS = ("steps", "signs") + rans.RANS_FIELDS
REQUIRED_PARAMS = ("shape", "offset", "block") + rans.RANS_PARAMS
ALLOWED_DTYPES = {"steps": (torch.float16,), "signs": (torch.uint8,), **rans.RANS_DTYPES}

_SELF = sys.modules[__name__]


def hadamard(b: int) -> torch.Tensor:
    """Sylvester Hadamard matrix of order b (a power of two), / sqrt(b). Symmetric
    and orthogonal, so it is its own inverse."""
    if b < 1 or b & (b - 1):
        raise ValueError(f"rot_ecsq: Hadamard block must be a power of two, got {b}")
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < b:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / sqrt(b)).to(torch.float32)


def unpack_signs(packed: torch.Tensor, n: int) -> torch.Tensor:
    """uint8 bit field -> float32 +/-1 of length n (bit 1 = -1)."""
    bits = np.unpackbits(packed.numpy().astype(np.uint8), bitorder="little")[:n]
    if bits.size != n:
        raise ValueError(f"rot_ecsq: {packed.numel()} sign bytes for {n} columns")
    return torch.from_numpy(1.0 - 2.0 * bits.astype(np.float32))


def unrotate(Wr: torch.Tensor, signs: torch.Tensor, block: int) -> torch.Tensor:
    """W = W' Q for Q = blockdiag(H_b) diag(signs): undo the compressor's W' = W Q^T."""
    rows, cols = Wr.shape
    if cols % block:
        raise ValueError(f"rot_ecsq: block {block} does not divide {cols} columns")
    Hb = hadamard(block).to(Wr.device)
    W = (Wr.reshape(rows, cols // block, block) @ Hb).reshape(rows, cols)
    return W * signs.to(Wr.device)


@torch.no_grad()
def decode(tensors: dict, params: dict) -> torch.Tensor:
    check_payload(_SELF, tensors, params)
    shape = [int(s) for s in params["shape"]]
    if len(shape) != 2:
        raise ValueError(f"rot_ecsq: 2-D tensors only, got shape {shape}")
    rows, cols = shape
    n = int(params["rans_n"])
    if n != rows * cols or tensors["steps"].numel() != rows:
        raise ValueError(f"rot_ecsq: {n} codes / {tensors['steps'].numel()} steps for shape {shape}")
    if tensors["rans_freq"].numel() > 256:
        raise ValueError("rot_ecsq: more than 256 code symbols")
    codes = rans.decode(tensors["rans_words"].numpy(), tensors["rans_states"].numpy(),
                        tensors["rans_freq"].numpy(), n, int(params["rans_lanes"]),
                        int(params["rans_prob_bits"]))
    q = torch.from_numpy(codes.astype(np.float32)).reshape(rows, cols) - float(params["offset"])
    Wr = q * tensors["steps"].to(torch.float32)[:, None]
    return unrotate(Wr, unpack_signs(tensors["signs"], cols), int(params["block"]))
