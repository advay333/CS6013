"""Rotated, entropy-coded scalar quantisation (Track 1): Hadamard rotation +
per-row uniform step + unbounded integer codes on rANS.

FINAL_PLAN.md M-B1 + M-B2; E3 (results/fin_e3_rate_distortion.md) measured it at
0.30-0.72x the error of GPTQ int g128 at equal entropy-coded bits in every
family. Decoder and stored format: `decompression/codecs/rot_ecsq.py`.

The compressor side:
  * `Rotation`   W' = W Q^T, H' = Q H Q^T (and the GPTQv2 cross term likewise)
                 with Q = blockdiag(Hadamard_b) diag(signs), b = largest power of
                 two dividing cols, at most 1024 (as in E3).
  * the codes are chosen in the rotated basis by the GPTQv2 kernel
    (`gptqv2.gptqv2_ecsq`): code = round(w' / step_row), clamped to +/- MAX_CODE;
  * `encode_codes` rANS-codes them; `dequantize` runs the REAL decoder on the
    payload, so what the compressor writes back into the live model (and what
    GPTQ's propagation pass sees) is bit-for-bit what decompress.py restores.

Rate is not fixed by the format: the step multiplier sets it. A recipe asks for
a target bits-per-weight (all side data included); `choose_mult` /
`code_bits_target` turn that into a step (see sequential.py).

Already entropy-coded: the pipeline's rANS step (RANS_OF) passes it through.
"""

from __future__ import annotations

import math
import sys

import numpy as np
import torch

from decompression.codecs import rot_ecsq as DEC

from . import rans
from ._common import check_payload

NAME = DEC.NAME
FIELDS = DEC.FIELDS
REQUIRED_PARAMS = DEC.REQUIRED_PARAMS
ALLOWED_DTYPES = DEC.ALLOWED_DTYPES

MAX_CODE = 127            # codes in [-127, 127]: <= 255 symbols, the decoder's uint8
PROB_BITS = 14            # finer table than int codes' 12: long-tailed alphabets
BLOCK_CAP = 1024
STEP_FLOOR = 1e-6

_SELF = sys.modules[__name__]


def hadamard_block(n: int, cap: int = BLOCK_CAP) -> int:
    """Largest power of two dividing n, at most cap."""
    b = 1
    while n % (2 * b) == 0 and 2 * b <= cap:
        b *= 2
    return b


class Rotation:
    """Q = blockdiag(H_b) . diag(signs), on the input (last) axis of a weight."""

    def __init__(self, cols: int, seed: int = 0, cap: int = BLOCK_CAP, device=None,
                 signs: torch.Tensor | None = None):
        if signs is None:
            g = torch.Generator().manual_seed(seed)
            signs = (torch.randint(0, 2, (cols,), generator=g) * 2 - 1).float()
        self.signs = signs.to(device=device, dtype=torch.float32)
        self.block = hadamard_block(cols, cap)
        self.Hb = DEC.hadamard(self.block).to(device)
        self.cols = cols

    def right(self, X: torch.Tensor) -> torch.Tensor:
        """X Q^T (rotates the last axis)."""
        X = X.to(torch.float32) * self.signs
        sh = X.shape
        return (X.reshape(*sh[:-1], self.cols // self.block, self.block) @ self.Hb).reshape(sh)

    def weight(self, W: torch.Tensor) -> torch.Tensor:
        return self.right(W)

    def square(self, M: torch.Tensor) -> torch.Tensor:
        """Q M Q^T, for H and GPTQv2's dXXT (both indexed by input channels)."""
        return self.right(self.right(M).T).T.contiguous()

    def packed_signs(self) -> torch.Tensor:
        bits = (self.signs.cpu() < 0).numpy().astype(np.uint8)
        return torch.from_numpy(np.packbits(bits, bitorder="little"))


def steps_for(Wr: torch.Tensor, mult: float) -> torch.Tensor:
    """Per-row step mult x std(row), rounded to exactly what fp16 stores. [rows, 1]"""
    s = (mult * Wr.to(torch.float32).std(1, keepdim=True)).clamp(min=STEP_FLOOR)
    return s.to(torch.float16).to(torch.float32)


def rtn_codes(Wr: torch.Tensor, steps: torch.Tensor) -> torch.Tensor:
    return torch.round(Wr / steps).clamp(-MAX_CODE, MAX_CODE)


def entropy_bits(codes: torch.Tensor) -> float:
    """Order-0 entropy, bits per code: what one static rANS table approaches.
    (bincount over the clamped code range; torch.unique sorts and is ~50x slower.)"""
    c = codes.reshape(-1)
    lo = int(c.min())
    counts = torch.bincount((c - lo).long(), minlength=1)
    counts = counts[counts > 0].double()
    p = counts / counts.sum()
    return float(-(p * p.log2()).sum())


def side_bits_per_weight(rows: int, cols: int, n_sym: int = 255) -> float:
    """Everything stored besides the code stream itself, per weight: the fp16 step
    per row, the sign bits, the rANS lane states (4 bytes per DEFAULT_STEPS codes)
    and the frequency table (n_sym int32; at most 255). ~0.2% rANS coding loss is
    added in `code_bits_target`. Negligible past ~1M weights."""
    n = rows * cols
    lanes = rans.lanes_for(n)
    side = 16 * rows + cols + 32 * lanes + 32 * n_sym
    return side / n


def code_bits_target(bpw: float, rows: int, cols: int, n_sym: int = 255) -> float:
    """Code entropy that makes the whole entry cost `bpw` bits per weight."""
    return bpw / 1.002 - side_bits_per_weight(rows, cols, n_sym)


@torch.no_grad()
def mult_for_bpw(Wr: torch.Tensor, bpw: float) -> tuple[float, float]:
    """(step multiplier, code-entropy target) for `bpw` bits per weight under RTN.
    The table size is taken from the codes themselves (it matters on small tensors)."""
    rows, cols = Wr.shape
    target = code_bits_target(bpw, rows, cols, 64)
    if target <= 0.05:
        raise ValueError(f"rot_ecsq: {bpw} bpw leaves no bits for the codes of a "
                         f"{rows}x{cols} tensor")
    mult = choose_mult(Wr, target)
    c = rtn_codes(Wr, steps_for(Wr, mult))
    exact = code_bits_target(bpw, rows, cols, int(c.max() - c.min()) + 1)
    if abs(exact - target) > 1e-3:
        if exact <= 0.05:
            raise ValueError(f"rot_ecsq: {bpw} bpw leaves no bits for the codes of a "
                             f"{rows}x{cols} tensor")
        mult, target = choose_mult(Wr, exact), exact
    return mult, target


@torch.no_grad()
def choose_mult(Wr: torch.Tensor, code_bits: float, iters: int = 24) -> float:
    """Step multiplier whose ROUND-TO-NEAREST codes have `code_bits` of entropy
    (bisection in log space; entropy falls monotonically as the step grows)."""
    lo, hi = math.log(1e-3), math.log(64.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        h = entropy_bits(rtn_codes(Wr, steps_for(Wr, math.exp(mid))))
        if h > code_bits:
            lo = mid
        else:
            hi = mid
    return math.exp(0.5 * (lo + hi))


@torch.no_grad()
def encode_codes(codes: torch.Tensor, steps: torch.Tensor, rot: Rotation, *, shape,
                 prob_bits: int = PROB_BITS) -> tuple[dict, dict]:
    """Store codes a technique chose in the rotated basis. Returns (tensors, params)."""
    rows, cols = (int(s) for s in shape)
    c = codes.reshape(rows, cols).to(torch.int64).cpu()
    if c.numel() and (int(c.min()) < -MAX_CODE or int(c.max()) > MAX_CODE):
        raise ValueError(f"rot_ecsq: codes outside +/-{MAX_CODE}")
    if rot.cols != cols:
        raise ValueError(f"rot_ecsq: rotation for {rot.cols} columns, weight has {cols}")
    offset = -int(c.min())
    n_sym = int(c.max()) + offset + 1
    arrays, p = rans.encode((c + offset).numpy().reshape(-1), n_sym, prob_bits=prob_bits)
    tensors = {"steps": steps.reshape(rows).to(torch.float16).cpu(),
               "signs": rot.packed_signs(),
               "rans_words": torch.from_numpy(arrays["words"]),
               "rans_states": torch.from_numpy(arrays["states"]),
               "rans_freq": torch.from_numpy(arrays["freq"])}
    params = {"shape": [rows, cols], "offset": offset, "block": int(rot.block),
              "rans_n": p["n"], "rans_lanes": p["lanes"], "rans_prob_bits": p["prob_bits"]}
    check_payload(_SELF, tensors, params)
    return tensors, params


def stored_bytes(tensors: dict) -> int:
    return sum(t.numel() * t.element_size() for t in tensors.values())


@torch.no_grad()
def dequantize(tensors: dict, params: dict, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Compression-side decode = the decompression decoder, run on the payload."""
    check_payload(_SELF, tensors, params)
    return DEC.decode(tensors, params).to(dtype)
