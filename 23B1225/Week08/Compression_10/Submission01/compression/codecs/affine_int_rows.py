"""Grouped integer codec over a SUBSET of rows; every other row is one fill vector.

Built for the tied embedding / lm_head (WEEK07_PLAN.md, vocabulary pruning).
Qwen3.5's vocabulary is 248,320 tokens, most of them other scripts and code;
English maths uses a small part of it. The rows of the tokens that are kept
are stored exactly as `affine_int` stores any tensor; the dropped rows are not
stored at all and are restored as one float16 fill vector:

    stored   qweight, scales, zeros   affine_int of W[row_ids]   (K x cols)
             row_ids   int32 [K]      strictly increasing, in [0, rows)
             fill      float16 [cols] the vector every other row decodes to
    decode   out = fill broadcast to (rows x cols); out[row_ids] = affine_int decode

Params: shape (the FULL shape, so the restored tensor is exactly the base
tensor's shape and vLLM / the tokenizer see an unchanged model), bits,
group_size, pad - the last three exactly as affine_int, for the kept rows.

Why a fill vector and not zeros: the head is tied, so a dropped row is both an
input embedding and an output logit. Measured on the base model (Run 1B), the
fill's logit never reaches the 20th-ranked kept logit (the graders sample
with top_k = 20), so a dropped token can never be sampled; the mean of the
dropped rows cost the least KL (0.00052, vs 0.00058 for zeros).

Track 2: a row gather is what an embedding lookup already is; the output head
over the kept rows is an ordinary dequantise-and-GEMM, and the dropped rows'
logits are one shared value (one dot product), or are simply masked.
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
FILLS = ("mean_dropped", "zero")

_SELF = sys.modules[__name__]


def checked_ids(keep_ids, rows: int) -> torch.Tensor:
    ids = torch.as_tensor(list(keep_ids), dtype=torch.int64)
    if ids.numel() == 0 or ids.numel() >= rows:
        raise ValueError(f"affine_int_rows: need 0 < kept rows < {rows}, got {ids.numel()}")
    if not bool((ids[1:] > ids[:-1]).all()) or int(ids[0]) < 0 or int(ids[-1]) >= rows:
        raise ValueError("affine_int_rows: row ids must be strictly increasing and in range")
    return ids


@torch.no_grad()
def fill_vector(w: torch.Tensor, ids: torch.Tensor, kind: str) -> torch.Tensor:
    """The float16 vector every dropped row becomes, computed from the base rows."""
    if kind == "zero":
        return torch.zeros(w.shape[-1], dtype=torch.float16)
    if kind == "mean_dropped":
        mask = torch.ones(w.shape[0], dtype=torch.bool)
        mask[ids] = False
        return w[mask.to(w.device)].to(torch.float32).mean(0).to(torch.float16).cpu()
    raise ValueError(f"affine_int_rows: fill must be one of {FILLS}, got {kind!r}")


@torch.no_grad()
def encode_rtn_rows(w: torch.Tensor, bits: int, group_size: int, keep_ids,
                    fill: str = "mean_dropped") -> tuple[dict, dict]:
    """Round-to-nearest on the kept rows of a 2-D tensor. Returns (tensors, params)."""
    if w.dim() != 2:
        raise ValueError(f"affine_int_rows: 2-D tensors only, got {tuple(w.shape)}")
    ids = checked_ids(keep_ids, w.shape[0])
    tensors, params = affine_int.encode_rtn(w[ids.to(w.device)], bits, group_size)
    tensors["row_ids"] = ids.to(torch.int32)
    tensors["fill"] = fill_vector(w, ids, fill)
    return tensors, {**params, "shape": list(w.shape)}
