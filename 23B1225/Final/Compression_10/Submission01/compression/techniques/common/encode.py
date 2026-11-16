"""The default per-tensor encode: raw for kept tensors, round-to-nearest otherwise.

RTN applies this to every eligible tensor. GPTQ applies it to every tensor it
does not quantise itself - embeddings, norms, the DeltaNet control parameters -
so those are encoded identically whichever technique runs.
"""

from __future__ import annotations

import torch

import json
from functools import lru_cache

from ...codecs import affine_int, affine_int_rows, raw, rot_ecsq, ternary
from ...utils.contracts import EncodedEntry
from ...utils.dtype_rule import raw_dtype_for
from .recipe import ECSQ, KEEP, TERNARY, assign


@torch.no_grad()
def encode_default(name: str, t: torch.Tensor, recipe: dict, device: str,
                   produced_by: str) -> tuple[EncodedEntry, str]:
    """Returns (entry, label) where label is 'raw' or e.g. 'int4_g64'."""
    scheme = assign(name, tuple(t.shape), recipe)
    if scheme.kind == KEEP:
        tensors, params = raw.encode(t, raw_dtype_for(name))
        return EncodedEntry(raw.NAME, tensors, params, produced_by), "raw"
    w = t.detach().to(device=device, dtype=torch.float32)
    if scheme.kind == TERNARY:
        if scheme.keep_rows:
            raise ValueError(f"{name}: ternary has no row-subset codec; use intN for keep_rows")
        tensors, params = ternary.encode_rtn(w, scheme.group_size)
        return EncodedEntry(ternary.NAME, tensors, params, produced_by), scheme.label()
    if scheme.kind == ECSQ:
        tensors, params = encode_ecsq_rtn(w, scheme.bpw)
        return EncodedEntry(rot_ecsq.NAME, tensors, params, produced_by), scheme.label()
    if scheme.keep_rows:
        tensors, params = affine_int_rows.encode_rtn_rows(
            w, scheme.bits, scheme.group_size, kept_ids(scheme.keep_rows), scheme.fill)
        return EncodedEntry(affine_int_rows.NAME, tensors, params, produced_by), scheme.label()
    tensors, params = affine_int.encode_rtn(w, scheme.bits, scheme.group_size)
    return EncodedEntry(affine_int.NAME, tensors, params, produced_by), scheme.label()


@torch.no_grad()
def encode_ecsq_rtn(w: torch.Tensor, bpw: float, seed: int = 0) -> tuple[dict, dict]:
    """rot_ecsq by round-to-nearest (no Hessian): rotate, pick the step for `bpw`."""
    if w.dim() != 2 or bpw <= 0:
        raise ValueError(f"ecsq needs a 2-D tensor and bpw > 0, got {tuple(w.shape)}, {bpw}")
    rot = rot_ecsq.Rotation(w.shape[1], seed=seed, device=w.device)
    Wr = rot.weight(w)
    mult, _ = rot_ecsq.mult_for_bpw(Wr, bpw)
    steps = rot_ecsq.steps_for(Wr, mult)
    return rot_ecsq.encode_codes(rot_ecsq.rtn_codes(Wr, steps), steps, rot, shape=w.shape)


@lru_cache(maxsize=4)
def kept_ids(path: str) -> tuple[int, ...]:
    """The kept row ids of a keep set file (tools/vocab_census.py output)."""
    with open(path, encoding="utf-8") as f:
        return tuple(sorted(json.load(f)["ids"]))
