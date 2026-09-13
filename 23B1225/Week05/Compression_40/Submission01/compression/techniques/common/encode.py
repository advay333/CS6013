"""The default per-tensor encode: raw for kept tensors, round-to-nearest otherwise.

RTN applies this to every eligible tensor. GPTQ applies it to every tensor it
does not quantise itself - embeddings, norms, the DeltaNet control parameters -
so those are encoded identically whichever technique runs.
"""

from __future__ import annotations

import torch

from ...codecs import affine_int, raw
from ...utils.contracts import EncodedEntry
from ...utils.dtype_rule import raw_dtype_for
from .recipe import KEEP, assign


@torch.no_grad()
def encode_default(name: str, t: torch.Tensor, recipe: dict, device: str,
                   produced_by: str) -> tuple[EncodedEntry, str]:
    """Returns (entry, label) where label is 'raw' or e.g. 'int4_g64'."""
    scheme = assign(name, tuple(t.shape), recipe)
    if scheme.kind == KEEP:
        tensors, params = raw.encode(t, raw_dtype_for(name))
        return EncodedEntry(raw.NAME, tensors, params, produced_by), "raw"
    w = t.detach().to(device=device, dtype=torch.float32)
    tensors, params = affine_int.encode_rtn(w, scheme.bits, scheme.group_size)
    return EncodedEntry(affine_int.NAME, tensors, params, produced_by), scheme.label()
