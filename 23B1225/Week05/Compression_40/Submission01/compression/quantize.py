"""Weight quantisers behind one interface: (tensor, bits, group_size) -> dict.

Only uint8 / fp16 tensors ever leave a quantiser, because the leaderboard
metric is sum(numel * element_size) over the saved state dict. Storing a
4-bit code in an int8 tensor costs 8 bits.

Week 1 ships RTN. GPTQ slots in behind the same signature.
"""

from __future__ import annotations

import torch

from .packing import pack_bits, unpack_bits


def _pad_to_groups(w: torch.Tensor, group_size: int) -> tuple[torch.Tensor, int]:
    in_features = w.shape[-1]
    pad = (-in_features) % group_size
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    return w, pad


@torch.no_grad()
def rtn_quantize(w: torch.Tensor, bits: int, group_size: int) -> dict:
    """Asymmetric round-to-nearest, grouped along the input dimension."""
    orig_shape = tuple(w.shape)
    w32 = w.reshape(-1, orig_shape[-1]).to(torch.float32)
    # Never group wider than the axis itself: padding a short axis up to a
    # full group wastes budget and quantises mostly zeros.
    gs = group_size if group_size > 0 else w32.shape[-1]
    gs = min(gs, w32.shape[-1])
    w32, pad = _pad_to_groups(w32, gs)
    rows, cols = w32.shape
    g = w32.reshape(rows, cols // gs, gs)

    qmax = (1 << bits) - 1
    lo = g.amin(dim=-1, keepdim=True)
    hi = g.amax(dim=-1, keepdim=True)
    scale = (hi - lo).clamp(min=1e-8) / qmax
    zero = torch.round(-lo / scale).clamp(0, qmax)

    codes = torch.round(g / scale + zero).clamp(0, qmax).to(torch.uint8)

    return {
        "qweight": pack_bits(codes.reshape(-1).cpu(), bits),
        "scales": scale.reshape(rows, -1).to(torch.float16).cpu(),
        "zeros": pack_bits(zero.reshape(-1).to(torch.uint8).cpu(), bits),
        "_shape": orig_shape,
        "_bits": bits,
        "_group_size": gs,
        "_pad": pad,
    }


@torch.no_grad()
def rtn_dequantize(store: dict, dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """Inverse of `rtn_quantize`. Default dtype is fp16: the spec requires the
    reconstructed checkpoint to be fp16, and the eval GPUs may be sm_75 (T4),
    which has no native bf16."""
    shape = tuple(store["_shape"])
    bits = int(store["_bits"])
    gs = int(store["_group_size"])
    pad = int(store["_pad"])

    scales = store["scales"].to(torch.float32)
    rows, n_groups = scales.shape
    numel = rows * n_groups * gs

    codes = unpack_bits(store["qweight"], bits, numel).reshape(rows, n_groups, gs).float()
    zeros = unpack_bits(store["zeros"], bits, rows * n_groups).reshape(rows, n_groups, 1).float()

    w = (codes - zeros) * scales.reshape(rows, n_groups, 1)
    w = w.reshape(rows, n_groups * gs)
    if pad:
        w = w[:, : w.shape[1] - pad]
    return w.reshape(shape).to(dtype)


def storage_bytes(store: dict) -> int:
    """Exactly what the leaderboard will count for this tensor."""
    return sum(
        t.numel() * t.element_size()
        for k, t in store.items()
        if isinstance(t, torch.Tensor) and not k.startswith("_")
    )
