"""Bit-level packing primitives.

Everything the leaderboard measures is bytes, under two rules at once:
  * on-disk size of the artifact, and
  * sum(numel * element_size) over the saved state dict.

Both are satisfied by storing every quantized payload as a *dense uint8
tensor* whose length is exactly ceil(n * bits / 8). Never store sub-8-bit
codes in an int8/int32 tensor: that costs 8x/32x under the second rule.
"""

from __future__ import annotations

import numpy as np
import torch

_ALIGNED = (1, 2, 4, 8)
_CHUNK = 1 << 22


def packed_numel(n: int, bits: int) -> int:
    """Exact byte count for `n` codes at `bits` bits each."""
    return (n * bits + 7) // 8


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned codes in [0, 2**bits) into a flat uint8 tensor."""
    if not 1 <= bits <= 8:
        raise ValueError(f"bits must be in [1, 8], got {bits}")
    flat = codes.reshape(-1).to(torch.uint8).contiguous()
    n = flat.numel()

    if bits == 8:
        return flat.clone()

    if bits in _ALIGNED:
        per = 8 // bits
        pad = (-n) % per
        if pad:
            flat = torch.cat([flat, torch.zeros(pad, dtype=torch.uint8)])
        view = flat.view(-1, per)
        out = torch.zeros(view.shape[0], dtype=torch.uint8)
        for i in range(per):
            out |= view[:, i] << (i * bits)
        return out

    # 3, 5, 6, 7 bits: true bitstream packing, chunked to bound peak RAM.
    arr = flat.numpy()
    pieces = []
    for start in range(0, n, _CHUNK):
        blk = arr[start : start + _CHUNK]
        pieces.append(np.unpackbits(blk[:, None], axis=1)[:, 8 - bits :].reshape(-1))
    stream = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.uint8)
    return torch.from_numpy(np.packbits(stream).copy())


def unpack_bits(packed: torch.Tensor, bits: int, numel: int) -> torch.Tensor:
    """Inverse of `pack_bits`. Returns an int16 tensor of length `numel`."""
    if bits == 8:
        return packed[:numel].to(torch.int16)

    if bits in _ALIGNED:
        per = 8 // bits
        mask = (1 << bits) - 1
        cols = [(packed >> (i * bits)) & mask for i in range(per)]
        out = torch.stack(cols, dim=1).reshape(-1)
        return out[:numel].to(torch.int16)

    stream = np.unpackbits(packed.numpy())[: numel * bits].reshape(numel, bits)
    pad = np.zeros((numel, 8 - bits), dtype=np.uint8)
    codes = np.packbits(np.concatenate([pad, stream], axis=1), axis=1).reshape(-1)
    return torch.from_numpy(codes.copy()).to(torch.int16)


def pack_trits(codes: torch.Tensor) -> torch.Tensor:
    """Pack ternary codes {0,1,2} at 5 per byte (3**5 = 243 <= 256).

    This is exactly 1.600 bits/weight, which is the entire budget at the 10%
    target. Any scale you add on top has to be paid for elsewhere.
    """
    flat = codes.reshape(-1).to(torch.int16).contiguous()
    n = flat.numel()
    pad = (-n) % 5
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.int16)])
    v = flat.view(-1, 5)
    acc = v[:, 0] + 3 * v[:, 1] + 9 * v[:, 2] + 27 * v[:, 3] + 81 * v[:, 4]
    return acc.to(torch.uint8)


def unpack_trits(packed: torch.Tensor, numel: int) -> torch.Tensor:
    acc = packed.to(torch.int16)
    cols = []
    for _ in range(5):
        cols.append(acc % 3)
        acc = acc // 3
    return torch.stack(cols, dim=1).reshape(-1)[:numel]
