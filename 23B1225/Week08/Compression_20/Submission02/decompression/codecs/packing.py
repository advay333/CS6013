"""Bit-level UNpacking primitives.

Deliberately duplicated from `compression/codecs/packing.py` rather than imported:
the project spec requires all decompression logic to live under
`decompression/`, so this package must not depend on `compression/`.

These are the exact inverses of the packing functions. If you change the
storage layout on the compression side, change it here too - the artifact's
`format` string is version-checked on load, so a mismatch fails loudly rather
than silently producing garbage weights.
"""

from __future__ import annotations

import numpy as np
import torch

_ALIGNED = (1, 2, 4, 8)
_CHUNK = 1 << 22


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned codes in [0, 2**bits) into a flat uint8 tensor.

    Copied verbatim from `compression/codecs/packing.py`. The rANS codecs
    rebuild the exact packed `qweight` bytes from their decoded codes and hand
    them to the unchanged integer decoder, so this must stay byte-identical to
    the compressor's packer (tests/test_rans.py checks it)."""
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
    """Unpack `numel` codes of `bits` bits each from a flat uint8 tensor."""
    if not 1 <= bits <= 8:
        raise ValueError(f"bits must be in [1, 8], got {bits}")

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


def unpack_trits(packed: torch.Tensor, numel: int) -> torch.Tensor:
    """Unpack ternary codes stored 5 per byte (3**5 = 243 <= 256)."""
    acc = packed.to(torch.int16)
    cols = []
    for _ in range(5):
        cols.append(acc % 3)
        acc = acc // 3
    return torch.stack(cols, dim=1).reshape(-1)[:numel]
