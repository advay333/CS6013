"""Fast CPU tests. Run these before every GPU session."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recipe.budget import bits_per_weight
from recipe.packing import (pack_bits, pack_trits, packed_numel, unpack_bits,
                            unpack_trits)
from recipe.quantizers import rtn_dequantize, rtn_quantize, storage_bytes


def test_pack_roundtrip() -> None:
    for bits in range(1, 9):
        n = 100_003
        codes = torch.randint(0, 1 << bits, (n,), dtype=torch.int16)
        packed = pack_bits(codes, bits)
        assert packed.dtype == torch.uint8
        assert packed.numel() == packed_numel(n, bits), (bits, packed.numel())
        back = unpack_bits(packed, bits, n)
        assert torch.equal(back, codes), f"bit width {bits} failed"
    print("pack/unpack round-trip OK for 1..8 bits")


def test_trits() -> None:
    n = 50_001
    codes = torch.randint(0, 3, (n,), dtype=torch.int16)
    packed = pack_trits(codes)
    assert packed.numel() == (n + 4) // 5
    assert torch.equal(unpack_trits(packed, n), codes)
    print(f"ternary: {8 * packed.numel() / n:.4f} bits/weight (floor 1.6000)")


def test_rtn_error_and_size() -> None:
    torch.manual_seed(0)
    w = torch.randn(2560, 9216, dtype=torch.float16)
    for bits, gs in ((8, 128), (4, 128), (3, 128), (2, 128)):
        store = rtn_quantize(w, bits, gs)
        wq = rtn_dequantize(store, torch.float32)
        rel = (wq - w.float()).norm() / w.float().norm()
        bpw = 8 * storage_bytes(store) / w.numel()
        predicted = bits_per_weight(bits, gs)
        assert abs(bpw - predicted) < 0.02, (bpw, predicted)
        print(f"  int{bits} g{gs}: {bpw:.3f} b/w "
              f"(predicted {predicted:.3f}, {100 * bpw / 16:.1f}% of bf16)  "
              f"rel err {rel:.4f}")


if __name__ == "__main__":
    test_pack_roundtrip()
    test_trits()
    test_rtn_error_and_size()
