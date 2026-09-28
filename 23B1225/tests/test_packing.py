"""Bit-packing round-trip tests.

Run these before anything else. Packing is the file where a bug costs a silent
week: everything downstream still runs, the artifact is still the right size,
and only the model quality is quietly destroyed.

    python tests/test_packing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# The submission under test. Week05 and Week06/Submission01 are frozen and
# already submitted; the suite follows the tree being developed. Compression_40 is the target that still
# carries w4g64_mixed, which test_rtn_equivalence pins against.
_SUB = Path(__file__).resolve().parents[1] / "Week06" / "Compression_40" / "Submission02"
sys.path.insert(0, str(_SUB))

import torch  # noqa: E402

from compression.codecs import affine_int  # noqa: E402
from compression.codecs.packing import (  # noqa: E402
    pack_bits, pack_trits, packed_numel, unpack_bits, unpack_trits,
)

FAIL = 0


def bits_per_weight(bits: int, group_size: int, scale_bits: int = 16) -> float:
    """Amortised bits/weight for grouped affine quantisation: codes, an fp16
    scale and a `bits`-bit zero point per group."""
    return bits + (scale_bits + bits) / group_size


def storage_bytes(tensors: dict) -> int:
    return sum(t.numel() * t.element_size() for t in tensors.values())


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def test_bits() -> None:
    print("bit packing round-trip, 1-8 bits:")
    torch.manual_seed(0)
    for bits in range(1, 9):
        for n in (1, 7, 8, 63, 1000, 1 << 20, (1 << 22) + 5):
            codes = torch.randint(0, 1 << bits, (n,), dtype=torch.uint8)
            packed = pack_bits(codes, bits)
            back = unpack_bits(packed, bits, n)
            exact = bool((back.to(torch.uint8) == codes).all())
            size_ok = packed.numel() == packed_numel(n, bits)
            if not (exact and size_ok):
                check(False, f"bits={bits} n={n} exact={exact} size_ok={size_ok}")
                return
        check(True, f"bits={bits}: exact round-trip, byte count = ceil(n*bits/8)")


def test_trits() -> None:
    print("ternary packing (5 codes per byte = exactly 1.600 bits/weight):")
    torch.manual_seed(1)
    for n in (1, 4, 5, 6, 999, 1 << 20):
        codes = torch.randint(0, 3, (n,), dtype=torch.int16)
        back = unpack_trits(pack_trits(codes), n)
        if not bool((back == codes).all()):
            check(False, f"n={n} mismatch")
            return
    packed = pack_trits(torch.zeros(1_000_000, dtype=torch.int16))
    bpw = 8.0 * packed.numel() / 1_000_000
    check(abs(bpw - 1.6) < 1e-6, f"exact round-trip; measured {bpw:.4f} bits/weight")


def test_rtn() -> None:
    print("RTN quantise -> dequantise, predicted vs measured bits/weight:")
    torch.manual_seed(2)
    w = torch.randn(2560, 9216, dtype=torch.float16)
    denom = w.float().norm()
    for bits, gs in ((8, 128), (8, 256), (4, 128), (3, 128), (2, 128)):
        store, params = affine_int.encode_rtn(w, bits, gs)
        back = affine_int.dequantize(store, params, torch.float16)
        err = (back.float() - w.float()).norm() / denom
        measured = 8.0 * storage_bytes(store) / w.numel()
        predicted = bits_per_weight(bits, gs)
        shape_ok = tuple(back.shape) == tuple(w.shape)
        check(
            shape_ok and abs(measured - predicted) < 0.05,
            f"int{bits} g{gs}: {measured:6.3f} b/w measured vs {predicted:6.3f} "
            f"predicted -> {100 * measured / 16:5.1f}% of fp16, rel err {err:.4f}",
        )


def test_dtypes() -> None:
    print("only uint8/fp16 leave a quantiser (anything wider is wasted budget):")
    store, _ = affine_int.encode_rtn(torch.randn(256, 512, dtype=torch.float16), 4, 128)
    bad = [k for k, v in store.items() if v.dtype not in (torch.uint8, torch.float16)]
    check(not bad, f"storage dtypes ok: { {k: str(v.dtype) for k, v in store.items()} }")


if __name__ == "__main__":
    test_bits()
    test_trits()
    test_rtn()
    test_dtypes()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
