"""Codec round-trip tests, compression encoders against decompression decoders.

The two halves are joined only by the codec layout, and the decompression half
is a deliberate copy rather than an import. This is the test that proves the
copies still agree, bit for bit, and that the M4 codec fix (zero in every
range, codes against the stored fp16 scale) is never worse than the old math.

    python tests/test_codecs_roundtrip.py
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

from compression.codecs import ENCODERS  # noqa: E402
from compression.codecs import affine_int as enc_int  # noqa: E402
from compression.codecs import packing as enc_pack  # noqa: E402
from compression.codecs import raw as enc_raw  # noqa: E402
from decompression.codecs import DECODERS  # noqa: E402
from decompression.codecs import packing as dec_pack  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def raises(fn, exc=ValueError) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001 - wrong exception type is a failure
        return False
    return False


def test_registries() -> None:
    print("registries mirror each other:")
    check(set(ENCODERS) == set(DECODERS), f"same codec names: {sorted(ENCODERS)}")
    for name in ENCODERS:
        e, d = ENCODERS[name], DECODERS[name]
        check(e.FIELDS == d.FIELDS, f"{name}: FIELDS {e.FIELDS}")
        check(e.REQUIRED_PARAMS == d.REQUIRED_PARAMS,
              f"{name}: REQUIRED_PARAMS {e.REQUIRED_PARAMS}")
        check(e.ALLOWED_DTYPES == d.ALLOWED_DTYPES, f"{name}: ALLOWED_DTYPES match")


def test_unpack_agrees() -> None:
    print("\nunpacking copies agree, 1-8 bits:")
    g = torch.Generator().manual_seed(0)
    for bits in range(1, 9):
        n = 10_007
        codes = torch.randint(0, 1 << bits, (n,), generator=g, dtype=torch.int64)
        packed = enc_pack.pack_bits(codes, bits)
        a = enc_pack.unpack_bits(packed, bits, n)
        b = dec_pack.unpack_bits(packed, bits, n)
        check(torch.equal(a, b) and torch.equal(b.long(), codes),
              f"{bits}-bit: {n} codes, both unpackers exact")


def _cases():
    g = torch.Generator().manual_seed(1)
    shapes = [(256, 512), (100, 130), (64, 1, 4), (3, 7), (2560,)]
    for shape in shapes:
        yield shape, torch.randn(*shape, generator=g) * 0.05


def old_math_decode(w: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """What the pre-M4 quantiser decoded to: min/max range NOT forced to include
    zero, 1e-8 scale floor, codes chosen against the fp32 scale, fp16 scale
    stored. Kept here as the reference the fix is measured against."""
    shape = list(w.shape)
    w32 = w.reshape(-1, shape[-1]).float()
    gs = min(group_size, w32.shape[-1])
    pad = (-w32.shape[-1]) % gs
    w32 = torch.nn.functional.pad(w32, (0, pad))
    rows, cols = w32.shape
    g = w32.reshape(rows, cols // gs, gs)
    qmax = (1 << bits) - 1
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = (hi - lo).clamp(min=1e-8) / qmax
    zero = torch.round(-lo / scale).clamp(0, qmax)
    codes = torch.round(g / scale + zero).clamp(0, qmax)
    out = ((codes - zero) * scale.half().float()).reshape(rows, cols)
    return out[:, : cols - pad].reshape(shape)


def test_affine_int_vs_old_math() -> None:
    print("\naffine_int is never worse than the pre-M4 quantiser, same size:")
    dec = DECODERS["affine_int"]
    for shape, w in _cases():
        for bits in (2, 3, 4, 8):
            for gs in (32, 128):
                t, p = enc_int.encode_rtn(w, bits, gs)
                new = (dec.decode(t, p) - w).norm().item()
                old = (old_math_decode(w, bits, gs) - w).norm().item()
                check(new <= old * 1.001 + 1e-12,
                      f"shape {shape} int{bits} g{gs}: error {new:.5f} vs old {old:.5f}")

    print("\none-sided and flat groups now decode correctly (4-bit, one group of 8):")
    cases = {
        "all positive 1.00..1.10": torch.linspace(1.0, 1.1, 8),
        "all negative -1.10..-1.00": torch.linspace(-1.1, -1.0, 8),
        "flat at 0.5": torch.full((8,), 0.5),
        "flat at 0": torch.zeros(8),
        "tiny range around 0": torch.linspace(-1e-6, 1e-6, 8),
    }
    for label, vals in cases.items():
        w = vals.reshape(1, 8)
        t, p = enc_int.encode_rtn(w, 4, 8)
        new_err = (dec.decode(t, p) - w).abs().max().item()
        old_err = (old_math_decode(w, 4, 8) - w).abs().max().item()
        step = max(w.abs().max().item() / 15, enc_int.SCALE_FLOOR)
        check(new_err <= step / 2 * 1.01 + 1e-7,
              f"{label}: max error {new_err:.4f} (half step {step / 2:.4f}); old {old_err:.4f}")

    print("\ncodes are chosen against the stored fp16 scale:")
    for shape, w in _cases():
        for bits in (3, 4):
            t, p = enc_int.encode_rtn(w, bits, 32)
            gs, pad = p["group_size"], p["pad"]
            scales = t["scales"].float()                        # exactly what is stored
            rows, groups = scales.shape
            zeros = dec_pack.unpack_bits(t["zeros"], bits, rows * groups).float().reshape(rows, groups, 1)
            codes = dec_pack.unpack_bits(t["qweight"], bits, rows * groups * gs).float()
            g = torch.nn.functional.pad(w.reshape(rows, -1).float(), (0, pad)).reshape(rows, groups, gs)
            expect = torch.round(g / scales.reshape(rows, groups, 1) + zeros).clamp(0, (1 << bits) - 1)
            check(torch.equal(codes, expect.reshape(-1)),
                  f"shape {shape} int{bits}: every code = round(w / stored_scale + zero)")


def test_affine_int_roundtrip() -> None:
    print("\naffine_int: encoder-side and decoder-side dequantisation agree exactly:")
    dec = DECODERS["affine_int"]
    for shape, w in _cases():
        for bits in (2, 3, 4, 8):
            t, p = enc_int.encode_rtn(w, bits, 64)
            a = enc_int.dequantize(t, p)
            b = dec.decode(t, p)
            ok = (torch.equal(a, b) and list(b.shape) == list(shape)
                  and b.dtype == torch.float32 and torch.isfinite(b).all().item())
            rel = ((b - w).norm() / w.norm()).item()
            check(ok, f"shape {shape} int{bits}: exact match, rel err {rel:.4f}")

    print("\naffine_int: stored dtypes and packed sizes:")
    t, p = enc_int.encode_rtn(torch.randn(100, 130), 3, 32)
    check(t["qweight"].dtype == torch.uint8 and t["zeros"].dtype == torch.uint8
          and t["scales"].dtype == torch.float16, "uint8 codes, fp16 scales, uint8 zeros")
    rows, groups = t["scales"].shape
    check(t["qweight"].numel() == (rows * groups * 32 * 3 + 7) // 8,
          f"3-bit qweight is exactly ceil(n*3/8) = {t['qweight'].numel()} bytes")


def test_affine_int_rejects_bad_metadata() -> None:
    print("\naffine_int decoder refuses metadata that does not match the tensors:")
    dec = DECODERS["affine_int"]
    t, p = enc_int.encode_rtn(torch.randn(100, 130), 4, 32)

    check(raises(lambda: dec.decode(t, {**p, "pad": p["pad"] + 1})), "wrong pad")
    check(raises(lambda: dec.decode(t, {**p, "group_size": 64})), "wrong group_size")
    check(raises(lambda: dec.decode(t, {**p, "shape": [50, 260]})), "wrong shape")
    check(raises(lambda: dec.decode(t, {**p, "bits": 3})), "wrong bits (packed size)")
    missing = {k: v for k, v in p.items() if k != "bits"}
    check(raises(lambda: dec.decode(t, missing)), "missing param")
    check(raises(lambda: dec.decode({k: v for k, v in t.items() if k != "zeros"}, p)),
          "missing field")
    check(raises(lambda: dec.decode({**t, "scales": t["scales"].float()}, p)),
          "scales stored in fp32")


def test_encode_codes_checks() -> None:
    print("\nencode_codes refuses inconsistent inputs:")
    scales = torch.ones(4, 2)
    zeros = torch.zeros(4, 2)
    good = torch.zeros(4 * 2 * 8)
    check(not raises(lambda: enc_int.encode_codes(good, scales, zeros, shape=[4, 16],
                                                  bits=4, group_size=8, pad=0)),
          "consistent inputs accepted")
    check(raises(lambda: enc_int.encode_codes(good + 16, scales, zeros, shape=[4, 16],
                                              bits=4, group_size=8, pad=0)),
          "code above 2**bits - 1")
    check(raises(lambda: enc_int.encode_codes(good[:-1], scales, zeros, shape=[4, 16],
                                              bits=4, group_size=8, pad=0)),
          "wrong code count")
    check(raises(lambda: enc_int.encode_codes(good, scales, zeros, shape=[4, 15],
                                              bits=4, group_size=8, pad=0)),
          "shape inconsistent with pad")


def test_raw() -> None:
    print("\nraw: exact in every allowed dtype:")
    dec = DECODERS["raw"]
    w = torch.randn(32, dtype=torch.float32) * 3
    for dtype in (torch.bfloat16, torch.float32, torch.float16):
        t, p = enc_raw.encode(w, dtype)
        out = dec.decode(t, p)
        check(out.dtype == dtype and torch.equal(out, w.to(dtype))
              and p["dtype"] == enc_raw.DTYPE_NAMES[dtype],
              f"{p['dtype']}: stored and decoded unchanged")

    t, p = enc_raw.encode(w, torch.float32)
    check(raises(lambda: enc_raw.encode(w, torch.float64)), "encoder refuses float64")
    check(raises(lambda: dec.decode(t, {**p, "dtype": "bfloat16"})), "dtype param mismatch")
    check(raises(lambda: dec.decode(t, {**p, "shape": [16, 2]})), "shape param mismatch")

    zeroed = {"w": torch.zeros_like(t["w"])}
    check(torch.equal(dec.decode(zeroed, p), zeroed["w"]),
          "a zeroed payload still decodes (graders zero vision in place)")


if __name__ == "__main__":
    test_registries()
    test_unpack_agrees()
    test_affine_int_vs_old_math()
    test_affine_int_roundtrip()
    test_affine_int_rejects_bad_metadata()
    test_encode_codes_checks()
    test_raw()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
