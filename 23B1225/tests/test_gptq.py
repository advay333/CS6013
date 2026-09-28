"""GPTQ correctness gate.

GPTQ is only worth its complexity if it actually beats RTN at the same bit
budget. That is checkable on synthetic data in seconds, with no model and no
GPU, and it must pass before any 4B run is worth starting.

What we assert:
  1. Storage format is byte-identical in structure to RTN, so the verified
     decompression path stays verified.
  2. The artifact is exactly the same SIZE as RTN - GPTQ buys accuracy, never
     bits.
  3. On a realistic (correlated-input) problem, GPTQ's Hessian-weighted
     OUTPUT error is lower than RTN's. This is the real claim: GPTQ does not
     minimise weight error, it minimises the error that reaches the next layer.

    python tests/test_gptq.py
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
from compression.techniques.gptq.gptq import HessianAccumulator, gptq_quantize  # noqa: E402
from decompression.codecs import DECODERS  # noqa: E402

FAIL = 0


def storage_bytes(tensors: dict) -> int:
    return sum(t.numel() * t.element_size() for t in tensors.values())


def decode(tp) -> torch.Tensor:
    return DECODERS["affine_int"].decode(*tp)


def check(cond, msg):
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def make_problem(rows=256, cols=512, n_tok=4096, seed=0):
    """A weight matrix plus correlated activations.

    Correlation matters. With white-noise inputs the Hessian is a multiple of
    the identity and GPTQ degenerates to RTN - there is nothing to compensate
    against. Real activations are strongly correlated and have a handful of
    high-variance channels, which is exactly the structure GPTQ exploits.
    """
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(rows, cols, generator=g, dtype=torch.float32)
    A = torch.randn(cols, cols, generator=g) / (cols ** 0.5)
    X = torch.randn(n_tok, cols, generator=g) @ A
    scale = torch.exp(torch.randn(cols, generator=g) * 1.2)   # outlier channels
    X = X * scale
    return W, X


def output_error(W, Wq, X):
    """Relative error in the LAYER OUTPUT, which is what the next layer sees."""
    ref = X @ W.t()
    got = X @ Wq.t()
    return ((got - ref).norm() / ref.norm()).item()


def test_format_and_size():
    print("storage format matches RTN exactly:")
    W, X = make_problem()
    acc = HessianAccumulator(W.shape[1], device="cpu")
    acc.add(X)
    gq, gp = gptq_quantize(W, acc.H, bits=4, group_size=128)
    rq, rp = affine_int.encode_rtn(W, bits=4, group_size=128)

    check(set(gq.keys()) == set(rq.keys()), f"same fields: {sorted(gq.keys())}")
    for k in ("qweight", "scales", "zeros"):
        check(gq[k].dtype == rq[k].dtype and gq[k].shape == rq[k].shape,
              f"{k}: dtype {gq[k].dtype} shape {tuple(gq[k].shape)}")
    check(storage_bytes(gq) == storage_bytes(rq),
          f"identical size: {storage_bytes(gq):,} bytes (GPTQ buys accuracy, not bits)")
    check(gp == rp, f"identical codec params: {gp}")

    back = decode((gq, gp))
    check(tuple(back.shape) == tuple(W.shape),
          "GPTQ output decodes through the graders' affine_int decoder unchanged")


def test_beats_rtn():
    print("\nGPTQ vs RTN, Hessian-weighted output error (THE gate):")
    W, X = make_problem()
    acc = HessianAccumulator(W.shape[1], device="cpu")
    acc.add(X)

    for bits in (4, 3, 2):
        for gs in (128, 64):
            r_err = output_error(W, decode(affine_int.encode_rtn(W, bits, gs)), X)
            g_err = output_error(W, decode(gptq_quantize(W, acc.H, bits, gs)), X)
            gain = 100 * (1 - g_err / r_err)
            check(g_err < r_err,
                  f"int{bits} g{gs}: RTN {r_err:.5f} -> GPTQ {g_err:.5f} "
                  f"({gain:+.1f}% error reduction)")


def test_dead_columns():
    print("\ndegenerate inputs do not crash:")
    W, X = make_problem(rows=64, cols=128, n_tok=512)
    X[:, :10] = 0.0                      # channels the calibration never fires
    acc = HessianAccumulator(W.shape[1], device="cpu")
    acc.add(X)
    try:
        back = decode(gptq_quantize(W, acc.H, bits=4, group_size=64))
        ok = torch.isfinite(back).all().item()
        check(ok, "dead input channels handled, output finite")
    except Exception as exc:  # noqa: BLE001
        check(False, f"raised {type(exc).__name__}: {exc}")


def test_group_divisibility():
    print("\ngroup size must divide in_features (we refuse, not silently pad):")
    W, X = make_problem(rows=32, cols=100, n_tok=256)
    acc = HessianAccumulator(W.shape[1], device="cpu")
    acc.add(X)
    try:
        # group_size must be SMALLER than cols, or the min(group_size, cols)
        # clamp silently rescues it and nothing is being tested.
        gptq_quantize(W, acc.H, bits=4, group_size=32)
        check(False, "should have raised for cols=100, group_size=32")
    except ValueError as exc:
        check(True, f"raised ValueError as intended: {str(exc)[:60]}...")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_format_and_size()
    test_beats_rtn()
    test_dead_columns()
    test_group_divisibility()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
