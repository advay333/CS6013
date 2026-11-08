"""tools/rd_codes.py (E3 weight codes + generalised GPTQ driver), on CPU.

Checks, each against an independent computation:
  * the driver with the affine quantiser IS our shipped GPTQ (gptqv2_quantize,
    alpha 0) - same dequantised weights;
  * the loss identity: summed per-step increases == tr(E H_damped E^T) for
    scalar AND vector codes (proves the joint-block update is the exact one);
  * feedback beats round-to-nearest in tr(E H E^T) for every code;
  * the rotation is orthogonal and leaves W x and the loss unchanged;
  * rates: affine fixed bpw = b + (16 + b)/128; entropy <= fixed; VQ with a
    codebook holding the exact vectors has zero error; NF levels;
  * ECSQ rate-aware rounding lowers the entropy at a small error cost.

    python tests/test_rd_codes.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "Final" / "Compression_20" / "Submission01"))

import torch  # noqa: E402

import rd_codes as R  # noqa: E402
from compression.codecs import affine_int  # noqa: E402
from compression.techniques.gptqv2.gptqv2 import gptqv2_quantize  # noqa: E402

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def problem(rows=64, cols=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(2048, cols, generator=g) @ (torch.randn(cols, cols, generator=g) * 0.2
                                                 + torch.eye(cols))
    X[:, :8] *= 6                                          # outlier channels
    H = X.T @ X / X.shape[0]
    W = torch.randn(rows, cols, generator=g) * 0.02
    return W, H


def damped_loss(W, Q, Hd):
    E = (Q - W).double()
    return float(((E @ Hd.double()) * E).sum())


def test_matches_shipped_gptq():
    W, H = problem()
    for bits in (2, 3, 4):
        pd = 0.05
        t, p = gptqv2_quantize(W, H.clone(), None, bits, 128, alpha=0.0, percdamp=pd)
        ref = affine_int.dequantize(t, p)
        got = R.quantize(W, H, R.Affine(bits, 128), percdamp=pd)["Q"]
        err = (got - ref).abs().max().item()
        check(err < 1e-5, f"affine driver == gptqv2_quantize at int{bits} (max diff {err:.2e})")


def test_loss_identity_and_feedback():
    W, H = problem()
    codes = {"affine3": R.Affine(3), "nf3": R.NF(3), "lloyd3": R.LloydRow(3),
             "ecsq": R.ECSQ(0.8), "vq2x6": R.VQ(2, (64,)), "vq4x8": R.VQ(4, (256,)),
             "rvq4": R.VQ(4, (16, 16))}
    for name, qz in codes.items():
        r = R.quantize(W, H, qz, percdamp=0.05)
        lhs, rhs = r["loss_damped"], damped_loss(W, r["Q"], r["Hd"])
        check(abs(lhs - rhs) / rhs < 1e-3, f"{name}: sum of step losses == tr(E Hd E^T) "
                                           f"({lhs:.4e} vs {rhs:.4e})")
        rtn = R.quantize(W, H, qz, feedback=False)
        e_fb, e_rtn = R.rel_error(W, r["Q"], H), R.rel_error(W, rtn["Q"], H)
        check(e_fb < e_rtn, f"{name}: feedback {e_fb:.4f} < round-to-nearest {e_rtn:.4f}")


def test_rotation():
    W, H = problem(cols=384)                         # 384 = 3 x 128: block 128
    rot = R.Rotation(384, seed=1)
    check(rot.b == 128, f"block size {rot.b} (largest power of 2 dividing 384)")
    Wr, Hr = rot.apply(W, H)
    x = torch.randn(5, 384)
    xr = rot.right(x)
    check(torch.allclose(W @ x.T, Wr @ xr.T, atol=1e-5), "W x == W' x' after rotation")
    Q = R.quantize(Wr, Hr, R.Affine(3))["Q"]
    E = torch.randn_like(W) * 1e-3
    check(abs(R.rel_error(W, W + E, H) - R.rel_error(Wr, Wr + rot.right(E), Hr)) < 1e-6,
          "loss is rotation invariant")
    check(R.rel_error(Wr, Q, Hr) > 0, "rotated quantisation runs")


def test_rates():
    W, H = problem()
    r = R.quantize(W, H, R.Affine(3, 128))
    check(abs(r["bpw_fixed"] - (3 + 19 / 128)) < 1e-9, f"affine int3 fixed bpw {r['bpw_fixed']:.4f}")
    check(r["bpw_entropy"] <= r["bpw_fixed"] + 1e-9, f"entropy {r['bpw_entropy']:.3f} <= fixed")
    lv = R.nf_levels(3)
    check(lv.numel() == 8 and lv.min() == -1 and lv.max() == 1 and (lv == 0).any(),
          f"NF3 levels: 8 in [-1, 1] with an exact zero ({[round(v, 3) for v in lv.tolist()]})")
    vq = R.quantize(W, H, R.VQ(4, (256,)))
    check(abs(vq["bpw_fixed"] - (8 / 4 + vq["side_bpw"])) < 1e-9, "VQ fixed bpw = log2 K / d + side")
    # A codebook holding every vector exactly gives zero error.
    Wv = torch.randint(-2, 3, (32, 128)).float() * 0.01
    Wv[:, ::4] = 0.01                                 # keep every group's RMS > 0
    qz = R.VQ(2, (1024,), iters=0)
    s = qz._scales(Wv)
    vecs = torch.unique((Wv.reshape(32, 1, 128) / s).reshape(-1, 2), dim=0)
    qz.prepare = lambda W_, H_: setattr(qz, "C", [R.fp16(vecs)])
    r = R.quantize(Wv, torch.eye(128), qz, feedback=False)
    check((r["Q"] - Wv).abs().max().item() < 2e-5, "VQ with exact codebook: zero error up to the fp16 codebook")


def test_ecsq_rd():
    W, H = problem(rows=128)
    plain = R.quantize(W, H, R.ECSQ(0.5))
    tab = R.rate_table(plain["codes"])
    rd = R.quantize(W, H, R.ECSQ(0.5, lam=0.3, rate=tab))
    e0, e1 = R.rel_error(W, plain["Q"], H), R.rel_error(W, rd["Q"], H)
    check(rd["bpw_entropy"] < plain["bpw_entropy"],
          f"rate-aware rounding lowers entropy ({plain['bpw_entropy']:.3f} -> {rd['bpw_entropy']:.3f}"
          f" bpw; error {e0:.4f} -> {e1:.4f})")
    check(math.isnan(plain["bpw_fixed"]), "ECSQ has no fixed-length rate")


def test_all():
    test_matches_shipped_gptq()
    test_loss_identity_and_feedback()
    test_rotation()
    test_rates()
    test_ecsq_rd()


if __name__ == "__main__":
    test_all()
    print("\nALL PASS" if FAIL == 0 else f"\n{FAIL} FAILURE(S)")
    sys.exit(1 if FAIL else 0)
