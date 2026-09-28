"""The GPTQv2 kernel: reduction to GPTQ, the objective, and the reference.

Three things have to hold before this technique is allowed near a GPU run.

1. IT MUST BE GPTQ WHEN THE STREAMS COINCIDE. dXXT is zero, so P is zero, so
   every remaining line is GPTQ's. Bit-identical, not merely close. This holds
   exactly at layer 0 of every real run, where nothing upstream is quantised.

2. IT MUST BE JUDGED ON ITS OWN OBJECTIVE. GPTQv2 optimises distance to the
   ORIGINAL model's output; GPTQ optimises distance to the layer's own
   full-precision output. Score GPTQv2 with `hessian_error` and it looks WORSE
   while actually being better - measured here at up to 2.04x worse on
   hessian_error and 0.71x better on the real thing. The RTN referee in the
   driver uses `asymmetric_score` for exactly this reason, and this test pins
   the trap so nobody quietly "simplifies" it back.

3. IT MUST AGREE WITH THE REFERENCE. gptqmodel's GPTAQ, driven on the same
   weights, the same streams and the same alpha.

    python tests/test_gptqv2.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SUB = _ROOT / "Week06" / "Compression_40" / "Submission02"
sys.path.insert(0, str(_SUB))

import torch  # noqa: E402

from compression.codecs import affine_int  # noqa: E402
from compression.techniques.gptq.gptq import gptq_quantize  # noqa: E402
from compression.techniques.gptqv2.gptqv2 import (  # noqa: E402
    AsymmetricHessian, asymmetric_score, default_percdamp, gptqv2_quantize,
    hessian_error)

IN, OUT, N_BATCH, TOKENS = 256, 128, 8, 64
ALPHA = 0.25
REFERENCE_TOLERANCE = 0.02      # measured spread vs GPTAQ: 0.9966 to 1.0043

FAIL = 0


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def streams(seed: int, divergence: str, strength: float):
    """A quantised stream, and a full-precision stream that differs from it.

    `systematic` is the realistic one: upstream quantisation distorts
    activations through the weights, so the difference is CORRELATED with the
    activations. `independent` additive noise has no systematic cross-
    covariance and there is nothing for the asymmetry term to exploit.
    """
    torch.manual_seed(seed)
    mix = torch.randn(IN, IN) / IN ** 0.5
    x_q = [torch.randn(TOKENS, IN) @ mix + 0.1 * torch.randn(TOKENS, IN)
           for _ in range(N_BATCH)]
    if divergence == "identical":
        x_fp = [x.clone() for x in x_q]
    elif divergence == "independent":
        x_fp = [x + strength * torch.randn(TOKENS, IN) for x in x_q]
    else:
        distort = torch.randn(IN, IN) / IN ** 0.5
        x_fp = [x + strength * (x @ distort) for x in x_q]
    weight = torch.randn(OUT, IN) * 0.02
    return weight, x_q, x_fp


def accumulate(x_q, x_fp):
    acc = AsymmetricHessian(IN, device="cpu")
    for a, b in zip(x_q, x_fp):
        acc.add(a, b)
    return acc


def dequant(t, p):
    return affine_int.dequantize(t, p).float()


def empirical_error(W_ref, W_q, x_q, x_fp):
    """Ground truth: mean squared difference from what the ORIGINAL model would
    have output. No Hessians, no algebra - just run both and subtract."""
    total = count = 0
    for a, b in zip(x_q, x_fp):
        total += float((a @ W_q.t() - b @ W_ref.t()).pow(2).sum())
        count += a.shape[0]
    return total / count


# ------------------------------------------------------------------ 1. reduction
def test_reduces_to_gptq_exactly():
    W, x_q, x_fp = streams(0, "systematic", 0.15)
    acc = accumulate(x_q, x_fp)
    for bits, gs in ((2, 64), (3, 128), (4, 64), (8, 128)):
        damp = default_percdamp(bits)
        base = dequant(*gptq_quantize(W, acc.H, bits, gs, percdamp=damp, blocksize=128))
        for label, dxxt, alpha in (("dXXT=None", None, ALPHA),
                                   ("alpha=0", acc.dXXT, 0.0),
                                   ("dXXT=0", torch.zeros_like(acc.dXXT), ALPHA)):
            got = dequant(*gptqv2_quantize(W, acc.H, dxxt, bits, gs, alpha=alpha,
                                           percdamp=damp, blocksize=128))
            check(torch.equal(base, got),
                  f"int{bits} g{gs} with {label}: bit-identical to GPTQ")


def test_identical_streams_give_zero_asymmetry():
    W, x_q, _ = streams(1, "identical", 0.0)
    acc = accumulate(x_q, x_q)
    check(float(acc.dXXT.abs().max()) == 0.0,
          f"identical streams -> dXXT is exactly zero (max |dXXT| "
          f"{float(acc.dXXT.abs().max()):.1e})")
    check(float(acc.H.norm()) > 0, "H is still accumulated normally")

    # and therefore the whole kernel degenerates, which is the layer-0 case
    damp = default_percdamp(4)
    base = dequant(*gptq_quantize(W, acc.H, 4, 64, percdamp=damp, blocksize=128))
    got = dequant(*gptqv2_quantize(W, acc.H, acc.dXXT, 4, 64, alpha=ALPHA,
                                   percdamp=damp, blocksize=128))
    check(torch.equal(base, got),
          "identical streams -> GPTQv2 output is bit-identical to GPTQ (the layer-0 case)")


def test_hessian_matches_plain_accumulator():
    from compression.techniques.gptq.gptq import HessianAccumulator

    _, x_q, _ = streams(2, "identical", 0.0)
    acc = accumulate(x_q, x_q)
    plain = HessianAccumulator(IN, device="cpu")
    for b in x_q:
        plain.add(b)
    diff = float((acc.H - plain.H).norm() / plain.H.norm())
    check(diff < 1e-6,
          f"AsymmetricHessian.H equals the gptq technique's HessianAccumulator "
          f"({diff:.1e})")


# ------------------------------------------------------------------ 2. objective
def test_asymmetric_score_reduces_to_hessian_error():
    W, x_q, x_fp = streams(3, "systematic", 0.15)
    acc = accumulate(x_q, x_fp)
    Q = dequant(*gptq_quantize(W, acc.H, 4, 64, percdamp=0.01, blocksize=128))
    a = asymmetric_score(W, Q, acc.H, None)
    b = hessian_error(W, Q, acc.H)
    check(abs(a - b) < 1e-9 * max(abs(b), 1.0),
          f"asymmetric_score with dXXT=None is hessian_error ({a:.6f} vs {b:.6f})")


def test_gptqv2_beats_gptq_on_the_real_objective():
    """The load-bearing measurement. Under a systematic upstream distortion -
    what quantisation actually does - GPTQv2 must reduce the EMPIRICAL distance
    to the original model's output."""
    print(f"\n  {'strength':>9}{'bits':>5}{'gs':>5} | {'sym v1':>9}{'sym v2':>9}"
          f"{'ratio':>8} | {'true v1':>9}{'true v2':>9}{'ratio':>8}")
    rows = []
    for strength in (0.05, 0.15, 0.30):
        for bits, gs in ((3, 128), (4, 64)):
            W, x_q, x_fp = streams(3, "systematic", strength)
            acc = accumulate(x_q, x_fp)
            damp = default_percdamp(bits)
            out = {}
            for alpha in (0.0, ALPHA):
                Q = dequant(*gptqv2_quantize(W, acc.H, acc.dXXT, bits, gs, alpha=alpha,
                                             percdamp=damp, blocksize=128))
                out[alpha] = (hessian_error(W, Q, acc.H),
                              empirical_error(W, Q, x_q, x_fp))
            (s1, t1), (s2, t2) = out[0.0], out[ALPHA]
            print(f"  {strength:>9}{bits:>5}{gs:>5} | {s1:>9.5f}{s2:>9.5f}{s2 / s1:>8.4f}"
                  f" | {t1:>9.5f}{t2:>9.5f}{t2 / t1:>8.4f}")
            rows.append((strength, bits, gs, s1, s2, t1, t2))
    print()

    for strength, bits, gs, s1, s2, t1, t2 in rows:
        check(t2 < t1,
              f"strength {strength} int{bits} g{gs}: GPTQv2 reduces the real error "
              f"to the original model, {t2 / t1:.4f}x")

    # And the trap itself: on GPTQ's own metric, GPTQv2 looks worse. If this
    # ever stops being true the referee could be simplified - until then, do not.
    worse = [r for r in rows if r[4] > r[3]]
    check(len(worse) >= 4,
          f"on hessian_error GPTQv2 scores WORSE on {len(worse)}/{len(rows)} cases - "
          f"this is why the referee uses asymmetric_score")


def test_referee_ranks_candidates_correctly():
    """asymmetric_score must order RTN / GPTQ / GPTQv2 the same way the
    empirical error does, or the driver picks the wrong tensor."""
    for strength in (0.15, 0.30):
        W, x_q, x_fp = streams(3, "systematic", strength)
        acc = accumulate(x_q, x_fp)
        bits, gs, damp = 4, 64, default_percdamp(4)
        cands = {}
        cands["rtn"] = dequant(*affine_int.encode_rtn(W, bits, gs))
        cands["gptq"] = dequant(*gptqv2_quantize(W, acc.H, acc.dXXT, bits, gs, alpha=0.0,
                                                 percdamp=damp, blocksize=128))
        cands["gptqv2"] = dequant(*gptqv2_quantize(W, acc.H, acc.dXXT, bits, gs,
                                                   alpha=ALPHA, percdamp=damp,
                                                   blocksize=128))
        by_score = min(cands, key=lambda k: asymmetric_score(W, cands[k], acc.H, acc.dXXT))
        by_truth = min(cands, key=lambda k: empirical_error(W, cands[k], x_q, x_fp))
        check(by_score == by_truth,
              f"strength {strength}: referee picks '{by_score}', ground truth says "
              f"'{by_truth}'")


# ------------------------------------------------------------------ 3. reference
def load_reference():
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = io.StringIO()
    try:
        from gptqmodel.looper.named_module import NamedModule
        from gptqmodel.quantization import QuantizeConfig
        from gptqmodel.quantization.config import GPTAQConfig
        from gptqmodel.quantization.gptaq import GPTAQ
        return GPTAQ, NamedModule, QuantizeConfig, GPTAQConfig
    finally:
        sys.stdout, sys.stderr = real_out, real_err


def test_matches_reference_gptaq():
    try:
        GPTAQ, NamedModule, QuantizeConfig, GPTAQConfig = load_reference()
    except ImportError:
        print("  SKIP  gptqmodel not installed; reference comparison skipped\n"
              "        (development-only oracle: pip install --no-deps gptqmodel)")
        return

    import torch.nn as nn

    print(f"\n  {'bits':>5}{'gs':>5}{'reference':>12}{'ours':>12}{'our/ref':>10}")
    for bits, gs in ((2, 64), (3, 64), (3, 128), (4, 64), (4, 128)):
        W, x_q, x_fp = streams(1, "systematic", 0.15)
        acc = accumulate(x_q, x_fp)
        damp = default_percdamp(bits)

        real_out, real_err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = io.StringIO()
        try:
            lin = nn.Linear(IN, OUT, bias=False)
            lin.weight.data = W.clone()
            named = NamedModule(lin, "t", "t", 0)
            named.state["native_inp"] = [x.clone() for x in x_fp]
            qcfg = QuantizeConfig(bits=bits, group_size=gs, sym=False, desc_act=False,
                                  damp_percent=damp, static_groups=False,
                                  gptaq=GPTAQConfig(alpha=ALPHA))
            g = GPTAQ(named, qcfg)
            g.quantizer.configure(perchannel=True)
            for x in x_q:
                g.add_batch(x, None)
            their_Q = g.quantize(blocksize=128)[0].float()
        finally:
            sys.stdout, sys.stderr = real_out, real_err

        our_Q = dequant(*gptqv2_quantize(W, acc.H, acc.dXXT, bits, gs, alpha=ALPHA,
                                         percdamp=damp, blocksize=128))
        e_ref = empirical_error(W, their_Q, x_q, x_fp)
        e_our = empirical_error(W, our_Q, x_q, x_fp)
        print(f"  {bits:>5}{gs:>5}{e_ref:>12.6f}{e_our:>12.6f}{e_our / e_ref:>10.4f}")
        check(e_our <= e_ref * (1 + REFERENCE_TOLERANCE),
              f"int{bits} g{gs}: ours {e_our:.6f} <= reference {e_ref:.6f} x "
              f"{1 + REFERENCE_TOLERANCE}")
    print()


if __name__ == "__main__":
    test_reduces_to_gptq_exactly()
    test_identical_streams_give_zero_asymmetry()
    test_hessian_matches_plain_accumulator()
    test_asymmetric_score_reduces_to_hessian_error()
    test_gptqv2_beats_gptq_on_the_real_objective()
    test_referee_ranks_candidates_correctly()
    test_matches_reference_gptaq()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
