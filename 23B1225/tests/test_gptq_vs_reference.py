"""Our GPTQ against the reference implementation, on the same problem.

CLAUDE_CONTEXT section 11 item 4: "No numerical comparison against a reference
GPTQ. gptqmodel is in the graders' environment; a single-layer comparison would
settle it." This settles it.

Everything downstream - GPTQv2, AWQ, every recipe decision made from
Hessian-weighted error - assumes our GPTQ kernel is correct. If it is not, the
measurements that follow are all built on sand, so this runs before any of it.

What is compared
----------------
1. The Hessian. `HessianAccumulator` against gptqmodel's own accumulation over
   identical batches. This is the input to everything else, so it is checked
   first and to a tight tolerance.

2. The quantised weight, by HESSIAN-WEIGHTED error - trace(E H E^T), the error
   that actually reaches the next layer - not by bit-equality.

   Bit-equality is not the bar and never could be: our `affine_int` codec
   rounds each group scale to fp16 and chooses codes against that stored value
   (the Week05 scale-floor fix), while the reference keeps fp32 scales it never
   has to store. We are deliberately solving a slightly harder problem. The bar
   is that our answer is as good as theirs, within a small margin.

3. That both beat RTN by a wide margin, which is the whole point of GPTQ.

Note that RTN has LOWER Frobenius error than GPTQ while having roughly twice
the Hessian-weighted error. That is GPTQ working as intended - it spends weight
error to buy output error - and it is why the validation ceilings in
compression/utils/config.py are a corruption tripwire rather than a quality bar.

gptqmodel is NOT a dependency of the submission and must never be added to its
pyproject.toml; the graders run a bare `uv sync`. It is a development-only
oracle. This test skips cleanly when it is absent.

    python tests/test_gptq_vs_reference.py
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
# The submission under test. Week01-Week06 are frozen and already submitted;
# the suite follows the tree being developed. The w4g64_mixed recipe the
# size and recipe tests pin against lives in tests/fixtures.
_SUB = _ROOT / "Week08" / "Compression_20" / "Submission01"
sys.path.insert(0, str(_SUB))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from compression.codecs import affine_int  # noqa: E402
from compression.techniques.gptq.gptq import (  # noqa: E402
    HessianAccumulator, default_percdamp, gptq_quantize, hessian_error)

# Tolerances, from the measured spread over 8 (bits, group_size) combinations
# on correlated synthetic data (2/3/4/8 bits x g64/g128):
#   Hessian relative difference : 1.10e-07 at every setting
#   our error / reference error : 0.9876 to 1.0389
#   our error / RTN error       : 0.4287 to 0.5950
H_TOLERANCE = 1e-5          # ~100x the observed difference
GPTQ_TOLERANCE = 1.06       # we may be up to 6% worse than the reference
RTN_MARGIN = 0.65           # and must be at least 35% better than RTN

IN, OUT, N_BATCH, TOKENS = 256, 128, 8, 64
CONFIGS = ((2, 64), (2, 128), (3, 64), (3, 128), (4, 64), (4, 128), (8, 64), (8, 128))

FAIL = 0
SKIPPED = False


def check(cond: bool, msg: str) -> None:
    global FAIL
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        FAIL += 1


def load_reference():
    """Import gptqmodel quietly. Its banner is Unicode box-drawing, which
    explodes on a cp1252 console, and it logs a wall of environment notes."""
    if not isinstance(sys.stdout, io.TextIOWrapper) or sys.stdout.encoding.lower() not in (
            "utf-8", "utf8"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = io.StringIO()
    try:
        from gptqmodel.quantization import QuantizeConfig
        from gptqmodel.quantization.gptq import GPTQ
        return GPTQ, QuantizeConfig
    finally:
        sys.stdout, sys.stderr = real_out, real_err


def correlated_batches(seed: int, in_features: int):
    """Correlated activations: the regime GPTQ is designed for. On white noise
    the Hessian is near-diagonal and GPTQ has nothing to compensate against."""
    torch.manual_seed(seed)
    mix = torch.randn(in_features, in_features) / in_features ** 0.5
    return [torch.randn(TOKENS, in_features) @ mix + 0.1 * torch.randn(TOKENS, in_features)
            for _ in range(N_BATCH)]


class _Quiet:
    """gptqmodel logs a paragraph per quantize() call through its own logger."""

    def __enter__(self):
        self._out, self._err = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = io.StringIO()
        return self

    def __exit__(self, *exc):
        sys.stdout, sys.stderr = self._out, self._err
        return False


def reference_quantize(GPTQ, QuantizeConfig, weight, batches, bits, gs, percdamp):
    """Drive the reference on a bare nn.Linear and return (their Q, their H)."""
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=False)
    lin.weight.data = weight.clone()

    with _Quiet():
        qcfg = QuantizeConfig(bits=bits, group_size=gs, sym=False, desc_act=False,
                              damp_percent=percdamp, static_groups=False)
        g = GPTQ(lin, qcfg)
        g.quantizer.configure(perchannel=True)   # not set by the constructor
        for b in batches:
            g.add_batch(b, None)
        g.materialize_global_hessian()           # H is accumulated lazily
        their_H = g.H.clone()
        their_Q = g.quantize(blocksize=128)[0].float()
    return their_Q, their_H


def our_hessian(batches, in_features):
    acc = HessianAccumulator(in_features, device="cpu")
    for b in batches:
        acc.add(b)
    return acc.H.clone()


def normalised(H):
    """GPTQ is invariant to a positive scalar on H (it scales the damping and
    the inverse together), so compare shape, not magnitude."""
    return H / H.diag().mean()


def compare(GPTQ, QuantizeConfig, weight, batches, bits, gs, label):
    percdamp = default_percdamp(bits)
    their_Q, their_H = reference_quantize(GPTQ, QuantizeConfig, weight, batches,
                                          bits, gs, percdamp)
    H = our_hessian(batches, weight.shape[1])

    h_diff = float((normalised(their_H) - normalised(H)).norm() / normalised(H).norm())

    t, p = gptq_quantize(weight, H, bits, gs, percdamp=percdamp, blocksize=128)
    our_Q = affine_int.dequantize(t, p).float()
    rt, rp = affine_int.encode_rtn(weight, bits, gs)
    rtn_Q = affine_int.dequantize(rt, rp).float()

    e_ref = hessian_error(weight, their_Q, H)
    e_our = hessian_error(weight, our_Q, H)
    e_rtn = hessian_error(weight, rtn_Q, H)
    return h_diff, e_ref, e_our, e_rtn


def test_hessian_matches_reference():
    GPTQ, QuantizeConfig = load_reference()
    batches = correlated_batches(0, IN)
    weight = torch.randn(OUT, IN) * 0.02
    _, their_H = reference_quantize(GPTQ, QuantizeConfig, weight, batches, 4, 64, 0.01)
    H = our_hessian(batches, IN)
    diff = float((normalised(their_H) - normalised(H)).norm() / normalised(H).norm())
    check(diff < H_TOLERANCE,
          f"HessianAccumulator matches the reference: relative difference {diff:.2e} "
          f"< {H_TOLERANCE:.0e}")
    check(their_H.shape == H.shape == (IN, IN), f"Hessian shape {tuple(H.shape)}")


def test_gptq_matches_reference_across_widths():
    GPTQ, QuantizeConfig = load_reference()
    torch.manual_seed(7)
    weight = torch.randn(OUT, IN) * 0.02
    batches = correlated_batches(0, IN)

    print(f"\n  {'bits':>5}{'gs':>5}{'H diff':>11}{'reference':>12}{'ours':>12}"
          f"{'RTN':>12}{'our/ref':>9}{'our/RTN':>9}")
    rows = []
    for bits, gs in CONFIGS:
        hd, e_ref, e_our, e_rtn = compare(GPTQ, QuantizeConfig, weight, batches,
                                          bits, gs, f"{bits}x{gs}")
        print(f"  {bits:>5}{gs:>5}{hd:>11.1e}{e_ref:>12.6f}{e_our:>12.6f}"
              f"{e_rtn:>12.6f}{e_our / e_ref:>9.4f}{e_our / e_rtn:>9.4f}")
        rows.append((bits, gs, hd, e_ref, e_our, e_rtn))
    print()

    for bits, gs, hd, e_ref, e_our, e_rtn in rows:
        tag = f"int{bits} g{gs}"
        check(hd < H_TOLERANCE, f"{tag}: Hessians agree ({hd:.1e})")
        check(e_our <= e_ref * GPTQ_TOLERANCE,
              f"{tag}: our Hessian-weighted error {e_our:.6f} <= reference "
              f"{e_ref:.6f} x {GPTQ_TOLERANCE} = {e_ref * GPTQ_TOLERANCE:.6f}")
        check(e_our <= e_rtn * RTN_MARGIN,
              f"{tag}: our GPTQ beats RTN, {e_our / e_rtn:.3f} <= {RTN_MARGIN}")


def test_gptq_beats_rtn_on_real_weights():
    """Same comparison on a real tensor from the base checkpoint, if it is
    cached locally. Synthetic weights are Gaussian; real ones are not."""
    cache = (Path.home() / ".cache/huggingface/hub" / "models--Qwen--Qwen3.5-4B"
             / "snapshots")
    snaps = [p for p in cache.iterdir() if p.is_dir()] if cache.is_dir() else []
    files = sorted(snaps[0].glob("*.safetensors")) if snaps else []
    if not files:
        print("  SKIP  no local Qwen3.5-4B cache; real-weight comparison skipped")
        return

    from safetensors import safe_open

    # Full attention sits at every 4th layer, starting at 3 - layer 0 is
    # Gated-DeltaNet and has no self_attn at all. (The `mtp.*` head does have a
    # layers.0.self_attn, but we never ship it.)
    key = "model.language_model.layers.3.self_attn.k_proj.weight"
    weight = None
    for f in files:
        with safe_open(str(f), framework="pt", device="cpu") as h:
            if key in h.keys():
                weight = h.get_tensor(key).to(torch.float32)
                break
    if weight is None:
        print(f"  SKIP  {key} not found in the cached checkpoint")
        return

    GPTQ, QuantizeConfig = load_reference()
    batches = correlated_batches(1, weight.shape[1])
    hd, e_ref, e_our, e_rtn = compare(GPTQ, QuantizeConfig, weight, batches, 4, 64,
                                      "real")
    print(f"  real tensor {key.split('.', 3)[-1]} {tuple(weight.shape)}: "
          f"reference {e_ref:.6f}  ours {e_our:.6f}  RTN {e_rtn:.6f}")
    check(hd < H_TOLERANCE, f"real weights: Hessians agree ({hd:.1e})")
    check(e_our <= e_ref * GPTQ_TOLERANCE,
          f"real weights: ours {e_our:.6f} <= reference {e_ref:.6f} x {GPTQ_TOLERANCE}")
    check(e_our <= e_rtn * RTN_MARGIN,
          f"real weights: our GPTQ beats RTN, {e_our / e_rtn:.3f} <= {RTN_MARGIN}")


def test_gptaq_reference_available():
    """Phase 1 derives GPTQv2 from this class. Not a requirement, but if it is
    missing the plan needs to know before the work starts, not during."""
    real_out, real_err = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = io.StringIO()
    try:
        from gptqmodel.quantization.gptaq import GPTAQ
        ok = hasattr(GPTAQ, "process_batch") and hasattr(GPTAQ, "quantize")
    except Exception:
        ok = False
    finally:
        sys.stdout, sys.stderr = real_out, real_err
    check(ok, "gptqmodel.quantization.gptaq.GPTAQ available as the GPTQv2 reference")


if __name__ == "__main__":
    try:
        load_reference()
    except ImportError:
        print("SKIP: gptqmodel is not installed.\n"
              "      This is a development-only oracle and is deliberately NOT a\n"
              "      dependency of the submission. To run this test:\n"
              "          pip install --no-deps gptqmodel\n"
              "      (--no-deps keeps the graders' pinned torch/transformers intact)")
        sys.exit(0)

    test_hessian_matches_reference()
    test_gptq_matches_reference_across_widths()
    test_gptq_beats_rtn_on_real_weights()
    test_gptaq_reference_available()
    print("\n" + ("ALL PASS" if FAIL == 0 else f"{FAIL} FAILURE(S)"))
    sys.exit(1 if FAIL else 0)
