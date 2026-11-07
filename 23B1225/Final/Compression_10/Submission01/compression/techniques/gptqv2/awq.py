"""AWQ: activation-aware per-input-channel scales, searched per tensor.

AWQ (Lin et al., 2023) observes that a small fraction of input channels carry
much larger activations than the rest, and that the rounding error on the
weights in those channels is amplified by exactly that factor. Scaling those
columns UP before quantisation gives them a larger share of each group's range,
so they are represented more finely; dividing by the same scale on decode keeps
the function unchanged. The error is redistributed toward channels whose
activations are small, where it costs little.

    s(alpha) = a^alpha / sqrt(max(a^alpha) * min(a^alpha))
    a        = mean |x| per input channel, over the calibration tokens

alpha = 0 gives s = 1 exactly - plain quantisation - so it is always one of the
candidates and the search can never make the objective worse than not scaling.
alpha = 1 scales in direct proportion to activation magnitude. The
normalisation keeps s centred on 1 so the scaled weight stays in a sane range.

The objective is the one the GPTQv2 referee already uses - `asymmetric_score`,
the distance from the ORIGINAL model's output, computed from the H and dXXT the
driver has accumulated anyway - evaluated on round-to-nearest of the scaled
weight. RTN is the standard proxy during the search (the reference AWQ
implementation searches with RTN too); GPTQv2 then runs once, on the weight
scaled by the winning s.

Differences from the reference implementation, all deliberate:
  * Scales are searched per TENSOR, not per group of Linears sharing an input.
    The reference must share one s per input because it folds s into the
    preceding RMSNorm; we store s (see `codecs/affine_int_awq.py`) so each
    tensor gets its own best s.
  * The objective is computed from H and dXXT rather than by re-running the
    modules on stored activations. For a Linear, ||(W_q - W) x||^2 averaged
    over tokens IS tr(E H E^T) / 2, so this is the same number without holding
    the activations.
  * No weight clipping search (the reference's `auto_clip`). Our codec already
    forces zero into every group's range and chooses codes against the stored
    fp16 scale; clipping is a candidate for a later experiment, not part of
    this one.
"""

from __future__ import annotations

import torch

from ...codecs import affine_int, affine_int_awq
from .gptqv2 import asymmetric_score

DEFAULT_GRID = 20
ABSMEAN_FLOOR = 1e-5      # a dead channel must not produce s = 0
# An AWQ candidate whose weight-space relative error exceeds this fraction of
# its width's validation ceiling is ineligible (see sequential.py). Read at
# call time, so tests can tighten it.
AWQ_GUARD_FRACTION = 0.9


def scales_for(absmean: torch.Tensor, alpha: float) -> torch.Tensor:
    """s(alpha), already rounded to exactly what the codec will store."""
    a = absmean.to(torch.float32).clamp(min=ABSMEAN_FLOOR)
    if alpha == 0.0:
        return torch.ones_like(a)
    s = a.pow(alpha)
    s = s / (s.max() * s.min()).sqrt()
    return affine_int_awq.as_stored(s)


@torch.no_grad()
def rtn_qdq(w: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """Round-to-nearest quantise then dequantise, bit-identical to
    `affine_int.encode_rtn` followed by decode but without the bit packing,
    which is lossless and, for 3/5/6/7 bits, a numpy loop on the CPU. The
    equivalence is a test (`test_awq.test_rtn_qdq_matches_codec`), not an
    assumption. `w` is [rows, cols]; runs on whatever device it is on."""
    cols = w.shape[-1]
    gs = affine_int.effective_group_size(cols, group_size)
    pad = (-cols) % gs
    x = w.to(torch.float32)
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    rows, padded = x.shape
    g = x.reshape(rows, padded // gs, gs)
    qmax = (1 << bits) - 1
    scale, zero = affine_int.group_params(g, bits)
    codes = torch.round(g / scale + zero).clamp(0, qmax)
    out = ((codes - zero) * scale).reshape(rows, padded)
    return out[:, :cols] if pad else out


@torch.no_grad()
def search(W: torch.Tensor, H: torch.Tensor, dXXT: torch.Tensor | None,
           absmean: torch.Tensor, bits: int, group_size: int,
           n_grid: int = DEFAULT_GRID) -> dict:
    """Grid-search alpha for one tensor. W is [out, in] float32 on the device
    of H. Returns {"alpha", "s", "score", "score_alpha0", "curve"}.

    alpha = 0 is always evaluated first, so the returned score is never worse
    than plain RTN's.
    """
    W = W.reshape(-1, W.shape[-1]).to(torch.float32)
    absmean = absmean.to(W.device)
    alphas = [i / (n_grid - 1) for i in range(n_grid)] if n_grid > 1 else [0.0]

    best = None
    curve = []
    for alpha in alphas:
        s = scales_for(absmean, alpha).to(W.device)
        Q = rtn_qdq(W * s, bits, group_size) / s
        score = asymmetric_score(W, Q, H, dXXT)
        curve.append((round(alpha, 4), score))
        if best is None or score < best[2]:
            best = (alpha, s, score)

    return {"alpha": best[0], "s": best[1], "score": best[2],
            "score_alpha0": curve[0][1], "curve": curve}


def transform(H: torch.Tensor, dXXT: torch.Tensor | None, s: torch.Tensor):
    """H and dXXT for the scaled weight W * diag(s).

    The scaled weight sees inputs x / s, so both second-moment matrices, which
    are indexed [input channel, input channel], pick up 1/s on each side:

        H'    = diag(1/s) H    diag(1/s)
        dXXT' = diag(1/s) dXXT diag(1/s)

    Under this change of variables the GPTQ and GPTQv2 objectives are unchanged
    - E' = E diag(s), so E' H' E'^T = E H E^T - which is why a score computed in
    either space is the same number. That identity is tested.
    """
    inv = (1.0 / s.to(torch.float32)).to(H.device)
    outer = inv[:, None] * inv[None, :]
    return H * outer, (dXXT * outer if dXXT is not None else None)
