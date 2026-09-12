"""GPTQ: error-compensated weight quantisation.

RTN rounds every weight independently and accepts whatever error results.
GPTQ instead quantises column by column and, after each column, pushes the
resulting error into the columns not yet quantised, weighted by the inverse
Hessian of the layer's input covariance. Columns that matter more to the
layer's output (large diagonal Hessian entries) get compensated harder.

    H = 2 * E[x x^T]   over calibration tokens, shape [in_features, in_features]

Two deliberate restrictions, both to keep the storage format identical to RTN:

  * NO activation reordering (act-order / desc_act). Reordering columns by
    Hessian magnitude changes which columns fall in which quantisation group,
    which requires shipping a permutation index (g_idx) alongside the weights.
    Our artifact format has no such field and `decompression/` would have to
    change. Since the whole restore path is already verified bit-for-bit, that
    is not a trade worth making for a few tenths of a point.

  * Group size must divide in_features exactly. Every language-model tensor in
    Qwen3.5-4B has in_features of 2560, 4096 or 9216, all divisible by 64, 128
    and 256, so this never binds in practice. The caller falls back to RTN if
    it ever does.

Output is the same storage dict RTN produces - packed uint8 codes, fp16 scales,
packed uint8 zeros - so `decompression/` is untouched.
"""

from __future__ import annotations

import torch

from .packing import pack_bits


class HessianAccumulator:
    """Accumulates H = 2 * E[x x^T] for one Linear over calibration batches.

    Memory is in_features^2 floats regardless of how many tokens are fed, so
    long calibration sequences cost time, not VRAM. The largest here is
    down_proj at 9216^2 * 4 bytes = 340 MiB.
    """

    def __init__(self, in_features: int, device="cuda"):
        self.in_features = in_features
        self.H = torch.zeros((in_features, in_features),
                             dtype=torch.float32, device=device)
        self.n = 0

    @torch.no_grad()
    def add(self, x: torch.Tensor) -> None:
        """`x` is the Linear's input, any shape ending in in_features."""
        x = x.reshape(-1, x.shape[-1]).to(self.H.device, torch.float32)
        if x.shape[0] == 0:
            return
        # Running mean: rescale the old sum, then add the new outer products.
        n_new = x.shape[0]
        self.H *= self.n / (self.n + n_new)
        self.n += n_new
        x = x * torch.sqrt(torch.tensor(2.0 / self.n, device=x.device))
        self.H += x.t() @ x

    def free(self) -> None:
        del self.H
        self.H = None


@torch.no_grad()
def _group_params(w: torch.Tensor, bits: int):
    """Per-row asymmetric scale and zero for one group of columns.

    Identical arithmetic to `quantize.rtn_quantize`, so a GPTQ tensor and an
    RTN tensor decode through exactly the same path.
    """
    qmax = (1 << bits) - 1
    lo = w.amin(dim=1, keepdim=True)
    hi = w.amax(dim=1, keepdim=True)
    scale = (hi - lo).clamp(min=1e-8) / qmax
    zero = torch.round(-lo / scale).clamp(0, qmax)
    return scale, zero


# Dampening has to scale with bit width, and the usual constant 0.01 is a trap
# below 4 bits. Measured on a correlated synthetic problem (output error,
# lower better):
#
#   bits  RTN       damp=0.01  damp=0.05  damp=0.1   damp=0.2
#   4     0.10089   0.07981    0.08376    0.08607    0.08840
#   3     0.21609   0.19187    0.18379    0.18572    0.19008
#   2     0.50421   0.62441    0.47578    0.45885    0.45311
#
# At int2 the textbook 0.01 DIVERGES: the compensation term err/d explodes
# when the quantisation grid is too coarse to absorb it, and GPTQ ends up 24%
# WORSE than plain RTN. Since the 20% target runs at int3, this is not
# academic.
_DEFAULT_PERCDAMP = {2: 0.2, 3: 0.05}


def default_percdamp(bits: int) -> float:
    return _DEFAULT_PERCDAMP.get(bits, 0.01)


@torch.no_grad()
def hessian_error(W_ref: torch.Tensor, W_q: torch.Tensor,
                  H: torch.Tensor) -> float:
    """trace(E H E^T) for E = W_q - W_ref: the error that reaches the next
    layer, weighted by how much the input covariance amplifies each channel.

    This is the quantity GPTQ claims to minimise, and unlike plain weight error
    it can be computed without any activations at hand - so it doubles as a
    cheap referee between GPTQ and RTN.
    """
    E = (W_q - W_ref).reshape(-1, W_ref.shape[-1]).to(torch.float32)
    H = H.to(torch.float32)
    return float(((E @ H) * E).sum().item())


@torch.no_grad()
def gptq_quantize(weight: torch.Tensor, H: torch.Tensor, bits: int,
                  group_size: int, percdamp: float | None = None,
                  blocksize: int = 128) -> dict:
    """Quantise `weight` [out, in] given Hessian `H` [in, in].

    `percdamp=None` picks the damping from `default_percdamp(bits)`.
    Returns the same storage dict as `rtn_quantize`.
    """
    if percdamp is None:
        percdamp = default_percdamp(bits)
    orig_shape = tuple(weight.shape)
    W = weight.reshape(-1, orig_shape[-1]).to(torch.float32).clone()
    rows, cols = W.shape
    gs = min(group_size, cols) if group_size > 0 else cols
    if cols % gs != 0:
        raise ValueError(
            f"GPTQ needs group_size to divide in_features exactly; "
            f"got in_features={cols}, group_size={gs}")

    H = H.to(torch.float32).clone()

    # Columns the calibration data never activated carry no information. Zero
    # the weights and make the Hessian non-singular there, or the Cholesky
    # below fails.
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    # Dampening. Without it H is routinely near-singular and the inverse
    # amplifies noise instead of compensating error.
    damp = percdamp * torch.mean(torch.diag(H))
    H[range(cols), range(cols)] += damp

    # Hinv as an upper-triangular Cholesky factor of H^-1.
    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
    except Exception as exc:  # noqa: BLE001 - degenerate H must not kill a run
        raise RuntimeError(f"Hessian factorisation failed: {exc}") from exc

    qmax = (1 << bits) - 1
    n_groups = cols // gs
    codes = torch.zeros((rows, cols), dtype=torch.uint8, device=W.device)
    scales = torch.zeros((rows, n_groups), dtype=torch.float32, device=W.device)
    zeros = torch.zeros((rows, n_groups), dtype=torch.float32, device=W.device)

    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(i2 - i1):
            col = i1 + i
            w = W1[:, i]
            d = Hinv1[i, i]

            if col % gs == 0:
                # Compute this group's scale from the CURRENT weights, which
                # already carry the compensation from earlier columns.
                g = col // gs
                s, z = _group_params(W[:, col:col + gs], bits)
                scales[:, g] = s.squeeze(1)
                zeros[:, g] = z.squeeze(1)

            g = col // gs
            s, z = scales[:, g], zeros[:, g]
            code = torch.round(w / s + z).clamp(0, qmax)
            codes[:, col] = code.to(torch.uint8)
            q = (code - z) * s                      # dequantised value

            err = (w - q) / d
            # Push this column's error into the columns still to come.
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err

        W[:, i1:i2] = W1
        if i2 < cols:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    return {
        "qweight": pack_bits(codes.reshape(-1).cpu(), bits),
        "scales": scales.to(torch.float16).cpu(),
        "zeros": pack_bits(zeros.to(torch.uint8).reshape(-1).cpu(), bits),
        "_shape": orig_shape,
        "_bits": bits,
        "_group_size": gs,
        "_pad": 0,
    }
