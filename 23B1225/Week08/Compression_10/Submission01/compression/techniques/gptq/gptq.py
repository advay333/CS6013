"""GPTQ kernel: error-compensated quantisation of one Linear.

RTN rounds every weight independently and accepts whatever error results.
GPTQ quantises column by column and, after each column, pushes the resulting
error into the columns not yet quantised, weighted by the inverse Hessian of
the layer's input covariance:

    H = 2 * E[x x^T]   over calibration tokens, shape [in_features, in_features]

Output goes through the `affine_int` codec, so a GPTQ tensor is stored and
decoded exactly like an RTN one. Group scales and zero points come from the
codec's `group_params`, which includes zero in every range and chooses codes
against the fp16 scale that will actually be stored.

Two deliberate restrictions, both to stay inside the `affine_int` layout:
  * No activation reordering (act-order): it would need a stored permutation
    index, i.e. a new codec.
  * Group size must divide in_features exactly. Every Qwen3.5-4B Linear has
    in_features 2560, 4096 or 9216, all divisible by 64 and 128. The driver
    falls back to RTN for a tensor if it ever does not.
"""

from __future__ import annotations

import torch

from ...codecs import affine_int


class HessianAccumulator:
    """Accumulates H = 2 * E[x x^T] for one Linear over calibration batches.

    Memory is in_features^2 floats however many tokens are fed. The largest
    here is down_proj at 9216^2 * 4 bytes = 340 MiB.
    """

    def __init__(self, in_features: int, device="cuda"):
        self.in_features = in_features
        self.H = torch.zeros((in_features, in_features), dtype=torch.float32, device=device)
        self.n = 0

    @torch.no_grad()
    def add(self, x: torch.Tensor) -> None:
        """`x` is the Linear's input, any shape ending in in_features."""
        x = x.reshape(-1, x.shape[-1]).to(self.H.device, torch.float32)
        if x.shape[0] == 0:
            return
        n_new = x.shape[0]
        self.H *= self.n / (self.n + n_new)
        self.n += n_new
        x = x * torch.sqrt(torch.tensor(2.0 / self.n, device=x.device))
        self.H += x.t() @ x

    def free(self) -> None:
        self.H = None


# Dampening has to scale with bit width; the usual constant 0.01 is a trap
# below 4 bits. Measured on a correlated synthetic problem (output error):
#
#   bits  RTN       damp=0.01  damp=0.05  damp=0.1   damp=0.2
#   4     0.10089   0.07981    0.08376    0.08607    0.08840
#   3     0.21609   0.19187    0.18379    0.18572    0.19008
#   2     0.50421   0.62441    0.47578    0.45885    0.45311
#
# At int2 the textbook 0.01 DIVERGES and ends up 24% worse than plain RTN.
_DEFAULT_PERCDAMP = {2: 0.2, 3: 0.05}


def default_percdamp(bits: int) -> float:
    return _DEFAULT_PERCDAMP.get(bits, 0.01)


@torch.no_grad()
def hessian_error(W_ref: torch.Tensor, W_q: torch.Tensor, H: torch.Tensor) -> float:
    """trace(E H E^T) for E = W_q - W_ref: the error that reaches the next
    layer, weighted by how much the input covariance amplifies each channel."""
    E = (W_q - W_ref).reshape(-1, W_ref.shape[-1]).to(torch.float32)
    return float(((E @ H.to(torch.float32)) * E).sum().item())


@torch.no_grad()
def gptq_quantize(weight: torch.Tensor, H: torch.Tensor, bits: int, group_size: int,
                  percdamp: float | None = None, blocksize: int = 128) -> tuple[dict, dict]:
    """Quantise `weight` [out, in] given Hessian `H` [in, in].

    Returns (tensors, params) for the `affine_int` codec.
    """
    if percdamp is None:
        percdamp = default_percdamp(bits)
    orig_shape = list(weight.shape)
    W = weight.reshape(-1, orig_shape[-1]).to(torch.float32).clone()
    rows, cols = W.shape
    gs = affine_int.effective_group_size(cols, group_size)
    if cols % gs != 0:
        raise ValueError(f"GPTQ needs group_size to divide in_features exactly; "
                         f"got in_features={cols}, group_size={gs}")

    H = H.to(device=W.device, dtype=torch.float32).clone()

    # Columns the calibration never activated carry no information. Zero the
    # weights and make the Hessian non-singular there, or the Cholesky fails.
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    damp = percdamp * torch.mean(torch.diag(H))
    H[range(cols), range(cols)] += damp

    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
    except Exception as exc:  # noqa: BLE001 - a degenerate H must not kill a run
        raise RuntimeError(f"Hessian factorisation failed: {exc}") from exc

    qmax = (1 << bits) - 1
    n_groups = cols // gs
    codes = torch.zeros((rows, cols), dtype=torch.float32, device=W.device)
    scales = torch.zeros((rows, n_groups), dtype=torch.float32, device=W.device)
    zeros = torch.zeros((rows, n_groups), dtype=torch.float32, device=W.device)

    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for i in range(i2 - i1):
            col = i1 + i
            g = col // gs
            if col % gs == 0:
                # Scale from W, as in the reference GPTQ implementation.
                s, z = affine_int.group_params(W[:, col:col + gs], bits)
                scales[:, g] = s.squeeze(1)
                zeros[:, g] = z.squeeze(1)

            w = W1[:, i]
            d = Hinv1[i, i]
            code = torch.round(w / scales[:, g] + zeros[:, g]).clamp(0, qmax)
            codes[:, col] = code
            q = (code - zeros[:, g]) * scales[:, g]

            err = (w - q) / d
            W1[:, i:] -= err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err

        W[:, i1:i2] = W1
        if i2 < cols:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    return affine_int.encode_codes(codes, scales, zeros, shape=orig_shape, bits=bits,
                                   group_size=gs, pad=0)
