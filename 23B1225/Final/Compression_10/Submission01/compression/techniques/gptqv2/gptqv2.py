"""GPTQv2 kernel: GPTQ with asymmetric calibration.

GPTQ calibrates every layer against ITS OWN full-precision output. That is
optimal for one layer in isolation and wrong for a stack of them: by layer 20
the input the quantised model actually sees is not the input GPTQ assumed, and
nothing in the objective knows it. The error compounds, which is exactly the
regime a 32-layer model at int3 lives in.

GPTQv2 (GPTAQ, arXiv 2504.02692) matches the quantised layer's output to the
output of the ORIGINAL model instead. It needs one extra statistic: the
cross-covariance between the full-precision and quantised activation streams.

    H    = 2 E[x_q x_q^T]                 as in GPTQ
    dXXT = 2 E[(x_fp - x_q) x_q^T]        new
    P    = alpha * ((dXXT @ Hinv^T).triu(1)) @ Hinv

and the column update gains one term:

    W[:, i:] -= err (x) Hinv[i, i:]  -  w (x) P[i, i:]

`Hinv` is the upper Cholesky factor of H^-1, the same matrix GPTQ already
builds, so P costs two matmuls per tensor and nothing per column.

WHEN THE TWO STREAMS COINCIDE, dXXT IS ZERO, P IS ZERO, AND THIS IS GPTQ,
term for term. That is not a happy accident - it is the correctness test
(`test_gptqv2_reduces_to_gptq`), and it holds exactly at layer 0, where nothing
upstream has been quantised yet.

Derived from `gptqmodel/quantization/gptaq.py` (Apache-2.0, GPT-QModel 7.5.0),
itself adapted from the paper authors' implementation. Output goes through our
own `affine_int` codec, so a GPTQv2 tensor is stored and decoded exactly like an
RTN or GPTQ one - no new codec, no new stored bytes.

Deliberately NOT copied from the reference: activation reordering (act-order /
desc_act) would need a stored permutation index, i.e. a new codec, and costs
the Track 2 simplicity. Group size must divide in_features exactly; every
Qwen3.5-4B Linear has in_features 2560, 4096 or 9216, all divisible by 64 and
128, and the driver falls back to RTN if one ever does not.
"""

from __future__ import annotations

import torch

from ...codecs import affine_int, ternary

# The reference's own default (GPTAQConfig.alpha). It scales the whole
# asymmetry correction: 0 is plain GPTQ, 1 applies the closed form undamped.
DEFAULT_ALPHA = 0.25


class AsymmetricHessian:
    """Accumulates H and dXXT for one Linear over calibration batches.

    Memory is 2 x in_features^2 floats - twice GPTQ's, because dXXT is the same
    shape as H. The largest here is down_proj at 2 x 9216^2 x 4 bytes = 679 MiB.
    It also keeps sum |x| per input channel, which AWQ's scale search needs.

    `add` takes BOTH inputs the module sees for the same batch: the one from the
    quantised stream and the one from the untouched full-precision stream.
    """

    def __init__(self, in_features: int, device="cuda"):
        self.in_features = in_features
        self.H = torch.zeros((in_features, in_features), dtype=torch.float32, device=device)
        self.dXXT = torch.zeros_like(self.H)
        # Sum of |x| per input channel, for AWQ's activation-aware scales.
        # in_features floats - nothing next to H.
        self.abs_sum = torch.zeros(in_features, dtype=torch.float32, device=device)
        self.n = 0

    @torch.no_grad()
    def add(self, x_q: torch.Tensor, x_fp: torch.Tensor) -> None:
        x_q = x_q.reshape(-1, x_q.shape[-1]).to(self.H.device, torch.float32)
        x_fp = x_fp.reshape(-1, x_fp.shape[-1]).to(self.H.device, torch.float32)
        if x_q.shape != x_fp.shape:
            raise ValueError(f"stream shapes differ: quantised {tuple(x_q.shape)}, "
                             f"full precision {tuple(x_fp.shape)}")
        if x_q.shape[0] == 0:
            return

        n_new = x_q.shape[0]
        self.abs_sum += x_q.abs().sum(dim=0)     # before the sqrt(2/n) scaling below
        self.H *= self.n / (self.n + n_new)
        self.dXXT *= self.n / (self.n + n_new)
        self.n += n_new

        c = torch.sqrt(torch.tensor(2.0 / self.n, device=x_q.device))
        x_q = x_q * c
        x_fp = x_fp * c
        self.H += x_q.t() @ x_q
        self.dXXT += (x_fp - x_q).t() @ x_q

    @property
    def absmean(self) -> torch.Tensor:
        """Mean |x| per input channel over every token seen, on the quantised
        stream - the inputs the quantised weight will actually multiply."""
        return self.abs_sum / max(self.n, 1)

    def free(self) -> None:
        self.H = None
        self.dXXT = None
        self.abs_sum = None


# Dampening has to scale with bit width; the usual constant 0.01 is a trap
# below 4 bits. Measured on a correlated synthetic problem (output error):
#
#   bits  RTN       damp=0.01  damp=0.05  damp=0.1   damp=0.2
#   4     0.10089   0.07981    0.08376    0.08607    0.08840
#   3     0.21609   0.19187    0.18379    0.18572    0.19008
#   2     0.50421   0.62441    0.47578    0.45885    0.45311
#
# At int2 the textbook 0.01 DIVERGES and ends up 24% worse than plain RTN.
# Copied from the gptq technique; the asymmetry term does not change this.
_DEFAULT_PERCDAMP = {2: 0.2, 3: 0.05}


def default_percdamp(bits: int) -> float:
    return _DEFAULT_PERCDAMP.get(bits, 0.01)


@torch.no_grad()
def hessian_error(W_ref: torch.Tensor, W_q: torch.Tensor, H: torch.Tensor) -> float:
    """trace(E H E^T) for E = W_q - W_ref: the error that reaches the next
    layer, weighted by how much the input covariance amplifies each channel.

    This is GPTQ's objective. Do NOT use it to judge GPTQv2 - see
    `asymmetric_score`, and the warning there.
    """
    E = (W_q - W_ref).reshape(-1, W_ref.shape[-1]).to(torch.float32)
    return float(((E @ H.to(torch.float32)) * E).sum().item())


@torch.no_grad()
def asymmetric_score(W_ref: torch.Tensor, W_q: torch.Tensor, H: torch.Tensor,
                     dXXT: torch.Tensor | None) -> float:
    """GPTQv2's objective: how far the quantised layer's output lands from the
    ORIGINAL model's output, rather than from its own full-precision output.

    THIS MATTERS. Judging GPTQv2 by `hessian_error` is judging it by GPTQ's
    objective, which it deliberately does not optimise, and it loses - measured
    on synthetic data with a systematic upstream distortion, GPTQv2 scores up
    to 2.04x WORSE on hessian_error while being 0.71x BETTER on the error that
    actually matters. A referee using the wrong metric would reject every
    GPTQv2 tensor and silently hand back GPTQ.

    Derivation. With E = W_q - W_ref and d = x_q - x_fp,

        ||W_q x_q - W_ref x_fp||^2 = ||E x_q + W_ref d||^2
          = tr(E S_qq E^T) + 2 tr(E E[x_q d^T] W_ref^T) + tr(W_ref S_dd W_ref^T)

    With H = 2 E[x_q x_q^T] and dXXT = 2 E[(x_fp - x_q) x_q^T] = -2 E[d x_q^T],
    so E[x_q d^T] = -dXXT^T / 2, twice the objective is

        tr(E H E^T) - 2 tr(E dXXT^T W_ref^T)   + tr(W_ref S_dd W_ref^T)

    The last term does not depend on W_q at all. We drop it rather than
    accumulate a third [in, in] matrix (340 MiB for down_proj), which means:

        LOWER IS BETTER, DIFFERENCES ARE MEANINGFUL, THE ABSOLUTE VALUE IS NOT.

    It can and does go negative. That is the dropped constant, not a bug. Every
    candidate for one tensor shares the same constant, so ranking RTN against
    GPTQ against GPTQv2 with this is valid - which is all the referee needs.

    With `dXXT=None` this is exactly `hessian_error`.
    """
    W_ref32 = W_ref.reshape(-1, W_ref.shape[-1]).to(torch.float32)
    E = W_q.reshape(-1, W_ref.shape[-1]).to(torch.float32) - W_ref32
    sym = ((E @ H.to(torch.float32)) * E).sum()
    if dXXT is None:
        return float(sym.item())
    cross = ((E @ dXXT.to(torch.float32).t()) * W_ref32).sum()
    return float((sym - 2.0 * cross).item())


@torch.no_grad()
def _hessian_inverse(H: torch.Tensor, cols: int, percdamp: float) -> torch.Tensor:
    """Upper Cholesky factor of H^-1, damped. Same construction the reference
    uses, so P below means what it means there."""
    damp = percdamp * torch.mean(torch.diag(H))
    H[range(cols), range(cols)] += damp
    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        return torch.linalg.cholesky(Hinv, upper=True)
    except Exception as exc:  # noqa: BLE001 - a degenerate H must not kill a run
        raise RuntimeError(f"Hessian factorisation failed: {exc}") from exc


@torch.no_grad()
def gptqv2_quantize(weight: torch.Tensor, H: torch.Tensor, dXXT: torch.Tensor | None,
                    bits: int, group_size: int, alpha: float = DEFAULT_ALPHA,
                    percdamp: float | None = None, blocksize: int = 128,
                    grid: str = "affine") -> tuple[dict, dict]:
    """Quantise `weight` [out, in] given H [in, in] and dXXT [in, in].

    `dXXT=None` (or alpha=0) is exactly GPTQ - the asymmetry term vanishes and
    every remaining line is the GPTQ update. Returns (tensors, params) for the
    `affine_int` codec, or with grid="ternary" for the `ternary` codec: each
    group's TWN scale is taken from the CURRENT (error-updated) weights when
    the group starts - exactly as the affine grid takes its range - and every
    column goes to the nearest of {-s, 0, +s}. `bits` is ignored there; the
    damping is the 2-bit one (0.01 diverges at 2 bits, see above).
    """
    if grid not in ("affine", "ternary"):
        raise ValueError(f"grid must be 'affine' or 'ternary', got {grid!r}")
    if percdamp is None:
        percdamp = default_percdamp(2 if grid == "ternary" else bits)
    orig_shape = list(weight.shape)
    W = weight.reshape(-1, orig_shape[-1]).to(torch.float32).clone()
    rows, cols = W.shape
    gs = affine_int.effective_group_size(cols, group_size)
    if cols % gs != 0:
        raise ValueError(f"GPTQv2 needs group_size to divide in_features exactly; "
                         f"got in_features={cols}, group_size={gs}")

    H = H.to(device=W.device, dtype=torch.float32).clone()
    use_asym = dXXT is not None and alpha != 0.0
    D = dXXT.to(device=W.device, dtype=torch.float32).clone() if use_asym else None

    # Columns the calibration never activated carry no information. Zero the
    # weights and make the Hessian non-singular there, or the Cholesky fails.
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    if use_asym:
        D[:, dead] = 0.0

    Hinv = _hessian_inverse(H, cols, percdamp)

    # The asymmetry correction. Strictly upper triangular, so it only ever
    # pushes into columns not yet quantised - same causality as GPTQ's own
    # error feedback.
    P = alpha * ((D @ Hinv.t()).triu(diagonal=1)) @ Hinv if use_asym else None
    del D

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
        P1 = P[i1:i2, i1:i2] if use_asym else None

        for i in range(i2 - i1):
            col = i1 + i
            g = col // gs
            if col % gs == 0:
                # Scale from W, as in the reference implementation.
                if grid == "ternary":
                    # The group's current values: the rest of this block lives
                    # in W1 (updated in place), anything past the block in W.
                    in_block = i2 - col
                    cur = (W1[:, i:i + gs] if in_block >= gs else
                           torch.cat([W1[:, i:], W[:, i2:col + gs]], dim=1))
                    scales[:, g] = ternary.group_scale(cur).squeeze(1)
                else:
                    s, z = affine_int.group_params(W[:, col:col + gs], bits)
                    scales[:, g] = s.squeeze(1)
                    zeros[:, g] = z.squeeze(1)

            w = W1[:, i]
            d = Hinv1[i, i]
            if grid == "ternary":
                t = torch.round(w / scales[:, g]).clamp(-1, 1)
                codes[:, col] = t + 1
                q = t * scales[:, g]
            else:
                code = torch.round(w / scales[:, g] + zeros[:, g]).clamp(0, qmax)
                codes[:, col] = code
                q = (code - zeros[:, g]) * scales[:, g]

            err = (w - q) / d
            update = err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            if use_asym:
                update = update - w.unsqueeze(1) @ P1[i, i:].unsqueeze(0)
            W1[:, i:] -= update
            Err1[:, i] = err

        W[:, i1:i2] = W1
        if i2 < cols:
            tail = Err1 @ Hinv[i1:i2, i2:]
            if use_asym:
                tail = tail - W1 @ P[i1:i2, i2:]
            W[:, i2:] -= tail

    if grid == "ternary":
        return ternary.encode_codes(codes, scales, shape=orig_shape, group_size=gs, pad=0)
    return affine_int.encode_codes(codes, scales, zeros, shape=orig_shape, bits=bits,
                                   group_size=gs, pad=0)


# ECSQ (codecs/rot_ecsq.py): E3 used percdamp 0.05 for every code it compared.
ECSQ_PERCDAMP = 0.05


@torch.no_grad()
def gptqv2_ecsq(Wr: torch.Tensor, Hr: torch.Tensor, Dr: torch.Tensor | None, mult: float,
                alpha: float = DEFAULT_ALPHA, percdamp: float = ECSQ_PERCDAMP,
                blocksize: int = 128, max_code: int = 127, lam: float = 0.0,
                rate: dict | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """GPTQv2 with the rot_ecsq grid, on an ALREADY ROTATED weight and Hessians
    (Wr = W Q^T, Hr = Q H Q^T, Dr = Q dXXT Q^T; see rot_ecsq.Rotation).

    One uniform step per row, mult x std(row) rounded to fp16, taken once from
    the weight before any error feedback (as in tools/rd_codes.ECSQ); codes are
    round(w / step) clamped to +/- max_code - the clamp is inside the loop, so the
    feedback sees it. With `rate` ({code: bits}, e.g. -log2 p from a first pass)
    and lam > 0 each weight takes floor or ceil minimising
        (x - c)^2 + lam * bits(c),    x = w / step,
    which is rd_codes' rate-aware cost with the common factor step^2 / U_ii^2
    divided out. Same column loop, damping, dead-column handling and asymmetry
    term P as `gptqv2_quantize`; Dr=None (or alpha=0) is plain GPTQ.

    Returns (codes [rows, cols] float, steps [rows, 1] float32).
    """
    from ...codecs import rot_ecsq

    W = Wr.to(torch.float32).clone()
    rows, cols = W.shape
    H = Hr.to(device=W.device, dtype=torch.float32).clone()
    use_asym = Dr is not None and alpha != 0.0
    D = Dr.to(device=W.device, dtype=torch.float32).clone() if use_asym else None

    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0
    if use_asym:
        D[:, dead] = 0.0
    steps = rot_ecsq.steps_for(W, mult)                       # [rows, 1]
    step = steps[:, 0]

    Hinv = _hessian_inverse(H, cols, percdamp)
    P = alpha * ((D @ Hinv.t()).triu(diagonal=1)) @ Hinv if use_asym else None
    del D

    tab = None
    if lam > 0 and rate:
        lo_c, hi_c = min(rate), max(rate)
        worst = max(rate.values()) + 2.0
        tab = torch.full((hi_c - lo_c + 1,), worst, device=W.device)
        for k, v in rate.items():
            tab[k - lo_c] = v

        def bits_of(c):
            i = (c - lo_c).long()
            ok = (i >= 0) & (i < tab.numel())
            return torch.where(ok, tab[i.clamp(0, tab.numel() - 1)], torch.full_like(c, worst))

    codes = torch.zeros((rows, cols), dtype=torch.float32, device=W.device)
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        P1 = P[i1:i2, i1:i2] if use_asym else None

        for i in range(i2 - i1):
            w = W1[:, i]
            x = w / step
            if tab is None:
                c = torch.round(x)
            else:
                c0 = torch.floor(x)
                c1 = c0 + 1
                cost0 = (x - c0) ** 2 + lam * bits_of(c0)
                cost1 = (x - c1) ** 2 + lam * bits_of(c1)
                c = torch.where(cost1 < cost0, c1, c0)
            c = c.clamp(-max_code, max_code)
            codes[:, i1 + i] = c
            q = c * step
            err = (w - q) / Hinv1[i, i]
            update = err.unsqueeze(1) @ Hinv1[i, i:].unsqueeze(0)
            if use_asym:
                update = update - w.unsqueeze(1) @ P1[i, i:].unsqueeze(0)
            W1[:, i:] -= update
            Err1[:, i] = err

        W[:, i1:i2] = W1
        if i2 < cols:
            tail = Err1 @ Hinv[i1:i2, i2:]
            if use_asym:
                tail = tail - W1 @ P[i1:i2, i2:]
            W[:, i2:] -= tail
    return codes, steps
