#!/usr/bin/env python3
"""Weight codes for the E3 rate-distortion study, all driven by one GPTQ loop.

FINAL_PLAN.md E3. Every code here quantises a weight W [out, in] given the input
second moment H = sum x x^T [in, in], with GPTQ error feedback, and reports

  * distortion  tr(E H E^T) / tr(W H W^T), E = Q - W   (relative output error)
  * rate        bits per weight, fixed-length AND entropy-coded, with every side
                bit counted (scales, zero points, codebooks, per-row steps)

so codes can be compared at equal rate. Nothing here is a codec: it measures
which codec is worth building.

The feedback driver generalises GPTQ to quantising d columns at once (vector
quantisation). With U the upper Cholesky factor of H^-1 (H^-1 = U^T U), the
trailing block of U is the factor of the reduced inverse after earlier columns
are fixed (the GPTQ lemma), so for the next d columns S and the rest R:

  loss increase   ||E_S U_SS^-1||^2              (E_S = W_S - Q_S, rows x d)
  optimal update  W_R -= E_S U_SS^-1 U_SR

d = 1 is exactly GPTQ (err = e / U_ii). The increases sum to the final
tr(E H_damped E^T) for ANY choice of Q - a test checks this identity. A vector
code chooses its codeword in the transformed space (w - c) M, M = U_SS^-1, which
is the exact OBS metric, not a diagonal approximation.

Codes:
  Affine     uniform asymmetric grid per group (our shipped int-b, g128)
  NF         fixed Gaussian-quantile levels x per-group absmax (NF-style)
  LloydRow   per-row Lloyd-Max levels (2^b fp16 per row), H-diagonal weighted
  ECSQ       per-row step, unbounded integer codes, entropy coded; optional
             rate-aware rounding (cost = error + lambda x code length)
  VQ         k-means codebook(s) over d consecutive columns, per-group RMS
             scale; two codebooks = residual VQ
  + rotate() a random block-Hadamard rotation of the input axis (QuIP#-style
             incoherence); W' = W Q^T, H' = Q H Q^T, so the loss is unchanged
             and decompression would un-rotate for free.
"""

from __future__ import annotations

import math

import torch

SCALE_FLOOR = 1e-8


# ------------------------------------------------------------------ helpers
def fp16(x: torch.Tensor) -> torch.Tensor:
    """Round to exactly what an fp16 side value would store."""
    return x.to(torch.float16).to(torch.float32)


def entropy_bits(codes: torch.Tensor) -> float:
    """Empirical entropy (bits per symbol) of an integer tensor: what a static
    per-tensor rANS table approaches."""
    _, counts = torch.unique(codes.reshape(-1), return_counts=True)
    p = counts.double() / counts.sum()
    return float(-(p * p.log2()).sum())


def hessian_factor(H: torch.Tensor, percdamp: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(U upper Cholesky of (H + damp)^-1, the damped H, dead-column mask)."""
    H = H.to(torch.float64).clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    n = H.shape[0]
    H[range(n), range(n)] += percdamp * torch.mean(torch.diag(H))
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(Hinv, upper=True)
    return U.to(torch.float32), H.to(torch.float32), dead


def rel_error(W: torch.Tensor, Q: torch.Tensor, H: torch.Tensor) -> float:
    E = (Q - W).to(torch.float64)
    Hd = H.to(torch.float64)
    num = ((E @ Hd) * E).sum()
    den = ((W.to(torch.float64) @ Hd) * W.to(torch.float64)).sum()
    return float(num / den)


# ------------------------------------------------------------------ rotation
def hadamard(n: int, device=None) -> torch.Tensor:
    h = torch.ones(1, 1, device=device)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def hadamard_block(n: int, cap: int = 1024) -> int:
    """Largest power of two dividing n, at most cap."""
    b = 1
    while n % (2 * b) == 0 and 2 * b <= cap:
        b *= 2
    return b


class Rotation:
    """Q = blockdiag(Hadamard_b) . diag(signs). Orthogonal; applied on the last axis."""

    def __init__(self, n: int, seed: int = 0, cap: int = 1024, device=None):
        g = torch.Generator().manual_seed(seed)
        self.signs = (torch.randint(0, 2, (n,), generator=g) * 2 - 1).float().to(device)
        self.b = hadamard_block(n, cap)
        self.Hb = hadamard(self.b, device)
        self.n = n

    def right(self, X: torch.Tensor) -> torch.Tensor:
        """X Q^T (rotate the last axis)."""
        X = X * self.signs
        sh = X.shape
        return (X.reshape(*sh[:-1], self.n // self.b, self.b) @ self.Hb.T).reshape(sh)

    def apply(self, W: torch.Tensor, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """W' = W Q^T, H' = Q H Q^T."""
        return self.right(W), self.right(self.right(H).T)


# ------------------------------------------------------------------ k-means
@torch.no_grad()
def kmeans(X: torch.Tensor, K: int, iters: int = 20, seed: int = 0,
           max_points: int = 1 << 18, chunk: int = 1 << 15) -> torch.Tensor:
    """Plain Lloyd k-means on rows of X [N, d]; returns centroids [K, d]."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    if X.shape[0] > max_points:
        X = X[torch.randperm(X.shape[0], generator=g)[:max_points].to(X.device)]
    X = X.float()
    K = min(K, X.shape[0])
    C = X[torch.randperm(X.shape[0], generator=g)[:K].to(X.device)].clone()
    for _ in range(iters):
        idx = nearest(X, C, chunk)
        S = torch.zeros_like(C).index_add_(0, idx, X)
        n = torch.zeros(K, device=X.device).index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
        empty = n == 0
        C = torch.where(empty[:, None], C, S / n.clamp(min=1)[:, None])
        if empty.any():                              # reseed empty clusters
            C[empty] = X[torch.randint(0, X.shape[0], (int(empty.sum()),), generator=g).to(X.device)]
    return C


def nearest(X: torch.Tensor, C: torch.Tensor, chunk: int = 1 << 15) -> torch.Tensor:
    out = torch.empty(X.shape[0], dtype=torch.long, device=X.device)
    c2 = (C * C).sum(1)
    for s in range(0, X.shape[0], chunk):
        x = X[s:s + chunk]
        out[s:s + chunk] = (c2[None, :] - 2 * x @ C.T).argmin(1)
    return out


# ------------------------------------------------------------------ quantisers
class Quantiser:
    """Interface for the driver. d columns per step; group-wise state is set by
    group_start() at every multiple of `group` columns."""

    d = 1
    group = 0                       # 0: no per-group state

    def prepare(self, W: torch.Tensor, H: torch.Tensor) -> None:
        pass

    def group_start(self, Wg: torch.Tensor) -> None:
        pass

    def quant(self, Wd: torch.Tensor, M: torch.Tensor, Uii: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Wd [rows, d] current values; M = U_SS^-1 [d, d]. -> (Q [rows, d], codes)."""
        raise NotImplementedError

    def side_bits(self, rows: int, cols: int) -> float:
        return 0.0

    def fixed_bits(self) -> float:
        """Bits per code symbol at fixed length (one symbol per d weights)."""
        raise NotImplementedError


class Affine(Quantiser):
    def __init__(self, bits: int, group: int = 128):
        self.bits, self.group, self.qmax = bits, group, (1 << bits) - 1

    def group_start(self, Wg):
        lo = Wg.amin(-1, keepdim=True).clamp(max=0.0)
        hi = Wg.amax(-1, keepdim=True).clamp(min=0.0)
        self.s = fp16(((hi - lo) / self.qmax).clamp(min=SCALE_FLOOR))
        self.z = torch.round(-lo / self.s).clamp(0, self.qmax)

    def quant(self, Wd, M, Uii):
        c = torch.round(Wd / self.s + self.z).clamp(0, self.qmax)
        return (c - self.z) * self.s, c

    def side_bits(self, rows, cols):
        return rows * math.ceil(cols / self.group) * (16 + self.bits)

    def fixed_bits(self):
        return self.bits


def nf_levels(bits: int, offset: float = 0.9677) -> torch.Tensor:
    """NF-style levels in [-1, 1] (QLoRA's construction): Gaussian quantiles,
    2^(b-1) - 1 negative, an exact zero, 2^(b-1) positive."""
    n = 1 << bits
    icdf = torch.distributions.Normal(0.0, 1.0).icdf
    pos = icdf(torch.linspace(0.5, offset, n // 2 + 1)[1:])
    neg = icdf(torch.linspace(0.5, offset, n // 2)[1:])
    return torch.sort(torch.cat([-neg / neg.max(), torch.zeros(1), pos / pos.max()])).values


class NF(Quantiser):
    def __init__(self, bits: int, group: int = 128):
        self.bits, self.group = bits, group
        self.levels = nf_levels(bits)

    def prepare(self, W, H):
        self.levels = self.levels.to(W.device)

    def group_start(self, Wg):
        self.s = fp16(Wg.abs().amax(-1, keepdim=True).clamp(min=SCALE_FLOOR))

    def quant(self, Wd, M, Uii):
        x = Wd / self.s
        c = (x[:, :, None] - self.levels).abs().argmin(-1)
        return self.levels[c] * self.s, c

    def side_bits(self, rows, cols):
        return rows * math.ceil(cols / self.group) * 16

    def fixed_bits(self):
        return self.bits


class LloydRow(Quantiser):
    """2^b levels per output row, fitted by H-diagonal-weighted 1-D Lloyd-Max."""

    def __init__(self, bits: int, iters: int = 25):
        self.bits, self.iters = bits, iters

    def prepare(self, W, H):
        K = 1 << self.bits
        w = torch.diag(H).clamp(min=0) + 1e-12                    # [cols]
        q = torch.linspace(0.5 / K, 1 - 0.5 / K, K, device=W.device)
        L = torch.quantile(W, q, dim=1).T.contiguous()            # [rows, K]
        for _ in range(self.iters):
            idx = (W[:, :, None] - L[:, None, :]).abs().argmin(-1)   # [rows, cols]
            oh = torch.nn.functional.one_hot(idx, K).float() * w[None, :, None]
            num = (oh * W[:, :, None]).sum(1)
            den = oh.sum(1)
            L = torch.where(den > 0, num / den.clamp(min=1e-12), L)
        self.L = fp16(L)

    def quant(self, Wd, M, Uii):
        c = (Wd[:, :, None] - self.L[:, None, :]).abs().argmin(-1)   # [rows, d]
        return torch.gather(self.L, 1, c), c

    def side_bits(self, rows, cols):
        return rows * (1 << self.bits) * 16

    def fixed_bits(self):
        return self.bits


class ECSQ(Quantiser):
    """Uniform per-row step alpha x std(row), unbounded integer codes (entropy
    coded). With `rate` (a {code: bits} table from a previous pass) and lam > 0,
    each weight picks floor or ceil minimising err^2 / U_ii^2 + lam_r x bits,
    lam_r = lam x (step_r / U_ii)^2 (scale-free)."""

    def __init__(self, alpha: float, lam: float = 0.0, rate: dict | None = None):
        self.alpha, self.lam, self.rate = alpha, lam, rate

    def prepare(self, W, H):
        self.step = fp16((self.alpha * W.std(1, keepdim=True)).clamp(min=SCALE_FLOOR))
        if self.rate:
            lo, hi = min(self.rate), max(self.rate)
            worst = max(self.rate.values()) + 2.0
            tab = torch.full((hi - lo + 1,), worst, device=W.device)
            for k, v in self.rate.items():
                tab[k - lo] = v
            self.tab, self.lo, self.worst = tab, lo, worst

    def bits_of(self, c):
        i = (c - self.lo).long()
        ok = (i >= 0) & (i < self.tab.numel())
        return torch.where(ok, self.tab[i.clamp(0, self.tab.numel() - 1)],
                           torch.full_like(c, self.worst))

    def quant(self, Wd, M, Uii):
        x = Wd / self.step
        if not (self.lam > 0 and self.rate):
            c = torch.round(x)
            return c * self.step, c
        c0 = torch.floor(x)
        c1 = c0 + 1
        u2 = (Uii ** 2)
        cost0 = ((x - c0) * self.step) ** 2 / u2 + self.lam * (self.step ** 2 / u2) * self.bits_of(c0)
        cost1 = ((x - c1) * self.step) ** 2 / u2 + self.lam * (self.step ** 2 / u2) * self.bits_of(c1)
        c = torch.where(cost1 < cost0, c1, c0)
        return c * self.step, c

    def side_bits(self, rows, cols):
        return rows * 16

    def fixed_bits(self):
        return float("nan")                          # unbounded codes: entropy only


class VQ(Quantiser):
    """k-means codebook(s) over d consecutive columns, per-row-per-group RMS
    scale (fp16). Several codebooks = residual VQ (greedy stage by stage)."""

    def __init__(self, d: int, Ks: tuple[int, ...], group: int = 128, iters: int = 20, seed: int = 0):
        self.d, self.Ks, self.group, self.iters, self.seed = d, tuple(Ks), group, iters, seed

    def _scales(self, W):
        rows, cols = W.shape
        g = W.reshape(rows, cols // self.group, self.group)
        return fp16(g.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=SCALE_FLOOR))

    def prepare(self, W, H):
        rows, cols = W.shape
        assert cols % self.group == 0 and self.group % self.d == 0
        s = self._scales(W)
        X = (W.reshape(rows, cols // self.group, self.group) / s).reshape(-1, self.d)
        self.C = []
        for j, K in enumerate(self.Ks):
            C = fp16(kmeans(X, K, self.iters, self.seed + j))
            self.C.append(C)
            X = X - C[nearest(X, C)]

    def group_start(self, Wg):
        self.s = fp16(Wg.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=SCALE_FLOOR))

    def quant(self, Wd, M, Uii):
        t = (Wd / self.s) @ M                              # transformed target
        Q = torch.zeros_like(Wd)
        codes = []
        for C in self.C:
            CM = C @ M
            idx = nearest(t, CM)
            t = t - CM[idx]
            Q = Q + C[idx]
            codes.append(idx)
        return Q * self.s, torch.stack(codes, 1)

    def side_bits(self, rows, cols):
        return rows * (cols // self.group) * 16 + sum(K * self.d * 16 for K in self.Ks)

    def fixed_bits(self):
        return sum(math.log2(K) for K in self.Ks)


# ------------------------------------------------------------------ driver
@torch.no_grad()
def quantize(W: torch.Tensor, H: torch.Tensor, qz: Quantiser, percdamp: float = 0.05,
             feedback: bool = True, blocksize: int = 128) -> dict:
    """GPTQ-style quantisation of W [rows, cols] with quantiser qz.

    Returns Q, the codes, the summed loss increases (== tr(E H_damped E^T)),
    and the rate. feedback=False is round-to-nearest with the same quantiser."""
    W = W.to(torch.float32).clone()
    rows, cols = W.shape
    d, gs = qz.d, qz.group
    if gs:
        assert cols % gs == 0 and blocksize % gs == 0, (cols, gs, blocksize)
    assert blocksize % d == 0 and cols % d == 0
    if feedback:
        U, Hd, dead = hessian_factor(H, percdamp)
    else:
        U = torch.eye(cols, device=W.device)
        Hd, dead = H.float(), torch.zeros(cols, dtype=torch.bool, device=W.device)
    U = U.to(W.device)
    W[:, dead.to(W.device)] = 0.0
    qz.prepare(W, H.to(W.device).float())

    codes, loss = [], 0.0
    for i1 in range(0, cols, blocksize):
        i2 = min(i1 + blocksize, cols)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(0, i2 - i1, d):
            col = i1 + i
            if gs and col % gs == 0:
                qz.group_start(W1[:, i:i + gs])
            Uss = U1[i:i + d, i:i + d]
            M = torch.linalg.inv(Uss) if d > 1 else 1.0 / Uss
            Wd = W1[:, i:i + d]
            Q, c = qz.quant(Wd, M, torch.diagonal(Uss)[None, :])
            Err = (Wd - Q) @ M
            if i + d < i2 - i1:
                W1[:, i + d:] -= Err @ U1[i:i + d, i + d:]
            W1[:, i:i + d] = Q
            Err1[:, i:i + d] = Err
            loss += float((Err.double() ** 2).sum())
            codes.append(c.reshape(rows, -1))
        W[:, i1:i2] = W1
        if i2 < cols:
            W[:, i2:] -= Err1 @ U[i1:i2, i2:]
    C = torch.cat(codes, 1)
    n = rows * cols
    side = qz.side_bits(rows, cols)
    if isinstance(qz, VQ):
        ent = sum(entropy_bits(C[:, j::len(qz.Ks)]) for j in range(len(qz.Ks)))
        ent_bpw = ent / d + side / n
        fixed_bpw = qz.fixed_bits() / d + side / n
    else:
        ent_bpw = entropy_bits(C) + side / n          # one code per weight
        fixed_bpw = qz.fixed_bits() + side / n
    return {"Q": W, "codes": C, "loss_damped": loss, "bpw_fixed": fixed_bpw,
            "bpw_entropy": ent_bpw, "side_bpw": side / n, "Hd": Hd}


def rate_table(codes: torch.Tensor) -> dict[int, float]:
    """{code: -log2 p} from a code tensor (for ECSQ's rate-aware pass)."""
    vals, counts = torch.unique(codes.reshape(-1).long(), return_counts=True)
    p = counts.double() / counts.sum()
    return {int(v): float(-math.log2(pi)) for v, pi in zip(vals.tolist(), p.tolist())}
