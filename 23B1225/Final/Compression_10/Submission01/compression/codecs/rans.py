"""Interleaved static rANS over small integer symbols (the quantisation codes).

Why: GPTQ's int3 / int4 codes are not uniform - their order-0 entropy is 2.61 /
~3.6 bits, 13% / 10% below the bit width that packing spends on them
(results/w07e_*_entropy.json). An asymmetric numeral system coder with one
static frequency table per tensor gets within a few thousandths of a bit of
that entropy. General-purpose compressors do not: lzma spends MORE than the
packed width on these codes (CLAUDE_CONTEXT bug 31). Track 1 only - decoding is
a serial pass before any GEMM can use the weights.

Why interleaved: the graders decompress ~4 billion codes with numpy, and a
scalar rANS loop in Python would take hours. The codes are dealt round-robin
to K independent coders ("lanes"): code i belongs to lane i % K and is that
lane's (i // K)-th symbol. One decode STEP advances every lane by one symbol
with a handful of vectorised numpy operations, so a tensor of N codes takes
ceil(N / K) steps. K is chosen per tensor as ceil(N / steps) for a fixed
`steps` (default 4096): ~4K numpy steps per tensor whatever its size.

The coder (one lane; Duda's rANS, 32-bit state, 16-bit renormalisation, as in
ryg_rans' word coder):

    M = 2**prob_bits, freq[s] >= 1 for every symbol present, sum(freq) = M,
    cum[s] = freq[0] + ... + freq[s-1];  state x in [L, 2**32), L = 2**16

    encode s (symbols in REVERSE order):
        if x >= freq[s] << (32 - prob_bits): emit x & 0xFFFF; x >>= 16
        x = (x // freq[s]) << prob_bits  +  x % freq[s]  +  cum[s]
    decode (FORWARD order):
        slot = x & (M - 1);  s = symbol whose [cum, cum + freq) holds slot
        x = freq[s] * (x >> prob_bits) + slot - cum[s]
        if x < L: x = (x << 16) | next word

At most one 16-bit word per symbol either way (prob_bits <= 16). Every lane
starts the encoder at x = L, so after decoding every lane must be back at
exactly L - a free end-to-end integrity check.

Word order needs no per-lane offsets: at step t the decoder reads a word for
exactly the lanes the encoder emitted one for at step t, so the words are
stored step-major (step 0 first), lane-ascending within a step, and the
decoder consumes them contiguously.

Stored per coded field (all in the artifact dtype allow-list):
    words   uint8   the 16-bit words, little-endian, 2 bytes each
    states  int32   the K final encoder states (uint32 bit patterns)
    freq    int32   [n_symbols], quantised frequencies summing to M
Params: n (symbol count), lanes (K), prob_bits.
"""

from __future__ import annotations

import numpy as np
import torch

from .packing import unpack_bits

PROB_BITS = 12
RANS_L = 1 << 16
DEFAULT_STEPS = 4096

# The rans_<inner> codecs (rans_affine_int*.py): the inner codec's fields with
# `qweight` (the bit-packed codes) replaced by the rANS stream of those codes.
RANS_FIELDS = ("rans_words", "rans_states", "rans_freq")
RANS_PARAMS = ("rans_n", "rans_lanes", "rans_prob_bits")
RANS_DTYPES = {"rans_words": (torch.uint8,), "rans_states": (torch.int32,),
               "rans_freq": (torch.int32,)}


def wrapped_layout(inner):
    """(FIELDS, REQUIRED_PARAMS, ALLOWED_DTYPES) of the rans codec over `inner`."""
    fields = tuple(f for f in inner.FIELDS if f != "qweight") + RANS_FIELDS
    dtypes = {f: d for f, d in inner.ALLOWED_DTYPES.items() if f != "qweight"}
    dtypes.update(RANS_DTYPES)
    return fields, tuple(inner.REQUIRED_PARAMS) + RANS_PARAMS, dtypes


def wrap(inner, tensors: dict, params: dict, steps: int = DEFAULT_STEPS,
         prob_bits: int = PROB_BITS) -> tuple[dict, dict]:
    """An <inner> payload -> the rans_<inner> payload holding the same codes.
    Every other field is passed through untouched."""
    bits, gs = int(params["bits"]), int(params["group_size"])
    n = tensors["scales"].numel() * gs
    codes = unpack_bits(tensors["qweight"], bits, n).numpy()
    arrays, p = encode(codes, 1 << bits, prob_bits=prob_bits, steps=steps)
    out = {f: tensors[f] for f in inner.FIELDS if f != "qweight"}
    out["rans_words"] = torch.from_numpy(arrays["words"])
    out["rans_states"] = torch.from_numpy(arrays["states"])
    out["rans_freq"] = torch.from_numpy(arrays["freq"])
    return out, {**params, "rans_n": p["n"], "rans_lanes": p["lanes"],
                 "rans_prob_bits": p["prob_bits"]}


def quantise_freq(counts: np.ndarray, prob_bits: int = PROB_BITS) -> np.ndarray:
    """Scale symbol counts to integers summing to 2**prob_bits, keeping every
    present symbol at >= 1 (an absent one stays 0: it is never coded)."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    m = 1 << prob_bits
    if total <= 0:
        raise ValueError("rans: no symbols to code")
    present = counts > 0
    if int(present.sum()) > m:
        raise ValueError(f"rans: {int(present.sum())} symbols do not fit 2**{prob_bits} slots")
    freq = np.where(present, np.maximum(1, np.round(counts * m / total)), 0).astype(np.int64)
    # Fix the rounding drift on the largest entries: they lose the least
    # relative precision, and no present symbol is pushed below 1.
    diff = m - int(freq.sum())
    order = np.argsort(-counts, kind="stable")
    i = 0
    while diff != 0:
        s = order[i % len(order)]
        if diff > 0 and present[s]:
            freq[s] += 1
            diff -= 1
        elif diff < 0 and freq[s] > 1:
            freq[s] -= 1
            diff += 1
        i += 1
    return freq


def lanes_for(n: int, steps: int = DEFAULT_STEPS) -> int:
    return max(1, -(-n // steps))


def encode(symbols: np.ndarray, n_symbols: int, prob_bits: int = PROB_BITS,
           steps: int = DEFAULT_STEPS) -> tuple[dict, dict]:
    """Code a flat array of integers in [0, n_symbols). Returns (arrays, params):
    arrays = {"words": uint8, "states": int32, "freq": int32}."""
    if not 1 <= prob_bits <= 16:
        raise ValueError(f"rans: prob_bits must be in [1, 16], got {prob_bits}")
    sym = np.ascontiguousarray(symbols, dtype=np.int64).reshape(-1)
    n = sym.size
    if n == 0:
        raise ValueError("rans: empty input")
    if sym.min() < 0 or sym.max() >= n_symbols:
        raise ValueError(f"rans: symbols outside [0, {n_symbols})")
    freq = quantise_freq(np.bincount(sym, minlength=n_symbols), prob_bits)
    cum = np.concatenate([[0], np.cumsum(freq)[:-1]]).astype(np.int64)

    k = lanes_for(n, steps)
    t_steps = -(-n // k)
    x = np.full(k, RANS_L, dtype=np.int64)
    shift = 32 - prob_bits
    chunks: list[np.ndarray] = []
    for t in range(t_steps - 1, -1, -1):
        lo = t * k
        kt = min(k, n - lo)
        s = sym[lo:lo + kt]
        f = freq[s]
        xs = x[:kt]
        emit = np.flatnonzero(xs >= (f << shift))
        chunks.append((xs[emit] & 0xFFFF).astype("<u2"))
        xs[emit] >>= 16
        x[:kt] = ((xs // f) << prob_bits) + (xs % f) + cum[s]
    words = np.concatenate(chunks[::-1]) if chunks else np.zeros(0, "<u2")
    if int(x.max()) >= 1 << 32 or int(x.min()) < RANS_L:
        raise AssertionError("rans: state left [L, 2**32) - coder bug")
    arrays = {"words": words.view(np.uint8).copy(),
              "states": x.astype(np.uint32).view(np.int32).copy(),
              "freq": freq.astype(np.int32)}
    return arrays, {"n": int(n), "lanes": int(k), "prob_bits": int(prob_bits)}


def decode(words: np.ndarray, states: np.ndarray, freq: np.ndarray, n: int, lanes: int,
           prob_bits: int) -> np.ndarray:
    """Inverse of encode. Returns uint8 symbols. Raises on any inconsistency."""
    m = 1 << prob_bits
    freq = np.asarray(freq, dtype=np.int64)
    if freq.min() < 0 or int(freq.sum()) != m:
        raise ValueError(f"rans: frequency table sums to {int(freq.sum())}, expected {m}")
    w = np.asarray(words, dtype=np.uint8)
    if w.size % 2:
        raise ValueError("rans: odd number of word bytes")
    w = w.view("<u2").astype(np.int64)
    x = np.asarray(states, dtype=np.int32).view(np.uint32).astype(np.int64)
    k = int(lanes)
    if x.size != k or k < 1 or n < 1 or -(-n // k) * k - n >= k:
        raise ValueError(f"rans: {x.size} states for {k} lanes and {n} symbols")

    cum = np.concatenate([[0], np.cumsum(freq)[:-1]])
    slot_sym = np.repeat(np.arange(freq.size), freq)                 # [M]
    slot_freq = freq[slot_sym]
    slot_bias = np.arange(m) - cum[slot_sym]
    slot_sym = slot_sym.astype(np.uint8)

    out = np.empty(n, dtype=np.uint8)
    t_steps = -(-n // k)
    ptr = 0
    mask = m - 1
    for t in range(t_steps):
        lo = t * k
        kt = min(k, n - lo)
        xs = x[:kt]
        slot = xs & mask
        out[lo:lo + kt] = slot_sym[slot]
        xs = slot_freq[slot] * (xs >> prob_bits) + slot_bias[slot]
        need = np.flatnonzero(xs < RANS_L)
        if need.size:
            if ptr + need.size > w.size:
                raise ValueError("rans: word stream exhausted early")
            xs[need] = (xs[need] << 16) | w[ptr:ptr + need.size]
            ptr += need.size
        x[:kt] = xs
    if ptr != w.size or not bool((x == RANS_L).all()):
        raise ValueError("rans: stream did not decode back to the initial state - corrupt")
    return out
