"""Interleaved static rANS decoder, and the shared layout of the rans_* codecs.

Mirrors the decoder half of `compression/codecs/rans.py` (see its docstring for
the coder and the stored format) and imports nothing from `compression/`.

A rans_<inner> codec stores the inner integer codec's fields with `qweight`
(the bit-packed codes) replaced by the rANS stream of the same codes. Decoding
rebuilds the EXACT packed `qweight` bytes and hands them to the unchanged inner
decoder, so a rans_<inner> entry decodes bit-for-bit like the <inner> entry it
was made from - entropy coding is lossless by construction.
"""

from __future__ import annotations

import numpy as np
import torch

from .packing import pack_bits

RANS_L = 1 << 16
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


def decode(words: np.ndarray, states: np.ndarray, freq: np.ndarray, n: int, lanes: int,
           prob_bits: int) -> np.ndarray:
    """Symbols (uint8) from one rANS stream. Raises on any inconsistency."""
    if not 1 <= prob_bits <= 16:
        raise ValueError(f"rans: prob_bits must be in [1, 16], got {prob_bits}")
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


def unpack_qweight(tensors: dict, params: dict) -> torch.Tensor:
    """The exact packed `qweight` bytes the inner codec stored."""
    bits, gs = int(params["bits"]), int(params["group_size"])
    n = int(params["rans_n"])
    expect = tensors["scales"].numel() * gs
    if n != expect:
        raise ValueError(f"rans: {n} coded symbols, the scales imply {expect} codes")
    if tensors["rans_freq"].numel() != 1 << bits:
        raise ValueError(f"rans: {tensors['rans_freq'].numel()}-entry frequency table "
                         f"for {bits}-bit codes")
    codes = decode(tensors["rans_words"].numpy(), tensors["rans_states"].numpy(),
                   tensors["rans_freq"].numpy(), n, int(params["rans_lanes"]),
                   int(params["rans_prob_bits"]))
    return pack_bits(torch.from_numpy(codes), bits)


def inner_tensors(inner, tensors: dict, params: dict) -> dict:
    """The inner codec's payload, with `qweight` rebuilt from the rANS stream."""
    out = {f: tensors[f] for f in inner.FIELDS if f != "qweight"}
    out["qweight"] = unpack_qweight(tensors, params)
    return out
