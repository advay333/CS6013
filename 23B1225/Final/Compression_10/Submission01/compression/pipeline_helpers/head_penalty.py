"""Hesitation penalty in the head weights (FINAL_PLAN.md M-A3; tools/head_bias.py).

The graders send their own request, so a logit bias has to live in the weights.
For a penalised token v, the restorer writes an UNTIED head whose row v is the
(decoded) embedding row plus b_v * u. With u the least-squares solution of
H u = 1 over real final-norm hidden states H, h . u ~ 1 at every position, so
the edit acts as a constant logit bias b_v. Phase 2 step 1 (final_a3) measured
it on W08 S02: +9.8 pts on hmmt_eval, h . u = 0.999 +/- 0.030. The TAs allow
head-weight edits for this (2026-11-15).

Stored: one fp32 tensor `__head_penalty__::u` [hidden] and the metadata block
    "head_penalty": {"key", "tokens": [ids], "bias": [b], "fit": {...}}
The restorer (decompression/restore.py) applies it; artifacts without the block
restore exactly as before.

u is fitted HERE, on the live model after the technique with every entry's
DECODED weights written back (= what decompress.py restores), on completion
positions of the pinned calibration traces, so the defaults reproduce it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch

KEY = "__head_penalty__::u"


@dataclass(frozen=True)
class HeadPenaltyConfig:
    tokens: dict = field(default_factory=dict)     # {"token id": bias}
    calibration: str = ""                          # path or hf://repo@rev/path (JSONL {"text"})
    n_seqs: int = 24
    seq_len: int = 8192
    seed: int = 42
    ridge: float = 1e-4
    max_rows: int = 200_000
    max_std: float = 0.10       # refuse to ship if h.u is not ~constant

    @classmethod
    def from_json(cls, path: str | Path) -> "HeadPenaltyConfig":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        d.pop("note", None)
        return cls(**d)

    def validate(self) -> None:
        if not self.tokens:
            raise ValueError("head_penalty: no tokens")
        for t, b in self.tokens.items():
            int(t)
            float(b)
        if not self.calibration:
            raise ValueError("head_penalty: no calibration source")
        if self.n_seqs < 1 or self.seq_len < 16:
            raise ValueError("head_penalty: n_seqs >= 1 and seq_len >= 16 required")


def text_model(model):
    inner = model.model
    return getattr(inner, "language_model", inner)


def sequences(tokenizer, texts: list[str], n: int, seq_len: int, seed: int) -> list[tuple[list[int], int]]:
    """(ids, completion start) for the first n traces of a seeded shuffle: the
    completion starts after the last '<|im_start|>' + 'assistant\\n'."""
    import random

    pool = list(texts)
    random.Random(seed).shuffle(pool)
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    out = []
    for text in pool:
        if len(out) >= n:
            break
        ids = tokenizer(text, truncation=False)["input_ids"]
        starts = [i for i, t in enumerate(ids) if t == im_start]
        start = (starts[-1] + 3) if starts else 0
        if len(ids) - start < 64:
            continue
        out.append((ids, start))
    if not out:
        raise ValueError("head_penalty: no usable calibration trace")
    return out


@torch.no_grad()
def write_decoded(model, entries: dict) -> int:
    """Copy every entry's DECODED weight into the live model, so the fit sees
    exactly the model decompress.py restores."""
    from decompression.codecs import DECODERS

    sd = model.state_dict()
    n = 0
    for name, e in entries.items():
        if name not in sd:
            continue
        w = DECODERS[e.codec].decode(e.tensors, e.params)
        sd[name].copy_(w.to(sd[name].dtype))
        n += 1
    return n


@torch.no_grad()
def hidden_states(model, seqs, seq_len: int, device: str, max_rows: int, seed: int) -> torch.Tensor:
    """Final-norm hidden states at completion positions (what the head sees).
    Same windowing as tools/head_bias.py: the last seq_len tokens of each trace."""
    tm = text_model(model)
    hs = []
    for ids, start in seqs:
        cut = max(0, len(ids) - seq_len)
        x = torch.tensor([ids[cut:]], device=device)
        h = tm(input_ids=x, use_cache=False).last_hidden_state[0]
        hs.append(h[max(0, start - cut - 1):-1].float())
        del h
    H = torch.cat(hs)
    if H.shape[0] > max_rows:
        g = torch.Generator(device="cpu").manual_seed(seed)
        H = H[torch.randperm(H.shape[0], generator=g)[:max_rows].to(H.device)]
    return H


def fit_direction(H: torch.Tensor, ridge: float) -> torch.Tensor:
    """u minimising ||H u - 1||^2 + ridge mean(diag) ||u||^2 (fp64), as tools/head_bias.py."""
    A = H.double().T @ H.double()
    A += ridge * A.diagonal().mean() * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
    b = H.double().T @ torch.ones(H.shape[0], dtype=A.dtype, device=A.device)
    return torch.linalg.solve(A, b).float()


def _stats(x: torch.Tensor) -> dict:
    x = x.float().flatten()
    if x.numel() == 0:
        return {"n": 0}
    return {"n": int(x.numel()), "mean": round(float(x.mean()), 5),
            "std": round(float(x.std()), 5) if x.numel() > 1 else 0.0,
            "min": round(float(x.min()), 5), "max": round(float(x.max()), 5)}


@torch.no_grad()
def report(H: torch.Tensor, W: torch.Tensor, u: torch.Tensor, tokens: list[int], top_k: int = 20) -> dict:
    """h.u over all positions and where each token is a sampler candidate (top 20)."""
    s = H @ u
    rep = {"all_positions": _stats(s), "where_candidate": {}}
    Wf = W.float()
    kth = torch.cat([(H[i:i + 4096] @ Wf.T).topk(min(top_k, Wf.shape[0]), -1).values[:, -1]
                     for i in range(0, H.shape[0], 4096)])
    for v in tokens:
        cand = (H @ Wf[v]) >= kth
        rep["where_candidate"][str(v)] = {"share": round(float(cand.float().mean()), 5), **_stats(s[cand])}
    return rep


@torch.no_grad()
def build(model, entries: dict, cfg: HeadPenaltyConfig, seqs, device: str) -> tuple[dict, dict]:
    """Fit u on the decoded live model. Returns ({KEY: u}, metadata block)."""
    n = write_decoded(model, entries)
    model.to(device)
    model.eval()
    try:
        H = hidden_states(model, seqs, cfg.seq_len, device, cfg.max_rows, cfg.seed)
        u = fit_direction(H, cfg.ridge)
        tokens = [int(t) for t in cfg.tokens]
        rep = report(H, model.get_input_embeddings().weight, u, tokens)
        rep["positions"] = int(H.shape[0])
        rep["sequences"] = len(seqs)
        rep["decoded_entries_written"] = n
        del H
    finally:
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    a = rep["all_positions"]
    print(f"[head_penalty] u fitted on {rep['positions']} positions / {len(seqs)} traces: "
          f"h.u mean {a['mean']} std {a['std']} (|u| {float(u.norm()):.4f})")
    if not (abs(a["mean"] - 1) < cfg.max_std and a["std"] < cfg.max_std):
        raise RuntimeError(f"head_penalty: h.u is not ~1 (mean {a['mean']}, std {a['std']}); "
                           f"the edit would not act as a constant bias - not shipping it")
    meta = {"key": KEY, "tokens": tokens, "bias": [float(cfg.tokens[str(t)]) for t in tokens],
            "fit": rep, "config": {k: v for k, v in cfg.__dict__.items() if k != "tokens"}}
    return {KEY: u.cpu().contiguous()}, meta
