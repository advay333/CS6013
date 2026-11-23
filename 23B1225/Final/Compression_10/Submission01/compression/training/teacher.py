#!/usr/bin/env python3
"""Teacher pass for KL training: per-position top-K log-probs of a model on token sequences.

    python compression/training/teacher.py --model <A2 merged dir> --seqs <seqs.pt> --k 32 \
        --out <teacher.pt>

Submission copy of the repo's evaluation/proxy_kl.py `base` subcommand: `load_model`,
`text_model`, `hidden`, `chunks`, `base_pass` and `vocab_stats` are verbatim (vocab_stats only
runs with keep_ids, which this pipeline never passes). The cache layout is what
train.py --teacher reads: {"k", "special", "vocab", "traces": {key: {...}}, "seqs": prep}.
"""

from __future__ import annotations

import argparse
import math

import torch

DEFAULT_K = 64
TOP_K_SAMPLER = 20           # graders' top_k (vocab_stats only)
TOP_P_SAMPLER = 0.95         # graders' top_p (vocab_stats only)


# ------------------------------------------------------------------ model
def load_model(path: str, device: str):
    """Text stack + tied head, bf16, eval mode. Accepts the multimodal class
    (what we ship) and the text-only class (tiny test models may be either)."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
    cls = AutoModelForImageTextToText if hasattr(cfg, "text_config") else AutoModelForCausalLM
    model = cls.from_pretrained(path, dtype=torch.bfloat16, device_map=device,
                                trust_remote_code=True)
    model.eval()
    return model


def text_model(model):
    inner = model.model
    return getattr(inner, "language_model", inner)


@torch.no_grad()
def hidden(model, ids: list[int], device: str) -> torch.Tensor:
    x = torch.tensor([ids], device=device)
    return text_model(model)(input_ids=x, use_cache=False).last_hidden_state[0]


def chunks(n: int, size: int):
    for s in range(0, n, size):
        yield slice(s, min(n, s + size))


# ------------------------------------------------------------------ base pass
@torch.no_grad()
def base_pass(model, prep: dict, device: str, k: int = DEFAULT_K, chunk: int = 512,
              keep_ids: list[int] | None = None) -> dict:
    # fp32 head: bf16 logits tie exactly, which makes argmax and tiny KLs noise.
    W = model.lm_head.weight.float()                           # tied to embed_tokens
    V = W.shape[0]
    sp = prep["special"]
    cache = {"k": k, "special": sp, "vocab": V, "traces": {}}
    vocab = None
    if keep_ids is not None:
        keep = torch.zeros(V, dtype=torch.bool, device=device)
        keep[torch.tensor(keep_ids, device=device)] = True
        dropped_rows = W[~keep].float()
        norms = W[keep].float().norm(dim=1)
        fills = {"zero": torch.zeros(W.shape[1], device=device),
                 "mean_dropped": dropped_rows.mean(0)}
        vocab = {"keep": keep, "fills": fills, "row_norm_median": norms.median().item(),
                 "h_sum": torch.zeros(W.shape[1], device=device, dtype=torch.float64), "n": 0,
                 "dropped_top20": 0, "dropped_nucleus": 0, "dropped_mass_sum": 0.0,
                 "dropped_mass_max": 0.0,
                 "fill": {name: {"hits": 0, "max_margin": -math.inf} for name in
                          ("zero", "mean_dropped", "neg_mean_hidden")}}

    for si, s in enumerate(prep["seqs"]):
        ids, start = s["ids"], s["start"]
        h = hidden(model, ids, device)                          # (T, H)
        pos = torch.arange(start - 1, len(ids) - 1, device=device)   # predicting ids[pos+1]
        tgt = torch.tensor(ids[start:], device=device)
        out = {k_: [] for k_ in ("top_ids", "top_lp", "tail_lp", "tok_lp", "argmax",
                                 "lp_think_end", "lp_im_end")}
        for c in chunks(len(pos), chunk):
            hc = h[pos[c]]
            hc = hc.float()
            logits = hc @ W.T
            lp = torch.log_softmax(logits, dim=-1)
            top = lp.topk(k, dim=-1)
            tail = torch.log1p(-top.values.exp().sum(-1).clamp(max=1 - 1e-7))
            out["top_ids"].append(top.indices.int().cpu())
            out["top_lp"].append(top.values.cpu())
            out["tail_lp"].append(tail.cpu())
            out["tok_lp"].append(lp.gather(1, tgt[c, None])[:, 0].cpu())
            out["argmax"].append(top.indices[:, 0].int().cpu())
            out["lp_think_end"].append(lp[:, sp["think_end"]].cpu())
            out["lp_im_end"].append(lp[:, sp["im_end"]].cpu())
            if vocab is not None:
                vocab_stats(vocab, hc, logits, lp)
        cache["traces"][s["key"]] = {k_: torch.cat(v) for k_, v in out.items()}
        print(f"  [base {si + 1}/{len(prep['seqs'])}] {s['key']} {len(pos)} tokens", flush=True)

    if vocab is not None:
        n = max(1, vocab["n"])
        cache["vocab_report"] = {
            "positions": vocab["n"],
            "kept_rows": int(vocab["keep"].sum()),
            "dropped_in_top20_rate": vocab["dropped_top20"] / n,
            "dropped_in_nucleus_rate": vocab["dropped_nucleus"] / n,
            "dropped_mass_mean": vocab["dropped_mass_sum"] / n,
            "dropped_mass_max": vocab["dropped_mass_max"],
            "row_norm_median": vocab["row_norm_median"],
            "fills": vocab["fill"],
            "note": "neg_mean_hidden uses the running mean of h over earlier positions; "
                    "fill hits must be 0 for a fill to be safe under top_k=20",
        }
        mean_h = (vocab["h_sum"] / n).float()
        cache["mean_hidden"] = mean_h.cpu()
    return cache


def vocab_stats(v: dict, h: torch.Tensor, logits: torch.Tensor, lp: torch.Tensor) -> None:
    keep = v["keep"]
    kept_logits = logits.masked_fill(~keep, -math.inf)
    l20 = kept_logits.topk(TOP_K_SAMPLER, dim=-1).values[:, -1]
    dmax = logits.masked_fill(keep, -math.inf).max(-1).values
    v["dropped_top20"] += int((dmax >= l20).sum())
    # Sampler-eligible set: top_k then top_p on the renormalised top-k (vLLM order).
    top = logits.topk(TOP_K_SAMPLER, dim=-1)
    p = torch.softmax(top.values, dim=-1)
    before = p.cumsum(-1) - p                                  # mass strictly before each
    eligible = before < TOP_P_SAMPLER
    v["dropped_nucleus"] += int((eligible & ~keep[top.indices]).any(-1).sum())
    mass = lp.exp().masked_fill(keep, 0).sum(-1)
    v["dropped_mass_sum"] += float(mass.sum())
    v["dropped_mass_max"] = max(v["dropped_mass_max"], float(mass.max()))
    # Fills: one logit shared by every dropped row; it must stay below l20.
    fills = dict(v["fills"])
    if v["n"] > 0:
        mh = (v["h_sum"] / v["n"]).float()
        fills["neg_mean_hidden"] = -mh / mh.norm().clamp(min=1e-6) * v["row_norm_median"]
    for name, f in fills.items():
        margin = h @ f - l20
        st = v["fill"][name]
        st["hits"] += int((margin >= 0).sum())
        st["max_margin"] = max(st["max_margin"], float(margin.max()))
    v["h_sum"] += h.double().sum(0)
    v["n"] += h.shape[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=DEFAULT_K)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()
    prep = torch.load(a.seqs, weights_only=False)
    model = load_model(a.model, a.device)
    cache = base_pass(model, prep, a.device, a.k, a.chunk)
    cache["seqs"] = prep
    torch.save(cache, a.out)
    print(f"[teacher] {len(prep['seqs'])} sequences, top-{a.k} -> {a.out}")


if __name__ == "__main__":
    main()
