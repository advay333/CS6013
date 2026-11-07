#!/usr/bin/env python3
"""Cheap quality proxy: teacher-forced divergence from the base model on base traces.

A 32K-token generation eval costs ~1 hour per model and is noisy at the sample
sizes we can afford. This proxy needs no generation: run the base model's own
completions through the base and a candidate, and measure how far the
candidate's next-token distribution drifts. Minutes per model, and paired by
construction (same tokens, same positions). WEEK07_PLAN.md Phase 3; it is only
trusted after MoLab Run 1 checks it ranks the models whose scores we know
(W04 RTN 1.6, W05 GPTQ 6.4, W06 S01 40% 8.71, W06 S01 20% 2.84).

Three steps, so the expensive base pass runs once:

  prepare  traces (tools/generate_traces.py results) -> token ids        [CPU]
           python evaluation/proxy_kl.py prepare --results R.json \\
               --pools data/pools/dev_eval.jsonl --tokenizer <base dir> \\
               --out results/proxy_seqs.pt
  base     base model -> per-position top-K log-probs cache              [GPU]
           python evaluation/proxy_kl.py base --model <base dir> \\
               --seqs results/proxy_seqs.pt --out artifacts/proxy_base.pt \\
               [--keep_ids data/vocab/keep_ids_usage.json]
  cand     each candidate vs the cache -> metrics JSON                   [GPU]
           python evaluation/proxy_kl.py cand --cache artifacts/proxy_base.pt \\
               --model name=<restored dir> [--model ...] --out results/proxy_<tag>.json

Metrics, per completion token (the model predicting the trace's next token):
  kl          KL(base || cand) over base's top-K tokens plus one "rest" bucket.
              A lower bound on the full KL (coarsening never increases KL),
              exact as K -> vocab; K = 64 covers essentially all sampled mass
              under top_k = 20.
  nll         -log q(trace token); base_nll is the base's own value.
  agree       cand argmax == base argmax.
  termination log q(</think>) and log q(<|im_end|>) at the positions where the
              base trace actually closed its thinking / ended its turn, and the
              mean q(</think>) over the window just before the close. Our
              failure mode is not stopping; these measure it directly.

With --keep_ids (vocabulary pruning, Phase 2):
  base  how often a token the keep set drops is something the graders'
        sampler could pick (in base's top-20 and inside top_p 0.95), the
        dropped probability mass, and for candidate fill vectors (zero, mean of
        the dropped rows, minus the mean hidden direction) whether the fill's
        logit ever reaches the 20th-ranked kept logit (it must never).
  cand  the same top-20 test on the candidate's actual fill rows.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
THINK_END = "</think>"
IM_END = "<|im_end|>"
TOP_K_SAMPLER = 20           # graders' top_k
TOP_P_SAMPLER = 0.95         # graders' top_p
DEFAULT_K = 64
WINDOW = 256                 # positions before </think> for the stop-propensity metric


# ------------------------------------------------------------------ prepare
def tokenize_trace(tok, prompt: str, completion: str) -> tuple[list[int], int]:
    """Token ids of prompt + completion as calibration renders them, and the index
    of the first completion token. Shared with training/build_sft.py."""
    sys.path.insert(0, str(ROOT / "tools"))
    from make_calibration import render

    head = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)
    ids = tok(render(tok, prompt, completion), add_special_tokens=False)["input_ids"]
    head_ids = tok(head, add_special_tokens=False)["input_ids"]
    # The completion starts where the prompt's tokens stop matching; a BPE merge
    # across the boundary must not shift it silently.
    start = next((i for i, (x, y) in enumerate(zip(ids, head_ids)) if x != y),
                 min(len(ids), len(head_ids)))
    return ids, start


def prepare(results: list[str], pools: list[str], tokenizer_dir: str, per_problem: int,
            token_budget: int, max_len: int) -> dict:
    """Select base traces and tokenise them exactly as calibration renders them."""
    sys.path.insert(0, str(ROOT / "tools"))
    from make_calibration import grader_prompt, load_grader_instruction, render, DEFAULT_GRADER_CONFIG
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    instruction = load_grader_instruction(DEFAULT_GRADER_CONFIG)
    problems = {}
    for p in pools:
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                problems[r["qid"]] = r["problem"]

    recs = []
    for path in results:
        recs += json.loads(Path(path).read_text(encoding="utf-8"))["records"]
    # Completed traces only (a truncated trace never closes): per problem, the
    # lowest-seed samples first, so the selection is deterministic.
    recs = [r for r in recs if not r.get("truncated") and THINK_END in (r.get("text") or "")
            and r["qid"] in problems]
    recs.sort(key=lambda r: (r["qid"], r["sample"]))
    by_q: dict[str, list] = {}
    for r in recs:
        by_q.setdefault(r["qid"], []).append(r)

    seqs, total = [], 0
    # Seeded random problem order: if the token budget binds, the subset is a
    # random one, not "alphabetically early sources first" (the first version
    # sorted by qid and, at a 1.6M budget, kept 23 AIME 2026 but 13 HMMT 2026).
    order = sorted(by_q)
    random.Random(0).shuffle(order)
    for rnd in range(per_problem):                 # round-robin over problems
        for qid in order:
            if rnd >= len(by_q[qid]):
                continue
            r = by_q[qid][rnd]
            ids, start = tokenize_trace(tok, grader_prompt(problems[qid], instruction), r["text"])
            if len(ids) > max_len or total + len(ids) - start > token_budget:
                continue
            seqs.append({"key": f"{qid}#{r['sample']}", "qid": qid, "ids": ids, "start": start})
            total += len(ids) - start
    return {"seqs": seqs, "special": {"think_end": tok.convert_tokens_to_ids(THINK_END),
                                      "im_end": tok.convert_tokens_to_ids(IM_END)},
            "completion_tokens": total, "results": [Path(p).name for p in results]}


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


# ------------------------------------------------------------------ candidate
@torch.no_grad()
def cand_pass(model, prep: dict, cache: dict, device: str, chunk: int = 512,
              keep_ids: list[int] | None = None) -> dict:
    W = model.lm_head.weight.float()
    sp = cache["special"]
    keep = None
    if keep_ids is not None:
        keep = torch.zeros(W.shape[0], dtype=torch.bool, device=device)
        keep[torch.tensor(keep_ids, device=device)] = True
    per_trace = {}
    for s in prep["seqs"]:
        b = cache["traces"][s["key"]]
        ids, start = s["ids"], s["start"]
        h = hidden(model, ids, device)
        pos = torch.arange(start - 1, len(ids) - 1, device=device)
        tgt = torch.tensor(ids[start:], device=device)
        kl, nll, agree, think_q, im_q, fill_hits = [], [], [], [], [], 0
        for c in chunks(len(pos), chunk):
            logits = h[pos[c]].float() @ W.T
            lq = torch.log_softmax(logits, dim=-1)
            tid = b["top_ids"][c].to(device).long()
            lp_top = b["top_lp"][c].to(device).float()
            lq_top = lq.gather(1, tid)
            p_top = lp_top.exp()
            lp_tail = b["tail_lp"][c].to(device)
            q_tail = (1 - lq_top.exp().sum(-1)).clamp(min=1e-12)
            kl.append(((p_top * (lp_top - lq_top)).sum(-1)
                       + lp_tail.exp() * (lp_tail - q_tail.log())).cpu())
            nll.append((-lq.gather(1, tgt[c, None])[:, 0]).cpu())
            # Base's top token is (one of) the candidate's top tokens; ties count.
            agree.append((lq.gather(1, b["argmax"][c].to(device).long()[:, None])[:, 0]
                          >= lq.max(-1).values).cpu())
            think_q.append(lq[:, sp["think_end"]].cpu())
            im_q.append(lq[:, sp["im_end"]].cpu())
            if keep is not None:
                l20 = logits.masked_fill(~keep, -math.inf).topk(TOP_K_SAMPLER, -1).values[:, -1]
                dmax = logits.masked_fill(keep, -math.inf).max(-1).values
                fill_hits += int((dmax >= l20).sum())
        kl, nll, agree = torch.cat(kl), torch.cat(nll), torch.cat(agree)
        think_q, im_q = torch.cat(think_q), torch.cat(im_q)
        t = {"tokens": len(pos), "kl": kl.mean().item(), "nll": nll.mean().item(),
             "base_nll": (-b["tok_lp"]).mean().item(), "agree": agree.float().mean().item(),
             "kl_last256": kl[-256:].mean().item()}
        tg = tgt.cpu()
        for name, tok_id, q in (("think_end", sp["think_end"], think_q), ("im_end", sp["im_end"], im_q)):
            where = (tg == tok_id).nonzero().flatten()
            if len(where):
                i = int(where[0])
                t[f"lq_{name}"] = q[i].item()
                t[f"lp_{name}"] = b[f"lp_{name}"][i].item()
                if name == "think_end":
                    lo = max(0, i - WINDOW)
                    t["q_think_end_window"] = q[lo:i].exp().mean().item() if i > lo else None
                    t["p_think_end_window"] = b["lp_think_end"][lo:i].exp().mean().item() \
                        if i > lo else None
        if keep is not None:
            t["fill_in_top20"] = fill_hits
        per_trace[s["key"]] = t
    return per_trace


FILLS = ("zero", "mean_dropped", "neg_mean_hidden")


@torch.no_grad()
def apply_vocab_pruning(model, keep_ids: list[int], fill: str,
                        mean_hidden: torch.Tensor | None = None) -> dict:
    """Simulate a vocabulary-pruned artifact in memory: every dropped row of the
    tied embedding / lm_head becomes one fill vector, exactly what decompression
    of a pruned checkpoint will produce. Input embeddings change too (tied)."""
    W = model.lm_head.weight
    E = text_model(model).embed_tokens.weight
    keep = torch.zeros(W.shape[0], dtype=torch.bool, device=W.device)
    keep[torch.tensor(keep_ids, device=W.device)] = True
    if fill == "zero":
        f = torch.zeros(W.shape[1], device=W.device)
    elif fill == "mean_dropped":
        f = W[~keep].float().mean(0)
    elif fill == "neg_mean_hidden":
        if mean_hidden is None:
            raise ValueError("neg_mean_hidden needs the base cache's mean_hidden")
        mh = mean_hidden.to(W.device).float()
        f = -mh / mh.norm().clamp(min=1e-6) * W[keep].float().norm(dim=1).median()
    else:
        raise ValueError(f"fill must be one of {FILLS}")
    W[~keep] = f.to(W.dtype)
    if E.data_ptr() != W.data_ptr():               # untied model: keep them consistent
        E[~keep] = f.to(E.dtype)
    return {"fill": fill, "kept_rows": int(keep.sum()), "dropped_rows": int((~keep).sum()),
            "fill_norm": float(f.norm())}


def summarise(per_trace: dict) -> dict:
    """Token-weighted means, plus trace-level means for paired comparisons."""
    rows = list(per_trace.values())
    n = sum(r["tokens"] for r in rows) or 1
    out = {"traces": len(rows), "tokens": n}
    for key in ("kl", "nll", "base_nll", "agree"):
        out[key] = sum(r[key] * r["tokens"] for r in rows) / n
    out["nll_gap"] = out["nll"] - out["base_nll"]
    for key in ("kl_last256", "lq_think_end", "lp_think_end", "lq_im_end", "lp_im_end",
                "q_think_end_window", "p_think_end_window"):
        vals = [r[key] for r in rows if r.get(key) is not None]
        out[key] = sum(vals) / len(vals) if vals else None
    if any("fill_in_top20" in r for r in rows):
        out["fill_in_top20"] = sum(r.get("fill_in_top20", 0) for r in rows)
    return out


# ------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--results", nargs="+", required=True)
    p.add_argument("--pools", nargs="+", default=[str(ROOT / "data" / "pools" / "dev_eval.jsonl")])
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--per_problem", type=int, default=2)
    p.add_argument("--token_budget", type=int, default=1_500_000)
    p.add_argument("--max_len", type=int, default=33000)
    p.add_argument("--out", required=True)
    b = sub.add_parser("base")
    b.add_argument("--model", required=True)
    b.add_argument("--seqs", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--k", type=int, default=DEFAULT_K)
    b.add_argument("--keep_ids", default=None)
    b.add_argument("--report", default=None, help="vocab report JSON (with --keep_ids)")
    c = sub.add_parser("cand")
    c.add_argument("--cache", required=True)
    c.add_argument("--model", action="append", required=True, help="name=dir; repeatable")
    c.add_argument("--out", required=True)
    c.add_argument("--keep_ids", default=None)
    c.add_argument("--prune_fill", choices=FILLS, default=None,
                   help="with --keep_ids: prune every model's vocabulary in memory first")
    c.add_argument("--resume", action="store_true",
                   help="keep models already in --out (same name and path) instead of re-running")
    for q in (b, c):
        q.add_argument("--device", default="cuda")
        q.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()

    def ids_file(path):
        return json.loads(Path(path).read_text(encoding="utf-8"))["ids"] if path else None

    if a.cmd == "prepare":
        prep = prepare(a.results, a.pools, a.tokenizer, a.per_problem, a.token_budget, a.max_len)
        torch.save(prep, a.out)
        print(f"[proxy] {len(prep['seqs'])} traces, {prep['completion_tokens']:,} completion "
              f"tokens -> {a.out}")
    elif a.cmd == "base":
        prep = torch.load(a.seqs, weights_only=False)
        model = load_model(a.model, a.device)
        cache = base_pass(model, prep, a.device, a.k, a.chunk, ids_file(a.keep_ids))
        cache["seqs"] = prep
        torch.save(cache, a.out)
        if "vocab_report" in cache:
            print(json.dumps(cache["vocab_report"], indent=1))
            if a.report:
                Path(a.report).write_text(json.dumps(cache["vocab_report"], indent=1) + "\n",
                                          encoding="utf-8")
        print(f"[proxy] base cache -> {a.out}")
    else:
        cache = torch.load(a.cache, weights_only=False)
        prep = cache["seqs"]
        if a.prune_fill and not a.keep_ids:
            raise SystemExit("--prune_fill needs --keep_ids")
        out = {"cache": Path(a.cache).name, "k": cache["k"], "models": {}}
        if a.resume and Path(a.out).exists():
            out = json.loads(Path(a.out).read_text(encoding="utf-8"))
        keep_ids = ids_file(a.keep_ids)
        for spec in a.model:
            name, path = spec.split("=", 1)
            if out["models"].get(name, {}).get("path") == path:
                print(f"[proxy] {name}: already in {a.out}, skipped (--resume)")
                continue
            model = load_model(path, a.device)
            pruning = None
            if a.prune_fill:
                pruning = apply_vocab_pruning(model, keep_ids, a.prune_fill,
                                              cache.get("mean_hidden"))
            per = cand_pass(model, prep, cache, a.device, a.chunk, keep_ids)
            out["models"][name] = {"path": path, "summary": summarise(per), "per_trace": per,
                                   "pruning": pruning}
            print(f"[proxy] {name}: " + json.dumps(out["models"][name]["summary"]), flush=True)
            del model
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            Path(a.out).write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
        print(f"[proxy] -> {a.out}")


if __name__ == "__main__":
    main()
