#!/usr/bin/env python3
"""Per-unit quantisation sensitivity, measured with the proxy (Run 2A).

Bit allocation cannot come from weight error (it carries no family signal,
CLAUDE_CONTEXT section 4); it needs the effect on the OUTPUT. This tool loads the
base model once and, for each configuration, fake-quantises some weights in
place, scores the model with evaluation/proxy_kl.py against the Run 1B base
cache (teacher-forced KL on base traces of held-out dev problems), and restores
the weights bit-exactly before the next configuration.

    python evaluation/sensitivity_sweep.py --cache artifacts/w07r1_proxy_base.pt \\
        --code Week08/Compression_20/Submission01 --traces 24 \\
        --out results/w07s_sweep.json [--shard 0/2] [--resume]

A UNIT is one weight family in one depth band (e.g. mlp.down_proj, layers
8-15). The default plan quantises each unit ALONE (everything else bf16) at
int4 / int3 / int2 (g128) and ternary (g128), plus whole-model configurations
at each scheme (for the additivity check and for the 10% formats), plus a
no-op configuration whose KL must be ~0.

Formats:
  intN     round-to-nearest, grouped, asymmetric, zero inside every range,
           fp16 scales: `awq.rtn_qdq` from the submission code, which is tested
           bit-identical to the shipped affine_int codec (encode + decode).
  ternary  {-s, 0, +s} per group of the last dimension, threshold 0.7 x mean|w|
           and s = mean |w| over the kept entries (TWN, Li et al. 2016), fp16 s.
           No codec exists yet: this measures whether ternary is worth building.

RTN, not GPTQ: GPTQ changes how much each unit loses but - the assumption to
check against a GPTQ build - not the ORDER of families. The DeltaNet control
tensors and norms are never touched (the recipes pin them), and the embedding
is the tied lm_head, so quantising it changes both, exactly as an artifact would.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import random
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import proxy_kl as P  # noqa: E402

FAMILIES = {
    "mlp_gate": ("mlp.gate_proj.weight",),
    "mlp_up": ("mlp.up_proj.weight",),
    "mlp_down": ("mlp.down_proj.weight",),
    "dn_qkv": ("linear_attn.in_proj_qkv.weight",),
    "dn_z": ("linear_attn.in_proj_z.weight",),
    "dn_out": ("linear_attn.out_proj.weight",),
    "attn_qkv": ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
    "attn_o": ("self_attn.o_proj.weight",),
    "embed": ("embed_tokens.weight",),
}
SCHEMES = {
    "int4": {"kind": "int", "bits": 4, "group_size": 128},
    "int3": {"kind": "int", "bits": 3, "group_size": 128},
    "int2": {"kind": "int", "bits": 2, "group_size": 128},
    "tern": {"kind": "ternary", "group_size": 128},
}
_LAYER = re.compile(r"\.layers\.(\d+)\.")


# ------------------------------------------------------------------ formats
def load_rtn_qdq(code_dir: Path):
    sys.path.insert(0, str(code_dir))
    from compression.techniques.gptqv2.awq import rtn_qdq
    return rtn_qdq


@torch.no_grad()
def ternary_qdq(w: torch.Tensor, group_size: int) -> torch.Tensor:
    cols = w.shape[-1]
    gs = min(group_size, cols) if group_size > 0 else cols
    pad = (-cols) % gs
    x = w.reshape(-1, cols).to(torch.float32)
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    rows, padded = x.shape
    g = x.reshape(rows, padded // gs, gs)
    a = g.abs()
    keep = a > 0.7 * a.mean(-1, keepdim=True)
    s = (a * keep).sum(-1, keepdim=True) / keep.sum(-1, keepdim=True).clamp(min=1)
    s = s.to(torch.float16).to(torch.float32)
    out = (torch.sign(g) * keep * s).reshape(rows, padded)
    return (out[:, :cols] if pad else out).reshape(w.shape)


def qdq(w: torch.Tensor, scheme: dict, rtn_qdq) -> torch.Tensor:
    if scheme["kind"] == "int":
        return rtn_qdq(w.reshape(-1, w.shape[-1]), scheme["bits"],
                       scheme["group_size"]).reshape(w.shape)
    if scheme["kind"] == "ternary":
        return ternary_qdq(w, scheme["group_size"])
    raise ValueError(f"unknown scheme {scheme}")


# ------------------------------------------------------------------ units
def unit_tensors(model, family: str, layers: tuple[int, int] | None) -> list[str]:
    """Parameter names of one family (optionally within [lo, hi) layers),
    language model only - never the vision tower."""
    out = []
    for name, p in model.named_parameters():
        if "language_model" not in name or p.ndim != 2:
            continue
        if not name.endswith(FAMILIES[family]):
            continue
        if layers is not None and family != "embed":
            m = _LAYER.search(name)
            if not m or not layers[0] <= int(m.group(1)) < layers[1]:
                continue
        out.append(name)
    return out


def num_layers(model) -> int:
    idx = {int(m.group(1)) for n, _ in model.named_parameters() if (m := _LAYER.search(n))}
    return max(idx) + 1


def default_plan(n_layers: int, bands: int) -> list[dict]:
    step = n_layers // bands
    band_ranges = [(i * step, (i + 1) * step if i < bands - 1 else n_layers) for i in range(bands)]
    plan = [{"name": "none", "units": []}]
    for sname, scheme in SCHEMES.items():
        for fam in FAMILIES:
            if fam == "embed":
                plan.append({"name": f"{sname}/embed", "units": [[fam, None, scheme]]})
                continue
            for lo, hi in band_ranges:
                plan.append({"name": f"{sname}/{fam}/L{lo}-{hi - 1}",
                             "units": [[fam, [lo, hi], scheme]]})
    for sname, scheme in SCHEMES.items():
        plan.append({"name": f"{sname}/ALL", "units": [[f, None, scheme] for f in FAMILIES]})
    return plan


# ------------------------------------------------------------------ sweep
def select_traces(cache: dict, n: int, seed: int) -> dict:
    prep = cache["seqs"]
    seqs = list(prep["seqs"])
    if n and n < len(seqs):
        seqs = sorted(random.Random(seed).sample(seqs, n), key=lambda s: s["key"])
    return {**prep, "seqs": seqs}


@torch.no_grad()
def run_config(model, cfg: dict, prep: dict, cache: dict, device: str, rtn_qdq,
               chunk: int = 512) -> dict:
    params = dict(model.named_parameters())
    touched: dict[str, torch.Tensor] = {}
    n_params = 0
    try:
        for fam, layers, scheme in cfg["units"]:
            for name in unit_tensors(model, fam, tuple(layers) if layers else None):
                if name in touched:
                    continue
                p = params[name]
                touched[name] = p.detach().clone()
                p.copy_(qdq(p.detach(), scheme, rtn_qdq).to(p.dtype))
                n_params += p.numel()
        per = P.cand_pass(model, prep, cache, device, chunk)
    finally:
        for name, orig in touched.items():           # bit-exact restore
            params[name].copy_(orig)
    keep = ("tokens", "kl", "nll", "base_nll", "agree", "lq_think_end", "lp_think_end")
    return {"spec": cfg, "tensors": len(touched), "params": n_params,
            "summary": P.summarise(per),
            "per_trace": {k: {f: v.get(f) for f in keep} for k, v in per.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", required=True, help="Run 1B base cache (proxy_kl base output)")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--code", required=True, help="submission folder providing awq.rtn_qdq")
    ap.add_argument("--traces", type=int, default=24, help="subset of the cache's traces; 0 = all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bands", type=int, default=4)
    ap.add_argument("--plan", default=None, help="JSON list of configs instead of the default plan")
    ap.add_argument("--only", default=None, help="fnmatch on config names, e.g. 'int3/*'")
    ap.add_argument("--shard", default=None, help="i/n: this run's share of the configs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--chunk", type=int, default=512)
    a = ap.parse_args()

    rtn_qdq = load_rtn_qdq(Path(a.code).resolve())
    cache = torch.load(a.cache, weights_only=False)
    prep = select_traces(cache, a.traces, a.seed)
    model = P.load_model(a.model, a.device)
    plan = (json.loads(Path(a.plan).read_text(encoding="utf-8")) if a.plan
            else default_plan(num_layers(model), a.bands))
    if a.only:
        plan = [c for c in plan if fnmatch.fnmatch(c["name"], a.only)]
    if a.shard:
        i, n = (int(x) for x in a.shard.split("/"))
        plan = plan[i::n]

    out = Path(a.out)
    res = {"meta": {}, "configs": {}}
    if a.resume and out.exists():
        res = json.loads(out.read_text(encoding="utf-8"))
    res["meta"] = {"cache": Path(a.cache).name, "model": a.model, "traces": len(prep["seqs"]),
                   "trace_keys": [s["key"] for s in prep["seqs"]],
                   "tokens": sum(len(s["ids"]) - s["start"] for s in prep["seqs"]),
                   "seed": a.seed, "bands": a.bands, "schemes": SCHEMES,
                   "ternary": "TWN: threshold 0.7*mean|w|, s = mean kept |w|, fp16 s, per group"}
    print(f"[sweep] {len(plan)} configs on {res['meta']['traces']} traces "
          f"({res['meta']['tokens']:,} tokens)", flush=True)
    for j, cfg in enumerate(plan, 1):
        if cfg["name"] in res["configs"]:
            print(f"[sweep] {j}/{len(plan)} {cfg['name']}: done, skipped", flush=True)
            continue
        t0 = time.time()
        r = run_config(model, cfg, prep, cache, a.device, rtn_qdq, a.chunk)
        r["minutes"] = round((time.time() - t0) / 60, 2)
        res["configs"][cfg["name"]] = r
        out.write_text(json.dumps(res) + "\n", encoding="utf-8")
        s = r["summary"]
        print(f"[sweep] {j}/{len(plan)} {cfg['name']:<28} tensors {r['tensors']:>4} "
              f"params {r['params'] / 1e6:8.1f}M  KL {s['kl']:.5f}  lq</t> "
              f"{(s['lq_think_end'] or 0):+.3f}  {r['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
