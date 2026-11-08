#!/usr/bin/env python3
"""E3: rate-distortion of weight codes on real Qwen3.5-4B tensors.

    python evaluation/rate_distortion.py --model <base dir> --seqs results/fin_p1_proxy_seqs.pt \\
        --out results/fin_e3_rate_distortion.json [--resume]

FINAL_PLAN.md E3. For ~16 representative tensors (each family, three depths) it
captures the input second moment H = sum x x^T on base-model HMMT traces (the
last --seq_len tokens of --n_seqs traces, bf16 model, no upstream quantisation),
then runs every code in tools/rd_codes.py with GPTQ error feedback and records
relative output error tr(E H E^T) / tr(W H W^T) against bits per weight
(fixed-length and entropy-coded, all side information counted).

The summary interpolates each code's error at 2 / 2.5 / 3 / 3.5 bpw (log error,
linear in rate, within the measured range only) and names the best code per
family at each rate, ENTROPY-CODED (our pipeline rANS-codes every code stream)
and fixed-length. Whole-model confirmation of the top two codes with the proxy
is a separate step, not done here.

Not included: trellis-coded quantisation (QTIP). It is the most expensive code
to build; it is worth trying only if VQ shows a clear gap over scalar codes here.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "tools"))
import proxy_kl as P  # noqa: E402
import rd_codes as R  # noqa: E402

# GDN layers 4/16/28 (early/mid/late), full-attention layers 3/27.
DEFAULT_TENSORS = (
    [f"layers.{L}.{t}" for L in (4, 16, 28) for t in
     ("linear_attn.in_proj_qkv", "linear_attn.out_proj", "mlp.gate_proj", "mlp.down_proj")]
    + [f"layers.{L}.{t}" for L in (3, 27) for t in ("self_attn.q_proj", "self_attn.o_proj")])
TARGET_BPW = (2.0, 2.5, 3.0, 3.5)          # entropy-coded int4 lands at ~3.6-3.8


def configs() -> list[dict]:
    """name, quantiser factory, rotate?, feedback?, and (ECSQ-RD) the plain config
    whose code histogram sets the rate table."""
    c = []
    for b in (2, 3, 4):
        c.append({"name": f"rtn_int{b}", "q": lambda b=b: R.Affine(b), "feedback": False})
        c.append({"name": f"gptq_int{b}", "q": lambda b=b: R.Affine(b)})
        c.append({"name": f"had_gptq_int{b}", "q": lambda b=b: R.Affine(b), "rotate": True})
        c.append({"name": f"nf{b}", "q": lambda b=b: R.NF(b)})
    for b in (2, 3):
        c.append({"name": f"lloyd_row{b}", "q": lambda b=b: R.LloydRow(b)})
        c.append({"name": f"had_lloyd_row{b}", "q": lambda b=b: R.LloydRow(b), "rotate": True})
    for a in (1.6, 1.0, 0.6, 0.35):
        c.append({"name": f"ecsq_a{a}", "q": lambda a=a: R.ECSQ(a)})
        c.append({"name": f"had_ecsq_a{a}", "q": lambda a=a: R.ECSQ(a), "rotate": True})
    for a in (1.0, 0.6):
        c.append({"name": f"had_ecsq_rd_a{a}", "q": lambda a=a, t=None: R.ECSQ(a, 0.15, t),
                  "rotate": True, "rate_from": f"had_ecsq_a{a}"})
    for name, d, Ks in (("vq2_k64", 2, (64,)), ("vq2_k256", 2, (256,)),
                        ("vq4_k256", 4, (256,)), ("vq4_k4096", 4, (4096,)),
                        ("vq8_k4096", 8, (4096,)), ("rvq8_k256x2", 8, (256, 256))):
        c.append({"name": name, "q": lambda d=d, Ks=Ks: R.VQ(d, Ks)})
    for name, d, Ks in (("had_vq4_k256", 4, (256,)), ("had_vq4_k4096", 4, (4096,))):
        c.append({"name": name, "q": lambda d=d, Ks=Ks: R.VQ(d, Ks), "rotate": True})
    return c


def family(name: str) -> str:
    return name.split(".", 2)[2]


@torch.no_grad()
def capture_hessians(model, names: list[str], prep: dict, n_seqs: int, seq_len: int,
                     device: str) -> dict[str, torch.Tensor]:
    tm = P.text_model(model)
    mods = {n: tm.get_submodule(n) for n in names}
    H = {n: torch.zeros(m.in_features, m.in_features, device=device, dtype=torch.float32)
         for n, m in mods.items()}
    cnt = {"tokens": 0}

    def hook(n):
        def f(_m, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            H[n].addmm_(x.T, x)
        return f

    hs = [m.register_forward_pre_hook(hook(n)) for n, m in mods.items()]
    try:
        for s in prep["seqs"][:n_seqs]:
            ids = s["ids"][-seq_len:]
            tm(input_ids=torch.tensor([ids], device=device), use_cache=False)
            cnt["tokens"] += len(ids)
    finally:
        for h in hs:
            h.remove()
    for n in H:
        H[n] /= cnt["tokens"]
    print(f"[e3] Hessians from {cnt['tokens']:,} tokens", flush=True)
    return H


def run_tensor(W: torch.Tensor, H: torch.Tensor, cfgs: list[dict], percdamp: float,
               seed: int) -> dict:
    out, codes_of = {}, {}
    rot = R.Rotation(W.shape[1], seed=seed, device=W.device)
    Wr, Hr = rot.apply(W, H)
    for c in cfgs:
        t0 = time.time()
        Wc, Hc = (Wr, Hr) if c.get("rotate") else (W, H)
        if c.get("rate_from"):
            src = codes_of.get(c["rate_from"])
            if src is None:
                continue
            qz = c["q"](t=R.rate_table(src))
        else:
            qz = c["q"]()
        try:
            r = R.quantize(Wc, Hc, qz, percdamp=percdamp, feedback=c.get("feedback", True))
        except RuntimeError as e:                    # e.g. a degenerate factorisation
            out[c["name"]] = {"error": str(e)[:200]}
            continue
        if isinstance(qz, R.ECSQ) and not c.get("rate_from"):
            codes_of[c["name"]] = r["codes"]
        out[c["name"]] = {"rel_err": R.rel_error(Wc, r["Q"], Hc), "bpw_fixed": r["bpw_fixed"],
                          "bpw_entropy": r["bpw_entropy"], "side_bpw": r["side_bpw"],
                          "seconds": round(time.time() - t0, 1)}
        del r
    return out


def interp(points: list[tuple[float, float]], x: float) -> float | None:
    """log(err) linear in rate, inside the measured range only."""
    pts = sorted((r, e) for r, e in points if r == r and e and e > 0)
    for (r0, e0), (r1, e1) in zip(pts, pts[1:]):
        if r0 <= x <= r1 and r1 > r0:
            t = (x - r0) / (r1 - r0)
            return math.exp((1 - t) * math.log(e0) + t * math.log(e1))
    return None


def code_family(cfg_name: str) -> str:
    """Config name -> the code it is a point of (rate varies within a code)."""
    for pre in ("had_ecsq_rd", "had_ecsq", "ecsq", "had_gptq_int", "gptq_int", "rtn_int",
                "had_lloyd_row", "lloyd_row", "nf", "had_vq4", "vq2", "vq4", "vq8", "rvq8"):
        if cfg_name.startswith(pre):
            return pre.rstrip("_")
    return cfg_name


def summarise(res: dict) -> dict:
    by_fam: dict[str, dict] = {}
    for tname, r in res["tensors"].items():
        fam = family(tname)
        for rate_key in ("bpw_entropy", "bpw_fixed"):
            curves: dict[str, list] = {}
            for cname, m in r["configs"].items():
                if "rel_err" in m:
                    curves.setdefault(code_family(cname), []).append((m[rate_key], m["rel_err"]))
            for code, pts in curves.items():
                for x in TARGET_BPW:
                    e = interp(pts, x)
                    if e is not None:
                        (by_fam.setdefault(fam, {}).setdefault(rate_key, {})
                         .setdefault(str(x), {}).setdefault(code, []).append(e))
    table = {}
    for fam, rk in by_fam.items():
        for rate_key, xs in rk.items():
            for x, codes in xs.items():
                n_t = max(len(v) for v in codes.values())
                # Geometric mean over the tensors where the code reaches this rate;
                # only codes measured on every tensor of the family are ranked.
                full = {c: math.exp(sum(map(math.log, v)) / len(v)) for c, v in codes.items()
                        if len(v) == n_t}
                ranked = sorted(full.items(), key=lambda kv: kv[1])
                table.setdefault(fam, {}).setdefault(rate_key, {})[x] = ranked
    return table


def write_md(res: dict, path: Path) -> None:
    L = ["# E3 rate-distortion of weight codes (real tensors, GPTQ feedback)", "",
         f"Hessians: {res['meta']['tokens']:,} tokens of base HMMT traces. Error = "
         "tr(E H E^T)/tr(W H W^T), geometric mean over the family's tensors, at equal "
         "bits per weight (all side information counted). Lower is better.", ""]
    for rate_key, title in (("bpw_entropy", "entropy-coded rate"), ("bpw_fixed", "fixed-length rate")):
        L += [f"## {title}", ""]
        for fam, rk in res["summary"].items():
            if rate_key not in rk:
                continue
            L.append(f"**{fam}**")
            for x in map(str, TARGET_BPW):
                ranked = rk[rate_key].get(x)
                if ranked:
                    best = ranked[0][1]
                    L.append(f"- {x} bpw: " + ", ".join(
                        f"{c} {e:.4f}" + ("" if c == ranked[0][0] else f" ({e / best:.2f}x)")
                        for c, e in ranked[:6]))
            L.append("")
    L += ["## raw points (per tensor)", "", "| tensor | config | bpw entropy | bpw fixed | rel err |",
          "|---|---|---|---|---|"]
    for t, r in res["tensors"].items():
        for c, m in r["configs"].items():
            if "rel_err" in m:
                L.append(f"| {t} | {c} | {m['bpw_entropy']:.3f} | {m['bpw_fixed']:.3f} | "
                         f"{m['rel_err']:.5f} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--seqs", required=True, help="proxy_kl prepare output (token ids)")
    ap.add_argument("--tensors", nargs="*", default=list(DEFAULT_TENSORS))
    ap.add_argument("--n_seqs", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=4096)
    ap.add_argument("--percdamp", type=float, default=0.05)
    ap.add_argument("--only", default=None, help="comma list of config names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    out = Path(a.out)
    res = {"meta": {}, "tensors": {}}
    if a.resume and out.exists():
        res = json.loads(out.read_text(encoding="utf-8"))
    cfgs = configs()
    if a.only:
        keep = set(a.only.split(","))
        cfgs = [c for c in cfgs if c["name"] in keep]
    todo = [t for t in a.tensors if t not in res["tensors"]]
    if todo:
        prep = torch.load(a.seqs, weights_only=False)
        if isinstance(prep.get("seqs"), dict):        # a proxy base cache holds its prep
            prep = prep["seqs"]
        model = P.load_model(a.model, a.device)
        H = capture_hessians(model, todo, prep, a.n_seqs, a.seq_len, a.device)
        tm = P.text_model(model)
        res["meta"] = {"model": a.model, "n_seqs": a.n_seqs, "seq_len": a.seq_len,
                       "tokens": sum(len(s["ids"][-a.seq_len:]) for s in prep["seqs"][:a.n_seqs]),
                       "percdamp": a.percdamp, "configs": [c["name"] for c in cfgs]}
        for i, t in enumerate(todo):
            W = tm.get_submodule(t).weight.detach().float()
            t0 = time.time()
            r = run_tensor(W, H.pop(t), cfgs, a.percdamp, seed=i)
            res["tensors"][t] = {"shape": list(W.shape), "configs": r,
                                 "minutes": round((time.time() - t0) / 60, 1)}
            res["summary"] = summarise(res)
            out.write_text(json.dumps(res) + "\n", encoding="utf-8")
            print(f"[e3] {i + 1}/{len(todo)} {t} {list(W.shape)} "
                  f"{res['tensors'][t]['minutes']} min", flush=True)
        del model
    res["summary"] = summarise(res)
    out.write_text(json.dumps(res) + "\n", encoding="utf-8")
    write_md(res, out.with_suffix(".md"))
    print((out.with_suffix(".md")).read_text(encoding="utf-8")[:6000])


if __name__ == "__main__":
    main()
