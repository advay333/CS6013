#!/usr/bin/env python3
"""E7: does a finer, gradient-based bit allocation beat our per-band KL sweep?

    python evaluation/fisher_alloc.py --model <base dir> --cache artifacts/fin_p1_proxy_base.pt \\
        --code Final/Compression_20/Submission01 \\
        --recipe Final/.../recipes/a20_sweep.json --out results/fin_e7_fisher_alloc.json

FINAL_PLAN.md E7. Our allocation (Week07 Run 2A -> allocate_bits.py -> a20_sweep)
gives one bit width to each weight family in each quarter of the depth, chosen
from the proxy KL of quantising that unit alone. The alternative: a diagonal
Fisher estimate of each weight's importance,

    loss increase of quantising W at b bits  ~  sum F (W - Q_b(W))^2,
    F = E[g^2], g = d NLL / d W on base-model HMMT traces,

summed over 256-row TILES (rows = output channels), and a multiple-choice
knapsack over the tiles. Both sides are compared AT EQUAL BYTES (the budget is
what a20_sweep's own int3/int4 assignment costs on these tensors), quantised the
same way (round-to-nearest, g128, every decoder linear weight; embedding and
DeltaNet control tensors untouched, i.e. bf16), and scored with the proxy.

Allocations:
  sweep_band      a20_sweep's assignment (the method we ship)
  fisher_band     Fisher losses summed per family x depth band, knapsack
  fisher_tensor   per tensor
  fisher_tile     per 256-row tile
  ..._b34 / _b234  option menus {int3, int4} (what the sweep chose from) and
                   {int2, int3, int4}
  flat_int3       everything int3 (cheaper than the budget; a reference)
fisher_band vs sweep_band isolates the SIGNAL (gradient vs measured KL);
fisher_tile vs fisher_band isolates the GRANULARITY.

Row-tiled bit widths are not a codec yet (affine_int_rows stores one row subset);
this measures whether building one is worth it.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import proxy_kl as P  # noqa: E402
from sensitivity_sweep import FAMILIES, load_rtn_qdq, select_traces  # noqa: E402

TILE = 256
GROUP = 128
BITS = (2, 3, 4)
_LAYER = re.compile(r"\.layers\.(\d+)\.")


def int_bytes(numel: int, bits: int, group: int = GROUP) -> float:
    return numel * bits / 8 + numel / group * (2 + bits / 8)


def target_names(model) -> list[str]:
    suf = tuple(s for f, ss in FAMILIES.items() if f != "embed" for s in ss)
    return [n for n, p in model.named_parameters()
            if "language_model" in n and p.ndim == 2 and n.endswith(suf)]


def family_of(name: str) -> str:
    return next(f for f, ss in FAMILIES.items() if name.endswith(ss))


def band_of(name: str, n_layers: int, bands: int = 4) -> int:
    L = int(_LAYER.search(name).group(1))
    return min(L // max(1, n_layers // bands), bands - 1)


def recipe_bits(recipe: dict, name: str) -> int:
    for r in recipe.get("rules", []):
        if fnmatch.fnmatch(name, r["match"]):
            s = r["scheme"]
            break
    else:
        s = recipe["default"]
    assert s["kind"] == "int" and s.get("group_size", GROUP) == GROUP, (name, s)
    return s["bits"]


# ------------------------------------------------------------------ knapsack
def knapsack(units: list[dict], budget: float, menu: tuple[int, ...]) -> dict:
    """Multiple-choice knapsack: each unit {loss: {b: x}, cost: {b: y}} gets one b.
    Lagrangian relaxation (bisection on lambda) then greedy upgrades with the
    leftover budget by best loss reduction per byte. Returns {unit index: b}."""
    def pick(lam):
        return [min(menu, key=lambda b: (u["loss"][b] + lam * u["cost"][b], -b)) for u in units]

    def cost(ch):
        return sum(u["cost"][b] for u, b in zip(units, ch))

    lo, hi = 0.0, 1.0
    while cost(pick(hi)) > budget and hi < 1e30:
        hi *= 4
    if cost(pick(hi)) > budget:
        raise ValueError("budget below the cheapest assignment")
    for _ in range(100):
        mid = (lo + hi) / 2
        if cost(pick(mid)) > budget:
            lo = mid
        else:
            hi = mid
    ch = pick(hi)
    left = budget - cost(ch)
    while True:
        best = None
        for i, (u, b) in enumerate(zip(units, ch)):
            for nb in menu:
                dc = u["cost"][nb] - u["cost"][b]
                dl = u["loss"][b] - u["loss"][nb]
                if dc > 0 and dc <= left and dl > 0 and (best is None or dl / dc > best[0]):
                    best = (dl / dc, i, nb, dc)
        if best is None:
            break
        _, i, nb, dc = best
        ch[i], left = nb, left - dc
    return dict(enumerate(ch))


# ------------------------------------------------------------------ Fisher
def fisher(model, names: list[str], prep: dict, n_seqs: int, seq_len: int, device: str) -> dict:
    """E[g^2] per weight (fp32), g of the mean completion NLL of one sequence."""
    params = dict(model.named_parameters())
    for p in model.parameters():
        p.requires_grad_(False)
    for n in names:
        params[n].requires_grad_(True)
    F = {n: torch.zeros_like(params[n], dtype=torch.float32) for n in names}
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    tm = P.text_model(model)
    Wf = model.lm_head.weight.detach().float()             # tied head, not a target
    used = 0
    for s in prep["seqs"][:n_seqs]:
        ids, start = s["ids"], s["start"]
        cut = max(0, len(ids) - seq_len)
        ids = ids[cut:]
        st = max(1, start - cut)
        x = torch.tensor([ids], device=device)
        h = tm(input_ids=x, use_cache=False).last_hidden_state[0]
        tgt = x[0, st:]
        hs = h[st - 1:-1]
        loss = 0.0
        for c in range(0, len(tgt), 1024):
            lg = hs[c:c + 1024].float() @ Wf.T
            loss = loss + torch.nn.functional.cross_entropy(lg, tgt[c:c + 1024], reduction="sum")
        (loss / len(tgt)).backward()
        for n in names:
            g = params[n].grad
            F[n].add_(g.float().pow(2))
            params[n].grad = None
        used += 1
    model.gradient_checkpointing_disable()
    model.eval()
    for n in names:
        F[n] /= used
        params[n].requires_grad_(False)
    return F


@torch.no_grad()
def tile_scores(W: torch.Tensor, F: torch.Tensor, rtn_qdq) -> dict[int, torch.Tensor]:
    """{b: [tiles]} predicted loss of each 256-row tile at int-b g128."""
    out = {}
    W32 = W.float()
    rows = W.shape[0]
    for b in BITS:
        d2 = (rtn_qdq(W32, b, GROUP) - W32).pow(2) * F
        out[b] = torch.stack([d2[i:i + TILE].sum() for i in range(0, rows, TILE)]).double().cpu()
    return out


# ------------------------------------------------------------------ allocations
def build_units(info: dict, level: str, n_layers: int) -> tuple[list[dict], list[list]]:
    """Group tiles into units. Returns units and, per unit, its (tensor, tile) members."""
    groups: dict = {}
    for name, t in info.items():
        for k in range(len(t["rows_per_tile"])):
            key = {"tile": (name, k), "tensor": name,
                   "band": (family_of(name), band_of(name, n_layers))}[level]
            groups.setdefault(key, []).append((name, k))
    units, members = [], []
    for key, mem in groups.items():
        loss = {b: sum(float(info[n]["scores"][b][k]) for n, k in mem) for b in BITS}
        cost = {b: sum(int_bytes(info[n]["rows_per_tile"][k] * info[n]["cols"], b) for n, k in mem)
                for b in BITS}
        units.append({"key": str(key), "loss": loss, "cost": cost})
        members.append(mem)
    return units, members


def assignment_from(units, members, choice) -> dict[str, list[int]]:
    """{tensor: bits per tile}."""
    out: dict[str, dict[int, int]] = {}
    for i, mem in enumerate(members):
        for n, k in mem:
            out.setdefault(n, {})[k] = choice[i]
    return {n: [d[k] for k in sorted(d)] for n, d in out.items()}


def alloc_stats(assign: dict, info: dict) -> dict:
    nbytes = pred = 0.0
    hist = {b: 0 for b in BITS}
    for n, bits in assign.items():
        for k, b in enumerate(bits):
            numel = info[n]["rows_per_tile"][k] * info[n]["cols"]
            nbytes += int_bytes(numel, b)
            pred += float(info[n]["scores"][b][k])
            hist[b] += numel
    tot = sum(hist.values())
    return {"bytes": nbytes, "pred_fisher_loss": pred,
            "param_share": {f"int{b}": hist[b] / tot for b in BITS}}


@torch.no_grad()
def apply_assignment(model, assign: dict, rtn_qdq) -> dict[str, torch.Tensor]:
    params = dict(model.named_parameters())
    saved = {}
    for n, bits in assign.items():
        p = params[n]
        saved[n] = p.detach().clone()
        W = p.detach().float()
        Q = torch.empty_like(W)
        for b in set(bits):
            Qb = rtn_qdq(W, b, GROUP)
            for k, bk in enumerate(bits):
                if bk == b:
                    Q[k * TILE:(k + 1) * TILE] = Qb[k * TILE:(k + 1) * TILE]
        p.copy_(Q.to(p.dtype))
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--code", required=True)
    ap.add_argument("--recipe", required=True, help="the band allocation to compare (a20_sweep)")
    ap.add_argument("--fisher_seqs", type=int, default=32)
    ap.add_argument("--fisher_len", type=int, default=4096)
    ap.add_argument("--traces", type=int, default=24, help="proxy traces for scoring")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    rtn_qdq = load_rtn_qdq(Path(a.code).resolve())
    recipe = json.loads(Path(a.recipe).read_text(encoding="utf-8"))
    out = Path(a.out)
    res = {"meta": {}, "allocations": {}}
    if a.resume and out.exists():
        res = json.loads(out.read_text(encoding="utf-8"))
    cache = torch.load(a.cache, weights_only=False)
    model = P.load_model(a.model, a.device)
    names = target_names(model)
    n_layers = 1 + max(int(_LAYER.search(n).group(1)) for n in names)
    params = dict(model.named_parameters())

    # Fisher on traces the proxy will NOT score (no fitting on the test traces).
    prep = select_traces(cache, a.traces, 0)
    scored = {s["key"] for s in prep["seqs"]}
    fit = [s for s in cache["seqs"]["seqs"] if s["key"] not in scored]
    disjoint = bool(fit)
    fit_prep = {**cache["seqs"], "seqs": fit if fit else cache["seqs"]["seqs"]}
    sc_path = out.with_suffix(".scores.pt")
    if sc_path.exists():
        info = torch.load(sc_path, weights_only=False)
    else:
        t0 = time.time()
        F = fisher(model, names, fit_prep, a.fisher_seqs, a.fisher_len, a.device)
        info = {}
        for n in names:
            W = params[n].detach()
            rows = W.shape[0]
            info[n] = {"cols": W.shape[1],
                       "rows_per_tile": [min(TILE, rows - i) for i in range(0, rows, TILE)],
                       "scores": tile_scores(W, F.pop(n), rtn_qdq)}
        torch.save(info, sc_path)
        res["meta"]["fisher_minutes"] = round((time.time() - t0) / 60, 1)
        del F
        torch.cuda.empty_cache()

    sweep = {n: [recipe_bits(recipe, n)] * len(info[n]["rows_per_tile"]) for n in names}
    budget = alloc_stats(sweep, info)["bytes"]
    allocs = {"sweep_band": sweep,
              "flat_int3": {n: [3] * len(info[n]["rows_per_tile"]) for n in names}}
    for level in ("band", "tensor", "tile"):
        units, members = build_units(info, level, n_layers)
        for menu in ((3, 4), (2, 3, 4)):
            ch = knapsack(units, budget, menu)
            allocs[f"fisher_{level}_b{''.join(map(str, menu))}"] = assignment_from(units, members, ch)

    res["meta"].update({"fisher_traces_disjoint_from_scored": disjoint,
                        "fisher_seqs_used": min(a.fisher_seqs, len(fit_prep["seqs"])),
                        "tensors": len(names), "budget_bytes": budget, "tile_rows": TILE,
                        "fisher_seqs": a.fisher_seqs, "fisher_len": a.fisher_len,
                        "traces": len(prep["seqs"]), "recipe": Path(a.recipe).name})
    for name, assign in allocs.items():
        st = alloc_stats(assign, info)
        if name in res["allocations"]:
            continue
        t0 = time.time()
        saved = apply_assignment(model, assign, rtn_qdq)
        try:
            per = P.cand_pass(model, prep, cache, a.device)
        finally:
            with torch.no_grad():
                for n, w in saved.items():
                    params[n].copy_(w)
        s = P.summarise(per)
        res["allocations"][name] = {**st, "summary": s,
                                    "per_trace_kl": {k: v["kl"] for k, v in per.items()},
                                    "minutes": round((time.time() - t0) / 60, 2)}
        out.write_text(json.dumps(res) + "\n", encoding="utf-8")
        print(f"[e7] {name:<20} {st['bytes'] / 2 ** 30:.3f} GiB  pred {st['pred_fisher_loss']:.4e}  "
              f"KL {s['kl']:.5f}  kl_last256 {s['kl_last256']:.5f}  "
              f"{res['allocations'][name]['minutes']} min", flush=True)

    ref = res["allocations"]["sweep_band"]["per_trace_kl"]
    md = ["# E7 bit allocation: per-band KL sweep vs Fisher (band / tensor / tile)", "",
          f"RTN g128 on {res['meta']['tensors']} decoder linear tensors, embedding bf16; "
          f"budget = a20_sweep's own bytes on them ({budget / 2 ** 30:.3f} GiB). "
          f"{res['meta']['traces']} proxy traces. 'better' = traces with lower KL than sweep_band.", "",
          "| allocation | GiB | int2/int3/int4 share | Fisher-predicted loss | KL | kl_last256 | "
          "better vs sweep |", "|---|---|---|---|---|---|---|"]
    for name, r in res["allocations"].items():
        sh = r["param_share"]
        better = sum(r["per_trace_kl"][k] < ref[k] for k in ref)
        md.append(f"| {name} | {r['bytes'] / 2 ** 30:.3f} | {sh['int2']:.2f}/{sh['int3']:.2f}/"
                  f"{sh['int4']:.2f} | {r['pred_fisher_loss']:.4e} | {r['summary']['kl']:.5f} | "
                  f"{r['summary']['kl_last256']:.5f} | {better}/{len(ref)} |")
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
