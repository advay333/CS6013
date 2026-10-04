#!/usr/bin/env python3
"""Bit allocation from measured sensitivity: a multiple-choice knapsack.

    python tools/allocate_bits.py --sweep results/w07s_sweep_*.json --target_pct 20 \\
        --options int2,int3,int4 --embed int3_g64 --keep_rows data/vocab/v2/keep_ids_usage.json \\
        --out data/recipes/a20_sweep.json

Each UNIT (a weight family in one depth band, exactly the units of
evaluation/sensitivity_sweep.py) gets one storage option. Its COST is priced
per tensor with tools/predict_budget.py's codec-exact byte accounting; its
LOSS is the KL the sweep measured when that unit alone was quantised that way.
Minimising the summed loss under the byte budget is a multiple-choice
knapsack, solved exactly by dynamic programming over a 1 MiB cost grid.

Assumption to check, not to trust: unit losses add. The sweep reports the
whole-model KL against the sum of its unit KLs; the allocation is then
validated by building it (GPTQ) and scoring it with the proxy.

The emitted recipe keeps the base recipe's pinned rules (DeltaNet control
tensors, norms) first, then one explicit rule per tensor of each unit, then
the embedding. It is re-priced with predict_budget before it is written, and
the tool refuses to write a recipe over target minus margin.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "Week07" / "Compression_20" / "Submission01"
BASE_RECIPE = CODE / "compression" / "techniques" / "gptqv2" / "recipes" / "w3g128_flat.json"
MANIFEST = ROOT / "tests" / "fixtures" / "qwen35_4b_tensors.json"
MIB = 2 ** 20

sys.path.insert(0, str(ROOT / "evaluation"))
from sensitivity_sweep import FAMILIES  # noqa: E402

LAYER_FAMILIES = [f for f in FAMILIES if f != "embed"]
SCHEME_OF = {          # option name -> recipe scheme (the sweep's g128 formats)
    "int2": {"kind": "int", "bits": 2, "group_size": 128},
    "int3": {"kind": "int", "bits": 3, "group_size": 128},
    "int4": {"kind": "int", "bits": 4, "group_size": 128},
    "int8": {"kind": "int", "bits": 8, "group_size": 128},
    "tern": {"kind": "ternary", "group_size": 128},
}


def load_pb():
    spec = importlib.util.spec_from_file_location("predict_budget", ROOT / "tools" / "predict_budget.py")
    pb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pb)
    return pb


def parse_band(label: str) -> tuple[int, int]:
    lo, hi = label[1:].split("-")
    return int(lo), int(hi) + 1


def load_sweep(paths: list[str]) -> dict[str, float]:
    kl = {}
    for p in paths:
        for f in glob.glob(p):
            for name, c in json.loads(Path(f).read_text(encoding="utf-8"))["configs"].items():
                kl[name] = c["summary"]["kl"]
    if not kl:
        raise SystemExit(f"no sweep results in {paths}")
    return kl


def units_from_sweep(kl: dict[str, float], options: list[str]) -> list[dict]:
    """[{family, band (lo, hi), loss: {option: kl}}] for every unit measured at
    every option. A unit missing an option is an error, not a silent gap."""
    bands = sorted({parse_band(n.split("/")[2]) for n in kl if n.count("/") == 2})
    units, missing = [], []
    for fam in LAYER_FAMILIES:
        for lo, hi in bands:
            loss = {}
            for o in options:
                name = f"{o}/{fam}/L{lo}-{hi - 1}"
                if name not in kl:
                    missing.append(name)
                else:
                    loss[o] = kl[name]
            units.append({"family": fam, "band": (lo, hi), "loss": loss})
    if missing:
        raise SystemExit(f"sweep is missing {len(missing)} configs, e.g. {missing[:4]}")
    return units


def unit_tensors(shapes: dict, fam: str, band: tuple[int, int]) -> list[str]:
    import re
    out = []
    for n in shapes:
        if not n.startswith("model.language_model.layers.") or not n.endswith(FAMILIES[fam]):
            continue
        i = int(re.search(r"\.layers\.(\d+)\.", n).group(1))
        if band[0] <= i < band[1]:
            out.append(n)
    return sorted(out)


def option_cost(pb, mod, shapes: dict, tensors: list[str], option: str, awq: bool,
                entropy: dict | None = None) -> int:
    s = SCHEME_OF[option]
    total = 0
    for n in tensors:
        shp = shapes[n]
        if s["kind"] == "ternary":
            b = pb.ternary_bytes(shp, s["group_size"])
        else:
            b = pb.quantized_bytes(shp, s["bits"], s["group_size"], mod["packed_numel"],
                                   entropy)
            if awq:
                b += 2 * shp[-1]
        total += b
    return total


def knapsack(units: list[dict], costs: list[dict], budget: int, grid: int = MIB) -> list[str]:
    """Exact DP: choose one option per unit minimising total loss with total
    cost (rounded UP to the grid, so the true cost never exceeds the DP's)
    within budget. Returns the chosen option per unit."""
    cap = budget // grid
    INF = float("inf")
    best = [0.0] + [INF] * cap            # best[c] = min loss with grid cost exactly c
    choice: list[list] = []
    for u, cost in zip(units, costs):
        nxt = [INF] * (cap + 1)
        arg = [None] * (cap + 1)
        for o, loss in u["loss"].items():
            c = -(-cost[o] // grid)
            for used in range(cap - c + 1):
                if best[used] == INF:
                    continue
                v = best[used] + loss
                if v < nxt[used + c]:
                    nxt[used + c], arg[used + c] = v, (o, used)
        choice.append(arg)
        best = nxt
    end = min(range(cap + 1), key=lambda c: best[c])
    if best[end] == INF:
        raise SystemExit("no allocation fits the budget with these options")
    picked = []
    for arg in reversed(choice):
        o, end = arg[end]
        picked.append(o)
    return picked[::-1]


def build_recipe(base: dict, units, picked, shapes, embed_scheme: dict, name: str,
                 target: float, note: str) -> dict:
    pinned = [r for r in base["rules"] if r["scheme"].get("kind") == "keep"]
    rules = list(pinned)
    for u, o in zip(units, picked):
        for n in unit_tensors(shapes, u["family"], u["band"]):
            rules.append({"match": "*" + n[len("model.language_model."):],
                          "scheme": dict(SCHEME_OF[o])})
    rules += [{"match": "*embed_tokens.weight", "scheme": embed_scheme},
              {"match": "*lm_head.weight", "scheme": embed_scheme}]
    return {"name": name, "target_pct": target, "note": note, "keep_below": base["keep_below"],
            "default": {"kind": "int", "bits": 3, "group_size": 128}, "rules": rules}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sweep", nargs="+", required=True, help="sweep result files (globs ok)")
    ap.add_argument("--target_pct", type=float, required=True)
    ap.add_argument("--margin_pct", type=float, default=0.25)
    ap.add_argument("--options", default="int2,int3,int4")
    ap.add_argument("--embed", default="int3_g64", help="intN_gG for the tied embedding")
    ap.add_argument("--embed_options", default=None,
                    help="e.g. int3,int4: the knapsack also chooses the embedding's bits "
                         "(group size from --embed; loss from the sweep's g128 embed configs, "
                         "an upper bound for g64)")
    ap.add_argument("--keep_rows", default=None, help="vocabulary keep set for the embedding")
    ap.add_argument("--awq", action="store_true", help="charge AWQ pre-scales (upper bound)")
    ap.add_argument("--entropy", default=None,
                    help="Track 1: cost integer codes rANS-coded at these bits/code, e.g. "
                         "3=2.61,4=3.65 (estimates: leave margin, the pipeline's size check "
                         "on the real artifact is the gate)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    pb = load_pb()
    mod = pb._import_from(CODE)
    entropy = pb.parse_entropy(a.entropy)
    shapes = pb.shapes_from_manifest(MANIFEST)
    options = a.options.split(",")
    sweep = load_sweep(a.sweep)
    units = units_from_sweep(sweep, options)
    costs = [{o: option_cost(pb, mod, shapes, unit_tensors(shapes, u["family"], u["band"]), o,
                             a.awq, entropy) for o in options} for u in units]

    bits, gs = a.embed[3:].split("_g")
    embed = {"kind": "int", "bits": int(bits), "group_size": int(gs)}
    if a.keep_rows:
        embed["keep_rows"] = str(Path(a.keep_rows).resolve())
    n_layer_units = len(units)
    if a.embed_options:
        # The embedding as one more knapsack unit, priced at the KEPT rows.
        ename = "model.language_model.embed_tokens.weight"
        rows = (len(json.loads(Path(a.keep_rows).read_text(encoding="utf-8"))["ids"])
                if a.keep_rows else shapes[ename][0])
        eshape = (rows, shapes[ename][1])
        eopts = a.embed_options.split(",")
        units.append({"family": "embed", "band": None,
                      "loss": {o: sweep[f"{o}/embed"] for o in eopts}})
        costs.append({o: pb.quantized_bytes(eshape, SCHEME_OF[o]["bits"], int(gs),
                                            mod["packed_numel"], entropy)
                      + (4 * rows + 2 * eshape[1] if a.keep_rows else 0) for o in eopts})

    def split(choice):
        """(layer-unit options, embedding scheme) for a full choice vector."""
        e = dict(embed, bits=SCHEME_OF[choice[-1]]["bits"]) if a.embed_options else embed
        return choice[:n_layer_units], e

    base = json.loads(BASE_RECIPE.read_text(encoding="utf-8"))
    # Fixed cost = everything that is not a unit: price a recipe with every
    # unit at its cheapest option, and subtract those units' cost.
    cheapest = [min(c, key=c.get) for c in costs]
    lay, emb = split(cheapest)
    probe = build_recipe(base, units[:n_layer_units], lay, shapes, emb, "probe", a.target_pct, "")
    probe_path = Path(a.out).with_suffix(".probe.json")
    probe_path.parent.mkdir(parents=True, exist_ok=True)
    probe_path.write_text(json.dumps(probe), encoding="utf-8")
    shp, extra = pb.transform_shapes(shapes, None, None)
    fixed = pb.price(mod["load_recipe"](probe_path), shp, mod, awq=a.awq,
                     entropy=entropy)["text_bytes"] \
        - sum(c[o] for c, o in zip(costs, cheapest))
    probe_path.unlink()
    limit = int((a.target_pct - a.margin_pct) / 100 * mod["denominator_gib"] * 2 ** 30)
    choice = knapsack(units, costs, limit - fixed)
    loss = sum(u["loss"][o] for u, o in zip(units, choice))
    picked, embed = split(choice)
    units = units[:n_layer_units]

    name = a.name or Path(a.out).stem
    note = (f"Allocated by tools/allocate_bits.py from {', '.join(a.sweep)}: multiple-choice "
            f"knapsack over {len(units)} units x {options}"
            f"{' + the embedding over ' + a.embed_options if a.embed_options else ''}, loss = "
            f"measured unit KL, cost = codec-exact bytes"
            f"{' incl. AWQ pre-scales' if a.awq else ''}"
            f"{f', codes priced rANS-coded at {entropy} bits/code (Track 1)' if entropy else ''}.")
    recipe = build_recipe(base, units, picked, shapes, embed, name, a.target_pct, note)
    out = Path(a.out)
    out.write_text(json.dumps(recipe, indent=1) + "\n", encoding="utf-8", newline="\n")
    res = pb.price(mod["load_recipe"](out), shp, mod, awq=a.awq, entropy=entropy)
    frac = 100 * res["size_frac"]
    print(f"{'family':<10}" + "".join(f"  L{lo}-{hi - 1:<5}" for lo, hi in
                                       sorted({u['band'] for u in units})))
    for fam in LAYER_FAMILIES:
        row = [o for u, o in zip(units, picked) if u["family"] == fam]
        print(f"{fam:<10}" + "".join(f"  {o:<8}" for o in row))
    kept = (f" rows {len(json.loads(Path(a.keep_rows).read_text())['ids'])}" if a.keep_rows else "")
    print(f"\nembedding int{embed['bits']}_g{embed['group_size']}{kept}"
          f"{' (chosen by the knapsack)' if a.embed_options else ''}"
          f"\npredicted sum of unit KL {loss:.5f}   size {frac:.3f}% (limit "
          f"{a.target_pct - a.margin_pct:.2f}%)   -> {out}")
    if frac > a.target_pct - a.margin_pct:
        out.unlink()
        raise SystemExit("re-priced recipe is over the limit; not written")


if __name__ == "__main__":
    main()
