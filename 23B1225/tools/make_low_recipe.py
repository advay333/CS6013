#!/usr/bin/env python3
"""A lower-rate rot_ecsq recipe (the 10% builds) derived from an ecsq recipe's per-tensor bits.

    python tools/make_low_recipe.py \\
        --base_recipe Final/Compression_20/Submission01/compression/techniques/gptqv2/recipes/a20_ecsq_eq.json \\
        --mode shift --mean 1.67 --out <recipe.json> [--floor 1.2] [--ceil 4.0] [--target_pct 10]

Final phase, 10% step 1. The base recipe's exact-name `{"kind": "ecsq", "bpw": b}` rules
(a20_ecsq_eq: the 200 decoder linears at the bits W08 S02's sensitivity-sweep allocation
spent on them) get new bits with the NUMEL-WEIGHTED mean over those tensors = --mean:

  flat   every tensor at --mean (ignores the base allocation)
  scale  b * s                  (keeps the ratios; int4-sized tensors gain most)
  shift  b - d                  (keeps the differences: what rate-distortion theory keeps when
                                 the total rate changes, D ~ 2^-2R per tensor)

each clamped to [--floor, --ceil] with s / d solved so the clamped mean still hits --mean.
--floor 1.2 is a quality floor: relative Frobenius error 0.60 at 1.2 bpw, 0.69 at 1.0 (RTN, real
tensors), and GPTQv2's error feedback lifts it further (0.81 at 1.0 bpw on a real down_proj).
Every other rule (embedding rows, kept control tensors) and the default stay as they are, so
builds made from one base recipe differ only in the linears' bits. Tensor sizes come from
tests/fixtures/qwen35_4b_tensors.json (--shapes).
"""

from __future__ import annotations

import argparse
import json
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SHAPES = ROOT / "tests" / "fixtures" / "qwen35_4b_tensors.json"
MODES = ("flat", "scale", "shift")


def ecsq_rules(recipe: dict) -> list[dict]:
    return [r for r in recipe.get("rules", []) if r.get("scheme", {}).get("kind") == "ecsq"]


def mean_bpw(bits: dict[str, float], numel: dict[str, int]) -> float:
    n = sum(numel[k] for k in bits)
    return sum(bits[k] * numel[k] for k in bits) / n


def assign(base: dict[str, float], numel: dict[str, int], mode: str, mean: float,
           floor: float, ceil: float) -> dict[str, float]:
    """New bits per tensor: `mode` applied to `base`, clamped, numel-weighted mean = `mean`."""
    if not floor <= mean <= ceil:
        raise ValueError(f"mean {mean} outside [{floor}, {ceil}]")
    if mode == "flat":
        return {k: mean for k in base}
    clamp = lambda x: min(max(x, floor), ceil)  # noqa: E731
    f = (lambda p: {k: clamp(b * p) for k, b in base.items()}) if mode == "scale" else \
        (lambda p: {k: clamp(b - p) for k, b in base.items()})
    # mean_bpw(f(p)) is monotone in p (increasing for scale, decreasing for shift): bisect
    lo, hi = (1e-6, 1e3) if mode == "scale" else (-1e3, 1e3)
    for _ in range(200):
        mid = (lo + hi) / 2
        m = mean_bpw(f(mid), numel)
        if (m < mean) == (mode == "scale"):
            lo = mid
        else:
            hi = mid
    out = f((lo + hi) / 2)
    if abs(mean_bpw(out, numel) - mean) > 1e-6:
        raise ValueError(f"cannot reach mean {mean} in [{floor}, {ceil}] with mode {mode}")
    return out


def build(base_recipe: dict, shapes: dict, mode: str, mean: float, floor: float = 1.2,
          ceil: float = 4.0, target_pct: float = 10.0, name: str | None = None) -> dict:
    rules = ecsq_rules(base_recipe)
    if not rules:
        raise SystemExit("the base recipe has no ecsq rules")
    for r in rules:
        if r["match"] not in shapes:
            raise SystemExit(f"{r['match']}: not an exact tensor name in the shapes manifest")
    numel = {r["match"]: prod(shapes[r["match"]]["shape"]) for r in rules}
    base = {r["match"]: float(r["scheme"]["bpw"]) for r in rules}
    new = assign(base, numel, mode, mean, floor, ceil)
    new_rules = [{"match": r["match"], "scheme": {**r["scheme"], "bpw": round(new[r["match"]], 4)}}
                 for r in rules]
    keep = [r for r in base_recipe.get("rules", []) if r.get("scheme", {}).get("kind") != "ecsq"]
    out = {k: v for k, v in base_recipe.items() if k not in ("rules", "name", "note", "target_pct")}
    out["target_pct"] = target_pct
    out["name"] = name or f"a10_ecsq_{mode}_{mean:g}".replace(".", "p")
    rounded = {r["match"]: r["scheme"]["bpw"] for r in new_rules}
    out["note"] = (f"rot_ecsq on the {len(rules)} decoder linears, {mode} of "
                   f"{base_recipe.get('name')}'s per-tensor bits (mean {mean_bpw(base, numel):.4f}) to a "
                   f"numel-weighted mean of {mean_bpw(rounded, numel):.4f} bpw, clamped to "
                   f"[{floor}, {ceil}] (range {min(rounded.values()):.3f}-{max(rounded.values()):.3f}); "
                   f"everything else as in {base_recipe.get('name')}. tools/make_low_recipe.py")
    out["rules"] = new_rules + keep
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base_recipe", required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--mean", type=float, required=True, help="numel-weighted mean bpw of the linears")
    ap.add_argument("--floor", type=float, default=1.2)
    ap.add_argument("--ceil", type=float, default=4.0)
    ap.add_argument("--target_pct", type=float, default=10.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--shapes", default=str(DEFAULT_SHAPES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = json.loads(Path(a.base_recipe).read_text(encoding="utf-8"))
    shapes = json.loads(Path(a.shapes).read_text(encoding="utf-8"))["tensors"]
    rec = build(base, shapes, a.mode, a.mean, a.floor, a.ceil, a.target_pct, a.name)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(rec["note"])


if __name__ == "__main__":
    main()
