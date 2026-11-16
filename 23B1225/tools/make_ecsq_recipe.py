#!/usr/bin/env python3
"""An ecsq recipe that spends EXACTLY what a compressed artifact spends, tensor by tensor.

    python tools/make_ecsq_recipe.py --base_recipe <recipe.json> \\
        --meta <artifact>/compression_config.json \\
        --weights <artifact>/model.safetensors  (or a saved header .json) \\
        --out <recipe_ecsq.json> [--scale 1.0] [--lam 0.0]

Phase 2 step 2 (FINAL_PLAN.md M-B1/M-B2). For every decoder-linear entry the artifact
stored with an integer codec (affine_int*, rans_affine_int*, ternary - NOT the
row-subset embedding), the target is that entry's stored bits per weight with every
field counted (codes, scales, zero points, AWQ pre-scales, rANS states and tables),
times --scale. The new recipe is those per-tensor rules first, then the base
recipe's rules (embedding, kept tensors) and default, so a build with it differs from
the artifact only in the code of those tensors, at (nearly) the same bytes.
"""

from __future__ import annotations

import argparse
import json
import struct
from math import prod
from pathlib import Path

INT_CODECS = ("affine_int", "affine_int_awq", "rans_affine_int", "rans_affine_int_awq", "ternary")


def header(path: Path) -> dict:
    """safetensors header {key: {dtype, shape, data_offsets}} from the weights file,
    or from a header .json saved from one."""
    if path.suffix == ".json":
        h = json.loads(path.read_text(encoding="utf-8"))
    else:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    return h


def entry_bytes(h: dict) -> dict[str, int]:
    out: dict[str, int] = {}
    for k, v in h.items():
        name = k.split("::")[0]
        out[name] = out.get(name, 0) + v["data_offsets"][1] - v["data_offsets"][0]
    return out


def build(base_recipe: dict, meta: dict, h: dict, scale: float = 1.0, lam: float = 0.0) -> dict:
    sizes = entry_bytes(h)
    rules, total_b, total_n = [], 0, 0
    for name, e in meta["entries"].items():
        if e["codec"] not in INT_CODECS or ".layers." not in name or "visual" in name:
            continue
        numel = prod(e["params"]["shape"])
        bpw = 8 * sizes[name] / numel
        scheme = {"kind": "ecsq", "bpw": round(bpw * scale, 4)}
        if lam > 0:
            scheme["lam"] = lam
        rules.append({"match": name, "scheme": scheme})
        total_b += sizes[name]
        total_n += numel
    if not rules:
        raise SystemExit("no integer-coded decoder entries in this artifact")
    out = {k: v for k, v in base_recipe.items() if k not in ("rules", "name", "note")}
    out["name"] = f"{base_recipe.get('name', 'recipe')}_ecsq"
    out["note"] = (f"rot_ecsq on the {len(rules)} decoder linears at the per-tensor bits the "
                   f"source artifact spent x {scale} (mean {8 * total_b / total_n:.4f} bpw, "
                   f"{total_b / 2 ** 20:.1f} MiB); everything else as in "
                   f"{base_recipe.get('name')}. tools/make_ecsq_recipe.py")
    out["rules"] = rules + list(base_recipe.get("rules", []))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base_recipe", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.0)
    a = ap.parse_args()
    base = json.loads(Path(a.base_recipe).read_text(encoding="utf-8"))
    meta = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    rec = build(base, meta, header(Path(a.weights)), a.scale, a.lam)
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(rec["note"])


if __name__ == "__main__":
    main()
