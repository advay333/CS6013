#!/usr/bin/env python3
"""Did the compressed artifact come from the TRAINED weights? (M-A1 build check)

    python tools/trained_projection.py --base <base dir> --merged <merged dir> \\
        --restored <decompressed dir> --keys k1,k2,... --out results/x.json

For each key, with B = base, M = merged (trained), R = restored from the artifact:

    coef = <R - B, M - B> / ||M - B||^2

R = M + q (q = quantisation error, independent of the small training delta d = M - B)
gives coef ~ 1; an artifact built from BASE (R = B + q) gives coef ~ 0. The two are far
apart even though ||d|| << ||q||: <q, d> / ||d||^2 ~ (||q|| / ||d||) / sqrt(numel).
A distance comparison (||R - M|| vs ||R - B||) cannot separate them; this can.
Exit status 1 if any coef is below --min_coef (default 0.5).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open


def tensor(d: Path, key: str) -> torch.Tensor:
    for f in sorted(Path(d).glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            if key in h.keys():
                return h.get_tensor(key).float()
    raise KeyError(f"{key} not in {d}")


def coefficients(base: Path, merged: Path, restored: Path, keys: list[str]) -> dict:
    out = {}
    for k in keys:
        B, M, R = tensor(base, k), tensor(merged, k), tensor(restored, k)
        d = M - B
        dd = float((d * d).sum())
        out[k] = {"coef": round(float(((R - B) * d).sum()) / dd, 4) if dd > 0 else None,
                  "rel_delta": round((dd ** 0.5) / float(B.norm()), 6),
                  "rel_quant_err": round(float((R - M).norm()) / float(B.norm()), 6)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--restored", required=True)
    ap.add_argument("--keys", required=True, help="comma-separated checkpoint keys")
    ap.add_argument("--min_coef", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = coefficients(Path(a.base), Path(a.merged), Path(a.restored), a.keys.split(","))
    ok = all(v["coef"] is not None and v["coef"] >= a.min_coef for v in res.values())
    rep = {"keys": res, "min_coef": a.min_coef, "pass": ok}
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
