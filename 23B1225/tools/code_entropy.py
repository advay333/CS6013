#!/usr/bin/env python3
"""How much would lossless entropy coding of the integer codes save? (Track 1)

    python tools/code_entropy.py --checkpoint artifacts/<run>/compressed \\
        --code Week07/Compression_20/Submission01 --out results/<name>_entropy.json

Reads a compressed checkpoint (affine_int / affine_int_awq / affine_int_rows
entries), unpacks every tensor's codes and zero points with the REAL decoder's
unpacking, and computes the empirical order-0 entropy of each - the size an
ideal per-tensor entropy coder (rANS; Huffman within ~0.1 bit/symbol) would
need, plus a 256-byte frequency table per tensor field. Reports the bytes that
would be saved and the size_frac the checkpoint would have, against the
graders' fixed 8.0585 GiB denominator.

Order-0 is a LOWER bound on savings: context models (e.g. conditioning on the
neighbouring code) can do better. Track 1 only: entropy-coded weights cannot
feed a dequantise-and-GEMM kernel without a serial decode (CLAUDE_CONTEXT
section 12).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch

TABLE_BYTES = 256          # per coded field: a frequency table, generously sized
DENOM_GIB = 8.0585


def entropy_bits(codes: torch.Tensor, levels: int) -> float:
    counts = torch.bincount(codes.reshape(-1).to(torch.int64), minlength=levels).double()
    p = counts[counts > 0] / counts.sum()
    return float(-(p * p.log2()).sum()) * codes.numel()


def analyse(ckpt: Path, unpack_bits) -> dict:
    from safetensors import safe_open

    meta = json.loads((ckpt / "compression_config.json").read_text(encoding="utf-8"))
    per_label = defaultdict(lambda: {"tensors": 0, "codes": 0, "stored_bits": 0, "entropy_bits": 0.0})
    tensors = {}
    total_saved = 0.0
    with safe_open(str(ckpt / "model.safetensors"), "pt") as h:
        for name, e in meta["entries"].items():
            if e["codec"] not in ("affine_int", "affine_int_awq", "affine_int_rows"):
                continue
            bits = int(e["params"]["bits"])
            gs = int(e["params"]["group_size"])
            scales = h.get_tensor(f"{name}::scales")
            n_codes = scales.numel() * gs
            n_zeros = scales.numel()
            codes = unpack_bits(h.get_tensor(f"{name}::qweight"), bits, n_codes)
            zeros = unpack_bits(h.get_tensor(f"{name}::zeros"), bits, n_zeros)
            hc = entropy_bits(codes, 1 << bits)
            hz = entropy_bits(zeros, 1 << bits)
            stored = 8 * (h.get_tensor(f"{name}::qweight").numel() + h.get_tensor(f"{name}::zeros").numel())
            coded = hc + hz + 8 * 2 * TABLE_BYTES
            saved = max(0.0, stored - coded) / 8
            total_saved += saved
            label = f"int{bits}"
            d = per_label[label]
            d["tensors"] += 1
            d["codes"] += n_codes
            d["stored_bits"] += stored
            d["entropy_bits"] += hc + hz
            tensors[name] = {"bits": bits, "code_entropy_per_code": round(hc / n_codes, 4),
                             "zero_entropy_per_zero": round(hz / n_zeros, 4),
                             "saved_bytes": round(saved)}
    text_bytes = meta["size"]["text_bytes"]
    return {
        "checkpoint": str(ckpt),
        "size_frac": meta["size"]["size_frac"],
        "text_bytes": text_bytes,
        "saved_bytes": round(total_saved),
        "size_frac_entropy_coded": (text_bytes - total_saved) / 2 ** 30 / DENOM_GIB,
        "by_label": {k: {**v, "entropy_per_code": round(v["entropy_bits"] / v["codes"], 4)}
                     for k, v in sorted(per_label.items())},
        "per_tensor": tensors,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--code", required=True, help="submission folder (for the real unpacker)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.code).resolve()))
    from decompression.codecs.packing import unpack_bits

    r = analyse(Path(a.checkpoint), unpack_bits)
    print(f"size_frac {100 * r['size_frac']:.3f}%  ->  {100 * r['size_frac_entropy_coded']:.3f}% "
          f"entropy-coded  (saves {r['saved_bytes'] / 2 ** 20:.1f} MiB)")
    for lab, v in r["by_label"].items():
        print(f"  {lab}: {v['tensors']} tensors, {v['entropy_per_code']:.3f} bits/code of entropy "
              f"(codes + zero points) vs {lab[3:]} stored")
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
