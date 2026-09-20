#!/usr/bin/env python3
"""Per-tensor RTN reconstruction error on the REAL base weights, at every bit
width a recipe might use. CPU only, no GPU, no network.

Why this exists
---------------
`compression/utils/config.py` carries per-width ceilings on relative
reconstruction error, used by validation to catch a scrambled tensor. The int4
and int8 ceilings were set from a real 4B measurement; int2 and int3 are
PROVISIONAL - 3x RTN error on Gaussian weights - because no recipe used them.
The 20% target is an int3/int2 regime, so those guesses become load-bearing.

This measures the real numbers, and at the same time ranks tensor families by
how much each bit width costs them, which is the evidence a 20% recipe needs.

    python tools/measure_rtn_error.py --out results/rtn_error_4b.json

Method
------
Relative Frobenius error, exactly as `pipeline_helpers/validation.py` computes
it: ||dequant(quant(W)) - W||_F / ||W||_F, with W read from the base weight
FILES in fp32.

Packing is skipped: `pack_bits`/`unpack_bits` are lossless and already covered
by test_packing and test_codecs_roundtrip, so quantise->dequantise is
numerically identical to the full encode->decode round trip. `--verify` checks
that claim against the real codec on a sample before trusting it.

Everything is streamed in row chunks straight out of the memory-mapped
safetensors, so peak RAM stays near `--chunk_rows` x in_features x 4 bytes and
a 635M-parameter embedding never has to fit in memory.

CAVEAT worth carrying into any decision: this is WEIGHT error. It is what the
validation ceilings are defined on, and a reasonable first-order ranking, but
it is not activation-aware - it does not know that an error in a channel the
calibration never excites is free, nor that down_proj sees SwiGLU outliers.
Use it to set ceilings and to shortlist, not to settle a recipe.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from math import prod
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_SUB = _ROOT / "Week05" / "Compression_40" / "Submission01"
sys.path.insert(0, str(_SUB))

import torch  # noqa: E402

from compression.codecs import affine_int  # noqa: E402
from compression.utils.size_check import is_visual_param  # noqa: E402

DEFAULT_MODEL_DIR = (Path.home() / ".cache/huggingface/hub"
                     / "models--Qwen--Qwen3.5-4B" / "snapshots")

# (bits, group_size) pairs worth knowing. g256 only for the embedding-sized
# axes where scale overhead is negligible.
DEFAULT_CONFIGS = "2x32,2x64,2x128,3x64,3x128,4x64,4x128,8x128,8x256"

UNSHIPPED = ("mtp.",)


def family(name: str) -> str:
    return re.sub(r"layers\.\d+\.", "layers.N.", name).replace("model.language_model.", "")


def parse_configs(spec: str) -> list[tuple[int, int]]:
    out = []
    for part in spec.split(","):
        b, g = part.strip().lower().split("x")
        out.append((int(b), int(g)))
    return out


def find_snapshot(root: Path) -> Path:
    if (root / "model.safetensors.index.json").exists() or list(root.glob("*.safetensors")):
        return root
    snaps = [p for p in root.iterdir() if p.is_dir()] if root.is_dir() else []
    for s in snaps:
        if list(s.glob("*.safetensors")):
            return s
    raise SystemExit(f"no *.safetensors under {root}")


# ------------------------------------------------------------------ the maths
@torch.no_grad()
def quant_dequant(w: torch.Tensor, bits: int, gs: int) -> torch.Tensor:
    """RTN quantise then dequantise, identical to affine_int.encode_rtn ->
    decode but without the (lossless) bit packing. `w` is [rows, cols] fp32."""
    cols = w.shape[-1]
    g_eff = affine_int.effective_group_size(cols, gs)
    pad = (-cols) % g_eff
    if pad:
        w = torch.nn.functional.pad(w, (0, pad))
    rows, padded = w.shape
    g = w.reshape(rows, padded // g_eff, g_eff)

    qmax = (1 << bits) - 1
    scale, zero = affine_int.group_params(g, bits)
    codes = torch.round(g / scale + zero).clamp(0, qmax)
    out = ((codes - zero) * scale).reshape(rows, padded)
    return out[:, :cols] if pad else out


@torch.no_grad()
def tensor_errors(handle, key: str, shape: tuple, configs, chunk_rows: int) -> dict:
    """Streamed relative Frobenius error for one tensor, all configs at once."""
    cols = shape[-1]
    rows = prod(shape) // cols
    sl = handle.get_slice(key)

    num = {c: 0.0 for c in configs}
    den = 0.0
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        # For a >2D tensor (conv1d is [8192, 1, 4]) flatten to [rows, cols]
        # the same way the codec does before slicing rows.
        block = sl[start:stop] if len(shape) == 2 else \
            torch.as_tensor(sl[start:stop]).reshape(-1, cols)
        block = torch.as_tensor(block).to(torch.float32).reshape(-1, cols)
        den += float(block.pow(2).sum())
        for bits, gs in configs:
            d = quant_dequant(block, bits, gs) - block
            num[(bits, gs)] += float(d.pow(2).sum())
        del block

    den_sqrt = den ** 0.5
    return {f"{b}x{g}": (num[(b, g)] ** 0.5 / den_sqrt if den_sqrt > 0 else 0.0)
            for b, g in configs}


@torch.no_grad()
def verify_against_codec(handle, key: str, shape: tuple, configs) -> list[str]:
    """Prove the packing-free shortcut equals the real encode->decode."""
    from decompression.codecs import affine_int as dec_affine

    problems = []
    w = torch.as_tensor(handle.get_tensor(key)).to(torch.float32).reshape(-1, shape[-1])
    for bits, gs in configs:
        t, p = affine_int.encode_rtn(w, bits, gs)
        real = dec_affine.decode(t, p).reshape(w.shape)
        fast = quant_dequant(w, bits, gs)
        if not torch.equal(real, fast):
            worst = float((real - fast).abs().max())
            problems.append(f"{key} {bits}x{gs}: shortcut differs, max abs {worst:.3e}")
    del w
    return problems


# ------------------------------------------------------------------ driver
def main() -> None:
    ap = argparse.ArgumentParser(description="Real RTN error per tensor, per bit width.")
    ap.add_argument("--model_dir", default=str(DEFAULT_MODEL_DIR),
                    help="base checkpoint dir, or a hub snapshots/ dir")
    ap.add_argument("--configs", default=DEFAULT_CONFIGS, help="e.g. 2x64,3x128,4x64")
    ap.add_argument("--chunk_rows", type=int, default=4096,
                    help="rows per streamed block; lower it if RAM is tight")
    ap.add_argument("--out", default=str(_ROOT / "results" / "rtn_error_4b.json"))
    ap.add_argument("--limit", type=int, default=0, help="stop after N tensors (smoke test)")
    ap.add_argument("--verify", type=int, default=2,
                    help="tensors to check against the real codec first; 0 to skip")
    a = ap.parse_args()

    from safetensors import safe_open

    configs = parse_configs(a.configs)
    src = find_snapshot(Path(a.model_dir))
    files = sorted(src.glob("*.safetensors"))
    print(f"[rtn] source {src}")
    print(f"[rtn] {len(files)} weight files, configs {[f'{b}x{g}' for b, g in configs]}")

    handles = {}
    index: dict[str, Path] = {}
    shapes: dict[str, tuple] = {}
    for f in files:
        h = safe_open(str(f), framework="pt", device="cpu")
        handles[f] = h
        for key in h.keys():
            index[key] = f
            shapes[key] = tuple(h.get_slice(key).get_shape())

    eligible = [k for k in index
                if not k.startswith(UNSHIPPED) and not is_visual_param(k)]
    eligible.sort()
    print(f"[rtn] {len(index)} tensors total, {len(eligible)} text tensors to measure")

    if a.verify:
        # Smallest first: the check loads the whole tensor.
        sample = sorted(eligible, key=lambda k: prod(shapes[k]))
        sample = [k for k in sample if len(shapes[k]) >= 2][:a.verify]
        problems = []
        for key in sample:
            problems += verify_against_codec(handles[index[key]], key, shapes[key], configs)
        if problems:
            raise SystemExit("[rtn] shortcut does NOT match the codec:\n  - "
                             + "\n  - ".join(problems))
        print(f"[rtn] verified the packing-free shortcut against the real codec "
              f"on {len(sample)} tensors: bit-identical")

    if a.limit:
        eligible = eligible[:a.limit]

    out: dict[str, dict] = {}
    t0 = time.time()
    done_params = 0
    total_params = sum(prod(shapes[k]) for k in eligible)
    for i, key in enumerate(eligible):
        shape = shapes[key]
        if len(shape) < 2:
            continue           # 1-D tensors are always kept; nothing to quantise
        errs = tensor_errors(handles[index[key]], key, shape, configs, a.chunk_rows)
        out[key] = {"shape": list(shape), "params": prod(shape),
                    "family": family(key), "rel_error": errs}
        done_params += prod(shape)
        el = time.time() - t0
        eta = el / max(done_params, 1) * (total_params - done_params)
        print(f"[rtn] {i + 1:>3}/{len(eligible)} {key[-58:]:<58} "
              + "  ".join(f"{c}={errs[c]:.4f}" for c in list(errs)[:4])
              + f"   eta {eta / 60:5.1f}m", flush=True)

    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(
        {"source": str(src), "configs": [f"{b}x{g}" for b, g in configs],
         "method": "relative Frobenius error of RTN quantise->dequantise, fp32, "
                   "packing-free shortcut verified against the codec",
         "tensors": out}, indent=1), encoding="utf-8")
    print(f"\n[rtn] wrote {dest}  ({len(out)} tensors, {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
