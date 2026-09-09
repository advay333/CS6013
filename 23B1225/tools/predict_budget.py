#!/usr/bin/env python3
"""Analytic size prediction from the remote checkpoint header alone.

Never start a GPU run without knowing what the artifact will weigh. This
fetches only the safetensors headers (HTTP range requests, no weights), applies
the recipe, and reports the exact ratio the run will produce - in seconds,
on CPU, before anything is downloaded.

    python tools/predict_budget.py --model Qwen/Qwen3.5-4B
    python tools/predict_budget.py --model Qwen/Qwen3.5-4B --recipe <path.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from math import prod
from pathlib import Path

_SUB = Path(__file__).resolve().parents[1] / "Week05" / "Compression_40" / "Submission01"
sys.path.insert(0, str(_SUB))

from compression.budget import Budget  # noqa: E402
from compression.packing import packed_numel  # noqa: E402
from compression.plan import KEEP, assign  # noqa: E402
from compression.vision import is_vision  # noqa: E402

DEFAULT_RECIPE = _SUB / "compression" / "configs" / "w4g128.json"


def predicted_bytes(shape, bits: int, group_size: int) -> int:
    """Exactly what `rtn_quantize` will store: packed codes + fp16 scales +
    packed zeros, with the same group padding the quantiser applies."""
    shape = tuple(shape)
    cols = shape[-1]
    rows = prod(shape) // cols
    gs = min(group_size, cols)
    padded = cols + (-cols % gs)
    n_groups = padded // gs
    numel = rows * padded
    return (packed_numel(numel, bits)          # qweight, dense uint8
            + rows * n_groups * 2              # scales, fp16
            + packed_numel(rows * n_groups, bits))  # zeros, packed uint8


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--recipe", default=str(DEFAULT_RECIPE))
    ap.add_argument("--target_pct", type=float, default=None)
    a = ap.parse_args()

    from huggingface_hub import get_safetensors_metadata

    config = json.load(open(a.recipe, encoding="utf-8"))
    target = a.target_pct if a.target_pct is not None else config.get("target_pct")

    meta = get_safetensors_metadata(a.model)
    shapes = {n: tuple(info.shape) for n, info in meta.files_metadata_items()} \
        if hasattr(meta, "files_metadata_items") else None
    if shapes is None:
        shapes = {}
        for f in meta.files_metadata.values():
            for n, info in f.tensors.items():
                shapes[n] = tuple(info.shape)

    print(f"model  : {a.model}")
    print(f"recipe : {config.get('name')}  (target {target}%)")
    print(f"tensors: {len(shapes)}")

    # The published checkpoint stores lm_head tied away; no duplicate names to
    # dedup at header level, so every listed tensor is counted exactly once.
    baseline = sum(prod(s) * 2 for n, s in shapes.items() if not is_vision(n))
    budget = Budget(baseline_bytes=baseline)

    for name, shape in sorted(shapes.items()):
        vision = is_vision(name)
        scheme = assign(name, shape, config)
        if vision or scheme.kind == KEEP:
            budget.add(name, prod(shape), "fp16(vision)" if vision else "fp16",
                       prod(shape) * 2, vision=vision)
        else:
            budget.add(name, prod(shape), scheme.label(),
                       predicted_bytes(shape, scheme.bits, scheme.group_size))

    print(budget.report())
    if target:
        try:
            budget.assert_under(float(target))
            print(f"\nPREDICTED PASS: under the {target}% target.")
        except RuntimeError as exc:
            print(f"\nPREDICTED FAIL: {exc}")
            sys.exit(1)


if __name__ == "__main__":
    main()
