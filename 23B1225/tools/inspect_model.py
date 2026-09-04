#!/usr/bin/env python3
"""Ground truth about the base checkpoint, before spending GPU time.

Two modes:

  --names-only   downloads ONLY `model.safetensors.index.json` (a few hundred
                 KB) and answers the two questions that invalidate every
                 downstream number if wrong: do the vision patterns match
                 anything, and is this dense or MoE.

  (default)      loads the full model and reports parameter counts, the
                 tie-deduplicated fp16 language-only baseline, and what each
                 compression target means in MiB.

    python tools/inspect_model.py --model Qwen/Qwen3.5-4B --names-only
    python tools/inspect_model.py --model Qwen/Qwen3.5-4B
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SUB = Path(__file__).resolve().parents[1] / "Week04" / "Compression_40" / "Submission01"
sys.path.insert(0, str(_SUB))

TARGETS = (40, 20, 10)


def names_only(model: str) -> None:
    from huggingface_hub import hf_hub_download

    from compression.vision import VISION_SEGMENTS, is_vision

    try:
        idx = hf_hub_download(model, "model.safetensors.index.json")
        names = sorted(json.load(open(idx, encoding="utf-8"))["weight_map"])
    except Exception as exc:  # noqa: BLE001 - single-shard models have no index
        print(f"no index.json ({exc}); model is probably a single shard - "
              f"run without --names-only")
        return

    print(f"tensors in index: {len(names)}")

    vis = [n for n in names if is_vision(n)]
    print(f"\n--- vision ({len(VISION_SEGMENTS)} segment patterns) ---")
    print(f"matched: {len(vis)} tensors")
    if vis:
        for n in vis[:5]:
            print(f"  {n}")
        print(f"  ... distinct prefixes: "
              f"{sorted({'.'.join(n.split('.')[:2]) for n in vis})}")
    else:
        print("  !! NOTHING MATCHED. If this checkpoint is multimodal, fix")
        print("  !! compression/vision.py VISION_SEGMENTS before compressing.")
        print(f"  top-level prefixes present: "
              f"{sorted({n.split('.')[0] for n in names})}")

    experts = [n for n in names if "expert" in n.lower()]
    print(f"\n--- architecture ---")
    print(f"tensors containing 'expert': {len(experts)}  -> "
          f"{'MoE' if experts else 'DENSE'}")
    for n in experts[:5]:
        print(f"  {n}")

    heads = sorted({".".join(n.split(".")[:1]) for n in names})
    print(f"top-level prefixes: {heads}")
    for probe in ("lm_head.weight", "model.embed_tokens.weight"):
        print(f"  {probe:<32} present in index: {probe in names}")


def full(model: str) -> None:
    import torch

    from compression.pipeline import _dedup_and_baseline
    from compression.vision import classify, is_vision
    from compression.modeling import load_config, load_model

    cfg = load_config(model)
    print(f"model_type={getattr(cfg, 'model_type', '?')}  "
          f"architectures={getattr(cfg, 'architectures', None)}")
    m, cls = load_model(model, cfg, dtype=torch.float16)
    print(f"loaded as {cls}")
    sd = m.state_dict()

    total = sum(t.numel() for t in sd.values())
    classify(sd)
    first, baseline = _dedup_and_baseline(sd)

    dedup_total = sum(sd[n].numel() for n in first.values())
    print(f"\nparams (raw, with tied duplicates) : {total:,}")
    print(f"params (deduplicated)              : {dedup_total:,}")
    print(f"tied/aliased tensors               : {len(sd) - len(first)}")
    print(f"fp16 language-only baseline        : {baseline:,} bytes "
          f"({baseline / 2**20:,.1f} MiB)")

    lang_params = sum(sd[n].numel() for n in first.values() if not is_vision(n))
    print(f"language params (deduplicated)     : {lang_params:,}")
    print("\n--- what each target means ---")
    for t in TARGETS:
        budget = baseline * t / 100
        print(f"  {t:>2}%: {budget / 2**20:9,.1f} MiB   "
              f"{8.0 * budget / max(lang_params, 1):.3f} bits/param")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--names-only", action="store_true")
    a = ap.parse_args()
    names_only(a.model) if a.names_only else full(a.model)
