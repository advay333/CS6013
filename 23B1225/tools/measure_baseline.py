#!/usr/bin/env python3
"""Establish the denominator: what is 100%?

Prints the published bf16 checkpoint size, the parameter count, and the
per-module parameter breakdown that determines where your bits should go.
"""

from __future__ import annotations

import argparse
import collections

import torch
from huggingface_hub import HfApi
from transformers import AutoConfig, AutoModelForCausalLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    args = ap.parse_args()

    info = HfApi().model_info(args.model, files_metadata=True)
    published = sum(f.size or 0 for f in info.siblings
                    if f.rfilename.endswith(".safetensors"))
    print(f"published safetensors total : {published:,} bytes "
          f"({published / 2**30:.3f} GiB)")
    for pct in (40, 20, 10):
        b = published * pct / 100
        print(f"  {pct:>2}% target = {b / 2**20:9.1f} MiB")

    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    sd = model.state_dict()
    total = sum(t.numel() for t in sd.values())
    print(f"\nparameters (from_config): {total:,}")
    print(f"implied bf16 bytes      : {2 * total:,}")

    groups: dict[str, int] = collections.defaultdict(int)
    for name, t in sd.items():
        if "embed" in name or "lm_head" in name:
            key = "embedding/lm_head"
        elif "mlp" in name or "feed_forward" in name:
            key = "ffn"
        elif t.ndim >= 2:
            key = "mixer (attn/deltanet)"
        else:
            key = "norms/biases"
        groups[key] += t.numel()

    print("\nparameter breakdown:")
    for k, v in sorted(groups.items(), key=lambda x: -x[1]):
        print(f"  {v:>14,}  {100 * v / total:5.1f}%  {k}")

    for pct in (40, 20, 10):
        print(f"\nat {pct}%: average budget = {0.16 * pct:.2f} bits/param")


if __name__ == "__main__":
    main()
