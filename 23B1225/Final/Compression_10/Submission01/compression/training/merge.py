#!/usr/bin/env python3
"""Merge a training/train.py result into a full checkpoint directory.

    python training/merge.py --base <Qwen3.5-4B snapshot dir> \\
        --trained artifacts/train/<run>/final --out artifacts/merged/<run>

The output is a copy of the base checkpoint (every non-weight file: configs,
tokenizer, processor, chat template; the same shard names and index) in which
only the trained tensors differ — so it is a drop-in `--model` for compress.py,
the proxy and the graders' vLLM line, and keeps the vision tower and `mtp.*`
head untouched (they count in the graders' size denominator and must exist).

  LoRA:  W' = W + (alpha / r) * B @ A, computed in fp32, stored in W's dtype.
  full:  each trained tensor replaces the base tensor, cast to its dtype.
Every trained key must exist in the base checkpoint exactly once; a summary
(keys changed, relative change per family) goes to --manifest if given.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def read_train_config(trained: Path) -> dict:
    """`final/` has train_config.json; a checkpoint or snapshot (`ckpt/`) has it
    inside state.json, so an intermediate step can be merged the same way."""
    if (trained / "train_config.json").exists():
        return json.loads((trained / "train_config.json").read_text())
    if (trained / "state.json").exists():
        return json.loads((trained / "state.json").read_text())["train_config"]
    raise FileNotFoundError(f"{trained}: neither train_config.json nor state.json")


def deltas(trained: Path) -> tuple[dict, dict]:
    cfg = read_train_config(trained)
    t = load_file(str(trained / "trainable.safetensors"))
    if cfg["mode"] == "lora":
        scale = cfg["lora_alpha"] / cfg["lora_rank"]
        mods = sorted({k.rsplit(".", 1)[0] for k in t})
        return cfg, {f"{m}.weight": ("add", scale * (t[f"{m}.lora_B"].float() @ t[f"{m}.lora_A"].float()))
                     for m in mods}
    return cfg, {k: ("set", v) for k, v in t.items()}


def merge(base: Path, trained: Path, out: Path) -> dict:
    cfg, changes = deltas(trained)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shards = sorted(base.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no safetensors in {base}")
    for f in base.iterdir():
        if f.is_file() and f.suffix != ".safetensors":
            shutil.copy2(f, out / f.name)
    found, stats = set(), defaultdict(lambda: [0.0, 0.0, 0])
    for sh in shards:
        with safe_open(str(sh), "pt") as fh:
            meta = fh.metadata() or {"format": "pt"}
            keys = list(fh.keys())
        hit = [k for k in keys if k in changes]
        if not hit:
            shutil.copy2(sh, out / sh.name)
            continue
        tensors = load_file(str(sh))
        for k in hit:
            if k in found:
                raise SystemExit(f"{k} appears in two shards")
            found.add(k)
            w = tensors[k]
            op, v = changes[k]
            if tuple(v.shape) != tuple(w.shape):
                raise SystemExit(f"{k}: trained shape {tuple(v.shape)} != base {tuple(w.shape)}")
            new = (w.float() + v.float()) if op == "add" else v.float()
            fam = ".".join(k.split(".")[-3:-1])
            s = stats[fam]
            s[0] += float((new - w.float()).pow(2).sum())
            s[1] += float(w.float().pow(2).sum())
            s[2] += 1
            tensors[k] = new.to(w.dtype).contiguous()
        save_file(tensors, str(out / sh.name), metadata=meta)
    missing = sorted(set(changes) - found)
    if missing:
        raise SystemExit(f"{len(missing)} trained keys not in the base checkpoint, e.g. {missing[:3]}")
    return {"base": str(base), "trained": str(trained), "mode": cfg["mode"],
            "keys_changed": len(found),
            "relative_change_by_family": {f: round((a / b) ** 0.5, 6) if b else None
                                          for f, (a, b, _) in sorted(stats.items())},
            "tensors_by_family": {f: n for f, (_, _, n) in sorted(stats.items())}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--trained", required=True, help="<out_dir>/final of training/train.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", default=None)
    a = ap.parse_args()
    m = merge(Path(a.base), Path(a.trained), Path(a.out))
    if a.manifest:
        Path(a.manifest).write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
