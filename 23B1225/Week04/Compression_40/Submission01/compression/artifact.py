"""Compressed-checkpoint serialisation + the leaderboard size metric.

The compressed checkpoint is a DIRECTORY, HF-style and self-contained:

    model.safetensors           all storage tensors (uint8 codes + fp16 scales)
    compression_config.json     per-tensor scheme metadata
    config.json                 base architecture config
    generation_config.json
    tokenizer files             whatever the base model ships

safetensors, not torch.save: the metric is state-dict bytes and safetensors
stores exactly that behind a ~264-byte JSON header (a .pt pickle adds ~241 KB),
loads without unpickling, and is the format the graders expect.

Nothing else goes in the directory. No README, no source, no logs - the spec
says the checkpoint must contain only what is needed to load, decompress and
evaluate.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

FORMAT = "cs6013-q-v2"
WEIGHTS = "model.safetensors"
META = "compression_config.json"

_ALLOWED = (torch.uint8, torch.int8, torch.float16)


def save(path: str | Path, payload: dict, tensors: dict) -> None:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)

    for k, t in tensors.items():
        if t.dtype not in _ALLOWED:
            raise TypeError(
                f"tensor '{k}' has dtype {t.dtype}; only uint8/int8/fp16 may be "
                f"stored - anything wider is wasted budget"
            )

    save_file({k: v.contiguous() for k, v in tensors.items()}, out / WEIGHTS)
    with open(out / META, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load(path: str | Path) -> tuple[dict, dict]:
    p = Path(path)
    with open(p / META, encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("format") != FORMAT:
        raise ValueError(
            f"unexpected artifact format {payload.get('format')!r}, expected {FORMAT!r}"
        )
    return payload, load_file(p / WEIGHTS)


def measure(path: str | Path) -> dict:
    """Reproduce the leaderboard metric: sum(numel * element_size) over the
    saved state dict, with vision tensors excluded (they are excluded from the
    baseline too, so they must be excluded here)."""
    from .vision import is_vision

    p = Path(path)
    payload, tensors = load(p)
    vision_sources = {
        n for n, m in payload["meta"].items() if is_vision(n)
    }

    counted = vision = 0
    for key, t in tensors.items():
        nbytes = t.numel() * t.element_size()
        source = key.rsplit("::", 1)[0]
        if source in vision_sources:
            vision += nbytes
        else:
            counted += nbytes

    baseline = int(payload["stats"]["baseline_language_bytes"])
    r = {
        "counted_bytes": counted,
        "vision_bytes": vision,
        "state_dict_bytes": counted + vision,
        "on_disk_bytes": (p / WEIGHTS).stat().st_size,
        "baseline_language_bytes": baseline,
        "ratio_pct": 100.0 * counted / max(baseline, 1),
    }
    print(json.dumps(r, indent=2))
    return r
