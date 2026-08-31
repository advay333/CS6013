"""Compressed-artifact serialisation + a size auditor.

The artifact is a single .pt holding only uint8 / fp16 tensors plus a small
metadata dict, so on-disk bytes and sum(numel * itemsize) agree to within
pickle overhead (a few hundred KB).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

FORMAT = "eaq-v1"


def save(path: str | Path, config: dict, meta: dict, tensors: dict) -> None:
    for k, t in tensors.items():
        if t.dtype not in (torch.uint8, torch.int8, torch.float16, torch.bfloat16):
            raise TypeError(f"tensor '{k}' has dtype {t.dtype}; only 8/16-bit allowed")
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"format": FORMAT, "config": config, "meta": meta, "state_dict": tensors},
        out,
        _use_new_zipfile_serialization=True,
    )


def load(path: str | Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != FORMAT:
        raise ValueError(f"unexpected artifact format: {payload.get('format')}")
    return payload


def audit(path: str | Path, baseline_bytes: int) -> dict:
    """Report BOTH metrics the leaderboard cares about."""
    p = Path(path)
    disk = p.stat().st_size
    payload = load(p)
    logical = sum(t.numel() * t.element_size() for t in payload["state_dict"].values())
    r = {
        "on_disk_bytes": disk,
        "logical_bytes": logical,
        "baseline_bytes": baseline_bytes,
        "on_disk_pct": 100 * disk / baseline_bytes,
        "logical_pct": 100 * logical / baseline_bytes,
        "pickle_overhead_bytes": disk - logical,
    }
    print(json.dumps(r, indent=2))
    return r
