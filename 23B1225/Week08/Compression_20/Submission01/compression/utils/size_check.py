"""The pipeline's size check, measured exactly the way the graders measure.

Source of truth: `measure_checkpoint_bits.py` and `eval.sh` in
github.com/apd10/CS6013Fall_ProjectEval (commit 31e1a8d):

    text_bytes = sum(numel * element_size) over every tensor in every
                 *.safetensors file in the checkpoint root whose name is not visual
    size_frac  = text_bytes / 1024**3 / 8.0585

The denominator is a fixed constant and includes the 241 MiB `mtp.*` head of
the base checkpoint, which we never ship. Measuring our own way would misprice
every recipe, so `is_visual_param` below is copied verbatim.

This is the PIPELINE'S check - the final referee on whatever a technique
produced. A technique may keep its own budget for planning; this module never
reads it.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

ORIGINAL_TEXT_GIB = 8.0585
_GIB = 1024 ** 3


def is_visual_param(name: str) -> bool:
    """Heuristic: Qwen-VL / Qwen3.5 vision tower and related modules."""
    n = name.replace("\\", "/").lower()
    markers = (
        "visual.",
    )
    if any(m in n for m in markers):
        return True
    # Exact path segment match (avoids matching unrelated names containing "vision").
    parts = n.split(".")
    return any(p in {"visual", "vision", "vision_tower", "vision_model"} for p in parts)


def _bytes_of(numel: int, dtype: torch.dtype) -> int:
    return int(numel) * torch.empty((), dtype=dtype).element_size()


def _result(text: int, vision: int) -> dict:
    return {
        "text_bytes": text,
        "vision_bytes": vision,
        "text_gib": text / _GIB,
        "size_frac": text / _GIB / ORIGINAL_TEXT_GIB,
    }


def measure_tensors(tensors: dict[str, torch.Tensor]) -> dict:
    """Measure an in-memory {key: tensor} dict as it would be saved."""
    text = vision = 0
    for key, t in tensors.items():
        b = _bytes_of(t.numel(), t.dtype)
        if is_visual_param(key):
            vision += b
        else:
            text += b
    return _result(text, vision)


_ST_DTYPES = {
    "BOOL": torch.bool, "U8": torch.uint8, "I8": torch.int8, "I16": torch.int16,
    "I32": torch.int32, "I64": torch.int64, "F16": torch.float16,
    "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64,
}


def weight_files(path: Path) -> list[Path]:
    """The files the graders' script would read, in the same order of preference."""
    index = path / "model.safetensors.index.json"
    if index.exists():
        meta = json.loads(index.read_text(encoding="utf-8"))
        return [path / s for s in sorted(set(meta.get("weight_map", {}).values()))]
    return sorted(p for p in path.glob("*.safetensors") if p.is_file())


def measure_dir(path: str | Path) -> dict:
    """Measure a saved checkpoint directory from safetensors headers only."""
    from safetensors import safe_open

    p = Path(path)
    files = weight_files(p)
    if not files:
        raise FileNotFoundError(f"no *.safetensors under {p}")
    text = vision = 0
    for f in files:
        with safe_open(str(f), framework="pt", device="cpu") as h:
            for key in h.keys():
                sl = h.get_slice(key)
                numel = 1
                for d in sl.get_shape():
                    numel *= int(d)
                b = _bytes_of(numel, _ST_DTYPES[sl.get_dtype()])
                if is_visual_param(key):
                    vision += b
                else:
                    text += b
    out = _result(text, vision)
    out["files"] = [f.name for f in files]
    return out


def assert_under(size_frac: float, target_pct: float, margin_pct: float) -> None:
    """Fail before saving if the artifact would land over target minus margin."""
    limit = (target_pct - margin_pct) / 100.0
    if size_frac > limit:
        raise RuntimeError(
            f"artifact measures {100 * size_frac:.3f}% of the graders' "
            f"{ORIGINAL_TEXT_GIB} GiB text baseline; limit is {target_pct}% minus "
            f"{margin_pct} points margin = {100 * limit:.3f}%. Aborting before save.")
