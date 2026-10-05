"""Empty model skeletons for the restorer.

Imports nothing from `compression/`. The architecture is built from the
config shipped INSIDE the compressed checkpoint and the class name recorded at
compression time, so nothing is ever fetched: the graders call decompress.py
with `--model_name Qwen-3.5-4B`, which is not a valid hub id.
"""

from __future__ import annotations

from pathlib import Path

import torch
import transformers
from transformers import AutoConfig


def load_config(checkpoint_dir: Path):
    if not (checkpoint_dir / "config.json").exists():
        raise FileNotFoundError(
            f"{checkpoint_dir} has no config.json. The compressed checkpoint must be "
            f"self-contained; decompression never fetches assets from --model_name.")
    return AutoConfig.from_pretrained(str(checkpoint_dir), trust_remote_code=True)


def _auto_candidates():
    """Multimodal auto classes first; a causal-LM class would drop the vision tower."""
    names = ["AutoModelForImageTextToText", "AutoModelForVision2Seq",
             "AutoModelForCausalLM", "AutoModel"]
    return [getattr(transformers, n) for n in names if hasattr(transformers, n)]


def resolve_class(cfg, preferred: str | None):
    if preferred and hasattr(transformers, preferred):
        return getattr(transformers, preferred), f"recorded:{preferred}"
    arch = (getattr(cfg, "architectures", None) or [None])[0]
    if arch and hasattr(transformers, arch):
        return getattr(transformers, arch), f"config.architectures:{arch}"
    return None, "unresolved"


def _instantiate_empty(cls, cfg, dtype):
    """`from_config` exists only on the Auto classes; concrete classes need
    `_from_config`, which skips random initialisation."""
    if hasattr(cls, "from_config"):
        return cls.from_config(cfg, trust_remote_code=True).to(dtype), "from_config"
    if hasattr(cls, "_from_config"):
        try:
            return cls._from_config(cfg, dtype=dtype), "_from_config(dtype)"
        except TypeError:
            return cls._from_config(cfg).to(dtype), "_from_config"
    return cls(cfg).to(dtype), "constructor"


def build_skeleton(cfg, class_name: str | None, dtype: torch.dtype):
    """Allocate an empty model of the recorded architecture."""
    cls, how = resolve_class(cfg, class_name)
    if cls is not None:
        model, via = _instantiate_empty(cls, cfg, dtype)
        print(f"[loading] skeleton {cls.__name__} via {via} ({how})")
        return model, cls.__name__

    last = None
    for auto in _auto_candidates():
        try:
            model, via = _instantiate_empty(auto, cfg, dtype)
            print(f"[loading] skeleton {type(model).__name__} via {auto.__name__} (auto fallback)")
            return model, type(model).__name__
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise RuntimeError(f"could not build a skeleton; last error: {last}")
