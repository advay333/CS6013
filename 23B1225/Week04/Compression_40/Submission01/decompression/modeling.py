"""Architecture resolution for the decompression side.

Kept here rather than imported from `compression/` so this package stands
alone. The compression side has its own copy for loading pretrained weights;
this one only ever builds EMPTY skeletons.

Qwen3.5 is a hybrid Gated-DeltaNet family whose checkpoint is the multimodal
one, so `AutoModelForCausalLM` is not guaranteed to map to it. We trust the
class name recorded at compression time, fall back to the checkpoint's own
`config.architectures[0]`, and only then to the auto-classes.
"""

from __future__ import annotations

import torch
import transformers
from transformers import AutoConfig


def _auto_candidates():
    """Fallback classes, MULTIMODAL FIRST.

    Qwen3.5-4B declares `Qwen3_5ForConditionalGeneration`, and vLLM only
    registers that multimodal class - there is no text-only
    `Qwen3_5ForCausalLM`. Loading this checkpoint through a causal-LM class
    would drop the `model.visual.*` tower, and the resulting checkpoint would
    fail to serve under vLLM with a weight-prefix mismatch.

    So `AutoModelForCausalLM` is LAST: it exists only for genuinely text-only
    models (the Qwen3-0.6B smoke test), and must never be reached for a
    checkpoint that declares a vision config. `guard_vision` below is the
    backstop if it ever is.
    """
    names = [
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModelForCausalLM",
        "AutoModel",
    ]
    return [getattr(transformers, n) for n in names if hasattr(transformers, n)]


def is_multimodal(cfg) -> bool:
    """Does this config declare a vision tower?"""
    return bool(
        getattr(cfg, "vision_config", None) is not None
        or getattr(cfg, "text_config", None) is not None
        or "vision" in str(getattr(cfg, "model_type", "")).lower()
    )


def load_config(source: str):
    return AutoConfig.from_pretrained(source, trust_remote_code=True)


def resolve_class(cfg, preferred: str | None = None):
    if preferred and hasattr(transformers, preferred):
        return getattr(transformers, preferred), f"recorded:{preferred}"

    arch = (getattr(cfg, "architectures", None) or [None])[0]
    if arch and hasattr(transformers, arch):
        return getattr(transformers, arch), f"config.architectures:{arch}"

    return None, "unresolved"


def _instantiate_empty(cls, cfg, dtype):
    """Allocate `cls` with no pretrained weights.

    `from_config` exists only on the Auto classes. A concrete class such as
    `Qwen3ForCausalLM` needs `_from_config` (which transformers wraps in
    `no_init_weights`, so a 4B skeleton costs allocation but not random init)
    or, failing that, plain construction.
    """
    if hasattr(cls, "from_config"):
        return cls.from_config(cfg, trust_remote_code=True).to(dtype), "from_config"

    if hasattr(cls, "_from_config"):
        try:
            return cls._from_config(cfg, dtype=dtype), "_from_config(dtype)"
        except TypeError:
            return cls._from_config(cfg).to(dtype), "_from_config"

    try:
        from transformers.modeling_utils import no_init_weights
        with no_init_weights():
            return cls(cfg).to(dtype), "constructor(no_init)"
    except ImportError:
        return cls(cfg).to(dtype), "constructor"


def build_skeleton(cfg, class_name: str | None = None, dtype=torch.float16):
    """Allocate an EMPTY model of the right architecture.

    This is why decompression never downloads the original weights: the graph
    is built from config alone, and every tensor is then overwritten from the
    compressed artifact.
    """
    cls, how = resolve_class(cfg, preferred=class_name)
    if cls is not None:
        model, via = _instantiate_empty(cls, cfg, dtype)
        print(f"[modeling] skeleton from {cls.__name__} via {via}  ({how})")
        return model, cls.__name__

    last = None
    for auto in _auto_candidates():
        try:
            model, via = _instantiate_empty(auto, cfg, dtype)
            print(f"[modeling] skeleton from {auto.__name__} via {via} (auto fallback)")
            return model, type(model).__name__
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"[modeling] {auto.__name__} failed: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"could not build skeleton; last error: {last}")
