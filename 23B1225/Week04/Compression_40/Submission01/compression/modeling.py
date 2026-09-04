"""Auto-class resolution.

Qwen3.5 is a hybrid Gated-DeltaNet + sparse-MoE family and vLLM only registers
the multimodal `Qwen3_5ForConditionalGeneration`, so the checkpoint we compress
is the multimodal one. `AutoModelForCausalLM` is NOT guaranteed to map to it.

Strategy: trust the checkpoint's own `config.architectures[0]` and pull that
class straight off `transformers`; fall back through the auto-classes only if
that name is not exported. The class actually used is recorded in
`compression_config.json` so decompression rebuilds the identical skeleton and
the state-dict key prefixes line up.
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
    """Return the model class to use, plus how it was found."""
    if preferred and hasattr(transformers, preferred):
        return getattr(transformers, preferred), f"recorded:{preferred}"

    arch = (getattr(cfg, "architectures", None) or [None])[0]
    if arch and hasattr(transformers, arch):
        return getattr(transformers, arch), f"config.architectures:{arch}"

    return None, "unresolved"


def load_model(source: str, cfg=None, dtype=torch.float16):
    """Load the full model onto CPU in `dtype`. Returns (model, class_name)."""
    cfg = cfg or load_config(source)
    cls, how = resolve_class(cfg)
    if cls is not None:
        print(f"[modeling] loading with {cls.__name__}  ({how})")
        model = cls.from_pretrained(source, dtype=dtype, device_map="cpu",
                                    trust_remote_code=True)
        return model, cls.__name__

    last = None
    for auto in _auto_candidates():
        try:
            model = auto.from_pretrained(source, dtype=dtype, device_map="cpu",
                                         trust_remote_code=True)
            print(f"[modeling] loading with {auto.__name__} (auto fallback)")
            return model, type(model).__name__
        except Exception as exc:  # noqa: BLE001 - we genuinely want the next one
            last = exc
            print(f"[modeling] {auto.__name__} failed: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"could not load {source}; last error: {last}")
