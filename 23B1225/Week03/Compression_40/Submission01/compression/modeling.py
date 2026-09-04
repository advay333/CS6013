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
    names = [
        "AutoModelForImageTextToText",
        "AutoModelForCausalLM",
        "AutoModelForVision2Seq",
        "AutoModel",
    ]
    return [getattr(transformers, n) for n in names if hasattr(transformers, n)]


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

    This is the reason decompression never downloads the original weights:
    the graph is built from config alone, and every tensor is then overwritten
    from the compressed artifact.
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
