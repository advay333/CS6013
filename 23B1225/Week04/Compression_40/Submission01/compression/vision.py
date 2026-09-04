"""Vision-tower identification.

Per the project spec the visual component must be KEPT in the checkpoint but
is NOT counted in the compression ratio: its bytes are subtracted from both
the numerator and the denominator. So this module has exactly one job, and
getting it wrong silently corrupts every number downstream.

Matching is segment-based, not glob-based: we split the dotted tensor name and
look for a whole segment in VISION_SEGMENTS. `model.visual.blocks.0.attn.qkv`
matches; a hypothetical `model.layers.0.vision_gate` does not.

`classify` PRINTS what it matched. If it matches nothing on a multimodal
checkpoint, stop and fix the patterns before trusting any ratio.
"""

from __future__ import annotations

VISION_SEGMENTS = {
    "visual",
    "vision_tower",
    "vision_model",
    "visual_tokenizer",
    "image_encoder",
    "vision_encoder",
    "vqmodel",
    "multi_modal_projector",
}


def is_vision(name: str) -> bool:
    return any(seg in VISION_SEGMENTS for seg in name.split("."))


def classify(state_dict) -> dict:
    """Split a state dict into vision / language and report the split."""
    vision, language = [], []
    v_params = l_params = 0
    prefixes = {}

    for name, t in state_dict.items():
        if is_vision(name):
            vision.append(name)
            v_params += t.numel()
            head = ".".join(name.split(".")[:2])
            prefixes[head] = prefixes.get(head, 0) + t.numel()
        else:
            language.append(name)
            l_params += t.numel()

    total = v_params + l_params
    print("--- vision classifier ---")
    print(f"  vision tensors  : {len(vision):>6}   params {v_params:>15,}  "
          f"({100 * v_params / max(total, 1):.2f}%)")
    print(f"  language tensors: {len(language):>6}   params {l_params:>15,}  "
          f"({100 * l_params / max(total, 1):.2f}%)")
    if prefixes:
        print("  matched prefixes:")
        for p, n in sorted(prefixes.items(), key=lambda kv: -kv[1]):
            print(f"    {p:<40} {n:>15,}")
    else:
        # Whether this is a problem depends on the config, which classify()
        # does not see. `guard_vision` makes that call and raises if it is.
        print("  matched nothing (expected for a text-only checkpoint)")

    return {
        "vision_names": vision,
        "language_names": language,
        "vision_params": v_params,
        "language_params": l_params,
    }


def guard_vision(cfg, split: dict) -> None:
    """Abort if a multimodal config produced no vision tensors.

    This is the backstop against loading Qwen3.5-4B through a causal-LM class.
    The failure is silent and expensive if it gets through: the artifact still
    builds, still lands under the size target, still decompresses - and then
    fails to serve under vLLM, because vLLM registers only the multimodal
    `Qwen3_5ForConditionalGeneration` and the vision weights it expects are
    simply not there.

    A warning is not enough here. This raises.
    """
    from .modeling import is_multimodal

    if is_multimodal(cfg) and split["vision_params"] == 0:
        raise RuntimeError(
            "config declares a vision tower but ZERO vision tensors were found "
            "in the state dict. The model was almost certainly loaded through a "
            "text-only class, which drops `model.visual.*`. The resulting "
            "checkpoint would not serve under vLLM. Check which class "
            "`[modeling] loading with ...` reported above."
        )
