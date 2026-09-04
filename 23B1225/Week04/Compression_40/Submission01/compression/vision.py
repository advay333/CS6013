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
        print("  !! MATCHED NOTHING. If this checkpoint is multimodal, every")
        print("  !! compression ratio below is WRONG. Fix VISION_SEGMENTS.")

    return {
        "vision_names": vision,
        "language_names": language,
        "vision_params": v_params,
        "language_params": l_params,
    }
