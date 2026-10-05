"""Vision tower: identification, the multimodal guard, and integrity checks.

The spec requires the vision tower to be kept in the checkpoint; it is excluded
from the size ratio. The graders zero it in our compressed checkpoint before
decompressing and serve with --language-model-only, so none of this affects the
score. It exists so we never ship a checkpoint that violates the spec or that
vLLM cannot load.

Matching is segment-based: `model.visual.blocks.0.attn.qkv` matches, a
hypothetical `model.layers.0.vision_gate` does not. Validation separately checks
that this classifier agrees with the graders' own on every key.
"""

from __future__ import annotations

import hashlib

import torch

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
    """Split a state dict into vision and language names, and report it."""
    vision = [n for n in state_dict if is_vision(n)]
    language = [n for n in state_dict if not is_vision(n)]
    v_params = sum(state_dict[n].numel() for n in vision)
    l_params = sum(state_dict[n].numel() for n in language)
    total = max(v_params + l_params, 1)
    print(f"[vision] vision tensors {len(vision):>5}  params {v_params:>14,} "
          f"({100 * v_params / total:.2f}%)")
    print(f"[vision] language tensors {len(language):>5}  params {l_params:>14,} "
          f"({100 * l_params / total:.2f}%)")
    return {"vision_names": vision, "language_names": language,
            "vision_params": v_params, "language_params": l_params}


def guard(cfg, split: dict, is_multimodal) -> None:
    """Abort if a multimodal config produced no vision tensors: the model was
    loaded through a text-only class and the checkpoint would not serve."""
    if is_multimodal(cfg) and split["vision_params"] == 0:
        raise RuntimeError(
            "config declares a vision tower but ZERO vision tensors were found. "
            "The model was almost certainly loaded through a text-only class, "
            "which drops `model.visual.*`.")


def _digest(t: torch.Tensor) -> str:
    t = t.detach().cpu().contiguous()
    raw = t.view(torch.uint8) if t.dtype != torch.uint8 else t
    return f"{t.dtype}|{tuple(t.shape)}|" + hashlib.sha256(raw.numpy().data).hexdigest()


def snapshot(state_dict, names) -> dict[str, str]:
    """Hash every vision tensor BEFORE the technique runs."""
    return {n: _digest(state_dict[n]) for n in names}


def verify(state_dict, snap: dict[str, str]) -> list[str]:
    """Names whose tensor changed since the snapshot (empty if intact)."""
    changed = []
    for n, h in snap.items():
        if n not in state_dict or _digest(state_dict[n]) != h:
            changed.append(n)
    return changed
