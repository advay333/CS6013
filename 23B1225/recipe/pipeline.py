"""Compress / restore driver. This is what `code.py` calls."""

from __future__ import annotations

import gc
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM,  AutoTokenizer

from . import artifact
from .budget import Budget, TensorCost
from .plan import KEEP, assign
from .quantizers import rtn_dequantize, rtn_quantize, storage_bytes


def _baseline_bytes(state_dict) -> int:
    """bf16 reference, deduplicated: tied weights are one tensor, not two."""
    seen, total = set(), 0
    for t in state_dict.values():
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += t.numel() * 2
    return total


@torch.no_grad()
def compress(model_name: str, output_path: str, config: dict,
             device: str = "cuda", target_pct: float | None = None,
             baseline_bytes: int | None = None) -> dict:
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.float16, device_map="cpu", trust_remote_code=True
    )
    sd = model.state_dict()
    budget = Budget(baseline_bytes=baseline_bytes or _baseline_bytes(sd))

    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, dict] = {}
    seen: dict[int, str] = {}

    for name, t in sd.items():
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen:
            meta[name] = {"scheme": "alias", "source": seen[ptr]}
            continue
        seen[ptr] = name

        scheme = assign(name, t.numel(), t.ndim, config)

        if scheme.kind == KEEP:
            keep = t.detach().to(torch.float16).cpu().contiguous()
            tensors[f"{name}::w"] = keep
            meta[name] = {"scheme": "keep", "shape": list(t.shape)}
            budget.add(name, t.numel(), "fp16", keep.numel() * keep.element_size())
            continue

        w = t.detach().to(device=device, dtype=torch.float16)
        store = rtn_quantize(w, scheme.bits, scheme.group_size)
        del w
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

        for key in ("qweight", "scales", "zeros"):
            tensors[f"{name}::{key}"] = store[key]
        meta[name] = {
            "scheme": "int",
            "shape": list(store["_shape"]),
            "bits": store["_bits"],
            "group_size": store["_group_size"],
            "pad": store["_pad"],
        }
        budget.add(name, t.numel(), scheme.label(), storage_bytes(store))

    print(budget.report())
    if target_pct is not None:
        budget.assert_under(target_pct)

    artifact.save(output_path, config, meta, tensors)

    del model, sd, tensors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"ratio": budget.ratio, "baseline_bytes": budget.baseline_bytes}


@torch.no_grad()
def restore(model_name: str, checkpoint_path: str, output_path: str) -> None:
    """Rebuild a full bf16 HF directory from the compressed artifact.

    `model_name` is used ONLY for architecture/config. Weights come entirely
    from the artifact: `from_config` allocates an empty skeleton rather than
    downloading the original tensors.
    """
    payload = artifact.load(checkpoint_path)
    meta, tensors = payload["meta"], payload["state_dict"]

    cfg = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
    model = model.to(torch.bfloat16)

    restored: dict[str, torch.Tensor] = {}
    for name, m in meta.items():
        if m["scheme"] == "alias":
            continue
        elif m["scheme"] == "keep":
            restored[name] = tensors[f"{name}::w"].to(torch.bfloat16)
        else:
            store = {
                "qweight": tensors[f"{name}::qweight"],
                "scales": tensors[f"{name}::scales"],
                "zeros": tensors[f"{name}::zeros"],
                "_shape": m["shape"],
                "_bits": m["bits"],
                "_group_size": m["group_size"],
                "_pad": m["pad"],
            }
            restored[name] = rtn_dequantize(store, torch.bfloat16)
    for name, m in meta.items():
        if m["scheme"] == "alias":
            restored[name] = restored[m["source"]]
    missing, unexpected = model.load_state_dict(restored, strict=False)
    tied = set(getattr(model, "_tied_weights_keys", []) or [])
    hard_missing = [k for k in missing if k not in tied and not any(
        k.startswith(t.rsplit(".", 1)[0]) for t in tied)]
    if hard_missing:
        raise RuntimeError(f"missing tensors after restore: {hard_missing[:8]}")
    if unexpected:
        raise RuntimeError(f"unexpected tensors after restore: {unexpected[:8]}")
    model.tie_weights()

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)

    AutoTokenizer.from_pretrained(model_name, trust_remote_code=True).save_pretrained(out)

    del model, restored, tensors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
