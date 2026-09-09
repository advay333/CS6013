"""Compressed checkpoint -> full bf16 HF directory.

Restore dtype is bf16, matching the base model: Qwen3.5-4B publishes
`text_config.dtype: bfloat16`. bf16 keeps the fp32 exponent range, so a model
trained in bf16 cannot overflow to inf at inference the way it can in fp16
(which tops out at 65504) - a risk that grows with a 32K-token thinking chain.

The evaluation harness serves with `--dtype auto`, so vLLM honours whatever
this writes into config.json.

This package imports nothing from `compression/`: the spec requires all
decompression logic to live under `decompression/`, and keeping it standalone
means `decompress.py` still works from a checkout that contains only this
half.

This path must NEVER download the original weights. `model_name` is used for
config/tokenizer assets only, and even those are read from the compressed
checkpoint when present. The architecture skeleton is allocated empty and
every tensor is filled from the artifact.
"""

from __future__ import annotations

import gc
from pathlib import Path

import torch

from . import artifact
from .modeling import build_skeleton, load_config
from .packing import unpack_bits

TARGET_DTYPE = torch.bfloat16


@torch.no_grad()
def rtn_dequantize(store: dict, dtype: torch.dtype = TARGET_DTYPE) -> torch.Tensor:
    """Inverse of the compressor's grouped asymmetric RTN quantiser.

    Dequantisation is done in fp32 and cast once at the end, so the target
    dtype costs nothing in arithmetic accuracy. Note the trade against fp16:
    bf16 buys exponent range at the cost of mantissa bits (8 vs 10), so the
    reconstructed values are marginally coarser but cannot overflow.
    """
    shape = tuple(store["_shape"])
    bits = int(store["_bits"])
    gs = int(store["_group_size"])
    pad = int(store["_pad"])

    scales = store["scales"].to(torch.float32)
    rows, n_groups = scales.shape
    numel = rows * n_groups * gs

    codes = unpack_bits(store["qweight"], bits, numel).reshape(rows, n_groups, gs).float()
    zeros = unpack_bits(store["zeros"], bits, rows * n_groups).reshape(rows, n_groups, 1).float()

    w = (codes - zeros) * scales.reshape(rows, n_groups, 1)
    w = w.reshape(rows, n_groups * gs)
    if pad:
        w = w[:, : w.shape[1] - pad]
    return w.reshape(shape).to(dtype)


def _check_finite(name: str, t: torch.Tensor) -> None:
    """Catch overflow the moment it appears, not at eval time.

    The base model is bf16, whose exponent range is far wider than fp16's
    (which saturates at 65504). If any stage of the pipeline had pushed a
    weight out of range, it would show up here as inf/nan rather than as
    mysteriously broken generations 20K tokens into a thinking chain.
    """
    if not torch.isfinite(t).all():
        bad = int((~torch.isfinite(t)).sum())
        raise RuntimeError(
            f"tensor '{name}' contains {bad:,} non-finite values after "
            f"dequantisation. Something overflowed - do NOT serve this "
            f"checkpoint."
        )


@torch.no_grad()
def restore(model_name: str, checkpoint_path: str, output_path: str) -> None:
    ckpt = Path(checkpoint_path)
    payload, tensors = artifact.load(ckpt)
    meta = payload["meta"]

    print(f"[decompress] artifact       : {ckpt}")
    print(f"[decompress] recipe         : {payload.get('recipe', {}).get('name')}")
    print(f"[decompress] tensors stored : {len(tensors)}")

    # Prefer the config shipped inside the compressed checkpoint: that keeps
    # the whole thing self-contained and offline-reproducible.
    cfg_source = str(ckpt) if (ckpt / "config.json").exists() else model_name
    cfg = load_config(cfg_source)
    model, _ = build_skeleton(cfg, payload.get("model_class"), dtype=TARGET_DTYPE)

    restored: dict[str, torch.Tensor] = {}
    for name, m in meta.items():
        if m["scheme"] == "alias":
            continue
        if m["scheme"] == "keep":
            restored[name] = tensors[f"{name}::w"].to(TARGET_DTYPE)
            _check_finite(name, restored[name])
            continue
        store = {
            "qweight": tensors[f"{name}::qweight"],
            "scales": tensors[f"{name}::scales"],
            "zeros": tensors[f"{name}::zeros"],
            "_shape": m["shape"],
            "_bits": m["bits"],
            "_group_size": m["group_size"],
            "_pad": m["pad"],
        }
        restored[name] = rtn_dequantize(store, TARGET_DTYPE)
        _check_finite(name, restored[name])

    # Tied weights were stored once and recorded as aliases; put both names back.
    for name, m in meta.items():
        if m["scheme"] == "alias":
            restored[name] = restored[m["source"]]

    missing, unexpected = model.load_state_dict(restored, strict=False)
    tied = set(getattr(model, "_tied_weights_keys", []) or [])
    hard_missing = [
        k for k in missing
        if k not in tied and not any(k.startswith(t.rsplit(".", 1)[0]) for t in tied)
    ]
    if hard_missing:
        raise RuntimeError(f"missing tensors after restore: {hard_missing[:8]}")
    if unexpected:
        raise RuntimeError(f"unexpected tensors after restore: {unexpected[:8]}")
    model.tie_weights()
    model = model.to(TARGET_DTYPE)

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    _write_tokenizer(ckpt, model_name, out)

    del model, restored, tensors
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[decompress] wrote {str(TARGET_DTYPE).split('.')[-1]} checkpoint to {out}")


def _write_tokenizer(ckpt: Path, model_name: str, out: Path) -> None:
    """A restored directory without tokenizer files fails to load with a
    misleading 'need sentencepiece or tiktoken' error. Always write them."""
    from transformers import AutoProcessor, AutoTokenizer

    source = str(ckpt) if (ckpt / "tokenizer_config.json").exists() else model_name
    AutoTokenizer.from_pretrained(source, trust_remote_code=True).save_pretrained(out)
    try:
        AutoProcessor.from_pretrained(source, trust_remote_code=True).save_pretrained(out)
    except Exception as exc:  # noqa: BLE001
        print(f"[decompress] processor skipped: {exc}")
