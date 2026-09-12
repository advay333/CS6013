"""The compression driver: state dict in, compressed HF-style directory out."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import torch

from . import artifact
from .budget import Budget
from .modeling import load_config, load_model
from .plan import KEEP, assign
from .quantize import rtn_quantize, storage_bytes
from .vision import classify, guard_vision, is_vision


def _dedup_and_baseline(state_dict) -> tuple[dict[int, str], int]:
    """Map storage pointer -> first tensor name, and compute the fp16
    language-only baseline.

    Tied embeddings are the classic trap here: `state_dict()` reports both
    `lm_head.weight` and `model.embed_tokens.weight` for a shared tensor, so a
    naive walk quantises it twice and counts it twice - corrupting numerator
    AND denominator at once.
    """
    first: dict[int, str] = {}
    baseline = 0
    for name, t in state_dict.items():
        ptr = t.untyped_storage().data_ptr()
        if ptr in first:
            continue
        first[ptr] = name
        if not is_vision(name):
            baseline += t.numel() * 2  # fp16
    return first, baseline


def _copy_assets(source: str, out: Path, model) -> None:
    """Write everything needed to LOAD the checkpoint, and nothing else."""
    model.config.save_pretrained(out)
    gen = getattr(model, "generation_config", None)
    if gen is not None:
        try:
            gen.save_pretrained(out)
        except Exception as exc:  # noqa: BLE001
            print(f"[assets] generation_config skipped: {exc}")

    from transformers import AutoProcessor, AutoTokenizer

    try:
        AutoTokenizer.from_pretrained(source, trust_remote_code=True).save_pretrained(out)
    except Exception as exc:  # noqa: BLE001
        print(f"[assets] !! tokenizer NOT saved: {exc}")
        raise
    try:
        AutoProcessor.from_pretrained(source, trust_remote_code=True).save_pretrained(out)
    except Exception as exc:  # noqa: BLE001
        print(f"[assets] processor skipped (text-only checkpoint?): {exc}")


@torch.no_grad()
def compress(model_name: str, checkpoint_path: str | None, output_path: str,
             config: dict, device: str = "cuda",
             target_pct: float | None = None,
             calibration: str | None = None,
             calib_samples: int = 128, calib_seqlen: int = 4096) -> dict:
    source = checkpoint_path if checkpoint_path and Path(checkpoint_path).exists() \
        else model_name
    print(f"[compress] source          : {source}")
    print(f"[compress] recipe          : {config.get('name')}")
    print(f"[compress] device          : {device}")
    print(f"[compress] calibration     : {calibration or 'none (RTN)'}")

    cfg = load_config(source)
    model, class_name = load_model(source, cfg, dtype=torch.float16)

    # --- optional GPTQ pass, BEFORE the state-dict walk.
    # It mutates the model in place, so the walk below must consume its output
    # rather than re-quantising. Failure here falls back to RTN rather than
    # losing the run: a worse recipe still produces a valid submission.
    precomputed: dict[str, dict] = {}
    gptq_used = 0
    if calibration:
        from .calibration import build_batches, load_traces
        from .sequential import quantize_sequential
        from transformers import AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
            texts = load_traces(calibration)
            batches = build_batches(tok, texts, n_samples=calib_samples,
                                    seq_len=calib_seqlen)
            model = model.to(device) if device.startswith("cuda") else model
            precomputed = quantize_sequential(model, batches, config, device=device)
        except Exception as exc:  # noqa: BLE001
            print(f"[compress] !! GPTQ pass FAILED: {type(exc).__name__}: {exc}")
            print("[compress] !! falling back to RTN for every tensor")
            precomputed = {}
        finally:
            model = model.cpu()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    sd = model.state_dict()

    split = classify(sd)
    guard_vision(cfg, split)   # abort NOW if the vision tower went missing
    first, baseline_bytes = _dedup_and_baseline(sd)
    budget = Budget(baseline_bytes=baseline_bytes)

    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, dict] = {}
    seen: dict[int, str] = {}

    for name, t in sd.items():
        ptr = t.untyped_storage().data_ptr()
        if ptr in seen:
            meta[name] = {"scheme": "alias", "source": seen[ptr]}
            continue
        seen[ptr] = name

        vision = is_vision(name)
        scheme = assign(name, t.shape, config)

        # Vision weights are kept verbatim in fp16: compressing them earns
        # nothing (they are excluded from the ratio) and only risks breaking
        # the checkpoint.
        if vision or scheme.kind == KEEP:
            keep = t.detach().to(torch.float16).cpu().contiguous().clone()
            tensors[f"{name}::w"] = keep
            meta[name] = {"scheme": "keep", "shape": list(t.shape)}
            budget.add(name, t.numel(), "fp16(vision)" if vision else "fp16",
                       keep.numel() * keep.element_size(), vision=vision)
            continue

        # GPTQ, when enabled, has already quantised this tensor using real
        # activations. Reusing that result is not an optimisation - the
        # sequential pass wrote DEQUANTISED weights back into the model so
        # later layers would calibrate against the compressed model, so
        # re-quantising `t` here would quantise an already-quantised tensor.
        if name in precomputed:
            store = precomputed[name]
            gptq_used += 1
        else:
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

    if calibration:
        print(f"[compress] GPTQ supplied {gptq_used} tensors; "
              f"{len(precomputed) - gptq_used} precomputed tensors went unused "
              f"(expected 0)")
    print(budget.report())
    if target_pct is not None:
        budget.assert_under(target_pct)

    payload = {
        "format": artifact.FORMAT,
        "model_name": model_name,
        "model_class": class_name,
        "recipe": config,
        "meta": meta,
        "quantiser": {
            "gptq_tensors": gptq_used,
            "calibration": calibration,
            "calib_samples": calib_samples if calibration else None,
            "calib_seqlen": calib_seqlen if calibration else None,
        },
        "stats": {
            "baseline_language_bytes": budget.baseline_bytes,
            "compressed_language_bytes": budget.total_bytes,
            "vision_bytes": budget.vision_bytes,
            "language_params": budget.total_params,
            "ratio_pct": 100 * budget.ratio,
        },
    }

    out = Path(output_path)
    artifact.save(out, payload, tensors)
    _copy_assets(source, out, model)

    del tensors, sd, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("--- measured artifact ---")
    result = artifact.measure(out)
    return result


def load_recipe(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
