"""Writing the compressed checkpoint.

The checkpoint is a directory, HF-style and self-contained:

    model.safetensors           every stored tensor, keyed "<name>::<field>"
    compression_config.json     format, technique, per-tensor codec metadata
    config.json, generation_config.json
    tokenizer and processor files, including the chat template

Nothing else. No README, source or logs. The graders pass an invalid model name
to decompress.py, so everything needed to rebuild must be in here.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

FORMAT = "cs6013-q-v3"
WEIGHTS = "model.safetensors"
META = "compression_config.json"

# int32: the kept row ids of affine_int_rows (vocabulary pruning). The graders'
# measure_checkpoint_bits.py sizes every tensor by element_size(), so it counts
# these at 32 bits, exactly as our size check does.
ALLOWED_DTYPES = (torch.uint8, torch.int8, torch.int32, torch.float16, torch.bfloat16,
                  torch.float32)


def save(out: Path, tensors: dict[str, torch.Tensor], metadata: dict) -> None:
    from safetensors.torch import save_file

    bad = [f"{k} ({t.dtype})" for k, t in tensors.items() if t.dtype not in ALLOWED_DTYPES]
    if bad:
        raise TypeError(f"refusing to store disallowed dtypes: {bad[:5]}")
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, str(out / WEIGHTS))
    with open(out / META, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


# Everything a server needs besides config.json and the weights, copied VERBATIM
# from the base model. Re-instantiating the processor and saving it is not
# safe: on the 4B MoLab run AutoProcessor failed in the submission venv, was
# logged as skipped, and the artifact shipped without preprocessor_config.json
# and video_preprocessor_config.json. vLLM may build the multimodal processor
# at startup even under --language-model-only, so these files must be present.
ASSET_PATTERNS = (
    "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
    "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json",
    "chat_template.jinja", "chat_template.json",
    "preprocessor_config.json", "video_preprocessor_config.json", "processor_config.json",
    "generation_config.json",
)


def _asset_dir(source: str) -> Path:
    """A local directory holding the base model's asset files."""
    p = Path(source)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source, allow_patterns=list(ASSET_PATTERNS)))


def copy_assets(source: str, out: Path, model) -> list[str]:
    """config.json from the loaded model, then every base asset file verbatim.
    Returns the names copied."""
    import shutil

    model.config.save_pretrained(out)
    gen = getattr(model, "generation_config", None)
    if gen is not None:
        try:
            gen.save_pretrained(out)
        except Exception as exc:  # noqa: BLE001
            print(f"[artifact] generation_config not written from the model: {exc}")

    src = _asset_dir(source)
    copied = []
    for name in ASSET_PATTERNS:
        f = src / name
        if f.is_file():
            shutil.copy2(f, out / name)       # overwrites the model's generation_config if the base ships one
            copied.append(name)
    print(f"[artifact] copied base assets verbatim: {copied}")
    if "tokenizer_config.json" not in copied:
        raise RuntimeError(f"base model at {src} has no tokenizer_config.json to ship")
    return copied


def load_metadata(out: Path) -> dict:
    with open(out / META, encoding="utf-8") as f:
        return json.load(f)


def has_chat_template(out: Path) -> bool:
    if (out / "chat_template.jinja").exists() or (out / "chat_template.json").exists():
        return True
    tc = out / "tokenizer_config.json"
    if tc.exists():
        return "chat_template" in json.loads(tc.read_text(encoding="utf-8"))
    return False
