"""Model loading, and read access to the base checkpoint's own weight files.

Class resolution: Qwen3.5-4B declares `Qwen3_5ForConditionalGeneration`, and
vLLM only registers that multimodal class. Loading it through a causal-LM class
would drop `model.visual.*` and produce a checkpoint vLLM cannot serve. So we
trust `config.architectures[0]`, and the auto-class fallbacks put the
multimodal classes first. The class used is recorded in the artifact so
decompression rebuilds the identical skeleton.

Dtypes: transformers 5.16.1 declares no keep-in-fp32 list for Qwen3.5, so a
bf16 load (and a dtype="auto" load) silently downcasts the base checkpoint's
fp32 tensors - A_log and linear_attn.norm - to bf16. `restore_source_dtypes`
puts the exact fp32 values back from the files, so the model the technique sees
matches the base checkpoint tensor for tensor.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import transformers
from transformers import AutoConfig

LOAD_DTYPE = torch.bfloat16


def resolve_source(model_name: str, checkpoint_path: str | None) -> str:
    """Prefer a local checkpoint directory over the hub id."""
    if checkpoint_path and Path(checkpoint_path).exists():
        return str(checkpoint_path)
    return model_name


def load_config(source: str):
    return AutoConfig.from_pretrained(source, trust_remote_code=True)


def is_multimodal(cfg) -> bool:
    """Does this config declare a vision tower?"""
    return bool(
        getattr(cfg, "vision_config", None) is not None
        or getattr(cfg, "text_config", None) is not None
        or "vision" in str(getattr(cfg, "model_type", "")).lower()
    )


def _auto_candidates():
    """Fallback classes, MULTIMODAL FIRST. AutoModelForCausalLM exists only for
    genuinely text-only models and must never be reached for a checkpoint
    that declares a vision config; the vision guard is the backstop."""
    names = [
        "AutoModelForImageTextToText",
        "AutoModelForVision2Seq",
        "AutoModelForCausalLM",
        "AutoModel",
    ]
    return [getattr(transformers, n) for n in names if hasattr(transformers, n)]


def resolve_class(cfg):
    arch = (getattr(cfg, "architectures", None) or [None])[0]
    if arch and hasattr(transformers, arch):
        return getattr(transformers, arch), f"config.architectures:{arch}"
    return None, "unresolved"


def load_model(source: str, cfg) -> tuple[torch.nn.Module, str]:
    """Load the full model onto CPU in bf16. Returns (model, class_name)."""
    cls, how = resolve_class(cfg)
    if cls is not None:
        print(f"[loading] {cls.__name__}  ({how})")
        model = cls.from_pretrained(source, dtype=LOAD_DTYPE, device_map="cpu",
                                    trust_remote_code=True)
        return model, cls.__name__

    last = None
    for auto in _auto_candidates():
        try:
            model = auto.from_pretrained(source, dtype=LOAD_DTYPE, device_map="cpu",
                                         trust_remote_code=True)
            print(f"[loading] {auto.__name__} (auto fallback)")
            return model, type(model).__name__
        except Exception as exc:  # noqa: BLE001 - genuinely want the next one
            last = exc
            print(f"[loading] {auto.__name__} failed: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"could not load {source}; last error: {last}")


def source_dir(source: str) -> Path:
    """Local directory holding the base checkpoint's weight files.

    For a hub id this is the snapshot `from_pretrained` already cached, so it
    costs no second download.
    """
    p = Path(source)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    patterns = ["*.safetensors", "*.json"]
    try:
        return Path(snapshot_download(source, allow_patterns=patterns, local_files_only=True))
    except Exception:  # noqa: BLE001 - not cached yet
        return Path(snapshot_download(source, allow_patterns=patterns))


class ReferenceWeights:
    """Memory-mapped, one-tensor-at-a-time access to the base weight files.

    Used to restore fp32 tensors after loading and, in validation, as the
    reference for reconstruction error - which must come from the files, since
    a technique such as GPTQ mutates the live model.
    """

    def __init__(self, directory: str | Path):
        from safetensors import safe_open

        self.directory = Path(directory)
        index = self.directory / "model.safetensors.index.json"
        if index.exists():
            weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
            files = sorted(set(weight_map.values()))
        else:
            files = sorted(p.name for p in self.directory.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no *.safetensors under {self.directory}")

        self._file_of: dict[str, str] = {}
        self._dtype_of: dict[str, str] = {}
        for fname in files:
            with safe_open(str(self.directory / fname), framework="pt", device="cpu") as h:
                for key in h.keys():
                    self._file_of[key] = fname
                    self._dtype_of[key] = h.get_slice(key).get_dtype()

    def __contains__(self, key: str) -> bool:
        return key in self._file_of

    def keys(self):
        return self._file_of.keys()

    def dtype_name(self, key: str) -> str:
        """safetensors dtype string, e.g. 'BF16' or 'F32'."""
        return self._dtype_of[key]

    def get(self, key: str) -> torch.Tensor:
        from safetensors import safe_open

        with safe_open(str(self.directory / self._file_of[key]), framework="pt",
                       device="cpu") as h:
            return h.get_tensor(key)


@torch.no_grad()
def restore_source_dtypes(model: torch.nn.Module, ref: ReferenceWeights) -> list[str]:
    """Put back, from the files, every parameter the base checkpoint stores in
    fp32 but the load downcast. Returns the names restored."""
    restored = []
    for name, param in model.named_parameters():
        if name in ref and ref.dtype_name(name) == "F32" and param.dtype != torch.float32:
            exact = ref.get(name)
            if tuple(exact.shape) != tuple(param.shape):
                raise RuntimeError(f"{name}: file shape {tuple(exact.shape)} != "
                                   f"model shape {tuple(param.shape)}")
            param.data = exact.to(device=param.device)
            restored.append(name)
    print(f"[loading] restored {len(restored)} fp32 tensors from the base files")
    return restored
