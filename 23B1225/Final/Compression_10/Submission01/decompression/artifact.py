"""Reading the compressed checkpoint.

The write side lives in `compression/pipeline_helpers/artifact.py`; this is the
read side, kept here so `decompression/` stands alone. FORMAT must match what
the compressor wrote.

Tensors are read lazily, one at a time, from a memory-mapped safetensors file,
so restoring a 4B model never holds the whole artifact and the whole model in
RAM at once.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

FORMAT = "cs6013-q-v3"
WEIGHTS = "model.safetensors"
META = "compression_config.json"


class ArtifactReader:
    def __init__(self, checkpoint_dir: str | Path):
        from safetensors import safe_open

        self.dir = Path(checkpoint_dir)
        meta_path = self.dir / META
        if not meta_path.exists():
            raise FileNotFoundError(f"{self.dir} has no {META}; not a compressed checkpoint")
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.metadata.get("format") != FORMAT:
            raise ValueError(
                f"unexpected artifact format {self.metadata.get('format')!r}, expected "
                f"{FORMAT!r}. This decompressor cannot read that checkpoint.")
        self._handle = safe_open(str(self.dir / WEIGHTS), framework="pt", device="cpu")
        self.keys = set(self._handle.keys())

    def tensors_for(self, name: str, fields) -> dict[str, torch.Tensor]:
        missing = [f for f in fields if f"{name}::{f}" not in self.keys]
        if missing:
            raise KeyError(f"artifact has no stored {missing} for {name}")
        return {f: self._handle.get_tensor(f"{name}::{f}") for f in fields}

    def raw(self, key: str) -> torch.Tensor:
        """One stored tensor by its full key (e.g. the head penalty's u)."""
        if key not in self.keys:
            raise KeyError(f"artifact has no stored tensor {key}")
        return self._handle.get_tensor(key)
