"""Reading the compressed checkpoint.

The write side lives in `compression/artifact.py`; this is the read side, kept
here so `decompression/` stands alone. `FORMAT` must match what the compressor
wrote - the check below is the tripwire against the two packages drifting
apart.
"""

from __future__ import annotations

import json
from pathlib import Path

from safetensors.torch import load_file

FORMAT = "cs6013-q-v2"
WEIGHTS = "model.safetensors"
META = "compression_config.json"


def load(path: str | Path) -> tuple[dict, dict]:
    p = Path(path)
    with open(p / META, encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("format") != FORMAT:
        raise ValueError(
            f"unexpected artifact format {payload.get('format')!r}, expected "
            f"{FORMAT!r}. This decompressor cannot read that checkpoint."
        )
    return payload, load_file(p / WEIGHTS)
