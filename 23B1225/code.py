"""Submission entry point for the CS6013 evaluation harness.

`evaluation/eval_submission.py` imports this file by path and calls
`convert_from_hf_checkpoint` / `convert_to_hf_checkpoint`. Keep this file a
thin, frozen shim: all logic lives in the vendored `_recipe` package next to
it, so the submission folder is self-contained and reproducible forever.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

try:                                             # frozen submission folder
    from _recipe.pipeline import compress, restore
except ModuleNotFoundError:                      # repo root during development
    from recipe.pipeline import compress, restore

CONFIG_PATH = _HERE / "config.json"                      # frozen submission
DEV_CONFIG_PATH = _HERE / "configs" / "w4g128_e8.json"   # repo root
TARGET_PCT = 40.0


def _load_config() -> dict:
    path = CONFIG_PATH if CONFIG_PATH.exists() else DEV_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"no config found at {CONFIG_PATH} or {DEV_CONFIG_PATH}"
        )
    with open(path) as f:
        return json.load(f)


def convert_from_hf_checkpoint(model_name: str, output_path: str,
                               sparsity: float = 0.5) -> None:
    """Compress `model_name` into a single .pt artifact at `output_path`.

    `sparsity` is accepted for harness API compatibility and deliberately
    unused: the compression level is fixed by config.json so that the
    submitted artifact is reproducible regardless of harness flags.
    """
    _ = sparsity
    import torch

    device = "cuda" if torch.cuda.is_available() else "cpu"
    compress(model_name, output_path, _load_config(),
             device=device, target_pct=TARGET_PCT)


def convert_to_hf_checkpoint(model_name: str, checkpoint_path: str,
                             output_path: str) -> None:
    """Dequantise the artifact into a full bf16 HF directory."""
    restore(model_name, checkpoint_path, output_path)
